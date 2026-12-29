"""Reproducible local run or a Databricks job using the session provided by the notebook."""
import os
from pathlib import Path
import json
import sys
import tempfile

import mlflow
import pandas as pd
import numpy as np
from campaigns import events, validate, features, FEATURES, SCHEMA
from model import fit, predict, save, load, evaluate


def local_session():
    from pyspark.sql import SparkSession
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = (SparkSession.builder.master("local[2]").appName("CampaignResponse")
             .config("spark.ui.enabled", "false")
             .config("spark.sql.shuffle.partitions", "4")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.execution.arrow.pyspark.enabled", "true")
             .config("spark.sql.warehouse.dir", str(Path("work/warehouse").resolve()))
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def snapshot(spark, frame, name, run_id, managed):
    """Read back a versioned snapshot; never overwrite a pre-existing managed table."""
    if managed:
        table = f"crl_{name}_{run_id[:12]}"
        frame.write.format("delta").mode("errorifexists").saveAsTable(table)
        version = spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").first()["version"]
        data = spark.sql(f"SELECT * FROM {table} VERSION AS OF {int(version)}").toPandas()
        return data, {"table": table, "version": int(version)}
    from deltalake import DeltaTable, write_deltalake
    import pyarrow as pa
    location = Path("work/delta") / name
    table = pa.Table.from_pandas(frame.toPandas(), preserve_index=False)
    write_deltalake(str(location), table, mode="overwrite")
    delta = DeltaTable(str(location))
    return delta.to_pyarrow_table(engine="datafusion").to_pandas(), {"table": str(location), "version": delta.version()}


def execute(spark, out, managed=False):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    if not managed:
        mlflow.set_tracking_uri(Path("work/mlruns").resolve().as_uri())
        mlflow.set_experiment("campaign-response")
    with mlflow.start_run(run_name="next-seven-days") as run:
        run_id = run.info.run_id
        raw = spark.createDataFrame(events(), schema=SCHEMA)
        checked = validate(spark, raw)
        invalid = checked.where("failure IS NOT NULL").toPandas()
        valid = checked.where("failure IS NULL")
        ready = features(spark, valid)
        reject_counts = invalid.failure.value_counts().to_dict()
        # These two controls are specific to the bundled fixture.
        if len(invalid) != 6 or valid.count() != 12000:
            raise ValueError("Input counts differ from the reproducible fixture")
        _, errors = snapshot(spark, checked.where("failure IS NOT NULL"), "rejects", run_id, managed)
        frame, dataset = snapshot(spark, ready, "features", run_id, managed)
        frame = frame.sort_values(["round_id", "account_id"]).reset_index(drop=True)
        if not frame.event_id.is_unique or frame[FEATURES].isna().any().any():
            raise ValueError("Invalid feature table")
        train = frame[frame.round_id <= 10].copy()
        test = frame[frame.round_id > 10].copy()
        if train.touch_date.max() + pd.Timedelta(days=7) >= test.touch_date.min():
            raise ValueError("Training outcomes overlap the holdout")
        mlflow.log_params({"seed": 17, "epochs": 100, "learning_rate": .035, "hidden_units": 12,
                           "train_ends_round": 10, "lookback_contacts": 4, "label_days": 7,
                           "train_events": len(train), "holdout_events": len(test),
                           "quarantined": len(invalid), "feature_version": dataset["version"]})
        model, loss = fit(train)
        for step in list(range(0, len(loss), 10)) + [len(loss) - 1]:
            mlflow.log_metric("train_loss", loss[step], step=step+1)
        save(model, out / "response.pt")
        original = predict(model, test)
        scores = predict(load(out / "response.pt"), test)
        np.testing.assert_allclose(scores, original, atol=1e-7)
        metrics = evaluate(train, test, scores)
        mlflow.log_metrics(metrics)
        test["probability"] = scores
        # Compact data for the dashboard; no real account data is used.
        test[["event_id","touch_date","round_id","channel","responded_7d","probability"]].to_csv(
            out / "holdout.csv", index=False)
        test[["event_id"] + FEATURES].head(25).to_csv(out / "scoring_example.csv", index=False)
        with (out / "summary.json").open("w") as file:
            json.dump({"run_id": run_id, "model": "PyTorch MLP", "train_events":len(train),
                       "holdout_events": len(test), "rejects":reject_counts,
                       "feature_names":FEATURES, "snapshots":[dataset,errors],
                       "metrics":metrics}, file, indent=2)
        mlflow.log_artifacts(str(out), artifact_path="bundle")
        print(json.dumps(metrics, indent=2))
        return run_id, metrics


if __name__ == "__main__":
    from shutil import copy2
    session = local_session()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            run_id, metrics = execute(session, tmp)
            # Publish only completed results. Files are not sent to a remote service.
            Path("results").mkdir(exist_ok=True)
            for asset in Path(tmp).iterdir():
                copy2(asset, Path("results") / asset.name)
            print("Local MLflow run:", run_id)
    finally:
        session.stop()
