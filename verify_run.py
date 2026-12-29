"""Verify the local training run, scoring CLI and dashboard from the project root."""
import json
from pathlib import Path

from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from streamlit.testing.v1 import AppTest

out = Path("results")
summary = json.loads((out / "summary.json").read_text())
client = MlflowClient(tracking_uri=Path("work/mlruns").resolve().as_uri())
run_id = summary["run_id"]
run = client.get_run(run_id)
assert run.info.status == "FINISHED"
for key, value in summary["metrics"].items():
    assert run.data.metrics[key] == value
files = {item.path for item in client.list_artifacts(run_id, "bundle")}
assert {"bundle/response.pt", "bundle/summary.json", "bundle/holdout.csv",
        "bundle/scoring_example.csv"} <= files
print("MLflow metrics and bundle verified.")

holdout = pd.read_csv(out / "holdout.csv")
assert len(holdout) == 2000 and set(holdout.round_id) == {11, 12}
assert holdout.event_id.is_unique
np.testing.assert_allclose(roc_auc_score(holdout.responded_7d, holdout.probability),
                           summary["metrics"]["roc_auc"], atol=1e-5)
batch = pd.read_csv("scores.csv")
assert len(batch) == 25 and batch.event_id.is_unique
expected = holdout.set_index("event_id").loc[batch.event_id, "probability"]
np.testing.assert_allclose(batch.probability, expected, atol=1e-6)
print("Holdout AUC and 25 batch scores verified.")

app = AppTest.from_file("app.py", default_timeout=60).run()
assert not app.exception
assert app.metric[4].value == "2,000"
for channel in sorted(holdout.channel.unique()):
    app.selectbox[0].select(channel).run()
    assert not app.exception
    count = int((holdout.channel == channel).sum())
    assert app.metric[4].value == f"{count:,}"
    print(f"{channel} filter verified for {count} rows.")
print("Dashboard passed.")
