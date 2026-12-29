import numpy as np
import pandas as pd
import pytest
from campaigns import SCHEMA, FEATURES, events, validate, features
from model import fit, predict, save, load
from pipeline import local_session

@pytest.fixture(scope="module")
def spark():
    session = local_session()
    yield session
    session.stop()

def test_generator_reproducible():
    assert events(5) == events(5)
    assert events(5, seed=3) != events(5)

def test_rejects(spark):
    samples = events(4, 5)
    rows = validate(spark, spark.createDataFrame(samples, SCHEMA)).collect()
    assert len([r for r in rows if not r.failure]) == 20
    assert sorted(r.failure for r in rows if r.failure) == [
        "bad_channel", "bad_label", "bad_visits", "duplicate_id", "duplicate_id", "missing_id"
    ]

def test_no_lookahead(spark):
    raw = events(1, 7, inject_errors=False)
    edited = [row if row[2] < 4 else (*row[:-1], 1-row[-1]) for row in raw]
    def transform(events_in):
        frame = spark.createDataFrame(events_in, SCHEMA)
        return features(spark, frame).toPandas()
    initial, changed = transform(raw), transform(edited)
    pd.testing.assert_frame_equal(initial.iloc[:4][FEATURES], changed.iloc[:4][FEATURES])
    assert initial.previous_rate.iloc[4] != changed.previous_rate.iloc[4]
    assert initial.previous_rate.iloc[0] == 0
    assert initial.previous_rate.iloc[6] == pytest.approx(np.mean([r[-1] for r in raw[2:6]]))
    assert 'responded_7d' not in FEATURES

def test_artifact(tmp_path):
    train = pd.DataFrame([[.1,0,.25,0,1,0],[.7,.5,.75,1,0,0]], columns=FEATURES)
    train["responded_7d"] = [0,1]
    model, _ = fit(train, epochs=3)
    path = tmp_path/'response.pt'
    save(model, path)
    np.testing.assert_allclose(predict(model, train), predict(load(path), train))
    with pytest.raises(ValueError):
        predict(model, train.assign(previous_rate=1.5))
    with pytest.raises(ValueError):
        predict(model, train.assign(webinar=0))
    with pytest.raises(ValueError):
        predict(model, train.assign(webinar=.5, email=.5))

def test_local_delta_versions(tmp_path):
    from deltalake import DeltaTable, write_deltalake
    import pyarrow as pa
    for i in range(2):
        write_deltalake(str(tmp_path), pa.table({'generation':[i]}), mode="overwrite")
    assert DeltaTable(str(tmp_path)).version() == 1
    assert DeltaTable(str(tmp_path), version=0).to_pyarrow_table(engine="datafusion")['generation'].to_pylist() == [0]
