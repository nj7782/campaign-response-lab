# Databricks notebook source
# MAGIC %md
# MAGIC # Campaign Response Lab
# MAGIC Open this notebook in the project root on a Databricks ML runtime with PyTorch,
# MAGIC scikit-learn and MLflow. Use a writable demo schema for the two new Delta tables.
# MAGIC Each execution creates a run and two tables with unique names. The notebook
# MAGIC uses synthetic data and the active Spark session.

# COMMAND ----------

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

project_root = Path.cwd()
if not (project_root / "pipeline.py").is_file():
    raise FileNotFoundError("Run from the project root alongside pipeline.py and model.py.")
sys.path.insert(0, str(project_root))
from pipeline import execute

# COMMAND ----------

with TemporaryDirectory() as folder:
    run_id, metrics = execute(spark, folder, managed=True)
    summary = (Path(folder) / "summary.json").read_text()
print(summary)
print("Open the MLflow run", run_id, "and inspect the bundle artifact folder.")
