# Campaign Response Lab

Which accounts are likely to respond within seven days of a campaign contact? This project trains a small PyTorch classifier on synthetic interactions across display ads, email and webinars. It evaluates future contacts with the same accounts.

The pipeline uses Python, PySpark, Spark SQL, Delta Lake and MLflow. The Streamlit app compares predicted response rates with observed outcomes by channel. All data is synthetic. The results describe a simulation and provide no evidence of real-world campaign effectiveness.

**Start here.** Open [preview.html](preview.html) in a browser after extracting the ZIP. Select a channel to explore the saved results offline. Run `python make_preview.py` to refresh this page after training.

## Read the results

The model learned from 10,000 contacts in rounds 1–10. The evaluation covers the next 2,000 contacts in rounds 11–12.

| Holdout | Events | Responses | Observed rate | Mean prediction |
| --- | ---: | ---: | ---: | ---: |
| Display | 618 | 77 | 12.46% | 12.77% |
| Email | 794 | 144 | 18.14% | 18.21% |
| Webinar | 588 | 145 | 24.66% | 25.12% |
| **All** | **2,000** | **366** | **18.30%** | **18.56%** |

The model achieved **0.732 ROC AUC**. Across the 400 highest-scored contacts, 166 responded (41.5%). Dividing 41.5% by the overall 18.3% response rate gives **2.27× lift**. This measures ranking quality. A randomized control group would be needed to estimate the extra responses caused by a campaign.

Log loss was 0.424 compared with 0.476 for a baseline that always predicts the training response rate. Lower log loss means the model assigned higher probabilities to the outcomes that occurred, on average.

## Explore the dashboard

The saved predictions are included. To open the dashboard without installing Spark, use Python 3.12 in the extracted project directory. These commands use a macOS or Linux shell.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install streamlit==1.69.0 pandas==2.2.3
python -m streamlit run app.py
```

Select a channel and compare predicted and observed rates in each score group. The top row shows the full holdout. The lower metrics, chart and CSV export reflect the selected channel. Use Ctrl+C to stop the app.

## Reproduce the run

Use Python 3.12, a JDK such as OpenJDK 21 on your PATH, and a virtual environment. Run everything from this directory. On Windows, create the environment with `py -3.12 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell. On Linux with a CPU, install the smaller PyTorch build before the requirements.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
```

On macOS, skip that command. The requirements install the platform build. No GPU, credentials or hosted account are needed for the local pipeline.

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests
python pipeline.py
python model.py results/response.pt results/scoring_example.csv scores.csv
python verify_run.py
```

The training script writes new snapshots to `work/delta/`, logs a run to `work/mlruns/` and refreshes `results/`. Every execution gets a unique run ID. The sample results omit the machine-specific tracking directory. Run the pipeline at least once before running the verification script.

The scoring command loads the saved weights and predicts 25 examples. The CSV needs an event ID and the six features named in `results/summary.json`. No outcome column is required. Use models from trusted sources.

## How the pipeline works

1. **Generate and validate.** `campaigns.py` creates 12 contacts for each of 1,000 simulated accounts. Spark SQL checks identifiers, account-round uniqueness, dates, channel names, visit counts and binary labels. Six deliberately invalid records go to the rejects table, including both copies of a duplicate.
2. **Build features.** The input features are normalized visits, previous response rate, available history and three channel indicators. A SQL window uses the four preceding contacts. The current outcome and the account ID are excluded from model inputs. The count distinguishes missing history from four contacts without a response.
3. **Respect event time.** Contacts occur 14 days apart. Each seven-day response is known before the next contact. Round 12 therefore has access to round 11 outcomes, while the model weights stay fixed after training on rounds 1–10. This simulates sequential scoring. For a single forecast made before both rounds, freeze all features at the forecast date.
4. **Track experiments.** `pipeline.py` saves Delta snapshots for valid features and rejected rows. MLflow records the seed, split, training parameters, loss curve, metrics, dataset version and a bundle with the model, sample inputs, predictions and run summary. Local writes use delta-rs. The managed notebook uses native Spark Delta tables.
5. **Check the artifact.** `model.py` trains a network with one 12-unit hidden layer. Reloaded weights must reproduce the original probabilities. `verify_run.py` checks the MLflow run, artifact list, ROC AUC, batch scores and Streamlit channel filters.

## Databricks notebook

`databricks_job.py` is a Databricks source notebook. It was prepared for a managed workspace. Only the local Spark path has been executed.

Import the project folder into a workspace with a compatible ML runtime, PyTorch, pandas, scikit-learn and MLflow. Keep the notebook beside the Python modules. Choose a writable **demo** schema and run the notebook there. The notebook uses the existing Spark session and MLflow experiment. Avoid installing the local PySpark package over the managed runtime.

Each run creates two new Delta tables named `crl_features_<run prefix>` and `crl_rejects_<run prefix>`. The notebook prints the table names, versions and MLflow run ID. Inspect the run's `bundle` artifacts to see the output. The tables persist until you remove them. Use a sandbox where you can manage the compute and storage costs.

## Tests and limitations

Five pytest tests cover repeatable input generation, rejected rows, future-label leakage, artifact reload and invalid inputs, and reading an earlier Delta version. The GitHub Actions workflow is provided for running the same checks in a repository. It has only been exercised through the equivalent local commands.

This demonstration collects the small feature table on the driver for CPU training. At larger scale, keep writes distributed, partition the training data and read minibatches from storage. To assess unseen accounts, hold out account IDs as well as dates. No live service or production deployment is included.
