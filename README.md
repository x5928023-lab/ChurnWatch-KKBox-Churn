# ChurnWatch: Distributed Customer Churn Prediction on KKBox

Big Data Analytics, Boston University 

ChurnWatch predicts which KKBox music-streaming subscribers will churn, using Apache Spark (PySpark) on Google Cloud Dataproc. The project contains an end-to-end feature pipeline, a **logistic regression written from scratch with PySpark RDD operations** (no `pyspark.ml` / `pyspark.mllib` estimator), and two tuned Spark MLlib tree models (Random Forest, GBT) for comparison.

## Data

Public data from the WSDM Cup 2018 / KKBox Churn Prediction Challenge on Kaggle:
https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge

Five files are used (30.6 GiB in total; `user_logs.csv` is 28.4 GiB):

| File | Use |
|---|---|
| `train_v2.csv` | Churn labels (970,960 users, 8.99% churn) |
| `transactions.csv` | Subscription and payment features |
| `transactions_v2.csv` | Read, but removed by the cutoff filter (see below) |
| `user_logs.csv` | Listening features |
| `members_v3.csv` | Member and tenure features |

The data files are not stored in this repository. Download them from Kaggle and place them in the folder given by `DATA_URI` in the notebook.

**Prediction point:** 2017-03-01. Every feature uses records dated before this day. `user_logs_v2.csv` contains March activity, so it is not used.

## Repository contents

| File | Description |
|---|---|
| `ChurnWatch_Integrated_cloud_full.ipynb` | Full pipeline, executed on 100% of the data on Dataproc (outputs included) |
| `ChurnWatch_Integrated_cloud_pilot.ipynb` | Same code run on a 10% sample (pilot) |
| `*.csv`, `model_config.json` | Output files of the full run (listed below) |
| `*.png` | Figures of the full run (listed below) |

The two notebooks contain identical code. They differ only in the first setting `RUN_MODE`.

## Requirements

- Python 3, Apache Spark 3.5.3 (PySpark 3.5.3)
- `pandas`, `numpy`, `matplotlib`
- Tested on Linux (Google Cloud Dataproc image 2.3.39-debian12)

## How to run

### Option A: Google Cloud Dataproc (what we used)

1. Create a Dataproc cluster: 1 master + 3 workers (`n4d-standard-4`), image `2.3.39-debian12`, Spark 3.5.3, region `us-east4`. Open a Jupyter / PySpark notebook on the cluster.
2. Upload the five CSV files to `gs://<your-bucket>/churnwatch/raw/`.
3. Open `ChurnWatch_Integrated_cloud_full.ipynb`. In the first code cell, set `CLOUD_BUCKET = "<your-bucket>"`.
4. In the second code cell, choose `RUN_MODE`:
   - `"local"`: 1% of users
   - `"pilot"`: 10% of users
   - `"full"`: 100% of users
5. Run all cells in order (Run All). The full run takes about 11.6 minutes on this cluster.
6. Delete the cluster when you are finished, to avoid charges.

Results are written to `gs://<your-bucket>/churnwatch/integrated/<RUN_MODE>/outputs/` and the processed feature table to `.../processed/`.

### Option B: Local machine (small sample only)

1. Install PySpark 3.5.3, pandas, numpy and matplotlib.
2. Put the five CSV files in the same folder as the notebook.
3. In the first code cell, set `CLOUD_BUCKET = None` (this selects `local[2]`, 2 GB driver memory).
4. Keep `RUN_MODE = "local"` (1% sample) and run all cells. The full 28 GB log file is too large for a normal laptop; use the cloud for `pilot` and `full`.

## Pipeline overview

1. **Labels and split.** Users are split 70/15/15 (train / validation / test) with a deterministic `xxhash64` hash of the user id, so the same user is always in the same split in every run mode.
2. **Cleaning and audit.** Deduplication with Spark window functions; assertions confirm that no record after the cutoff is used.
3. **Features (39 shared).** 30 listening features (7, 14 and 30-day windows), 5 transaction features, and 4 member features. The linear model adds two expiry indicators (41 features).
4. **Manual logistic regression.** Block-wise NumPy gradients in `mapPartitions`, `treeAggregate(depth=2)`, class-weighted cross-entropy, L2 gradient clipping (5.0), logit clamping, and learning-rate halving when a step increases the loss. Train-only signed log1p and min-max scaling.
5. **MLlib models.** Random Forest and GBT with a validation grid search (6 settings each), class weights, and validation-based threshold selection.
6. **Evaluation on the test set.** Accuracy, precision, recall, F1, ROC-AUC, Lift@Top 5%, confusion matrices, and feature importance, against a majority-class baseline.

## Main results (full run, held-out test set of 145,558 users)

| Model | ROC-AUC | F1 | Precision | Recall | Lift@5% |
|---|---|---|---|---|---|
| Majority baseline | 0.5000 | 0.0000 | 0.0000 | 0.0000 | n/a |
| Manual LR (from scratch) | 0.8349 | 0.4929 | 0.4072 | 0.6243 | 6.90 |
| Random Forest | 0.8747 | 0.5644 | 0.6122 | 0.5235 | 8.23 |
| GBT | 0.8883 | 0.5947 | 0.6307 | 0.5626 | 8.80 |

The manual LR stopped at its 300-iteration cap (loss 0.6931 to 0.4957, gradient norm 0.016) without meeting the 1e-4 stopping criterion, so we do not call it converged. The most important features in the tree models are `is_auto_renew` and `days_to_expiry`; the 30 listening features carry about 4.5% of the importance.

## Output files (full run)

The following files in the repository root are the outputs of the full run:

- `model_performance.csv`: final test metrics for all models
- `default_model_comparison_val.csv`: weighted vs. unweighted default models on the validation set
- `rf_tuning.csv`, `gbt_tuning.csv`: hyperparameter search results
- `rf_thresholds.csv`, `gbt_thresholds.csv`, `lr_thresholds.csv`: validation threshold sweeps
- `feature_importance.csv`: feature importance of the tree models
- `lr_loss_history.csv`: training loss, gradient norm and learning rate of the manual LR at each iteration
- `expiry_diagnostic.csv`: subscription expiry audit
- `model_config.json`: configuration, parameters and execution times

Figures (300 DPI PNG): `churn_distribution.png`, `listening_duration_sample.png`, `song_completion_sample.png`, `manual_lr_loss.png`, `default_models_validation.png`, `confusion_Manual_LR.png`, `confusion_Tuned_Weighted_Random_Forest.png`, `confusion_Tuned_Weighted_GBT.png`, `feature_importance_top10.png`.

## Notes

- Code is in Python (PySpark). It is documented with markdown cells and comments in the notebook.
- The cluster cost grows quickly if it is left running. Always delete it when you are done.
