# Discovering Customer Lifecycle States and Behavioral Drift for Early Churn Detection

> Fall 2026 Amazon 1B - Break Through Tech AI Studio

---

### 👥 **Team Members**

| Name                   | GitHub Handle         | Contribution                         |
| ---------------------- | --------------------- | ------------------------------------ |
| Cristian Pena          | @cpena-estrada        | Data Engineering, Backend, Pandas    |
| Addrita Biswas         | @addritab             | Web Design/Web Development, AI/ML    |
| Ashley Cruz Lopez      | @ashleyycruz          | Python/Full Stack, AI/ML integration |
| Medelen Nguyen         | @medelennn24          | Python, Pandas, Sklearn, R           |
| Harshal Patel          | @Hersh3y              | Python, Applied AI, Backend Dev      |
| Joshua Stewart-Roberts | @jroberts2605         | R, Java, Python                      |
| Dayana Pascual Sanchez | @dayanapascualsanchez | Python, Java, & AI/ML                |

---

## Project Highlights

- Building an early-warning system using the public Online Retail II transaction dataset.
- Defining churn at each month-end snapshot as no purchase in the following 90 days; snapshots without a fully observed future window are excluded.
- Creating a complete customer-month panel with zero-purchase months and backward-looking 30-, 60-, and 90-day behavior features.
- Comparing four tuned tabular classifiers with a custom 1D CNN and a GRU using chronological evaluation.

## Project Structure

```text
├── app.py                         # Streamlit dashboard entry point
├── app_data.py                    # Dashboard data loading and preparation
├── customer_detail.py             # Customer profile views
├── app.css                        # Dashboard styling
├── data/                          # Raw data, generated features, scores, and models
├── notebooks/                     # Data preparation, modeling, and analysis notebooks
├── requirements.txt               # Modeling dependencies
├── requirements-app.txt           # Dashboard dependencies
├── Challenge-Project-Overview.md  # Challenge background
└── Getting-Started-for-Fellows.md # Fellow onboarding guidance
```

## Setup and Installation

**1. Clone the repository**

```bash
git clone https://github.com/Break-Through-Tech/Amazon-1B-discovering-customer-lifecycle-states-and-behavioral-drift-for-early-churn-detection
cd Amazon-1B-discovering-customer-lifecycle-states-and-behavioral-drift-for-early-churn-detection
```

**2. Create and activate a virtual environment**

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Access the dataset**

The raw dataset is included at [`data/online_retail_ii.parquet`](data/online_retail_ii.parquet):

```python
import pandas as pd

df = pd.read_parquet('data/online_retail_ii.parquet')
```

The source is the [Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online%2Bretail%2Bii) from the UCI Machine Learning Repository.

**5. Run the modeling workflow**

Data paths in every notebook are relative to the repository root (for example `data/features_and_label.parquet`). Each notebook's first cell switches to the repository root if Jupyter or VS Code starts it inside `notebooks/`, so they run from either location. Run these notebooks in order:

1. [`notebooks/01_outliers.ipynb`](notebooks/01_outliers.ipynb) prepares purchase transactions and writes `data/outliers_handled.parquet`.
2. [`notebooks/03_features_and_label.ipynb`](notebooks/03_features_and_label.ipynb) builds the customer-month panel and writes `data/features_and_label.parquet`.
3. [`notebooks/08_drift_features_monthly.ipynb`](notebooks/08_drift_features_monthly.ipynb) sections 1–4 build per-customer-month behavioral drift features and write `data/drift_features_monthly.parquet`.
4. [`notebooks/06_model_training.ipynb`](notebooks/06_model_training.ipynb) tunes tabular models, benchmarks CNN/GRU sequence models on a later-month holdout, builds lifecycle-state features (K-Means fit on training months), and saves `data/lifecycle_features.parquet` and `data/tuned_models.joblib`.
5. Rerun [`notebooks/08_drift_features_monthly.ipynb`](notebooks/08_drift_features_monthly.ipynb): section 5 retrains the tuned models on the original features, then with drift features, then with lifecycle states added, and compares them on the held-out months.
6. [`notebooks/10_risk_scoring_and_summaries.ipynb`](notebooks/10_risk_scoring_and_summaries.ipynb) refits the tuned XGBoost on 90-day and drift-change features, explains it with SHAP, writes the scoring table `data/risk_scores.parquet` (probability, lifecycle state, top SHAP reasons, drift values), measures the early-warning horizon, and generates template-based risk summaries in `data/risk_summaries.parquet`.

[`notebooks/09_clustering.ipynb`](notebooks/09_clustering.ipynb) explores the lifecycle-state clustering methods (HDBSCAN, K-Means, Gaussian Mixture). The other notebooks provide separate standardization, EDA, and visualization work.

On macOS, XGBoost needs the OpenMP runtime: run `brew install libomp` once if importing `xgboost` fails with a `libomp.dylib` error. The modeling path reads `outliers_handled.parquet` directly; rerun notebook 03 whenever feature or label logic changes.

## Run the Streamlit dashboard

Run these commands in a Python virtual environment from the repository root.

```bash
python -m pip install -r requirements-app.txt
python -m streamlit run app.py
```

The dashboard opens to the August 2011 customer risk overview. Choose a snapshot from April through August 2011, filter the customer directory by risk level or lifecycle state, and select a row to inspect that customer. The **Customer explorer** also supports searching by customer ID. Each profile includes a risk history through the selected month, purchase activity, and the saved explanation of the model score.

The app reads `data/risk_scores.parquet`, `data/risk_summaries.parquet`, and `data/features_and_label.parquet` from this repository. The modeling workflow below reproduces these historical inputs.

---

## Project Overview

This Fall 2026 Break Through Tech AI Studio project aims to give businesses an early warning when customers may stop purchasing. Using historical e-commerce transactions, the team builds monthly customer snapshots, predicts whether each customer will make no purchase in the following 90 days, and examines behavioral drift and lifecycle states to help explain changing risk.

Earlier identification of at-risk customers can help a business prioritize retention outreach and investigate changes in purchasing behavior before relationships are lost. The project evaluates how well its models identify churn while balancing missed churners against false alarms; it does not measure the effectiveness or cost of a retention campaign.

## Data Exploration

The source is the public [Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online%2Bretail%2Bii) from the UCI Machine Learning Repository. The included raw Parquet file contains 1,067,371 transaction-line records and eight columns: invoice, stock code, description, quantity, invoice date, price, customer ID, and country. The project derives cleaned transactions and customer-month feature, lifecycle, and risk-scoring tables from this data.

The current cleaned purchase input contains 776,591 rows from December 2009 through December 9, 2011. Notebook 03 builds 75,255 customer-month snapshots for 5,224 customers from December 2009 through August 2011; later snapshots are excluded because their full 90-day label windows are not observable.

The saved modeling table has 25 predictors, including order count, spend, quantity, and unique products over trailing 30-, 60-, and 90-day windows, recency, first-month status, and 30-day behavior changes. Customers remain in the panel during months with no purchases. Predictors use transactions strictly before the next month starts.

The labeled table's overall churn rate is 57.86%. Churn prevalence varies by snapshot month, so evaluation uses a chronological split rather than a random row split.

## Model Development

Notebook 06 compares logistic regression, random forest, histogram gradient boosting, and XGBoost. Randomized search selects accuracy on four expanding-window folds; the latest 20% of distinct months are held out. Training snapshots whose 90-day label windows overlap a validation or test boundary are purged. A custom 1D CNN and a GRU process six-month customer histories using the same purged training period. The sequence models are fixed-epoch exploratory baselines and are not hyperparameter-tuned.

Because missing a churner is costly, the notebook reports an accuracy-oriented threshold and a separate tabular threshold selected for zero false negatives on out-of-fold training predictions. That threshold does not guarantee zero false negatives on future data. Evaluation includes accuracy, precision, recall, F1, ROC-AUC, PR-AUC, and false-negative counts.

## Review Notes and Branch Summary

This branch consolidates the churn-modeling cleanup and review work completed for the project. The key updates are:

- [README.md](README.md) was rewritten to reflect the actual churn-detection workflow, the model benchmark setup, and the current project status instead of placeholder content.
- [notebooks/03_features_and_label.ipynb](notebooks/03_features_and_label.ipynb) was finalized to build the customer-month feature panel, define the 90-day churn label, and save the model-ready parquet used by the training notebook.
- [notebooks/06_model_training.ipynb](notebooks/06_model_training.ipynb) now contains the full workflow for chronological splits, temporal cross-validation, tuned tabular classifiers, threshold selection, and the custom CNN/GRU benchmark.
- [data/features_and_label.parquet](data/features_and_label.parquet) was regenerated so the saved feature table matches the final notebook logic and model input schema.
- [requirements.txt](requirements.txt) was updated to include PyTorch for the sequence-model benchmark.
- A stale failed notebook cell was removed so the notebook execution history reflects the valid final workflow rather than an earlier interrupted run.

This work is intentionally staged on a review branch before merging into the main branch. The goal is to let teammates inspect the churn logic, feature engineering, and notebook outputs before the project is considered final.

## Results and Key Findings

On the held-out later months with the 90-day purge, the custom 1D CNN scored 75.3% accuracy, 75.0% precision, and 91.4% recall at threshold 0.50, with 1,360 false negatives. The GRU scored 75.4% accuracy, 75.0% precision, and 91.7% recall, with 1,311 false negatives. These are exploratory fixed-epoch results.

Among tuned tabular models at threshold 0.50, random forest scored 74.1% accuracy and 91.0% recall, with 1,435 false negatives; XGBoost scored 74.2% accuracy and 90.8% recall, with 1,461 false negatives. The accuracy-selected XGBoost threshold of 0.430 scored 72.6% accuracy and 95.9% recall, with 654 false negatives.

The XGBoost threshold selected for zero false negatives in purged training cross-validation produced zero false negatives on this test period, but its 0.035 threshold classified every test customer as churn-risk: accuracy and precision were both 63.3%. This illustrates the tradeoff between avoiding missed churn and limiting false alarms. Rerun notebook 06 after changing features, labels, dependencies, or the data split.

**Do drift and lifecycle features help?** Notebook 08 section 5 retrains the four tuned tabular models, with the same hyperparameters, on three feature sets and scores them on the same held-out months. Adding behavioral drift features raised ROC AUC for every model, by +0.007 to +0.010 (XGBoost 0.784 to 0.792), and the gain held in all 5 held-out months. XGBoost's false negatives fell from 1,461 to 1,310. Adding lifecycle states on top of drift changed ROC AUC by less than 0.001, because the states summarize the same drift inputs. Lifecycle states are therefore kept as an explanation layer rather than a predictor.

**Explanations, early warning and risk summaries.** Notebook 10 explains a 13-feature XGBoost model (90-day features plus drift changes) that matches the full model's held-out ROC AUC (0.791 vs 0.792). The strongest SHAP drivers are orders in the last 90 days, days since the last purchase, share of new products, and 90-day spend. Of 1,726 churn events with a last purchase in Apr–Aug 2011, the model warned about 69.2% before their churn date (last purchase + 90 days). The median warning came 82 days (about 12 weeks) ahead; this is a lower bound, because over half the warnings were already active in the first held-out month. Lifecycle states, by contrast, warn about almost no one ahead of time, since "Went quiet" and "Inactive" require about 3 months of silence. Each held-out customer-month has a plain-English risk summary built only from its scoring-table row.

## Next Steps

- Tune the sequence models and assess them on additional future periods.
- Validate the zero-false-negative operating point on additional time periods; zero misses on one holdout is not a guarantee of future performance.
- Continue customer-level behavior and lifecycle-state analysis, then add explainability.
- Treat 90% accuracy as an aspiration, not an achieved result; evaluate it alongside recall and false-negative counts.

## License

This project is licensed under the [MIT License](LICENSE).

## References

- [Online Retail II dataset, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/502/online%2Bretail%2Bii)

## Acknowledgements

Thank the Challenge Advisor, AI Studio Coach, and others who supported the project.
