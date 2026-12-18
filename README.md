# City Hotel Booking Demand: Regression, Classification, and Clustering

**CSE382 – Introduction to Machine Learning** · Ain Shams University, ICHEP
**Milestone 2 – Final Submission**

| Submission Metadata | |
|---|---|
| GitHub Repository URL | [INSERT_GITHUB_URL] |
| Submitted Commit SHA | [INSERT_COMMIT_SHA] |

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [Repository Structure](#repository-structure)
4. [Setup](#setup)
5. [Running the Streamlit GUI](#running-the-streamlit-gui)
6. [Champion Models](#champion-models)
7. [Team](#team)

---

## Project Overview

This project analyzes City Hotel booking data and builds machine learning models for three tasks:

- **Regression:** predict the Average Daily Rate (`ADR`).
- **Classification:** predict whether a booking will be canceled (`IsCanceled`).
- **Clustering:** discover groups of similar bookings using pre-arrival information.

Supporting techniques include exploratory data analysis, dimensionality reduction (PCA, LDA), model evaluation, and hyperparameter tuning (including multi-objective Optuna NSGA-II for clustering). The final models are exposed through a multipage Streamlit GUI.

## Dataset

| Property | Value |
|---|---|
| File | `H2.csv` (City Hotel) |
| Size | 79,330 bookings, 31 source variables |
| Period | July 1, 2015 – August 31, 2017 |
| Authors | António, Almeida, & Nunes (2019) |
| Dataset mirror | https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv |
| Original article (Data in Brief) | https://doi.org/10.1016/j.dib.2018.11.126 |

`H2.csv` is used exclusively; it is **not** merged with `H1.csv`.

Processed datasets derived from it (in `data/`):

| File | Rows | Notes |
|---|---|---|
| `H2_clean.csv` | 53,035 | Deduplicated |
| `H2_clean_linearreg.csv` | 78,890 | Duplicates intact |

## Repository Structure

```text
City-Hotel-Booking/
├── app/                      # Multipage Streamlit GUI
│   ├── Home.py
│   ├── pages/
│   │   ├── 1_Classification.py
│   │   ├── 2_Regression.py
│   │   └── 3_Clustering.py
│   └── components/
│       └── plots.py
├── src/
│   ├── data/                 # EDA (eda.py)
│   ├── regression/           # Ridge (ridge/), XGBoost (xgb/), Random Forest (RF/),
│   │                         # SVR (SVR/), plus supplementary exploration notebooks
│   ├── classification/       # preprocessing.py, baseline_models/, tuned/, PCA/, LDA/
│   ├── clustering/           # preprocessing*.py, feature_audit.py, baseline_models/,
│   │                         # tuned/ (Optuna NSGA-II), evaluate_internal.py,
│   │                         # evaluate_posthoc.py
│   └── model_selection/      # Model loaders for the Streamlit app:
│                             # classification_models.py, regression_models.py,
│                             # clustering_models.py
├── data/                     # Raw H2.csv and processed datasets
├── artifacts/                # Saved models (git-ignored, see note below)
├── outputs/                  # Evaluation CSVs and figures (git-ignored)
├── tests/                    # Unit/E2E tests for Ridge and XGBoost
├── config.yaml
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

From the repository root, create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

> **Note:** make sure the following packages are installed: `streamlit`, `plotly`, `scikit-learn`, `xgboost`, `optuna`, `pandas`, `numpy`, `scipy`, `matplotlib`, `joblib`.

## Running the Streamlit GUI

Launch the app from the repository root:

```bash
python -m streamlit run app/Home.py
```

The sidebar provides three pages: **Classification**, **Regression**, and **Clustering**.

### Important: model artifacts

The trained models are stored as `artifacts/*.joblib`. Per course submission rules, `artifacts/` is **git-ignored and excluded from the submission ZIP**. To use live inference in the GUI, generate the artifacts locally first by running the training/tuning scripts under `src/regression/`, `src/classification/`, and `src/clustering/` (the loaders in `src/model_selection/` read the saved files from `artifacts/`). Without them, the GUI cannot load the models.

Evaluation CSVs and figures are likewise written to `outputs/` (git-ignored).

## Champion Models

| Task | Target | Champion Model | Setup | Key Results |
|---|---|---|---|---|
| **A – Regression** | `ADR` | Tuned **XGBoost** (`tree` profile) | 19 booking-time features; 62,662 train / 15,903 locked test | CV RMSE `14.856` · Test RMSE `14.515` · Test MAE `8.753` · Test R² `0.8526` |
| **B – Classification** | `IsCanceled` | Tuned **HistGradientBoostingClassifier** (original encoded features) | 21 booking-time features → 44 encoded; 42,428 train / 10,607 test | CV F1 `0.5774` · Test F1 `0.5876` · Recall `76.81%` · ROC-AUC `76.88%` |
| **C – Clustering (pre-arrival)** | none (unsupervised) | Tuned **K-Means** (`preprocessing4_pca`, `K=3`) | 53,035 deduplicated rows | Silhouette `0.1505` · DBI `2.2386` |

**Task C cluster profile (post-hoc):**

| Cluster | Share of bookings | Cancellation rate |
|---|---|---|
| 1 | 2.38% | 70.52% |
| 2 | 67.64% | 35.58% |
| 3 | 29.98% | 14.87% |

Cancellation rates are computed post-hoc for interpretation only; they are not used as a clustering input.

## Team

Developed by a team of six students for CSE382 – Introduction to Machine Learning.

| Name | Student ID |
|---|---|
| Hannah Hassan Ahmed | 24P0089 |
| Noreen Mohamed Tawfik | 24P0147 |
| Rawan Amin Mokhtar | 24P0148 |
| Ahmed Mohamed Mosaad Shata | 24P0272 |
| Mennatallah Emad Salah Aly | 24P0249 |
| Habiba Ahmedd Kotb | 24P0196 |

## Reference

António, N., Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41–49.