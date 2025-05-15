# LTA Discharge Ensemble ML — reproducibility package

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1davXrQOyFRHqtbzJr9h0evYuSIM-v9ol)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![DOI](https://img.shields.io/badge/DOI-10.3390%2Fw17142097-blue)](https://doi.org/10.3390/w17142097)

Companion code for:

> Neftissov A., Biloshchytskyi A., Kazambayev I., Dolhopolov S., Honcharenko T.
> **An Advanced Ensemble Machine Learning Framework for Estimating Long-Term
> Average Discharge at Hydrological Stations Using Global Metadata.**
> *Water* **2025**, *17*(14), 2097.
> https://doi.org/10.3390/w17142097

## What is in this folder

| File | Purpose |
|------|---------|
| `LTA_Discharge_Ensemble_ML.ipynb` | End-to-end, runnable notebook that reproduces the article's pipeline. |
| `build_notebook.py` | Script that regenerates the notebook from source (edit and re-run to customise). |
| `requirements.txt` | Minimum package set. |
| `README.md` | This file. |

## What the notebook does

1. Loads the `GRDC_Stations.csv` metadata export.
2. Performs exploratory data analysis (geographical distribution, record
   length, hydrological variable distributions, area–discharge power law,
   station quality tiers, Spearman correlations).
3. Cleans the dataset, log-transforms the target (`lta_discharge`) and
   engineers physical/geometric/temporal features.
4. Screens features with a Random Forest and keeps the top 30 plus a
   manually curated shortlist.
5. Trains seven baseline regressors — ElasticNet, Huber, Random Forest,
   Gradient Boosting, XGBoost, LightGBM, CatBoost.
6. Trains a custom deep neural network with residual connections and a
   dedicated pathway for the dominant predictor (catchment area),
   with hyperparameters tuned by Optuna (Bayesian TPE + median pruning).
7. Trains a 5-fold neural-network ensemble and a "boosted" neural network
   that consumes the best tree model's predictions as an extra feature.
8. Combines the three top scorers into a **meta-ensemble** whose weights
   are optimised with SLSQP to maximise training R².
9. Evaluates all models on a held-out 20 % test split (R², RMSE, MAE).
10. Interprets the best tree-based model with SHAP
    (bar plot, beeswarm, dependence plot, waterfall for an example station).

Reported result: **R² ≈ 0.954** on the held-out test set for the
meta-ensemble, against a 0.9 design target.

## How to run

### Option A — local

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab LTA_Discharge_Ensemble_ML.ipynb
```

### Option B — Google Colab

1. Open Colab and upload `LTA_Discharge_Ensemble_ML.ipynb`.
2. In the first cell, uncomment the `!pip install …` line.
3. Upload `GRDC_Stations.csv` via the left-hand file pane, then Run All.

A GPU runtime is **not** required. Optuna is off by default
(`RUN_OPTUNA = False`) so the notebook completes in a few minutes on CPU;
set it to `True` for a full hyperparameter search (~30–60 min on CPU).

## Getting the data

The only input is **`GRDC_Stations.csv`** — the Station Catalogue export
from the [Global Runoff Data Centre](https://www.bafg.de/GRDC/EN/Home/homepage_node.html)
(Federal Institute of Hydrology, Koblenz, Germany).

Access is free after registration:
https://portal.grdc.bafg.de/applications/public.html?publicuser=PublicUser

Expected columns used by the notebook:

`grdc_no, wmo_reg, sub_reg, country, lat, long, area, altitude,
t_start, t_end, t_yrs, d_start, d_end, d_yrs, d_miss, lta_discharge,
r_volume_yr, r_height_yr`.

## Deterministic runs

The notebook sets NumPy and TensorFlow seeds to `42` and uses
`random_state=42` throughout. Exact numerical agreement with the paper
depends on library versions (`tensorflow`, `xgboost`, `lightgbm`,
`catboost`) and on whether `RUN_OPTUNA` is enabled.

## Licence

Code is released under the same Creative Commons Attribution 4.0
International (CC BY 4.0) licence as the article. Please cite the paper
when reusing any part of the pipeline.

## Contact

Issues or pull requests welcome. For questions about the scientific
content, see the corresponding author contact in the article metadata.
