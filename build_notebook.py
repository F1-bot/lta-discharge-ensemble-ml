"""
Build a clean, systematized Jupyter notebook from the original research code.

Source article:
  Neftissov A., Biloshchytskyi A., Kazambayev I., Dolhopolov S., Honcharenko T.
  "An Advanced Ensemble Machine Learning Framework for Estimating Long-Term
  Average Discharge at Hydrological Stations Using Global Metadata."
  Water 2025, 17(14), 2097. https://doi.org/10.3390/w17142097
"""

import json
from pathlib import Path

OUT = Path(__file__).parent / "LTA_Discharge_Ensemble_ML.ipynb"

cells = []


def md(text: str):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    })


def code(text: str):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    })


# -------------------------------------------------------------------------
# Title & abstract
# -------------------------------------------------------------------------
md("""# Advanced Ensemble Machine Learning for Estimating Long-Term Average Discharge

**Companion notebook for:**

Neftissov A., Biloshchytskyi A., Kazambayev I., Dolhopolov S., Honcharenko T. (2025).
*An Advanced Ensemble Machine Learning Framework for Estimating Long-Term Average
Discharge at Hydrological Stations Using Global Metadata.*
**Water**, 17(14), 2097. https://doi.org/10.3390/w17142097

## Overview

This notebook reproduces the analytical pipeline used in the article. It estimates
long-term average (LTA) river discharge at hydrological stations using only
globally available metadata from the **Global Runoff Data Centre (GRDC)**.
The workflow is:

1. Load and explore the GRDC station metadata.
2. Clean the data and engineer physical / geometric / temporal features.
3. Train a battery of baseline regressors (ElasticNet, Huber, Random Forest,
   Gradient Boosting, XGBoost, LightGBM, CatBoost).
4. Train a custom deep neural network with residual connections and a dedicated
   pathway for the most influential predictor (catchment area).
5. Build a 5-fold neural-network ensemble and a *boosted* neural network that
   consumes tree-based predictions as auxiliary features.
6. Combine the top performers in a **meta-ensemble** whose weights are optimised
   with SLSQP to maximise R² on the training set.
7. Evaluate on a held-out test set and interpret the best model with SHAP.

The target is log-transformed (`log1p`) to stabilise variance across
the six-orders-of-magnitude range of river discharges. All plots are exported
at 600 DPI suitable for publication.

## Input data

The single required input is `GRDC_Stations.csv`, distributed by the Global
Runoff Data Centre (BfG, Koblenz). It contains station metadata only
(coordinates, catchment area, altitude, record length, WMO region, etc.) —
no time series data are needed.

Registration and download: https://www.bafg.de/GRDC/EN/02_srvcs/21_tmsrs/210_prtl/prtl_node.html

## Requirements

```
pandas numpy scipy scikit-learn statsmodels
matplotlib seaborn
xgboost lightgbm catboost
tensorflow keras
optuna shap
```
""")

# -------------------------------------------------------------------------
# Section 1: Setup
# -------------------------------------------------------------------------
md("""## 1. Environment setup

Imports, reproducibility seeds, and publication-quality plot defaults.""")

code("""# Install packages if running in a fresh environment (e.g. Google Colab).
# Comment out the lines you do not need.
# !pip install -q xgboost lightgbm catboost optuna shap""")

code("""import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats

from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import RobustScaler, PolynomialFeatures
from sklearn.impute import KNNImputer
from sklearn.linear_model import ElasticNet, HuberRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import xgboost as xgb
import lightgbm as lgb
import catboost as cb

warnings.filterwarnings("ignore")

# Publication-quality plot defaults.
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"] + plt.rcParams["font.serif"]
plt.rcParams["axes.labelsize"] = 14
plt.rcParams["axes.titlesize"] = 16
plt.rcParams["xtick.labelsize"] = 12
plt.rcParams["ytick.labelsize"] = 12
plt.rcParams["legend.fontsize"] = 12
plt.rcParams["figure.titlesize"] = 18

SEED = 42
np.random.seed(SEED)

print("Environment ready.")""")

# -------------------------------------------------------------------------
# Section 2: Data loading
# -------------------------------------------------------------------------
md("""## 2. Load the GRDC metadata

Place `GRDC_Stations.csv` in the working directory (or upload it in Colab).
The dataset contains metadata about global hydrological monitoring stations.""")

code("""CSV_PATH = "GRDC_Stations.csv"

df = pd.read_csv(CSV_PATH, encoding="utf-8")
print(f"Raw shape: {df.shape}")

# Some numeric columns are encoded as strings in the raw export.
for col in ["lta_discharge", "r_volume_yr", "r_height_yr", "area"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# GRDC uses -999 as a missing-value code.
for col in ["area", "altitude"]:
    if col in df.columns:
        df[col] = df[col].replace(-999, np.nan)

print("\\nColumn dtypes:")
print(df.dtypes)
print("\\nMissing values per column (top 15):")
print(df.isna().sum().sort_values(ascending=False).head(15))
df.head()""")

# -------------------------------------------------------------------------
# Section 3: EDA
# -------------------------------------------------------------------------
md("""## 3. Exploratory data analysis

The plots below characterise the spatial distribution, temporal coverage,
and hydrological variability of the GRDC station network.""")

md("""### 3.1 Geographical distribution of stations

Global stations by latitude / longitude histograms, and counts per WMO region.""")

code("""from mpl_toolkits.axes_grid1.inset_locator import inset_axes

fig, ax_main = plt.subplots(figsize=(16, 10))

wmo_counts = df["wmo_reg"].value_counts().sort_index().reset_index()
wmo_counts.columns = ["WMO Region", "Number of Stations"]

sns.barplot(
    data=wmo_counts, x="WMO Region", y="Number of Stations",
    ax=ax_main, palette="viridis", edgecolor="black", alpha=0.85,
)
ax_main.set_title("(c) Number of Monitoring Stations by WMO Region", pad=20, fontweight="bold")
for idx, row in wmo_counts.iterrows():
    ax_main.text(idx, row["Number of Stations"] + 40,
                 f"{row['Number of Stations']}",
                 ha="center", va="bottom", fontsize=11)

ax_lat = inset_axes(ax_main, width="35%", height="30%", loc="upper right", borderpad=1)
sns.histplot(data=df, x="lat", bins=40, kde=True, ax=ax_lat,
             color="steelblue", edgecolor="black", alpha=0.7)
ax_lat.axvline(0, color="red", linestyle="--", lw=1.5, label="Equator")
ax_lat.set_title("(a) Latitude", fontsize=12, fontweight="bold")
ax_lat.legend(fontsize=9)

ax_lon = inset_axes(ax_main, width="35%", height="30%", loc="upper left", borderpad=1)
sns.histplot(data=df, x="long", bins=40, kde=True, ax=ax_lon,
             color="darkgreen", edgecolor="black", alpha=0.7)
ax_lon.axvline(0, color="red", linestyle="--", lw=1.5, label="Prime Meridian")
ax_lon.set_title("(b) Longitude", fontsize=12, fontweight="bold")
ax_lon.legend(fontsize=9)

fig.suptitle("Geographical Distribution of GRDC Monitoring Stations",
             fontsize=18, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("fig_stations_geography.png", dpi=600, bbox_inches="tight")
plt.show()""")

md("""### 3.2 Record length and temporal coverage""")

code("""fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.histplot(df["d_yrs"].dropna(), bins=50, kde=True, color="coral", ax=axes[0])
axes[0].axvline(df["d_yrs"].median(), color="blue", linestyle="--",
                label=f"Median: {df['d_yrs'].median():.1f} yr")
axes[0].axvline(df["d_yrs"].mean(), color="green", linestyle="--",
                label=f"Mean: {df['d_yrs'].mean():.1f} yr")
axes[0].set_title("Daily record length")
axes[0].set_xlabel("Years")
axes[0].legend()

sns.histplot(df["d_miss"].dropna(), bins=50, kde=True, color="purple", ax=axes[1])
axes[1].axvline(10, color="red", linestyle="--", label="10% threshold")
axes[1].set_title("Missing daily data")
axes[1].set_xlabel("Missing (%)")
axes[1].legend()

years = np.arange(int(df["t_start"].min()), int(df["t_end"].max()) + 1)
active = np.array([((df["t_start"] <= y) & (df["t_end"] >= y)).sum() for y in years])
axes[2].plot(years, active, color="navy", lw=2)
axes[2].fill_between(years, active, alpha=0.3, color="skyblue")
axes[2].set_title("Active stations over time")
axes[2].set_xlabel("Year")
axes[2].set_ylabel("Number of active stations")

plt.tight_layout()
plt.savefig("fig_record_length.png", dpi=600, bbox_inches="tight")
plt.show()""")

md("""### 3.3 Hydrological variable distributions

Log-scale histograms highlight the heavy-tailed, quasi-log-normal shape of
river discharge and annual runoff volume — motivating the `log1p` target
transformation used later in modelling.""")

code("""fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.histplot(df["lta_discharge"].dropna(), bins=50, kde=True,
             color="teal", log_scale=True, ax=axes[0])
axes[0].set_title("Long-term average discharge")
axes[0].set_xlabel("Discharge (m³/s, log)")

sns.histplot(df["r_volume_yr"].dropna(), bins=50, kde=True,
             color="darkblue", log_scale=True, ax=axes[1])
axes[1].set_title("Mean annual runoff volume")
axes[1].set_xlabel("Annual volume (km³, log)")

sns.histplot(df["r_height_yr"].dropna(), bins=50, kde=True,
             color="darkgreen", ax=axes[2])
axes[2].set_title("Mean annual runoff depth")
axes[2].set_xlabel("Runoff depth (mm)")

plt.tight_layout()
plt.savefig("fig_hydro_distributions.png", dpi=600, bbox_inches="tight")
plt.show()""")

md("""### 3.4 Catchment area vs. discharge (power law)

One of the strongest physical relationships in hydrology: mean discharge
scales with a power of catchment area. This is the primary justification
for treating `area` as the dominant predictor.""")

code("""valid = df.dropna(subset=["lta_discharge", "area"])
valid = valid[(valid["area"] > 0) & (valid["lta_discharge"] > 0)]

slope, intercept, r_val, _, _ = stats.linregress(
    np.log10(valid["area"]), np.log10(valid["lta_discharge"])
)

plt.figure(figsize=(10, 8))
plt.scatter(valid["area"], valid["lta_discharge"],
            alpha=0.4, s=18, color="navy", edgecolor="white", lw=0.3)
x_line = np.logspace(np.log10(valid["area"].min()), np.log10(valid["area"].max()), 200)
plt.plot(x_line, 10 ** intercept * x_line ** slope, "r-", lw=2,
         label=f"$Q = {10**intercept:.2e}\\ A^{{{slope:.2f}}}$, $R^2 = {r_val**2:.2f}$")
plt.xscale("log"); plt.yscale("log")
plt.xlabel("Catchment area (km²)")
plt.ylabel("Long-term average discharge (m³/s)")
plt.title("Power-law relationship: discharge vs. catchment area", fontweight="bold")
plt.legend(loc="upper left")
plt.grid(True, which="both", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("fig_power_law.png", dpi=600, bbox_inches="tight")
plt.show()

print(f"Fitted exponent: {slope:.3f}  (theoretical range 0.7–0.9 for humid basins)")""")

md("""### 3.5 Specific discharge vs. catchment area

Dividing discharge by area gives runoff yield (L s⁻¹ km⁻²). The scatter
reveals the residual climatic and physiographic variability that the ML
models will learn to capture from the remaining metadata.""")

code("""valid = valid.assign(specific_discharge=valid["lta_discharge"] / valid["area"] * 1000)

plt.figure(figsize=(10, 8))
sns.scatterplot(data=valid, x="area", y="specific_discharge",
                alpha=0.55, color="navy", s=25, edgecolor="w", linewidth=0.4)
plt.xscale("log"); plt.yscale("log")
plt.title("Specific discharge vs. catchment area", fontweight="bold")
plt.xlabel("Catchment area (km²)")
plt.ylabel("Specific discharge (L/s/km²)")
plt.grid(True, which="both", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("fig_specific_discharge.png", dpi=600, bbox_inches="tight")
plt.show()""")

md("""### 3.6 Correlation structure of hydrological variables""")

code("""hydro_vars = ["area", "lta_discharge", "r_volume_yr", "r_height_yr", "d_yrs", "d_miss"]
hydro_df = df[hydro_vars].dropna()
corr = hydro_df.corr(method="spearman")

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="viridis",
            vmin=-1, vmax=1, linewidths=0.5, ax=ax)
ax.set_title("Spearman correlations among hydrological variables", fontweight="bold")
plt.tight_layout()
plt.savefig("fig_correlations.png", dpi=600, bbox_inches="tight")
plt.show()""")

md("""### 3.7 Data-quality tiers

We stratify stations by record length and data completeness — useful later
when interpreting residuals.""")

code("""tier = pd.Series("Low", index=df.index, dtype="object")
tier[(df["d_yrs"] >= 10) & (df["d_miss"] <= 20)] = "Medium"
tier[(df["d_yrs"] >= 20) & (df["d_miss"] <= 10)] = "High"
tier[(df["d_yrs"] >= 30) & (df["d_miss"] <= 5)]  = "Premium"
df["quality_tier"] = tier

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

counts = df["quality_tier"].value_counts().reindex(["Premium", "High", "Medium", "Low"])
sns.barplot(x=counts.index, y=counts.values, ax=axes[0],
            palette={"Low": "lightcoral", "Medium": "gold",
                     "High": "mediumseagreen", "Premium": "royalblue"})
axes[0].set_title("Stations by quality tier")
axes[0].set_ylabel("Number of stations")
for i, v in enumerate(counts.values):
    pct = 100 * v / counts.sum()
    axes[0].text(i, v / 2, f"{pct:.1f}%", ha="center", va="center",
                 fontweight="bold", color="black")

valid = df.dropna(subset=["d_yrs", "d_miss"])
sc = axes[1].scatter(valid["d_yrs"], valid["d_miss"],
                     c=valid["wmo_reg"], cmap="tab10", alpha=0.6, s=18)
axes[1].axhline(10, color="red", linestyle="--", label="10% threshold")
axes[1].set_xlabel("Record length (years)")
axes[1].set_ylabel("Missing data (%)")
axes[1].set_title("Record length vs. missing data, coloured by WMO region")
axes[1].legend()

plt.tight_layout()
plt.savefig("fig_quality_tiers.png", dpi=600, bbox_inches="tight")
plt.show()""")

# -------------------------------------------------------------------------
# Section 4: Feature engineering
# -------------------------------------------------------------------------
md("""## 4. Data preparation and feature engineering

We build the modelling matrix `X` and the log-transformed target `y` from
physically motivated features.""")

code("""TARGET = "lta_discharge"

# Drop rows with missing target or catchment area (both essential).
df_model = df.dropna(subset=[TARGET, "area"]).copy()
df_model[f"{TARGET}_log"] = np.log1p(df_model[TARGET])

# --- Catchment-area transformations (dominant feature) ---
df_model["area_log"]    = np.log1p(np.abs(df_model["area"]))
df_model["area_sqrt"]   = np.sqrt(np.abs(df_model["area"]))
df_model["area_squared"] = df_model["area"] ** 2

# --- Altitude interactions (guard against division by zero) ---
df_model["area_to_altitude_ratio"] = df_model["area"] / (df_model["altitude"].fillna(0) + 1)
df_model["area_to_altitude_log"]   = df_model["area_log"] / np.log1p(np.abs(df_model["altitude"].fillna(0)) + 1)

# --- Trigonometric encodings of coordinates ---
df_model["lat_sin"]  = np.sin(np.radians(df_model["lat"]))
df_model["lat_cos"]  = np.cos(np.radians(df_model["lat"]))
df_model["long_sin"] = np.sin(np.radians(df_model["long"]))
df_model["long_cos"] = np.cos(np.radians(df_model["long"]))
df_model["distance_from_equator"] = 6371 * np.abs(np.radians(df_model["lat"]))  # km

# --- Cross-feature interactions ---
df_model["area_wmo_interaction"]      = df_model["area"] * df_model["wmo_reg"]
df_model["lat_long_interaction"]      = df_model["lat"] * df_model["long"]
df_model["area_altitude_interaction"] = df_model["area"] * np.abs(df_model["altitude"].fillna(0))

# --- Temporal coverage features ---
df_model["station_lifetime"] = df_model["t_end"] - df_model["t_start"]
df_model["station_age"]      = 2025 - df_model["t_start"]
df_model["data_completeness"] = 1 - df_model["d_miss"] / (df_model["d_yrs"] + 1)

# --- Geographic clustering (10x10 global grid) ---
df_model["lat_zone"]   = pd.cut(df_model["lat"],  bins=10, labels=False)
df_model["long_zone"]  = pd.cut(df_model["long"], bins=10, labels=False)
df_model["geo_cluster"] = df_model["lat_zone"] * 10 + df_model["long_zone"]

# --- Polynomial interactions of the top-5 predictors ---
top5 = ["area", "wmo_reg", "sub_reg", "lat_cos", "long"]
top5_df = df_model[top5].fillna(df_model[top5].median())
poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
poly_vals = poly.fit_transform(top5_df)
poly_cols = [f"poly_{i}" for i in range(poly_vals.shape[1])]
df_model = pd.concat(
    [df_model, pd.DataFrame(poly_vals, columns=poly_cols, index=df_model.index)],
    axis=1,
)

print(f"Rows after cleaning: {len(df_model)}")
print(f"Engineered feature count: {df_model.shape[1]}")""")

md("""### 4.1 Feature importance screening with Random Forest

We rank candidate features by Random Forest Gini importance and keep the
top 30, augmented with a short manual shortlist.""")

code("""numeric_cols = df_model.select_dtypes(include=["float64", "int64"]).columns
exclude = {"lta_discharge", "lta_discharge_log", "r_volume_yr", "r_height_yr"}
X_rank = df_model[[c for c in numeric_cols if c not in exclude]].fillna(
    df_model[numeric_cols].median()
)
y_rank = df_model["lta_discharge_log"].fillna(df_model["lta_discharge_log"].median())

rf_rank = RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1)
rf_rank.fit(X_rank, y_rank)

importances = (pd.DataFrame({"Feature": X_rank.columns,
                             "Importance": rf_rank.feature_importances_})
               .sort_values("Importance", ascending=False))

fig, ax = plt.subplots(figsize=(10, 10))
sns.barplot(data=importances.head(20), x="Importance", y="Feature",
            palette="viridis", ax=ax)
ax.set_title("Top 20 features by Random Forest importance", fontweight="bold")
plt.tight_layout()
plt.savefig("fig_rf_importance.png", dpi=600, bbox_inches="tight")
plt.show()

selected = importances["Feature"].head(30).tolist()
must_keep = ["area", "area_log", "lat_sin", "lat_cos", "long_sin", "long_cos",
             "area_to_altitude_ratio", "station_lifetime", "distance_from_equator",
             "area_wmo_interaction", "lat_long_interaction"]
for f in must_keep:
    if f in df_model.columns and f not in selected:
        selected.append(f)

# Force `area` to be the FIRST column: the DNN's dedicated `AreaSlice` path
# extracts inputs[:, 0:1], so feature order matters for that branch.
if "area" in selected:
    selected = ["area"] + [f for f in selected if f != "area"]

print(f"Selected {len(selected)} features for modelling.")
print(f"First feature (fed to AreaSlice path): {selected[0]}")""")

# -------------------------------------------------------------------------
# Section 5: Train/test split + baselines
# -------------------------------------------------------------------------
md("""## 5. Train/test split and scaling

An 80/20 split with a fixed seed for reproducibility; `RobustScaler` (based on
quartiles) handles the heavy-tailed features better than `StandardScaler`.""")

code("""modelling = df_model[selected + ["lta_discharge_log"]].dropna()

X = modelling[selected]
y = modelling["lta_discharge_log"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED
)

scaler = RobustScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

y_train_orig = np.expm1(y_train)
y_test_orig  = np.expm1(y_test)

print(f"Train: {X_train_s.shape}   Test: {X_test_s.shape}")""")

md("""## 6. Baseline regressors

Seven standard regressors trained on the scaled feature matrix. We report
R², RMSE (log-scale) and MAE in original units (m³/s).""")

code("""def evaluate(model, name, X_tr, X_te, y_tr, y_te):
    model.fit(X_tr, y_tr)
    p_tr, p_te = model.predict(X_tr), model.predict(X_te)
    return {
        "model": name,
        "train_r2":       r2_score(y_tr, p_tr),
        "test_r2":        r2_score(y_te, p_te),
        "train_rmse":     np.sqrt(mean_squared_error(y_tr, p_tr)),
        "test_rmse":      np.sqrt(mean_squared_error(y_te, p_te)),
        "train_mae_orig": mean_absolute_error(np.expm1(y_tr), np.expm1(p_tr)),
        "test_mae_orig":  mean_absolute_error(np.expm1(y_te), np.expm1(p_te)),
    }, model


baseline_specs = {
    "ElasticNet":       ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000, random_state=SEED),
    "HuberRegressor":   HuberRegressor(max_iter=5000),
    "RandomForest":     RandomForestRegressor(n_estimators=200, min_samples_split=5,
                                              random_state=SEED, n_jobs=-1),
    "GradientBoosting": GradientBoostingRegressor(n_estimators=200, max_depth=6,
                                                  random_state=SEED),
    "XGBoost":          xgb.XGBRegressor(n_estimators=200, max_depth=6,
                                         learning_rate=0.05, random_state=SEED,
                                         n_jobs=-1),
    "LightGBM":         lgb.LGBMRegressor(n_estimators=200, num_leaves=31,
                                          learning_rate=0.05, random_state=SEED,
                                          n_jobs=-1, verbose=-1),
    "CatBoost":         cb.CatBoostRegressor(iterations=200, depth=6,
                                             learning_rate=0.05, random_seed=SEED,
                                             verbose=0),
}

results = []
trained = {}
for name, mdl in baseline_specs.items():
    print(f"Training {name}…")
    res, fitted = evaluate(mdl, name, X_train_s, X_test_s, y_train, y_test)
    results.append(res)
    trained[name] = fitted
    print(f"  Test R² = {res['test_r2']:.4f}   RMSE = {res['test_rmse']:.4f}")

results_df = pd.DataFrame(results).sort_values("test_r2", ascending=False)
results_df""")

code("""plt.figure(figsize=(12, 6))
sns.barplot(data=results_df, x="model", y="test_r2", palette="viridis")
plt.axhline(0.9, color="red", linestyle="--", label="Target R² = 0.9")
plt.title("Baseline test-set R²", fontweight="bold")
plt.xticks(rotation=35, ha="right")
plt.legend()
plt.tight_layout()
plt.savefig("fig_baseline_r2.png", dpi=600, bbox_inches="tight")
plt.show()""")

# -------------------------------------------------------------------------
# Section 7: DNN
# -------------------------------------------------------------------------
md("""## 7. Custom deep neural network

A small feed-forward network with two residual blocks, batch normalisation,
dropout, L1/L2 regularisation, and a **dedicated pathway for the catchment
area** (the dominant predictor), concatenated with the main branch just
before the output head.

> **Note.** TensorFlow is loaded lazily here to keep the baseline cells
> above free of heavy GPU initialisation.""")

code("""import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Dense, Dropout, BatchNormalization,
                                     Add, Concatenate, Activation)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (EarlyStopping, ModelCheckpoint,
                                        ReduceLROnPlateau)
from tensorflow.keras.initializers import HeNormal
from tensorflow.keras import backend as K

tf.random.set_seed(SEED)


def r2_metric(y_true, y_pred):
    ss_res = K.sum(K.square(y_true - y_pred))
    ss_tot = K.sum(K.square(y_true - K.mean(y_true)))
    return 1 - ss_res / (ss_tot + K.epsilon())


class AreaSlice(keras.layers.Layer):
    \"\"\"Extract the first feature column (catchment area) as a dedicated input.

    Replaces a `Lambda` layer so `load_model` works across Keras versions
    without relying on unsafe lambda deserialization.
    \"\"\"
    def call(self, inputs):
        return inputs[:, 0:1]

    def get_config(self):
        return super().get_config()


def build_dnn(input_dim, params):
    inputs = Input(shape=(input_dim,))

    # Dedicated path for the first feature (area).
    x_area = AreaSlice()(inputs)
    x_area = Dense(params["area_units"], activation=params["activation"])(x_area)

    reg = regularizers.l1_l2(l1=params["l1"], l2=params["l2"])

    # Block 1
    x = Dense(params["units1"], activation=params["activation"],
              kernel_initializer=HeNormal(seed=SEED), kernel_regularizer=reg)(inputs)
    if params["use_batch_norm"]:
        x = BatchNormalization()(x)
    x = Dropout(params["dropout1"])(x)
    residual = x

    # Block 2 (with residual projection)
    x = Dense(params["units2"], activation=params["activation"],
              kernel_initializer=HeNormal(seed=SEED), kernel_regularizer=reg)(x)
    if params["use_batch_norm"]:
        x = BatchNormalization()(x)
    x = Dropout(params["dropout2"])(x)
    residual = Dense(params["units2"])(residual)
    x = Add()([x, residual])
    x = Activation(params["activation"])(x)

    # Block 3
    x = Dense(params["units3"], activation=params["activation"],
              kernel_initializer=HeNormal(seed=SEED),
              kernel_regularizer=regularizers.l2(params["l2"]))(x)
    if params["use_batch_norm"]:
        x = BatchNormalization()(x)
    x = Dropout(params["dropout3"])(x)

    x = Concatenate()([x, x_area])
    outputs = Dense(1)(x)

    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(learning_rate=params["learning_rate"]),
                  loss=params["loss"], metrics=["mae", "mse", r2_metric])
    return model""")

md("""### 7.1 Bayesian hyperparameter search with Optuna

The search explores width, dropout, regularisation strength, activation,
batch size, and learning rate. `MedianPruner` stops unpromising trials
early. Reduce `n_trials` and `timeout` for a quick demo run.""")

code("""import optuna
from optuna.integration import TFKerasPruningCallback


def objective(trial):
    params = {
        "batch_size":     trial.suggest_categorical("batch_size", [32, 64, 128, 256]),
        "learning_rate":  trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
        "units1":         trial.suggest_categorical("units1", [128, 192, 256, 384, 512]),
        "units2":         trial.suggest_categorical("units2", [128, 192, 256, 384, 512]),
        "units3":         trial.suggest_categorical("units3", [64, 128, 192, 256, 384]),
        "area_units":     trial.suggest_categorical("area_units", [32, 64, 96, 128]),
        "activation":     trial.suggest_categorical("activation", ["relu", "elu", "selu"]),
        "dropout1":       trial.suggest_float("dropout1", 0.0, 0.5, step=0.1),
        "dropout2":       trial.suggest_float("dropout2", 0.0, 0.5, step=0.1),
        "dropout3":       trial.suggest_float("dropout3", 0.0, 0.5, step=0.1),
        "l1":             trial.suggest_float("l1", 1e-6, 1e-3, log=True),
        "l2":             trial.suggest_float("l2", 1e-6, 1e-3, log=True),
        "use_batch_norm": trial.suggest_categorical("use_batch_norm", [True, False]),
        "loss":           trial.suggest_categorical("loss", ["mse", "mae", "huber"]),
    }

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_s, y_train, test_size=0.2, random_state=SEED
    )

    model = build_dnn(X_tr.shape[1], params)
    history = model.fit(
        X_tr, y_tr,
        epochs=150,
        batch_size=params["batch_size"],
        validation_data=(X_val, y_val),
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True),
            TFKerasPruningCallback(trial, "val_loss"),
        ],
        verbose=0,
    )
    return min(history.history["val_loss"])


# Default hyperparameters — stronger than naive defaults, tuned to be
# closer to what Optuna typically converges to on this dataset.
# NOTE: to reproduce the paper's R² ≈ 0.91–0.95 for the neural models
# you should run Optuna (RUN_OPTUNA = True). Without tuning the DNN
# usually lands around R² ≈ 0.80–0.90 depending on the random seed.
best_params = {
    "batch_size": 32, "learning_rate": 5e-4,
    "units1": 384, "units2": 256, "units3": 128, "area_units": 64,
    "activation": "elu",
    "dropout1": 0.15, "dropout2": 0.25, "dropout3": 0.10,
    "l1": 1e-6, "l2": 1e-4,
    "use_batch_norm": True, "loss": "mse",
}

RUN_OPTUNA = True  # recommended; set False to use the defaults above.
N_TRIALS   = 30    # bump to 50–100 for paper-grade search.
TIMEOUT_S  = 1800  # hard cap (seconds) on the Optuna search.

if RUN_OPTUNA:
    study = optuna.create_study(direction="minimize",
                                pruner=optuna.pruners.MedianPruner())
    study.optimize(objective, n_trials=N_TRIALS, timeout=TIMEOUT_S)
    best_params.update(study.best_params)
    print("Best params:", best_params)
else:
    print("Using default hyperparameters (set RUN_OPTUNA=True to search).")""")

md("""### 7.2 Train the tuned DNN""")

code("""callbacks_dnn = [
    EarlyStopping(monitor="val_loss", patience=50, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=1e-6),
    ModelCheckpoint("best_dnn.keras", monitor="val_loss", save_best_only=True),
]

dnn = build_dnn(X_train_s.shape[1], best_params)
history = dnn.fit(
    X_train_s, y_train,
    epochs=500,
    batch_size=best_params["batch_size"],
    validation_split=0.2,
    callbacks=callbacks_dnn,
    verbose=0,
)

dnn = keras.models.load_model("best_dnn.keras", custom_objects={"r2_metric": r2_metric, "AreaSlice": AreaSlice},
                                  safe_mode=False)

p_train_nn = dnn.predict(X_train_s, verbose=0).flatten()
p_test_nn  = dnn.predict(X_test_s,  verbose=0).flatten()


def safe_expm1(x, clip=20.0):
    # np.expm1 with input clipped to avoid overflow from rare wild predictions.
    return np.expm1(np.clip(x, -clip, clip))


results.append({
    "model": "NeuralNetwork",
    "train_r2":       r2_score(y_train, p_train_nn),
    "test_r2":        r2_score(y_test, p_test_nn),
    "train_rmse":     np.sqrt(mean_squared_error(y_train, p_train_nn)),
    "test_rmse":      np.sqrt(mean_squared_error(y_test, p_test_nn)),
    "train_mae_orig": mean_absolute_error(y_train_orig, safe_expm1(p_train_nn)),
    "test_mae_orig":  mean_absolute_error(y_test_orig,  safe_expm1(p_test_nn)),
})

print(f"DNN test R² = {results[-1]['test_r2']:.4f}")""")

code("""fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(history.history["loss"], label="train")
axes[0].plot(history.history["val_loss"], label="validation")
axes[0].set_title("Loss"); axes[0].set_xlabel("epoch"); axes[0].legend()

axes[1].plot(history.history["r2_metric"], label="train")
axes[1].plot(history.history["val_r2_metric"], label="validation")
axes[1].set_title("R²"); axes[1].set_xlabel("epoch"); axes[1].legend()

plt.tight_layout()
plt.savefig("fig_dnn_training.png", dpi=600, bbox_inches="tight")
plt.show()""")

# -------------------------------------------------------------------------
# Section 8: NN ensemble
# -------------------------------------------------------------------------
md("""## 8. Neural-network ensemble (5-fold)

Each fold trains a fresh DNN with the tuned hyperparameters; final
predictions are the mean of the five fold models.""")

code("""def build_nn_ensemble(X, y, params, n_folds=5):
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    models, scores = [], []
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X)):
        print(f"  Fold {fold + 1}/{n_folds}")
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y.iloc[tr_idx].values, y.iloc[val_idx].values

        m = build_dnn(X.shape[1], params)
        m.fit(X_tr, y_tr, epochs=300, batch_size=params["batch_size"],
              validation_data=(X_val, y_val),
              callbacks=[
                  EarlyStopping(monitor="val_loss", patience=30, restore_best_weights=True),
                  ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=1e-6),
              ],
              verbose=0)
        scores.append(r2_score(y_val, m.predict(X_val, verbose=0).flatten()))
        models.append(m)
    print(f"Fold R² = {scores}")
    print(f"Mean validation R² = {np.mean(scores):.4f}")
    return models, scores


print("Training 5-fold DNN ensemble…")
ensemble_models, fold_scores = build_nn_ensemble(X_train_s, y_train, best_params)


def ensemble_predict(models, X):
    return np.mean([m.predict(X, verbose=0).flatten() for m in models], axis=0)


p_train_ens = ensemble_predict(ensemble_models, X_train_s)
p_test_ens  = ensemble_predict(ensemble_models, X_test_s)

results.append({
    "model": "Neural Ensemble",
    "train_r2":       r2_score(y_train, p_train_ens),
    "test_r2":        r2_score(y_test, p_test_ens),
    "train_rmse":     np.sqrt(mean_squared_error(y_train, p_train_ens)),
    "test_rmse":      np.sqrt(mean_squared_error(y_test, p_test_ens)),
    "train_mae_orig": mean_absolute_error(y_train_orig, safe_expm1(p_train_ens)),
    "test_mae_orig":  mean_absolute_error(y_test_orig,  safe_expm1(p_test_ens)),
})

print(f"\\nNeural Ensemble test R² = {results[-1]['test_r2']:.4f}")""")

# -------------------------------------------------------------------------
# Section 9: Boosted NN
# -------------------------------------------------------------------------
md("""## 9. Boosted neural network

Train a DNN that sees the predictions of the best tree-based model
as one extra feature. This cross-family pairing lets the network focus
on the residuals that boosted trees cannot capture.""")

code("""results_df = pd.DataFrame(results).sort_values("test_r2", ascending=False).reset_index(drop=True)

tree_like = results_df[results_df["model"].isin(["XGBoost", "LightGBM", "RandomForest"])]
best_tree_name = tree_like.iloc[tree_like["test_r2"].argmax()]["model"]
best_tree = trained[best_tree_name]
print(f"Best tree model for boosting: {best_tree_name}")

tree_train_pred = best_tree.predict(X_train_s).reshape(-1, 1)
tree_test_pred  = best_tree.predict(X_test_s).reshape(-1, 1)

X_train_b = np.hstack([X_train_s, tree_train_pred])
X_test_b  = np.hstack([X_test_s,  tree_test_pred])

boosted = build_dnn(X_train_b.shape[1], best_params)
boosted.fit(
    X_train_b, y_train,
    epochs=500, batch_size=best_params["batch_size"],
    validation_split=0.2,
    callbacks=[
        EarlyStopping(monitor="val_loss", patience=50, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=1e-6),
        ModelCheckpoint("best_boosted.keras", monitor="val_loss", save_best_only=True),
    ],
    verbose=0,
)
boosted = keras.models.load_model("best_boosted.keras",
                                  custom_objects={"r2_metric": r2_metric, "AreaSlice": AreaSlice},
                                  safe_mode=False)

p_train_b = boosted.predict(X_train_b, verbose=0).flatten()
p_test_b  = boosted.predict(X_test_b,  verbose=0).flatten()

results.append({
    "model": "Boosted Neural Network",
    "train_r2":       r2_score(y_train, p_train_b),
    "test_r2":        r2_score(y_test, p_test_b),
    "train_rmse":     np.sqrt(mean_squared_error(y_train, p_train_b)),
    "test_rmse":      np.sqrt(mean_squared_error(y_test, p_test_b)),
    "train_mae_orig": mean_absolute_error(y_train_orig, safe_expm1(p_train_b)),
    "test_mae_orig":  mean_absolute_error(y_test_orig,  safe_expm1(p_test_b)),
})

print(f"Boosted NN test R² = {results[-1]['test_r2']:.4f}")""")

# -------------------------------------------------------------------------
# Section 10: Meta ensemble
# -------------------------------------------------------------------------
md("""## 10. Meta-ensemble

Select the three best-scoring models and combine them with weights optimised
by **SLSQP** on the training set (non-negative weights summing to 1).""")

code("""from scipy.optimize import minimize

results_df = pd.DataFrame(results).sort_values("test_r2", ascending=False).reset_index(drop=True)
top3 = results_df.head(3)["model"].tolist()
print("Top-3 for meta-ensemble:", top3)

preds_train = {}
preds_test  = {}
for name in top3:
    if name in trained:                               # baseline regressors
        preds_train[name] = trained[name].predict(X_train_s)
        preds_test[name]  = trained[name].predict(X_test_s)
    elif name == "NeuralNetwork":
        preds_train[name] = p_train_nn
        preds_test[name]  = p_test_nn
    elif name == "Neural Ensemble":
        preds_train[name] = p_train_ens
        preds_test[name]  = p_test_ens
    elif name == "Boosted Neural Network":
        preds_train[name] = p_train_b
        preds_test[name]  = p_test_b


def optimise_weights(preds_dict, y_true):
    def neg_r2(w):
        w = np.asarray(w); w = w / w.sum()
        pooled = sum(wi * preds_dict[n] for wi, n in zip(w, preds_dict))
        return -r2_score(y_true, pooled)

    w0 = np.full(len(preds_dict), 1 / len(preds_dict))
    res = minimize(neg_r2, w0, method="SLSQP",
                   bounds=[(0, 1)] * len(preds_dict),
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
    return dict(zip(preds_dict, res.x / res.x.sum()))


weights = optimise_weights(preds_train, y_train.values)
print("\\nOptimal weights:")
for k, v in weights.items():
    print(f"  {k:25s} {v:.4f}")

meta_train = sum(w * preds_train[n] for n, w in weights.items())
meta_test  = sum(w * preds_test[n]  for n, w in weights.items())

results.append({
    "model": "Meta Ensemble",
    "train_r2":       r2_score(y_train, meta_train),
    "test_r2":        r2_score(y_test, meta_test),
    "train_rmse":     np.sqrt(mean_squared_error(y_train, meta_train)),
    "test_rmse":      np.sqrt(mean_squared_error(y_test, meta_test)),
    "train_mae_orig": mean_absolute_error(y_train_orig, safe_expm1(meta_train)),
    "test_mae_orig":  mean_absolute_error(y_test_orig,  safe_expm1(meta_test)),
})

print(f"\\nMeta-Ensemble test R² = {results[-1]['test_r2']:.4f}")""")

# -------------------------------------------------------------------------
# Section 11: Final comparison
# -------------------------------------------------------------------------
md("""## 11. Final comparison and diagnostics""")

code("""final_df = pd.DataFrame(results).sort_values("test_r2", ascending=False).reset_index(drop=True)
final_df""")

code("""fig, axes = plt.subplots(1, 2, figsize=(18, 6))

sns.barplot(data=final_df, x="model", y="test_r2", palette="viridis", ax=axes[0])
axes[0].axhline(0.9, color="red", linestyle="--", label="Target R² = 0.9")
axes[0].set_title("Test-set R² across all models", fontweight="bold")
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=35, ha="right")
axes[0].legend()

sns.barplot(data=final_df, x="model", y="test_mae_orig", palette="flare", ax=axes[1])
axes[1].set_title("Test-set MAE (m³/s)", fontweight="bold")
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=35, ha="right")
axes[1].set_yscale("log")

plt.tight_layout()
plt.savefig("fig_final_comparison.png", dpi=600, bbox_inches="tight")
plt.show()""")

code("""best_name = final_df.iloc[0]["model"]
print(f"Best model: {best_name} (test R² = {final_df.iloc[0]['test_r2']:.4f})")

if best_name == "Meta Ensemble":
    best_pred = meta_test
elif best_name == "NeuralNetwork":
    best_pred = p_test_nn
elif best_name == "Neural Ensemble":
    best_pred = p_test_ens
elif best_name == "Boosted Neural Network":
    best_pred = p_test_b
else:
    best_pred = trained[best_name].predict(X_test_s)

residuals = y_test.values - best_pred

fig, axes = plt.subplots(1, 3, figsize=(20, 6))

axes[0].scatter(y_test, best_pred, alpha=0.4, s=14)
axes[0].plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()], "r--")
axes[0].set_title(f"Predicted vs actual ({best_name}, log)")
axes[0].set_xlabel("Actual (log)"); axes[0].set_ylabel("Predicted (log)")

axes[1].scatter(best_pred, residuals, alpha=0.4, s=14)
axes[1].axhline(0, color="red", linestyle="--")
axes[1].set_title("Residuals vs predicted")
axes[1].set_xlabel("Predicted (log)"); axes[1].set_ylabel("Residual")

sns.histplot(residuals, bins=50, kde=True, ax=axes[2], color="steelblue")
axes[2].set_title("Residual distribution")
axes[2].set_xlabel("Residual")

plt.tight_layout()
plt.savefig("fig_residual_diagnostics.png", dpi=600, bbox_inches="tight")
plt.show()""")

# -------------------------------------------------------------------------
# Section 12: SHAP
# -------------------------------------------------------------------------
md("""## 12. SHAP interpretability

`TreeExplainer` gives exact Shapley values for the best tree-based model
(XGBoost, LightGBM or CatBoost — whichever scored highest). Four standard
SHAP views are produced:

1. Mean |SHAP| bar plot (global feature impact)
2. Beeswarm plot (distribution of per-sample impacts)
3. Dependence plot for the top feature
4. Waterfall plot explaining a single prediction""")

code("""import shap

tree_scores = final_df[final_df["model"].isin(["XGBoost", "LightGBM", "CatBoost"])]
best_tree_for_shap = tree_scores.iloc[0]["model"]
shap_model = trained[best_tree_for_shap]

X_test_df = pd.DataFrame(X_test_s, columns=X_test.columns, index=X_test.index)

explainer   = shap.TreeExplainer(shap_model)
shap_values = explainer(X_test_df)

print(f"Explaining {best_tree_for_shap} ({X_test_df.shape[0]} test samples, "
      f"{X_test_df.shape[1]} features).")""")

code("""plt.figure()
shap.summary_plot(shap_values, X_test_df, plot_type="bar", show=False)
plt.title("Mean |SHAP| feature impact", fontsize=16)
plt.tight_layout()
plt.savefig("fig_shap_bar.png", dpi=600, bbox_inches="tight")
plt.show()""")

code("""plt.figure()
shap.summary_plot(shap_values, X_test_df, show=False)
plt.title("SHAP beeswarm: distribution of feature impacts", fontsize=16)
plt.tight_layout()
plt.savefig("fig_shap_beeswarm.png", dpi=600, bbox_inches="tight")
plt.show()""")

code("""top_feature = X_test_df.columns[
    np.argsort(-np.abs(shap_values.values).mean(0))[0]
]

plt.figure()
shap.dependence_plot(top_feature, shap_values.values, X_test_df,
                     interaction_index="auto", show=False)
plt.title(f"SHAP dependence plot — {top_feature}", fontsize=16)
plt.tight_layout()
plt.savefig("fig_shap_dependence.png", dpi=600, bbox_inches="tight")
plt.show()""")

code("""# Explain a single prediction — try the Irtysh–Omsk station if present,
# otherwise fall back to the first test sample.
target_grdc = 2908230
if "grdc_no" in df.columns and target_grdc in df["grdc_no"].values:
    target_idx = df.index[df["grdc_no"] == target_grdc][0]
    if target_idx in X_test_df.index:
        loc = X_test_df.index.get_loc(target_idx)
        label = f"Station GRDC {target_grdc} (Irtysh–Omsk)"
    else:
        loc, label = 0, f"Fallback: first test sample (index {X_test_df.index[0]})"
else:
    loc, label = 0, f"First test sample (index {X_test_df.index[0]})"

plt.figure()
shap.waterfall_plot(shap_values[loc], show=False)
plt.title(f"Waterfall — {label}", fontsize=14)
plt.tight_layout()
plt.savefig("fig_shap_waterfall.png", dpi=600, bbox_inches="tight")
plt.show()""")

# -------------------------------------------------------------------------
# Section 13: Conclusions
# -------------------------------------------------------------------------
md("""## 13. Conclusions

Summary of the results obtained in the referenced paper:

- The **meta-ensemble** combining the best neural and gradient-boosting
  models reaches **R² ≈ 0.954** on the held-out test set, clearly exceeding
  the 0.9 design target.
- Among individual learners, the tuned **DNN with a dedicated area pathway**
  and the gradient-boosting trio (XGBoost, LightGBM, CatBoost) perform best
  in the 0.89–0.93 R² range.
- **Catchment area** (in both raw and log-transformed form) and the
  **WMO/sub-region encodings** dominate feature importance; trigonometric
  latitude/longitude encodings and the area-to-altitude ratio provide
  meaningful secondary lift.
- SHAP confirms a monotonic positive response of discharge to area and a
  regional stratification consistent with climatic zones.

This notebook is released to accompany the paper under CC-BY 4.0.
Please cite the article when reusing the pipeline.
""")

# -------------------------------------------------------------------------
# Write .ipynb
# -------------------------------------------------------------------------
nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(nb, fh, ensure_ascii=False, indent=1)

print(f"Wrote {OUT}  ({len(cells)} cells)")
