import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from xgboost import XGBRegressor
import optuna

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
)


from my_ts_library import (
    plot_daily_pattern_with_boxplot,
    plot_weekly_pattern_with_boxplot,
    plot_monthly_pattern_with_boxplot,
    plot_histogram_boxplot,
    series_decomposition,
    rolling_mean_variance,
    series_FFT,
    stationary_analysis_ACF_PACF,
    stationary_statistical_test_analysis,
)

from data_preprocessing import missing_values_analysis
from sympy import series



# ==================================================================
def optuna_xgb_loss_function(trial):  # OK

    # Hyperparameter value generation by trial.suggest_
    xgb_params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 800),
        "max_depth": trial.suggest_int("max_depth", 2, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "reg:squarederror",  # Regression with squared-error loss
        "random_state": 42,  # Reproducibility
        "n_jobs": -1,  # Use all available CPU cores
    }

 
    # Time-series cross-validation
    ts_cross_val = TimeSeriesSplit(
        n_splits=5  # n_split=n_iterations #TODO: introduce a settable variable for number of split
    )  
    # the number of samples in each block is about N_tot/(n_split+1)
    fold_errors_list = []

    for train_idexes, valid_indexes in ts_cross_val.split(X_train_valid):

        X_fold_train = X_train_valid.iloc[train_idexes]  # OK
        y_fold_train = y_train_valid.iloc[train_idexes]  # OK

        X_fold_valid = X_train_valid.iloc[valid_indexes]  # OK
        y_fold_valid = y_train_valid.iloc[valid_indexes]  # OK

        # Model construction:
        xgb_model = XGBRegressor(
            **xgb_params,  # to unpack the content of the dictionary params
        )

        # model training:
        xgb_model.fit(X_fold_train, y_fold_train)

        # Forecast in the validation dataset:
        xgb_1step_forecast_valid = xgb_model.predict(X_fold_valid)

        # Calculate RMSE
        rmse = np.sqrt(mean_squared_error(y_fold_valid, xgb_1step_forecast_valid))

        fold_errors_list.append(rmse)

    # Return average validation error
    return np.mean(fold_errors_list)


# ==============================================================================


figures_folder_path = "figures/"

# delete old plots:
for file in os.listdir(figures_folder_path):
    if file.endswith((".png", ".jpg", ".jpeg", ".html")):
        os.remove(os.path.join(figures_folder_path, file))

# DATA LOADING:
data_df = pd.read_csv("data/EirGrid_data.csv")

# Convert datetime column to Pandas datetime
data_df["datetime"] = pd.to_datetime(data_df["datetime"], format="%Y-%m-%d %H:%M:%S")

# Sort chronologically
data_df = data_df.sort_values(by="datetime")

# Set datetime as index
data_df = data_df.set_index("datetime")


print(data_df.head(20))


# DATA IMPUTATITION (just to make it work !!!!!!):
imputation_method = "linear"  # TODO: chamge to avoid leakage form the future
data_df_imputed = data_df.copy()
data_df_imputed["actual_generation_mw"] = data_df_imputed[
    "actual_generation_mw"
].interpolate(method=imputation_method)

df_features = pd.DataFrame(
    {
        "target": data_df_imputed["actual_generation_mw"],
        # Lag features:
        "lag_1": data_df_imputed["actual_generation_mw"].shift(1),
        "lag_2": data_df_imputed["actual_generation_mw"].shift(2),
        "lag_3": data_df_imputed["actual_generation_mw"].shift(3),
        "lag_4": data_df_imputed["actual_generation_mw"].shift(4),
        # Daily and weekly lags:
        "lag_day": data_df_imputed["actual_generation_mw"].shift(4 * 24),
        "lag_week": data_df_imputed["actual_generation_mw"].shift(4 * 24 * 7),
    },
    index=data_df_imputed.index,
)

# Calendar features:
df_features["hour"] = df_features.index.hour
df_features["day_of_week"] = df_features.index.dayofweek
df_features["day_of_month"] = df_features.index.day
df_features["month"] = df_features.index.month
df_features["quarter"] = df_features.index.quarter
df_features["is_weekend"] = (df_features.index.dayofweek >= 5).astype(int)

# cyclical represenation features:
df_features["hour_sin"] = np.sin(2 * np.pi * df_features.index.hour / 24)
df_features["hour_cos"] = np.cos(2 * np.pi * df_features.index.hour / 24)
df_features["dow_sin"] = np.sin(2 * np.pi * df_features.index.dayofweek / 7)
df_features["dow_cos"] = np.cos(2 * np.pi * df_features.index.dayofweek / 7)

# Rolling features:
df_features["rolling_mean_day"] = (
    data_df_imputed["actual_generation_mw"]
    .shift(1)  # important to avoid data leakage !!!
    .rolling(window=4 * 24)
    .mean()
)
df_features["rolling_std_day"] = (
    data_df_imputed["actual_generation_mw"]
    .shift(1)  # important to avoid data leakage !!!
    .rolling(window=4 * 24)
    .std()
)
df_features["rolling_mean_week"] = (
    data_df_imputed["actual_generation_mw"]
    .shift(1)  # important to avoid data leakage !!!
    .rolling(window=4 * 24 * 7)
    .mean()
)
df_features["rolling_std_week"] = (
    data_df_imputed["actual_generation_mw"]
    .shift(1)  # important to avoid data leakage !!!
    .rolling(window=4 * 24 * 7)
    .std()
)

df_features = df_features.dropna()

print(df_features.head(20))

with open("outputs/df_features_head.txt", "w") as f:
    f.write(df_features.head(1000).to_string())






#######################################################################
#######################################################################
#######################################################################
#######################################################################


X = df_features.drop(columns=["target"])
y = df_features["target"]


# ============================================================
# TRAIN-VALIDATION and TEST SPLIT

train_data_percentage = 0.80  # Training percentage
split_index = int(len(df_features) * train_data_percentage)

X_train_valid = X.iloc[:split_index]  # OK
y_train_valid = y.iloc[:split_index]  # OK

X_test = X.iloc[split_index:]  # OK
y_test = y.iloc[split_index:]  # OK


# ============================================================
# OPTUNA HYPERPARAMETER OPTIMISATION

study = optuna.create_study(
    direction="minimize", sampler=optuna.samplers.TPESampler(seed=42)
)

study.optimize(optuna_xgb_loss_function, n_trials=100)

print("\n\nOptuna XGBoost best RMSE:", study.best_value)
print("\nOptuna XGBoost best parameters:", study.best_params)


# ============================================================
# TRAIN FINAL MODEL WITH BEST PARAMETERS

best_xgb_model = XGBRegressor(
    **study.best_params,  # to unpack the dictionary
    objective="reg:squarederror",  # TODO: create a setting variable for the used metric
    random_state=42,
    n_jobs=-1
)

# model training: now the whole training-validation dataset is used:
best_xgb_model.fit(X_train_valid, y_train_valid)


# ============================================================
# FINAL EVALUATION ON UNSEEN TEST DATA

xgb_1step_forecast_test = best_xgb_model.predict(X_test)

test_rmse = np.sqrt(mean_squared_error(y_test, xgb_1step_forecast_test))

print("\n\n\nBest xgb model evaluated on test dataset:")
print("RMSE:", test_rmse)

