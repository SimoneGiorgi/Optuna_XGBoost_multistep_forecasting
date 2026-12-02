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


def optuna_xgb_loss_function(trial):

    xgb_params = {
        # Number and complexity of trees
        "n_estimators": trial.suggest_int(
            "n_estimators", 200, 1200
        ),
        "max_depth": trial.suggest_int(
            "max_depth", 2, 10
        ),

        # Learning rate
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.005, 0.3, log=True
        ),

        # Tree regularisation
        "min_child_weight": trial.suggest_int(
            "min_child_weight", 1, 20
        ),
        "gamma": trial.suggest_float(
            "gamma", 0.0, 5.0
        ),

        # Sampling
        "subsample": trial.suggest_float(
            "subsample", 0.6, 1.0
        ),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.6, 1.0
        ),

        # L1 and L2 regularisation
        "reg_alpha": trial.suggest_float(
            "reg_alpha", 1e-8, 10.0, log=True
        ),
        "reg_lambda": trial.suggest_float(
            "reg_lambda", 1e-3, 100.0, log=True
        ),

        # Other parameters
        "objective": "reg:squarederror",
        "random_state": 42,
        "n_jobs": -1,
    }




    # Time-series cross-validation
    ts_cross_val = TimeSeriesSplit(
        n_splits=10  # n_split=n_iterations #TODO: introduce a settable variable for number of split
    )
    # the number of samples in each block is about N_tot/(n_split+1)
    fold_errors_list = []

    for train_idexes, valid_indexes in ts_cross_val.split(X_train_val):

        X_fold_train = X_train_val.iloc[train_idexes]
        y_fold_train = y_train_val.iloc[train_idexes]

        X_fold_val = X_train_val.iloc[valid_indexes]
        y_fold_val = y_train_val.iloc[valid_indexes]

        # Model construction:
        xgb_model = XGBRegressor(
            **xgb_params,  # to unpack the content of the dictionary params
        )

        # model training:
        xgb_model.fit(X_fold_train, y_fold_train)

        # Forecast in the validation dataset:
        xgb_1step_forecast_val = xgb_model.predict(X_fold_val)

        # Calculate RMSE
        rmse = np.sqrt(mean_squared_error(y_fold_val, xgb_1step_forecast_val))

        fold_errors_list.append(rmse)

    # Return average validation error
    return np.mean(fold_errors_list)


# ==============================================================================

# SETTING:
figures_folder_path = "figures/"
outputs_folder_path = "outputs/"
optuna_on = False


#===========================================
# Delete old plots:
for file in os.listdir(figures_folder_path):
    if file.endswith((".png", ".jpg", ".jpeg", ".html")):
        os.remove(os.path.join(figures_folder_path, file))

# Delete old text fDles:
for file in os.listdir(outputs_folder_path):
    if file.endswith((".txt")):
        os.remove(os.path.join(outputs_folder_path, file))


df_ts_original = pd.read_csv("data/EirGrid_data.csv")

# Convert datetime column to Pandas datetime
df_ts_original["datetime"] = pd.to_datetime(
    df_ts_original["datetime"], format="%Y-%m-%d %H:%M:%S"
)

# Sort chronologically
df_ts_original = df_ts_original.sort_values(by="datetime")

# Set datetime as index
df_ts_original = df_ts_original.set_index("datetime")


# ==========================================================================
#  DATA IMPUTATION:
df_ts_imputed = df_ts_original.copy()
df_ts_imputed = df_ts_imputed.ffill()


# ===========================================================================
# FEATURE ENGINEERING:

df_features_imputed = pd.DataFrame(
    {
        "target": df_ts_imputed["actual_generation_mw"],
        # Lag features:
        "lag_1": df_ts_imputed["actual_generation_mw"].shift(1),
        "lag_2": df_ts_imputed["actual_generation_mw"].shift(2),
        "lag_3": df_ts_imputed["actual_generation_mw"].shift(3),
        "lag_4": df_ts_imputed["actual_generation_mw"].shift(4),
        # Daily and weekly lags:
        "lag_day": df_ts_imputed["actual_generation_mw"].shift(4 * 24),
        "lag_week": df_ts_imputed["actual_generation_mw"].shift(4 * 24 * 7),
    },
    index=df_ts_imputed.index,
)

# Calendar features:
df_features_imputed["hour"] = df_features_imputed.index.hour
df_features_imputed["day_of_week"] = df_features_imputed.index.dayofweek
df_features_imputed["day_of_month"] = df_features_imputed.index.day
df_features_imputed["month"] = df_features_imputed.index.month
df_features_imputed["quarter"] = df_features_imputed.index.quarter
df_features_imputed["is_weekend"] = (df_features_imputed.index.dayofweek >= 5).astype(
    int
)

# cyclical represenation features:
df_features_imputed["hour_sin"] = np.sin(
    2 * np.pi * df_features_imputed.index.hour / 24
)
df_features_imputed["hour_cos"] = np.cos(
    2 * np.pi * df_features_imputed.index.hour / 24
)
df_features_imputed["dow_sin"] = np.sin(
    2 * np.pi * df_features_imputed.index.dayofweek / 7
)
df_features_imputed["dow_cos"] = np.cos(
    2 * np.pi * df_features_imputed.index.dayofweek / 7
)

# Rolling features:
df_features_imputed["rolling_mean_day"] = (
    df_ts_imputed["actual_generation_mw"]
    .shift(1)  # important to avoid data leakage !!!
    .rolling(window=4 * 24)
    .mean()
)
df_features_imputed["rolling_std_day"] = (
    df_ts_imputed["actual_generation_mw"]
    .shift(1)  # important to avoid data leakage !!!
    .rolling(window=4 * 24)
    .std()
)
df_features_imputed["rolling_mean_week"] = (
    df_ts_imputed["actual_generation_mw"]
    .shift(1)  # important to avoid data leakage !!!
    .rolling(window=4 * 24 * 7)
    .mean()
)
df_features_imputed["rolling_std_week"] = (
    df_ts_imputed["actual_generation_mw"]
    .shift(1)  # important to avoid data leakage !!!
    .rolling(window=4 * 24 * 7)
    .std()
)

df_features_imputed = df_features_imputed.dropna()


print(df_features_imputed.head(20))

with open("outputs/df_features_imputed.txt", "w") as f:
    f.write(df_features_imputed.to_string())


# ==========================================================================
# data splitting into train and test sets:

# Training-validation data fraction (the rest is test data):
train_val_data_fraction = 0.80

# Find the number of training observations
set_split_point = int(len(df_features_imputed) * train_val_data_fraction)
# set_split_point = 18000

# Find the corresponding split date
split_date_index = df_features_imputed.index[set_split_point]

df_features_imputed_train_val = df_features_imputed.iloc[:set_split_point]
df_features_imputed_test = df_features_imputed.iloc[set_split_point:]

# training validation datase:
X_train_val = df_features_imputed_train_val.drop(columns=["target"])
y_train_val = df_features_imputed_train_val["target"]

# test datase:
X_test = df_features_imputed_test.drop(columns=["target"])
y_test = df_features_imputed_test["target"]


print("\n\n##########################")
print("Training-validatio and test split information:")
print(f" - Split date = {split_date_index}")
print(f" - Number of training-validation observations = {len(y_train_val)}")
print(f" - Number of test observattions = {len(y_test)}")
print(
    f" - Training-validation period = {y_train_val.index.min()} - {y_train_val.index.max()}"
)
print(f" - Test period = {y_test.index.min()} - {y_test.index.max()}")


plt.figure(figsize=(15, 5))
plt.plot(
    y_train_val.index,
    y_train_val,
    label="Trainining-validation data",
    linewidth=1,
    linestyle="-",
    color="blue",
)
plt.plot(
    y_test.index, y_test, label="Test data", linewidth=1, linestyle="-", color="orange"
)
plt.axvline(split_date_index, color="red", linestyle="--")
plt.title("Training-validation / Test Split")
plt.xlabel("Time")
plt.ylabel("Generation [MW]")
plt.legend()
plt.grid()
file_full_path = os.path.join(
    figures_folder_path, "Data_training_validation_test_split.png"
)
plt.savefig(file_full_path, dpi=300, bbox_inches="tight")


# ============================================================
# ============================================================
# OPTUNA HYPERPARAMETER OPTIMISATION

if optuna_on == False:
   
    xgb_params = {
        'n_estimators': 407, 
        'max_depth': 6, 
        'learning_rate': 0.016368186424583847, 
        'min_child_weight': 13, 
        'gamma': 0.6810627162054403, 
        'subsample': 0.6002973861960887, 
        'colsample_bytree': 0.977310426713101, 
        'reg_alpha': 1.6417545087459004e-05, 
        'reg_lambda': 0.0012506474592873776,
        "objective": "reg:squarederror",
        "random_state": 42,
        "n_jobs": -1,
    }


    xgb_model = XGBRegressor(
        ** xgb_params  # to unpack the dictionary
    )


elif optuna_on == True:

    study = optuna.create_study(
        direction="minimize", 
        sampler=optuna.samplers.TPESampler(seed=42)
    )

    study.optimize(optuna_xgb_loss_function, n_trials=100)  

    print("\n\nOptuna XGBoost best RMSE:", study.best_value)
    print("\nOptuna XGBoost best parameters:", study.best_params)


    # ============================================================
    # TRAIN FINAL MODEL WITH BEST PARAMETERS

    xgb_model = XGBRegressor(
        **study.best_params,  # to unpack the dictionary
    )

else:
    print("Set optuna_on to either True or False")


# model training: now the whole training-validation dataset is used:
xgb_model.fit(X_train_val, y_train_val)


# ========================================================
# 1-step-forecast on the test set:

X_test_1step = X_test

y_pred_1step_NumPy = xgb_model.predict(X_test_1step)

# convert the NumPy array into a Pandas Series with the same index as y_test:
y_pred_1step = pd.Series(
    y_pred_1step_NumPy, index=y_test.index, name="predicted"  # column name
)


# ==========================
# Evaluate the 1-step model:

# MAE
mae_pred_1step = mean_absolute_error(y_test, y_pred_1step)

# RMSE
rmse_pred_1step = mean_squared_error(y_test, y_pred_1step) ** 0.5

# MAPE
mape_pred_1step = mean_absolute_percentage_error(y_test, y_pred_1step) * 100


# =====================================================
plt.figure(figsize=(15, 5))
plt.title("Actual vs 1-step forecast (Test data)")
plt.plot(
    y_test.index, 
    y_test, 
    label="Actual", 
    linewidth=1.5, 
    linestyle="-", 
    color="blue"
)
plt.plot(
    y_pred_1step.index,
    y_pred_1step,
    label="XGBoost forecast",
    linewidth=1.5,
    linestyle="--",
    color="red",
)
plt.xlabel("Time")
plt.ylabel("Generation [MW]")
plt.legend()
plt.grid()
plt.tight_layout()
file_full_path = os.path.join(
    figures_folder_path, "Time_series_actual_1step_forecasting.png"
)
plt.savefig(file_full_path, dpi=300, bbox_inches="tight")


# =====================================================
# COMPARISON PLOT
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=y_test.index,
        y=y_test,
        mode="lines",
        name="Actual",
        line=dict(width=1.5, color="blue"),
    )
)
fig.add_trace(
    go.Scatter(
        x=y_pred_1step.index,
        y=y_pred_1step,
        mode="lines",
        name="1-step forecast",
        line=dict(width=1.5, color="red"),
    )
)
fig.update_layout(
    title="Actual vs 1-step forecast (Test data)",
    xaxis_title="Time",
    yaxis_title="Target",
    template="plotly_white",
    width=1400,
    height=600,
    hovermode="x unified",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="center",
        x=0.5,
    ),
)
# Enable interactive range slider
fig.update_xaxes(
    showgrid=True,
    rangeslider_visible=True,
)
fig.update_yaxes(showgrid=True)
file_full_path = os.path.join(
    figures_folder_path, "Time_series_actual_1step_forecasting.html"
)
fig.write_html(
    file_full_path,
    include_plotlyjs=True,
    full_html=True,
)


# =====================================================================================
# Create the DataFrame to store the forecasted target and features for the test set:

print("\n\n\n====================================")
print("CALCULATING MULTI-STEP FORECASTS...")


df_features_forecasted = df_features_imputed_train_val.copy()

for new_timestamp in df_features_imputed_test.index:

    df_features_forecasted.loc[new_timestamp] = float(
        "nan"
    )  # add the index and nan for all other columns

    # lag feature:
    df_features_forecasted.loc[new_timestamp, "lag_1"] = df_features_forecasted.iloc[
        -1 - 1
    ]["target"]
    df_features_forecasted.loc[new_timestamp, "lag_2"] = df_features_forecasted.iloc[
        -2 - 1
    ]["target"]
    df_features_forecasted.loc[new_timestamp, "lag_3"] = df_features_forecasted.iloc[
        -3 - 1
    ]["target"]
    df_features_forecasted.loc[new_timestamp, "lag_4"] = df_features_forecasted.iloc[
        -4 - 1
    ]["target"]
    df_features_forecasted.loc[new_timestamp, "lag_day"] = df_features_forecasted.iloc[
        (-4 * 24) - 1
    ]["target"]
    df_features_forecasted.loc[new_timestamp, "lag_week"] = df_features_forecasted.iloc[
        (-4 * 24 * 7) - 1
    ]["target"]

    # cyclical representation features:
    df_features_forecasted.loc[new_timestamp, "hour_sin"] = np.sin(
        2 * np.pi * new_timestamp.hour / 24
    )
    df_features_forecasted.loc[new_timestamp, "hour_cos"] = np.cos(
        2 * np.pi * new_timestamp.hour / 24
    )
    df_features_forecasted.loc[new_timestamp, "dow_sin"] = np.sin(
        2 * np.pi * new_timestamp.dayofweek / 7
    )
    df_features_forecasted.loc[new_timestamp, "dow_cos"] = np.cos(
        2 * np.pi * new_timestamp.dayofweek / 7
    )

    # rolling features:
    df_features_forecasted.loc[new_timestamp, "rolling_mean_day"] = (
        df_features_forecasted["target"].iloc[(-4 * 24) - 1 : -1].mean()
    )
    df_features_forecasted.loc[new_timestamp, "rolling_std_day"] = (
        df_features_forecasted["target"].iloc[(-4 * 24) - 1 : -1].std()
    )
    df_features_forecasted.loc[new_timestamp, "rolling_mean_week"] = (
        df_features_forecasted["target"].iloc[(-4 * 24 * 7) - 1 : -1].mean()
    )
    df_features_forecasted.loc[new_timestamp, "rolling_std_week"] = (
        df_features_forecasted["target"].iloc[(-4 * 24 * 7) - 1 : -1].std()
    )

    # calendar features:
    df_features_forecasted.loc[new_timestamp, "hour"] = new_timestamp.hour
    df_features_forecasted.loc[new_timestamp, "day_of_week"] = new_timestamp.dayofweek
    df_features_forecasted.loc[new_timestamp, "day_of_month"] = new_timestamp.day
    df_features_forecasted.loc[new_timestamp, "month"] = new_timestamp.month
    df_features_forecasted.loc[new_timestamp, "quarter"] = new_timestamp.quarter
    df_features_forecasted.loc[new_timestamp, "is_weekend"] = int(
        new_timestamp.dayofweek >= 5
    )

    # new target forecasting:
    X_new = df_features_forecasted.loc[[new_timestamp]].drop(columns=["target"])
    y_new_forecast = xgb_model.predict(X_new)[0]
    df_features_forecasted.loc[new_timestamp, "target"] = y_new_forecast


with open("outputs/df_features_forecasted.txt", "w") as f:
    f.write(df_features_forecasted.to_string())


print("\n\n\ndf_train_features_forecasted.tail(20):")
print(df_features_forecasted.tail(20))


# =======================================================================
# MULTI-STEP FORECASTING:

y_pred_multistep = df_features_forecasted.iloc[set_split_point:]["target"]


# Actual test data
y_test_actual = y_test

# =======================================================================
# COMPARISON PLOT
plt.figure(figsize=(14, 6))
plt.title("Actual vs Multi-step Forecast (Test data)")
plt.plot(
    y_test_actual.index, 
    y_test_actual, 
    label="Actual", 
    linewidth=1.5, 
    color="blue"
)
plt.plot(
    y_pred_multistep.index,
    y_pred_multistep,
    label="Multi-step forecast",
    linewidth=1.5,
    linestyle="-",
    color="red",
)
plt.xlabel("Time")
plt.ylabel("Target")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
file_full_path = os.path.join(
    figures_folder_path, "Time_series_actual_multi_step_forecasting.png"
)
plt.savefig(file_full_path, dpi=300, bbox_inches="tight")


# =======================================================================
# COMPARISON PLOT
fig = go.Figure()

# Actual values
fig.add_trace(
    go.Scatter(
        x=y_test_actual.index,
        y=y_test_actual,
        mode="lines",
        name="Actual",
        line=dict(width=1.5, color="blue"),
    )
)

# Multi-step forecast
fig.add_trace(
    go.Scatter(
        x=y_pred_multistep.index,
        y=y_pred_multistep,
        mode="lines",
        name="Multi-step forecast",
        line=dict(width=1.5, color="red"),
    )
)

# Layout
fig.update_layout(
    title="Actual vs Multi-step Forecast (Test data)",
    xaxis_title="Time",
    yaxis_title="Target",
    template="plotly_white",
    width=1400,
    height=600,
    hovermode="x unified",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="center",
        x=0.5,
    ),
)

# Enable interactive range slider
fig.update_xaxes(
    showgrid=True,
    rangeslider_visible=True,
)

fig.update_yaxes(showgrid=True)

# Save interactive HTML
file_full_path = os.path.join(
    figures_folder_path, "Time_series_actual_multi_step_forecasting.html"
)

fig.write_html(
    file_full_path,
    include_plotlyjs=True,
    full_html=True,
)


short_forecast_range = 96 * 3
y_test_actual_short = y_test_actual.iloc[:short_forecast_range]
y_test_actual_short5 = df_features_imputed["target"].iloc[
    set_split_point - 4 * short_forecast_range : set_split_point + short_forecast_range
]
y_pred_1step_short = y_pred_1step.iloc[:short_forecast_range]
y_pred_multistep_short = y_pred_multistep.iloc[:short_forecast_range]


# =======================================================================
# COMPARISON PLOT
plt.figure(figsize=(14, 6))
plt.title(
    f"Actual vs 1-step vs multi-step forecast (Test data)- [{short_forecast_range} points]"
)
plt.plot(
    y_test_actual_short5.index,
    y_test_actual_short5,
    label="Actual",
    linewidth=1.5,
    color="blue",
)
plt.plot(
    y_pred_1step_short.index,
    y_pred_1step_short,
    label="1-step forecast",
    linewidth=1.5,
    linestyle="--",
    color="red",
)
plt.plot(
    y_pred_multistep_short.index,
    y_pred_multistep_short,
    label="Multi-step forecast",
    linewidth=1.5,
    linestyle="--",
    color="green",
)
plt.axvline(split_date_index, color="black", linestyle="--")
plt.xlabel("Time")
plt.ylabel("Target")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
file_full_path = os.path.join(
    figures_folder_path, "Time_series_actual_1step_multistep_forecast_short.png"
)
plt.savefig(file_full_path, dpi=300, bbox_inches="tight")


# COMPARISON PLOT:
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=y_test_actual_short5.index,
        y=y_test_actual_short5,
        mode="lines",
        name="Actual",
        line=dict(width=1.5, color="blue", dash="solid"),
    )
)
fig.add_trace(
    go.Scatter(
        x=y_pred_1step_short.index,
        y=y_pred_1step_short,
        mode="lines",
        name="1-step forecast",
        line=dict(width=1.5, color="red", dash="dash"),
    )
)
fig.add_trace(
    go.Scatter(
        x=y_pred_multistep_short.index,
        y=y_pred_multistep_short,
        mode="lines",
        name="Multi-step forecast",
        line=dict(width=1.5, color="green", dash="dash"),
    )
)
fig.update_layout(
    title=f"Actual vs 1-step vs Multi-step forecast (Test data)  - [{short_forecast_range} points]",
    xaxis_title="Time",
    yaxis_title="Target",
    template="plotly_white",
    width=1400,
    height=600,
    hovermode="x unified",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="center",
        x=0.5,
    ),
)
# Enable interactive range slider
fig.update_xaxes(
    showgrid=True,
    rangeslider_visible=True,
)
fig.update_yaxes(showgrid=True)
file_full_path = os.path.join(
    figures_folder_path, "Time_series_actual_1step_multistep_forecast_short.html"
)
fig.write_html(
    file_full_path,
    include_plotlyjs=True,
    full_html=True,
)


# ==========================
# Evaluate the Multi-step model:

# MAE
mae_multistep_pred_short = mean_absolute_error(
    y_test_actual_short, y_pred_multistep_short
)

# RMSE
rmse_multistep_pred_short = (
    mean_squared_error(y_test_actual_short, y_pred_multistep_short) ** 0.5
)

# MAPE
mape_multistep_pred_short = (
    mean_absolute_percentage_error(y_test_actual_short, y_pred_multistep_short) * 100
)


# ========================================================
# print metric results:

print("\n\n\nMETRICS: 1-step forecasting:")
print(f"MAE:  {mae_pred_1step:.2f} MW")
print(f"RMSE: {rmse_pred_1step:.2f} MW")
print(f"MAPE: {mape_pred_1step:.2f}%")


print("\n\nMETRICS: Multi-step forecasting:")
print(f"MAE:  {mae_multistep_pred_short:.2f} MW")
print(f"RMSE: {rmse_multistep_pred_short:.2f} MW")
print(f"MAPE: {mape_multistep_pred_short:.2f}%")


print(f"\n\n\ndata_split_point = {set_split_point}")
print(f"split date = {split_date_index}")


with open("outputs/df_features_imputed.txt", "a") as f:
    f.write(f"\n\nsplit date = {split_date_index}")


with open("outputs/df_features_forecasted.txt", "a") as f:
    f.write(f"\n\nsplit date = {split_date_index}")




 
#========================================================
# RESIDUAL ANALYSIS:


plot_histogram_boxplot(
    ts= y_pred_1step - y_test_actual, 
    ts_name= "1-step forecast residuals", 
    n_bins=50, 
    output_folder_path= figures_folder_path
)

plot_histogram_boxplot(
    ts= y_pred_multistep - y_test_actual, 
    ts_name= "Multi-step forecast residuals", 
    n_bins=50, 
    output_folder_path= figures_folder_path
)

