import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
)

from xgboost import XGBRegressor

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

# ==============================================================================


output_folder_path = "figures/"

# delete old plots:
for file in os.listdir(output_folder_path):
    if file.endswith((".png", ".jpg", ".jpeg", ".html")):
        os.remove(os.path.join(output_folder_path, file))

data_df = pd.read_csv("data/EirGrid_data.csv")

# Convert datetime column to Pandas datetime
data_df["datetime"] = pd.to_datetime(data_df["datetime"], format="%Y-%m-%d %H:%M:%S")

# Sort chronologically
data_df = data_df.sort_values(by="datetime")

# Set datetime as index
data_df = data_df.set_index("datetime")


# Convert DataFrame column into a Series
data_series = data_df["actual_generation_mw"]

print(data_series.head())
print(data_series.dtypes)

# ===========================================================================
# MISSING VALUES ANALYSIS:
missing_values_analysis(
    data_series, output_folder_path, output_file_name="NaN_plots_before_imputation.html"
)

# ===========================================================================
# Feature Engineering:


df_features = pd.DataFrame(
    {
        "target": data_series,
        # lag features:
        "lag_1": data_series.shift(1),
        "lag_2": data_series.shift(2),
        "lag_3": data_series.shift(3),
        "lag_4": data_series.shift(4),
        "lag_day": data_series.shift(4 * 24),
        "lag_week": data_series.shift(4 * 24 * 7),
    }
)

# Calendar features:
df_features["hour"] = df_features.index.hour
df_features["day_of_week"] = df_features.index.dayofweek
df_features["day_of_month"] = df_features.index.day
df_features["month"] = df_features.index.month
df_features["quarter"] = df_features.index.quarter
df_features["is_weekend"] = (df_features.index.dayofweek >= 5).astype(int)

# cyclical represenation features:
df_features['hour_sin'] = np.sin(
    2 * np.pi * df_features.index.hour / 24
)
df_features['hour_cos'] = np.cos(
    2 * np.pi * df_features.index.hour / 24
)
df_features['dow_sin'] = np.sin(
    2 * np.pi * df_features.index.dayofweek / 7
)
df_features['dow_cos'] = np.cos(
    2 * np.pi * df_features.index.dayofweek / 7
)





# Rolling features:
df_features["rolling_mean_day"] = (
    data_series.shift(1)  # important to avoid data leakage !!!
    .rolling(window=4 * 24)
    .mean()
)

df_features["rolling_std_day"] = (
    data_series.shift(1)  # important to avoid data leakage !!!
    .rolling(window=4 * 24)
    .std()
)

df_features["rolling_mean_week"] = (
    data_series.shift(1)  # important to avoid data leakage !!!
    .rolling(window=4 * 24 * 7)
    .mean()
)

df_features["rolling_std_week"] = (
    data_series.shift(1)  # important to avoid data leakage !!!
    .rolling(window=4 * 24 * 7)
    .std()
)

df_features = df_features.dropna()

print(df_features.head(20))

with open("outputs/df_features_head.txt", "w") as f:
    f.write(df_features.head(1000).to_string())


# ==========================================================================
# data splitting into train and test sets:

# Training percentage
train_data_percentage = 0.80

# Find the number of training observations
train_size = int(len(df_features) * train_data_percentage)

# Find the corresponding split date
split_date = df_features.index[train_size]


# Split into training and test data:
train_series = data_series[data_series.index < split_date]
test_series = data_series[data_series.index >= split_date]
df_train_features = df_features.loc[df_features.index < split_date]
df_test_features = df_features.loc[df_features.index >= split_date]


print("\n\n##########################")
print(f"Split date: {split_date}")
print(f"Training observations: {len(train_series)}")
print(f"Test observations:     {len(test_series)}")
print(f"\nTraining period: {train_series.index.min()} - {train_series.index.max()}")
print(f"Test period:     {test_series.index.min()} - {test_series.index.max()}")


plt.figure(figsize=(15, 5))
plt.plot(train_series.index, train_series, label="Training", linewidth=1)
plt.plot(test_series.index, test_series, label="Test", linewidth=1)
plt.axvline(split_date, color="red", linestyle="--")
plt.title("Training / Test Split")
plt.xlabel("Datetime")
plt.ylabel("Generation [MW]")
plt.legend()
plt.grid()
file_full_path = os.path.join(output_folder_path, "Data_training_test_split.png")
plt.savefig(file_full_path, dpi=300, bbox_inches="tight")


# ===========================================================================
# DATA IMPUTATITION:

imputation_method = "linear"  # TODO: chamge to avoid leakage form the future

train_series_imputed = train_series.copy()
test_series_imputed = test_series.copy()
df_train_features_imputed = df_train_features.copy()
df_test_features_imputed = df_test_features.copy()

train_series_imputed = train_series.interpolate(method=imputation_method)
test_series_imputed = test_series.interpolate(method=imputation_method)
df_train_features_imputed["target"] = df_train_features_imputed["target"].interpolate(
    method=imputation_method
)


print("\n\n\ntrain_series_imputed .head(20):")
print(train_series_imputed.head(20))

print("\n\n\ntest_series_imputed .head(20):")
print(test_series_imputed.head(20))

print("\n\n\ndf_train_features_imputed.head(20):")
print(df_train_features_imputed.head(20))


# =======================================================================
# separate the predictors from the target:

# Training dataset
X_train = df_train_features_imputed.drop(columns=["target"])
y_train = df_train_features_imputed["target"]

# Test dataset
X_test_1step = df_test_features_imputed.drop(columns=["target"])
y_test = df_test_features_imputed["target"]


# --------------------------------------------
# XGBoost model setting:
xgb_model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    max_depth=5,
    objective="reg:squarederror",  # Regression with squared-error loss
    random_state=42,  # Reproducibility
    n_jobs=-1,  # Use all available CPU cores
)

# Model training:
xgb_model.fit(X_train, y_train)


# ========================================================
# 1-step-forecast on the test set:

y_1step_pred_NumPy = xgb_model.predict(X_test_1step)

# convert the NumPy array into a Pandas Series with the same index as y_test:
y_1step_pred = pd.Series(
    y_1step_pred_NumPy, index=y_test.index, name="predicted"  # column name
)


# ==========================
# Evaluate the 1-step model:

# MAE
mae_1step_pred = mean_absolute_error(y_test, y_1step_pred)

# RMSE
rmse_1step_pred = mean_squared_error(y_test, y_1step_pred) ** 0.5

# MAPE
mape_1step_pred = mean_absolute_percentage_error(y_test, y_1step_pred) * 100


plt.figure(figsize=(15, 5))
plt.title("Actual vs 1-step forecasting (Test data)")
plt.plot(y_test.index, y_test, label="Actual", linewidth=1)
plt.plot(y_1step_pred.index, y_1step_pred, label="XGBoost forecast", linewidth=1)
plt.xlabel("Time")
plt.ylabel("Generation [MW]")
plt.legend()
plt.grid()
plt.tight_layout()
file_full_path = os.path.join(output_folder_path, "Time_series_1step_forecasting.png")
plt.savefig(file_full_path, dpi=300, bbox_inches="tight")


df_train_features_forecasted = df_train_features.copy()


print("\n\n\ndf_train_features_forecasted.head(20):")
print(df_train_features_forecasted.head(20))


for new_timestamp in test_series.index:

    df_train_features_forecasted.loc[new_timestamp] = float(
        "nan"
    )  # add the index and nan for all other columns

    # lag feature:
    df_train_features_forecasted.loc[new_timestamp, "lag_1"] = (
        df_train_features_forecasted.iloc[-1 - 1]["target"]
    )
    df_train_features_forecasted.loc[new_timestamp, "lag_2"] = (
        df_train_features_forecasted.iloc[-2 - 1]["target"]
    )
    df_train_features_forecasted.loc[new_timestamp, "lag_3"] = (
        df_train_features_forecasted.iloc[-3 - 1]["target"]
    )
    df_train_features_forecasted.loc[new_timestamp, "lag_4"] = (
        df_train_features_forecasted.iloc[-4 - 1]["target"]
    )
    df_train_features_forecasted.loc[new_timestamp, "lag_day"] = (
        df_train_features_forecasted.iloc[(-4 * 24) - 1]["target"]
    )
    df_train_features_forecasted.loc[new_timestamp, "lag_week"] = (
        df_train_features_forecasted.iloc[(-4 * 24 * 7) - 1]["target"]
    )

    # cyclical representation features:
    df_train_features_forecasted.loc[new_timestamp, "hour_sin"] = (
        np.sin(2 * np.pi * new_timestamp.hour / 24)
    )
    df_train_features_forecasted.loc[new_timestamp, "hour_cos"] = (
        np.cos(2 * np.pi * new_timestamp.hour / 24)
    )
    df_train_features_forecasted.loc[new_timestamp, "dow_sin"] = (
        np.sin(2 * np.pi * new_timestamp.dayofweek / 7)
    )
    df_train_features_forecasted.loc[new_timestamp, "dow_cos"] = (
        np.cos(2 * np.pi * new_timestamp.dayofweek / 7)
    )

    # rolling features:
    df_train_features_forecasted.loc[new_timestamp, "rolling_mean_day"] = (
        df_train_features_forecasted["target"].iloc[(-4 * 24) - 1 : -1].mean()
    )
    df_train_features_forecasted.loc[new_timestamp, "rolling_std_day"] = (
        df_train_features_forecasted["target"].iloc[(-4 * 24) - 1 : -1].std()
    )
    df_train_features_forecasted.loc[new_timestamp, "rolling_mean_week"] = (
        df_train_features_forecasted["target"].iloc[(-4 * 24 * 7) - 1 : -1].mean()
    )
    df_train_features_forecasted.loc[new_timestamp, "rolling_std_week"] = (
        df_train_features_forecasted["target"].iloc[(-4 * 24 * 7) - 1 : -1].std()
    )

    # calendar features:
    df_train_features_forecasted.loc[new_timestamp, "hour"] = new_timestamp.hour
    df_train_features_forecasted.loc[new_timestamp, "day_of_week"] = (
        new_timestamp.dayofweek
    )
    df_train_features_forecasted.loc[new_timestamp, "day_of_month"] = new_timestamp.day
    df_train_features_forecasted.loc[new_timestamp, "month"] = new_timestamp.month
    df_train_features_forecasted.loc[new_timestamp, "quarter"] = new_timestamp.quarter
    df_train_features_forecasted.loc[new_timestamp, "is_weekend"] = int(
        new_timestamp.dayofweek >= 5
    )

    # new target forecasting:
    X_new = df_train_features_forecasted.loc[[new_timestamp]].drop(columns=["target"])
    y_new_forecast = xgb_model.predict(X_new)[0]
    df_train_features_forecasted.loc[new_timestamp, "target"] = y_new_forecast


print("\n\n\ndf_train_features_forecasted.tail(20):")
print(df_train_features_forecasted.tail(20))


# =======================================================================
# MULTI-STEP FORECASTING:
y_pred_multistep = df_train_features_forecasted.loc[test_series.index, "target"]

# Actual test data
y_test_actual = test_series

# =======================================================================
# COMPARISON PLOT
plt.figure(figsize=(14, 6))
plt.title("Actual vs Multi-step Forecast (Test data)")
plt.plot(
    y_test_actual.index, y_test_actual, label="Actual", linewidth=1.5, color="blue"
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
    output_folder_path, "Time_series_multi_step_forecasting.png"
)
plt.savefig(file_full_path, dpi=300, bbox_inches="tight")


# ==========================
# Evaluate the Multi-step model:

# MAE
mae_multistep_pred = mean_absolute_error(y_test, y_pred_multistep)

# RMSE
rmse_multistep_pred = mean_squared_error(y_test, y_pred_multistep) ** 0.5

# MAPE
mape_multistep_pred = mean_absolute_percentage_error(y_test, y_pred_multistep) * 100


# ========================================================
# print metric results:

print("\n\n\nMETRICS: 1-step forecasting:")
print(f"MAE:  {mae_1step_pred:.2f} MW")
print(f"RMSE: {rmse_1step_pred:.2f} MW")
print(f"MAPE: {mape_1step_pred:.2f}%")


print("\n\nMETRICS: Multi-step forecasting:")
print(f"MAE:  {mae_multistep_pred:.2f} MW")
print(f"RMSE: {rmse_multistep_pred:.2f} MW")
print(f"MAPE: {mape_multistep_pred:.2f}%")
