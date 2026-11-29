import pandas as pd
import numpy as np
import os

import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px


from statsmodels.tsa.seasonal import seasonal_decompose, STL, MSTL
from statsmodels.graphics.tsaplots import acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
)

import warnings

warnings.filterwarnings("ignore")

from scipy.stats import ttest_ind
from scipy.stats import f_oneway
from scipy.stats import kruskal
from scipy.stats import pearsonr
from scipy.stats import spearmanr


from lightgbm import LGBMRegressor


######################################################
def plot_daily_pattern_with_boxplot(
    df_input: pd.DataFrame, column_name: str, output_folder_path: str = "figures/"
):
    """
    Creates a distribution by time of day using boxplots.

    Each boxplot represents the distribution of values
    recorded at the same time of day across all days.

    Parameters
    ----------
    df_input : pd.DataFrame
        Must have a DateTimeIndex and a numeric column.
    column_name : str
        Name of the column to plot.
    output_folder_path : str
        Path to save figure.
    """

    df = df_input.copy()

    # Ensure datetime index
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Index must be a pandas DateTimeIndex")

    # Extract time of day (HH:MM)
    df["time_of_day"] = df.index.strftime("%H:%M")

    # Group values by time of day
    data_for_box = [
        group[column_name].dropna().values
        for _, group in df.groupby("time_of_day", sort=True)
    ]

    # Get ordered time labels
    time_labels = sorted(df["time_of_day"].unique())

    # Create figure
    fig, ax = plt.subplots(figsize=(16, 6))

    fig.suptitle("Daily Pattern", fontsize=16)

    # Boxplot
    ax.boxplot(data_for_box, tick_labels=time_labels, showfliers=False)

    ax.set_xlabel("Time of day")
    ax.set_ylabel(column_name)

    # Display fewer x-axis labels for readability
    tick_step = max(1, len(time_labels) // 12)

    ax.set_xticks(range(1, len(time_labels) + 1, tick_step))

    ax.set_xticklabels(time_labels[::tick_step], rotation=45)

    plt.tight_layout()

    # Save figure
    os.makedirs(output_folder_path, exist_ok=True)

    file_full_path = os.path.join(
        output_folder_path, f"{column_name}_aggr_daily_pattern.png"
    )

    plt.savefig(file_full_path, dpi=300, bbox_inches="tight")


######################################################
def plot_weekly_pattern_with_boxplot(
    df_input: pd.DataFrame, column_name: str, output_folder_path: str = "figures/"
):
    """
    Creates a  Distribution by weekday (boxplots)

    Parameters
    ----------
    df_input : pd.DataFrame
        Must have a DateTimeIndex and a numeric column)
    column_name : str
        Name of the column to plot
    output_folder_path : str
        Path to save figure
    """

    weekday_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]

    df = df_input.copy()

    # Ensure datetime index
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Index must be a pandas DateTimeIndex")

    # Create year-week identifier
    iso_calendar = df.index.isocalendar()
    df["year_week"] = (
        iso_calendar.year.astype(str) + "-" + iso_calendar.week.astype(str)
    )
    df["weekday"] = df.index.day_name()

    fig, axes = plt.subplots(1, 1, figsize=(10, 6))
    fig.suptitle("Weekly pattern", fontsize=16)
    data_for_box = [
        df[df["weekday"] == day][column_name].values for day in weekday_order
    ]
    axes.boxplot(data_for_box, tick_labels=weekday_order)
    # axes[0].set_title("Distribution of Sales by Weekday")
    axes.set_xlabel("Weekday")
    axes.set_ylabel(column_name)
    plt.tight_layout()

    file_full_path = os.path.join(
        output_folder_path, f"{column_name}_aggr_week_pattern.png"
    )
    plt.savefig(file_full_path, dpi=300, bbox_inches="tight")


def plot_monthly_pattern_with_boxplot(
    df_name, column_name, output_folder_path="figures/"
):
    """
    Creates a 2-panel plot:
    - Top: line plots of Sales by day of month for each Year-Month
    - Bottom: boxplots of Sales distributions per Year-Month
    """
    df = df_name.copy()
    # create grouping keys
    grouped = df.groupby([df.index.year, df.index.month])
    fig, (ax1) = plt.subplots(1, 1, figsize=(12, 10), sharex=False)
    data = []
    labels = []
    # ensure consistent 1–31 order
    for day in range(1, 32):
        day_values = df[df.index.day == day][column_name].values
        data.append(day_values)
        labels.append(str(day))

    ax1.boxplot(data, labels=labels, showfliers=False)

    ax1.set_title("Monthly pattern ")
    ax1.set_xlabel("Day of Month")
    ax1.set_ylabel(column_name)
    ax1.tick_params(axis="x", rotation=0)  # TODO:???????
    plt.tight_layout()

    file_full_path = os.path.join(
        output_folder_path, f"{column_name}_monthly_pattern_with_boxplot.png"
    )
    plt.savefig(file_full_path, dpi=300, bbox_inches="tight")


def plot_histogram_boxplot(
    ts, ts_name, n_bins=50, output_folder_path: str = "figures/"
):
    fig, (ax_hist, ax_box) = plt.subplots(
        2, sharex=True, figsize=(10, 6), gridspec_kw={"height_ratios": [4, 1]}
    )
    # Histogram on top
    ax_hist.hist(ts, bins=n_bins, edgecolor="black")
    ax_hist.set_title(f"{ts_name} Distribution")
    ax_hist.set_ylabel("Frequency")
    ax_hist.grid(True)
    # Boxplot below
    ax_box.boxplot(ts, vert=False)
    ax_box.set_xlabel(f"{ts_name}")
    ax_box.grid(True)
    plt.tight_layout()

    file_full_path = os.path.join(
        output_folder_path, f"{ts_name}_histogram_boxplot.png"
    )
    plt.savefig(file_full_path, dpi=300, bbox_inches="tight")


def series_decomposition(
    ts,
    ts_name="",
    method="STL",
    model="additive",
    period=None,
    output_folder_path: str = "figures/",
):

    if method == "seasonal_decompose":
        decomposition = seasonal_decompose(ts, model=model, period=period)
    elif method == "STL":
        decomposition = STL(ts, period=period).fit()
    elif method == "MSTL":
        decomposition = MSTL(ts, periods=period).fit()
    else:
        raise ValueError(
            "Invalid method. Choose from 'seasonal_decompose', 'STL', or 'MSTL'."
        )

    fig = decomposition.plot()
    fig.set_size_inches(12, 8)
    plt.suptitle(
        f"{ts_name} Decomposition ({method} - {model.capitalize()})", fontsize=14
    )
    plt.tight_layout()

    file_full_path = os.path.join(
        output_folder_path, f"{ts_name}_decomposition_{method}_{model}.png"
    )
    plt.savefig(file_full_path, dpi=300, bbox_inches="tight")


def rolling_mean_variance(ts, window=20, ts_name="", output_folder_path="figures/"):
    # Compute rolling mean and rolling variance
    rolling_mean = ts.rolling(window=window).mean()
    rolling_std = ts.rolling(window=window).std()
    rolling_RMS = np.sqrt(ts.pow(2).rolling(window=window).mean())
    rolling_std_RMS = rolling_std / rolling_RMS

    # Plot
    plt.figure(figsize=(12, 8))
    plt.suptitle(
        f"Time Series {ts_name} Stationarity Analysis: Rolling Windows", fontsize=14
    )

    # Original time series:
    plt.subplot(3, 1, 1)
    plt.plot(ts, label="Original Time Series", color="black")
    plt.grid(True)
    plt.title(f"Original Time Series ({ts_name})")

    # Rolling Mean:
    plt.subplot(3, 1, 2)
    plt.plot(ts, label="Original Time Series", color="black")
    plt.plot(rolling_mean, label="Rolling Mean", color="red", linewidth=2)
    plt.grid(True)
    max_ts = ts.max()
    min_ts = ts.min()
    max_rolling_mean = rolling_mean.max()
    min_rolling_mean = rolling_mean.min()
    y_max = max(max_ts, max_rolling_mean)
    y_min = min(0, min_ts, min_rolling_mean)
    range = y_max - y_min
    y_max = y_max + 0.05 * range
    y_min = y_min - 0.05 * range
    plt.ylim(y_min, y_max)
    plt.title(f"Rolling Mean (window={window})")
    plt.legend()

    # Rolling standard deviation normalized with rolling RMS:
    plt.subplot(3, 1, 3)
    plt.plot(
        rolling_std_RMS, label="Rolling RMS-normalised Standard Deviation", color="blue"
    )
    plt.grid(True)
    # plt.ylim(0, 1.1 * np.nanmax(rolling_std_RMS))
    plt.xlabel("????Time?????")
    plt.title(f"Rolling RMS-normalised Standard Deviation (window={window})")
    # plt.legend()

    plt.tight_layout()

    file_full_path = os.path.join(
        output_folder_path, f"{ts_name}_Rolling_mean_variance.png"
    )
    plt.savefig(file_full_path, dpi=300, bbox_inches="tight")


def series_FFT(
    ts, ts_name="", dt_in_days=1, max_period=50, output_folder_path="figures/"
):

    signal = ts.values
    signal = signal - np.mean(signal)
    fft_values = np.fft.fft(signal)
    frequencies = np.fft.fftfreq(len(signal), d=dt_in_days)
    magnitude = np.abs(fft_values)
    positive = frequencies > 0

    # ---- Convert frequency → period ----
    freq_pos = frequencies[positive]
    period = 1 / freq_pos
    mag_pos = magnitude[positive]

    # Sort by period (optional but makes plot nicer)
    sort_idx = np.argsort(period)
    period = period[sort_idx]
    mag_pos = mag_pos[sort_idx]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8))
    fig.suptitle(f"Fourier Spectrum Analysis of {ts_name}", fontsize=16)

    # --- First subplot: Log-scale period axis ---
    ax1.plot(period, mag_pos)
    ax1.set_xscale("log")
    ax1.set_xlabel("Period (days)")
    ax1.set_ylabel("Amplitude")
    ax1.set_title("FFT (Log-Scale Period Domain)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.5)

    # --- Second subplot: Zoom on small periods ---
    ax2.plot(period, mag_pos)
    ax2.set_xlim(0, max_period)
    ax2.set_xlabel("Period (days)")
    ax2.set_ylabel("Amplitude")
    ax2.set_title("Fourier Spectrum (Linear Period Domain)")

    # Vertical grid line every 1 unit on x-axis
    ax2.set_xticks(np.arange(0, max_period + 1, 1))
    ax2.grid(True)

    # Adjust spacing between subplots
    plt.tight_layout()

    file_full_path = os.path.join(output_folder_path, f"{ts_name}_FFT.png")
    plt.savefig(file_full_path, dpi=300, bbox_inches="tight")


def stationary_analysis_ACF_PACF(
    ts, ts_name="", number_lags=10, output_folder_path="figures/"
):

    acf_values = acf(ts, nlags=number_lags)
    min_acf = acf_values.min() / acf_values[0]
    range = 1 - min_acf
    min_acf = min_acf - 0.05 * range

    pacf_values = pacf(ts, nlags=number_lags)
    min_pacf = pacf_values.min() / pacf_values[0]
    range = 1 - min_pacf
    min_pacf = min_pacf - 0.05 * range

    fig, axes = plt.subplots(2, 1, figsize=(15, 10))
    fig.suptitle(f"ACF & PACF Analysis: {ts_name}", fontsize=24)

    # -------------------
    # TOP: ACF Plot
    # -------------------
    plot_acf(ts, lags=number_lags, ax=axes[0])
    axes[0].set_title("", fontsize=5)
    axes[0].set_ylabel("ACF", fontsize=20)
    axes[0].tick_params(axis="both", labelsize=15)
    axes[0].set_ylim(max(-1, min_acf), 1.05)  # Set y-axis range
    axes[0].grid(True)

    # -------------------
    # BOTTOM: PACF Plot
    # -------------------
    plot_pacf(ts, lags=number_lags, method="ywm", ax=axes[1])
    axes[1].set_title("", fontsize=5)
    axes[1].set_xlabel("Lag", fontsize=20)
    axes[1].set_ylabel("PACF", fontsize=20)
    axes[1].tick_params(axis="both", labelsize=15)
    axes[1].set_ylim(max(-1, min_pacf), 1.05)  # Set y-axis range
    axes[1].grid(True)

    # Adjust layout
    plt.tight_layout()

    file_full_path = os.path.join(output_folder_path, f"{ts_name}_ACF_PACF_plot.png")
    plt.savefig(file_full_path, dpi=300, bbox_inches="tight")


def stationary_statistical_test_analysis(ts, significance_level=0.01):
    # alpha = significance level
    # Augmented Dickey-Fuller (ADF) test
    # H0 : The time series is non-stationary (has a unit root)
    # H1 : The time series is stationary (has no unit root)

    print("STATIONARITY ANALYSIS USING STATISTICAL TESTS:")
    adf_p_value = adfuller(ts)[1]
    adf_stationary = adf_p_value < significance_level
    if adf_stationary:
        print(
            f"- ADF Test: The series is considered stationary. H0 is rejected with a {significance_level} significance level."
        )
    else:
        print(
            f"- ADF Test: The series is considered non-stationary. H0 is not rejected with a {significance_level} significance level."
        )

    # Kwiatkowski–Phillips–Schmidt–Shin (KPSS) test
    # H0 : The time series is stationary
    # H1 : The time series is non-stationary
    kpss_p_value = kpss(ts, regression="c")[1]
    kpss_stationary = kpss_p_value >= significance_level

    if not kpss_stationary:
        print(
            f"- KPSS Test: The series is considered non-stationary. H0 is rejected with a {significance_level} significance level."
        )
    else:
        print(
            f"- KPSS Test: The series is considered stationary. H0 is not rejected with a {significance_level} significance level."
        )

    if adf_stationary and kpss_stationary:
        print("Both tests support stationarity.")

    elif not adf_stationary and not kpss_stationary:
        print("Both tests support non-stationarity.")

    else:
        print("Conflicting results -> investigate further.")


def variance_homogeneity_test_analysis(*groups, significance_level=0.05):
    # Levene's test for homogeneity of variances
    # H0 : All groups have equal variances
    # H1 : At least one group has a different variance
    stat, p = levene(*groups)
    if p < significance_level:
        print(
            f"Levene's Test: Variances are not equal across groups. H0 is rejected with a {significance_level} significance level."
        )
    else:
        print(
            f"Levene's Test: Variances are equal across groups. H0 is not rejected with a {significance_level} significance level."
        )


# 3. ARCH LM Test (most common)
# Purpose Tests for autoregressive conditional heteroskedasticity (ARCH effects).
# Very common before fitting ARCH or GARCH models
# H0: No ARCH effects
# H1: ARCH effects exist
# Rejecting H0 means: variance changes over time, volatility clustering exists, variance is not stable

# 4. Breusch–Pagan Test
# It tests heteroskedasticity in regression residuals.
# H0: Constant variance
# H1: Variance depends on regressors
# Use it when You already estimated a regression model.

# 5. White Test (Similar to Breusch–Pagan but more general)
# It checks for heteroskedasticity without assuming a specific form.
# H0: Homoskedasticity
# H1: Heteroskedasticity

# 6. Levene Test
# Checks equality of variances across groups.
# Useful when data are divided into: seasons, years, regimes, before/after policy change
# H0: all groups have equal variances
# H1: at least one group has a different variance

# 7. Bartlett Test
# Same idea as Levene but more sensitive,
# it assumes normality
# Levene is usually safer.

# 8. Goldfeld–Quandt Test
# Used in regression.
# Checks whether variance differs between first part of sample, second part of sample
# Useful for structural variance shifts.

# 9. Rolling Variance Analysis
# Not a formal test, but often the best first step.
# Compute Rolling Variance and visually inspect whether variance changes.
# Very important in practice.

# 10. CUSUM of Squares Test
# Used for structural breaks in variance, Can detect sudden variance shifts.
# Very useful in economic time series.

# 11. Ljung–Box Test on Squared Residuals
# Instead of testing residuals, it tests the squared residuals
# If squared residuals are autocorrelated -> variance is dynamic,  GARCH likely needed

# 12. Practical workflow (recommended)
# Step 1: ADF + KPSS for mean stationarity
# Step 2: Plot rolling mean and rolling variance
# Step 3: ARCH LM test
# Step 4: Ljung–Box on squared residuals
# Step 5: If needed -> fit GARCH

#####################################
# Best for time series
# → ARCH LM
# → Ljung–Box on squared residuals
# → CUSUMSQ

# Best for regression residuals
# → Breusch–Pagan
# → White
# → Goldfeld–Quandt

# Best for grouped comparisons
# → Levene
# → Bartlett

# Best first diagnostic
# → Rolling variance plot


def create_lags(ts, n_lags):
    ts2 = ts.copy()
    df_with_lags = ts2.to_frame(name="y")
    for lag in range(1, n_lags + 1):
        df_with_lags[f"y_lag_{lag}"] = df_with_lags["y"].shift(lag)
    return df_with_lags.dropna()


def baseline_forecastings(
    ts_training, ts_validation, ts_name, horizon=None, output_folder_path="src/figures"
):

    if horizon is None:
        forecast_horizon = len(
            ts_validation
        )  # forecast as many steps as the validation set length
    else:
        forecast_horizon = horizon

    # ------------------------
    # Exponential smoothing:
    # ------------------------
    # alpha - smoothing_level
    # beta - smoothing_trend
    # gamma - smoothing_seasonal

    model = ExponentialSmoothing(
        ts_training,
        trend="add",  # =None  if no trend is expected
        seasonal="add",  # =None  if no trend is expected
        seasonal_periods=12,
    )

    fit = model.fit(optimized=True)  # = False to use setting of alpha, beta, gamma
    # recursive multi-step forecasting:
    ES_forecast = fit.forecast(forecast_horizon)

    # -----------------------
    # PLOTTING
    # -----------------------
    plt.figure(figsize=(12, 6))
    # Training data
    plt.plot(ts_training, label="Training data", color="blue")
    # Validation data (optional but useful)
    plt.plot(ts_validation, label="Validation data", color="green")
    # Forecasted data
    plt.plot(ES_forecast, label="Forecast", color="red", linestyle="--")
    plt.title("Exponential Smoothing Forecast")
    plt.xlabel("Time")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True)
    file_full_path = os.path.join(
        output_folder_path, f"{ts_name}_baseline_forecastings.png"
    )
    plt.savefig(file_full_path, dpi=300, bbox_inches="tight")

    return ES_forecast


