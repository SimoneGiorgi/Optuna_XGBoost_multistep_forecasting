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


import plotly.graph_objects as go
from plotly.subplots import make_subplots


import warnings

warnings.filterwarnings("ignore")

from scipy.stats import ttest_ind
from scipy.stats import f_oneway
from scipy.stats import kruskal
from scipy.stats import pearsonr
from scipy.stats import spearmanr


from lightgbm import LGBMRegressor


def missing_values_analysis(
    data_series: pd.Series,
    figures_folder_path: str = "figures/",
    output_file_name: str = "NaN_plots.html",
):
    if not isinstance(data_series, pd.Series):
        raise TypeError(
            f"Expected a pandas Series, but received {type(data_series).__name__}"
        )

    # Count missing values (NaN) in the dataset:
    print("\n\nMISSING VALUES ANALYSIS:")
    print(f"Number of NaN in each column of the dataset:\n{data_series.isna().sum()}")
    print(f"\nTotal number of NaN in the dataset = {data_series.isna().sum().sum()}")

    # ==========================================================
    # MISSING DATA PLOTS:

    # Identify NaN values:
    nan_mask = data_series.isna()
    nan_times = data_series.index[nan_mask]
    print(f"\nNaN mask type = {type(nan_mask)}")
    print(nan_mask.head())

    # Identify missing timestamps

    # Expected regular time grid
    expected_index = pd.date_range(
        start=data_series.index.min(),
        end=data_series.index.max(),
        freq="h",  # Change to "15min" if necessary
    )

    missing_times = expected_index.difference(data_series.index)

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=("NaN values", "Missing timestamps", "Original time series"),
    )

    # TOP subplot: NaN values:
    fig.add_hline(y=0, line_color="black", line_width=1, row=1, col=1)

    fig.add_trace(
        go.Scatter(
            x=nan_times,
            y=np.zeros(len(nan_times)),
            mode="markers",
            marker=dict(color="red", size=7),
            name="NaN values",
            hovertemplate="Time: %{x}<extra>NaN</extra>",
        ),
        row=1,
        col=1,
    )

    # MIDDLE: Missing timestamps:

    fig.add_hline(y=0, line_color="black", line_width=1, row=2, col=1)

    fig.add_trace(
        go.Scatter(
            x=missing_times,
            y=np.zeros(len(missing_times)),
            mode="markers",
            marker=dict(color="red", size=7),
            name="Missing timestamps",
            hovertemplate="Time: %{x}<extra>Missing timestamp</extra>",
        ),
        row=2,
        col=1,
    )

    # BOTTOM: Original time series:

    fig.add_trace(
        go.Scatter(
            x=data_series.index,
            y=data_series.values,
            mode="lines",
            line=dict(color="blue", width=1),
            name="Original time series",
            connectgaps=False,
            hovertemplate="Time: %{x}<br>Value: %{y}<extra></extra>",
        ),
        row=3,
        col=1,
    )

    # Synchronise X-axes:
    fig.update_xaxes(matches="x")

    # Format Y-axes:
    fig.update_yaxes(visible=False, range=[-1, 1], row=1, col=1)
    fig.update_yaxes(visible=False, range=[-1, 1], row=2, col=1)
    fig.update_yaxes(title_text="Power", row=3, col=1)

    # Layout and formatting:

    fig.update_xaxes(title_text="Time", row=3, col=1)

    fig.update_layout(
        title="Time Series Data Quality Analysis",
        height=850,
        width=1400,
        template="plotly_white",
        hovermode="x unified",
        dragmode="zoom",
    )

    # Time-range slider:
    fig.update_xaxes(rangeslider_visible=True, row=3, col=1)

    # Save interactive HTML:
    file_full_path = os.path.join(figures_folder_path, output_file_name)
    fig.write_html(file_full_path)
