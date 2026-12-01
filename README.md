# XGBoost Multi-Step Time Series Forecasting with Optuna

## 1. Project Overview

This project implements a time-series forecasting framework based on **XGBoost**, with hyperparameter optimisation performed using **Optuna**.

The objective is to investigate and compare two forecasting strategies:

- **One-step-ahead forecasting:** predictions are generated using the actual historical observations available in the test dataset.
- **Recursive multi-step forecasting:** predictions are generated iteratively, using previously forecasted values to construct the input features for subsequent predictions.

The project uses electricity generation data from EirGrid and explores how lagged observations, calendar information, cyclical time representations and rolling statistical features can improve forecasting performance.

The implementation also incorporates time-series cross-validation to ensure that hyperparameter optimisation respects the chronological structure of the data.

## 2. Methodology

The forecasting framework consists of the following stages:

1. Data loading and preprocessing.
2. Missing-value imputation.
3. Time-series feature engineering.
4. Chronological training-validation and test splitting.
5. XGBoost hyperparameter optimisation using Optuna.
6. Final model training.
7. One-step-ahead forecasting.
8. Recursive multi-step forecasting.
9. Forecast evaluation and visualisation.

## 3. Dataset

The project uses electricity generation data from EirGrid.

The dataset is stored in:

`data/EirGrid_data.csv`

The target variable is:

- `actual_generation_mw`: actual electricity generation, measured in MW.

The timestamp is used as the time-series index to preserve the chronological ordering of observations.

The implementation assumes a 15-minute sampling frequency, corresponding to:

- 4 observations per hour.
- 96 observations per day.
- 672 observations per week.

## 4. Data Preprocessing

The preprocessing stage includes:

- Loading the original CSV dataset using Pandas.
- Converting timestamps into Pandas datetime objects.
- Sorting observations chronologically.
- Setting the datetime column as the DataFrame index.
- Handling missing observations using forward-fill imputation (`ffill`).

The resulting dataset is used for feature engineering and model development.

## 5. Feature Engineering

A collection of temporal and statistical features is constructed to capture short-term dependencies, daily and weekly patterns, and temporal seasonality.

### 5.1 Lag Features

Lagged observations are used to provide historical information to the forecasting model.

| Feature | Description |
|---|---|
| `lag_1` | Previous observation (15 minutes) |
| `lag_2` | Two observations before |
| `lag_3` | Three observations before |
| `lag_4` | Four observations before (1 hour) |
| `lag_day` | Observation from the previous day (96 steps) |
| `lag_week` | Observation from the previous week (672 steps) |

### 5.2 Calendar Features

Calendar information is extracted from the datetime index:

- Hour of the day.
- Day of the week.
- Day of the month.
- Month.
- Quarter.
- Weekend indicator.

These features allow the model to identify recurring temporal patterns.

### 5.3 Cyclical Features

To represent the cyclical nature of time variables, sine and cosine transformations are applied to the hour of the day and day of the week.

The transformations are:

**Hour of the day:**

$$
hour_{sin} = \sin\left(\frac{2\pi h}{24}\right)
$$

$$
hour_{cos} = \cos\left(\frac{2\pi h}{24}\right)
$$

**Day of the week:**

$$
dow_{sin} = \sin\left(\frac{2\pi d}{7}\right)
$$

$$
dow_{cos} = \cos\left(\frac{2\pi d}{7}\right)
$$

This representation preserves the cyclical relationships between time periods, such as the proximity between 23:00 and 00:00.

### 5.4 Rolling Statistical Features

Rolling statistics are calculated to capture local temporal behaviour:

- Daily rolling mean.
- Daily rolling standard deviation.
- Weekly rolling mean.
- Weekly rolling standard deviation.

The rolling windows correspond to 96 observations (one day) and 672 observations (one week).

All rolling statistics are shifted by one observation before calculation to prevent the current target value from entering its own input features.

## 6. Training, Validation and Test Strategy

The dataset is divided chronologically into two main subsets:

- **Training-validation dataset:** 80% of the observations.
- **Test dataset:** remaining 20%.

The test dataset is kept separate from hyperparameter optimisation and final model fitting.

### Time-Series Cross-Validation

Hyperparameter optimisation uses Scikit-learn's `TimeSeriesSplit` with five splits.

This approach preserves chronological ordering:

- Each training fold contains observations preceding its validation fold.
- Validation observations occur after the corresponding training observations.
- Training sets expand progressively across the folds.

The average validation RMSE across the five folds is used as the optimisation objective.

## 7. Hyperparameter Optimisation with Optuna

Optuna is used to optimise the XGBoost model hyperparameters through its Tree-structured Parzen Estimator (TPE) sampler.

The optimisation process consists of 50 trials.

The following hyperparameters are optimised:

| Hyperparameter | Search range |
|---|---|
| `n_estimators` | 100–800 |
| `max_depth` | 2–10 |
| `learning_rate` | 0.01–0.3 (log scale) |

The following parameters are kept fixed:

- `subsample = 0.8`
- `colsample_bytree = 0.8`
- `objective = reg:squarederror`
- `random_state = 42`

The optimisation objective is to minimise the average RMSE obtained through five-fold time-series cross-validation.

Once optimisation is completed, the best hyperparameters are used to train the final XGBoost model on the complete training-validation dataset.

## 8. Forecasting Strategies

Two forecasting approaches are implemented and compared.

### 8.1 One-Step-Ahead Forecasting

In the one-step-ahead approach, the model predicts the target value at each timestamp in the test dataset using the corresponding input features.

The features are constructed using the actual historical observations available in the test period.

This approach evaluates the model's ability to predict the next observation when the latest actual observations are available.

### 8.2 Recursive Multi-Step Forecasting

The recursive forecasting approach generates predictions iteratively across the entire test period.

At each forecasting step:

1. Historical lag features are constructed using previously observed or forecasted target values.
2. Calendar and cyclical features are generated from the current timestamp.
3. Rolling statistical features are updated using the available historical and forecasted values.
4. The trained XGBoost model generates the next prediction.
5. The predicted value is fed back into the forecasting dataset and used to construct the features for the next forecasting step.

This process is repeated until the entire test horizon has been forecasted.

Unlike one-step-ahead forecasting, recursive forecasting does not use actual target observations from the test period to update its lag and rolling features.

This makes it a more realistic evaluation of long-horizon forecasting performance when future observations are unavailable.

## 9. Model Evaluation

Forecasting performance is evaluated using three standard regression metrics.

**Mean Absolute Error (MAE)**

$$
MAE = \frac{1}{N}\sum_{i=1}^{N}|y_i-\hat{y}_i|
$$

**Root Mean Squared Error (RMSE)**

$$
RMSE = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(y_i-\hat{y}_i)^2}
$$

**Mean Absolute Percentage Error (MAPE)**

$$
MAPE = \frac{100}{N}\sum_{i=1}^{N}
\left|\frac{y_i-\hat{y}_i}{y_i}\right|
$$

The metrics are calculated for:

- One-step-ahead forecasting across the complete test dataset.
- Recursive multi-step forecasting over the first three days of the test dataset (288 observations).

The shorter recursive forecasting evaluation allows the two forecasting strategies to be compared over the same initial test horizon.

## 10. Visualisation and Outputs

The project generates static plots using Matplotlib and interactive time-series visualisations using Plotly.

### Generated Figures

The `figures/` directory contains:

- `Data_training_validation_test_split.png`: chronological training-validation and test split.
- `Time_series_actual_1step_forecasting.png`: actual versus one-step-ahead forecasts.
- `Time_series_actual_multi_step_forecasting.png`: actual versus recursive multi-step forecasts.
- `Time_series_actual_1step_multistep_forecast_short.png`: comparison of actual, one-step and recursive multi-step forecasts over a shorter period.

Interactive HTML versions of the forecasting comparisons are also generated.

### Generated Outputs

The `outputs/` directory contains:

- `df_features_imputed.txt`: engineered features after preprocessing and imputation.
- `df_features_forecasted.txt`: dataset containing the recursively forecasted target values and associated features.

The evaluation metrics and optimised hyperparameters are printed to the console.

## 11. Project Structure

```text
Optuna_XGBoost_multistep_forecasting/
│
├── data/
│   └── EirGrid_data.csv
│
├── figures/
│   ├── Data_training_validation_test_split.png
│   ├── Time_series_actual_1step_forecasting.png
│   ├── Time_series_actual_multi_step_forecasting.png
│   └── Time_series_actual_1step_multistep_forecast_short.png
│
├── outputs/
│   ├── df_features_imputed.txt
│   └── df_features_forecasted.txt
│
├── src/
│   ├── main.py
│   ├── data_preprocessing.py
│   └── my_ts_library.py
│
├── .gitignore
└── README.md
```

## 12. Installation and Requirements

The project is implemented in Python.

The main dependencies are:

- Python
- NumPy
- Pandas
- Matplotlib
- Plotly
- XGBoost
- Optuna
- Scikit-learn
- SymPy

Install the dependencies using:

```bash
pip install numpy pandas matplotlib plotly xgboost optuna scikit-learn sympy
```

### Running the Project

**1. Clone the repository:**

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

**2. Navigate to the project directory:**

```bash
cd Optuna_XGBoost_multistep_forecasting
```

**3. Run the main script from the project root:**

```bash
python src/main.py
```

Make sure that the `data/`, `figures/` and `outputs/` directories exist before running the script.

## 13. Technologies

- **Python** – programming language.
- **Pandas / NumPy** – data manipulation and numerical computations.
- **XGBoost** – gradient-boosted decision trees for regression.
- **Optuna** – hyperparameter optimisation using TPE.
- **Scikit-learn** – time-series cross-validation and model evaluation.
- **Matplotlib / Plotly** – static and interactive visualisations.

---

**Project focus:** Time-Series Forecasting | Machine Learning | XGBoost | Hyperparameter Optimisation | Optuna | Recursive Multi-Step Forecasting | Electricity Generation