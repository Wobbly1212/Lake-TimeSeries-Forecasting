# Lake Metrics Time Series Forecasting

End-to-end time series forecasting of two environmental targets — **Actual Flow Rate** and **Actual Lake Level** — using classical statistical models (ARIMA, SARIMAX, VAR) and a deep learning model (LSTM). Every modeling decision is grounded in exploratory data analysis, from stationarity tests to lag structure, so the results remain interpretable rather than black-box.

## Project Overview

Hydrological forecasting matters for flood prevention, reservoir planning, and water resource management. This project builds a reproducible pipeline that ingests daily lake observations, engineers time-aware features, benchmarks multiple forecasting approaches, and evaluates each one on the same held-out horizon so their trade-offs can be compared head-to-head.

The workflow follows ten explicit steps, each documented inline in the notebook:

1. **Data understanding** — schema, ranges, and quality checks
2. **Data cleaning & time reindexing** — building a proper datetime index
3. **Exploratory data analysis** — univariate and multivariate behavior
4. **Stationarity testing** — ADF tests and differencing decisions
5. **Feature engineering** — lag features, rolling statistics, seasonality encodings
6. **Data preparation** — chronological train/test split (no shuffling)
7. **Baseline models** — naive and seasonal-naive benchmarks
8. **Classical forecasting** — ARIMA, SARIMAX, and VAR
9. **Deep learning** — LSTM sequence model
10. **Evaluation and comparison** — MAE and RMSE across all models

## Dataset

The dataset (`data/lakes_fe.csv`) contains **6,603 daily observations** with four features:

| Column | Description |
| --- | --- |
| `Mean_Rainfall` | Daily mean rainfall |
| `Mean_Temp` | Daily mean temperature (°C) |
| `Actual_Flow_Rate` | Target 1 — measured flow rate |
| `Actual_Lake_Level` | Target 2 — measured lake surface level |

The original `Date` column is a sequential integer index; in the notebook it is converted to a synthetic daily `DatetimeIndex` starting at `2000-01-01` so that classical models can leverage frequency information.

## Results

All models are evaluated on the same chronological hold-out using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).

| Model     | Target      | MAE     | RMSE    |
| --------- | ----------- | ------- | ------- |
| ARIMA     | Flow Rate   | 1.8809  | 3.2011  |
| ARIMA     | Lake Level  | 1.1263  | 1.4279  |
| SARIMAX   | Flow Rate   | 1.6942  | 3.4973  |
| SARIMAX   | Lake Level  | 139.448 | 167.495 |
| VAR       | Flow Rate   | 3.1652  | 5.0141  |
| VAR       | Lake Level  | 2.4826  | 3.6123  |
| **LSTM**  | Flow Rate   | 1.9382  | 3.3039  |
| **LSTM**  | Lake Level  | **0.9642** | **1.2284** |

> The LSTM's `MinMaxScaler` is fit on the **training period only** (not the full series), so the reported errors are free of look-ahead leakage. The run is seeded for reproducibility — re-running the LSTM cell reproduces the numbers above.

**Takeaways:**

- **LSTM** delivers the best lake-level forecasts, capturing long-range dependencies that classical models miss.
- **ARIMA** is remarkably close to LSTM on lake level, confirming the strong autocorrelation structure observed during EDA.
- **SARIMAX** works well on flow rate but fails to converge on lake level — a reminder that exogenous regressors are not a free lunch.
- **VAR** underperforms the univariate models on both targets; the cross-series coupling it exploits is weaker than the within-series dynamics.

## Repository Structure

```
Lake-TimeSeries-Forecasting/
├── data/
│   └── lakes_fe.csv                       # Daily lake observations
├── notebooks/
│   └── time_series_analysis.ipynb         # End-to-end analysis and modeling
├── reports/
│   ├── time_series_analysis_report.pdf    # Written report
│   └── time_series_analysis_slides.pdf    # Presentation deck
├── requirements.txt
├── LICENSE
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10+
- `pip` or `conda`

### Setup

```bash
git clone https://github.com/Wobbly1212/Lake-TimeSeries-Forecasting.git
cd Lake-TimeSeries-Forecasting

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Run the notebook

```bash
jupyter lab notebooks/time_series_analysis.ipynb
```

The notebook loads the dataset from `../data/lakes_fe.csv`, so run it from the `notebooks/` directory (Jupyter does this by default).

## Tech Stack

- **Data & numerics:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`
- **Classical forecasting:** `statsmodels` (ARIMA, SARIMAX, VAR), `pmdarima`
- **Deep learning:** `tensorflow` / `keras` (LSTM)
- **Metrics & utilities:** `scikit-learn`

## Author

**Diako Darabi** — M.Sc. Data Science
GitHub: [@Wobbly1212](https://github.com/Wobbly1212)

## License

Released under the MIT License. See [`LICENSE`](LICENSE) for details.
