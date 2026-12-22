# Bank Deposit Time Series Forecasting

**R | Financial Analytics | ARIMA | Exponential Smoothing | Model Validation**

## Business objective

Forecast total deposits at U.S. commercial banks to illustrate how time series models can support liquidity planning, financial forecasting and scenario assessment. This academic project compares multiple forecasting approaches rather than assuming one model is best.

## Data and analytical approach

- Data: Federal Reserve Economic Data (FRED), series DPSACBW027SBOG. [Source](https://fred.stlouisfed.org/series/DPSACBW027SBOG)
- The analysis treats the supplied observations as a monthly time series and uses interpolation for missing values.
- Stationarity testing (ADF), differencing, ACF and PACF analysis.
- Chronological 80/20 training and validation split.
- Compared mean, naive, seasonal naive, trend/seasonal regression, ETS and ARIMA models.
- Compared RMSE, MAE, MAPE, MASE, AICc and residual diagnostics where appropriate.

## Results and business relevance

The project selected an ARIMA model with second differencing after comparing validation accuracy, information criteria and residual diagnostics. The final script generates a 24-period forecast with 80% and 95% prediction intervals. Forecast ranges are more useful for planning than treating a single estimate as certain. The results are historical academic analysis, not a live forecast or financial recommendation.

## Repository contents

| File | Purpose |
| --- | --- |
| [bank_deposit_forecasting_code.R](bank_deposit_forecasting_code.R) | Complete R analysis and visualization workflow |
| [DPSACBW027SBOG.csv](DPSACBW027SBOG.csv) | Input time series used in the study |
| [bank_deposit_forecasting_report.pdf](bank_deposit_forecasting_report.pdf) | Detailed model comparison and results |

## Reproduce

1. Download or clone this repository.
2. Install the R packages tidyverse, forecast and tseries.
3. Run the R script from the repository root. The analysis exports comparison tables, model diagnostics and forecast charts.
4. Before adapting to current data, verify the source observation frequency, date coverage and units against the FRED download and set the time series frequency accordingly.

**Author:** Awuonda Rubby | University of South Dakota
