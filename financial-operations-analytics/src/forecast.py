"""Compare forecasting models on rolling 6-month hold-outs, then forecast 12 months."""
import logging
import warnings
import numpy as np
import pandas as pd
from prophet import Prophet
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from common import OUT, plt, save

logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

def drift(y, h):
    step = (y.iloc[-1] - y.iloc[-7]) / 6
    return y.iloc[-1] + step * np.arange(1, h + 1)

def holt(y, h):
    return ExponentialSmoothing(y, trend="add", damped_trend=True).fit().forecast(h).values

def arima(y, h):
    return SARIMAX(y, order=(1, 1, 1), trend="c").fit(disp=False).forecast(h).values

def prophet(y, h):
    model = Prophet(weekly_seasonality=False, daily_seasonality=False)
    model.fit(pd.DataFrame({"ds": y.index, "y": y.values}))
    return model.predict(model.make_future_dataframe(h, freq="MS")).yhat.values[-h:]

MODELS = {"Recent trend (baseline)": drift, "Damped Holt": holt, "ARIMA(1,1,1)": arima, "Prophet": prophet}

def run(monthly):
    rows = []
    for name, f in MODELS.items():
        errors = []
        for end in range(len(monthly) - 18, len(monthly) - 5, 3):
            actual = monthly.iloc[end:end + 6].values
            errors += list(np.abs(f(monthly.iloc[:end], 6) - actual) / actual)
        rows.append({"model": name, "mape_pct": 100 * np.mean(errors)})
    scores = pd.DataFrame(rows).sort_values("mape_pct")
    scores.to_csv(OUT / "forecast_model_comparison.csv", index=False)
    best = scores.iloc[0]
    idx = pd.date_range(monthly.index[-1], periods=13, freq="MS")[1:]
    fc = pd.Series(MODELS[best.model](monthly, 12), idx)
    # Range from the backtest error; it is not a statistical confidence interval.
    band = fc * 2 * best.mape_pct / 100
    pd.DataFrame({"month": idx, "forecast": fc.values, "low": (fc - band).values,
                  "high": (fc + band).values}).to_csv(OUT / "revenue_forecast.csv", index=False)
    plt.figure(figsize=(11, 5))
    plt.plot(monthly, label="Actual")
    plt.plot(fc, "--", label=f"Forecast: {best.model}")
    plt.fill_between(idx, fc - band, fc + band, alpha=0.2)
    plt.title("Monthly revenue and 12-month forecast ($)")
    plt.legend()
    save("01_revenue_forecast.png")
    return {"model": best.model, "mape": best.mape_pct, "next12": fc.sum(), "scores": scores}
