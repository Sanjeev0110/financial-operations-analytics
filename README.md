# Financial Operations Analytics

Revenue forecasting, churn prediction and customer segmentation for a subscription business, in Python.

> **Note:** the data is synthetic. It comes from the generator in a course capstone notebook by Dr. Ashok Kumar Sharma. The results demonstrate the method and do not describe a real company.

## Questions answered

1. How much revenue can be expected over the next 12 months?
2. Which active customers are most likely to cancel?
3. Which customer segments and plans bring in the most revenue?

## Key results

| Measure | Result |
|---|---|
| Total revenue (2020 to 2024) | $35.8M |
| Forecast, next 12 months | $15.7M |
| Forecast backtest error (MAPE) | 0.64% |
| Churn model ROC AUC on the test period | 0.82 |
| Churn among the riskiest 10% of customers | 6.7% (overall: 2.0%) |

Full tables are in [outputs/RESULTS.md](outputs/RESULTS.md).

## Charts

![Revenue forecast](financial-operations-analytics/outputs/figures/01_revenue_forecast.png)
![Churn drivers](financial-operations-analytics/outputs/figures/02_churn_drivers.png)
![Cohort retention](financial-operations-analytics/outputs/figures/03_cohort_retention.png)
![RFM segments](financial-operations-analytics/outputs/figures/04_rfm_segments.png)
![Revenue by plan](financial-operations-analytics/outputs/figures/05_revenue_by_plan.png)

## Method

- **Forecasting:** ARIMA, Prophet, damped Holt and a recent-trend baseline, compared on rolling 6-month hold-outs. The same test picked the model, so its error is somewhat optimistic.
- **Churn:** Logistic Regression, Random Forest and Gradient Boosting predict cancellation within 6 months. Models were trained at June 2023, chosen at December 2023 and tested at June 2024.
- **Avoiding data leakage:** total revenue and recency are excluded from the churn model, because they are measured after a customer has left.
- **Customer analysis:** cohort retention, RFM segmentation, plan comparison and a profit simulation.

## Project structure

```
data/              input CSV files
src/               analysis code
tests/             churn model checks
outputs/           results, CSV files and charts
run_all.py         runs the whole analysis
requirements.txt   Python libraries
```

## How to run

```bash
pip install -r requirements.txt
python run_all.py
python -m pytest
```

## Limitations

- Churn is rare in the test period, so most customers on the at-risk list will not leave.
- The synthetic churn pattern is simpler than real customer behaviour.
- There is no cost data. The profit simulation assumes a 65 to 85% gross margin and $10 to $40 per support ticket.

## Tools

Python, pandas, NumPy, scikit-learn, statsmodels, Prophet, Matplotlib
