# Financial Operations Analytics

Revenue forecasting, churn prediction, cohort, RFM and plan analysis for a subscription business.

**The data is synthetic.** It comes from the generator in the course capstone notebook (Dr. Ashok Kumar Sharma). Treat the results as a demonstration of method, not as facts about a real business.

## Run

    pip install -r requirements.txt
    python run_all.py
    python -m pytest

Results: [outputs/RESULTS.md](outputs/RESULTS.md). Charts: `outputs/figures/`.

## Method
- **Forecast:** four models, compared by average 6-month-ahead error over rolling hold-outs. The reported error was also used to pick the model, so it is somewhat optimistic.
- **Churn:** predicts cancellation within 6 months, using only active customers at a snapshot date. Trained at June 2023, model chosen at December 2023, tested at June 2024.
- **Why not total revenue or recency as inputs:** they are measured after a customer has left, so they reveal the answer.
- **RFM:** every active customer pays monthly, so segments rest on tenure and spend.

![Forecast](outputs/figures/01_revenue_forecast.png)
![Churn drivers](outputs/figures/02_churn_drivers.png)

## Limits
- Churn is rare in the test period (about 2%), so most customers on the watch list will not leave. Use it to decide who to contact first.
- In the generator, churn happens 90 to 729 days after signup and depends on usage score. Real customers will not be this tidy.
- Usage, NPS and ticket values are single snapshots with no history.
- There is no cost data. The profit simulation assumes 65-85% gross margin and $10-40 per support ticket.
