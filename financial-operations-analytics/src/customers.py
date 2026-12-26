"""Cohort retention, RFM segments, lifetime value and a profit simulation."""
import numpy as np
import pandas as pd
from common import OUT, plt, save

def cohorts(c, t):
    x = t.merge(c[["customer_id", "signup_date"]], on="customer_id")
    x["cohort"] = x.signup_date.dt.to_period("M")
    x["age"] = ((x.transaction_date.dt.year - x.signup_date.dt.year) * 12
                + x.transaction_date.dt.month - x.signup_date.dt.month)
    grid = x.pivot_table(index="cohort", columns="age", values="customer_id", aggfunc="nunique")
    ret = grid.div(grid[0], axis=0) * 100
    ret.round(1).to_csv(OUT / "cohort_retention_pct.csv")
    plt.figure(figsize=(12, 9))
    plt.imshow(ret, aspect="auto", cmap="viridis")
    plt.yticks(range(0, len(ret), 6), ret.index[::6].astype(str))
    plt.xlabel("Months since signup")
    plt.colorbar(label="% of cohort still paying")
    plt.title("Cohort retention")
    save("03_cohort_retention.png")

def rfm(c, t):
    today = t.transaction_date.max()
    r = t[t.customer_id.isin(c[c.is_churned == 0].customer_id)].groupby("customer_id").agg(
        recency=("transaction_date", lambda s: (today - s.max()).days),
        frequency=("amount", "size"), monetary=("amount", "sum"))
    score = lambda s, asc: pd.qcut(s.rank(method="first", ascending=asc), 5, labels=False) + 1
    r["r"], r["f"], r["m"] = score(r.recency, False), score(r.frequency, True), score(r.monetary, True)
    # Active subscribers all pay monthly, so tenure (f) and spend (m) separate them far better than recency.
    r["rfm_segment"] = np.select(
        [(r.f >= 4) & (r.m >= 4), r.m >= 4, r.f >= 4, r.f <= 2],
        ["Champions", "High value, newer", "Loyal, lower spend", "Newer, lower spend"], "Core")
    r.to_csv(OUT / "rfm_segmentation.csv")
    s = r.groupby("rfm_segment").agg(customers=("monetary", "size"), revenue=("monetary", "sum")).sort_values("revenue")
    s.revenue.plot.barh(figsize=(9, 4))
    plt.title("Revenue to date by segment, active customers ($)")
    save("04_rfm_segments.png")
    return s

def profitability(c, ticket_cost=(10, 40), margin=(0.65, 0.85), runs=10_000):
    """The data has no costs, so margin and ticket cost are ASSUMED ranges."""
    a = c[c.is_churned == 0]
    rng = np.random.default_rng(42)
    profit = a.mrr.sum() * rng.uniform(*margin, runs) - a.support_tickets.sum() / 12 * rng.uniform(*ticket_cost, runs)
    by_plan = c.groupby("plan").agg(customers=("mrr", "size"), revenue=("total_revenue", "sum"),
                                    avg_value=("total_revenue", "mean"), churn_pct=("is_churned", "mean"))
    by_plan.churn_pct *= 100
    by_plan = by_plan.sort_values("revenue", ascending=False)
    by_plan.round(2).to_csv(OUT / "plan_profile.csv")
    by_plan.revenue.sort_values().plot.barh(figsize=(9, 4))
    plt.title("Revenue to date by plan ($)")
    save("05_revenue_by_plan.png")
    return {"p5": np.percentile(profit, 5), "p50": np.median(profit), "p95": np.percentile(profit, 95), "by_plan": by_plan}
