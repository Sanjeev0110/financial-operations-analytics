import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from churn import NUM, CAT, snapshot

def test_snapshot_uses_only_active_customers_and_future_labels():
    c = pd.DataFrame({"signup_date": pd.to_datetime(["2023-01-01"] * 3 + ["2024-01-01"]),
                      "churn_date": pd.to_datetime(["2023-05-01", "2023-08-01", None, None])})
    active, label = snapshot(c, "2023-06-30")
    assert list(active.index) == [1, 2]
    assert list(label) == [1, 0]

def test_no_leaky_features():
    assert not set(NUM + CAT) & {"recency_days", "lifetime_months", "total_revenue", "clv",
                                 "transaction_count", "churn_date", "is_churned"}
