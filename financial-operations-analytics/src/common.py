from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT, FIG = ROOT / "outputs", ROOT / "outputs" / "figures"

def load():
    d = ROOT / "data"
    c = pd.read_csv(d / "financial_customers.csv", parse_dates=["signup_date", "churn_date"])
    t = pd.read_csv(d / "financial_transactions.csv", parse_dates=["transaction_date"])
    assert c.customer_id.is_unique and t.transaction_id.is_unique, "duplicate ids"
    assert t.customer_id.isin(c.customer_id).all() and (t.amount > 0).all(), "bad transactions"
    m = t.groupby(t.transaction_date.dt.to_period("M")).amount.sum().to_timestamp().asfreq("MS")
    assert m.notna().all(), "missing months"
    return c, t, m

def save(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=130)
    plt.close()
