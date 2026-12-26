"""Predict churn in the next 6 months using only what is known on the snapshot date."""
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from common import OUT, plt, save

NUM = ["mrr", "contract_length", "number_of_users", "support_tickets", "usage_score", "nps_score", "tenure_days"]
CAT = ["segment", "industry", "plan", "country"]

def snapshot(c, date, horizon=6):
    date = pd.Timestamp(date)
    active = c[(c.signup_date <= date) & ~(c.churn_date <= date)].copy()
    active["tenure_days"] = (date - active.signup_date).dt.days
    label = active.churn_date.le(date + pd.DateOffset(months=horizon)).astype(int)
    return active, label

def run(c):
    # Train labels end 2023-12-31; test snapshot is later, so no future information leaks.
    train, y_train = snapshot(c, "2023-06-30")
    valid, y_valid = snapshot(c, "2023-12-31")
    test, y_test = snapshot(c, "2024-06-30")
    prep = make_column_transformer((StandardScaler(), NUM), (OneHotEncoder(handle_unknown="ignore"), CAT))
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(300, min_samples_leaf=30, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=80, max_depth=2, random_state=42),
    }
    fitted, rows = {}, []
    for name, m in models.items():
        fitted[name] = make_pipeline(prep, m).fit(train[NUM + CAT], y_train)
        p = fitted[name].predict_proba(valid[NUM + CAT])[:, 1]
        rows.append({"model": name, "validation_auc": roc_auc_score(y_valid, p)})
    scores = pd.DataFrame(rows).sort_values("validation_auc", ascending=False)
    scores.to_csv(OUT / "churn_model_comparison.csv", index=False)
    best = scores.iloc[0].model
    model = fitted[best]
    p = model.predict_proba(test[NUM + CAT])[:, 1]
    top = y_test.values[p.argsort()[::-1][:len(p) // 10]].mean()
    result = {"model": best, "auc": roc_auc_score(y_test, p), "avg_precision": average_precision_score(y_test, p),
              "base_rate": y_test.mean(), "top10_rate": top, "scores": scores}

    imp = permutation_importance(model, test[NUM + CAT], y_test, scoring="roc_auc", n_repeats=10, random_state=42)
    pd.Series(imp.importances_mean, NUM + CAT).sort_values().plot.barh(figsize=(8, 5))
    plt.title("What the churn model relies on (drop in AUC when shuffled)")
    save("02_churn_drivers.png")

    now, _ = snapshot(c, c.signup_date.max())
    now["churn_probability"] = model.predict_proba(now[NUM + CAT])[:, 1]
    now = now.sort_values("churn_probability", ascending=False)
    watch = now.head(len(now) // 10)
    watch[["customer_id", "segment", "plan", "mrr", "usage_score", "tenure_days",
           "churn_probability"]].to_csv(OUT / "at_risk_customers.csv", index=False)
    result |= {"watch_n": len(watch), "watch_mrr": watch.mrr.sum(),
               "expected_lost_mrr": (now.mrr * now.churn_probability).sum()}
    return result
