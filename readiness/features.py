"""Feature table, chronological split and imputation."""
from dataclasses import dataclass

import duckdb
import pandas as pd

from .config import ROOT

WATCH = ["steps", "very_active", "sedentary", "rhr", "sleep_min", "sleep_eff", "sleep_7d", "rhr_dev", "steps_dev"]
SELF_REPORT = ["fatigue", "mood", "readiness", "sleep_quality", "soreness", "stress", "ready_base", "ready_dev"]
TRAINING = ["load", "load_7d", "load_28d", "load_ratio"]
FEATURES = WATCH + SELF_REPORT + TRAINING + ["dow"]
PERSONAL = ["ready_base", "ready_dev", "rhr_dev", "steps_dev"]
GENERIC = [c for c in FEATURES if c not in PERSONAL]


def to_days(daily):
    """Mark recorded days and insert the missing calendar days as empty rows."""
    daily = daily.assign(date=pd.to_datetime(daily["date"]), recorded=1).sort_values(["pid", "date"])
    parts = []
    for pid, group in daily.groupby("pid"):
        group = group.set_index("date")
        group = group.reindex(pd.date_range(group.index.min(), group.index.max(), name="date"))
        group["pid"], group["recorded"] = pid, group["recorded"].fillna(0)
        parts.append(group.reset_index())
    return pd.concat(parts, ignore_index=True)


def add_smoothing(table, daily, weights):
    """Exponentially smoothed readiness up to and including day t, one column per weight.

    The first report starts the average; days without a report leave it unchanged.
    """
    reports = daily.dropna(subset=["readiness"]).assign(date=lambda d: pd.to_datetime(d["date"]))
    reports = reports.sort_values(["pid", "date"])[["pid", "date", "readiness"]]
    for weight in weights:
        reports[f"smooth_{weight:.2f}"] = reports.groupby("pid")["readiness"].transform(
            lambda s, a=weight: s.ewm(alpha=a, adjust=False).mean())
    out = table.merge(reports.drop(columns="readiness"), on=["pid", "date"], how="left", validate="one_to_one")
    out.index = table.index
    return out


def build_features(daily, min_days):
    sql = (ROOT / "sql" / "features.sql").read_text(encoding="utf-8").replace("{MIN_DAYS}", str(int(min_days)))
    with duckdb.connect() as con:
        con.register("days", to_days(daily))
        return con.execute(sql).df()


def chronological_split(table, fraction):
    """Boolean mask of training rows: the first `fraction` of every person's transitions."""
    return (table.groupby("pid")["date"].rank(pct=True) <= fraction).to_numpy()


def impute(table, train_mask):
    """Fill missing predictors with the medians of the training rows."""
    X = table[FEATURES].astype(float)
    return X.fillna(X[train_mask].median())


@dataclass
class Holdout:
    table: pd.DataFrame
    train: pd.Series
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series

    @property
    def test_rows(self):
        return self.table[~self.train]


def make_holdout(table, fraction):
    train = chronological_split(table, fraction)
    X = impute(table, train)
    return Holdout(table, train, X[train], table.loc[train, "y"], X[~train], table.loc[~train, "y"])
