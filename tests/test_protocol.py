"""Checks of the properties the paper relies on. Run with: python -m pytest"""
import numpy as np
import pandas as pd
import pytest

from readiness import explain, features, lopo, robustness, stats
from readiness.config import load_config
from readiness.holdout import ar1_forecast, references, smoothing_forecast

CFG = load_config()


def toy(dates, readiness, pid="p01", **columns):
    table = pd.DataFrame({"date": pd.to_datetime(dates), "readiness": readiness, "pid": pid})
    for name in ["steps", "very_active", "sedentary", "rhr", "sleep_min", "sleep_eff", "fatigue", "mood",
                 "sleep_quality", "soreness", "stress", "load"]:
        table[name] = np.asarray(columns.get(name, np.arange(len(table), dtype=float)), dtype=float)
    return table


@pytest.fixture(scope="module")
def daily():
    path = CFG["paths"]["daily"]
    if not path.exists():
        pytest.skip("processed PMData table not available")
    return pd.read_parquet(path)


def test_baseline_ends_yesterday():
    days = toy(pd.date_range("2020-01-01", periods=5), [2.0, 4, 6, 8, 5])
    row = features.build_features(days, 1).set_index("date").loc[pd.Timestamp("2020-01-03")]
    assert row["ready_base"] == 3 and row["ready_dev"] == 3 and row["y"] == 8


def test_windows_count_calendar_days_and_gaps_are_not_paired():
    dates = ["2020-01-01", "2020-01-02", "2020-01-20", "2020-01-21"]
    days = toy(dates, [5.0, 5, 5, 5], load=[100, 100, 10, 0])
    table = features.build_features(days, 0).set_index("date")
    assert table.loc[pd.Timestamp("2020-01-20"), "load_7d"] == 10
    assert pd.Timestamp("2020-01-02") not in table.index          # next report is 18 days later


def test_imputation_ignores_test_rows():
    table = pd.DataFrame(1.0, index=range(4), columns=features.FEATURES).assign(pid="p01")
    table["rhr"] = [50.0, np.nan, 90.0, np.nan]
    train = np.array([True, True, False, False])
    assert features.impute(table, train)["rhr"].tolist() == [50, 50, 90, 50]


def test_split_sizes_and_order(daily):
    table = features.build_features(daily, CFG["min_recorded_days"])
    data = features.make_holdout(table, CFG["train_fraction"])
    assert (len(table), len(data.X_train), len(data.X_test)) == (1324, 920, 404)
    dates = data.table.groupby(["pid", data.train])["date"].agg(["min", "max"]).unstack()
    assert (dates["max"][True] < dates["min"][False]).all()
    assert not data.X_train.isna().any().any() and not data.X_test.isna().any().any()


def test_training_data_do_not_depend_on_the_future(daily):
    """Changing every value after the training period must leave the training matrix unchanged."""
    table = features.build_features(daily, CFG["min_recorded_days"])
    data = features.make_holdout(table, CFG["train_fraction"])
    last = data.test_rows.groupby("pid")["date"].min()
    changed = daily.copy()
    future = changed["date"] > changed["pid"].map(last)
    numeric = changed.columns.difference(["pid", "date"])
    changed[numeric] = changed[numeric].astype(float)
    changed.loc[future, numeric] = changed.loc[future, numeric] * 3 + 1
    again = features.make_holdout(features.build_features(changed, CFG["min_recorded_days"]), CFG["train_fraction"])
    pd.testing.assert_frame_equal(data.X_train, again.X_train)


def test_references_and_ar1():
    rows = pd.DataFrame({"pid": "p01", "readiness": [1.0, 2, 3], "y": [3.0, 5, 7], "mean_to_today": [1.0, 1.5, 2]})
    assert references(rows)["Equal blend"].tolist() == [1, 1.75, 2.5]
    assert np.allclose(ar1_forecast(rows, rows), rows["y"])


def test_deletion_replaces_only_the_top_features():
    X = pd.DataFrame({"a": [0.0, 2.0], "b": [1.0, 3.0]})

    class Sum:
        def predict(self, table):
            return table.sum(axis=1).to_numpy()

    data = features.Holdout(None, None, X, X.sum(axis=1), X, X.sum(axis=1))
    curve = explain.deletion_curves(Sum(), {"m": ["a", "b"]}, data, {"deletion_steps": 2})
    assert curve["m"].tolist() == [1, 2]


def test_sign_test_matches_the_paper():
    wins, p = stats.sign_test([-1] * 11 + [1] * 5)
    assert wins == 11 and round(p, 3) == 0.210


def test_training_load_compares_days_of_the_same_person():
    days = toy(pd.date_range("2020-01-01", periods=5), [5.0, 7, 3, 6, 4], load=[500, 0, 450, 0, 0])
    row = robustness.training_load(days).loc["p01"]
    assert row["n_hard"] == 2 and row["n_rest"] == 2
    assert row["hard"] == 6.5 and row["rest"] == 3.5


def test_smoothing_uses_reports_up_to_today_and_skips_missing_days():
    days = toy(pd.date_range("2020-01-01", periods=5), [4.0, 8, np.nan, 6, 6])
    table = pd.DataFrame({"pid": "p01", "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-04"])})
    assert features.add_smoothing(table, days, [0.5])["smooth_0.50"].tolist() == [4, 6, 6]


def test_smoothing_weight_comes_from_the_training_rows():
    train = pd.DataFrame({"y": [1.0, 2], "smooth_0.20": [1.0, 2], "smooth_0.80": [3.0, 4]})
    test = pd.DataFrame({"y": [9.0], "smooth_0.20": [5.0], "smooth_0.80": [9.0]})
    forecast, weight = smoothing_forecast(train, test)
    assert weight == 0.2 and forecast.tolist() == [5]


def test_smoothing_of_training_rows_does_not_depend_on_the_future(daily):
    table = features.build_features(daily, CFG["min_recorded_days"])
    before = features.add_smoothing(table, daily, CFG["smoothing_weights"])
    cut = pd.Timestamp("2020-02-01")
    changed = daily.assign(readiness=daily["readiness"].where(pd.to_datetime(daily["date"]) <= cut, 9.0))
    after = features.add_smoothing(table, changed, CFG["smoothing_weights"])
    past = table["date"] <= cut
    columns = [c for c in before if c.startswith("smooth_")]
    pd.testing.assert_frame_equal(before.loc[past, columns], after.loc[past, columns])


def test_threshold_sweep_keeps_people_inside_both_limits():
    people = pd.DataFrame({"mean_readiness": [5.0, 7.5], "sd_readiness": [0.4, 1.5], "Persistence": [1.0, 3.0],
                           "Personalized": [2.0, 1.0]}, index=["p01", "p05"])
    sweep = lopo.threshold_sweep(people, pd.DataFrame({"y": [5.0]})).set_index(["sd_limit", "mean_limit"])
    assert sweep.loc[(0, 1), "people"] == 1 and not sweep.loc[(0, 1), "p05_kept"]
    assert sweep.loc[(0.5, 3), "people"] == 1 and sweep.loc[(0.5, 3), "p05_kept"]
    assert sweep.loc[(0, 3), "Persistence"] == 2
