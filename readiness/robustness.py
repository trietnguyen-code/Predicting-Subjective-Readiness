"""Extra checks: feature groups, repeated stability splits, and training load within participants."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

from .explain import Explainers
from .features import FEATURES, SELF_REPORT, TRAINING, WATCH, impute
from .models import make_model
from .stats import cluster_bootstrap, sign_test

READINESS = ["readiness", "ready_base", "ready_dev"]
FEATURE_SETS = {
    "All 22 features": FEATURES,
    "Readiness history only": READINESS,
    "Without wearables": [c for c in FEATURES if c not in WATCH],
    "Without workload": [c for c in FEATURES if c not in TRAINING],
    "Without other wellness items": [c for c in FEATURES if c not in SELF_REPORT or c in READINESS],
}


def ablation(table, data, cfg):
    """Refit the ensemble on each feature set, for the holdout (all seeds) and for LOPO."""
    name, seed = cfg["lopo"]["model"], cfg["lopo"]["seed"]
    params, test_pid = cfg["models"][name], data.test_rows["pid"]
    people = sorted(table["pid"].unique())
    folds = [(p, (table["pid"] != p).to_numpy()) for p in people]
    filled = {p: impute(table, train) for p, train in folds}
    holdout_error, lopo_error, rows = {}, {}, []
    for label, columns in FEATURE_SETS.items():
        by_seed = [(make_model(name, params, s).fit(data.X_train[columns], data.y_train)
                    .predict(data.X_test[columns]) - data.y_test).abs() for s in cfg["seeds"]]
        holdout_error[label] = by_seed[0]
        lopo_error[label] = pd.Series({
            p: (make_model(name, params, seed).fit(filled[p].loc[train, columns], table.loc[train, "y"])
                .predict(filled[p].loc[~train, columns]) - table.loc[~train, "y"]).abs().mean()
            for p, train in folds})
        row = {"features": label, "n_features": len(columns), "holdout_mae": np.mean([e.mean() for e in by_seed]),
               "lopo_mae": lopo_error[label].mean()}
        if label != "All 22 features":
            change = holdout_error[label] - holdout_error["All 22 features"]
            row["holdout_change"] = change.mean()
            row["holdout_low"], row["holdout_high"] = cluster_bootstrap(change, test_pid, **cfg["bootstrap"])[0]
            change = lopo_error[label] - lopo_error["All 22 features"]
            row["lopo_change"] = change.mean()
            row["lopo_low"], row["lopo_high"] = cluster_bootstrap(change, people, **cfg["bootstrap"])[0]
            row["people_better_than_all"] = sign_test(change.round(12))[0]
        rows.append(row)
    return pd.DataFrame(rows)


def one_split(split, data, params, settings):
    """Rank correlations between two models trained on disjoint random halves of the participants."""
    explainers, pid = Explainers(data, settings), data.table.loc[data.train, "pid"]
    people = np.array(sorted(pid.unique()))
    half = np.random.RandomState(split).permutation(people)[: len(people) // 2]
    first = pid.isin(half).to_numpy()
    one, two = (explainers.rank(make_model(settings["model"], params, 0).fit(data.X_train[r], data.y_train[r]))[0]
                for r in (first, ~first))
    return [{"split": split, "method": m, "rank_correlation": spearmanr(one[m], two[m])[0],
             "halves_with_same_top2": sum(set(s[m].nlargest(2).index) == {"readiness", "ready_base"}
                                          for s in (one, two))} for m in one]


def stability(data, cfg):
    """Repeat the split many times, because one split of 16 people says little."""
    settings, splits = cfg["explain"], cfg["robustness"]["stability_splits"]
    rows = Parallel(n_jobs=cfg["robustness"]["workers"], verbose=5)(
        delayed(one_split)(i, data, cfg["models"][settings["model"]], settings) for i in range(splits))
    rows = pd.DataFrame(sum(rows, []))
    groups = rows.groupby("method")
    summary = groups["rank_correlation"].agg(["mean", "std", "min", "max"])
    summary["share_of_halves_with_same_top2"] = groups["halves_with_same_top2"].sum() / (2 * groups.size())
    return rows, summary


def training_load(daily):
    """Next-day readiness after hard training (sRPE >= 400) and after rest, per participant."""
    after = daily[["pid", "date", "readiness"]].assign(date=pd.to_datetime(daily["date"]) - pd.Timedelta(days=1))
    days = daily.assign(date=pd.to_datetime(daily["date"])).drop(columns="readiness").merge(after, on=["pid", "date"])
    days = days.dropna(subset=["readiness"])
    kind = pd.cut(days["load"], [-np.inf, 0, 399.999, np.inf], labels=["rest", "light", "hard"])
    groups = days.groupby(["pid", kind], observed=False)
    means = groups["readiness"].agg(["mean", "size"]).unstack()
    out = pd.DataFrame({"n_rest": means["size"]["rest"], "n_hard": means["size"]["hard"],
                        "rest": means["mean"]["rest"], "hard": means["mean"]["hard"]})
    out["difference"] = out["hard"] - out["rest"]
    sleep = groups["sleep_min"].mean().unstack()
    out["sleep_before_difference"] = sleep["hard"] - sleep["rest"]
    return out
