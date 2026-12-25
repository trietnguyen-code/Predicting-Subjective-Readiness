"""Track 3: leave-one-person-out validation."""
import numpy as np
import pandas as pd

from .features import FEATURES, GENERIC, impute
from .holdout import references, smoothing_forecast
from .models import make_model
from .stats import cluster_bootstrap, sign_test


def predict_all(table, cfg):
    """Day-level forecasts; the forecast of a person never uses a model trained on that person."""
    settings, forecasts = cfg["lopo"], []
    params = cfg["models"][settings["model"]]
    for pid in sorted(table["pid"].unique()):
        train = (table["pid"] != pid).to_numpy()
        X, y, held_out = impute(table, train), table["y"], table[~train]
        out = held_out[["pid", "date", "y"]].assign(**references(held_out))
        out["Exp. smoothing"], out["Smoothing weight"] = smoothing_forecast(table[train], held_out)

        def forecast(name, params, columns, target=y):
            model = make_model(name, params, settings["seed"]).fit(X.loc[train, columns], target[train])
            return model.predict(X.loc[~train, columns])

        out["Generic"] = forecast(settings["model"], params, GENERIC)
        out["Personalized"] = forecast(settings["model"], params, FEATURES)
        out["Ridge personalized"] = forecast("Ridge", cfg["models"]["Ridge"], FEATURES)
        # Same ensemble, but trained on the deviation from the personal baseline.
        out["Personalized, deviation target"] = X.loc[~train, "ready_base"] + forecast(
            settings["model"], params, FEATURES, y - X["ready_base"])
        forecasts.append(out)
    return pd.concat(forecasts).sort_index()


def run(table, daily, cfg):
    """Return (per-person MAE, cohort summary, statistics, day-level forecasts)."""
    forecasts = predict_all(table, cfg)
    methods = [c for c in forecasts.columns if c not in ("pid", "date", "y", "Smoothing weight")]
    error = forecasts[methods].sub(forecasts["y"], axis=0)
    per_person = error.abs().groupby(forecasts["pid"]).mean()
    survey = daily.groupby("pid")["readiness"]
    per_person.insert(0, "n", forecasts.groupby("pid").size())
    per_person.insert(1, "mean_readiness", survey.mean())
    per_person.insert(2, "sd_readiness", survey.std())
    per_person.insert(3, "reports", survey.count())
    bias = error[["Generic", "Personalized"]].groupby(forecasts["pid"]).mean().add_prefix("Bias ")

    kept = per_person.drop(cfg["lopo"]["posthoc_excluded"])
    summary = pd.DataFrame({"mean_16": per_person[methods].mean(), "posthoc_13": kept[methods].mean(),
                            "pooled": error.abs().mean(),
                            "people_better_than_persistence":
                                per_person[methods].lt(per_person["Persistence"] - 1e-9, axis=0).sum()})
    tests = {}
    for a, b in [("Personalized", "Generic"), ("Personalized", "Persistence"), ("Personalized", "Equal blend"),
                 ("Equal blend", "Persistence"), ("Ridge personalized", "Persistence"), ("Exp. smoothing", "Persistence"),
                 ("Personalized", "Exp. smoothing"), ("Exp. smoothing", "Equal blend")]:
        for label, people in [("all_16", per_person), ("posthoc_13", kept)]:
            difference = (people[a] - people[b]).round(12)
            wins, p = sign_test(difference)
            ci, _ = cluster_bootstrap(difference, people.index, **cfg["bootstrap"])
            tests[f"{a} vs {b} ({label})"] = {"mean_difference": float(difference.mean()), "ci95": ci,
                                              "people_better": wins, "people": len(people), "sign_test_p": p}
    return per_person.join(bias), summary, tests, forecasts


def threshold_sweep(per_person, forecasts):
    """Repeat the post-hoc screening over a grid of limits: smallest SD, largest distance from the grand mean."""
    distance = (per_person["mean_readiness"] - round(forecasts["y"].mean(), 2)).abs()
    rows = []
    for sd_limit in np.arange(0, 1.01, 0.05).round(2):
        for mean_limit in np.arange(1, 3.01, 0.05).round(2):
            kept = per_person[(per_person["sd_readiness"] >= sd_limit) & (distance <= mean_limit)]
            rows.append({"sd_limit": sd_limit, "mean_limit": mean_limit, "people": len(kept), "p05_kept": "p05" in kept.index,
                         "Persistence": kept["Persistence"].mean(), "Personalized": kept["Personalized"].mean()})
    return pd.DataFrame(rows)
