"""Track 1: ten models and simple references on the chronological 70/30 split."""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .models import make_model
from .stats import compare


def ar1_forecast(train_rows, test_rows):
    """Participant-specific AR(1): y[t+1] = c + phi * y[t], least squares on the training days."""
    forecast = pd.Series(index=test_rows.index, dtype=float)
    for pid, group in train_rows.groupby("pid"):
        phi, c = 0.0, group["y"].mean()
        if group["readiness"].std() > 1e-9:
            phi, c = np.polyfit(group["readiness"], group["y"], 1)
        mask = test_rows["pid"] == pid
        forecast[mask] = c + phi * test_rows.loc[mask, "readiness"]
    return forecast


def smoothing_weights(rows):
    """Candidate weights of exponential smoothing for which the table holds a forecast."""
    return [c for c in rows.columns if c.startswith("smooth_")]


def smoothing_forecast(train_rows, test_rows):
    """Exponential smoothing with the weight that has the lowest MAE on the training transitions."""
    error = train_rows[smoothing_weights(train_rows)].sub(train_rows["y"], axis=0).abs().mean()
    return test_rows[error.idxmin()], float(error.idxmin().split("_")[1])


def references(rows):
    """Forecasts that need no training. `mean` covers all reports up to and including day t."""
    return {"Persistence": rows["readiness"], "Personal mean": rows["mean_to_today"],
            "Equal blend": 0.5 * rows["readiness"] + 0.5 * rows["mean_to_today"]}


def _scores(y, p):
    return [mean_absolute_error(y, p), mean_squared_error(y, p) ** 0.5, r2_score(y, p)]


def run(data, cfg):
    """Return (score table, day-level predictions, statistics of the best model against persistence)."""
    test, y = data.test_rows, data.y_test
    simple = {**references(test), "AR(1)": ar1_forecast(data.table[data.train], test)}
    simple["Exp. smoothing"], weight = smoothing_forecast(data.table[data.train], test)
    rows = [[name, "reference", *_scores(y, p), 0.0, 0.0] for name, p in simple.items()]
    predictions = test[["pid", "date", "y"]].assign(**simple)
    for name, params in cfg["models"].items():
        scores, seconds, forecasts = [], [], []
        for seed in cfg["seeds"]:
            model = make_model(name, params, seed)
            start = time.perf_counter()
            model.fit(data.X_train, data.y_train)
            seconds.append(time.perf_counter() - start)
            forecasts.append(model.predict(data.X_test))
            scores.append(_scores(y, forecasts[-1]))
        mae, rmse, r2 = np.mean(scores, axis=0)
        rows.append([name, "learned", mae, rmse, r2, np.std([s[0] for s in scores]), np.mean(seconds)])
        predictions[name] = forecasts[0]
    table = pd.DataFrame(rows, columns=["model", "kind", "MAE", "RMSE", "R2", "MAE_seed_sd", "fit_seconds"])

    best = table[table["kind"] == "learned"].sort_values("MAE")["model"].iloc[0]
    error = predictions.drop(columns=["pid", "date", "y"]).sub(y, axis=0).abs()
    boot = cfg["bootstrap"]
    summary = {"best_model": best, "smoothing_weight": weight, "n_train": len(data.y_train), "n_test": len(y),
               "within_1_point": {m: float((error[m] <= 1).mean()) for m in (best, "Persistence")},
               "comparisons_seed0": {f"{best} vs {ref}": compare(error[best], error[ref], test["pid"], **boot)
                                     for ref in simple},
               "smoothing_vs_references": {f"Exp. smoothing vs {ref}": compare(error["Exp. smoothing"], error[ref],
                                                                              test["pid"], **boot)
                                           for ref in simple if ref != "Exp. smoothing"}}
    return table, predictions, summary
