"""Command line entry point.

    python run.py all     every step
    python run.py lopo    one step
"""
import argparse
import json
import platform
from importlib.metadata import version

import duckdb
import pandas as pd

from readiness import explain, features, figures, holdout, ingest, lopo, robustness
from readiness.config import ROOT, load_config

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "shap", "lightgbm", "xgboost", "duckdb"]
STEPS = ["ingest", "describe", "holdout", "explain", "lopo", "robustness", "figures"]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def step_ingest(cfg):
    """Build the daily and hourly tables from the raw PMData files."""
    tables = ingest.build(cfg["paths"]["raw"])
    for name, table in zip(("daily", "hourly"), tables):
        path = cfg["paths"][name]
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path, index=False)
        print(f"{name}: {len(table)} rows -> {path}")


def step_describe(cfg):
    folder = cfg["paths"]["results"] / "descriptive"
    folder.mkdir(parents=True, exist_ok=True)
    text = (ROOT / "sql" / "descriptive.sql").read_text(encoding="utf-8")
    with duckdb.connect() as con:
        for name in ("daily", "hourly"):
            con.register(name, pd.read_parquet(cfg["paths"][name]))
        for block in text.split("-- name: ")[1:]:
            name, query = block.split("\n", 1)
            con.execute(query).df().to_csv(folder / f"{name.strip()}.csv", index=False)


def prepare(cfg):
    daily = pd.read_parquet(cfg["paths"]["daily"])
    table = features.build_features(daily, cfg["min_recorded_days"])
    table = features.add_smoothing(table, daily, cfg["smoothing_weights"])
    return daily, table, features.make_holdout(table, cfg["train_fraction"])


def step_holdout(cfg):
    folder = cfg["paths"]["results"]
    _, _, data = prepare(cfg)
    table, predictions, summary = holdout.run(data, cfg)
    table.to_csv(folder / "holdout_models.csv", index=False)
    predictions.to_csv(folder / "holdout_predictions.csv", index=False)
    write_json(folder / "holdout_statistics.json", summary)
    print(table.round(4).to_string(index=False))


def step_explain(cfg):
    folder = cfg["paths"]["results"]
    _, _, data = prepare(cfg)
    table, curves, scores = explain.run(data, cfg)
    table.to_csv(folder / "explain_methods.csv", index_label="method")
    curves.to_csv(folder / "explain_deletion_curves.csv")
    scores.to_csv(folder / "explain_importance.csv", index_label="feature")
    print(table.round(3).to_string())


def step_lopo(cfg):
    folder = cfg["paths"]["results"]
    daily, table, _ = prepare(cfg)
    per_person, summary, tests, forecasts = lopo.run(table, daily, cfg)
    per_person.to_csv(folder / "lopo_per_person.csv")
    summary.to_csv(folder / "lopo_summary.csv", index_label="method")
    forecasts.to_csv(folder / "lopo_predictions.csv", index=False)
    write_json(folder / "lopo_statistics.json", tests)
    lopo.threshold_sweep(per_person, forecasts).to_csv(folder / "lopo_threshold_sweep.csv", index=False)
    print(summary.round(3).to_string())


def step_robustness(cfg):
    """Feature groups, stability splits, load within participants."""
    folder = cfg["paths"]["results"] / "robustness"
    folder.mkdir(parents=True, exist_ok=True)
    daily, table, data = prepare(cfg)
    groups = robustness.ablation(table, data, cfg)
    groups.to_csv(folder / "feature_groups.csv", index=False)
    print(groups.round(3).to_string(index=False))
    load = robustness.training_load(daily)
    load.to_csv(folder / "training_load_per_person.csv")
    print(load.round(2).to_string())
    splits, summary = robustness.stability(data, cfg)
    splits.to_csv(folder / "stability_splits.csv", index=False)
    summary.to_csv(folder / "stability_summary.csv")
    print(summary.round(3).to_string())


def step_figures(cfg):
    target = ROOT / "paper" / "figures"
    figures.shap_figure(cfg["paths"]["results"], target)
    figures.lopo_figure(cfg["paths"]["results"], target)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=[*STEPS, "all"])
    parser.add_argument("--config", default=ROOT / "config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    cfg["paths"]["results"].mkdir(parents=True, exist_ok=True)
    write_json(cfg["paths"]["results"] / "environment.json",
               {"python": platform.python_version(), "system": platform.system(), **{p: version(p) for p in PACKAGES}})
    steps = {"ingest": step_ingest, "describe": step_describe, "holdout": step_holdout, "explain": step_explain,
             "lopo": step_lopo, "robustness": step_robustness, "figures": step_figures}
    for step in STEPS if args.step == "all" else [args.step]:
        print(f"\n== {step}")
        steps[step](cfg)


if __name__ == "__main__":
    main()
