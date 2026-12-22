"""Raw PMData files -> cleaned daily table and hourly step table.

Cleaning rules follow Section 3.1 of the paper.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

WELLNESS = ["fatigue", "mood", "readiness", "sleep_quality", "soreness", "stress"]


def _read_json(path):
    with open(path, encoding="utf-8") as handle:
        return pd.json_normalize(json.load(handle))


def _daily_sum(path, name):
    table = _read_json(path)
    table["date"] = pd.to_datetime(table["dateTime"]).dt.normalize()
    table[name] = pd.to_numeric(table["value"], errors="coerce")
    return table.groupby("date")[name].sum().reset_index()


def _local_day(series):
    return pd.to_datetime(series).dt.tz_localize(None).dt.normalize()


def read_participant(folder):
    """Return (daily, hourly) for one participant folder such as data/raw/p01."""
    folder = Path(folder)
    pid, fitbit = folder.name, folder / "fitbit"

    steps = _read_json(fitbit / "steps.json")
    steps["ts"] = pd.to_datetime(steps["dateTime"]).dt.floor("h")
    steps["steps"] = pd.to_numeric(steps["value"])
    hourly = steps.groupby("ts")["steps"].sum().reset_index().assign(pid=pid)
    daily = hourly.groupby(hourly["ts"].dt.normalize())["steps"].sum().rename_axis("date").reset_index()

    for stem, name in [("very_active_minutes", "very_active"), ("sedentary_minutes", "sedentary")]:
        daily = daily.merge(_daily_sum(fitbit / f"{stem}.json", name), on="date", how="left")

    rhr_file = fitbit / "resting_heart_rate.json"
    if rhr_file.exists():                      # absent for p12 and p13
        rhr = _read_json(rhr_file)
        rhr["date"] = pd.to_datetime(rhr["dateTime"]).dt.normalize()
        rhr = rhr.loc[rhr["value.value"] > 0, ["date", "value.value"]].rename(columns={"value.value": "rhr"})
        daily = daily.merge(rhr, on="date", how="left")
    else:
        daily["rhr"] = np.nan

    sleep = _read_json(fitbit / "sleep.json")
    sleep = sleep[sleep["mainSleep"]].copy()
    sleep["date"] = pd.to_datetime(sleep["dateOfSleep"])    # the night that ends on this morning
    sleep = sleep.groupby("date").agg(sleep_min=("minutesAsleep", "sum"), sleep_eff=("efficiency", "mean"))
    daily = daily.merge(sleep.reset_index(), on="date", how="left")

    wellness = pd.read_csv(folder / "pmsys" / "wellness.csv")
    wellness["date"] = _local_day(wellness["effective_time_frame"])
    daily = daily.merge(wellness.groupby("date")[WELLNESS].mean().reset_index(), on="date", how="left")

    sessions = pd.read_csv(folder / "pmsys" / "srpe.csv")
    sessions["date"] = _local_day(sessions["end_date_time"])
    sessions["load"] = sessions["perceived_exertion"] * sessions["duration_min"]
    daily = daily.merge(sessions.groupby("date")["load"].sum().reset_index(), on="date", how="left")
    return daily.assign(pid=pid), hourly


def clean(daily):
    """Apply plausibility ranges; a day without a logged session counts as rest."""
    daily = daily.copy()
    daily["load"] = daily["load"].fillna(0)
    daily.loc[daily["steps"] < 500, ["steps", "very_active", "sedentary"]] = np.nan   # watch not worn
    daily.loc[~daily["rhr"].between(30, 120), "rhr"] = np.nan
    daily.loc[~daily["sleep_min"].between(120, 900), ["sleep_min", "sleep_eff"]] = np.nan
    daily = daily.sort_values(["pid", "date"]).drop_duplicates(["pid", "date"])
    return daily.reset_index(drop=True)


def build(raw_dir):
    folders = sorted(p for p in Path(raw_dir).glob("p[0-9][0-9]") if p.is_dir())
    if not folders:
        raise FileNotFoundError(f"No participant folders (p01 ... p16) in {raw_dir}")
    parts = [read_participant(folder) for folder in folders]
    return clean(pd.concat([p[0] for p in parts], ignore_index=True)), pd.concat([p[1] for p in parts], ignore_index=True)
