"""Load config.yaml and resolve its paths."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=ROOT / "config.yaml"):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["paths"] = {key: (path.parent / value).resolve() for key, value in cfg["paths"].items()}
    return cfg
