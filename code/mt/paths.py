"""Locations of the released data and of the outputs.

The defaults follow the repository layout: labels/, config/, frames/,
weights/yolo11s.pt, runs/ and results/. Each location can be overridden by an
environment variable: MT_LABELS, MT_CONFIG, MT_FRAMES, MT_WEIGHTS, MT_RUNS_ROOT
and MT_RESULTS.
"""

import os
from pathlib import Path

P = Path(__file__).resolve().parents[2]
LABELS = Path(os.environ.get("MT_LABELS", P / "labels")).resolve()
CONFIG = Path(os.environ.get("MT_CONFIG", P / "config")).resolve()
FRAMES = Path(os.environ.get("MT_FRAMES", P / "frames")).resolve()
WEIGHTS = Path(
    os.environ.get("MT_WEIGHTS", P / "weights" / "yolo11s.pt")
).resolve()
RUNS_ROOT = Path(os.environ.get("MT_RUNS_ROOT", P / "runs")).resolve()
RESULTS_ROOT = Path(os.environ.get("MT_RESULTS", P / "results")).resolve()

FRAMES_GEOM = CONFIG / "frames_geom.csv"
FRAMES_ROWS = CONFIG / "frames_rows.json"
FIELD_VARIABLES = CONFIG / "field_variables.csv"
ULTRALYTICS_CFG_NAME = "_ultralytics_cfg"
