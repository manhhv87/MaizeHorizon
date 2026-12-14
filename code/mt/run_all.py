"""Train and run inference for every run of the study.

630 T runs (18 arms x 7 held-out fields x 5 seeds) and 120 W runs (8 arms x 3
held-out fields x 5 seeds). Each run is done in its own process; finished runs
are skipped, so the command can be restarted at any time.

  python -m mt.run_all                                  # every run
  python -m mt.run_all --campaign T --arm D3 --seed 0   # a subset
  python -m mt.run_all --list                           # what is done
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

from mt import arms, infer, paths, train, yolo_data


def plan():
    """Every run of the study in run order.

    Seed, campaign, arm, held-out field.

    Returns:
        List of dicts with run_id, campaign, arm, fold and seed.
    """
    runs = []
    for s in arms.SEEDS:
        for c in ("T", "W"):
            for arm in arms.ARMS_T if c == "T" else arms.ARMS_W:
                runs += [
                    dict(
                        run_id=yolo_data.run_id(c, arm, fold, s),
                        campaign=c,
                        arm=arm,
                        fold=fold,
                        seed=s,
                    )
                    for fold in arms.UNITS[c]
                ]
    return runs


def is_done(run_dir):
    """Whether a run is done, i.e. its predictions are written.

    Args:
        run_dir: Folder of one run (runs/<run_id>).

    Returns:
        True when pred/manifest.json exists.
    """
    return (Path(run_dir) / "pred" / "manifest.json").is_file()


def run_one(r, runs_root=None, device=None):
    """Build the data, train and run inference for one run, in this process.

    A run whose training did not finish restarts from scratch; a run with a
    finished training only runs the inference.

    Args:
        r: One entry of plan().
        runs_root: Folder of the runs (default runs/ or $MT_RUNS_ROOT).
        device: Inference device (default: cuda:0 if available).
    """
    runs_root = Path(runs_root or paths.RUNS_ROOT)
    run_dir = runs_root / r["run_id"]
    if is_done(run_dir):
        return
    source = yolo_data.Source(runs_root=runs_root)
    if not (run_dir / "train" / train.RECORD_NAME).is_file():
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        yolo_data.write_run_data(
            run_dir, r["campaign"], r["arm"], r["fold"], r["seed"], source
        )
        train.train_run(
            train.run_config(
                r["campaign"], r["arm"], r["fold"], r["seed"], run_dir
            ),
            run_dir,
        )
    frames = yolo_data.folds(r["campaign"], source.lab)[r["fold"]]["test"]
    infer.infer_run(
        run_dir,
        run_dir / "train" / "weights" / "last.pt",
        frames,
        source=infer.Source(runs_root),
        device=device,
    )


def main(argv=None):
    """Command line: select runs, then do each one in a fresh process.

    Args:
        argv: Command-line arguments (default: sys.argv).

    Returns:
        Exit status 0.
    """
    ap = argparse.ArgumentParser(
        description=(
            "Train and run inference for every run of the study (resumable)."
        )
    )
    ap.add_argument("--campaign", choices=("T", "W"), help="only this campaign")
    ap.add_argument(
        "--arm", action="append", help="only these arms (repeatable)"
    )
    ap.add_argument(
        "--fold",
        action="append",
        help="only these held-out fields (repeatable)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        action="append",
        help="only these seeds (repeatable)",
    )
    ap.add_argument(
        "--device",
        default=None,
        help="inference device (default cuda:0 if available)",
    )
    ap.add_argument(
        "--list",
        action="store_true",
        help="list the selected runs and their state, then stop",
    )
    ap.add_argument("--one", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    runs = plan()
    if a.one:
        run_one(next(r for r in runs if r["run_id"] == a.one), device=a.device)
        return 0
    sel = [
        r
        for r in runs
        if (a.campaign is None or r["campaign"] == a.campaign)
        and (a.arm is None or r["arm"] in a.arm)
        and (a.fold is None or r["fold"] in a.fold)
        and (a.seed is None or r["seed"] in a.seed)
    ]
    todo = [r for r in sel if not is_done(paths.RUNS_ROOT / r["run_id"])]
    print(
        f"{len(sel)} runs selected, {len(sel) - len(todo)} done, {len(todo)}"
        " to run",
        flush=True,
    )
    if a.list:
        for r in sel:
            print(
                r["run_id"],
                "done" if is_done(paths.RUNS_ROOT / r["run_id"]) else "to run",
            )
        return 0
    for k, r in enumerate(todo, 1):
        t0 = time.time()
        cmd = [sys.executable, "-m", "mt.run_all", "--one", r["run_id"]] + (
            ["--device", a.device] if a.device else []
        )
        subprocess.run(cmd, check=True, cwd=Path(__file__).resolve().parents[1])
        print(
            f"[{k}/{len(todo)}] {r['run_id']} {time.time() - t0:.0f} s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
