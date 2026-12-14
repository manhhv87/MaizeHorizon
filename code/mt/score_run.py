"""Score every run and write the result tables.

Each run is scored on its held-out frames in three cells: the 1x input and the
two size-gated 2x inputs (2250 cells). The outputs are the fits and unit values
per campaign, the decisions of the four tests, the estimands, the dose-response
table, the annotator comparison and decomposition, hill counts, false positives
per 10 m of row, detection by size bin and the blind audit sample.

  python -m mt.score_run [--runs-root runs] [--out results]
"""

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from mt import agro, geom, infer, labels, match, paths, pod, stats, yolo_data
from mt.common import read_csv
from mt.run_all import plan

CAMPAIGNS = ("T", "W")
UNITS = {"T": stats.T_UNITS, "W": stats.W_UNITS}
CELL_KEY = ("campaign", "unit", "arm", "seed", "input", "merge", "variant")
CELL_PASS = {
    ("p1x", "none"): "p1x",
    ("p2x", "gated"): "g2x",
    ("ph2x", "gated"): "gh2x",
}
COMPARISON_ROLE = "comparison"
A1920_TASK, B8K_TASK = "A02_anh_nho", "B09_anh_8k"
DECOMP_MATCHERS = {"iou30": False, "gap": True}
BINS_CELLS = {
    "T": {
        ("p1x", "none"): (
            "F",
            "D_1920",
            "D_1920_bg",
            "R_1920",
            "D1",
            "D2",
            "D3",
            "D4",
            "D5",
            "R1",
            "R2",
            "R3",
            "R4",
            "R5",
            "D3_bg",
            "D3rem",
            "D_Z",
            "R_Z",
        ),
        ("p2x", "gated"): ("F", "D_1920", "D3"),
        ("ph2x", "gated"): ("D3", "D3rem"),
    },
    "W": {
        ("p1x", "none"): ("F", "D1", "D2", "D3", "R1", "R2", "R3", "D3rem"),
        ("p2x", "gated"): ("F", "D3"),
        ("ph2x", "gated"): ("D3", "D3rem"),
    },
}


def _cell_id(key) -> tuple:
    """Cell id tuple of a cell key (the variant is None)."""
    return tuple(
        key.get(k) or None if k == "variant" else key[k] for k in CELL_KEY
    )


@dataclasses.dataclass
class Context:
    """Inputs shared by all cells.

    Attributes:
        runs_root: Folder of the runs.
        lab: Folder of the labels.
        runs: Runs of the study.
        frame_rows: frames.csv rows by image_id.
        records: A's labels of the analysis frames.
        gs: Geometry of the frames (match.GeomSet).
        masks: Scoring masks by image_id.
        strips: Number of strips of the far-band edge.
        folds: Folds by campaign.
        plants: Plant tables by campaign.
        edges: Height-tertile edges by campaign.
        pbar: {(campaign, field): (p̄/h, fallback used, number of spacing
            pairs)}.
    """

    runs_root: Path
    lab: Path
    runs: list
    frame_rows: dict
    records: dict
    gs: object
    masks: dict
    strips: int
    folds: dict
    plants: dict
    edges: dict
    pbar: dict


def build_context(runs_root=None, lab=None) -> Context:
    """Read the labels and geometry and compute the per-field inputs of scoring.

    Args:
        runs_root: Folder of the runs (default runs/ or $MT_RUNS_ROOT).
        lab: Folder of the label records (default labels/).

    Returns:
        Context.
    """
    runs_root, lab = (
        Path(runs_root or paths.RUNS_ROOT),
        Path(lab or paths.LABELS),
    )
    frame_rows = {r["image_id"]: r for r in read_csv(str(lab / "frames.csv"))}
    ids = [r["image_id"] for r in labels.analysis_frames(lab)]
    records = {i: labels.gt_labels(i, lab) for i in ids}
    gs = match.geom_set(paths.FRAMES_GEOM, paths.FRAMES_ROWS)
    strips = labels.band_strips(lab)
    folds = {c: yolo_data.folds(c, lab) for c in CAMPAIGNS}
    plants, edges, pbar = {}, {}, {}
    for c in CAMPAIGNS:
        cids = [
            i
            for i in ids
            if frame_rows[i]["campaign"] == c and records[i].marks
        ]
        floor = {
            i: match.floor_mrad_for(c, float(frame_rows[i]["f_px"]))
            for i in cids
        }
        pt0 = pd.concat(
            [
                match.plant_table(
                    records[i], frame_rows[i], gs, floor[i], strips, None
                )
                for i in cids
            ]
        )
        edges[c] = match.tertile_edges(pt0.loc[pt0["role"] == "gt", "Hp_m"])
        plants[c] = pd.concat(
            [
                match.plant_table(
                    records[i], frame_rows[i], gs, floor[i], strips, edges[c]
                )
                for i in cids
            ],
            ignore_index=True,
        )
        pool = [
            records[i] for split in folds[c].values() for i in split["test"]
        ]
        for u, split in folds[c].items():
            v, n, fallback = match.pbar_over_h(
                [records[i] for i in split["test"]],
                gs,
                strips,
                campaign_records=pool,
            )
            pbar[(c, u)] = (v, bool(fallback), int(n))
    return Context(
        runs_root=runs_root,
        lab=lab,
        runs=plan(),
        frame_rows=frame_rows,
        records=records,
        gs=gs,
        masks=match.scoring_masks(records),
        strips=strips,
        folds=folds,
        plants=plants,
        edges=edges,
        pbar=pbar,
    )


def cells(runs) -> list:
    """Every scored cell.

    Per run, the 1x input and the two size-gated 2x inputs.

    Args:
        runs: Runs of the study (run_all.plan()).

    Returns:
        List of cell dicts with the cell key, pass_id and run_id.
    """
    return [
        dict(
            campaign=r["campaign"],
            unit=r["fold"],
            arm=r["arm"],
            seed=r["seed"],
            input=i,
            merge=m,
            variant=None,
            pass_id=pid,
            run_id=r["run_id"],
        )
        for r in runs
        for (i, m), pid in CELL_PASS.items()
    ]


def cell_cfg(ctx, campaign, unit) -> dict:
    """Matching settings of the cells of one field.

    Args:
        ctx: Inputs shared by all cells (score_run.Context).
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        unit: Held-out field (unit).

    Returns:
        Dict for match.score_cell.
    """
    pbar, fallback, _ = ctx.pbar[(campaign, unit)]
    return dict(
        frame_rows=ctx.frame_rows,
        floor_t=match.FLOOR_T_PRIMARY,
        strips=ctx.strips,
        tertile_edges=ctx.edges[campaign],
        gtset="A",
        unit_frames=ctx.folds[campaign][unit]["test"],
        pbar_h=pbar,
        pbar_fallback=fallback,
        R=match.PLACEBO_R,
        gap_placebo=True,
    )


def score_all(ctx) -> dict:
    """Score every cell.

    Args:
        ctx: Inputs shared by all cells (score_run.Context).

    Returns:
        {cell id: ScoreCache}.
    """
    caches = {}
    for cell in cells(ctx.runs):
        c, u = cell["campaign"], cell["unit"]
        preds = infer.load_pass(
            ctx.runs_root / cell["run_id"],
            cell["pass_id"],
            ctx.folds[c][u]["test"],
        )
        key = {k: cell[k] for k in CELL_KEY}
        caches[_cell_id(key)] = match.score_cell(
            key, preds, ctx.records, ctx.gs, ctx.masks, cell_cfg(ctx, c, u)
        )
    return caches


@dataclasses.dataclass
class CampaignFits:
    """FP*, operating points, fits and unit values of one campaign.

    Attributes:
        stars: FP* by false-positive rule.
        taus: Operating points by cell.
        theta: Fit rows against plant size.
        z: Fit rows against distance.
        table: Unit values (stats.UnitTable).
    """

    stars: dict
    taus: dict
    theta: pd.DataFrame
    z: pd.DataFrame
    table: object


def fit_campaign(campaign, caches) -> CampaignFits:
    """FP*, operating points and fits of every cell of a campaign.

    Args:
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        caches: {cell id: ScoreCache} of every cell (score_all).

    Returns:
        CampaignFits.
    """
    mine = {k: c for k, c in caches.items() if k[0] == campaign}
    F = [
        c
        for k, c in mine.items()
        if k[2] == "F" and k[4:] == ("p1x", "none", None)
    ]
    # FP* comes from F at 1x and sets the operating points of every cell of the
    # campaign.
    stars = {"neutral": pod.fp_star(F), "strict": pod.fp_star(F, rule="strict")}
    taus, th, zz = {}, [], []
    for k, cache in mine.items():
        taus[k] = pod.cell_taus(cache, stars)
        t, z = pod.pod_cell(cache, cache.plants, taus[k], {})
        th += t
        zz += z
    theta, z = pod.fit_tables(th, zz)
    return CampaignFits(
        stars, taus, theta, z, stats.UnitTable.from_fits(theta, z)
    )


def tau1(fits, k):
    """τ1 of a cell: its FP-matched operating point at FP* (m = 1).

    Args:
        fits: Fits of a campaign (CampaignFits).
        k: Cell id (campaign, unit, arm, seed, input, merge, variant).

    Returns:
        Confidence threshold.
    """
    return fits.taus[k][("neutral", "m1")]["tau"]


def bootstrap_key_cells(caches, fits, B=stats.BOOT_B) -> dict:
    """Frame bootstrap of the key cells of T (seeds pooled per field).

    Args:
        caches: {cell id: ScoreCache} of every cell (score_all).
        fits: Fits of a campaign (CampaignFits).
        B: Number of bootstrap replicates.

    Returns:
        {(field, arm, input key): replicate rows}.
    """
    boot = {}
    for u in UNITS["T"]:
        for arm, ik in stats.BOOT_CELLS:
            inp, merge = stats.INPUTS[ik]
            cs = [
                c
                for k, c in sorted(caches.items(), key=lambda kv: kv[0][3])
                if k[0] == "T"
                and k[1] == u
                and k[2] == arm
                and k[4:] == (inp, merge, None)
            ]
            if cs:
                boot[(u, arm, ik)] = stats.bootstrap_unit(
                    cs, cs[0].plants, fits.stars["neutral"], B=B
                )
    return boot


def negative_controls(caches, fits):
    """Negative controls from the T 1x cells at τ1.

    Args:
        caches: {cell id: ScoreCache} of every cell (score_all).
        fits: Fits of a campaign (CampaignFits).

    Returns:
        (recall table, result of pod.negative_controls).
    """
    rows = []
    for k, cache in sorted(
        caches.items(), key=lambda kv: tuple(map(str, kv[0]))
    ):
        if k[0] == "T" and k[4:] == ("p1x", "none", None):
            r_near, r_mid, n_near, n_mid = pod.control_recalls(
                cache, cache.plants, tau1(fits, k)
            )
            rows.append(
                dict(
                    arm=k[2],
                    unit=k[1],
                    seed=k[3],
                    r_near=r_near,
                    r_mid=r_mid,
                    n_near=n_near,
                    n_mid=n_mid,
                )
            )
    table = pd.DataFrame(
        rows,
        columns=["arm", "unit", "seed", "r_near", "r_mid", "n_near", "n_mid"],
    )
    return table, pod.negative_controls(table)


def _task_rows(lab):
    """tasks.csv rows by task."""
    return {t["task"]: t for t in read_csv(str(Path(lab) / "tasks.csv"))}


def _b1920_task(tasks, image_id):
    """B's 1920-px task (B02-B06) that holds a T frame."""
    hits = [
        t
        for t in labels.B_1920_TASKS
        if t in tasks and image_id in tasks[t]["images"].split(";")
    ]
    if len(hits) != 1:
        raise ValueError(f"{image_id}: B 1920 tasks {hits}")
    return hits[0]


def e1_decomposition(ctx) -> dict:
    """Annotator comparison, label depth, decomposition and D_1920 diagnostics.

    On the seven comparison frames: each annotator's 1920-px labels against
    their own 8K labels and B's labels against A's 8K labels (labels as first
    submitted), the reference-free label depth and the decomposition of A's 8K
    plants. On all T frames: the D_1920 diagnostics.

    Args:
        ctx: Inputs shared by all cells (score_run.Context).

    Returns:
        {relative path: table}.
    """
    lab, tasks = ctx.lab, _task_rows(ctx.lab)
    comp = sorted(
        i for i, r in ctx.frame_rows.items() if r["role"] == COMPARISON_ROLE
    )
    unit_of = {
        i: labels.analysis_unit(ctx.frame_rows[i])
        for i in ctx.records
        if ctx.frame_rows[i]["campaign"] == "T"
    }
    pbar_h = {i: ctx.pbar[("T", u)][0] for i, u in unit_of.items()}
    fc = "first_complete"
    sets = {
        "A@1920": {i: labels.record("A", i, fc, A1920_TASK, lab) for i in comp},
        "A@8K": {
            i: labels.record("A", i, fc, labels.gt_task(i, lab)[1], lab)
            for i in comp
        },
        "B@1920": {
            i: labels.record("B", i, fc, _b1920_task(tasks, i), lab)
            for i in comp
        },
        "B@8K": {i: labels.record("B", i, fc, B8K_TASK, lab) for i in comp},
    }
    out = {}
    annot = stats.annotator_pod_table(
        sets,
        ctx.frame_rows,
        ctx.gs,
        ctx.strips,
        pbar_h,
        "T",
        B=stats.BOOT_B,
        R=match.PLACEBO_R,
    )
    out["tables/annot_2x2.csv"] = annot
    out["tables/self_theta.csv"] = stats.self_theta(annot)
    out["tables/annotator_ratio.csv"] = stats.annotator_ratio(annot)
    depth = []
    for who, r19, r8 in (("A", "A@1920", "A@8K"), ("B", "B@1920", "B@8K")):
        per, summ = stats.reffree_depth(
            {i: (sets[r19][i], sets[r8][i]) for i in comp},
            ctx.gs,
            ctx.strips,
            geom.h_m("T"),
            who,
        )
        depth += [
            pd.DataFrame(per).assign(row="frame"),
            pd.DataFrame(summ).assign(row="summary"),
        ]
    out["tables/depth_reffree.csv"] = pd.concat(depth, ignore_index=True)
    acc = {
        i: (
            labels.gt(i, lab),
            labels.record("B", i, "accepted", _b1920_task(tasks, i), lab),
            labels.record("B", i, "accepted", B8K_TASK, lab),
        )
        for i in comp
    }
    dec = []
    for m, gated in DECOMP_MATCHERS.items():
        plants = pd.concat(
            [
                stats.decomposition_plants(
                    a,
                    b19,
                    b8,
                    ctx.frame_rows[i],
                    ctx.gs,
                    ctx.strips,
                    gated=gated,
                    pbar_h=pbar_h[i],
                    R=match.PLACEBO_R,
                )
                for i, (a, b19, b8) in acc.items()
            ],
            ignore_index=True,
        )
        dec.append(stats.decomposition_table(plants, m).assign(matcher=m))
    out["tables/decomposition.csv"] = pd.concat(dec, ignore_index=True)
    lean = sorted(unit_of)
    frames = [
        (
            ctx.frame_rows[i],
            labels.gt(i, lab),
            labels.record("B", i, "accepted", _b1920_task(tasks, i), lab),
        )
        for i in lean
    ]
    out["tables/d1920_diag.csv"] = stats.d1920_diagnostics(
        frames, ctx.gs, ctx.strips, pbar_h, R=match.PLACEBO_R
    )
    return out


def theta_self_ann(annot):
    """θ_self50 of B and θ_ann50 of B@1920 against A@8K.

    Args:
        annot: Table of stats.annotator_pod_table.

    Returns:
        (θ_self50, θ_ann50), each None if absent.
    """
    if annot is None or not len(annot):
        return None, None
    sel = annot[
        (annot["scope"] == "pooled")
        & (annot["split"] == "all")
        & (annot["y_rule"] == "bo_qua=miss")
        & (annot["bound"] == "raw")
        & (annot["matcher"] == "iou30")
    ]

    def one(test, ref):
        r = sel[(sel["test"] == test) & (sel["reference"] == ref)]
        return (
            float(r["theta50"].iloc[0])
            if len(r) and np.isfinite(r["theta50"].iloc[0])
            else None
        )

    return one("B@1920", "B@8K"), one("B@1920", "A@8K")


def agro_tables(ctx, caches, fits_by_c) -> dict:
    """Field-level tables at each cell's τ1.

    Hill counts, recall of small near plants and false positives per 10 m of
    row; the rows-per-pass rows are returned under "rows" for routes.csv.

    Args:
        ctx: Inputs shared by all cells (score_run.Context).
        caches: {cell id: ScoreCache} of every cell (score_all).
        fits_by_c: {campaign: CampaignFits}.

    Returns:
        {relative path: table, "rows": rows per pass}.
    """
    igs = geom.load_image_geoms(paths.FRAMES_GEOM, paths.FRAMES_ROWS)
    rows, counts, small, fp = [], [], [], []
    for c in CAMPAIGNS:
        unit_of = {
            i: labels.analysis_unit(ctx.frame_rows[i])
            for i in ctx.records
            if ctx.frame_rows[i]["campaign"] == c
        }
        geo = agro.unit_geometry(igs, unit_of, ctx.frame_rows)
        hp, h_m = agro.hp_medians(ctx.plants[c]), geom.h_m(c)
        for k, cache in sorted(
            caches.items(), key=lambda kv: tuple(map(str, kv[0]))
        ):
            if k[0] != c:
                continue
            t = tau1(fits_by_c[c], k)
            rows += agro.rows_cell(cache, cache.plants, t, geo[k[1]], hp, h_m)
            counts.append(
                agro.count_cells(cache.plants, cache, t, ctx.gs, ctx.masks, h_m)
            )
            r, n = agro.recall_small_near(cache.plants, cache, t)
            small.append(dict(zip(CELL_KEY, k), recall=r, n=n))
            fp += agro.fp_density_cell(
                cache, cache.plants, t, ctx.gs, ctx.masks, h_m
            )
    rows, small, fp = pd.DataFrame(rows), pd.DataFrame(small), pd.DataFrame(fp)
    counts = pd.concat(counts, ignore_index=True)
    by = ["campaign", "arm", "input", "merge"]
    out = {"rows": rows}
    out["tables/agro_counts_summary.csv"] = pd.concat(
        [
            agro.count_summary(g).assign(**dict(zip(by, key)))
            for key, g in counts.groupby(by, sort=True)
        ],
        ignore_index=True,
    )
    sm = agro.unit_means(small, "recall", ("campaign", "arm", "input"))
    out["tables/agro_recall_small.csv"] = pd.concat(
        [
            agro.recall_small_vs_F(g).assign(campaign=c)
            for c, g in sm.groupby("campaign")
        ],
        ignore_index=True,
    )
    f = (
        fp[fp["dist_band"] == "all"]
        .groupby(by + ["unit"], as_index=False)[["n_fp", "length_m"]]
        .sum()
    )
    f["fp_per_10m"] = np.where(
        f["length_m"] > 0,
        10.0 * f["n_fp"] / f["length_m"].where(f["length_m"] > 0),
        np.nan,
    )
    out["tables/agro_fp_units.csv"] = f
    out["tables/agro_fp_summary.csv"] = agro.unit_summary(f, "fp_per_10m", by)
    return out


def rows_per_pass_of(rows):
    """Rows per pass of the T 1x cells by arm, for routes.csv.

    Args:
        rows: Rows-per-pass table of agro_tables.

    Returns:
        {arm: {"median": ..., "tertiles": [...]}}.
    """
    if rows is None or not len(rows):
        return {}
    r = rows[
        (rows["campaign"] == "T")
        & (rows["input"] == "p1x")
        & (rows["merge"] == "none")
    ]
    out = {}
    for arm, g in r.groupby("arm"):
        m = (
            g.groupby(["hp", "unit"], as_index=False)["rows_per_pass"]
            .mean()
            .groupby("hp")["rows_per_pass"]
            .mean()
        )
        out[arm] = {
            "median": float(m.get("all", np.nan)),
            "tertiles": [float(m.get(str(q), np.nan)) for q in (1, 2, 3)],
        }
    return out


def fp_audit(ctx, caches, fits_T, out_dir) -> dict:
    """Blind audit sample of far false positives: sheet, key and crops.

    Args:
        ctx: Inputs shared by all cells (score_run.Context).
        caches: {cell id: ScoreCache} of every cell (score_all).
        fits_T: CampaignFits of T.
        out_dir: Results folder (crops go to fp_audit/crops).

    Returns:
        {relative path: table}.
    """
    pick = {}
    for arm in ("F", "D3"):
        pick[arm] = {
            k[1]: (c, tau1(fits_T, k))
            for k, c in caches.items()
            if k[0] == "T"
            and k[2] == arm
            and k[3] == 0
            and k[4:] == ("p1x", "none", None)
        }
    sheet, key = agro.fp_audit_sample(
        pick["F"], pick["D3"], ctx.gs, geom.h_m("T")
    )
    src = infer.Source(ctx.runs_root)
    agro.fp_audit_crops(
        key, lambda iid: src.native("T", iid), str(Path(out_dir) / "fp_audit")
    )
    return {
        "fp_audit/fp_audit_sheet.csv": sheet,
        "fp_audit/fp_audit_key.csv": key,
    }


def per_field(ctx, table_T, table_W, fpu) -> pd.DataFrame:
    """The per-field table.

    Args:
        ctx: Inputs shared by all cells (score_run.Context).
        table_T: Unit values of T (stats.UnitTable).
        table_W: Unit values of W (stats.UnitTable).
        fpu: False positives per 10 m by field (agro_fp_units).

    Returns:
        DataFrame.
    """
    fv = agro.load_field_variables(str(paths.FIELD_VARIABLES))
    info, results = {}, {}
    for c, table in (("T", table_T), ("W", table_W)):
        codecs = stats.unit_codecs(list(ctx.frame_rows.values()), c)
        pl = ctx.plants[c]
        for u in UNITS[c]:
            frames = ctx.folds[c][u]["test"]
            n_gt = int(
                ((pl["role"] == "gt") & pl["image_id"].isin(frames)).sum()
            )
            info[u] = dict(
                frames=len(frames), eligible_gt=n_gt, codec=codecs.get(u, "")
            )
            uv = table.get(u, "F", "1x", campaign=c)
            results.setdefault("theta50_F_1x", {})[u] = (
                math.exp(uv.value)
                if uv is not None and np.isfinite(uv.value)
                else np.nan
            )
            zv = table.get(u, "F", "1x", quantity="M", campaign=c)
            results.setdefault("Z50_F_1x_m", {})[u] = (
                geom.h_m(c) * math.exp(zv.value)
                if zv is not None and np.isfinite(zv.value)
                else np.nan
            )
            for cid in ("E1", "P2D", "dP3", "dP4"):
                rows = dict(
                    (x, v)
                    for x, v, _ in stats.unit_contrasts(
                        table, cid, [u], campaign=c
                    )
                )
                results.setdefault(cid, {})[u] = rows.get(u, np.nan)
            s = fpu[
                (fpu["campaign"] == c)
                & (fpu["unit"] == u)
                & (fpu["arm"] == "F")
                & (fpu["input"] == "p1x")
            ]
            results.setdefault("fp_per_10m_F_1x", {})[u] = (
                float(s["fp_per_10m"].iloc[0]) if len(s) else np.nan
            )
    return agro.per_field_table(info, fv, results)


def bins_tables(ctx, caches, fits_by_c):
    """Recall and AP50 per plant-size bin of the cells shown in the paper.

    Args:
        ctx: Inputs shared by all cells (score_run.Context).
        caches: {cell id: ScoreCache} of every cell (score_all).
        fits_by_c: {campaign: CampaignFits}.

    Returns:
        (recall table, AP50 table).
    """
    rec, ap = [], []
    for k, cache in caches.items():
        c, u, arm, seed, inp, merge, _ = k
        if arm not in BINS_CELLS[c].get((inp, merge), ()):
            continue
        tau = tau1(fits_by_c[c], k)
        tb = (
            cache.plants.set_index("plant_id")
            .loc[cache.arrays["plant_id"]]["theta_bin"]
            .to_numpy(int)
        )
        base = dict(
            campaign=c,
            unit=u,
            arm=arm,
            seed=int(seed),
            input=inp,
            merge=merge,
            tau=tau,
        )
        for m in ("iou30", "gap"):
            y = cache.arrays[f"mc_{m}"].astype(float) >= tau
            for b in np.unique(tb):
                s = tb == b
                rec.append(
                    dict(
                        base,
                        matcher=m,
                        theta_bin=int(b),
                        n=int(s.sum()),
                        hits=int(y[s].sum()),
                    )
                )
        for b, v in pod.ap50_bins(
            pod.frames_from_cache(
                cache, cache.plants, ctx.masks, ctx.frame_rows
            )
        ).items():
            ap.append(dict(base, theta_bin=int(b), ap50=v))
    return pd.DataFrame(rec), pd.DataFrame(ap)


def write_outputs(outputs, out):
    """Write the tables (CSV, gzip for .gz names) and JSON results.

    Args:
        outputs: {relative path: DataFrame or JSON-serialisable object}.
        out: Results folder.
    """
    out = Path(out)
    for rel, obj in sorted(outputs.items()):
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(obj, pd.DataFrame):
            data = obj.to_csv(index=False, na_rep="").encode("utf-8")
            if rel.endswith(".gz"):
                data = stats._gzip_bytes(data, path.name)
        else:
            data = json.dumps(
                obj, indent=1, sort_keys=True, default=stats._json_default
            ).encode()
        path.write_bytes(data)


def run_scoring(runs_root=None, out=None):
    """Score every run and write the results.

    Args:
        runs_root: Folder of the runs (default runs/ or $MT_RUNS_ROOT).
        out: Results folder (default results/ or $MT_RESULTS).

    Returns:
        (results folder, number of cells).

    Raises:
        SystemExit: If a run has no predictions.
    """
    ctx = build_context(runs_root)
    out = Path(out or paths.RESULTS_ROOT)
    missing = [
        r["run_id"]
        for r in ctx.runs
        if not (ctx.runs_root / r["run_id"] / "pred").is_dir()
    ]
    if missing:
        raise SystemExit(
            f"{len(missing)} runs have no predictions (first: {missing[0]});"
            " run python -m mt.run_all"
        )
    caches = score_all(ctx)
    fits = {c: fit_campaign(c, caches) for c in CAMPAIGNS}
    tT, tW = fits["T"].table, fits["W"].table
    boot = bootstrap_key_cells(caches, fits["T"])
    nc_table, nc = negative_controls(caches, fits["T"])
    res = stats.decide_campaign(tT, UNITS["T"], neg_controls=nc)
    e1 = e1_decomposition(ctx)
    t_self, t_ann = theta_self_ann(e1["tables/annot_2x2.csv"])
    e2_units = stats.e2_unit_table(tT, UNITS["T"])
    knee = stats.knee_rule_from_fits(tT, fits["T"].theta, UNITS["T"])
    agro_out = agro_tables(ctx, caches, fits)
    rows = agro_out.pop("rows")
    outputs = {}
    for c in CAMPAIGNS:
        f = fits[c]
        outputs[f"{c}/fits_theta.csv.gz"], outputs[f"{c}/fits_z.csv.gz"] = (
            f.theta,
            f.z,
        )
        outputs[f"{c}/unit_values.csv"] = f.table.frame(
            stats.boot_unit_summaries(boot, "T") if c == "T" else None
        )
        outputs[f"{c}/fp_star.json"] = dict(f.stars)
    outputs.update(
        {
            "T/negative_controls.csv": nc,
            "T/control_recalls.csv": nc_table,
            "tables/decisions.csv": stats.decisions_table(res),
            "tables/estimands.csv": stats.estimands_table(
                tT,
                UNITS["T"],
                "T",
                boot=boot,
                codecs=stats.unit_codecs(list(ctx.frame_rows.values()), "T"),
            ),
            "tables/e2.csv": stats.e2_table(
                e2_units,
                stats.e2_summary(
                    e2_units,
                    "T",
                    theta_self50=t_self,
                    theta_ann50=t_ann,
                    knee_rule_result=knee,
                ),
            ),
            "tables/w_claims.csv": stats.w_claims(res, tW, tT),
            "tables/routes.csv": stats.routes_table(
                tT, UNITS["T"], "T", rows_per_pass=rows_per_pass_of(rows)
            ),
            "tables/per_field.csv": per_field(
                ctx, tT, tW, agro_out["tables/agro_fp_units.csv"]
            ),
        }
    )
    outputs.update(e1)
    outputs.update(agro_out)
    outputs["tables/bins_recall.csv"], outputs["tables/bins_ap50.csv"] = (
        bins_tables(ctx, caches, fits)
    )
    outputs.update(fp_audit(ctx, caches, fits["T"], out))
    write_outputs(outputs, out)
    return out, len(caches)


def main(argv=None):
    """Command line of the scoring.

    Args:
        argv: Command-line arguments (default: sys.argv).

    Returns:
        Exit status 0.
    """
    ap = argparse.ArgumentParser(
        description="Score every run and write the result tables."
    )
    ap.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="runs folder (default: runs/ or $MT_RUNS_ROOT)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="results folder (default: results/ or $MT_RESULTS)",
    )
    a = ap.parse_args(argv)
    out, n = run_scoring(a.runs_root, a.out)
    print(f"{n} cells scored; results in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
