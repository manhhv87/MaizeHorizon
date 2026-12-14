"""Field-level measures at each cell's operating point τ1.

Rows per pass (how many crop rows a pass can watch at a plant height), hill
counts by distance band, recall of small near plants, false positives per 10 m
of row on the frames with row lines, the blind audit sample of far false
positives and the per-field table.
"""

import math
import os

import numpy as np
import pandas as pd
from scipy.special import expit

from mt import match, pod, stats

K_ROWS = 60
NEAR_SMALL_M = 3.0
AUDIT_N = (50, 50)
AUDIT_Z_MIN_M = 5.0
AUDIT_DUP_IOU = 0.5
FIELD_COLUMNS = (
    "unit",
    "weed_0_3",
    "residue",
    "waterlogged",
    "v_stage_mean",
    "v_stage_sd",
)
SEPARATE_UNITS = ("r7",)
BISECT_TOL_H = 1e-9
MIN_CELL_M = 1.0
CANDIDATE_COLUMNS = (
    "arm",
    "unit",
    "image_id",
    "det_index",
    "x1",
    "y1",
    "x2",
    "y2",
    "conf",
    "Z_m",
    "duplicate_candidate",
)
NATIVE_SIZE = {"T": (7680.0, 4320.0), "W": (1920.0, 1080.0)}


def column_band(x, W):
    """Image third of a native x.

    Args:
        x: x in native pixels (scalar or array).
        W: Image width in native pixels.

    Returns:
        0, 1 or 2 (int, or array for array input).
    """
    b = np.minimum(2, np.floor(3.0 * np.asarray(x, float) / float(W))).astype(
        int
    )
    return int(b) if b.ndim == 0 else b


def _project(X, Z, pitch_deg, f, height=0.0):
    """Image position of a ground point for a camera with this tilt."""
    a = math.radians(pitch_deg)
    yc = (1.0 - height) * math.cos(a) - Z * math.sin(a)
    zc = Z * math.cos(a) + (1.0 - height) * math.sin(a)
    return f * X / zc, f * yc / zc


def exit_geometry(k, s_h, pitch_deg, f, W, H, side=1):
    """Where row k leaves the image.

    Row k lies at the lateral offset (k - 1/2) s_h on the given side. The exit
    is the smallest forward distance at which its base is still in the image
    (bisection to 1e-9 h).

    Args:
        k: Row number (1 = nearest).
        s_h: Crop-row spacing in camera heights.
        pitch_deg: Camera tilt in degrees.
        f: Native focal length in pixels.
        W: Image width.
        H: Image height.
        side: +1 for the right side, -1 for the left.

    Returns:
        (Z, range R, image x of the exit, column band), distances in camera
        heights.

    Raises:
        ValueError: If the row never enters the image.
    """
    X = side * (k - 0.5) * s_h

    def inside(Z):
        u, v = _project(X, Z, pitch_deg, f)
        return abs(u) <= W / 2.0 and v <= H / 2.0

    lo, hi = 0.0, 1e4
    if not inside(hi):
        raise ValueError(f"row {k} never enters the image within 1e4 h")
    while hi - lo > BISECT_TOL_H:
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if inside(mid) else (mid, hi)
    u = _project(X, hi, pitch_deg, f)[0]
    return (
        hi,
        math.hypot(X, hi),
        u,
        column_band(min(max(u + W / 2.0, 0.0), float(W)), W),
    )


def theta_best(R_h, hp_over_h):
    """Ray angle of a vertical plant of height H_p at horizontal range R.

    Args:
        R_h: Range in camera heights.
        hp_over_h: Plant height over the camera height.

    Returns:
        θ in mrad.
    """
    return 1000.0 * (math.atan(1.0 / R_h) - math.atan((1.0 - hp_over_h) / R_h))


def pod_curve(beta0, beta1, campaign="T", f_in=1350.0):
    """POD of a 2P fit as a function of θ.

    Args:
        beta0: Intercept.
        beta1: Slope on the covariate (ln θ in T; ln of input px in W).
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        f_in: Focal length of the 1x input in pixels.

    Returns:
        Callable θ (mrad) -> POD.
    """
    if campaign == "W":
        return lambda th: float(
            expit(beta0 + beta1 * math.log(th * f_in / 1000.0))
        )
    return lambda th: float(expit(beta0 + beta1 * math.log(th)))


def rows_per_side(
    pod_by_band, hp_over_h, s_h, pitch_deg, f, W, H, K=K_ROWS, side=1
):
    """Expected number of detected rows on one side at a plant height.

    Sum over rows 1..K of the POD at the angle of the plant where the row leaves
    the image.

    Args:
        pod_by_band: {column band: callable θ (mrad) -> POD}.
        hp_over_h: Plant height over the camera height.
        s_h: Crop-row spacing in camera heights.
        pitch_deg: Camera tilt in degrees.
        f: Native focal length in pixels.
        W: Image width.
        H: Image height.
        K: Number of rows counted on each side.
        side: +1 for the right side, -1 for the left.

    Returns:
        Rows, or NaN if a needed band has no POD.
    """
    tot = 0.0
    for k in range(1, K + 1):
        _, R, _, b = exit_geometry(k, s_h, pitch_deg, f, W, H, side)
        fn = pod_by_band.get(b)
        if fn is None:
            return float("nan")
        tot += fn(theta_best(R, hp_over_h))
    return tot


def rows_per_pass(
    pod_by_band, hp_over_h, s_h, pitch_deg, f, W, H, h_m, K=K_ROWS
):
    """Rows per pass (both sides) and the swath they span.

    Args:
        pod_by_band: {column band: callable θ (mrad) -> POD}.
        hp_over_h: Plant height over the camera height.
        s_h: Crop-row spacing in camera heights.
        pitch_deg: Camera tilt in degrees.
        f: Native focal length in pixels.
        W: Image width.
        H: Image height.
        h_m: Camera height in metres.
        K: Number of rows counted on each side.

    Returns:
        Dict with right, left, rows_per_pass and swath_m.
    """
    right = rows_per_side(pod_by_band, hp_over_h, s_h, pitch_deg, f, W, H, K, 1)
    left = rows_per_side(pod_by_band, hp_over_h, s_h, pitch_deg, f, W, H, K, -1)
    return dict(
        right=right,
        left=left,
        rows_per_pass=right + left,
        swath_m=(right + left) * s_h * h_m,
    )


def unit_geometry(image_geoms, unit_of, frame_rows):
    """Geometry of each field.

    Median tilt and row spacing of its frames, native f, W, H.

    Args:
        image_geoms: {image_id: geom.ImageGeom}.
        unit_of: {image_id: field}.
        frame_rows: frames.csv rows by image_id.

    Returns:
        {field: dict(pitch_deg, s_h, f, W, H)}.
    """
    out = {}
    for u in sorted(set(unit_of.values())):
        ids = sorted(i for i, uu in unit_of.items() if uu == u)
        out[u] = dict(
            pitch_deg=float(
                np.nanmedian([image_geoms[i].pitch_deg for i in ids])
            ),
            s_h=float(np.nanmedian([image_geoms[i].s_over_h() for i in ids])),
            f=float(np.median([float(frame_rows[i]["f_px"]) for i in ids])),
            W=float(frame_rows[ids[0]]["width"]),
            H=float(frame_rows[ids[0]]["height"]),
        )
    return out


def _cell_plants(cache, plants):
    """Plant-table rows in the order of the cell's arrays."""
    return (
        plants.set_index("plant_id").loc[cache.arrays["plant_id"]].reset_index()
    )


def band_pods(cache, plants, tau):
    """2P size model of the cell's plants in each image third, at τ.

    Args:
        cache: One scored cell (match.ScoreCache).
        plants: Plant-table rows (match.plant_table) of the cell's frames.
        tau: Confidence threshold of the operating point.

    Returns:
        {band: pod.Fit}.
    """
    pl = _cell_plants(cache, plants)
    camp = cache.key["campaign"]
    x = stats.covariate(pl["theta_mrad"], pl["f_in"], camp)
    y = (cache.arrays["mc_iou30"].astype(float) >= tau).astype(float)
    return {
        b: pod.fit_2p(
            x[pl["col_band"].to_numpy() == b], y[pl["col_band"].to_numpy() == b]
        )
        for b in (0, 1, 2)
    }


def hp_medians(plants):
    """Median plant height of all eligible plants and of each height tertile.

    Args:
        plants: Plant-table rows (match.plant_table) of the cell's frames.

    Returns:
        {"all": m, 1: m, 2: m, 3: m}.
    """
    gt = plants[
        (plants["role"] == "gt") & np.isfinite(plants["Hp_m"].astype(float))
    ]
    out = {"all": float(np.median(gt["Hp_m"]))}
    for q in (1, 2, 3):
        v = gt.loc[gt["hp_tertile"] == q, "Hp_m"].astype(float)
        out[q] = float(np.median(v)) if len(v) else float("nan")
    return out


def rows_cell(cache, plants, tau, geo, hp_m, h_m, f_in=None, K=K_ROWS):
    """Rows per pass of one cell at each plant height.

    Args:
        cache: One scored cell (match.ScoreCache).
        plants: Plant-table rows (match.plant_table) of the cell's frames.
        tau: Confidence threshold of the operating point.
        geo: Geometry of the field (unit_geometry): pitch_deg, s_h, f, W, H.
        hp_m: {"all": H_p, 1: H_p, 2: ..., 3: ...} plant heights in metres.
        h_m: Camera height in metres.
        f_in: Input focal length for W (default from the frames).
        K: Number of rows counted on each side.

    Returns:
        Rows of the agro_rows table.
    """
    fits = band_pods(cache, plants, tau)
    camp = cache.key["campaign"]
    fi = f_in if f_in is not None else geo["f"] / match.S_IN[camp]
    pods = {
        b: pod_curve(ft.beta0, ft.beta1, camp, fi)
        for b, ft in fits.items()
        if ft.status == "ok"
    }
    rows = []
    for name, hp in hp_m.items():
        r = (
            rows_per_pass(
                pods,
                hp / h_m,
                geo["s_h"],
                geo["pitch_deg"],
                geo["f"],
                geo["W"],
                geo["H"],
                h_m,
                K,
            )
            if np.isfinite(hp)
            else dict(
                right=np.nan, left=np.nan, rows_per_pass=np.nan, swath_m=np.nan
            )
        )
        rows.append(
            dict(
                _cell_key(cache),
                hp=str(name),
                hp_m=hp,
                **r,
                band_status="|".join(
                    f"{b}:{ft.status}" for b, ft in sorted(fits.items())
                ),
            )
        )
    return rows


def _cell_key(cache):
    """Cell key columns of a ScoreCache."""
    k = cache.key
    return dict(
        campaign=k["campaign"],
        unit=k["unit"],
        arm=k["arm"],
        seed=k["seed"],
        input=k["input"],
        merge=k["merge"],
        variant=k.get("variant") or "",
    )


def _dist_band(z_m):
    """Distance band of a distance in metres."""
    for lo, hi, name in match.DIST_BANDS_M:
        if lo <= z_m < hi:
            return name
    return ""


def row_length_m(
    image_id, geom, mask, rows, h_m, size, z_min_h=None, step_px=1.0
):
    """Length of the row lines on the ground, by distance band.

    Each row line is sampled from the vanishing point to the bottom edge at 1 px
    steps; a step counts when both ends are in the image, below the horizon,
    outside the mask and nearer than the bottom of the image.

    Args:
        image_id: Frame identifier, e.g. "T_A_r1a_f00642".
        geom: Geometry of the frames (match.GeomSet).
        mask: Scoring mask of the frame, or None.
        rows: Indices of the row lines.
        h_m: Camera height in metres.
        size: (W, H) of the image.
        z_min_h: Nearest distance counted in camera heights (default: the image
            bottom).
        step_px: Sampling step in pixels.

    Returns:
        {row: {"all": m, band: m, ...}}.
    """
    W, H = (float(v) for v in size)
    xv, yv, ok = geom.vp(image_id)
    angles = sorted(geom.row_angles(image_id)) if ok else []
    if z_min_h is None:
        z_min_h = float(
            np.asarray(geom.to_ground(image_id, [[W / 2.0, H]])[1])[0]
        )
    out = {}
    for k in rows:
        phi = angles[k]
        d = np.array([math.sin(phi), math.cos(phi)])
        t_max = (H - yv) / d[1] if d[1] > 0 else 0.0
        t = np.append(np.arange(0.0, t_max, step_px), t_max)
        p = np.column_stack([xv + t * d[0], yv + t * d[1]])
        X, Z, valid = (np.asarray(a) for a in geom.to_ground(image_id, p))
        inside = (
            (p[:, 0] >= 0) & (p[:, 0] <= W) & (p[:, 1] >= 0) & (p[:, 1] <= H)
        )
        free = (
            ~np.asarray(mask.contains(p[:, 0], p[:, 1]), bool)
            if mask is not None
            else np.ones(len(p), bool)
        )
        good = inside & valid & free & (np.where(valid, Z, -np.inf) >= z_min_h)
        seg = good[:-1] & good[1:]
        with np.errstate(invalid="ignore"):
            dl = np.hypot(np.diff(X), np.diff(Z)) * h_m
            zm = 0.5 * (Z[:-1] + Z[1:]) * h_m
        res = {"all": float(dl[seg].sum())}
        for lo, hi, name in match.DIST_BANDS_M:
            res[name] = float(dl[seg & (zm >= lo) & (zm < hi)].sum())
        out[k] = res
    return out


def fp_density_cell(cache, plants, tau, geom, masks, h_m):
    """False positives per 10 m of row in one cell.

    Counts the false positives (status F, confidence >= τ) and the row length
    (rows with at least two eligible plants) over the cell's frames that have
    row lines, overall and by distance band.

    Args:
        cache: One scored cell (match.ScoreCache).
        plants: Plant-table rows (match.plant_table) of the cell's frames.
        tau: Confidence threshold of the operating point.
        geom: Geometry of the frames (match.GeomSet).
        masks: Scoring masks by image_id.
        h_m: Camera height in metres.

    Returns:
        Rows with n_fp, length_m and fp_per_10m per distance band.
    """
    a = cache.arrays
    names = ["all"] + [b for _, _, b in match.DIST_BANDS_M]
    n_fp, length = dict.fromkeys(names, 0), dict.fromkeys(names, 0.0)
    for iid in map(str, a["frames"]):
        rk = frame_rows_with_gt(plants[plants["image_id"] == iid])
        if not rk:
            continue
        for res in row_length_m(
            iid, geom, masks[iid], rk, h_m, NATIVE_SIZE[cache.key["campaign"]]
        ).values():
            for b in names:
                length[b] += res[b]
        sel = (
            (a["det_image"] == iid)
            & (a["det_status_iou30"] == match.F)
            & (a["det_conf"].astype(float) >= tau)
        )
        _, zm = _det_ground(geom, iid, a["det_box"][sel], h_m)
        n_fp["all"] += int(sel.sum())
        for z in zm:
            b = _dist_band(z) if np.isfinite(z) else ""
            if b:
                n_fp[b] += 1
    return [
        dict(
            _cell_key(cache),
            dist_band=b,
            n_fp=n_fp[b],
            length_m=length[b],
            fp_per_10m=10.0 * n_fp[b] / length[b] if length[b] > 0 else np.nan,
        )
        for b in names
    ]


def _det_ground(geom, image_id, boxes, h_m):
    """Row line and distance (m) of detections."""
    bc = match.bottom_centre(boxes)
    xv, yv, ok = geom.vp(image_id)
    k, _ = match.row_assign(
        bc, (xv, yv), geom.row_angles(image_id) if ok else []
    )
    _, z, valid = (np.asarray(a) for a in geom.to_ground(image_id, bc))
    return k, np.where(valid, z * h_m, np.nan)


def frame_rows_with_gt(plants_f, min_members=2):
    """Row lines of a frame with at least two eligible plants.

    Args:
        plants_f: Plant-table rows of one frame.
        min_members: Minimum number of plants.

    Returns:
        Sorted row indices.
    """
    gt = plants_f[(plants_f["role"] == "gt") & plants_f["row_k"].notna()]
    c = gt["row_k"].astype(int).value_counts()
    return sorted(int(k) for k, n in c.items() if n >= min_members)


def _outside(mask, pts):
    """Points outside the scoring mask."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    if mask is None or not len(pts):
        return np.ones(len(pts), bool)
    return ~np.asarray(mask.contains(pts[:, 0], pts[:, 1]), bool)


def count_cells(plants, cache, tau, geom, masks, h_m, lengths=None):
    """Hill counts per frame, row line and distance band.

    Over the rows with at least two eligible plants: N_GT eligible plants with
    their base in the scored region, N_det detections at τ on the row (hits and
    false positives), and the row length.

    Args:
        plants: Plant-table rows (match.plant_table) of the cell's frames.
        cache: One scored cell (match.ScoreCache).
        tau: Confidence threshold of the operating point.
        geom: Geometry of the frames (match.GeomSet).
        masks: Scoring masks by image_id.
        h_m: Camera height in metres.
        lengths: Row lengths if already computed.

    Returns:
        DataFrame of count cells.
    """
    a = cache.arrays
    rows = []
    for iid in map(str, a["frames"]):
        pf = plants[plants["image_id"] == iid]
        rk = frame_rows_with_gt(pf)
        if not rk:
            continue
        sel = (
            (a["det_image"] == iid)
            & (a["det_conf"].astype(float) >= tau)
            & np.isin(a["det_status_iou30"], (match.H, match.F))
        )
        boxes = a["det_box"][sel]
        dk, dz = _det_ground(geom, iid, boxes, h_m)
        dk = np.where(_outside(masks[iid], match.bottom_centre(boxes)), dk, -1)
        dband = np.array(
            [_dist_band(z) if np.isfinite(z) else "" for z in dz], dtype=object
        )
        if lengths is None:
            lens = row_length_m(
                iid,
                geom,
                masks[iid],
                rk,
                h_m,
                NATIVE_SIZE[cache.key["campaign"]],
            )
        else:
            lens = {k: lengths[(iid, k)] for k in rk}
        gt = pf[(pf["role"] == "gt") & pf["row_k"].notna()]
        gt = (
            gt[_outside(masks[iid], gt[["base_x", "base_y"]].to_numpy(float))]
            if len(gt)
            else gt
        )
        for k in rk:
            for _, _, d in match.DIST_BANDS_M:
                L = lens[k].get(d, 0.0)
                if L <= 0:
                    continue
                n_gt = int(
                    (
                        (gt["row_k"].astype(int) == k) & (gt["dist_band"] == d)
                    ).sum()
                )
                n_det = int(((dk == k) & (dband == d)).sum())
                rows.append(
                    dict(
                        _cell_key(cache),
                        image_id=iid,
                        row_k=k,
                        dist_band=d,
                        n_gt=n_gt,
                        n_det=n_det,
                        length_m=L,
                        abs_err_per_5m=(
                            abs(n_det - n_gt) / L * 5.0
                            if L >= MIN_CELL_M
                            else np.nan
                        ),
                    )
                )
    return pd.DataFrame(
        rows,
        columns=list(_cell_key(cache))
        + [
            "image_id",
            "row_k",
            "dist_band",
            "n_gt",
            "n_det",
            "length_m",
            "abs_err_per_5m",
        ],
    )


def count_summary(cells):
    """Bias and error of the hill counts per distance band.

    bias = Σ(N_det - N_GT) / ΣN_GT (%); MAE = Σ|N_det - N_GT| per 5 m of row;
    ratios of sums.

    Args:
        cells: Rows of count_cells.

    Returns:
        DataFrame per distance band.
    """
    rows = []
    for d, g in cells.groupby("dist_band", sort=False):
        n_gt, L = int(g["n_gt"].sum()), float(g["length_m"].sum())
        rows.append(
            dict(
                dist_band=d,
                n_cells=len(g),
                n_gt=n_gt,
                n_det=int(g["n_det"].sum()),
                length_m=L,
                bias_pct=(
                    100.0 * (g["n_det"].sum() - n_gt) / n_gt if n_gt else np.nan
                ),
                mae_per_5m=(
                    float(np.abs(g["n_det"] - g["n_gt"]).sum() / L * 5.0)
                    if L > 0
                    else np.nan
                ),
            )
        )
    return pd.DataFrame(rows)


def recall_small_near(plants, cache, tau, z_max_m=NEAR_SMALL_M):
    """Recall at τ of the small near plants of a cell.

    Eligible plants within 3 m in the lowest height tertile.

    Args:
        plants: Plant-table rows (match.plant_table) of the cell's frames.
        cache: One scored cell (match.ScoreCache).
        tau: Confidence threshold of the operating point.
        z_max_m: Maximum distance in metres.

    Returns:
        (recall, number of plants).
    """
    pl = _cell_plants(cache, plants)
    sel = (pl["Z_m"].astype(float) <= z_max_m).to_numpy() & (
        pl["hp_tertile"] == 1
    ).to_numpy()
    hit = cache.arrays["mc_iou30"].astype(float) >= tau
    n = int(sel.sum())
    return (float(hit[sel].mean()) if n else float("nan")), n


def fp_candidates(cache, tau, geom, h_m, arm, z_min_m=AUDIT_Z_MIN_M):
    """Far false positives of one cell, the pool of the blind audit.

    Status F, confidence >= τ and bottom centre at least z_min_m away; flagged
    as duplicate candidates when they overlap a hit (IoU >= 0.5).

    Args:
        cache: One scored cell (match.ScoreCache).
        tau: Confidence threshold of the operating point.
        geom: Geometry of the frames (match.GeomSet).
        h_m: Camera height in metres.
        arm: Arm (training label set), e.g. "D3".
        z_min_m: Minimum distance in metres.

    Returns:
        DataFrame of candidates.
    """
    a = cache.arrays
    rows = []
    for iid in sorted(set(map(str, a["det_image"]))):
        fi = np.flatnonzero(
            (a["det_image"] == iid)
            & (a["det_status_iou30"] == match.F)
            & (a["det_conf"].astype(float) >= tau)
        )
        if not len(fi):
            continue
        _, z, valid = (
            np.asarray(v)
            for v in geom.to_ground(iid, match.bottom_centre(a["det_box"][fi]))
        )
        hb = a["det_box"][
            (a["det_image"] == iid) & (a["det_status_iou30"] == match.H)
        ]
        dup = (
            (match.iou_matrix(a["det_box"][fi], hb) >= AUDIT_DUP_IOU).any(
                axis=1
            )
            if len(hb)
            else np.zeros(len(fi), bool)
        )
        for j, d in enumerate(fi):
            zm = float(z[j]) * h_m if valid[j] else np.nan
            if np.isfinite(zm) and zm >= z_min_m:
                b = a["det_box"][d]
                rows.append(
                    dict(
                        arm=arm,
                        unit=cache.key["unit"],
                        image_id=iid,
                        det_index=int(d),
                        x1=float(b[0]),
                        y1=float(b[1]),
                        x2=float(b[2]),
                        y2=float(b[3]),
                        conf=float(a["det_conf"][d]),
                        Z_m=zm,
                        duplicate_candidate=bool(dup[j]),
                    )
                )
    return pd.DataFrame(rows, columns=list(CANDIDATE_COLUMNS))


def _allocate(n, counts):
    """Allocate n draws to groups in proportion to their counts.

    Largest remainders.
    """
    keys = sorted(counts)
    total = sum(counts.values())
    if total == 0:
        return {k: 0 for k in keys}
    n = min(n, total)
    raw = {k: n * counts[k] / total for k in keys}
    alloc = {k: min(counts[k], int(math.floor(raw[k]))) for k in keys}
    while sum(alloc.values()) < n:
        k = max(
            (k for k in keys if alloc[k] < counts[k]),
            key=lambda k: (raw[k] - alloc[k], -keys.index(k)),
        )
        alloc[k] += 1
    return alloc


def fp_audit_sample(
    caches_F,
    caches_D3,
    geom,
    h_m,
    seed_parts=("fp_audit",),
    n=AUDIT_N,
    z_min_m=AUDIT_Z_MIN_M,
):
    """Blind audit sample of far false positives.

    50 of F and 50 of D3 at 1x (seed-0 models), allocated to fields in
    proportion to their far false positives and drawn with seeded generators.
    The sheet shows only a neutral id; the key maps it back.

    Args:
        caches_F: {unit: (ScoreCache, τ1)} of F at 1x, seed 0.
        caches_D3: {unit: (ScoreCache, τ1)} of D3 at 1x, seed 0.
        geom: Geometry of the frames (match.GeomSet).
        h_m: Camera height in metres.
        seed_parts: Key of the random streams.
        n: Draws for F and for D3.
        z_min_m: Minimum distance in metres.

    Returns:
        (sheet, key) DataFrames.
    """
    picked = []
    for arm, caches, n_arm in (("F", caches_F, n[0]), ("D3", caches_D3, n[1])):
        cands = {
            u: fp_candidates(c, tau, geom, h_m, arm, z_min_m)
            for u, (c, tau) in sorted(caches.items())
        }
        alloc = _allocate(n_arm, {u: len(df) for u, df in cands.items()})
        for u, df in cands.items():
            if alloc[u]:
                rng = np.random.default_rng(
                    match.derive_seed(*seed_parts, arm, u)
                )
                picked.append(
                    df.iloc[
                        np.sort(rng.choice(len(df), alloc[u], replace=False))
                    ]
                )
    key = (
        pd.concat(picked, ignore_index=True)
        if picked
        else pd.DataFrame(columns=list(CANDIDATE_COLUMNS))
    )
    order = np.random.default_rng(
        match.derive_seed(*seed_parts, "ids")
    ).permutation(len(key))
    key = key.iloc[order].reset_index(drop=True)
    key.insert(0, "audit_id", [f"fp{i + 1:03d}" for i in range(len(key))])
    key["crop_file"] = [f"crops/{i}.png" for i in key["audit_id"]]
    sheet = pd.DataFrame(
        {
            "audit_id": key["audit_id"],
            "crop_file": key["crop_file"],
            "type": "",
            "notes": "",
        }
    )
    return sheet, key


def fp_audit_crops(key, load_image, out_dir):
    """Write the audit crops.

    Three times the box about its centre, native pixels.

    Args:
        key: The audit key.
        load_image: Callable image_id -> native frame.
        out_dir: Output folder.

    Raises:
        OSError: If a crop cannot be encoded.
    """
    import cv2

    os.makedirs(os.path.join(out_dir, "crops"), exist_ok=True)
    for r in key.itertuples(index=False):
        img = load_image(r.image_id)
        cx, cy, w, h = (
            (r.x1 + r.x2) / 2,
            (r.y1 + r.y2) / 2,
            3 * (r.x2 - r.x1),
            3 * (r.y2 - r.y1),
        )
        x1, y1 = (
            max(0, int(math.floor(cx - w / 2))),
            max(0, int(math.floor(cy - h / 2))),
        )
        x2, y2 = (
            min(img.shape[1], int(math.ceil(cx + w / 2))),
            min(img.shape[0], int(math.ceil(cy + h / 2))),
        )
        ok, png = cv2.imencode(
            ".png", img[y1 : max(y2, y1 + 1), x1 : max(x2, x1 + 1)]
        )
        if not ok:
            raise OSError(f"could not encode {r.crop_file}")
        with open(os.path.join(out_dir, r.crop_file), "wb") as fh:
            fh.write(png.tobytes())


def load_field_variables(path):
    """The field variables of config/field_variables.csv.

    Args:
        path: Path of the file.

    Returns:
        DataFrame: unit, weed score 0-3, residue, waterlogging, V-stage mean and
        SD.

    Raises:
        ValueError: For other columns or a weed score outside 0-3.
    """
    df = pd.read_csv(path, dtype={"unit": str}, keep_default_na=False)
    if tuple(df.columns) != FIELD_COLUMNS:
        raise ValueError(
            f"{path}: columns {list(df.columns)} != {list(FIELD_COLUMNS)}"
        )
    w = pd.to_numeric(df["weed_0_3"], errors="coerce")
    if not w.isin((0, 1, 2, 3)).all():
        raise ValueError(f"{path}: weed_0_3 must be 0, 1, 2 or 3")
    return df


PER_FIELD_BASE = (
    ("unit", "frames", "eligible_gt", "codec")
    + FIELD_COLUMNS[1:]
    + ("report_separately",)
)


def per_field_table(units_info, field_vars, results):
    """The per-field table.

    Args:
        units_info: {field: dict(frames, eligible_gt, codec)}.
        field_vars: Field variables.
        results: {column: {field: value}} of results.

    Returns:
        DataFrame, one row per field.

    Raises:
        ValueError: If a field has no variables.
    """
    fv = field_vars.set_index("unit")
    missing = sorted(set(units_info) - set(fv.index))
    if missing:
        raise ValueError(f"no field variables for units {missing}")
    rows = []
    for u in units_info:
        r = dict(
            unit=u,
            **units_info[u],
            **{c: fv.at[u, c] for c in FIELD_COLUMNS[1:]},
            report_separately=u in SEPARATE_UNITS,
        )
        r.update({col: vals.get(u, np.nan) for col, vals in results.items()})
        rows.append(r)
    return pd.DataFrame(rows, columns=list(PER_FIELD_BASE) + list(results))


def unit_means(df, value, by=("arm", "input")):
    """Mean over seeds of a per-cell value, per group and field.

    Args:
        df: Table (pandas.DataFrame).
        value: Column to average.
        by: Grouping columns.

    Returns:
        DataFrame.
    """
    return df.groupby(list(by) + ["unit"], as_index=False)[value].mean()


def unit_summary(df, value, by=("arm", "input"), separate=SEPARATE_UNITS):
    """Mean over fields with a two-sided 95 % t-interval, per group.

    Args:
        df: Table (pandas.DataFrame).
        value: Column to summarise.
        by: Grouping columns.
        separate: Fields also reported on their own rows.

    Returns:
        DataFrame of summaries.
    """
    rows = []
    for key, g in df.groupby(list(by), sort=True):
        key = key if isinstance(key, tuple) else (key,)
        v = g[value].to_numpy(float)
        t = stats.one_sample_t(v[np.isfinite(v)])
        rows.append(
            dict(
                zip(by, key),
                unit="mean",
                n_units=t.n,
                value=t.mean,
                lo95=t.lo95,
                hi95=t.hi95,
            )
        )
        for u in separate:
            s = g[g["unit"] == u]
            if len(s):
                rows.append(
                    dict(
                        zip(by, key),
                        unit=u,
                        n_units=1,
                        value=float(s[value].iloc[0]),
                    )
                )
    return pd.DataFrame(rows)


def recall_small_vs_F(df, value="recall", ref_arm="F", by_input="input"):
    """Recall of each arm and its paired difference from F, over fields.

    Args:
        df: Table (pandas.DataFrame).
        value: Recall column.
        ref_arm: Reference arm.
        by_input: Input column.

    Returns:
        DataFrame with means and t-intervals.
    """
    rows = []
    ref = df[df["arm"] == ref_arm].set_index(["unit", by_input])[value]
    for (arm, inp), g in df.groupby(["arm", by_input], sort=True):
        gi = g.set_index(["unit", by_input])[value]
        d = (gi - ref.reindex(gi.index)).to_numpy(float)
        t, td = (
            stats.one_sample_t(
                gi.to_numpy(float)[np.isfinite(gi.to_numpy(float))]
            ),
            stats.one_sample_t(d[np.isfinite(d)]),
        )
        rows.append(
            dict(
                arm=arm,
                input=inp,
                n_units=t.n,
                mean=t.mean,
                lo95=t.lo95,
                hi95=t.hi95,
                diff_vs_F=td.mean,
                diff_lo95=td.lo95,
                diff_hi95=td.hi95,
                note="PA yardstick: within 1-2 points of F (quoted)",
            )
        )
    return pd.DataFrame(rows)
