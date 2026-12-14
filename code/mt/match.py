"""Scoring of one cell (campaign, held-out field, arm, seed, input).

The plant table of a frame lists every mark of A's record with its role
(eligible or one of the ignore roles), size θ, distance, crop row,
nearest-neighbour gap on the ground and plant height. Detections are matched to
the eligible plants in three ways: greedy by confidence at IoU >= 0.3, at IoU >=
0.5, and at IoU >= 0.3 within a ground-plane gate of half the plant's
nearest-neighbour gap. A detection that matches no plant is neutral when its
centre lies in the scoring mask or it overlaps an ignore mark, else a false
positive. Placebo draws shift the detections along their crop rows by about one
in-row spacing and match again; their hit rate is the chance level used by the
chance correction. The in-row spacing of a field (p̄/h) sets the size of the
shifts.
"""

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from mt import boxmatch, ignore, labels
from mt.geom import h_m as geom_h_m
from mt.geom import load_image_geoms
from mt.paths import FRAMES_GEOM, FRAMES_ROWS

H, N, F = 0, 1, 2
IOU_PRIMARY, IOU_SENSITIVITY = 0.3, 0.5
NEUTRAL_IOU = 0.3
GAP_FACTOR = 0.5
BASE_RADIUS = 0.5
PLACEBO_R = 20
PLACEBO_VARIANTS = {
    "label1": ("label", 1.0),
    "label0.7": ("label", 0.7),
    "label1.4": ("label", 1.4),
    "r1": ("r1", 1.0),
}
S_IN = labels.S_IN
T_F_IN = labels.F_IN_T
KEY_RUNG_T = 30.0
FLOOR_T_PRIMARY, FLOOR_T_SENSITIVITY = 6.0, 10.0
AB_SINGLE_FLAGS = ("ab_only_A", "ab_only_B")
THETA_EDGES_T = (
    6.0,
    7.5,
    10.5,
    15.0,
    21.0,
    30.0,
    42.0,
    60.0,
    84.0,
    120.0,
    168.0,
    np.inf,
)
DIST_BANDS_M = (
    (1.0, 3.0, "1-3"),
    (3.0, 5.0, "3-5"),
    (5.0, 7.0, "5-7"),
    (7.0, 10.0, "7-10"),
)
PLANT_COLUMNS = (
    "plant_id",
    "campaign",
    "unit",
    "image_id",
    "mark_idx",
    "gtset",
    "role",
    "theta_mrad",
    "theta_bin",
    "box_x1",
    "box_y1",
    "box_x2",
    "box_y2",
    "bc_x",
    "bc_y",
    "base_x",
    "base_y",
    "top_x",
    "top_y",
    "h_px",
    "in_band",
    "hai_cay",
    "zone",
    "valid_ground",
    "X_h",
    "Z_h",
    "Z_m",
    "R_m",
    "Hp_m",
    "hp_tertile",
    "gap_ground_h",
    "gap_input_px",
    "row_k",
    "row_off",
    "col_band",
    "dist_band",
    "f_native",
    "f_in",
    "t3_mrad",
    "floor_mrad",
)


def derive_seed(*parts):
    """Seed of one random stream.

    The first 8 bytes of SHA-256 of the joined parts.

    Args:
        *parts: Parts of the key, joined by '|'.

    Returns:
        Seed.
    """
    return int.from_bytes(
        hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8],
        "little",
    )


def bottom_centre(boxes):
    """Bottom centre of boxes: ((x1 + x2) / 2, y2).

    Args:
        boxes: Boxes (n, 4) as x1, y1, x2, y2 in native pixels.

    Returns:
        Array (n, 2).
    """
    b = np.asarray(boxes, float).reshape(-1, 4)
    return np.column_stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3]])


def box_centre(boxes):
    """Centre of boxes.

    Args:
        boxes: Boxes (n, 4) as x1, y1, x2, y2 in native pixels.

    Returns:
        Array (n, 2).
    """
    b = np.asarray(boxes, float).reshape(-1, 4)
    return np.column_stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2])


def ray_angles_mrad(p, q, f, cx, cy):
    """Angle between the camera rays through pairs of image points.

    Args:
        p: First points (n, 2), native pixels.
        q: Second points (n, 2).
        f: Native focal length in pixels.
        cx: Principal point x in native pixels.
        cy: Principal point y in native pixels.

    Returns:
        Angles in mrad.
    """
    p, q = (
        np.asarray(p, float).reshape(-1, 2),
        np.asarray(q, float).reshape(-1, 2),
    )
    r1 = np.column_stack(
        [p[:, 0] - cx, p[:, 1] - cy, np.full(len(p), float(f))]
    )
    r2 = np.column_stack(
        [q[:, 0] - cx, q[:, 1] - cy, np.full(len(q), float(f))]
    )
    c = np.einsum("ij,ij->i", r1, r2) / (
        np.linalg.norm(r1, axis=1) * np.linalg.norm(r2, axis=1)
    )
    return 1000.0 * np.arccos(np.clip(c, -1.0, 1.0))


def t_equivalent(mrad_t, f_in):
    """A T threshold in mrad expressed for a frame of 1x focal length f_in.

    Args:
        mrad_t: Threshold in T mrad.
        f_in: Focal length of the 1x input in pixels.

    Returns:
        Threshold in mrad.
    """
    return float(mrad_t) * T_F_IN / float(f_in)


def floor_mrad_for(campaign, f_native, floor_t=FLOOR_T_PRIMARY):
    """GT floor of a frame for the T floor of a reading.

    T: floor_t. W: floor_t x 1350 / f_in (11.25 mrad at f 1440 and 10.125 mrad
    at f 1600 for 6 mrad).

    Args:
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        f_native: Native focal length in pixels.
        floor_t: T floor of the reading in mrad (6 for the primary readings); W
            floors are converted by 1350/f_in.

    Returns:
        Floor in mrad.
    """
    return t_equivalent(floor_t, float(f_native) / S_IN[campaign])


def theta_bins(theta_mrad, f_in):
    """Size bin of each plant.

    T edges 6, 7.5, 10.5, 15, 21, 30, 42, 60, 84, 120, 168 mrad and above; W
    edges are the T edges x 1350 / f_in. Bins are half-open [lo, hi).

    Args:
        theta_mrad: Angular plant size in mrad.
        f_in: Focal length of the 1x input in pixels.

    Returns:
        Bin index per plant; -1 below the first edge or without θ.
    """
    th = np.atleast_1d(np.asarray(theta_mrad, float))
    edges = (
        np.asarray(THETA_EDGES_T)
        * T_F_IN
        / np.broadcast_to(np.asarray(f_in, float), th.shape)[:, None]
    )
    idx = (th[:, None] >= edges).sum(axis=1) - 1
    return np.where(np.isfinite(th), idx, -1).astype(int)


def plant_height_m(R_m, h_m, theta_mrad):
    """Height of a vertical plant from its angular size and range.

    Args:
        R_m: Horizontal range in metres.
        h_m: Camera height in metres.
        theta_mrad: Angular plant size in mrad.

    Returns:
        Height in metres.
    """
    R_h = np.asarray(R_m, float) / h_m
    with np.errstate(divide="ignore", invalid="ignore"):
        return h_m * (
            1.0
            - R_h
            * np.tan(
                np.arctan(1.0 / R_h) - np.asarray(theta_mrad, float) / 1000.0
            )
        )


def tertile_edges(hp_m):
    """Edges of the plant-height tertiles of a campaign.

    Args:
        hp_m: Heights (m) of all eligible plants.

    Returns:
        (e1, e2): the 1/3 and 2/3 percentiles.
    """
    v = np.asarray(hp_m, float)
    v = v[np.isfinite(v)]
    e1, e2 = np.percentile(v, [100.0 / 3.0, 200.0 / 3.0])
    return float(e1), float(e2)


def hp_tertile(hp_m, edges):
    """Height tertile of plants.

    Args:
        hp_m: Heights in metres.
        edges: Edges of the height tertiles in metres.

    Returns:
        1, 2 or 3 per plant; NaN without a height.
    """
    v = np.asarray(hp_m, float)
    t = 1.0 + (v >= edges[0]) + (v >= edges[1])
    return np.where(np.isfinite(v), t, np.nan)


@dataclass(frozen=True)
class _RecordView:
    """Arrays of one label record.

    ImageLabels or dict), for vectorised scoring.
    """

    image_id: str
    size: tuple
    base: np.ndarray
    top: np.ndarray
    box: np.ndarray
    h_px: np.ndarray
    theta: np.ndarray
    border: np.ndarray
    hai_cay: tuple
    flags: tuple
    bo_qua: list
    band_edge: object


def _record_view(rec, strips):
    """_RecordView of a record with the band edge of the given strip count."""
    if isinstance(rec, dict):
        marks, size, iid = (
            rec["marks"],
            tuple(map(float, rec["native_size"])),
            rec["image_id"],
        )
        band = rec["band"].get(str(strips)) if rec.get("band") else None
        edge = band["edge_rows"] if band else None
        get = lambda m, k: m[k]
        bo_qua = [list(map(float, b)) for b in rec["bo_qua"]]
    else:
        if int(rec.strips) != int(strips):
            raise ValueError(
                f"{rec.image_id}: label strips {rec.strips} != analysis strips"
                f" {strips}"
            )
        marks, size, iid, edge = (
            rec.marks,
            tuple(map(float, rec.native_size)),
            rec.image_id,
            rec.band_edge,
        )
        get = lambda m, k: getattr(m, k)
        bo_qua = [list(map(float, b)) for b in rec.bo_qua]
    th = [get(m, "theta_mrad") for m in marks]
    return _RecordView(
        image_id=iid,
        size=size,
        base=np.array([get(m, "base") for m in marks], float).reshape(-1, 2),
        top=np.array([get(m, "top") for m in marks], float).reshape(-1, 2),
        box=np.array([get(m, "box") for m in marks], float).reshape(-1, 4),
        h_px=np.array([get(m, "h_px") for m in marks], float),
        theta=np.array([np.nan if t is None else t for t in th], float),
        border=np.array([bool(get(m, "border")) for m in marks], bool),
        hai_cay=tuple(
            get(m, "hai_cay") if not isinstance(m, dict) else m.get("hai_cay")
            for m in marks
        ),
        flags=tuple(
            tuple(
                m.get("flags", ())
                if isinstance(m, dict)
                else getattr(m, "flags", ())
            )
            for m in marks
        ),
        bo_qua=bo_qua,
        band_edge=None if edge is None else [float(e) for e in edge],
    )


class GeomSet:
    """Per-image geometry.

    Geom.ImageGeom) by image id, with the camera height of each campaign.
    """

    def __init__(self, images, h_m):
        """Geometry set.

        Args:
            images: {image_id: geom.ImageGeom}.
            h_m: Callable campaign -> camera height (m).
        """
        self.images, self._h_m = dict(images), h_m

    def to_ground(self, image_id, pts):
        """Ground position of image points.

        Args:
            image_id: Frame identifier, e.g. "T_A_r1a_f00642".
            pts: Points (n, 2), native pixels.

        Returns:
            (X, Z, valid) in camera heights.
        """
        return self.images[image_id].to_ground(pts)

    def horizon(self, image_id, source="label"):
        """Horizon line of a frame.

        Args:
            image_id: Frame identifier, e.g. "T_A_r1a_f00642".
            source: "label" or "r1".

        Returns:
            (point, unit normal towards the ground).
        """
        return self.images[image_id].horizon(source)

    def vp(self, image_id):
        """Vanishing point of a frame's crop rows.

        Args:
            image_id: Frame identifier, e.g. "T_A_r1a_f00642".

        Returns:
            (x, y, ok).
        """
        return self.images[image_id].vp()

    def row_angles(self, image_id):
        """Angles of a frame's row lines about the vanishing point.

        Args:
            image_id: Frame identifier, e.g. "T_A_r1a_f00642".

        Returns:
            Radians.
        """
        return self.images[image_id].row_angles()

    def pitch_deg(self, image_id, source="label"):
        """Tilt of a frame for a geometry source.

        Args:
            image_id: Frame identifier, e.g. "T_A_r1a_f00642".
            source: "label" or "r1".

        Returns:
            Degrees.
        """
        g = self.images[image_id]
        return float(g.pitch_deg if source == "label" else g.r1.tilt_deg)

    def h_m(self, campaign):
        """Camera height of a campaign.

        Args:
            campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p
                frames, three fields).

        Returns:
            Metres.
        """
        return self._h_m(campaign)


@dataclass(frozen=True)
class FloorMask:
    """A scoring mask tagged with the T floor it was built at.

    Attributes:
        mask: The mask (ignore.Mask).
        floor_t: T floor of the reading in mrad.
    """

    mask: object
    floor_t: float

    def contains(self, x, y):
        """Whether native points lie in the mask.

        Args:
            x: x coordinates.
            y: y coordinates.

        Returns:
            bool array.
        """
        return self.mask.contains(x, y)

    @property
    def sha256(self):
        """SHA-256 of the mask."""
        return self.mask.sha256


def scoring_masks(records, floor_t=FLOOR_T_PRIMARY):
    """Scoring masks of label records at the floor of a reading.

    Args:
        records: {image_id: labels.ImageLabels or a list of them (union)}.
        floor_t: T floor of the reading in mrad (6 for the primary readings); W
            floors are converted by 1350/f_in.

    Returns:
        {image_id: FloorMask}; at the primary floor the mask is M0.

    Raises:
        TypeError: For records that are not labels.ImageLabels.
    """
    out = {}
    for iid, recs in records.items():
        recs = list(recs) if isinstance(recs, (list, tuple)) else [recs]
        if not all(isinstance(r, labels.ImageLabels) for r in recs):
            raise TypeError(
                f"{iid}: scoring masks are built from labels.ImageLabels"
                " records (labels.load_task)"
            )
        campaign = ignore.campaign_of(recs[0].native_size)
        floor = (
            None
            if floor_t == FLOOR_T_PRIMARY
            else floor_mrad_for(campaign, recs[0].f_px, floor_t)
        )
        out[iid] = FloorMask(
            ignore.scoring_mask(recs, campaign, floor_mrad=floor),
            float(floor_t),
        )
    return out


def _mask_contains(mask, pts):
    """Points in a mask (all outside without a mask)."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    if mask is None or len(pts) == 0:
        return np.zeros(len(pts), bool)
    return np.asarray(mask.contains(pts[:, 0], pts[:, 1]), bool).reshape(
        len(pts)
    )


def _roles(theta, border, base, bo_qua, floor_mrad, ab_single):
    """Role of each mark: gt or one of the ignore roles."""
    role = np.full(len(theta), "gt", dtype=object)
    in_boqua = (
        np.array([boxmatch.in_boxes(b, bo_qua) for b in base], bool)
        if len(base)
        else np.zeros(0, bool)
    )
    role[in_boqua] = "ign_boqua"
    role[~(theta >= floor_mrad)] = "ign_subfloor"
    role[ab_single] = "ign_ab_single"
    role[border] = "ign_border"
    return role


def row_assign(pts, vp, rows):
    """Nearest crop-row line of points, by angle about the vanishing point.

    A point belongs to the nearest row when its angular offset is at most half
    the local row spacing.

    Args:
        pts: Points (n, 2), native pixels.
        vp: Vanishing point (x, y).
        rows: Row angles (rad).

    Returns:
        (row index or -1, offset in local spacings).
    """
    pts = np.asarray(pts, float).reshape(-1, 2)
    rows = np.sort(np.asarray(rows, float))
    if len(rows) < 2 or len(pts) == 0:
        return np.full(len(pts), -1, int), np.full(len(pts), np.nan)
    phi = np.arctan2(pts[:, 0] - vp[0], pts[:, 1] - vp[1])
    k = np.abs(phi[:, None] - rows[None, :]).argmin(axis=1)
    spacing = np.empty(len(rows))
    spacing[1:-1] = (rows[2:] - rows[:-2]) / 2
    spacing[0], spacing[-1] = rows[1] - rows[0], rows[-1] - rows[-2]
    off = np.abs(phi - rows[k]) / spacing[k]
    return np.where(off <= 0.5, k, -1), off


def nn_gap(points, neighbours, self_idx=None):
    """Distance of each point to its nearest neighbour.

    Args:
        points: Points (n, 2).
        neighbours: Neighbour points (m, 2).
        self_idx: For each point, its own row in neighbours (-1 if none), which
            is skipped.

    Returns:
        Distances; inf without a neighbour.
    """
    P = np.asarray(points, float).reshape(-1, 2)
    Q = np.asarray(neighbours, float).reshape(-1, 2)
    if len(Q) == 0:
        return np.full(len(P), np.inf)
    D = np.hypot(P[:, None, 0] - Q[None, :, 0], P[:, None, 1] - Q[None, :, 1])
    if self_idx is not None:
        si = np.asarray(self_idx, int)
        own = np.flatnonzero(si >= 0)
        D[own, si[own]] = np.inf
    return D.min(axis=1)


def _self_index(member):
    """Row of each member point in the neighbour set."""
    idx = np.full(len(member), -1, int)
    idx[member] = np.arange(int(member.sum()))
    return idx


def plant_table(
    rec, frame_row, geom, floor_mrad, strips, tertile_edges, gtset="A"
):
    """One row per mark of a label record, with its role and measurements.

    Roles: gt, ign_border, ign_subfloor, ign_boqua. Columns include the box, θ
    and its bin, ground distance Z (camera heights and m), crop row, ground gap
    to the nearest neighbour, plant height and its tertile.

    Args:
        rec: Label record (labels.ImageLabels or dict).
        frame_row: frames.csv row of the frame.
        geom: Geometry of the frames (GeomSet).
        floor_mrad: GT floor of the frame in mrad.
        strips: Number of strips of the far-band edge (16).
        tertile_edges: Edges of the height tertiles (m), or None.
        gtset: Label set of the reference ("A").

    Returns:
        DataFrame sorted by mark index.
    """
    v = _record_view(rec, strips)
    campaign, n = frame_row["campaign"], len(v.theta)
    if n == 0:
        return pd.DataFrame({c: [] for c in PLANT_COLUMNS})
    W, Hh = v.size
    f = float(frame_row["f_px"])
    s_in = S_IN[campaign]
    f_in = f / s_in
    role = _roles(
        v.theta,
        v.border,
        v.base,
        v.bo_qua,
        floor_mrad,
        np.array(
            [any(f in AB_SINGLE_FLAGS for f in fl) for fl in v.flags], bool
        ),
    )
    bc = bottom_centre(v.box)
    in_band = (
        np.array(
            [b[1] < boxmatch.band_row_at(v.band_edge, W, b[0]) for b in v.base],
            bool,
        )
        if v.band_edge is not None
        else np.zeros(n, bool)
    )
    Xb, Zb, valid = (np.asarray(a) for a in geom.to_ground(v.image_id, v.base))
    Xc, Zc, valid_c = (np.asarray(a) for a in geom.to_ground(v.image_id, bc))
    non_border = ~v.border
    nbr = non_border & valid_c
    gap_ground = nn_gap(
        np.column_stack([Xc, Zc]),
        np.column_stack([Xc, Zc])[nbr],
        _self_index(nbr),
    )
    gap_ground[~valid_c] = np.nan
    gap_input = nn_gap(bc, bc[non_border], _self_index(non_border)) / s_in
    xv, yv, ok = geom.vp(v.image_id)
    row_k, row_off = row_assign(
        v.base, (xv, yv), geom.row_angles(v.image_id) if ok else []
    )
    h_m = float(geom.h_m(campaign))
    with np.errstate(invalid="ignore", over="ignore"):
        R_h = np.hypot(Xb, Zb)
    Hp = np.where(valid, plant_height_m(R_h * h_m, h_m, v.theta), np.nan)
    dist = np.full(n, "", dtype=object)
    Zm = np.where(valid, Zb * h_m, np.nan)
    dist[valid & (Zm < 1.0)], dist[valid & (Zm >= 10.0)] = "<1", ">=10"
    for lo, hi, name in DIST_BANDS_M:
        dist[valid & (Zm >= lo) & (Zm < hi)] = name
    df = pd.DataFrame(
        {
            "plant_id": [f"{v.image_id}#{k}" for k in range(n)],
            "campaign": campaign,
            "unit": labels.analysis_unit(frame_row),
            "image_id": v.image_id,
            "mark_idx": np.arange(n),
            "gtset": gtset,
            "role": role,
            "theta_mrad": v.theta,
            "theta_bin": theta_bins(v.theta, np.full(n, f_in)),
            "box_x1": v.box[:, 0],
            "box_y1": v.box[:, 1],
            "box_x2": v.box[:, 2],
            "box_y2": v.box[:, 3],
            "bc_x": bc[:, 0],
            "bc_y": bc[:, 1],
            "base_x": v.base[:, 0],
            "base_y": v.base[:, 1],
            "top_x": v.top[:, 0],
            "top_y": v.top[:, 1],
            "h_px": v.h_px,
            "in_band": in_band,
            "hai_cay": list(v.hai_cay),
            "zone": [boxmatch.zone({"base": b}, Hh) for b in v.base],
            "valid_ground": valid,
            "X_h": np.where(valid, Xb, np.nan),
            "Z_h": np.where(valid, Zb, np.nan),
            "Z_m": Zm,
            "R_m": np.where(valid, R_h * h_m, np.nan),
            "Hp_m": Hp,
            "hp_tertile": (
                hp_tertile(Hp, tertile_edges)
                if tertile_edges is not None
                else np.nan
            ),
            "gap_ground_h": gap_ground,
            "gap_input_px": gap_input,
            "row_k": pd.array(np.where(row_k >= 0, row_k, -1), dtype="Int64"),
            "row_off": row_off,
            "col_band": np.minimum(2, np.floor(3.0 * bc[:, 0] / W)).astype(int),
            "dist_band": dist,
            "f_native": f,
            "f_in": f_in,
            "t3_mrad": t_equivalent(KEY_RUNG_T, f_in),
            "floor_mrad": float(floor_mrad),
        }
    )
    df.loc[df["row_k"] < 0, "row_k"] = pd.NA
    return (
        df.loc[:, list(PLANT_COLUMNS)]
        .sort_values(["image_id", "mark_idx"], kind="stable")
        .reset_index(drop=True)
    )


def plant_boxes(plants):
    """Boxes of plant-table rows.

    Args:
        plants: Plant-table rows (match.plant_table) of the cell's frames.

    Returns:
        Array (n, 4).
    """
    return (
        plants[["box_x1", "box_y1", "box_x2", "box_y2"]]
        .to_numpy(float)
        .reshape(-1, 4)
    )


def iou_matrix(a, b):
    """IoU of every pair of boxes, with the arithmetic of boxmatch.iou.

    Args:
        a: Boxes (n, 4).
        b: Boxes (m, 4).

    Returns:
        Array (n, m).
    """
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    ix = np.maximum(
        0.0,
        np.minimum(a[:, None, 2], b[None, :, 2])
        - np.maximum(a[:, None, 0], b[None, :, 0]),
    )
    iy = np.maximum(
        0.0,
        np.minimum(a[:, None, 3], b[None, :, 3])
        - np.maximum(a[:, None, 1], b[None, :, 1]),
    )
    inter = ix * iy
    union = ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None] + (
        (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    )[None, :]
    union = union - inter
    out = np.zeros_like(inter)
    np.divide(inter, union, out=out, where=union > 0)
    return out


def processing_order(conf):
    """Order in which detections are matched.

    Confidence descending, ties in input order.

    Args:
        conf: Detection confidences (n,).

    Returns:
        Index array.
    """
    return np.argsort(-np.asarray(conf, float), kind="stable")


def greedy_match(conf, boxes, gt_boxes, thr, gate=None):
    """Greedy matching of detections to plants by confidence.

    Each detection, in processing order, takes the unmatched plant with the
    largest IoU >= thr (and inside the gate, if given); ties go to the smaller
    plant index.

    Args:
        conf: Detection confidences (n,).
        boxes: Boxes (n, 4) as x1, y1, x2, y2 in native pixels.
        gt_boxes: Plant boxes (k, 4).
        thr: IoU threshold.
        gate: Optional bool array (n, k) of allowed pairs.

    Returns:
        Index of the matched plant per detection, -1 if none.
    """
    conf = np.asarray(conf, float)
    out = np.full(len(conf), -1, int)
    k = len(np.asarray(gt_boxes).reshape(-1, 4))
    if len(conf) == 0 or k == 0:
        return out
    M = iou_matrix(boxes, gt_boxes)
    cand = M >= thr
    if gate is not None:
        cand &= np.asarray(gate, bool)
    has = cand.any(axis=1)
    used = np.zeros(k, bool)
    for d in (o for o in processing_order(conf) if has[o]):
        c = cand[d] & ~used
        if c.any():
            j = int(np.argmax(np.where(c, M[d], -1.0)))
            out[d], used[j] = j, True
    return out


def neutral_flags(boxes, ign_boxes, mask):
    """Neutral detections.

    Centre in the scoring mask, or IoU >= 0.3 with an ignore mark.

    Args:
        boxes: Boxes (n, 4) as x1, y1, x2, y2 in native pixels.
        ign_boxes: Boxes of the ignore marks.
        mask: Scoring mask of the frame, or None.

    Returns:
        (centre in the mask, neutral) bool arrays.
    """
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    centre_in = _mask_contains(mask, box_centre(boxes))
    ign = np.asarray(ign_boxes, float).reshape(-1, 4)
    near_ign = (
        (iou_matrix(boxes, ign) >= NEUTRAL_IOU).any(axis=1)
        if len(ign)
        else np.zeros(len(boxes), bool)
    )
    return centre_in, centre_in | near_ign


def statuses(match, neutral, rule="neutral"):
    """Status of each detection: hit (H), neutral (N) or false positive (F).

    Args:
        match: Index of the matched plant per detection, -1 if none.
        neutral: Whether each detection is neutral (neutral_flags).
        rule: False-positive rule: "neutral" or "strict".

    Returns:
        uint8 array of H, N, F codes; the strict rule has no N.

    Raises:
        ValueError: For an unknown rule.
    """
    match, neutral = np.asarray(match), np.asarray(neutral, bool)
    if rule not in ("neutral", "strict"):
        raise ValueError(f"unknown ignore rule {rule!r}")
    st = np.where(neutral & (rule == "neutral"), N, F)
    return np.where(match >= 0, H, st).astype(np.uint8)


def matched_conf(match, conf, k):
    """Confidence of the detection matched to each plant.

    Args:
        match: Index of the matched plant per detection, -1 if none.
        conf: Detection confidences (n,).
        k: Number of plants.

    Returns:
        Array (k,), NaN if unmatched.
    """
    mc = np.full(k, np.nan)
    hit = np.asarray(match) >= 0
    mc[np.asarray(match)[hit]] = np.asarray(conf, float)[hit]
    return mc


def gap_gate(det_pts, det_valid, gt_pts, gaps):
    """Ground-plane gate of the gap-gated matcher.

    A pair is allowed when the ground distance between the detection's and the
    plant's bottom centres is below half the plant's nearest-neighbour gap.

    Args:
        det_pts: Ground points of the detections (n, 2).
        det_valid: Whether each detection's point is below the horizon.
        gt_pts: Ground points of the plants (k, 2).
        gaps: Nearest-neighbour gaps of the plants.

    Returns:
        bool array (n, k).
    """
    P = np.asarray(det_pts, float).reshape(-1, 2)
    Q = np.asarray(gt_pts, float).reshape(-1, 2)
    D = np.hypot(P[:, None, 0] - Q[None, :, 0], P[:, None, 1] - Q[None, :, 1])
    return np.asarray(det_valid, bool)[:, None] & (
        D < GAP_FACTOR * np.asarray(gaps, float)[None, :]
    )


def base_point_match(conf, boxes, plants, radius=BASE_RADIUS):
    """Diagnostic matcher by base point, without an IoU condition.

    Args:
        conf: Detection confidences (n,).
        boxes: Boxes (n, 4) as x1, y1, x2, y2 in native pixels.
        plants: Plant boxes (k, 4).
        radius: Radius in plant heights.

    Returns:
        Index of the matched plant per detection, -1 if none.
    """
    conf = np.asarray(conf, float)
    plants = np.asarray(plants, float).reshape(-1, 4)
    out = np.full(len(conf), -1, int)
    if len(conf) == 0 or len(plants) == 0:
        return out
    bd, bg = bottom_centre(boxes), bottom_centre(plants)
    h = plants[:, 3] - plants[:, 1]
    D = np.hypot(
        bd[:, None, 0] - bg[None, :, 0], bd[:, None, 1] - bg[None, :, 1]
    )
    cand = D <= radius * h[None, :]
    ratio = np.divide(D, h[None, :], out=np.zeros_like(D), where=h[None, :] > 0)
    has = cand.any(axis=1)
    used = np.zeros(len(plants), bool)
    for d in (o for o in processing_order(conf) if has[o]):
        idx = np.flatnonzero(cand[d] & ~used)
        if len(idx):
            j = int(idx[np.argmin(ratio[d, idx])])
            out[d], used[j] = j, True
    return out


def hungarian_match(iou, thr=IOU_PRIMARY, gate=None):
    """One-to-one matching of label sets.

    Most pairs first, then the largest total IoU.

    Args:
        iou: IoU matrix (n, m).
        thr: IoU threshold.
        gate: Optional bool array of allowed pairs.

    Returns:
        List of (i, j, IoU).
    """
    M = np.asarray(iou, float)
    if M.size == 0:
        return []
    ok = M >= thr
    if gate is not None:
        ok &= np.asarray(gate, bool)
    Wt = np.where(ok, M.shape[0] + M.shape[1] + M, 0.0)
    r, c = linear_sum_assignment(-Wt)
    return [(int(i), int(j), float(M[i, j])) for i, j in zip(r, c) if ok[i, j]]


@dataclass(frozen=True)
class ShiftGeom:
    """Geometry of one image for the placebo shifts of one horizon source.

    Attributes:
        origin: Point on the horizon.
        normal: Unit normal towards the ground.
        vp: Origin of the shifts on the horizon.
        row_vp: Vanishing point of the row lines.
        rows: Row angles.
        flags: Flags of the geometry.
        tilt_deg: Camera tilt in degrees.
    """

    origin: tuple
    normal: tuple
    vp: tuple
    row_vp: tuple
    rows: tuple
    flags: tuple = ()
    tilt_deg: float = 0.0


def _point_on_line(origin, normal, x):
    """Point of a line at abscissa x."""
    (ox, oy), (nx, ny) = origin, normal
    return np.array([x, oy - (x - ox) * nx / ny])


def shift_geom(geom, image_id, source, width):
    """ShiftGeom of a frame for one horizon source.

    Args:
        geom: Geometry of the frames (GeomSet).
        image_id: Frame identifier, e.g. "T_A_r1a_f00642".
        source: "label" or "r1".
        width: Image width in pixels.

    Returns:
        ShiftGeom.
    """
    O, n = (np.asarray(a, float) for a in geom.horizon(image_id, source))
    n = n / np.linalg.norm(n)
    xv, yv, ok = geom.vp(image_id)
    flags = [] if ok else ["vp_failed"]
    V = _point_on_line(O, n, xv if ok else width / 2.0)
    rows = tuple(geom.row_angles(image_id)) if ok else ()
    if len(rows) < 2:
        flags.append("no_row_check")
    tilt = 0.0
    if hasattr(geom, "pitch_deg"):
        tilt = float(geom.pitch_deg(image_id, source))
    else:
        flags.append("no_tilt")
    return ShiftGeom(
        tuple(O),
        tuple(n),
        tuple(V),
        (float(xv), float(yv)) if ok else tuple(V),
        rows,
        tuple(flags),
        tilt,
    )


def _su(rng, n=1):
    """Random direction (sign) and size (0.5 to 1.5) of one placebo draw."""
    U = rng.random(2)
    return np.full(n, 1.0 if U[0] < 0.5 else -1.0), np.full(n, 0.5 + U[1])


def placebo_shift(boxes, order_rank, image_geom, pbar_h, f, c, rng):
    """One placebo draw for the boxes of one image.

    One random sign and size move every box along its ray from the shift origin
    by about one local in-row spacing.

    Args:
        boxes: Boxes (n, 4) as x1, y1, x2, y2 in native pixels.
        order_rank: Rank of each box in the processing order.
        image_geom: ShiftGeom of the frame.
        pbar_h: In-row plant spacing of the field divided by the camera height
            (p̄/h).
        f: Native focal length in pixels.
        c: Scale of the shift for the variant.
        rng: numpy Generator.

    Returns:
        (shifted boxes, kept, reason): 0 kept, 1 above the horizon, 2 off the
        rows, 3 crossed the horizon.
    """
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    n = len(boxes)
    s, u = _su(rng, n)
    bc = bottom_centre(boxes)
    O, nrm, V = (
        np.asarray(a, float)
        for a in (image_geom.origin, image_geom.normal, image_geom.vp)
    )
    d_h = (bc - O) @ nrm
    reason = np.where(d_h > 0, 0, 1).astype(np.int8)
    if len(image_geom.rows) >= 2:
        k, _ = row_assign(bc, image_geom.row_vp, image_geom.rows)
        reason[(reason == 0) & (k < 0)] = 2
    pos = d_h > 0
    t = np.ones(n)
    # Shift along the ray from the shift origin by about one local in-row
    # spacing: s·u·c·(p̄/h) scaled to the image by the distance of the box below
    # the horizon.
    cos2 = math.cos(math.radians(image_geom.tilt_deg)) ** 2
    t[pos] = (
        d_h[pos] + s[pos] * u[pos] * c * pbar_h * cos2 * d_h[pos] ** 2 / f
    ) / d_h[pos]
    reason[(reason == 0) & (t <= 0)] = 3
    keep = reason == 0
    shift = np.where(keep[:, None], V + t[:, None] * (bc - V) - bc, 0.0)
    return (
        boxes
        + np.column_stack([shift[:, 0], shift[:, 1], shift[:, 0], shift[:, 1]]),
        keep,
        reason,
    )


def placebo_mc(
    conf,
    boxes,
    plants,
    image_geom,
    pbar_h,
    f,
    variant,
    image_id,
    R=PLACEBO_R,
    matcher=None,
    return_excluded=False,
):
    """Matched confidences of the plants under R placebo draws of one image.

    Args:
        conf: Detection confidences (n,).
        boxes: Boxes (n, 4) as x1, y1, x2, y2 in native pixels.
        plants: Plant boxes (k, 4).
        image_geom: ShiftGeom of the frame.
        pbar_h: In-row plant spacing of the field divided by the camera height
            (p̄/h).
        f: Native focal length in pixels.
        variant: Placebo variant, a key of PLACEBO_VARIANTS (e.g. "label1").
        image_id: Frame identifier, e.g. "T_A_r1a_f00642".
        R: Number of placebo draws per frame.
        matcher: Callable (conf, boxes) -> plant index per detection (default
            greedy IoU 0.3).
        return_excluded: Also return the excluded share per draw.

    Returns:
        Array (R, k) of matched confidences (NaN if unmatched), and the
        exclusions if requested.
    """
    conf = np.asarray(conf, float)
    plants = np.asarray(plants, float).reshape(-1, 4)
    if matcher is None:

        def matcher(cf, bx):
            return greedy_match(cf, bx, plants, IOU_PRIMARY)

    rank = np.empty(len(conf), int)
    rank[processing_order(conf)] = np.arange(len(conf))
    c = PLACEBO_VARIANTS[variant][1]
    mc = np.full((R, len(plants)), np.nan)
    excl = np.zeros((R, 3), np.int32)
    for r in range(R):
        rng = np.random.default_rng(
            derive_seed("placebo", variant, image_id, r)
        )
        sb, keep, reason = placebo_shift(
            np.asarray(boxes, float).reshape(-1, 4),
            rank,
            image_geom,
            pbar_h,
            f,
            c,
            rng,
        )
        excl[r] = [int((reason == code).sum()) for code in (1, 2, 3)]
        idx = np.flatnonzero(keep)
        if len(idx) and len(plants):
            mc[r] = matched_conf(
                matcher(conf[idx], sb[idx]), conf[idx], len(plants)
            )
    return (mc, excl) if return_excluded else mc


def pbar_pairs(records, geom, strips):
    """In-row spacings of the plants, in camera heights.

    Per frame and row line, A's non-border marks sorted by distance; the ground
    distance between neighbours when both are nearer than 3 camera heights.

    Args:
        records: Label records by image_id (labels.ImageLabels).
        geom: Geometry of the frames (GeomSet).
        strips: Number of strips of the far-band edge (16).

    Returns:
        Array of spacings.
    """
    out = []
    for rec in records:
        v = _record_view(rec, strips)
        keep = ~v.border
        base = v.base[keep]
        if len(base) < 2:
            continue
        X, Z, valid = (np.asarray(a) for a in geom.to_ground(v.image_id, base))
        xv, yv, ok = geom.vp(v.image_id)
        k, _ = row_assign(
            base, (xv, yv), geom.row_angles(v.image_id) if ok else []
        )
        for row in np.unique(k[(k >= 0) & valid]):
            sel = np.flatnonzero((k == row) & valid)
            sel = sel[np.argsort(Z[sel], kind="stable")]
            for a, b in zip(sel[:-1], sel[1:]):
                if Z[a] < 3.0 and Z[b] < 3.0:
                    out.append(float(np.hypot(X[b] - X[a], Z[b] - Z[a])))
    return np.asarray(out, float)


def pbar_over_h(
    unit_records, geom, strips=16, campaign_records=None, min_pairs=10
):
    """In-row plant spacing of a field over the camera height (p̄/h).

    Median of the field's spacings; with fewer than min_pairs, the median over
    the campaign.

    Args:
        unit_records: Records of the field's frames.
        geom: Geometry of the frames (GeomSet).
        strips: Number of strips of the far-band edge (16).
        campaign_records: Records of the campaign.
        min_pairs: Minimum number of spacings.

    Returns:
        (p̄/h, number of spacings of the field, whether the campaign fallback
        was used).

    Raises:
        ValueError: If no spacing can be measured.
    """
    pairs = pbar_pairs(unit_records, geom, strips)
    if len(pairs) >= min_pairs:
        return float(np.median(pairs)), len(pairs), False
    if campaign_records is None:
        raise ValueError(
            f"only {len(pairs)} spacing pairs and no campaign records for the"
            " fallback"
        )
    pooled = pbar_pairs(campaign_records, geom, strips)
    if len(pooled) == 0:
        raise ValueError("no in-row spacing pair in the campaign")
    return float(np.median(pooled)), len(pairs), True


def _test_marks(test_rec, strips):
    """Non-border marks of a test record."""
    v = _record_view(test_rec, strips)
    idx = np.flatnonzero(~v.border)
    return v, idx, v.box[idx]


def label_gate(ref_plants, test_rec, geom, strips):
    """Ground-plane gate of the gap-gated matcher for label sets.

    Args:
        ref_plants: Plant-table rows (role gt) of the reference record.
        test_rec: Test label record.
        geom: Geometry of the frames (GeomSet).
        strips: Number of strips of the far-band edge (16).

    Returns:
        bool array (k_ref, n_test).
    """
    v, _, tb = _test_marks(test_rec, strips)
    rx, rz, rvalid = (
        np.asarray(a)
        for a in geom.to_ground(
            v.image_id, ref_plants[["bc_x", "bc_y"]].to_numpy(float)
        )
    )
    tx, tz, tvalid = (
        np.asarray(a) for a in geom.to_ground(v.image_id, bottom_centre(tb))
    )
    ref_pts = np.where(rvalid[:, None], np.column_stack([rx, rz]), np.nan)
    return gap_gate(
        np.column_stack([tx, tz]),
        tvalid,
        ref_pts,
        ref_plants["gap_ground_h"].to_numpy(float),
    ).T


def label_outcomes(ref_plants, test_rec, strips, gate=None):
    """Outcome of each reference plant against a test label set.

    Hungarian matching at IoU >= 0.3 against the test record's non-border marks;
    a plant whose base lies in a test skip box counts as missed.

    Args:
        ref_plants: Plant-table rows (role gt) of the reference record.
        test_rec: Test label record.
        strips: Number of strips of the far-band edge (16).
        gate: Optional gate (label_gate).

    Returns:
        DataFrame with plant_id and outcome.
    """
    v, test_idx, tb = _test_marks(test_rec, strips)
    k = len(ref_plants)
    outcome = np.full(k, "miss", dtype=object)
    matched, iou = np.full(k, -1, int), np.full(k, np.nan)
    for i, j, val in hungarian_match(
        iou_matrix(plant_boxes(ref_plants), tb), IOU_PRIMARY, gate
    ):
        outcome[i], matched[i], iou[i] = "hit", test_idx[j], val
    base = ref_plants[["base_x", "base_y"]].to_numpy(float)
    in_bq = (
        np.array([boxmatch.in_boxes(b, v.bo_qua) for b in base], bool)
        if k
        else np.zeros(0, bool)
    )
    outcome[(outcome == "miss") & in_bq] = "bo_qua"
    return pd.DataFrame(
        {
            "plant_id": ref_plants["plant_id"].to_numpy(),
            "outcome": outcome,
            "test_idx": matched,
            "iou": iou,
        }
    )


def label_near_miss(ref_plants, test_rec, strips, outcomes):
    """Missed reference plants with an unmatched test mark near the base.

    Args:
        ref_plants: Plant-table rows (role gt) of the reference record.
        test_rec: Test label record.
        strips: Number of strips of the far-band edge (16).
        outcomes: Result of label_outcomes.

    Returns:
        bool array.
    """
    _, test_idx, tb = _test_marks(test_rec, strips)
    free = ~np.isin(test_idx, outcomes["test_idx"].to_numpy())
    if not free.any() or len(ref_plants) == 0:
        return np.zeros(len(ref_plants), bool)
    bd = bottom_centre(tb[free])
    bg = ref_plants[["bc_x", "bc_y"]].to_numpy(float)
    D = np.hypot(
        bg[:, None, 0] - bd[None, :, 0], bg[:, None, 1] - bd[None, :, 1]
    )
    near = (D <= BASE_RADIUS * ref_plants["h_px"].to_numpy(float)[:, None]).any(
        axis=1
    )
    return near & (outcomes["outcome"].to_numpy() != "hit")


def label_placebo_hits(
    ref_boxes,
    test_boxes,
    image_geom,
    pbar_h,
    f,
    variant,
    image_id,
    R=PLACEBO_R,
    gate_fn=None,
):
    """Placebo hits of the reference plants against a shifted test label set.

    Args:
        ref_boxes: Reference boxes (k, 4).
        test_boxes: Test boxes (n, 4).
        image_geom: ShiftGeom of the frame.
        pbar_h: In-row plant spacing of the field divided by the camera height
            (p̄/h).
        f: Native focal length in pixels.
        variant: Placebo variant, a key of PLACEBO_VARIANTS (e.g. "label1").
        image_id: Frame identifier, e.g. "T_A_r1a_f00642".
        R: Number of placebo draws per frame.
        gate_fn: Optional callable for the gap gate.

    Returns:
        bool array (R, k).
    """
    ref_boxes = np.asarray(ref_boxes, float).reshape(-1, 4)
    test_boxes = np.asarray(test_boxes, float).reshape(-1, 4)
    hits = np.zeros((R, len(ref_boxes)), bool)
    c = PLACEBO_VARIANTS[variant][1]
    for r in range(R):
        rng = np.random.default_rng(
            derive_seed("placebo", variant, image_id, r)
        )
        sb, keep, _ = placebo_shift(
            test_boxes,
            np.arange(len(test_boxes)),
            image_geom,
            pbar_h,
            f,
            c,
            rng,
        )
        sb = sb[keep]
        gate = None if gate_fn is None else np.asarray(gate_fn(sb), bool)
        for i, _, _ in hungarian_match(
            iou_matrix(ref_boxes, sb), IOU_PRIMARY, gate
        ):
            hits[r, i] = True
    return hits


@dataclass
class ScoreCache:
    """Outcomes of one cell.

    Attributes:
        key: Cell key.
        arrays: Per-detection and per-plant arrays.
        meta: Settings of the scoring.
        plants: Plant-table rows of the cell's frames.
    """

    key: dict
    arrays: dict
    meta: dict
    plants: pd.DataFrame = field(default=None, repr=False)


def _frame_score(iid, boxes, conf, plants_f, geom, mask, frow, cfg):
    """Every matcher and placebo draw of one frame."""
    gt = plants_f[plants_f["role"] == "gt"]
    gtb, ign = plant_boxes(gt), plant_boxes(plants_f[plants_f["role"] != "gt"])
    k = len(gt)
    order = processing_order(conf)
    boxes, conf = boxes[order], conf[order]
    centre_in, neutral = neutral_flags(boxes, ign, mask)
    gx, gz, gvalid = (
        np.asarray(a) for a in geom.to_ground(iid, bottom_centre(gtb))
    )
    gt_pts = np.where(gvalid[:, None], np.column_stack([gx, gz]), np.nan)
    gaps = gt["gap_ground_h"].to_numpy(float)

    def gate_of(bx):
        dx, dz, dvalid = (
            np.asarray(a) for a in geom.to_ground(iid, bottom_centre(bx))
        )
        return gap_gate(np.column_stack([dx, dz]), dvalid, gt_pts, gaps)

    def gap_matcher(cf, bx):
        return greedy_match(cf, bx, gtb, IOU_PRIMARY, gate_of(bx))

    m30 = greedy_match(conf, boxes, gtb, IOU_PRIMARY)
    m50 = greedy_match(conf, boxes, gtb, IOU_SENSITIVITY)
    mgap = (
        gap_matcher(conf, boxes)
        if len(conf) and k
        else np.full(len(conf), -1, int)
    )
    mbase = base_point_match(conf, boxes, gtb)
    res = dict(
        det_conf=conf,
        det_box=boxes,
        det_centre_in_mask=centre_in,
        det_plant_iou30=m30,
        det_status_iou30=statuses(m30, neutral),
        det_status_iou50=statuses(m50, neutral),
        det_status_gap=statuses(mgap, neutral),
        mc_iou30=matched_conf(m30, conf, k),
        mc_iou50=matched_conf(m50, conf, k),
        mc_gap=matched_conf(mgap, conf, k),
        mc_base=matched_conf(mbase, conf, k),
    )
    f, width, R = (
        float(frow["f_px"]),
        float(frow["width"]),
        cfg.get("R", PLACEBO_R),
    )
    sgeom = {
        src: shift_geom(geom, iid, src, width)
        for src in {PLACEBO_VARIANTS[v][0] for v in cfg["variants"]}
    }
    runs = [(v, "iou30", None) for v in cfg["variants"]] + [
        ("label1", "iou50", None)
    ]
    if cfg.get("gap_placebo", True):
        runs.append(("label1", "gap", gap_matcher))
    for v, name, matcher in runs:
        if matcher is None:
            thr = IOU_PRIMARY if name == "iou30" else IOU_SENSITIVITY

            def matcher(cf, bx, thr=thr):
                return greedy_match(cf, bx, gtb, thr)

        mc, excl = placebo_mc(
            conf,
            boxes,
            gtb,
            sgeom[PLACEBO_VARIANTS[v][0]],
            cfg["pbar_h"],
            f,
            v,
            iid,
            R,
            matcher,
            return_excluded=True,
        )
        res[f"mc_pl_{v}_{name}"] = mc
        if name == "iou30":
            res[f"pl_excluded_{v}"] = excl
    res["shift_flags"] = sorted({fl for g in sgeom.values() for fl in g.flags})
    return res


def score_cell(cell_key, preds, gt_records, geom, masks, cfg):
    """Score one cell.

    Every matcher once on all detections (confidence >= 0.001; thresholds come
    later), the neutral statuses, the base-point matcher and the placebo draws.

    Args:
        cell_key: Cell key: campaign, unit, arm, seed, input, merge, variant.
        preds: {image_id: (boxes (n, 4), scores (n,))} for every test frame of
            the field.
        gt_records: GT records by image_id.
        geom: Geometry of the frames (GeomSet).
        masks: Scoring masks by image_id, or None to build them.
        cfg: Settings: frame_rows, floor_t, strips, tertile_edges, gtset,
            unit_frames, pbar_h, pbar_fallback, R, gap_placebo.

    Returns:
        ScoreCache.

    Raises:
        ValueError: For missing predictions, records or masks, or an invalid
            p̄/h.
    """
    cfg = dict(cfg)
    cfg.setdefault("variants", tuple(PLACEBO_VARIANTS))
    if "label1" not in cfg["variants"]:
        raise ValueError(
            "the placebo variant label1 (primary bound) is required"
        )
    pbar = float(cfg["pbar_h"])
    if not (math.isfinite(pbar) and pbar > 0):
        raise ValueError(f"p̄/h must be finite and > 0, not {cfg['pbar_h']!r}")
    excluded = set(cfg.get("exclude_frames", ()))
    frames = _scored_frames(preds, gt_records, cfg, excluded)
    floor_t = cfg.get("floor_t", FLOOR_T_PRIMARY)
    masks = _cell_masks(masks, gt_records, frames, floor_t)
    per_plants, per_frame, n_rounded = [], [], 0
    for iid in frames:
        frow = cfg["frame_rows"][iid]
        floor = floor_mrad_for(frow["campaign"], frow["f_px"], floor_t)
        pt = plant_table(
            gt_records[iid],
            frow,
            geom,
            floor,
            cfg["strips"],
            cfg.get("tertile_edges"),
            cfg.get("gtset", "A"),
        )
        boxes, conf = preds[iid]
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        conf64 = np.asarray(conf, float).ravel()
        # Scores are rounded once to float32, the stored precision, so that
        # thresholds taken from the same cell compare exactly.
        conf = conf64.astype(np.float32).astype(float)
        n_rounded += int(np.sum(conf != conf64))
        per_plants.append(pt)
        per_frame.append(
            (
                iid,
                _frame_score(iid, boxes, conf, pt, geom, masks[iid], frow, cfg),
            )
        )
    plants = (
        pd.concat(per_plants, ignore_index=True)
        if per_plants
        else pd.DataFrame({c: [] for c in PLANT_COLUMNS})
    )
    gt = plants[plants["role"] == "gt"].reset_index(drop=True)
    arrays = _assemble(per_frame, gt, cfg)
    arrays["n_frames"] = np.int64(len(frames))
    arrays["frames"] = np.array(frames, dtype=str)
    meta = dict(
        gtset=cfg.get("gtset", "A"),
        floor_t=floor_t,
        mask_sha256={
            iid: masks[iid].sha256
            for iid in frames
            if hasattr(masks[iid], "sha256")
        },
        strips=cfg["strips"],
        fp_rule="neutral (strict = N counted as F)",
        pbar_h=cfg["pbar_h"],
        pbar_fallback=bool(cfg.get("pbar_fallback", False)),
        R=int(cfg.get("R", PLACEBO_R)),
        variants=list(cfg["variants"]),
        excluded_frames=sorted(excluded & set(preds)),
        conf_rounded_to_float32=n_rounded,
        shift_flags={
            iid: r["shift_flags"] for iid, r in per_frame if r["shift_flags"]
        },
    )
    return ScoreCache(
        key=dict(cell_key), arrays=arrays, meta=meta, plants=plants
    )


def _scored_frames(preds, gt_records, cfg, excluded):
    """Frames a cell scores.

    Every test frame needs predictions, a record and a frames.csv row.
    """
    missing = set(cfg.get("unit_frames", ())) - set(preds)
    if missing:
        raise ValueError(f"no predictions for test frames {sorted(missing)}")
    frames = sorted(set(preds) - excluded)
    lacking = [
        iid
        for iid in frames
        if iid not in gt_records or iid not in cfg["frame_rows"]
    ]
    if lacking:
        raise ValueError(
            f"no GT record or frames.csv row for scored frames {lacking}"
        )
    return frames


def _cell_masks(masks, gt_records, frames, floor_t):
    """Scoring masks of a cell at its floor."""
    if masks is None:
        return scoring_masks({iid: gt_records[iid] for iid in frames}, floor_t)
    for iid in frames:
        if iid not in masks:
            raise ValueError(f"{iid}: no scoring mask")
        tag = getattr(masks[iid], "floor_t", None)
        if tag is not None and float(tag) != float(floor_t):
            raise ValueError(
                f"{iid}: mask built at floor {tag} for a cell at floor"
                f" {floor_t}"
            )
    return masks


def _assemble(per_frame, gt, cfg):
    """Concatenate the per-frame arrays of a cell."""
    R = int(cfg.get("R", PLACEBO_R))
    P = len(gt)
    offs = {
        iid: np.flatnonzero(gt["image_id"].to_numpy() == iid)
        for iid, _ in per_frame
    }
    a = dict(plant_id=gt["plant_id"].to_numpy(dtype=str))
    for name in ("mc_iou30", "mc_iou50", "mc_gap", "mc_base"):
        v = np.full(P, np.nan)
        for iid, r in per_frame:
            v[offs[iid]] = r[name]
        a[name] = v.astype(np.float32)
    pl_names = (
        [k for k in per_frame[0][1] if k.startswith("mc_pl_")]
        if per_frame
        else [f"mc_pl_{v}_iou30" for v in cfg["variants"]]
        + ["mc_pl_label1_iou50"]
        + (["mc_pl_label1_gap"] if cfg.get("gap_placebo", True) else [])
    )
    for name in pl_names:
        v = np.full((R, P), np.nan)
        for iid, r in per_frame:
            v[:, offs[iid]] = r[name]
        a[name] = v.astype(np.float32)
    for vname in cfg["variants"]:
        e = np.zeros((R, 3), np.int32)
        for _, r in per_frame:
            e += r[f"pl_excluded_{vname}"]
        a["pl_excluded" if vname == "label1" else f"pl_excluded_{vname}"] = e
    cat = lambda key, dt, shape=(0,): (
        np.concatenate([np.asarray(r[key], dt) for _, r in per_frame])
        if per_frame
        else np.zeros(shape, dt)
    )
    a["det_image"] = np.array(
        [iid for iid, r in per_frame for _ in range(len(r["det_conf"]))],
        dtype=str,
    )
    a["det_conf"] = cat("det_conf", np.float32)
    a["det_box"] = cat("det_box", float, (0, 4)).reshape(-1, 4)
    for name in ("det_status_iou30", "det_status_iou50", "det_status_gap"):
        a[name] = cat(name, np.uint8)
    a["det_plant_iou30"] = (
        np.concatenate(
            [
                _plant_rows(r["det_plant_iou30"], offs[iid])
                for iid, r in per_frame
            ]
        )
        if per_frame
        else np.zeros(0, np.int32)
    )
    a["det_centre_in_mask"] = cat("det_centre_in_mask", bool)
    return a


def _plant_rows(match, rows):
    """Plant index per detection mapped to rows of the cell's plant arrays."""
    match = np.asarray(match, int)
    out = np.full(len(match), -1, np.int32)
    hit = match >= 0
    out[hit] = rows[match[hit]]
    return out


def fp_confidences(cache, rule="neutral", matcher="iou30"):
    """Confidences of a cell's false positives, descending.

    Args:
        cache: One scored cell (match.ScoreCache).
        rule: False-positive rule: "neutral" or "strict".
        matcher: Matcher: "iou30" (IoU >= 0.3), "iou50" (IoU >= 0.5) or "gap"
            (IoU >= 0.3 with the ground-plane gap gate).

    Returns:
        Array.
    """
    st = cache.arrays[f"det_status_{matcher}"]
    sel = st == F if rule == "neutral" else st != H
    return np.sort(cache.arrays["det_conf"][sel].astype(float))[::-1]


def geom_set(path=FRAMES_GEOM, rows_path=FRAMES_ROWS):
    """Geometry of every frame from the released geometry files.

    Args:
        path: Path of frames_geom.csv.
        rows_path: Path of frames_rows.json.

    Returns:
        GeomSet.
    """
    return GeomSet(load_image_geoms(path, rows_path), geom_h_m)
