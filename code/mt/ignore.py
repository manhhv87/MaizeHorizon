"""Ignore masks on the 1x input grid.

M0 of a frame is the union of A's far band, skip boxes, border marks, marks
below the GT floor and marks whose base lies in A's own skip boxes, dilated by 8
input px (a 17 x 17 square). M0 is the ignore mask at scoring. The training mask
of an ignore arm adds the masked plants' boxes and, for D_Z, the far region.
Masks reach the trainer as class-1 boxes (boxes_from_mask).
"""

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from mt import labels

GRID = {"T": (1920, 1080, 4.0), "W": (960, 540, 2.0)}
DILATE_R = 8
STRIP = 8


@dataclass(frozen=True)
class ArmPrimitives:
    """Training-only ignore primitives of an arm, in native pixels.

    Attributes:
        boxes: Derived boxes of the masked plants.
        far: For D_Z, the far half-space as (a, FrameGeom), far where r·a > 0;
            otherwise None.
    """

    boxes: tuple = ()
    far: tuple | None = None


@dataclass(frozen=True, eq=False)
class Mask:
    """A rasterised ignore mask on the 1x grid.

    Attributes:
        array: bool array (H, W) of the 1x grid.
        campaign: "T" or "W".
    """

    array: np.ndarray
    campaign: str

    def contains(self, x, y) -> np.ndarray:
        """Whether native points lie in the mask.

        Args:
            x: x coordinates (native pixels).
            y: y coordinates (native pixels).

        Returns:
            bool array.
        """
        return point_in_mask(
            self.array,
            np.stack([np.asarray(x, float), np.asarray(y, float)], -1).reshape(
                -1, 2
            ),
            self.campaign,
        )

    @property
    def sha256(self) -> str:
        """SHA-256 of the mask (mask_sha256)."""
        return mask_sha256(self.array)


def campaign_of(native_size) -> str:
    """Campaign of a record from its native size.

    Args:
        native_size: (W, H) of the native frame.

    Returns:
        "T" for 7680 x 4320, "W" for 1920 x 1080.

    Raises:
        ValueError: For any other size.
    """
    for c, (w, h, s) in GRID.items():
        if tuple(float(v) for v in native_size) == (w * s, h * s):
            return c
    raise ValueError(f"no mask grid for native size {native_size}")


def _index_range(lo, hi, s, n):
    """Grid indices whose cell centres lie in [lo, hi)."""
    lo, hi = max(lo, 0.0), min(hi, n * s)
    if lo > hi:
        return 0, 0
    a, b = math.ceil(lo / s - 0.5), math.ceil(hi / s - 0.5)
    if a >= b:
        a = min(math.floor(0.5 * (lo + hi) / s), n - 1)
        b = a + 1
    return a, b


def raster_boxes(boxes_native, campaign: str) -> np.ndarray:
    """Raster of native boxes on the campaign's 1x grid.

    A cell is in a box when its centre is.

    Args:
        boxes_native: Boxes [x1, y1, x2, y2] in native pixels.
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).

    Returns:
        bool array (H, W).

    Raises:
        ValueError: For a malformed box.
    """
    W, H, s = GRID[campaign]
    m = np.zeros((H, W), bool)
    for x1, y1, x2, y2 in boxes_native:
        if not (x2 >= x1 and y2 >= y1):
            raise ValueError(f"invalid box {(x1, y1, x2, y2)}")
        i0, i1 = _index_range(x1, x2, s, W)
        j0, j1 = _index_range(y1, y2, s, H)
        m[j0:j1, i0:i1] = True
    return m


def raster_band(edge_rows, strips: int, campaign: str) -> np.ndarray:
    """Raster of the far band: cells whose centre lies above the band edge.

    The edge is interpolated linearly between the strip centres and constant
    beyond the outer ones.

    Args:
        edge_rows: Edge rows at the strip centres (native pixels).
        strips: Number of strips of the far-band edge (16).
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).

    Returns:
        bool array (H, W).

    Raises:
        ValueError: If the number of edge rows is not the strip count.
    """
    W, H, s = GRID[campaign]
    if len(edge_rows) != strips:
        raise ValueError(f"{len(edge_rows)} edge rows for {strips} strips")
    xs = (np.arange(strips) + 0.5) * (W * s) / strips
    B = np.interp((np.arange(W) + 0.5) * s, xs, np.asarray(edge_rows, float))
    return ((np.arange(H) + 0.5) * s)[:, None] < B[None, :]


def raster_far(params, g, campaign: str) -> np.ndarray:
    """Raster of the D_Z far region: cells whose centre ray r satisfies r·a > 0.

    Args:
        params: The vector a of the far half-space (geom.far_mask_params).
        g: Frame geometry (geom.FrameGeom).
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).

    Returns:
        bool array (H, W).
    """
    W, H, s = GRID[campaign]
    a = np.asarray(params, float)
    u = (np.arange(W) + 0.5) * s
    v = (np.arange(H) + 0.5) * s
    return (u[None, :] - g.cx) * a[0] + (v[:, None] - g.cy) * a[1] + g.f * a[
        2
    ] > 0


def _dilate_axis(m, r, axis):
    """Binary dilation along one axis by a window of 2r + 1 cells.

    Exact window sums.
    """
    a = np.moveaxis(m, axis, -1).astype(np.int64)
    n = a.shape[-1]
    c = np.zeros(a.shape[:-1] + (n + 1,), np.int64)
    np.cumsum(a, axis=-1, out=c[..., 1:])
    k = np.arange(n)
    out = c[..., np.minimum(k + r + 1, n)] - c[..., np.maximum(k - r, 0)] > 0
    return np.moveaxis(out, -1, axis)


def dilate8(mask) -> np.ndarray:
    """Binary dilation with a 17 x 17 square, clipped at the image border.

    Args:
        mask: bool array.

    Returns:
        Dilated bool array.
    """
    m = np.asarray(mask, bool)
    return _dilate_axis(_dilate_axis(m, DILATE_R, 1), DILATE_R, 0)


def _check_size(prim_native_size, campaign):
    """Check that a record's native size is the campaign's."""
    W, H, s = GRID[campaign]
    if tuple(float(v) for v in prim_native_size) != (W * s, H * s):
        raise ValueError(
            f"native size {prim_native_size} is not the {campaign} native size"
        )


def base_mask(primitives: labels.Primitives, campaign: str) -> np.ndarray:
    """M0 of one record: its ignore primitives rasterised and dilated.

    Args:
        primitives: Ignore primitives (labels.Primitives).
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).

    Returns:
        bool array (H, W).
    """
    _check_size(primitives.native_size, campaign)
    raw = raster_boxes(
        primitives.bo_qua
        + primitives.border
        + primitives.subfloor
        + primitives.in_boqua,
        campaign,
    )
    if primitives.band_edge is not None:
        raw |= raster_band(primitives.band_edge, primitives.strips, campaign)
    return dilate8(raw)


def m0(il: labels.ImageLabels, floor_mrad: float | None = None) -> np.ndarray:
    """M0 of a record.

    Args:
        il: Labels of one image (labels.ImageLabels).
        floor_mrad: GT floor in mrad; None for the record's own floor
            (labels.floor_mrad).

    Returns:
        bool array (H, W).
    """
    campaign = campaign_of(il.native_size)
    floor = (
        labels.floor_mrad(campaign, il.f_px)
        if floor_mrad is None
        else floor_mrad
    )
    return base_mask(labels.ignore_primitives(il, floor), campaign)


def arm_mask(
    M0: np.ndarray, arm_primitives: ArmPrimitives, campaign: str
) -> np.ndarray:
    """Training mask of an ignore arm.

    M0 united with the dilated arm primitives.

    Args:
        M0: M0 of the frame (not modified).
        arm_primitives: Primitives of the arm (ArmPrimitives).
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).

    Returns:
        bool array (H, W).
    """
    raw = raster_boxes(arm_primitives.boxes, campaign)
    if arm_primitives.far is not None:
        a, g = arm_primitives.far
        raw |= raster_far(a, g, campaign)
    return np.asarray(M0, bool) | dilate8(raw)


def _bit_runs(code):
    """Runs (start, end) of set bits in one packed row."""
    runs, k = [], 0
    while code >> k:
        if (code >> k) & 1:
            a = k
            while (code >> k) & 1:
                k += 1
            runs.append((a, k))
        else:
            k += 1
    return tuple(runs)


def boxes_from_mask(mask, strip: int = STRIP) -> np.ndarray:
    """Exact tiling of a mask into rectangles.

    The class-1 boxes of the training labels. Column strips of `strip` cells;
    inside a strip, consecutive rows with identical runs are merged into one
    rectangle.

    Args:
        mask: bool array (H, W).
        strip: Strip width in grid cells.

    Returns:
        int array (n, 4) of boxes x1, y1, x2, y2 in grid cells, sorted.
    """
    m = np.asarray(mask, bool)
    H, W = m.shape
    weights = np.left_shift(np.int64(1), np.arange(strip, dtype=np.int64))
    runs_of, out = {}, []
    for x0 in range(0, W, strip):
        w = min(strip, W - x0)
        code = np.concatenate(
            [[0], m[:, x0 : x0 + w].astype(np.int64) @ weights[:w], [0]]
        )
        starts = np.nonzero(code[1:] != code[:-1])[0]
        for j0, j1 in zip(starts[:-1], starts[1:]):
            c = int(code[j0 + 1])
            if c:
                if c not in runs_of:
                    runs_of[c] = _bit_runs(c)
                out.extend(
                    (x0 + a, int(j0), x0 + b, int(j1)) for a, b in runs_of[c]
                )
    arr = np.array(out, dtype=np.int64).reshape(-1, 4)
    return arr[np.lexsort((arr[:, 3], arr[:, 2], arr[:, 1], arr[:, 0]))]


def point_in_mask(mask, xy_native, campaign: str) -> np.ndarray:
    """Whether native points lie in a mask (the cell under each point).

    Args:
        mask: bool array (H, W) of the 1x grid.
        xy_native: Points (n, 2) in native pixels.
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).

    Returns:
        bool array (n,).

    Raises:
        ValueError: For a non-finite point.
    """
    W, H, s = GRID[campaign]
    m = np.asarray(mask, bool)
    if m.shape != (H, W):
        raise ValueError(
            f"mask shape {m.shape} is not the {campaign} grid {(H, W)}"
        )
    p = np.asarray(xy_native, float).reshape(-1, 2)
    if not np.all(np.isfinite(p)):
        raise ValueError("non-finite point")
    i = np.clip(np.floor(p[:, 0] / s), 0, W - 1).astype(np.int64)
    j = np.clip(np.floor(p[:, 1] / s), 0, H - 1).astype(np.int64)
    return m[j, i]


def mask_sha256(mask) -> str:
    """SHA-256 of a mask: packed bits followed by the shape.

    Args:
        mask: bool array.

    Returns:
        Hexadecimal digest.
    """
    m = np.asarray(mask, bool)
    return hashlib.sha256(
        np.packbits(m, axis=None).tobytes()
        + np.asarray(m.shape, "<i8").tobytes()
    ).hexdigest()


def scoring_mask(
    records, campaign: str, floor_mrad: float | None = None
) -> Mask:
    """Scoring mask of one label record, or the union of several, at a floor.

    Args:
        records: One labels.ImageLabels or a list of them.
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        floor_mrad: GT floor in mrad; None for each record's own floor.

    Returns:
        Mask.

    Raises:
        ValueError: Without records.
    """
    recs = (
        [records] if isinstance(records, labels.ImageLabels) else list(records)
    )
    if not recs:
        raise ValueError("scoring_mask needs at least one record")
    arr = np.zeros(GRID[campaign][1::-1], bool)
    for il in recs:
        if campaign_of(il.native_size) != campaign:
            raise ValueError(f"{il.image_id} is not a {campaign} record")
        arr |= m0(il, floor_mrad)
    return Mask(arr, campaign)
