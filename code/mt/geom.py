"""Camera geometry of each frame.

The geometry is read from config/frames_geom.csv and config/frames_rows.json.

A frame's geometry is the ground plane in camera coordinates (unit normal n),
from the vanishing point of the crop rows fitted to A's labelled plant bases,
with the roll of the crop-row detector (r1); when that vanishing point is not
valid, the detector's geometry is used. Image points map to flat-ground
distances in camera heights: Z forward and X lateral.
"""

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mt.paths import FRAMES_GEOM, FRAMES_ROWS

H_M = {"T": 0.85, "W": 0.45}
ROWS_FORMAT = "mt.geom frames_rows v1"


class GeometryError(Exception):
    """The geometry of a frame is missing or the geometry files disagree."""


@dataclass(frozen=True)
class FrameGeom:
    """Geometry of one frame in native pixels.

    Attributes:
        image_id: Frame identifier.
        campaign: "T" or "W".
        W: Image width.
        H: Image height.
        f: Focal length.
        cx: Principal point x (image centre).
        cy: Principal point y (image centre).
        n: Unit ground normal in camera coordinates.
        yh: Horizon row at x = cx.
        tilt_deg: Depression of the optical axis in degrees.
        roll_deg: Roll in degrees.
        h_m: Camera height in metres.
        source: "label" (vanishing point of the labelled rows) or "r1" (crop-row
            detector).
        flags: Flags of the geometry.
    """

    image_id: str
    campaign: str
    W: float
    H: float
    f: float
    cx: float
    cy: float
    n: tuple
    yh: float
    tilt_deg: float
    roll_deg: float
    h_m: float
    source: str
    flags: tuple = ()


@dataclass(frozen=True)
class RowLine:
    """A crop-row line fitted to a cluster of plant bases.

    Attributes:
        centroid: Centroid of the bases.
        direction: Unit direction (pointing down the image).
        members: Indices of its bases.
    """

    centroid: tuple
    direction: tuple
    members: tuple

    @property
    def angle(self) -> float:
        """Image-plane angle of the row about the vanishing point.

        Returns:
            Angle in radians.
        """
        return math.atan2(self.direction[0], self.direction[1])


@dataclass(frozen=True)
class VPResult:
    """Vanishing point of the labelled crop rows.

    Attributes:
        u: x of the vanishing point.
        v: y of the vanishing point.
        lines: Row lines of the final fit, left to right.
        n_fits: Number of fits.
        converged: Whether the last fit moved the point by less than 1 px.
    """

    u: float
    v: float
    lines: tuple
    n_fits: int
    converged: bool

    @property
    def n_lines(self) -> int:
        """Number of row lines of the final fit.

        Returns:
            Count.
        """
        return len(self.lines)


def frame_geom_from_normal(
    image_id, campaign, W, H, f, n, source, flags=()
) -> FrameGeom:
    """FrameGeom of an upright camera with ground normal n.

    Horizon row yh = cy - f n_z/n_y, tilt = asin(n_z), roll = atan2(-n_x, n_y).

    Args:
        image_id: Frame identifier, e.g. "T_A_r1a_f00642".
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        W: Image width.
        H: Image height.
        f: Focal length.
        n: Ground normal (normalised here; n_y must be > 0).
        source: "label" or "r1".
        flags: Flags of the geometry.

    Returns:
        FrameGeom.

    Raises:
        GeometryError: For a normal that is not upright.
    """
    n = np.asarray(n, float)
    n = n / np.linalg.norm(n)
    if not n[1] > 0:
        raise GeometryError(
            f"{image_id}: ground normal {n} is not below an upright camera"
        )
    cx, cy = W / 2.0, H / 2.0
    return FrameGeom(
        image_id=image_id,
        campaign=campaign,
        W=float(W),
        H=float(H),
        f=float(f),
        cx=cx,
        cy=cy,
        n=tuple(float(v) for v in n),
        yh=float(cy - f * n[2] / n[1]),
        tilt_deg=math.degrees(math.asin(n[2])),
        roll_deg=math.degrees(math.atan2(-n[0], n[1])),
        h_m=H_M[campaign],
        source=source,
        flags=tuple(flags),
    )


def e_forward(n) -> np.ndarray:
    """Forward ground direction e_f of a camera.

    Args:
        n: Unit ground normal in camera coordinates.

    Returns:
        Unit vector (3,).
    """
    n = np.asarray(n, float)
    return np.array([-n[2] * n[0], -n[2] * n[1], 1.0 - n[2] ** 2]) / math.sqrt(
        1.0 - n[2] ** 2
    )


def e_lateral(n) -> np.ndarray:
    """Lateral ground direction e_l = n x e_f, pointing right.

    Args:
        n: Unit ground normal in camera coordinates.

    Returns:
        Unit vector (3,).
    """
    return np.cross(np.asarray(n, float), e_forward(n))


def _dot_ray(g, u, v, a):
    """r·a for the camera rays r = (u - cx, v - cy, f) of image points."""
    return (u - g.cx) * a[0] + (v - g.cy) * a[1] + g.f * a[2]


def _out(*arrs):
    """Floats for scalar input, arrays for array input."""
    return tuple(float(a) for a in arrs) if np.ndim(arrs[0]) == 0 else arrs


def ground_zx(g: FrameGeom, u, v):
    """Flat-ground distance of image points in camera heights.

    Args:
        g: Frame geometry (FrameGeom).
        u: x of the points (native pixels).
        v: y of the points (native pixels).

    Returns:
        (Z, X): forward and lateral distance; on or above the horizon Z = inf
        and X = NaN.
    """
    u, v = np.asarray(u, float), np.asarray(v, float)
    n = np.asarray(g.n)
    d = _dot_ray(g, u, v, n)
    fwd, lat = _dot_ray(g, u, v, e_forward(n)), _dot_ray(g, u, v, e_lateral(n))
    below = d > 0
    safe = np.where(below, d, 1.0)
    return _out(
        np.where(below, fwd / safe, np.inf), np.where(below, lat / safe, np.nan)
    )


def far_mask_params(g: FrameGeom, z0: float) -> np.ndarray:
    """The far half-space Z > z0 h as a vector a: a point is far when r·a > 0.

    Args:
        g: Frame geometry (FrameGeom).
        z0: Distance limit in camera heights.

    Returns:
        Vector a (3,).
    """
    n = np.asarray(g.n)
    return e_forward(n) - z0 * n


def h_m(campaign: str) -> float:
    """Camera height of a campaign.

    Args:
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).

    Returns:
        Height in metres.
    """
    return H_M[campaign]


@dataclass(frozen=True)
class ImageGeom:
    """Geometry of one labelled frame.

    Attributes:
        r1: Geometry of the crop-row detector (FrameGeom).
        primary: Geometry used by the analyses (FrameGeom).
        vp_fit: Vanishing point (VPResult), or None.
        bases: Plant bases used by the row fit.
        r1_i0: Detector rows used for its geometry.
    """

    r1: FrameGeom
    primary: FrameGeom
    vp_fit: VPResult | None
    bases: tuple
    r1_i0: tuple

    def to_ground(self, pts):
        """Ground position of native image points with the primary geometry.

        Args:
            pts: Points (n, 2) in native pixels.

        Returns:
            (X, Z, valid): distances in camera heights; valid means below the
            horizon.
        """
        p = np.asarray(pts, float).reshape(-1, 2)
        Z, X = ground_zx(self.primary, p[:, 0], p[:, 1])
        return X, Z, np.isfinite(Z)

    def horizon(self, source: str = "label"):
        """Horizon line of a geometry source.

        Args:
            source: "label" (the primary geometry) or "r1" (the detector's).

        Returns:
            (point on the horizon at x = cx, unit image normal towards the
            ground).
        """
        g = {"label": self.primary, "r1": self.r1}[source]
        nn = np.array(g.n[:2]) / math.hypot(g.n[0], g.n[1])
        return (g.cx, g.yh), (float(nn[0]), float(nn[1]))

    def vp(self):
        """Vanishing point of the crop rows.

        Returns:
            (x, y, ok); without a valid point, the horizon point at the image
            centre and ok False.
        """
        if self.vp_fit is None:
            return self.primary.cx, self.primary.yh, False
        return self.vp_fit.u, self.vp_fit.v, True

    def row_angles(self) -> list:
        """Angles of the fitted row lines about the vanishing point.

        Returns:
            Angles in radians, left to right; empty without a valid vanishing
            point.
        """
        return (
            []
            if self.vp_fit is None
            else [ln.angle for ln in self.vp_fit.lines]
        )

    @property
    def pitch_deg(self) -> float:
        """Tilt of the primary geometry.

        Returns:
            Degrees.
        """
        return self.primary.tilt_deg

    @property
    def roll_deg(self) -> float:
        """Roll of the primary geometry.

        Returns:
            Degrees.
        """
        return self.primary.roll_deg

    def s_over_h(self) -> float:
        """Crop-row spacing in camera heights.

        Each fitted row's lateral ground offset is the median over its bases;
        the spacing is the median difference of adjacent rows.

        Returns:
            Spacing, or NaN with fewer than two rows.
        """
        if self.vp_fit is None or self.vp_fit.n_lines < 2:
            return float("nan")
        g, n = self.primary, np.asarray(self.primary.n)
        rv = np.array([self.vp_fit.u - g.cx, self.vp_fit.v - g.cy, g.f])
        dx, dz = rv @ e_lateral(n), rv @ e_forward(n)
        dx, dz = dx / math.hypot(dx, dz), dz / math.hypot(dx, dz)
        b = np.asarray(self.bases, float)
        offs = []
        for ln in self.vp_fit.lines:
            Z, X = ground_zx(g, b[list(ln.members), 0], b[list(ln.members), 1])
            ok = np.isfinite(Z)
            offs.append(float(np.median(X[ok] * dz - Z[ok] * dx)))
        return float(np.median(np.diff(sorted(offs))))


def _fmt(x) -> str:
    """Number formatted with 9 significant digits ('' for None)."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return ""
    return f"{x:.9g}"


def read_geom_table(path=FRAMES_GEOM) -> dict:
    """Rows of frames_geom.csv.

    Args:
        path: Path of the file.

    Returns:
        {image_id: row (strings)}.

    Raises:
        GeometryError: For a repeated image_id.
    """
    out = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["image_id"] in out:
                raise GeometryError(
                    f"{path}: duplicate row for {r['image_id']}"
                )
            out[r["image_id"]] = r
    return out


def _unique_keys(pairs):
    """JSON object hook that refuses repeated keys."""
    out = {}
    for k, v in pairs:
        if k in out:
            raise GeometryError(f"duplicate key {k!r} in frames_rows.json")
        out[k] = v
    return out


def read_rows_json(path=FRAMES_ROWS) -> dict:
    """Contents of frames_rows.json.

    Args:
        path: Path of the file.

    Returns:
        Parsed document.

    Raises:
        GeometryError: For a repeated key.
    """
    return json.loads(Path(path).read_text(), object_pairs_hook=_unique_keys)


def _image_geom_from_table(r, e) -> ImageGeom:
    """ImageGeom of one frame from its two geometry entries, checked."""
    iid, campaign = r["image_id"], r["campaign"]
    W, H, f = float(r["W"]), float(r["H"]), float(r["f_px"])
    r1 = frame_geom_from_normal(
        iid,
        campaign,
        W,
        H,
        f,
        [float(r[k]) for k in ("n_x_r1", "n_y_r1", "n_z_r1")],
        "r1",
    )
    primary = frame_geom_from_normal(
        iid,
        campaign,
        W,
        H,
        f,
        [float(r[k]) for k in ("n_x", "n_y", "n_z")],
        r["source_primary"],
    )
    fit = None
    if e["vp"] is not None:
        lines = tuple(
            RowLine(
                centroid=tuple(ln["centroid"]),
                direction=tuple(ln["direction"]),
                members=tuple(ln["members"]),
            )
            for ln in e["lines"]
        )
        fit = VPResult(
            u=e["vp"]["u"],
            v=e["vp"]["v"],
            lines=lines,
            n_fits=e["vp"]["n_fits"],
            converged=e["vp"]["converged"],
        )
    angles = [] if fit is None else [ln.angle for ln in fit.lines]
    if (
        str(len(angles)) != r["vp_n_lines"]
        or r["source_primary"] != ("label" if fit is not None else "r1")
        or e["row_angles"] != angles
        or (
            fit is not None
            and (_fmt(fit.u), _fmt(fit.v)) != (r["vp_u"], r["vp_v"])
        )
    ):
        raise GeometryError(
            f"{iid}: frames_geom.csv and frames_rows.json disagree"
        )
    return ImageGeom(
        r1=r1,
        primary=primary,
        vp_fit=fit,
        bases=tuple(tuple(b) for b in e["bases"]),
        r1_i0=(int(r["r1_i0_a"]), int(r["r1_i0_b"])),
    )


def load_image_geoms(path=FRAMES_GEOM, rows_path=FRAMES_ROWS) -> dict:
    """Geometry of every frame.

    Args:
        path: Path of frames_geom.csv.
        rows_path: Path of frames_rows.json.

    Returns:
        {image_id: ImageGeom}.

    Raises:
        GeometryError: If the two files do not match.
    """
    table = read_geom_table(path)
    doc = read_rows_json(rows_path)
    if doc.get("format") != ROWS_FORMAT or list(doc.get("frames", {})) != list(
        table
    ):
        raise GeometryError(
            f"{rows_path} does not match {path} (format or frame list)"
        )
    return {
        iid: _image_geom_from_table(r, doc["frames"][iid])
        for iid, r in table.items()
    }
