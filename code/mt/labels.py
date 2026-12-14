"""Label records of the two annotators.

The records are labels/<annotator>/<task>/<image_id>.json, in native pixels.

A plant mark is two clicks, base and top; the record holds its derived box,
angular size θ (mrad), border flag and two-plant flag (hai_cay), the skip boxes
(bo_qua) and the far edge of the labelled band. The eligible plants (GT) of a
frame are A's marks that are not at the image border, have θ at or above the GT
floor (T 6 mrad; W the same angle at the W focal length) and whose base is not
inside one of A's skip boxes.

A05_vong3 also holds its records as first submitted (first_submission/), which
the annotator comparison uses; for every other task the two versions are the
same.
"""

import copy
import json
from dataclasses import dataclass
from pathlib import Path

from mt import boxmatch
from mt.common import read_csv
from mt.paths import LABELS

T_FLOOR_MRAD = 6.0
F_IN_T = 1350.0
S_IN = {"T": 4.0, "W": 2.0}
W_F_PX = (1440.0, 1600.0)
A_GT_TASKS = {
    "T": ("A03_vong1", "A04_vong2", "A05_vong3", "A06_vong4", "A07_vong5"),
    "W": ("A08_nam2025_1", "A09_nam2025_2"),
}
B_1920_TASKS = ("B02_vong1", "B03_vong2", "B04_vong3", "B05_vong4", "B06_vong5")
W_UNIT_MAP = {"WA": "WA", "WB": "WBC", "WC": "WBC", "WD": "WD"}


class LabelIntegrityError(Exception):
    """A label record does not agree with frames.csv or tasks.csv."""


@dataclass(frozen=True)
class Mark:
    """One plant mark of a label record, in native pixels.

    Attributes:
        idx: Position of the mark in the record (plant id = image_id#idx).
        base: Base click (x, y).
        top: Top click (x, y).
        box: Box derived from the two clicks.
        h_px: Distance between the two clicks.
        theta_mrad: Angular plant size in mrad, or None.
        border: Mark at the image border.
        hai_cay: Hill of two or more plants, or None if not recorded.
        flags: Flags of the mark.
        in_band: Whether the base lies in the far band, or None without a band.
    """

    idx: int
    base: tuple
    top: tuple
    box: tuple
    h_px: float
    theta_mrad: float | None
    border: bool
    hai_cay: bool | None
    flags: tuple
    in_band: bool | None = None


@dataclass(frozen=True)
class ImageLabels:
    """The labels of one image in one labelling task.

    Attributes:
        image_id: Frame identifier.
        annotator: "A" or "B".
        task: Labelling task.
        kind: "native" or "1920" (the image the labels were drawn on).
        native_size: (W, H) of the native frame.
        f_px: Native focal length in pixels.
        marks: Plant marks (Mark).
        bo_qua: Skip boxes.
        band_edge: Edge rows of the far band at the strip centres, or None.
        strips: Number of strips.
        flags: Image flags.
    """

    image_id: str
    annotator: str
    task: str
    kind: str
    native_size: tuple
    f_px: float | None
    marks: tuple
    bo_qua: tuple
    band_edge: tuple | None
    strips: int
    flags: tuple


@dataclass(frozen=True)
class Primitives:
    """Ignore primitives of one record, in native pixels.

    Attributes:
        image_id: Frame identifier.
        native_size: (W, H) of the native frame.
        band_edge: Edge rows of the far band, or None.
        strips: Number of strips.
        bo_qua: Skip boxes.
        border: Boxes of the border marks.
        subfloor: Boxes of the marks below the GT floor.
        in_boqua: Boxes of the marks whose base lies in one of the record's own
            skip boxes.
    """

    image_id: str
    native_size: tuple
    band_edge: tuple | None
    strips: int
    bo_qua: tuple
    border: tuple
    subfloor: tuple
    in_boqua: tuple


def _frames(lab):
    """frames.csv rows by image_id."""
    return {r["image_id"]: r for r in read_csv(str(Path(lab) / "frames.csv"))}


def _tasks(lab):
    """tasks.csv rows by task."""
    return {t["task"]: t for t in read_csv(str(Path(lab) / "tasks.csv"))}


def band_strips(lab=LABELS) -> int:
    """Number of strips of the far-band edge used by the analyses.

    Args:
        lab: Folder of the label records (default labels/).

    Returns:
        16.
    """
    return BAND_STRIPS


strips = band_strips


def analysis_frames(lab=LABELS) -> list[dict]:
    """frames.csv rows of the analysis frames.

    Args:
        lab: Folder of the label records (default labels/).

    Returns:
        Rows of the 34 T frames (roles dataset and comparison) and the 24 W
        frames, in file order.
    """
    out = []
    for r in read_csv(str(Path(lab) / "frames.csv")):
        if r["campaign"] == "T" and r["role"] in ("dataset", "comparison"):
            out.append(r)
        elif r["campaign"] == "W" and r["role"] == "dataset":
            out.append(r)
    return out


def analysis_unit(row: dict) -> str:
    """Held-out field (unit) of a frames.csv row.

    Args:
        row: One frames.csv row.

    Returns:
        T: the unit column (A, B, C, r2, r3, r7, r8); W: WA, WBC (WB and WC
        merged) or WD.

    Raises:
        ValueError: For a campaign without units.
    """
    if row["campaign"] == "T":
        return row["unit"]
    if row["campaign"] == "W":
        return W_UNIT_MAP[row["unit"]]
    raise ValueError(
        f"{row['image_id']}: campaign {row['campaign']!r} has no analysis unit"
    )


def floor_mrad(campaign: str, f_px: float) -> float:
    """GT floor of a frame.

    T: 6 mrad. W: the same angle at the W input focal length, i.e. 11.25 mrad at
    f 1440 and 10.125 mrad at f 1600.

    Args:
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        f_px: Focal length of the native frame in pixels.

    Returns:
        Floor in mrad.

    Raises:
        ValueError: For any other campaign or focal length.
    """
    if campaign == "T" and f_px == 5400.0:
        return T_FLOOR_MRAD
    if campaign == "W" and f_px in W_F_PX:
        return T_FLOOR_MRAD * F_IN_T / (f_px / S_IN["W"])
    raise ValueError(f"no GT floor for campaign {campaign!r} with f = {f_px!r}")


def mark_role(m: Mark, floor: float, bo_qua) -> str:
    """Role of one mark, tested in this order.

    Border, below the floor, in an own skip box, eligible.

    Args:
        m: The mark.
        floor: GT floor of the frame in mrad.
        bo_qua: Skip boxes of the record.

    Returns:
        "ign_border", "ign_subfloor", "ign_boqua" or "gt".

    Raises:
        ValueError: If the mark has no θ.
    """
    if m.border:
        return "ign_border"
    if m.theta_mrad is None:
        raise ValueError(
            f"mark {m.idx} has no theta (the frame has no focal length)"
        )
    if m.theta_mrad < floor:
        return "ign_subfloor"
    if boxmatch.in_boxes(m.base, bo_qua):
        return "ign_boqua"
    return "gt"


def gt_marks(il: ImageLabels, floor: float) -> list[Mark]:
    """Eligible marks (GT) of a record, in mark order.

    Args:
        il: Labels of one image (labels.ImageLabels).
        floor: GT floor of the frame in mrad.

    Returns:
        List of Mark.
    """
    return [m for m in il.marks if mark_role(m, floor, il.bo_qua) == "gt"]


def ignore_primitives(il: ImageLabels, floor: float) -> Primitives:
    """Ignore primitives of a record.

    Args:
        il: Labels of one image (labels.ImageLabels).
        floor: GT floor of the frame in mrad.

    Returns:
        Primitives.
    """
    roles = [mark_role(m, floor, il.bo_qua) for m in il.marks]

    def boxes(role):
        return tuple(m.box for m, r in zip(il.marks, roles) if r == role)

    return Primitives(
        image_id=il.image_id,
        native_size=il.native_size,
        band_edge=il.band_edge,
        strips=il.strips,
        bo_qua=il.bo_qua,
        border=boxes("ign_border"),
        subfloor=boxes("ign_subfloor"),
        in_boqua=boxes("ign_boqua"),
    )


def _check_record(rec, iid, annotator, task, is1920, frames):
    """Check a record's identity, size and focal length."""
    if (rec.get("image_id"), rec.get("annotator"), rec.get("task")) != (
        iid,
        annotator,
        task,
    ):
        raise LabelIntegrityError(
            f"{task}/{iid}: record identity"
            f" {rec.get('image_id')}/{rec.get('annotator')}/{rec.get('task')}"
        )
    if rec.get("kind") != ("1920" if is1920 else "native"):
        raise LabelIntegrityError(
            f"{task}/{iid}: kind {rec.get('kind')!r} does not match the task"
            " resolution"
        )
    fr = frames.get(iid)
    if fr is None:
        raise LabelIntegrityError(f"{task}/{iid}: not in frames.csv")
    if [float(v) for v in rec["native_size"]] != [
        float(fr["width"]),
        float(fr["height"]),
    ]:
        raise LabelIntegrityError(
            f"{task}/{iid}: native_size {rec['native_size']} differs from"
            " frames.csv"
        )
    f = float(fr["f_px"]) if fr["f_px"] else None
    if rec.get("f_px") != f:
        raise LabelIntegrityError(
            f"{task}/{iid}: f_px {rec.get('f_px')} differs from frames.csv"
            f" ({f})"
        )


def _validated_records(annotator, task, which, lab):
    """Checked records of one task as dicts, in tasks.csv order."""
    if which not in ("accepted", "first_complete"):
        raise ValueError(
            f"which must be 'accepted' or 'first_complete', not {which!r}"
        )
    lab = Path(lab)
    trow = _tasks(lab).get(task)
    if trow is None or trow["annotator"] != annotator:
        raise LabelIntegrityError(
            f"{task} is not a task of annotator {annotator} in tasks.csv"
        )
    ids = trow["images"].split(";")
    is1920 = trow["resolution"] == "1920"
    d = lab / annotator / task
    if which == "first_complete" and (d / FIRST_SUBMISSION).is_dir():
        d = d / FIRST_SUBMISSION
    frames = _frames(lab)
    recs = {}
    for iid in ids:
        rec = json.loads(
            (d / (iid + ("_1920" if is1920 else "") + ".json")).read_text()
        )
        _check_record(rec, iid, annotator, task, is1920, frames)
        recs[iid] = rec
    return recs


def _to_labels(rec, n_strips):
    """ImageLabels of a record for the given strip count."""
    W = float(rec["native_size"][0])
    try:
        b = rec["band"][str(n_strips)]
    except KeyError as e:
        raise LabelIntegrityError(
            f"{rec['image_id']}: record has no {n_strips}-strip band entry"
        ) from e
    edge = None if b is None else tuple(float(v) for v in b["edge_rows"])
    marks = []
    for k, m in enumerate(rec["marks"]):
        in_band = (
            None
            if edge is None
            else bool(
                m["base"][1] < boxmatch.band_row_at(list(edge), W, m["base"][0])
            )
        )
        marks.append(
            Mark(
                idx=k,
                base=tuple(float(v) for v in m["base"]),
                top=tuple(float(v) for v in m["top"]),
                box=tuple(float(v) for v in m["box"]),
                h_px=float(m["h_px"]),
                theta_mrad=(
                    None if m["theta_mrad"] is None else float(m["theta_mrad"])
                ),
                border=bool(m["border"]),
                hai_cay=m.get("hai_cay"),
                flags=tuple(m.get("flags", ())),
                in_band=in_band,
            )
        )
    flags = tuple(rec.get("flags", ())) + (
        () if edge is not None else (f"no_band_{n_strips}",)
    )
    return ImageLabels(
        image_id=rec["image_id"],
        annotator=rec["annotator"],
        task=rec["task"],
        kind=rec["kind"],
        native_size=tuple(float(v) for v in rec["native_size"]),
        f_px=rec["f_px"],
        marks=tuple(marks),
        bo_qua=tuple(tuple(float(v) for v in bx) for bx in rec["bo_qua"]),
        band_edge=edge,
        strips=n_strips,
        flags=flags,
    )


def load_task(
    annotator: str, task: str, which: str = "accepted", lab=LABELS
) -> dict[str, ImageLabels]:
    """All records of a labelling task.

    Args:
        annotator: Annotator, "A" or "B".
        task: Labelling task, e.g. "A03_vong1".
        which: "accepted" (final labels) or "first_complete" (labels as first
            submitted).
        lab: Folder of the label records (default labels/).

    Returns:
        {image_id: ImageLabels} in tasks.csv order.
    """
    n = band_strips(lab)
    return {
        iid: _to_labels(rec, n)
        for iid, rec in _validated_records(annotator, task, which, lab).items()
    }


def _cover(tasks, names, expected):
    """{image_id.

    Task} over the named tasks; every expected image exactly once.
    """
    where = {}
    for t in names:
        if t in tasks:
            for iid in tasks[t]["images"].split(";"):
                if iid in where:
                    raise LabelIntegrityError(
                        f"{iid} appears in both {where[iid]} and {t}"
                    )
                where[iid] = t
    if set(where) != set(expected):
        raise LabelIntegrityError(
            f"tasks {names} do not cover the analysis frames exactly: missing"
            f" {sorted(set(expected) - set(where))}, extra"
            f" {sorted(set(where) - set(expected))}"
        )
    return where


def gt_task(image_id: str, lab=LABELS) -> tuple[str, str]:
    """Annotator and task of A's 8K labels of an analysis frame.

    Args:
        image_id: Frame identifier, e.g. "T_A_r1a_f00642".
        lab: Folder of the label records (default labels/).

    Returns:
        ("A", task).

    Raises:
        LabelIntegrityError: If the frame is not an analysis frame.
    """
    frames = _frames(lab)
    fr = frames.get(image_id)
    if fr is None:
        raise LabelIntegrityError(f"{image_id}: not in frames.csv")
    an = [
        r["image_id"]
        for r in analysis_frames(lab)
        if r["campaign"] == fr["campaign"]
    ]
    if image_id not in an:
        raise LabelIntegrityError(f"{image_id}: not an analysis frame")
    return "A", _cover(_tasks(lab), A_GT_TASKS[fr["campaign"]], an)[image_id]


def gt_labels(image_id: str, lab=LABELS) -> ImageLabels:
    """A's labels of a frame.

    Args:
        image_id: Frame identifier, e.g. "T_A_r1a_f00642".
        lab: Folder of the label records (default labels/).

    Returns:
        ImageLabels.
    """
    ann, task = gt_task(image_id, lab)
    return load_task(ann, task, "accepted", lab)[image_id]


def b1920_labels(
    image_id: str, which: str = "accepted", lab=LABELS
) -> ImageLabels:
    """B's 1920-px labels of a T frame (tasks B02-B06).

    Args:
        image_id: Frame identifier, e.g. "T_A_r1a_f00642".
        which: "accepted" (final labels) or "first_complete" (labels as first
            submitted).
        lab: Folder of the label records (default labels/).

    Returns:
        ImageLabels.

    Raises:
        LabelIntegrityError: If the frame is not a T analysis frame.
    """
    lean = [r["image_id"] for r in analysis_frames(lab) if r["campaign"] == "T"]
    if image_id not in lean:
        raise LabelIntegrityError(f"{image_id}: not a T LEAN frame")
    task = _cover(_tasks(lab), B_1920_TASKS, lean)[image_id]
    return load_task("B", task, which, lab)[image_id]


def record(
    annotator: str,
    image_id: str,
    version: str = "accepted",
    task: str | None = None,
    lab=LABELS,
) -> dict:
    """One label record as a dict (a copy).

    Args:
        annotator: Annotator, "A" or "B".
        image_id: Frame identifier, e.g. "T_A_r1a_f00642".
        version: "accepted" (final labels) or "first_complete" (labels as first
            submitted).
        task: Labelling task; needed when the annotator labelled the image in
            several tasks.
        lab: Folder of the label records (default labels/).

    Returns:
        The record.

    Raises:
        LabelIntegrityError: If the task is ambiguous or does not hold the
            image.
    """
    if task is None:
        cands = [
            t
            for t, r in _tasks(lab).items()
            if r["annotator"] == annotator
            and image_id in r["images"].split(";")
        ]
        if len(cands) != 1:
            raise LabelIntegrityError(
                f"{annotator}/{image_id}: tasks {cands}; pass task= explicitly"
            )
        task = cands[0]
    recs = _validated_records(annotator, task, version, lab)
    if image_id not in recs:
        raise LabelIntegrityError(f"{image_id} is not in {task}")
    return copy.deepcopy(recs[image_id])


def gt(image_id: str, lab=LABELS) -> dict:
    """A's label record of a frame as a dict.

    Args:
        image_id: Frame identifier, e.g. "T_A_r1a_f00642".
        lab: Folder of the label records (default labels/).

    Returns:
        The record.
    """
    ann, task = gt_task(image_id, lab)
    return record(ann, image_id, "accepted", task, lab)


FIRST_SUBMISSION = "first_submission"


BAND_STRIPS = 16
