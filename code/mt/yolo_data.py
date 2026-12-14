"""Training data of one run.

Leave-one-field-out folds, the 1x network input of each frame (the native frame
reduced by area interpolation: T 1920 x 1080, W 960 x 540) and the run's YOLO
folder: images/train (links to the 1x inputs), labels/train (class 0 = positive
plants, class 1 = ignore boxes), one blank validation image, data.yaml and
manifest.json.
"""

import hashlib
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

from mt import arms, geom, ignore, labels, paths
from mt.common import sha256_file

INPUT_SIZE = {c: (w, h) for c, (w, h, _) in ignore.GRID.items()}
NATIVE_SIZE = {
    c: (int(w * s), int(h * s)) for c, (w, h, s) in ignore.GRID.items()
}
PAD_GREY = 114


def folds(campaign, lab=paths.LABELS):
    """Leave-one-field-out folds of a campaign.

    Args:
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        lab: Folder of the label records (default labels/).

    Returns:
        {held-out field: {"train": ids, "test": ids}}; T 7 fields, W 3 (WB and
        WC merged).

    Raises:
        ValueError: If frames.csv does not give exactly the campaign's fields.
    """
    by_unit = {}
    for r in labels.analysis_frames(lab):
        if r["campaign"] == campaign:
            by_unit.setdefault(labels.analysis_unit(r), []).append(
                r["image_id"]
            )
    if sorted(by_unit) != sorted(arms.UNITS[campaign]):
        raise ValueError(
            f"{campaign}: analysis units {sorted(by_unit)} !="
            f" {sorted(arms.UNITS[campaign])}"
        )
    ids = [i for v in by_unit.values() for i in v]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{campaign}: an analysis frame is listed twice")
    return {
        u: dict(
            train=sorted(set(ids) - set(by_unit[u])), test=sorted(by_unit[u])
        )
        for u in arms.UNITS[campaign]
    }


def run_id(campaign, arm, fold, s):
    """Run identifier.

    Args:
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        arm: Arm (training label set), e.g. "D3".
        fold: Held-out field of the run (its leave-one-field-out fold).
        s: Seed number, 0 to 4.

    Returns:
        "{campaign}_{arm}_{fold}_s{seed}".

    Raises:
        ValueError: For a fold or seed that is not in the study.
    """
    arms.arm_spec(campaign, arm)
    if fold not in arms.UNITS[campaign] or s not in arms.SEEDS:
        raise ValueError(f"no run ({campaign}, {arm}, {fold}, seed {s!r})")
    return f"{campaign}_{arm}_{fold}_s{s}"


def input_image(campaign, image_id, runs_root=None):
    """Path of the 1x input of a frame, made on first use.

    runs/_inputs/<campaign>/p1x/<image_id>.png = the native frame reduced by
    area interpolation.

    Args:
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        image_id: Frame identifier, e.g. "T_A_r1a_f00642".
        runs_root: Folder of the runs (default runs/ or $MT_RUNS_ROOT).

    Returns:
        Path of the PNG.

    Raises:
        ValueError: If the native frame is missing or of the wrong size.
        OSError: If the PNG cannot be written.
    """
    runs_root = Path(runs_root or paths.RUNS_ROOT)
    out = runs_root / "_inputs" / campaign / "p1x" / f"{image_id}.png"
    if out.exists():
        return out
    src = native_path(image_id)
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None or (img.shape[1], img.shape[0]) != NATIVE_SIZE[campaign]:
        raise ValueError(
            f"{src}: not a readable {NATIVE_SIZE[campaign][0]} x"
            f" {NATIVE_SIZE[campaign][1]} frame"
        )
    small = cv2.resize(img, INPUT_SIZE[campaign], interpolation=cv2.INTER_AREA)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.png")
    if not cv2.imwrite(str(tmp), small):
        raise OSError(f"cannot write {tmp}")
    os.replace(tmp, out)
    return out


def _line(cls, x1, y1, x2, y2, w, h):
    """One YOLO label line.

    Class, centre and size normalised by the input size (9 decimals).
    """
    return (
        f"{cls} {(x1 + x2) / 2 / w:.9f} {(y1 + y2) / 2 / h:.9f}"
        f" {(x2 - x1) / w:.9f} {(y2 - y1) / h:.9f}"
    )


def label_lines(il, selection, m_arm, campaign):
    """YOLO label lines of one training image.

    Class 0: the positives' derived boxes, scaled to the input and clipped, in
    mark order. Class 1: the boxes of the training mask
    (ignore.boxes_from_mask), sorted.

    Args:
        il: Labels of one image (labels.ImageLabels).
        selection: Positive and masked marks of the frame (arms.ArmSelection).
        m_arm: Training mask of the frame (bool array on the 1x grid).
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).

    Returns:
        List of lines.

    Raises:
        ValueError: For a box that is empty after clipping, or duplicate rows.
    """
    w, h = INPUT_SIZE[campaign]
    if tuple(il.native_size) != NATIVE_SIZE[campaign] or m_arm.shape != (h, w):
        raise ValueError(
            f"{il.image_id}: native size {il.native_size} or mask {m_arm.shape}"
            f" is not {campaign}'s"
        )
    s = NATIVE_SIZE[campaign][0] / w
    marks = {m.idx: m for m in il.marks}
    out = []
    for i in selection.positives:
        x1, y1, x2, y2 = (v / s for v in marks[i].box)
        x1, x2 = min(max(x1, 0.0), w), min(max(x2, 0.0), w)
        y1, y2 = min(max(y1, 0.0), h), min(max(y2, 0.0), h)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(
                f"{il.image_id}: mark {i} has an empty box after clipping to"
                " the input"
            )
        out.append(_line(0, x1, y1, x2, y2, w, h))
    out += [
        _line(1, *b, w, h)
        for b in sorted(
            tuple(int(v) for v in b) for b in ignore.boxes_from_mask(m_arm)
        )
    ]
    rows = np.array([ln.split() for ln in out], np.float32).reshape(-1, 5)
    # Ultralytics drops duplicate label rows silently; refuse them instead.
    if len(np.unique(rows, axis=0)) != len(rows):
        raise ValueError(
            f"{il.image_id}: duplicate label rows after the float32 parse"
        )
    return out


def training_mask(m0, il, selection, campaign, g=None):
    """Training mask of a frame for an arm.

    Ignore arms: M0 plus the masked plants' boxes and, for D_Z, the far region.
    F and the background arms: M0 (masked plants get no box).

    Args:
        m0: M0 of the frame.
        il: Labels of one image (labels.ImageLabels).
        selection: Positive and masked marks of the frame (arms.ArmSelection).
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        g: Frame geometry (D_Z), else None.

    Returns:
        bool array on the 1x grid.
    """
    if selection.treatment != "ignore":
        return m0
    marks = {m.idx: m for m in il.marks}
    far = (
        None
        if selection.region is None
        else (np.asarray(selection.region, float), g)
    )
    return ignore.arm_mask(
        m0,
        ignore.ArmPrimitives(
            tuple(marks[i].box for i in selection.masked), far
        ),
        campaign,
    )


def gt_pool(campaign, source):
    """Size and focal length of every eligible plant of a campaign.

    Args:
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        source: Inputs of the training data (Source).

    Returns:
        List of pairs.
    """
    pool = []
    for iid in source.frames(campaign):
        il = source.record(iid, "accepted")
        pool += [
            (m.theta_mrad, il.f_px)
            for m in labels.gt_marks(il, labels.floor_mrad(campaign, il.f_px))
        ]
    return pool


def frame_inputs(campaign, arm, image_ids, source):
    """Per frame, what an arm needs.

    Label record, GT floor, label floors, B's labels or geometry.

    Args:
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        arm: Arm (training label set), e.g. "D3".
        image_ids: Frame identifiers.
        source: Inputs of the training data (Source).

    Returns:
        List of arms.FrameInput.
    """
    spec = arms.arm_spec(campaign, arm)
    ld = source.ladder(campaign) if spec.by == "theta" else None
    out = []
    for iid in image_ids:
        il = source.record(iid)
        out.append(
            arms.FrameInput(
                il,
                arms.FrameCtx(
                    floor=labels.floor_mrad(campaign, il.f_px),
                    thresholds=(
                        arms.frame_thresholds(campaign, il.f_px, ld)
                        if ld is not None
                        else ()
                    ),
                    b1920=source.b1920(iid) if spec.by == "d1920" else None,
                    geom=source.geom(iid) if spec.by == "z" else None,
                ),
            )
        )
    return out


def _data_yaml(data_dir):
    """Content of data.yaml (classes 0 plant, 1 ignore)."""
    return (
        f"path: {json.dumps(str(data_dir))}\ntrain: images/train\nval:"
        " images/val\nnames:\n  0: plant\n  1: ignore\nchannels: 3\n"
    )


def write_run_data(run_dir, campaign, arm, fold, s, source):
    """Write the YOLO folder <run_dir>/data of one run.

    Args:
        run_dir: Folder of one run (runs/<run_id>).
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        arm: Arm (training label set), e.g. "D3".
        fold: Held-out field of the run (its leave-one-field-out fold).
        s: Seed number, 0 to 4.
        source: Inputs of the training data (Source).

    Returns:
        The run's manifest (also written as data/manifest.json).

    Raises:
        FileExistsError: If the run already has a data folder.
    """
    rid = run_id(campaign, arm, fold, s)
    data = Path(run_dir) / "data"
    tmp = data.with_name("data.tmp")
    if data.exists():
        raise FileExistsError(f"{data} exists; a run's data is written once")
    if tmp.exists():
        shutil.rmtree(tmp)
    train = sorted(source.split(campaign, fold)["train"])
    inputs = {
        fr.il.image_id: fr for fr in frame_inputs(campaign, arm, train, source)
    }
    ls = arms.labelset(campaign, arm, s, inputs.values())
    w, h = INPUT_SIZE[campaign]
    images, files = {}, {}
    for iid in train:
        fr = inputs[iid]
        sel = arms.entry_selection(campaign, arm, ls["frames"][iid])
        m0 = ignore.m0(fr.il)
        m_arm = training_mask(m0, fr.il, sel, campaign, fr.ctx.geom)
        lines = label_lines(fr.il, sel, m_arm, campaign)
        text = "".join(ln + "\n" for ln in lines).encode("ascii")
        files[iid] = (Path(os.path.abspath(source.image(campaign, iid))), text)
        images[iid] = dict(
            label_sha256=hashlib.sha256(text).hexdigest(),
            n_positive=len(sel.positives),
            n_masked=len(sel.masked),
            n_class1=sum(ln.startswith("1 ") for ln in lines),
        )
    manifest = dict(
        run_id=rid,
        campaign=campaign,
        arm=arm,
        fold=fold,
        seed=s,
        train_seed=arms.train_seed(campaign, fold, s),
        input_size=[w, h],
        images=images,
    )
    try:
        _write_tree(tmp, data, files, (w, h))
        (tmp / "manifest.json").write_text(
            json.dumps(manifest, indent=1, sort_keys=True) + "\n"
        )
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    os.rename(tmp, data)
    return manifest


def _write_tree(tmp, data, files, size):
    """Write the images, labels and data.yaml of a run folder."""
    for sub in ("images/train", "labels/train", "images/val", "labels/val"):
        (tmp / sub).mkdir(parents=True)
    for iid, (target, text) in files.items():
        os.symlink(target, tmp / "images" / "train" / f"{iid}.png")
        (tmp / "labels" / "train" / f"{iid}.txt").write_bytes(text)
    blank = tmp / "images" / "val" / "blank.png"
    if not cv2.imwrite(
        str(blank), np.full((size[1], size[0], 3), PAD_GREY, np.uint8)
    ):
        raise OSError("cannot write the blank validation image")
    (tmp / "labels" / "val" / "blank.txt").write_bytes(b"")
    (tmp / "data.yaml").write_text(_data_yaml(data))
    return dict(
        image="images/val/blank.png",
        sha256=sha256_file(blank),
        labels="labels/val/blank.txt",
    )


def native_path(image_id):
    """Path of the native frame of an image.

    Args:
        image_id: Frame identifier, e.g. "T_A_r1a_f00642".

    Returns:
        frames/<image_id>.png.
    """
    return paths.FRAMES / f"{image_id}.png"


class Source:
    """Inputs of the training data.

    Label records, geometry, label floors and 1x input images.
    """

    def __init__(self, lab=None, runs_root=None):
        """Inputs from the labels folder and the runs folder.

        Args:
            lab: Folder of the label records (default labels/).
            runs_root: Folder of the runs (default runs/ or $MT_RUNS_ROOT).
        """
        self.lab = Path(lab or paths.LABELS)
        self.runs_root = Path(runs_root or paths.RUNS_ROOT)
        self._geoms, self._ladders = None, {}

    def split(self, campaign, fold):
        """Training and test frames of a fold.

        Args:
            campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p
                frames, three fields).
            fold: Held-out field of the run (its leave-one-field-out fold).

        Returns:
            {"train": ids, "test": ids}.
        """
        return folds(campaign, self.lab)[fold]

    def frames(self, campaign):
        """Analysis frames of a campaign.

        Args:
            campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p
                frames, three fields).

        Returns:
            Frame identifiers.
        """
        return [
            r["image_id"]
            for r in labels.analysis_frames(self.lab)
            if r["campaign"] == campaign
        ]

    def record(self, image_id, which="accepted"):
        """A's labels of a frame.

        Args:
            image_id: Frame identifier, e.g. "T_A_r1a_f00642".
            which: Only "accepted" (final labels).

        Returns:
            labels.ImageLabels.
        """
        return labels.gt_labels(image_id, self.lab)

    def b1920(self, image_id):
        """B's 1920-px labels of a T frame.

        Args:
            image_id: Frame identifier, e.g. "T_A_r1a_f00642".

        Returns:
            labels.ImageLabels.
        """
        return labels.b1920_labels(image_id, "accepted", self.lab)

    def geom(self, image_id):
        """Primary geometry of a frame.

        Args:
            image_id: Frame identifier, e.g. "T_A_r1a_f00642".

        Returns:
            geom.FrameGeom.
        """
        if self._geoms is None:
            self._geoms = geom.load_image_geoms(
                paths.FRAMES_GEOM, paths.FRAMES_ROWS
            )
        return self._geoms[image_id].primary

    def ladder(self, campaign):
        """Label floors of a campaign (computed once).

        Args:
            campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p
                frames, three fields).

        Returns:
            arms.Ladder.
        """
        if campaign not in self._ladders:
            self._ladders[campaign] = arms.ladder(
                campaign, gt_pool(campaign, self)
            )
        return self._ladders[campaign]

    def image(self, campaign, image_id):
        """Path of the 1x input of a frame.

        Args:
            campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p
                frames, three fields).
            image_id: Frame identifier, e.g. "T_A_r1a_f00642".

        Returns:
            Path.
        """
        return input_image(campaign, image_id, self.runs_root)
