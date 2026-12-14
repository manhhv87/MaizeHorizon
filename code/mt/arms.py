"""Training label sets (arms).

Per frame an arm decides which eligible plants are positives and which are
masked, and whether masked plants are ignored or become background:

  F            nothing masked
  D1-D5        plants below the label floors 15, 21, 30, 42, 60 mrad (W: D1-D3,
               the same angles at the W focal length)
  R1-R5        as many plants as D1-D5 mask in the frame, at random
  D_1920       plants that annotator B did not also label at 1920 px
  R_1920       as many plants as D_1920 masks, at random
  D3_bg        as D3, masked plants as background (no box)
  D_1920_bg    as D_1920, masked plants as background
  D3rem        D3 trained with Hosoya's remedy for missing small-object labels
  D_Z          plants beyond 4.4 camera heights, and that image region
  R_Z          as many plants as D_Z masks, at random (no region)

Random draws come from seeds derived from key strings (h32), so every label set
is reproducible. The random masks of a frame are the first n entries of one
permutation per frame and seed, so they are nested (R1 within R2 ...) and the
same in every fold.
"""

import hashlib
import math
import random
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from mt import boxmatch, geom, labels

UNITS = {"T": ("A", "B", "C", "r2", "r3", "r7", "r8"), "W": ("WA", "WBC", "WD")}
SEEDS = (0, 1, 2, 3, 4)
T_RUNGS = (15.0, 21.0, 30.0, 42.0, 60.0)
W_RUNGS = (15.0, 21.0, 30.0)
FALLBACK_PCT = 20
Z0_H = 4.4
REMEDY_P = 0.414


@dataclass(frozen=True)
class ArmSpec:
    """How an arm builds its labels.

    Attributes:
        kind: "F" (nothing masked), "D" (deterministic mask) or "R" (random mask
            of the same size as D).
        by: What defines the mask: "theta" (label floor), "d1920" (B's 1920-px
            labels) or "z" (distance).
        rung: Label floor index (1-5) when by is theta.
        treatment: "ignore" or "background" for the masked plants; None when
            nothing is masked.
        gamma: Factor of Hosoya's remedy (3 for D3rem), or None.
    """

    kind: str
    by: str | None = None
    rung: int | None = None
    treatment: str | None = "ignore"
    gamma: int | None = None


def _f(**kw):
    """ArmSpec of an arm that masks nothing."""
    return ArmSpec("F", treatment=None, **kw)


ARMS = {
    "F": _f(),
    **{f"D{k}": ArmSpec("D", "theta", k) for k in range(1, 6)},
    **{f"R{k}": ArmSpec("R", "theta", k) for k in range(1, 6)},
    "D3rem": ArmSpec("D", "theta", 3, gamma=3),
    "D_1920": ArmSpec("D", "d1920"),
    "R_1920": ArmSpec("R", "d1920"),
    "D3_bg": ArmSpec("D", "theta", 3, treatment="background"),
    "D_1920_bg": ArmSpec("D", "d1920", treatment="background"),
    "D_Z": ArmSpec("D", "z"),
    "R_Z": ArmSpec("R", "z"),
}
ARMS_T = (
    "F",
    "D1",
    "D2",
    "D3",
    "D4",
    "R1",
    "R2",
    "R3",
    "R4",
    "D3rem",
    "D_1920",
    "R_1920",
    "D3_bg",
    "D_1920_bg",
    "D_Z",
    "R_Z",
    "D5",
    "R5",
)
ARMS_W = ("F", "D1", "D2", "D3", "R1", "R2", "R3", "D3rem")


def arm_spec(campaign, arm):
    """The ArmSpec of an arm.

    Args:
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        arm: Arm (training label set), e.g. "D3".

    Returns:
        ArmSpec.

    Raises:
        ValueError: If the arm is not an arm of the campaign.
    """
    allowed = ARMS_W if campaign == "W" else ARMS_T
    if campaign not in UNITS or arm not in allowed:
        raise ValueError(f"{arm!r} is not an arm of campaign {campaign!r}")
    return ARMS[arm]


def h32(key):
    """31-bit seed of a key string: the first 4 bytes of its SHA-256.

    Args:
        key: Key string, e.g. "train|T|A|0".

    Returns:
        Seed in [0, 2**31).
    """
    return (
        int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")
        & 0x7FFFFFFF
    )


def train_seed(campaign, fold, s):
    """Training seed of a run.

    Seeds Ultralytics and the data-loader generator. It depends on campaign,
    fold and seed, not on the arm, so all arms of a fold and seed get the same
    image order and augmentation draws.

    Args:
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        fold: Held-out field of the run (its leave-one-field-out fold).
        s: Seed number, 0 to 4.

    Returns:
        Seed.
    """
    return h32(f"train|{campaign}|{fold}|{s}")


def rmask_key(campaign, image_id, s):
    """Key of the random-mask permutation of a frame and seed."""
    return f"rmask|{campaign}|{image_id}|{s}"


def permutation(campaign, image_id, s, n):
    """Random order of a frame's n eligible plants for one seed.

    R arms mask the first entries of this permutation, so their masks are nested
    and fold-invariant.

    Args:
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        image_id: Frame identifier, e.g. "T_A_r1a_f00642".
        s: Seed number, 0 to 4.
        n: Number of eligible plants.

    Returns:
        Permutation of range(n).
    """
    return np.random.Generator(
        np.random.PCG64(h32(rmask_key(campaign, image_id, s)))
    ).permutation(n)


@dataclass(frozen=True)
class Ladder:
    """Label floors (masking thresholds) of a campaign.

    Attributes:
        campaign: "T" or "W".
        rungs: Floors t1, t2, ... in mrad (W: T-equivalent mrad).
        fallback: Whether the quantile fallback set the floors.
        n_gt: Number of eligible plants in the pool.
        n_below_t1: Plants below the first default floor.
        n_kept_t3: Plants at or above the third floor.
        p20: 20th percentile of θ when the fallback was used, else None.
    """

    campaign: str
    rungs: tuple
    fallback: bool
    n_gt: int
    n_below_t1: int
    n_kept_t3: int
    p20: float | None


def _clip_mrad(campaign, rungs, f_px):
    """Floors of a frame in mrad: T unchanged, W scaled by 1350/f_in."""
    if campaign == "T":
        return tuple(float(t) for t in rungs)
    return tuple(t * 1350.0 / (f_px / 2.0) for t in rungs)


def frame_thresholds(campaign, f_px, ladder_):
    """Label floors of one frame.

    Θ below a floor is masked, at or above is kept.

    Args:
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        f_px: Focal length of the native frame in pixels.
        ladder_: Ladder of the campaign.

    Returns:
        Floors in mrad.

    Raises:
        ValueError: If the ladder is of another campaign.
    """
    if ladder_.campaign != campaign:
        raise ValueError(f"ladder of {ladder_.campaign} used for {campaign}")
    return _clip_mrad(campaign, ladder_.rungs, f_px)


def ladder(campaign, gt_pool):
    """Label floors of a campaign.

    The default floors (T 15, 21, 30, 42, 60 mrad; W 15, 21, 30) are kept unless
    fewer than 10 % or more than 35 % of the plants lie below the first one, or
    fewer than 25 % at or above the third; then the first floor is the 20th
    percentile and the others follow by factors of √2.

    Args:
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        gt_pool: (θ mrad, native f px) of every eligible plant of the campaign's
            frames.

    Returns:
        Ladder.

    Raises:
        ValueError: For an empty pool.
    """
    pool = [(float(t), float(f)) for t, f in gt_pool]
    if not pool:
        raise ValueError(
            f"{campaign}: empty GT pool, the ladder cannot be decided"
        )
    default = T_RUNGS if campaign == "T" else W_RUNGS
    n = len(pool)
    below = sum(t < _clip_mrad(campaign, default, f)[0] for t, f in pool)
    kept = sum(t >= _clip_mrad(campaign, default, f)[2] for t, f in pool)
    if not (10 * below < n or 20 * below > 7 * n or 4 * kept < n):
        return Ladder(campaign, default, False, n, below, kept, None)
    eq = [t if campaign == "T" else t * (f / 2.0) / 1350.0 for t, f in pool]
    t1 = float(np.percentile(np.array(eq), FALLBACK_PCT, method="linear"))
    t3 = 2.0 * t1
    rungs = (t1, math.sqrt(2.0) * t1, t3) + (
        (math.sqrt(2.0) * t3, 2.0 * t3) if campaign == "T" else ()
    )
    return Ladder(campaign, rungs, True, n, below, kept, t1)


@dataclass(frozen=True)
class FrameCtx:
    """Per-frame inputs of an arm besides the label record.

    Attributes:
        floor: GT floor in mrad.
        thresholds: Label floors of the frame in mrad.
        b1920: B's 1920-px labels (D_1920 family), else None.
        geom: Frame geometry (D_Z family), else None.
    """

    floor: float
    thresholds: tuple = ()
    b1920: object = None
    geom: object = None


@dataclass(frozen=True)
class FrameInput:
    """Label record and per-frame inputs of one frame.

    Attributes:
        il: A's labels (labels.ImageLabels).
        ctx: FrameCtx.
    """

    il: object
    ctx: FrameCtx


@dataclass(frozen=True)
class ArmSelection:
    """Positive and masked plants of one frame for one arm.

    Attributes:
        positives: Mark indices of the positives.
        masked: Mark indices of the masked plants.
        treatment: "ignore", "background" or None.
        region: D_Z far half-space as the vector a, else None.
    """

    positives: tuple
    masked: tuple
    treatment: str | None
    region: tuple | None


def d1920_match(il_a, il_b, floor):
    """Plants kept and masked by D_1920.

    A's eligible plants whose base is outside B's skip boxes are matched
    one-to-one (most pairs, then the largest total IoU) at IoU >= 0.3 to B's
    non-border 1920-px marks of any size, on derived boxes; the matched plants
    are kept.

    Args:
        il_a: A's labels of the frame.
        il_b: B's 1920-px labels of the frame.
        floor: GT floor of the frame in mrad.

    Returns:
        (kept mark indices, masked mark indices).

    Raises:
        ValueError: If the two records are of different frames.
    """
    if il_a.image_id != il_b.image_id:
        raise ValueError(f"D_1920 pairs {il_a.image_id} with {il_b.image_id}")
    gt = sorted(labels.gt_marks(il_a, floor), key=lambda m: m.idx)
    elig_a = [m for m in gt if not boxmatch.in_boxes(m.base, il_b.bo_qua)]
    elig_b = [m for m in il_b.marks if not m.border]
    pairs = boxmatch.match(
        [{"box": m.box} for m in elig_a],
        [{"box": m.box} for m in elig_b],
        thr=0.3,
    )
    matched = sorted(elig_a[i].idx for i, _, _ in pairs)
    return tuple(matched), tuple(m.idx for m in gt if m.idx not in set(matched))


def _rule_mask(spec, gt, il, ctx):
    """Masked marks.

    And region) of the deterministic rule behind a D or R arm.
    """
    if spec.by == "theta":
        t = ctx.thresholds[spec.rung - 1]
        return tuple(m.idx for m in gt if m.theta_mrad < t), None
    if spec.by == "d1920":
        if ctx.b1920 is None:
            raise ValueError(f"{il.image_id}: D_1920 needs B's 1920 record")
        return d1920_match(il, ctx.b1920, ctx.floor)[1], None
    if ctx.geom is None:
        raise ValueError(f"{il.image_id}: D_Z needs the frame geometry")
    masked = tuple(
        m.idx for m in gt if geom.ground_zx(ctx.geom, *m.base)[0] > Z0_H
    )
    return masked, tuple(float(a) for a in geom.far_mask_params(ctx.geom, Z0_H))


def select(arm, campaign, il, seed, ctx):
    """Positive and masked plants of one frame for one arm and seed.

    Args:
        arm: Arm (training label set), e.g. "D3".
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        il: Labels of one image (labels.ImageLabels).
        seed: Seed number, 0 to 4.
        ctx: Per-frame inputs of the arm (FrameCtx).

    Returns:
        ArmSelection.
    """
    spec = arm_spec(campaign, arm)
    gt = sorted(labels.gt_marks(il, ctx.floor), key=lambda m: m.idx)
    if spec.kind == "F":
        return ArmSelection(tuple(m.idx for m in gt), (), None, None)
    masked, region = _rule_mask(spec, gt, il, ctx)
    if spec.kind == "R":
        perm = permutation(campaign, il.image_id, seed, len(gt))
        masked, region = (
            tuple(sorted(gt[j].idx for j in perm[: len(masked)])),
            None,
        )
    out = set(masked)
    return ArmSelection(
        tuple(m.idx for m in gt if m.idx not in out),
        masked,
        spec.treatment,
        region,
    )


def _record_ref(il):
    """Annotator, task and kind of a label record."""
    return dict(annotator=il.annotator, task=il.task, kind=il.kind)


def labelset(campaign, arm, seed, frames):
    """Label set of (campaign, arm, seed) over the given frames.

    Per frame the positive and masked marks and what defined them. The seed
    enters only the R arms.

    Args:
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        arm: Arm (training label set), e.g. "D3".
        seed: Seed number, 0 to 4.
        frames: FrameInput of each training frame.

    Returns:
        Dict with the per-frame entries.

    Raises:
        ValueError: If a frame is repeated or of another campaign.
    """
    spec = arm_spec(campaign, arm)
    out = {}
    for fr in sorted(frames, key=lambda fr: fr.il.image_id):
        iid = fr.il.image_id
        if iid in out:
            raise ValueError(f"{iid} appears twice in the label set")
        sel = select(arm, campaign, fr.il, seed, fr.ctx)
        e = dict(
            record=_record_ref(fr.il),
            floor_mrad=float(fr.ctx.floor),
            positives=list(sel.positives),
            masked=list(sel.masked),
        )
        if spec.by == "theta":
            e["threshold_mrad"] = float(fr.ctx.thresholds[spec.rung - 1])
        elif spec.by == "d1920":
            e["b1920"] = _record_ref(fr.ctx.b1920)
        elif spec.by == "z":
            g = fr.ctx.geom
            e["geom"] = dict(
                source=str(g.source),
                n=[float(v) for v in g.n],
                flags=[str(v) for v in g.flags],
            )
            e["region"] = None if sel.region is None else list(sel.region)
        if spec.kind == "R":
            key = rmask_key(campaign, iid, seed)
            e["draw"] = dict(key=key, seed=h32(key), n=len(sel.masked))
        out[iid] = e
    return dict(
        schema="mt.labelset/1",
        campaign=campaign,
        arm=arm,
        spec=asdict(spec),
        frames=out,
    )


def entry_selection(campaign, arm, entry):
    """ArmSelection of one frame entry of a label set.

    Args:
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        arm: Arm (training label set), e.g. "D3".
        entry: One frame entry of labelset().

    Returns:
        ArmSelection.
    """
    region = entry.get("region")
    return ArmSelection(
        tuple(entry["positives"]),
        tuple(entry["masked"]),
        arm_spec(campaign, arm).treatment,
        None if region is None else tuple(region),
    )


def remedy_seed(campaign, fold, s, worker_seed):
    """Seed of one DataLoader worker's remedy stream.

    Args:
        campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p frames,
            three fields).
        fold: Held-out field of the run (its leave-one-field-out fold).
        s: Seed number, 0 to 4.
        worker_seed: The worker's base seed, torch.initial_seed() % 2**32.

    Returns:
        Seed.
    """
    return h32(f"remedy|{campaign}|{fold}|{s}|{worker_seed}")


def degrade(img, gamma):
    """Hosoya's degradation of an image: shrink by gamma and enlarge back.

    (W, H) to (W/γ, H/γ) and back with cv2.INTER_LINEAR both ways, no
    antialiasing.

    Args:
        img: Image, a BGR uint8 array (H, W, 3).
        gamma: Factor γ.

    Returns:
        New array (img is not modified).

    Raises:
        ValueError: If the image is too small for the factor.
    """
    h, w = img.shape[:2]
    if w % gamma or h % gamma:
        raise ValueError(f"{w}x{h} is not divisible by gamma = {gamma}")
    small = cv2.resize(
        img, (w // gamma, h // gamma), interpolation=cv2.INTER_LINEAR
    )
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


class Remedy:
    """Hosoya's remedy for missing small-object labels in one DataLoader worker.

    Each tile draw (the image or a mosaic tile) is replaced, with probability
    0.414, by its degraded version.
    """

    def __init__(self, gamma, campaign, fold, s, worker_seed):
        """Seed the worker's remedy stream.

        Args:
            gamma: Factor γ.
            campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p
                frames, three fields).
            fold: Held-out field of the run (its leave-one-field-out fold).
            s: Seed number, 0 to 4.
            worker_seed: The worker's base seed.
        """
        self.gamma = gamma
        self.rng = random.Random(remedy_seed(campaign, fold, s, worker_seed))

    def __call__(self, img):
        """Degrade a tile with probability 0.414.

        Args:
            img: Image, a BGR uint8 array (H, W, 3).

        Returns:
            The tile, degraded or not.
        """
        return degrade(img, self.gamma) if self.rng.random() < REMEDY_P else img
