"""Inference of a trained run on its held-out frames.

Passes:
  p1x    the 1x input (T 1920 x 1080, W 960 x 540)
  p2x    the real 2x input: the native frame reduced by area interpolation
         (T 3840 x 2160; W the native 1920 x 1080 frame)
  ph2x   the interpolated 2x input: the 1x input enlarged bilinearly

Each input is letterboxed to a multiple of 32, run in fp32 and reduced by NMS
(confidence 0.001, IoU 0.7, at most 3000 boxes). The merges g2x and gh2x take
the boxes under 40 px high at the 1x scale from the 2x pass and the others from
the 1x pass, then apply NMS at IoU 0.7. Predictions are saved per pass as
<run>/pred/<pass>/<image_id>.npy: rows x1, y1, x2, y2, score in native pixels.
"""

import contextlib
import json
import os
import shutil
import types
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from mt import env, labels, paths, yolo_data

NATIVE = dict(yolo_data.NATIVE_SIZE)
S1X = dict(labels.S_IN)
PAD_VALUE = 114
CANVAS_MULTIPLE = 32
CONF, IOU, MAX_DET, MAX_NMS = 0.001, 0.7, 3000, 30000
GATE_PX = 40.0
GATE_EPS = 1e-9
DETECT_STRIDES = ([8.0, 16.0, 32.0], [4.0, 8.0, 16.0, 32.0])


def _ceil(n):
    """Smallest multiple of 32 at or above n."""
    return -(-n // CANVAS_MULTIPLE) * CANVAS_MULTIPLE


@dataclass(frozen=True)
class Pass:
    """One inference pass.

    Attributes:
        pass_id: "p1x", "p2x" or "ph2x".
        campaign: "T" or "W".
        source: "p1x" (the 1x input) or "native" (the native frame).
        size: Input size (W, H).
        interp: OpenCV interpolation from the source, or None to use the source
            as it is.
        chain: Description of how the input is made.
    """

    pass_id: str
    campaign: str
    source: str
    size: tuple
    interp: int | None
    chain: str

    @property
    def padded(self):
        """Letterbox canvas size.

        Returns:
            (W, H), each the next multiple of 32.
        """
        return _ceil(self.size[0]), _ceil(self.size[1])

    @property
    def top(self):
        """Top padding of the canvas.

        Returns:
            Rows.
        """
        return (self.padded[1] - self.size[1]) // 2

    @property
    def left(self):
        """Left padding of the canvas.

        Returns:
            Columns.
        """
        return (self.padded[0] - self.size[0]) // 2

    @property
    def scale(self):
        """Native pixels per input pixel.

        Returns:
            Scale factor.
        """
        return NATIVE[self.campaign][0] / self.size[0]


STANDARD = ("p1x", "p2x", "ph2x")
PASSES = {
    "T": {
        p.pass_id: p
        for p in (
            Pass(
                "p1x",
                "T",
                "p1x",
                (1920, 1080),
                None,
                "cv2.resize(native, (1920, 1080), INTER_AREA)",
            ),
            Pass(
                "p2x",
                "T",
                "native",
                (3840, 2160),
                cv2.INTER_AREA,
                "cv2.resize(native, (3840, 2160), INTER_AREA)",
            ),
            Pass(
                "ph2x",
                "T",
                "p1x",
                (3840, 2160),
                cv2.INTER_LINEAR,
                "cv2.resize(p1x, (3840, 2160), INTER_LINEAR)",
            ),
        )
    },
    "W": {
        p.pass_id: p
        for p in (
            Pass(
                "p1x",
                "W",
                "p1x",
                (960, 540),
                None,
                "cv2.resize(native, (960, 540), INTER_AREA)",
            ),
            Pass(
                "p2x",
                "W",
                "native",
                (1920, 1080),
                None,
                "native 1920 x 1080 frame",
            ),
            Pass(
                "ph2x",
                "W",
                "p1x",
                (1920, 1080),
                cv2.INTER_LINEAR,
                "cv2.resize(p1x, (1920, 1080), INTER_LINEAR)",
            ),
        )
    },
}
MERGES = {"g2x": ("gated", "p2x"), "gh2x": ("gated", "ph2x")}


def _read_png(path, size):
    """Read a PNG as BGR uint8 and check its size."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None or (img.shape[1], img.shape[0]) != tuple(size):
        raise ValueError(f"{path}: not a readable {size[0]} x {size[1]} image")
    return img


class FrameImages:
    """Pass inputs of one frame, built on demand."""

    def __init__(self, source, campaign, image_id):
        """Inputs of one frame.

        Args:
            source: Images of the frames (Source).
            campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p
                frames, three fields).
            image_id: Frame identifier, e.g. "T_A_r1a_f00642".
        """
        self.source, self.campaign, self.image_id = source, campaign, image_id
        self._src = {}

    def get(self, pass_id):
        """Input image of a pass.

        Args:
            pass_id: Pass or merge: "p1x", "p2x", "ph2x", "g2x" or "gh2x".

        Returns:
            BGR uint8 array.
        """
        p = PASSES[self.campaign][pass_id]
        kind = "p1x" if p.source == "p1x" else "native"
        if kind not in self._src:
            self._src[kind] = getattr(self.source, kind)(
                self.campaign, self.image_id
            )
        return build_input(p, self._src[kind])


def build_input(p, src):
    """Input of a pass from its source image.

    Args:
        p: The pass (Pass).
        src: 1x input or native frame.

    Returns:
        BGR uint8 array.
    """
    if p.interp is None:
        return src
    return cv2.resize(src, p.size, interpolation=p.interp)


def letterbox(img):
    """Centre an image on a canvas padded to multiples of 32 with grey 114.

    Args:
        img: Image, a BGR uint8 array (H, W, 3).

    Returns:
        (canvas, top, left).
    """
    h, w = img.shape[:2]
    hp, wp = _ceil(h), _ceil(w)
    # Centred, as Ultralytics' LetterBox does for these sizes.
    top, left = (hp - h) // 2, (wp - w) // 2
    canvas = np.full((hp, wp) + img.shape[2:], PAD_VALUE, dtype=img.dtype)
    canvas[top : top + h, left : left + w] = img
    return canvas, top, left


def to_native(boxes, top, left, scale, size_in):
    """Map canvas boxes back to native pixels.

    Subtract the padding, clip to the input and scale by native / input. Columns
    after the fourth (the score) are kept.

    Args:
        boxes: Boxes (n, >= 4) on the canvas.
        top: Top padding.
        left: Left padding.
        scale: Native pixels per input pixel.
        size_in: Input size (W, H).

    Returns:
        float64 array (n, >= 4).

    Raises:
        ValueError: For a malformed array.
    """
    b = np.array(boxes, dtype=np.float64)
    if b.ndim != 2 or b.shape[1] < 4:
        raise ValueError(f"boxes must be (N, >= 4), got {b.shape}")
    w_in, h_in = size_in
    b[:, [0, 2]] = np.clip(b[:, [0, 2]] - left, 0.0, w_in) * scale
    b[:, [1, 3]] = np.clip(b[:, [1, 3]] - top, 0.0, h_in) * scale
    return b


def native_output(boxes):
    """Rows saved for one pass.

    Rows left without area by the clipping (wholly in the padding) are dropped;
    the rest are sorted by score, descending (stable).

    Args:
        boxes: Boxes (n, 5) in native pixels with their score.

    Returns:
        (rows, number dropped).
    """
    b = np.asarray(boxes, np.float64).reshape(-1, 5)
    keep = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
    b = b[keep]
    return b[np.argsort(-b[:, 4], kind="stable")], int((~keep).sum())


def _ul():
    """Ultralytics' NMS, imported after the isolation of setup_ultralytics."""
    env.setup_ultralytics(paths.RUNS_ROOT)
    from ultralytics.utils.nms import non_max_suppression

    return types.SimpleNamespace(non_max_suppression=non_max_suppression)


def detect_head(model):
    """Detect head of a single-class model.

    Args:
        model: Detection model (an Ultralytics DetectionModel in evaluation
            mode).

    Returns:
        The head.

    Raises:
        ValueError: Unless the model is single-class with strides 8-32 (or
            4-32).
    """
    det = model.model[-1]
    strides = det.stride.tolist()
    if (
        det.nc != 1
        or getattr(model, "end2end", False)
        or strides not in DETECT_STRIDES
    ):
        raise ValueError(
            f"need a single-class v8 Detect model at strides {DETECT_STRIDES},"
            f" got nc {det.nc}, strides {strides}"
        )
    return det


def load_model(model_path, device="cpu"):
    """The run's final EMA model in fp32, evaluation mode, gradients off.

    Args:
        model_path: Path of the run's checkpoint (train/weights/last.pt).
        device: Torch device, e.g. "cuda:0" or "cpu".

    Returns:
        The model on `device`.
    """
    env.setup_ultralytics(paths.RUNS_ROOT)
    ckpt = torch.load(Path(model_path), map_location="cpu", weights_only=False)
    model = (ckpt.get("ema") or ckpt["model"]).float().eval()
    detect_head(model)
    for q in model.parameters():
        q.requires_grad_(False)
    return model.to(device)


@contextlib.contextmanager
def fp32_inference(device):
    """Context manager for fp32 inference on CUDA.

    TF32 off and cuDNN deterministic without benchmarking while it is active;
    the previous settings are restored afterwards. No effect on the CPU.

    Args:
        device: Torch device, e.g. "cuda:0" or "cpu".

    Yields:
        Nothing; used with `with`.
    """
    if torch.device(device).type != "cuda":
        yield
        return
    cudnn, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
    saved, matmul_tf32 = (
        (cudnn.allow_tf32, cudnn.deterministic, cudnn.benchmark),
        matmul.allow_tf32,
    )
    cudnn.allow_tf32, cudnn.deterministic, cudnn.benchmark = False, True, False
    if matmul_tf32:
        matmul.allow_tf32 = False
    try:
        yield
    finally:
        cudnn.allow_tf32, cudnn.deterministic, cudnn.benchmark = saved
        if matmul_tf32:
            matmul.allow_tf32 = True


def _to_tensor(canvas, dev):
    """BGR canvas to an RGB float tensor in [0, 1], batch of one."""
    return (
        torch.from_numpy(
            np.ascontiguousarray(canvas[..., ::-1].transpose(2, 0, 1))[None]
        )
        .to(dev)
        .float()
        / 255.0
    )


def _forward(model, canvas):
    """Evaluation forward of one canvas; raises on non-finite output."""
    y, raw = model(_to_tensor(canvas, next(model.parameters()).device))
    if y.shape[:2] != (1, 5) or not bool(torch.isfinite(y).all()):
        raise ValueError(
            f"model output {tuple(y.shape)} is not a finite single-class"
            " batch-1 output"
        )
    return y, raw


def _nms(y, conf, iou, max_det):
    """Ultralytics NMS of one output.

    Returns boxes with scores and the candidate count.
    """
    cand = int((y[0, 4] > conf).sum())
    det = _ul().non_max_suppression(
        y,
        conf_thres=conf,
        iou_thres=iou,
        classes=[0],
        max_det=max_det,
        max_nms=MAX_NMS,
    )[0]
    return det[:, :5].double().cpu().numpy(), dict(
        candidates=cand, max_nms_truncated=cand > MAX_NMS
    )


def _infer(model, img, conf=CONF, iou=IOU, max_det=MAX_DET):
    """Letterbox, forward and NMS of one input."""
    canvas, top, left = letterbox(img)
    info = dict(top=top, left=left, padded=[canvas.shape[1], canvas.shape[0]])
    with torch.inference_mode():
        y, _ = _forward(model, canvas)
        det, more = _nms(y, conf, iou, max_det)
        info.update(more)
    return det, info


def predict(model, img, conf=CONF, iou=IOU, max_det=MAX_DET):
    """Detections of one input.

    Args:
        model: Detection model (an Ultralytics DetectionModel in evaluation
            mode).
        img: Image, a BGR uint8 array (H, W, 3).
        conf: Confidence threshold of the NMS.
        iou: IoU threshold of the non-maximum suppression.
        max_det: Maximum number of detections per image.

    Returns:
        ((n, 5) array x1, y1, x2, y2, score on the canvas, dict with top, left,
        padded, candidates and max_nms_truncated).
    """
    return _infer(model, img, conf=conf, iou=iou, max_det=max_det)


def _rows(boxes):
    """Check an (n, 5) box array."""
    b = np.asarray(boxes, np.float64)
    if b.ndim != 2 or b.shape[1] != 5:
        raise ValueError(
            f"boxes must be (N, 5) [x1, y1, x2, y2, score], got {b.shape}"
        )
    return b


def nms_stable(boxes, iou=IOU, max_det=MAX_DET):
    """Greedy NMS in native pixels with a stable order.

    Rows by descending score, ties in the given order; a row is dropped when its
    IoU with a kept row exceeds the threshold.

    Args:
        boxes: Rows (n, 5) x1, y1, x2, y2, score.
        iou: IoU threshold of the non-maximum suppression.
        max_det: Maximum number of detections per image.

    Returns:
        Kept rows.
    """
    b = _rows(boxes)
    b = b[np.argsort(-b[:, 4], kind="stable")]
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    area = (x2 - x1) * (y2 - y1)
    alive, keep = np.ones(len(b), bool), []
    for i in range(len(b)):
        if not alive[i]:
            continue
        keep.append(i)
        if len(keep) == max_det:
            break
        r = slice(i + 1, None)
        inter = np.clip(
            np.minimum(x2[i], x2[r]) - np.maximum(x1[i], x1[r]), 0.0, None
        ) * np.clip(
            np.minimum(y2[i], y2[r]) - np.maximum(y1[i], y1[r]), 0.0, None
        )
        union = area[i] + area[r] - inter
        ov = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        alive[r] &= ov <= iou
    return b[keep]


def _gate_large(rows, s1x, thr):
    """Whether a box is at least thr px high at the 1x scale."""
    return (rows[:, 3] - rows[:, 1]) / s1x >= thr - GATE_EPS


def merge_gated(p1, pk, s1x, thr=GATE_PX):
    """Size-gated merge of a 2x pass with the 1x pass.

    Boxes under thr px high at the 1x scale come from the 2x pass, the others
    from the 1x pass; then nms_stable.

    Args:
        p1: Rows of the 1x pass.
        pk: Rows of the 2x pass.
        s1x: Native pixels per 1x-input pixel.
        thr: Height gate in 1x-input pixels (40).

    Returns:
        Merged rows.
    """
    p1, pk = _rows(p1), _rows(pk)
    return nms_stable(
        np.concatenate(
            [p1[_gate_large(p1, s1x, thr)], pk[~_gate_large(pk, s1x, thr)]]
        )
    )


def _save(path, arr):
    """Save an array as .npy, making the folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr, allow_pickle=False)


def _infer_frame(model, source, campaign, iid, out):
    """Run the three passes and the two merges on one frame and save them."""
    frame = FrameImages(source, campaign, iid)
    rows = {}
    for pid in STANDARD:
        p = PASSES[campaign][pid]
        det, info = predict(model, frame.get(pid))
        if (info["top"], info["left"], tuple(info["padded"])) != (
            p.top,
            p.left,
            p.padded,
        ):
            raise ValueError(
                f"{iid} {pid}: canvas {info} differs from the pass table"
            )
        rows[pid], _ = native_output(
            to_native(det, p.top, p.left, p.scale, p.size)
        )
        _save(out / pid / f"{iid}.npy", rows[pid])
    for mid, (_, k) in MERGES.items():
        _save(
            out / mid / f"{iid}.npy",
            merge_gated(rows["p1x"], rows[k], S1X[campaign]),
        )


def infer_run(run_dir, model_path, frames, source=None, device=None):
    """Inference of one trained run on its held-out frames.

    Writes <run_dir>/pred/<pass>/<image_id>.npy for the three passes and the two
    merges, and pred/manifest.json.

    Args:
        run_dir: Folder of one run (runs/<run_id>).
        model_path: Path of the run's checkpoint (train/weights/last.pt).
        frames: Held-out frame identifiers.
        source: Images of the frames (default: Source()).
        device: Torch device (default: cuda:0 if available, else cpu).

    Returns:
        The manifest.

    Raises:
        FileExistsError: If the run already has predictions.
        ValueError: If a held-out frame is a training frame.
    """
    source = source or Source()
    run_dir = Path(run_dir)
    data = json.loads((run_dir / "data" / "manifest.json").read_text())
    heldout = sorted(frames)
    if not heldout or set(heldout) & set(data["images"]):
        raise ValueError(
            "held-out frames must be non-empty and outside the training set:"
            f" {heldout}"
        )
    out, tmp = run_dir / "pred", run_dir / "pred.tmp"
    if out.exists():
        raise FileExistsError(f"{out} exists; predictions are written once")
    if tmp.exists():
        shutil.rmtree(tmp)
    device = torch.device(
        device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    model = load_model(model_path, device)
    man = dict(
        run_id=data["run_id"],
        campaign=data["campaign"],
        arm=data["arm"],
        fold=data["fold"],
        seed=data["seed"],
        frames=heldout,
        device=str(device),
        passes={q: PASSES[data["campaign"]][q].chain for q in STANDARD},
        merges={
            q: dict(rule=r, passes=["p1x", k], gate_px_1x=GATE_PX)
            for q, (r, k) in MERGES.items()
        },
        nms=dict(conf=CONF, iou=IOU, max_det=MAX_DET),
        versions=env.version_guard(),
    )
    tmp.mkdir()
    try:
        with fp32_inference(device):
            for iid in heldout:
                _infer_frame(model, source, data["campaign"], iid, tmp)
        (tmp / "manifest.json").write_text(
            json.dumps(man, indent=1, sort_keys=True) + "\n"
        )
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    os.rename(tmp, out)
    return man


def load_pass(run_dir, pass_id, frames):
    """Predictions of one pass of a run.

    Args:
        run_dir: Folder of one run (runs/<run_id>).
        pass_id: Pass or merge: "p1x", "p2x", "ph2x", "g2x" or "gh2x".
        frames: Held-out frame identifiers.

    Returns:
        {image_id: (boxes (n, 4) native x1, y1, x2, y2, scores (n,))}.

    Raises:
        ValueError: For a malformed file.
    """
    out = {}
    for iid in sorted(frames):
        a = np.load(
            Path(run_dir) / "pred" / pass_id / f"{iid}.npy", allow_pickle=False
        )
        if a.dtype != np.float64 or a.ndim != 2 or a.shape[1] != 5:
            raise ValueError(
                f"{run_dir} {pass_id} {iid}: {a.dtype} {a.shape} is not an (n,"
                " 5) float64 array"
            )
        out[iid] = (a[:, :4].copy(), a[:, 4].copy())
    return out


class Source:
    """Images of a frame: its 1x input and its native frame."""

    def __init__(self, runs_root=None):
        """Images from the frames folder and the runs folder.

        Args:
            runs_root: Folder of the runs (default runs/ or $MT_RUNS_ROOT).
        """
        self.runs_root = Path(runs_root or paths.RUNS_ROOT)

    def p1x(self, campaign, image_id):
        """The 1x input of a frame.

        Args:
            campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p
                frames, three fields).
            image_id: Frame identifier, e.g. "T_A_r1a_f00642".

        Returns:
            BGR uint8 array.
        """
        return _read_png(
            yolo_data.input_image(campaign, image_id, self.runs_root),
            PASSES[campaign]["p1x"].size,
        )

    def native(self, campaign, image_id):
        """The native frame.

        Args:
            campaign: Campaign: "T" (8K frames, seven fields) or "W" (1080p
                frames, three fields).
            image_id: Frame identifier, e.g. "T_A_r1a_f00642".

        Returns:
            BGR uint8 array.
        """
        return _read_png(yolo_data.native_path(image_id), NATIVE[campaign])
