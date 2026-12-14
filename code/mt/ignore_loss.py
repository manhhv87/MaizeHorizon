"""Detection loss with ignore regions for Ultralytics YOLO.

Class-1 boxes of the training labels are ignore regions. They are excluded from
the task-aligned assignment, so they yield no target, and the classification
loss of every unassigned anchor whose centre lies inside an ignore box is set to
zero. Assigned anchors, the box losses and the loss normaliser are unchanged.
"""

import torch

from mt import env

EPS = 1 / 64
_CHUNK = 1 << 22


def anchors_in_boxes(anc_xy, ign_by_image, eps=EPS, grid=None):
    """Which anchor centres lie inside an image's ignore boxes.

    An anchor is inside a box when x1 - eps <= x < x2 - eps and y1 - eps <= y <
    y2 - eps (pixels).

    Args:
        anc_xy: Anchor centres (A, 2) in pixels.
        ign_by_image: Ignore boxes of each image.
        eps: Tolerance in pixels.
        grid: Optional chunking of the anchors.

    Returns:
        bool tensor (batch, A).
    """
    a = anc_xy.to(torch.float64)
    if isinstance(ign_by_image, torch.Tensor):
        boxes = ign_by_image.to(device=a.device, dtype=torch.float64)
    else:
        boxes = torch.nn.utils.rnn.pad_sequence(
            [
                b.to(device=a.device, dtype=torch.float64).reshape(-1, 4)
                for b in ign_by_image
            ],
            batch_first=True,
        )
    with torch.autocast(device_type=a.device.type, enabled=False):
        return (
            _in_boxes_broadcast(a, boxes, eps)
            if grid is None
            else _in_boxes_grid(a, boxes, eps, grid)
        )


def _in_boxes_broadcast(a, boxes, eps):
    """anchors_in_boxes by broadcasting."""
    nb, n, _ = boxes.shape
    out = torch.zeros(nb, a.shape[0], dtype=torch.bool, device=a.device)
    x, y = a[:, 0], a[:, 1]
    step = max(1, _CHUNK // max(1, a.shape[0]))
    for b in range(nb):
        for k in range(0, n, step):
            bx = boxes[b, k : k + step] - eps
            out[b] |= (
                (x >= bx[:, 0:1])
                & (x < bx[:, 2:3])
                & (y >= bx[:, 1:2])
                & (y < bx[:, 3:4])
            ).any(0)
    return out


def _in_boxes_grid(a, boxes, eps, grid):
    """anchors_in_boxes in chunks of anchors."""
    x1, y1, x2, y2 = (boxes[..., c : c + 1] - eps for c in range(4))
    outs, start = [], 0
    for h, w in grid:
        level = a[start : start + h * w]
        xs, ys = level[:w, 0], level[::w, 1]
        if level.shape[0] != h * w or not torch.equal(
            level,
            torch.stack(torch.meshgrid(xs, ys, indexing="xy"), -1).reshape(
                -1, 2
            ),
        ):
            raise ValueError(
                "anchor centres are not in make_anchors layout for the given"
                " grid"
            )
        cols = ((xs >= x1) & (xs < x2)).to(torch.float32)
        rows = ((ys >= y1) & (ys < y2)).to(torch.float32)
        outs.append(
            (torch.bmm(rows.transpose(1, 2), cols) > 0).reshape(
                boxes.shape[0], h * w
            )
        )
        start += h * w
    if start != a.shape[0]:
        raise ValueError(
            f"grid {grid} covers {start} anchors, anc_xy has {a.shape[0]}"
        )
    return torch.cat(outs, 1)


class _IgnoreAwareLoss:
    """v8 detection loss with ignore boxes."""

    def __init__(self, model, tal_topk=10, tal_topk2=None):
        """Loss of a model.

        The ignore hook needs Ultralytics' assigner and BCE.
        """
        super().__init__(model, tal_topk, tal_topk2)
        if self.nc != 1:
            raise ValueError(
                "IgnoreAwareLoss needs a single-class model, got nc ="
                f" {self.nc}"
            )
        self._assigner_impl, self.assigner = self.assigner, self._assign_capture
        self._bce_impl, self.bce = self.bce, self._masked_bce
        self._clear()

    def _clear(self):
        """Forget the boxes of the last batch."""
        self._ign = self._grid = self._fg = self._anc = None
        self._calls = [0, 0]

    def get_assigned_targets_and_loss(self, preds, batch):
        """Stock loss on plant boxes; ignore boxes are kept for the BCE."""
        cls = batch["cls"].view(-1)
        if not bool(((cls == 0) | (cls == 1)).all()):
            raise ValueError("label classes must be 0 (plant) or 1 (ignore)")
        ign = cls == 1
        feats = preds["feats"]
        imgsz = (
            torch.tensor(
                feats[0].shape[2:],
                device=self.device,
                dtype=preds["scores"].dtype,
            )
            * self.stride[0]
        )
        rows = torch.cat(
            (
                batch["batch_idx"].view(-1, 1),
                batch["cls"].view(-1, 1),
                batch["bboxes"],
            ),
            1,
        )[ign]
        self._ign = self.preprocess(
            rows.to(self.device), feats[0].shape[0], imgsz[[1, 0, 1, 0]]
        )[..., 1:5]
        self._grid = [tuple(f.shape[2:]) for f in feats]
        plants = {
            **batch,
            "batch_idx": batch["batch_idx"][~ign],
            "cls": batch["cls"][~ign],
            "bboxes": batch["bboxes"][~ign],
        }
        try:
            out = super().get_assigned_targets_and_loss(preds, plants)
            if self._calls != [1, 1]:
                raise AssertionError(
                    f"loss path called the assigner {self._calls[0]} and the"
                    f" BCE {self._calls[1]} times; the ignore hook needs"
                    " exactly one call of each"
                )
        finally:
            self._clear()
        return out

    def _assign_capture(
        self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt
    ):
        """Stock assignment; records which anchors were assigned."""
        rows = [max(1, int(k)) for k in mask_gt.sum((1, 2)).tolist()]
        parts = [
            self._assigner_impl(
                pd_scores[b : b + 1],
                pd_bboxes[b : b + 1],
                anc_points,
                gt_labels[b : b + 1, :k],
                gt_bboxes[b : b + 1, :k],
                mask_gt[b : b + 1, :k],
            )
            for b, k in enumerate(rows)
        ]
        out = tuple(torch.cat(t) for t in zip(*parts))
        self._fg, self._anc = out[3].bool(), anc_points
        self._calls[0] += 1
        return out

    def _masked_bce(self, pred_scores, target_scores):
        """BCE with the unassigned anchors inside ignore boxes zeroed."""
        loss = self._bce_impl(pred_scores, target_scores)
        ignored = (
            anchors_in_boxes(self._anc, self._ign, EPS, grid=self._grid)
            & ~self._fg
        )
        self._calls[1] += 1
        # Zero the classification loss of unassigned anchors whose centre lies
        # in an ignore box.
        return loss * (~ignored).unsqueeze(-1).to(loss.dtype)


class _IgnoreDetectionModel:
    """DetectionModel whose criterion is the ignore-aware loss."""

    def __init__(self, cfg, ch=3, nc=1, verbose=True):
        """Single-class model."""
        if nc != 1:
            raise ValueError(f"the ignore model is single-class, got nc = {nc}")
        super().__init__(cfg, ch=ch, nc=nc, verbose=verbose)
        if self.model[-1].nc != 1 or self.end2end:
            raise ValueError(
                "the ignore model needs a single-class, non-end-to-end Detect"
                " head"
            )

    def init_criterion(self):
        """The ignore-aware loss."""
        return IgnoreAwareLoss(self)


def _build():
    """Compose the ignore-aware classes once Ultralytics is isolated."""
    if "IgnoreDetectionModel" in globals():
        return
    env.assert_network_guard()
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.loss import v8DetectionLoss

    for name, mixin, base in (
        ("IgnoreAwareLoss", _IgnoreAwareLoss, v8DetectionLoss),
        ("IgnoreDetectionModel", _IgnoreDetectionModel, DetectionModel),
    ):
        globals()[name] = type(
            name,
            (mixin, base),
            {"__module__": __name__, "__doc__": mixin.__doc__},
        )


def __getattr__(name):
    """The composed classes, built on first access."""
    if name in ("IgnoreAwareLoss", "IgnoreDetectionModel"):
        _build()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
