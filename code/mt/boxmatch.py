"""Box helpers of the label code.

IoU of two boxes, one-to-one matching of marks (most pairs first, then the
largest total IoU), point-in-box tests, image zones and the far-band edge
between strip centres.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def band_row_at(B, W, x):
    """Row of the far-band edge at image column x.

    The edge rows are given at the strip centres (j + 1/2) W / n and
    interpolated linearly between them; beyond the outer centres the edge is
    constant.

    Args:
        B: Edge rows at the strip centres (native pixels).
        W: Image width in native pixels.
        x: Column (native pixels).

    Returns:
        Edge row at x.
    """
    n = len(B)
    cx = np.array([(j + 0.5) * W / n for j in range(n)])
    return float(np.interp(x, cx, B))


def zone(m, H):
    """Image zone of a mark by the row of its base.

    Args:
        m: A mark with a "base" point.
        H: Image height in pixels.

    Returns:
        "near" (lowest 40 % of the image), "mid" or "far" (top 30 %).
    """
    y = m["base"][1]
    return "near" if y >= 0.6 * H else ("mid" if y >= 0.3 * H else "far")


def iou(a, b):
    """Intersection over union of two boxes.

    Args:
        a: First box [x1, y1, x2, y2].
        b: Second box [x1, y1, x2, y2].

    Returns:
        IoU, 0 when the union is empty.
    """
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def in_boxes(p, boxes):
    """Whether a point lies in any of the boxes (borders included).

    Args:
        p: Point (x, y).
        boxes: Boxes [x1, y1, x2, y2].

    Returns:
        True if the point is in a box.
    """
    return any(b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3] for b in boxes)


def match(ma, mb, thr=0.3):
    """One-to-one matching of two sets of marks at IoU >= thr.

    Most pairs first, then the largest total IoU (Hungarian assignment on
    weights n_a + n_b + IoU). Pairs below the threshold get weight 0, so they
    never displace a valid pair.

    Args:
        ma: First marks, each a dict with a "box".
        mb: Second marks, each a dict with a "box".
        thr: IoU threshold.

    Returns:
        List of (i, j, IoU) for the matched pairs.
    """
    if not ma or not mb:
        return []
    M = np.array([[iou(a["box"], b["box"]) for b in mb] for a in ma])
    Wt = np.where(M >= thr, len(ma) + len(mb) + M, 0.0)
    r, c = linear_sum_assignment(-Wt)
    return [(i, j, float(M[i, j])) for i, j in zip(r, c) if M[i, j] >= thr]
