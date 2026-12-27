"""Exact rational model of scale-adaptive high-IoU box refinement.

Inspired by AlignDet (arXiv:2612.39426).  Only the abstract was read;
this module formalises its own stylised population.  Every quantity is
a ``fractions.Fraction`` (stdlib only), so all reported numbers are
exact for the stated model.
"""

from fractions import Fraction
from itertools import product

F = Fraction

SCALES = (2, 4, 8, 16, 32)
# Stylised scale mixture (small objects are not rare).
WEIGHTS = (F(1, 10), F(1, 5), F(3, 10), F(1, 4), F(3, 20))

IOU50 = F(1, 2)
IOU75 = F(3, 4)
COCO_THRESHOLDS = tuple(F(t, 20) for t in range(10, 20))  # .50:.05:.95


def box_iou(gt, pred):
    """IoU of axis-aligned boxes ``(x0, y0, x1, y1)`` with Fraction coords."""
    ix = max(F(0), min(gt[2], pred[2]) - max(gt[0], pred[0]))
    iy = max(F(0), min(gt[3], pred[3]) - max(gt[1], pred[1]))
    inter = ix * iy
    area_gt = (gt[2] - gt[0]) * (gt[3] - gt[1])
    area_pred = (pred[2] - pred[0]) * (pred[3] - pred[1])
    return inter / (area_gt + area_pred - inter)


def shifted_square_iou(side, dx, dy):
    """Square GT of ``side``; same-size prediction shifted by (dx, dy)."""
    s = F(side)
    return box_iou((F(0), F(0), s, s), (dx, dy, s + dx, s + dy))


def centred_iou(side, width, height, dx=F(0), dy=F(0)):
    """Square GT; prediction of ``width`` x ``height`` centred (plus shift)."""
    s = F(side)
    cx, cy = s / 2 + dx, s / 2 + dy
    return box_iou(
        (F(0), F(0), s, s),
        (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2),
    )


def scaled_iou(k):
    """Centred square scaled by factor k on both sides: min(k, 1/k)^2."""
    k = F(k)
    return min(k, 1 / k) ** 2


def aspect_iou(t):
    """Area-preserving aspect distortion w = s*t, h = s/t (t >= 1).

    IoU = 1 / (2t - 1) exactly.
    """
    t = F(t)
    if t < 1:
        t = 1 / t
    return 1 / (2 * t - 1)


def rectangle_shift_iou(width, height, dx, dy):
    """Rectangle GT; same-size prediction shifted by (dx, dy)."""
    w, h = F(width), F(height)
    return box_iou((F(0), F(0), w, h), (dx, dy, w + dx, h + dy))


def max_shift_grid(side, threshold, axes=2, denominator=1000):
    """Largest shift e = m/denominator (both axes, or one) passing IoU.

    Exact rational search on a grid; no square roots involved.
    """
    s = F(side)
    best = F(0)
    for m in range(denominator + 1):
        e = F(m, denominator) * s
        iou = shifted_square_iou(s, e, e if axes == 2 else F(0))
        if iou >= threshold:
            best = e
        else:
            break
    return best


def population_metrics(error_fn):
    """Weighted metrics when every scale gets centre error error_fn(s)
    on both axes.  Returns dict of exact Fractions."""
    ious = [shifted_square_iou(s, error_fn(s), error_fn(s)) for s in SCALES]
    return {
        "ious": ious,
        "mean_iou": sum(w * v for w, v in zip(WEIGHTS, ious)),
        "pass50": sum(w for w, v in zip(WEIGHTS, ious) if v >= IOU50),
        "pass75": sum(w for w, v in zip(WEIGHTS, ious) if v >= IOU75),
        "threshold_avg_pass": sum(
            sum(w for w, v in zip(WEIGHTS, ious) if v >= t)
            for t in COCO_THRESHOLDS
        )
        / len(COCO_THRESHOLDS),
    }


def quantization_metrics(side, step, phases=4):
    """Centre snapped to a grid of ``step``: census of ``phases`` equally
    spaced phases per axis inside one cell (errors in [-step/2, step/2)).
    Returns (mean IoU, pass50 rate, pass75 rate) exact."""
    s, g = F(side), F(step)
    offsets = [g * F(2 * i + 1, 2 * phases) - g / 2 for i in range(phases)]
    vals = [shifted_square_iou(s, x, y) for x in offsets for y in offsets]
    n = len(vals)
    return (
        sum(vals) / n,
        F(sum(1 for v in vals if v >= IOU50), n),
        F(sum(1 for v in vals if v >= IOU75), n),
    )


def quantization_population(step_fn):
    rows = [quantization_metrics(s, step_fn(s)) for s in SCALES]
    return rows, tuple(
        sum(w * r[i] for w, r in zip(WEIGHTS, rows)) for i in range(3)
    )


def cascade_errors(e0, stages, contraction, floor):
    """e_{n+1} = contraction * e_n + floor; returns errors stage 0..stages."""
    e, out = F(e0), [F(e0)]
    for _ in range(stages):
        e = contraction * e + floor
        out.append(e)
    return out


def cascade_fixed_point(contraction, floor):
    return floor / (1 - contraction)


def stages_to_pass(side, e0, contraction, floor, threshold=IOU75, cap=64):
    """First stage whose IoU passes ``threshold``; None if never (cap)."""
    e = F(e0)
    for stage in range(cap + 1):
        if shifted_square_iou(side, e, e) >= threshold:
            return stage
        e = contraction * e + floor
    return None


def ap_at_threshold(ious, threshold, total_gt=None):
    """All-point AP for detections already sorted by descending score.

    Each detection matches a distinct GT iff its IoU >= threshold
    (stylised: no duplicate matching).  AP = sum of precision at each
    true positive / total_gt.
    """
    total = total_gt if total_gt is not None else len(ious)
    tp, total_prec = 0, F(0)
    for rank, v in enumerate(ious, 1):
        if v >= threshold:
            tp += 1
            total_prec += F(tp, rank)
    return total_prec / total


def mean_ap(ious, total_gt=None):
    return sum(ap_at_threshold(ious, t, total_gt) for t in COCO_THRESHOLDS) / len(
        COCO_THRESHOLDS
    )


# Refinement levels purchasable per scale: (cost, absolute centre error).
LEVELS = ((0, F(1)), (1, F(3, 4)), (3, F(1, 2)), (6, F(1, 4)))


def allocation_metrics(combo):
    """(pass75, mean IoU) for a tuple of level indices, one per scale."""
    ious = [
        shifted_square_iou(s, LEVELS[c][1], LEVELS[c][1])
        for s, c in zip(SCALES, combo)
    ]
    return (
        sum(w for w, v in zip(WEIGHTS, ious) if v >= IOU75),
        sum(w * v for w, v in zip(WEIGHTS, ious)),
    )


def optimal_allocation(budget):
    """Exact DP over scales x budget maximising (pass75, mean IoU).

    Returns (combo, spent, pass75, mean_iou).  Verified against brute
    force over all 4^5 combos in the tests.
    """
    # dp[cost] = (pass75, mean_iou, combo) after processing some scales.
    dp = {0: (F(0), F(0), ())}
    for idx, s in enumerate(SCALES):
        nxt = {}
        for spent, (p75, mean, combo) in dp.items():
            for lvl, (cost, err) in enumerate(LEVELS):
                total = spent + cost
                if total > budget:
                    continue
                v = shifted_square_iou(s, err, err)
                cand = (
                    p75 + (WEIGHTS[idx] if v >= IOU75 else F(0)),
                    mean + WEIGHTS[idx] * v,
                    combo + (lvl,),
                )
                if total not in nxt or cand[:2] > nxt[total][:2]:
                    nxt[total] = cand
        dp = nxt
    spent, (p75, mean, combo) = max(dp.items(), key=lambda kv: kv[1][:2])
    return combo, spent, p75, mean


def greedy_allocation(budget):
    """Myopic greedy: repeatedly buy the increment with best immediate
    pass75 gain per cost; stop when no increment gains anything."""
    combo = [0] * len(SCALES)
    spent = 0
    while True:
        best = None
        base = allocation_metrics(tuple(combo))[0]
        for i in range(len(SCALES)):
            if combo[i] >= len(LEVELS) - 1:
                continue
            dc = LEVELS[combo[i] + 1][0] - LEVELS[combo[i]][0]
            if spent + dc > budget:
                continue
            trial = list(combo)
            trial[i] += 1
            gain = allocation_metrics(tuple(trial))[0] - base
            key = (gain / dc, gain, -dc)
            if best is None or key > best[0]:
                best = (key, i, dc)
        if best is None or best[0][1] == 0:
            break
        combo[best[1]] += 1
        spent += best[2]
    return tuple(combo), spent


def routing_metrics(p_correct, correct_err_ratio=F(1, 16), wrong_err_ratio=F(1, 4)):
    """Scale-adaptive expert: correct routing gives relative error
    ``correct_err_ratio`` of side, wrong routing ``wrong_err_ratio``.
    Scale-invariant, so evaluate at side 1."""
    good = shifted_square_iou(1, correct_err_ratio, correct_err_ratio)
    bad = shifted_square_iou(1, wrong_err_ratio, wrong_err_ratio)
    return {
        "mean_iou": p_correct * good + (1 - p_correct) * bad,
        "pass75": p_correct if good >= IOU75 and bad < IOU75 else None,
        "good_iou": good,
        "bad_iou": bad,
    }


def min_misroute_for_balance(loads):
    """Minimum fraction of proposals that must be routed away from their
    natural expert to make every expert load exactly 1/len(loads):
    half the L1 distance to uniform (total variation)."""
    target = F(1, len(loads))
    return sum(abs(x - target) for x in loads) / 2


def combined_error_census():
    """81-combination census: dx, dy in {0, s/16, s/8}, scale factor in
    {7/8, 1, 9/8}, aspect t in {1, 7/6, 4/3} at side 8."""
    s = F(8)
    vals = []
    for dx, dy, k, t in product(
        (F(0), F(1, 16), F(1, 8)),
        (F(0), F(1, 16), F(1, 8)),
        (F(7, 8), F(1), F(9, 8)),
        (F(1), F(7, 6), F(4, 3)),
    ):
        vals.append(centred_iou(s, s * k * t, s * k / t, dx * s, dy * s))
    return vals
