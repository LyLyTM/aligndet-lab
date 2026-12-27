"""Print the 10 exact benchmark tables for aligndet-lab.

Run: python3 benchmarks/run_benchmarks.py
All values are exact Fractions from the stylised model in
aligndet/model.py; decimals are rounded only for display.
"""

import os
import sys
from fractions import Fraction as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from aligndet.model import (
    IOU50,
    IOU75,
    SCALES,
    WEIGHTS,
    ap_at_threshold,
    aspect_iou,
    cascade_errors,
    cascade_fixed_point,
    combined_error_census,
    greedy_allocation,
    max_shift_grid,
    mean_ap,
    min_misroute_for_balance,
    optimal_allocation,
    population_metrics,
    quantization_population,
    rectangle_shift_iou,
    routing_metrics,
    scaled_iou,
    shifted_square_iou,
    stages_to_pass,
)


def d(x):
    return f"{float(x):.4f}"


def table1_absolute_vs_relative():
    print("== 1. Absolute vs relative centre error (both axes) ==")
    print("side  IoU(e=1)  IoU(e=1/2)  IoU(e=s/8)  IoU(e=s/16)")
    for s in SCALES:
        print(
            s,
            d(shifted_square_iou(s, F(1), F(1))),
            d(shifted_square_iou(s, F(1, 2), F(1, 2))),
            d(shifted_square_iou(s, F(s, 8), F(s, 8))),
            d(shifted_square_iou(s, F(s, 16), F(s, 16))),
        )
    for name, fn in [
        ("abs e=1", lambda s: F(1)),
        ("abs e=1/2", lambda s: F(1, 2)),
        ("rel e=s/8", lambda s: F(s, 8)),
        ("rel e=s/16", lambda s: F(s, 16)),
        ("hybrid max(1/4,s/16)", lambda s: max(F(1, 4), F(s, 16))),
    ]:
        m = population_metrics(fn)
        print(
            name,
            "meanIoU", d(m["mean_iou"]),
            "pass50", m["pass50"],
            "pass75", m["pass75"],
            "thrAvgPass", d(m["threshold_avg_pass"]),
        )


def table2_tolerances():
    print("\n== 2. Error tolerances (exact grid search, side 8) ==")
    for axes in (1, 2):
        for thr in (IOU50, IOU75):
            e = max_shift_grid(8, thr, axes=axes)
            print(f"shift {axes} axis/axes IoU>={thr}: e_max={e} = {d(e / 8)} of side")
    for k in (F(7, 8), F(9, 8), F(4, 5), F(5, 4)):
        print(f"scale factor {k}: IoU={scaled_iou(k)} = {d(scaled_iou(k))}")
    for t in (F(7, 6), F(4, 3), F(3, 2), F(2)):
        print(f"aspect t={t}: IoU={aspect_iou(t)} = {d(aspect_iou(t))}")


def table3_quantization():
    print("\n== 3. Grid quantization (neck stride / head step), phase census ==")
    for name, fn in [
        ("shared g=4", lambda s: F(4)),
        ("shared g=2", lambda s: F(2)),
        ("shared g=1", lambda s: F(1)),
        ("adaptive g=s/4", lambda s: F(s, 4)),
        ("adaptive g=s/8", lambda s: F(s, 8)),
        ("hybrid g=min(1,s/8)", lambda s: min(F(1), F(s, 8))),
    ]:
        rows, pop = quantization_population(fn)
        print(
            name,
            "per-scale pass75", [str(r[2]) for r in rows],
            "pop meanIoU", d(pop[0]), "pass50", pop[1], "pass75", pop[2],
        )


def table4_cascade():
    print("\n== 4. Cascade stages with an error floor e' = r*e + q ==")
    for name, r, qfn in [
        ("shared r=1/2 q=1/2", F(1, 2), lambda s: F(1, 2)),
        ("shared r=1/2 q=1/4", F(1, 2), lambda s: F(1, 4)),
        ("expert r=1/2 q=s/32", F(1, 2), lambda s: F(s, 32)),
        ("expert r=1/4 q=s/32", F(1, 4), lambda s: F(s, 32)),
        ("expert r=3/4 q=s/64", F(3, 4), lambda s: F(s, 64)),
    ]:
        stages = [
            stages_to_pass(s, F(s, 2), r, qfn(s)) for s in SCALES
        ]
        print(name, "stages to IoU>=3/4 per scale", stages)
    errs = cascade_errors(F(1, 2), 6, F(1, 2), F(1, 32))
    print("expert r=1/2 relative errors:", [str(e) for e in errs])
    print("fixed points: shared q=1/2 ->", cascade_fixed_point(F(1, 2), F(1, 2)),
          "; expert q=s/32 -> s/16")


def table5_allocation():
    print("\n== 5. Refinement-budget allocation across scales (exact DP) ==")
    print("levels (cost, abs error): (0,1) (1,3/4) (3,1/2) (6,1/4); weights", WEIGHTS)
    for budget in (0, 1, 2, 3, 5, 6, 9, 12, 15):
        combo, spent, p75, mean = optimal_allocation(budget)
        print(
            f"budget {budget}: levels {combo} spent {spent} "
            f"pass75 {p75} meanIoU {d(mean)}"
        )
    for budget in (2, 5, 9):
        combo, spent = greedy_allocation(budget)
        print(f"myopic greedy budget {budget}: levels {combo} spent {spent}")


def table6_routing():
    print("\n== 6. Expert routing accuracy (correct e=s/16, wrong e=s/4) ==")
    for p in (F(1), F(9, 10), F(3, 4), F(7, 10), F(1, 2), F(1, 4)):
        m = routing_metrics(p)
        print(f"p_correct {p}: meanIoU {d(m['mean_iou'])} pass75 {m['pass75']}")
    shared = population_metrics(lambda s: F(1, 2))
    print("capacity-matched shared head (e=1/2 everywhere) pass75", shared["pass75"],
          "meanIoU", d(shared["mean_iou"]))


def table7_load_balance():
    print("\n== 7. Load balancing vs natural scale distribution ==")
    loads = (WEIGHTS[0] + WEIGHTS[1], WEIGHTS[2], WEIGHTS[3], WEIGHTS[4])
    print("natural expert loads (bins 2-4, 8, 16, 32):", loads)
    print("min misrouted fraction for perfect balance:",
          min_misroute_for_balance(loads))
    print("collapsed (all to one expert) min misroute:",
          min_misroute_for_balance((F(1), F(0), F(0), F(0))))
    cap = F(1, 4)
    print("overflow above capacity 1/4 per expert:",
          sum(max(F(0), x - cap) for x in loads))


def table8_aspect():
    print("\n== 8. Aspect ratio at fixed area 64, shift (1,1) ==")
    for t in (1, 2, 4, 8):
        w, h = F(8 * t), F(8, t)
        print(f"aspect {t}: box {w}x{h} IoU {rectangle_shift_iou(w, h, F(1), F(1))}"
              f" = {d(rectangle_shift_iou(w, h, F(1), F(1)))}")
    print("shift (0,1) only:", [
        str(rectangle_shift_iou(F(8 * t), F(8, t), F(0), F(1))) for t in (1, 2, 4, 8)
    ])


def table9_ap_ranking():
    print("\n== 9. Score-ranked AP: refinement vs score order (10 GT) ==")
    base = [F(9, 10), F(17, 20), F(4, 5), F(3, 4), F(7, 10),
            F(13, 20), F(3, 5), F(11, 20), F(1, 2), F(9, 20)]
    refined = [min(F(19, 20), v + F(1, 10)) for v in base]
    order = [0, 2, 1, 4, 3, 6, 5, 8, 7, 9]
    for name, vals in [
        ("base", base),
        ("refined +1/10 IoU", refined),
        ("base, score order shuffled", [base[i] for i in order]),
        ("refined, score order shuffled", [refined[i] for i in order]),
    ]:
        print(name, "AP50", ap_at_threshold(vals, IOU50),
              "AP75", ap_at_threshold(vals, IOU75),
              "meanAP", d(mean_ap(vals)))


def table10_combined_census():
    print("\n== 10. Combined error census (81 combos, side 8) ==")
    vals = combined_error_census()
    print("mean IoU", d(sum(vals) / len(vals)),
          "pass50", f"{sum(1 for v in vals if v >= IOU50)}/81",
          "pass75", f"{sum(1 for v in vals if v >= IOU75)}/81")
    print("single-factor IoU from perfect: shift s/16 both axes",
          shifted_square_iou(1, F(1, 16), F(1, 16)),
          "; scale 9/8", scaled_iou(F(9, 8)),
          "; aspect 7/6", aspect_iou(F(7, 6)))


if __name__ == "__main__":
    table1_absolute_vs_relative()
    table2_tolerances()
    table3_quantization()
    table4_cascade()
    table5_allocation()
    table6_routing()
    table7_load_balance()
    table8_aspect()
    table9_ap_ranking()
    table10_combined_census()
