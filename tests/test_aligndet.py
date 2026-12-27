import unittest
from fractions import Fraction as F
from itertools import product

from aligndet.model import (
    IOU50,
    IOU75,
    LEVELS,
    SCALES,
    WEIGHTS,
    allocation_metrics,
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
    quantization_metrics,
    quantization_population,
    rectangle_shift_iou,
    routing_metrics,
    scaled_iou,
    shifted_square_iou,
    stages_to_pass,
)


class TestIouGeometry(unittest.TestCase):
    def test_absolute_error_kills_small_objects(self):
        self.assertEqual(shifted_square_iou(2, F(1), F(1)), F(1, 7))
        self.assertEqual(shifted_square_iou(4, F(1), F(1)), F(9, 23))
        self.assertEqual(shifted_square_iou(8, F(1), F(1)), F(49, 79))
        self.assertEqual(shifted_square_iou(16, F(1), F(1)), F(225, 287))

    def test_relative_error_is_scale_invariant(self):
        for s in SCALES:
            self.assertEqual(shifted_square_iou(s, F(s, 8), F(s, 8)), F(49, 79))
            self.assertEqual(shifted_square_iou(s, F(s, 16), F(s, 16)), F(225, 287))

    def test_one_axis_shift_formula(self):
        # IoU = (s-e)/(s+e)
        self.assertEqual(shifted_square_iou(8, F(1), F(0)), F(7, 9))
        self.assertEqual(shifted_square_iou(8, F(8, 7), F(0)), IOU75)
        self.assertEqual(shifted_square_iou(8, F(8, 3), F(0)), IOU50)

    def test_tolerances_grid(self):
        self.assertEqual(max_shift_grid(8, IOU75, axes=2), F(74, 125))
        self.assertEqual(max_shift_grid(8, IOU50, axes=2), F(183, 125))
        self.assertEqual(max_shift_grid(8, IOU75, axes=1), F(142, 125))

    def test_scale_and_aspect(self):
        self.assertEqual(scaled_iou(F(9, 8)), F(64, 81))
        self.assertEqual(scaled_iou(F(7, 8)), F(49, 64))
        self.assertEqual(scaled_iou(F(5, 4)), scaled_iou(F(4, 5)))
        self.assertEqual(aspect_iou(F(7, 6)), IOU75)
        self.assertEqual(aspect_iou(F(3, 2)), IOU50)
        self.assertEqual(aspect_iou(F(2)), F(1, 3))

    def test_aspect_fixed_area_shift(self):
        self.assertEqual(rectangle_shift_iou(8, 8, F(1), F(1)), F(49, 79))
        self.assertEqual(rectangle_shift_iou(16, 4, F(1), F(1)), F(45, 83))
        self.assertEqual(rectangle_shift_iou(32, 2, F(1), F(1)), F(31, 97))
        self.assertEqual(rectangle_shift_iou(64, 1, F(1), F(1)), F(0))


class TestPopulation(unittest.TestCase):
    def test_weights_sum_to_one(self):
        self.assertEqual(sum(WEIGHTS), F(1))

    def test_absolute_population(self):
        m = population_metrics(lambda s: F(1))
        self.assertEqual(m["pass50"], F(7, 10))
        self.assertEqual(m["pass75"], F(2, 5))
        self.assertEqual(m["threshold_avg_pass"], F(9, 25))

    def test_relative_population(self):
        m8 = population_metrics(lambda s: F(s, 8))
        self.assertEqual((m8["pass50"], m8["pass75"]), (F(1), F(0)))
        m16 = population_metrics(lambda s: F(s, 16))
        self.assertEqual((m16["pass50"], m16["pass75"]), (F(1), F(1)))
        self.assertEqual(m16["threshold_avg_pass"], F(3, 5))

    def test_hybrid_floor_leaves_smallest_behind(self):
        m = population_metrics(lambda s: max(F(1, 4), F(s, 16)))
        self.assertEqual(m["pass75"], F(9, 10))
        self.assertEqual(m["ious"][0], F(49, 79))


class TestQuantization(unittest.TestCase):
    def test_shared_grid_population(self):
        _, pop4 = quantization_population(lambda s: F(4))
        self.assertEqual(pop4[1:], (F(27, 40), F(33, 80)))
        _, pop1 = quantization_population(lambda s: F(1))
        self.assertEqual(pop1[1:], (F(39, 40), F(7, 8)))

    def test_adaptive_grid_scale_invariant(self):
        rows, pop = quantization_population(lambda s: F(s, 4))
        self.assertTrue(all(r[2] == F(3, 4) for r in rows))
        self.assertEqual(pop[2], F(3, 4))
        _, pop8 = quantization_population(lambda s: F(s, 8))
        self.assertEqual(pop8[1:], (F(1), F(1)))

    def test_coarse_adaptive_loses_to_fine_shared(self):
        # g = s/4 everywhere is worse on pass75 than shared g = 1.
        _, adaptive = quantization_population(lambda s: F(s, 4))
        _, shared = quantization_population(lambda s: F(1))
        self.assertLess(adaptive[2], shared[2])

    def test_quantization_single_scale(self):
        mean, p50, p75 = quantization_metrics(2, F(4))
        self.assertEqual((p50, p75), (F(0), F(0)))
        self.assertLess(mean, F(1, 5))


class TestCascade(unittest.TestCase):
    def test_fixed_points(self):
        self.assertEqual(cascade_fixed_point(F(1, 2), F(1, 2)), F(1))
        self.assertEqual(cascade_fixed_point(F(1, 2), F(1, 32)), F(1, 16))

    def test_shared_floor_never_passes_small(self):
        stages = [stages_to_pass(s, F(s, 2), F(1, 2), F(1, 2)) for s in SCALES]
        self.assertEqual(stages, [None, None, None, 6, 4])

    def test_expert_floor_uniform_stages(self):
        stages = [stages_to_pass(s, F(s, 2), F(1, 2), F(s, 32)) for s in SCALES]
        self.assertEqual(stages, [6] * 5)
        stages_fast = [stages_to_pass(s, F(s, 2), F(1, 4), F(s, 32)) for s in SCALES]
        self.assertEqual(stages_fast, [2] * 5)

    def test_slow_contraction_needs_many_stages(self):
        self.assertEqual(stages_to_pass(8, F(4), F(3, 4), F(8, 64)), 13)

    def test_cascade_error_sequence(self):
        errs = cascade_errors(F(1, 2), 3, F(1, 2), F(1, 32))
        self.assertEqual(errs, [F(1, 2), F(9, 32), F(11, 64), F(15, 128)])


class TestAllocation(unittest.TestCase):
    def test_dp_matches_brute_force(self):
        for budget in range(0, 16):
            combo, spent, p75, mean = optimal_allocation(budget)
            best = max(
                (allocation_metrics(c)[0], allocation_metrics(c)[1])
                for c in product(range(len(LEVELS)), repeat=len(SCALES))
                if sum(LEVELS[x][0] for x in c) <= budget
            )
            self.assertEqual((p75, mean), best, f"budget {budget}")
            self.assertLessEqual(spent, budget)

    def test_dp_unlocks_middle_scales_first(self):
        self.assertEqual(optimal_allocation(3)[2], F(7, 10))
        self.assertEqual(optimal_allocation(9)[2], F(9, 10))
        # Side-2 objects never reach IoU 3/4 even at the finest level.
        self.assertEqual(optimal_allocation(30)[2], F(9, 10))
        self.assertLess(shifted_square_iou(2, LEVELS[3][1], LEVELS[3][1]), IOU75)

    def test_myopic_greedy_buys_nothing(self):
        for budget in (2, 5, 9, 15):
            combo, spent = greedy_allocation(budget)
            self.assertEqual(combo, (0,) * 5)
            self.assertEqual(spent, 0)


class TestRoutingAndBalance(unittest.TestCase):
    def test_routing_pass75_equals_accuracy(self):
        for p in (F(1), F(9, 10), F(3, 4), F(1, 2)):
            self.assertEqual(routing_metrics(p)["pass75"], p)

    def test_routing_breakeven_vs_shared_head(self):
        shared = population_metrics(lambda s: F(1, 2))
        self.assertEqual(shared["pass75"], F(7, 10))
        # pass75 breakeven at p = 7/10 exactly...
        self.assertEqual(routing_metrics(F(7, 10))["pass75"], shared["pass75"])
        # ...but mean-IoU breakeven needs p ~= 0.94.
        self.assertLess(routing_metrics(F(9, 10))["mean_iou"], shared["mean_iou"])
        self.assertGreater(routing_metrics(F(1))["mean_iou"], shared["mean_iou"])

    def test_min_misroute_for_balance(self):
        loads = (F(3, 10), F(3, 10), F(1, 4), F(3, 20))
        self.assertEqual(min_misroute_for_balance(loads), F(1, 10))
        self.assertEqual(
            min_misroute_for_balance((F(1), F(0), F(0), F(0))), F(3, 4)
        )
        self.assertEqual(
            min_misroute_for_balance((F(1, 4),) * 4), F(0)
        )


class TestApRanking(unittest.TestCase):
    BASE = [F(9, 10), F(17, 20), F(4, 5), F(3, 4), F(7, 10),
            F(13, 20), F(3, 5), F(11, 20), F(1, 2), F(9, 20)]

    def test_base_ap(self):
        self.assertEqual(ap_at_threshold(self.BASE, IOU50), F(9, 10))
        self.assertEqual(ap_at_threshold(self.BASE, IOU75), F(2, 5))
        self.assertEqual(mean_ap(self.BASE), F(9, 20))

    def test_refinement_ap(self):
        refined = [min(F(19, 20), v + F(1, 10)) for v in self.BASE]
        self.assertEqual(ap_at_threshold(refined, IOU50), F(1))
        self.assertEqual(ap_at_threshold(refined, IOU75), F(3, 5))
        self.assertEqual(mean_ap(refined), F(16, 25))

    def test_score_shuffle_costs_little(self):
        order = [0, 2, 1, 4, 3, 6, 5, 8, 7, 9]
        shuffled = [self.BASE[i] for i in order]
        self.assertEqual(ap_at_threshold(shuffled, IOU50), F(9, 10))
        self.assertEqual(ap_at_threshold(shuffled, IOU75), F(19, 50))


class TestCombinedCensus(unittest.TestCase):
    def test_census_counts(self):
        vals = combined_error_census()
        self.assertEqual(len(vals), 81)
        self.assertEqual(sum(1 for v in vals if v >= IOU50), 81)
        self.assertEqual(sum(1 for v in vals if v >= IOU75), 18)


if __name__ == "__main__":
    unittest.main()
