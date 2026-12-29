import unittest
from math import inf, nan

from day06_sampling import distribution


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.scores = {"train": 3, "bus": 2, "taxi": 1, "ferry": 0}

    def test_temperature_changes_candidate_count(self):
        for temperature, count in [(0.5, 1), (1, 2), (2, 3)]:
            result = distribution(self.scores, temperature, 0.8)
            self.assertEqual(list(result), list(self.scores)[:count])
            self.assertAlmostEqual(sum(result.values()), 1)

    def test_threshold_crossing_and_renormalization(self):
        equal = dict.fromkeys("abcd", 0)
        self.assertEqual(distribution(equal, top_p=0.5), {"a": 0.5, "b": 0.5})
        self.assertEqual(list(distribution(equal, top_p=0.51)), list("abc"))

    def test_zero_temperature_breaks_ties_in_input_order(self):
        self.assertEqual(distribution({"z": 3, "a": 3}, 0), {"z": 1.0})

    def test_offset_does_not_change_probabilities(self):
        shifted = {k: v + 10000 for k, v in self.scores.items()}
        self.assertEqual(distribution(shifted), distribution(self.scores))

    def test_full_distribution(self):
        result = distribution(self.scores)
        self.assertEqual(len(result), 4)
        self.assertAlmostEqual(result["train"], 0.64391426)
        self.assertAlmostEqual(result["ferry"], 0.03205860)

    def test_invalid_parameters(self):
        for args in [({},), ({"a": nan},), ({"a": inf},), (self.scores, -1),
                     (self.scores, inf), (self.scores, 1, 0), (self.scores, 1, 1.1),
                     (self.scores, 1, nan)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                distribution(*args)


if __name__ == "__main__":
    unittest.main()
