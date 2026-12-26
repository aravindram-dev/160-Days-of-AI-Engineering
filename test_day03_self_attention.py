import unittest
from math import e

from day03_self_attention import self_attention, softmax


class SelfAttentionTests(unittest.TestCase):
    def test_scaled_scores_and_weighted_value(self):
        row = self_attention(["river", "bank"])[-1]
        self.assertEqual(row.scores, [1.0, 0.0])
        self.assertAlmostEqual(row.output, e / (e + 1))

    def test_same_weights_different_values(self):
        river = self_attention(["river", "bank"])[-1]
        money = self_attention(["money", "bank"])[-1]
        self.assertEqual(river.weights, money.weights)
        self.assertAlmostEqual(river.output, -money.output)

    def test_future_token_cannot_affect_earlier_rows(self):
        prefix = ["river", "bank"]
        self.assertEqual(self_attention(prefix), self_attention(prefix + ["money"])[:2])

    def test_prefix_lengths_and_normalization(self):
        for size, row in enumerate(self_attention(["river", "money", "bank"]), 1):
            self.assertEqual(len(row.weights), size)
            self.assertAlmostEqual(sum(row.weights), 1.0)
            self.assertTrue(all(w >= 0 for w in row.weights))

    def test_opposite_values_cancel(self):
        self.assertAlmostEqual(self_attention(["river", "money", "bank"])[-1].output, 0)

    def test_large_logits(self):
        self.assertEqual(softmax([1000.0, 1000.0]), [0.5, 0.5])

    def test_empty_and_unknown(self):
        self.assertEqual(self_attention([]), [])
        with self.assertRaisesRegex(ValueError, "Unknown token"):
            self_attention(["unknown"])


if __name__ == "__main__":
    unittest.main()
