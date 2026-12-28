import unittest
from itertools import product

from day02_transformer import EMBEDDINGS
from day03_self_attention import self_attention
from day05_kv_cache import KVCache


class KVCacheTests(unittest.TestCase):
    def test_every_prefix_matches_day_three(self):
        for tokens in product(EMBEDDINGS, repeat=5):
            cache = KVCache()
            for stop, token in enumerate(tokens, 1):
                expected = self_attention(list(tokens[:stop]))[-1].output
                self.assertAlmostEqual(cache.step(token), expected, msg=tokens[:stop])
                self.assertEqual(len(cache), stop)

    def test_repeated_positions_count_separately(self):
        cache = KVCache()
        for token in ("river", "river", "money"):
            output = cache.step(token)
        self.assertEqual(len(cache), 3)
        self.assertAlmostEqual(output, 1 / 3)

    def test_independent_sequences(self):
        left, right = KVCache(), KVCache()
        left.step("river")
        self.assertEqual(len(right), 0)
        right.step("money")
        self.assertGreater(left.step("bank"), 0)
        self.assertLess(right.step("bank"), 0)

    def test_invalid_token_preserves_history(self):
        cache = KVCache()
        cache.step("river")
        with self.assertRaises(ValueError):
            cache.step("unknown")
        self.assertEqual(len(cache), 1)
        self.assertAlmostEqual(cache.step("money"), 0)


if __name__ == "__main__":
    unittest.main()
