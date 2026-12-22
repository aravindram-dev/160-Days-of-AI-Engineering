import unittest

from day02_transformer import attend, decoder, normalize


class DecoderTests(unittest.TestCase):
    def test_future_tokens_cannot_change_the_prefix(self):
        prefix = ["river", "bank"]
        self.assertEqual(decoder(prefix), decoder(prefix + ["money"])[:2])

    def test_prior_word_changes_bank(self):
        river = decoder(["river", "bank"])[-1]
        money = decoder(["money", "bank"])[-1]
        self.assertGreater(river[0], money[0])
        self.assertGreater(money[1], river[1])

    def test_single_visible_value_gets_full_weight(self):
        row = (0.2, 0.4, 0.6)
        self.assertEqual(attend([row]), row)

    def test_equal_scores_average_values(self):
        self.assertEqual(attend([(2.0, 0.0, 0.0), (0.0, 0.0, 0.0)]),
                         (1.0, 0.0, 0.0))

    def test_constant_row(self):
        self.assertEqual(normalize((1.0,) * 3), (0.0,) * 3)

    def test_empty_and_unknown(self):
        self.assertEqual(decoder([]), [])
        with self.assertRaisesRegex(ValueError, "Unknown token"):
            decoder(["unknown"])


if __name__ == "__main__":
    unittest.main()
