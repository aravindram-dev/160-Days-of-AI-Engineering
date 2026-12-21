import unittest

from day01_tokenization import decode, encode, tokenize


class TokenizationTests(unittest.TestCase):
    def test_repeated_word_reuses_id(self):
        ids, vocabulary = encode("Go, Go!")
        self.assertEqual(ids, [0, 1, 2, 0, 3])
        self.assertEqual(vocabulary, ["Go", ",", " ", "!"])

    def test_case_matters(self):
        self.assertEqual(encode("Go, go!")[0], [0, 1, 2, 3, 4])

    def test_space_counts_as_a_piece(self):
        self.assertEqual(tokenize("Go,Go!"), ["Go", ",", "Go", "!"])
        self.assertEqual(tokenize("a  \tb"), ["a", "  \t", "b"])

    def test_round_trip(self):
        for text in ["", " \n", "AI_101...  ", "தமிழ் 👋\nCafé", "a\u0301"]:
            with self.subTest(text=text):
                self.assertEqual(decode(*encode(text)), text)

    def test_vocabulary_is_local(self):
        self.assertEqual(encode("red"), ([0], ["red"]))
        self.assertEqual(encode("blue"), ([0], ["blue"]))

    def test_unknown_ids(self):
        for index in [-1, 1]:
            with self.subTest(index=index), self.assertRaises(ValueError):
                decode([index], ["Go"])


if __name__ == "__main__":
    unittest.main()
