import unittest

from day09_answer_checks import Claim, check


class AnswerCheckTests(unittest.TestCase):
    def test_correct_answer_with_wrong_support(self):
        self.assertEqual(check(23, 7, Claim(4, 7)), ["incorrect spare slots"])

    def test_consistent_but_wasteful(self):
        self.assertEqual(check(23, 7, Claim(5, 12)), ["one fewer box would still fit"])

    def test_multiple_errors(self):
        self.assertEqual(check(23, 7, Claim(5, 13)),
                         ["one fewer box would still fit", "incorrect spare slots"])

    def test_too_few_boxes(self):
        self.assertIn("too few boxes", check(23, 7, Claim(3, -2)))

    def test_empty_and_exact_fit(self):
        self.assertEqual(check(0, 7, Claim(0, 0)), [])
        self.assertEqual(check(21, 7, Claim(3, 0)), [])
        self.assertTrue(check(0, 7, Claim(1, 7)))

    def test_invalid_inputs(self):
        for items, capacity, claim in [(-1, 2, Claim(0, 0)), (2, 0, Claim(1, 0)),
                                       (1, 1, Claim(True, 0)), (3, 2, Claim(2, 1.0))]:
            with self.assertRaises(ValueError):
                check(items, capacity, claim)

    def test_compare_with_integer_division(self):
        for items in range(31):
            for capacity in range(1, 9):
                full, remainder = divmod(items, capacity)
                expected = Claim(full + bool(remainder), (-items) % capacity)
                for boxes in range(-1, expected.boxes + 2):
                    for spare in range(-1, capacity + 1):
                        candidate = Claim(boxes, spare)
                        self.assertEqual(check(items, capacity, candidate) == [],
                                         candidate == expected, (items, capacity, candidate))


if __name__ == "__main__":
    unittest.main()
