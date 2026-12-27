import unittest

from day01_tokenization import tokenize
from day04_context_windows import Prompt, build_prompt


class ContextWindowTests(unittest.TestCase):
    def test_exact_fit_keeps_order(self):
        notes = ["Room B12", "Time noon"]
        self.assertEqual(build_prompt(notes, "Which room?", 16, 4),
                         Prompt("Room B12\nTime noon\nWhich room?", 12, 0))
        self.assertEqual(notes, ["Room B12", "Time noon"])

    def test_one_token_less_drops_whole_note(self):
        self.assertEqual(build_prompt(["Room B12", "Time noon"], "Which room?", 15, 4),
                         Prompt("Time noon\nWhich room?", 8, 1))

    def test_larger_reply_reservation(self):
        self.assertEqual(build_prompt(["Room B12", "Time noon"], "Which room?", 16, 12),
                         Prompt("Which room?", 4, 2))

    def test_does_not_skip_over_an_oversized_recent_note(self):
        self.assertEqual(build_prompt(["OK", "one two three"], "Go", 3, 0),
                         Prompt("Go", 1, 2))

    def test_whitespace_boundary(self):
        self.assertEqual(build_prompt(["Hi "], " Go", 3, 0), Prompt("Hi \n Go", 3, 0))

    def test_invalid_budget_or_question(self):
        for args in [("x", 0, 0), ("x", 2, -1), ("x", 2, 3), (" ", 2, 0), ("x", 2, 2)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                build_prompt([], *args)

    def test_empty_history(self):
        question = "Where? 👋"
        count = len(tokenize(question))
        self.assertEqual(build_prompt([], question, count, 0), Prompt(question, count, 0))


if __name__ == "__main__":
    unittest.main()
