import unittest

from day10_reasoning_models import TASKS, Claim, Task, evaluate


class EvaluationTests(unittest.TestCase):
    def test_budget_applies_to_each_task(self):
        self.assertEqual(evaluate(TASKS, 1), (1, 3))
        self.assertEqual(evaluate(TASKS, 2), (2, 5))

    def test_stop_after_first_success(self):
        self.assertEqual(evaluate((TASKS[0],), 3), (1, 1))

    def test_no_correct_answer(self):
        self.assertEqual(evaluate((TASKS[2],), 3), (0, 3))

    def test_count_only_available_answers(self):
        tasks = (Task(0, 4, (Claim(0, 0),)), Task(5, 3, ()))
        self.assertEqual(evaluate(tasks, 10), (1, 1))

    def test_invalid_budget(self):
        for limit in (0, -1, 1.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                evaluate(TASKS, limit)
