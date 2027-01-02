"""Compare retry budgets on fictional answers. No model or API required."""

from typing import NamedTuple

from day09_answer_checks import Claim, check


class Task(NamedTuple):
    items: int
    capacity: int
    answers: tuple[Claim, ...]


TASKS = (
    Task(12, 6, (Claim(2, 0), Claim(3, 6), Claim(2, 0))),
    Task(23, 7, (Claim(4, 7), Claim(4, 5), Claim(4, 5))),
    Task(19, 5, (Claim(3, 0), Claim(5, 6), Claim(4, 0))),
)


def evaluate(tasks: tuple[Task, ...], budget: int) -> tuple[int, int]:
    """Return tasks solved and answers checked, stopping at each first success."""
    if type(budget) is not int or budget < 1:
        raise ValueError("budget must be a positive integer")
    solved = checked = 0
    for task in tasks:
        for answer in task.answers[:budget]:
            checked += 1
            if not check(task.items, task.capacity, answer):
                solved += 1
                break
    return solved, checked


if __name__ == "__main__":
    for limit in (1, 2, 3):
        successes, attempts = evaluate(TASKS, limit)
        print(f"Budget {limit} | solved {successes}/{len(TASKS)} | checked {attempts}")
