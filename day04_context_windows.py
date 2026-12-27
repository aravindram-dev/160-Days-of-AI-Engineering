"""Budget a simplified chat prompt with the Day 01 teaching tokenizer."""

from typing import NamedTuple

from day01_tokenization import tokenize


class Prompt(NamedTuple):
    text: str
    input_tokens: int
    dropped_notes: int


def build_prompt(notes: list[str], question: str, window: int, reserve: int) -> Prompt:
    """Keep the question and the newest complete notes that fit."""
    if window <= 0 or not 0 <= reserve <= window:
        raise ValueError("Use a positive window and reserve between zero and window")
    if not question.strip():
        raise ValueError("A question is required")

    budget = window - reserve
    text = question
    used = len(tokenize(text))
    if used > budget:
        raise ValueError("Question exceeds the available input budget")

    dropped = len(notes)
    for note in reversed(notes):
        candidate = note + "\n" + text
        # Count the assembled text because whitespace can merge at boundaries.
        count = len(tokenize(candidate))
        if count > budget:
            break
        text, used = candidate, count
        dropped -= 1
    return Prompt(text, used, dropped)


if __name__ == "__main__":
    for size in (16, 15):
        prompt = build_prompt(["Room B12", "Time noon"], "Which room?", size, 4)
        print(f"Window {size}, input {prompt.input_tokens}, dropped {prompt.dropped_notes}")
        print(repr(prompt.text))
