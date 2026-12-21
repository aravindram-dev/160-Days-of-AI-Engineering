"""Explore a reversible tokenizer with a vocabulary local to one input."""

import argparse
import re
from collections.abc import Sequence


def tokenize(text: str) -> list[str]:
    """Keep word runs, whitespace runs and individual punctuation or symbols."""
    return re.findall(r"\w+|\s+|[^\w\s]", text)


def encode(text: str) -> tuple[list[int], list[str]]:
    """Return the ID sequence and its matching first-seen vocabulary."""
    by_token: dict[str, int] = {}
    ids = []
    for piece in tokenize(text):
        if piece not in by_token:
            by_token[piece] = len(by_token)
        ids.append(by_token[piece])
    return ids, list(by_token)


def decode(ids: Sequence[int], vocabulary: Sequence[str]) -> str:
    """Reject unknown IDs, including Python's negative list indices."""
    pieces = []
    for index in ids:
        if not 0 <= index < len(vocabulary):
            raise ValueError(f"Unknown token ID {index}")
        pieces.append(vocabulary[index])
    return "".join(pieces)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", default="Go, Go!")
    args = parser.parse_args()
    ids, vocabulary = encode(args.text)
    print("Tokens:", [vocabulary[i] for i in ids])
    print("IDs:", ids)
    print("Decoded:", repr(decode(ids, vocabulary)))


if __name__ == "__main__":
    main()
