"""Trace a tiny decoder-only Transformer using hand-picked weights."""

from math import exp, sqrt

Vector = tuple[float, ...]
EMBEDDINGS = {
    "river": (1.0, 0.0, 0.0),
    "money": (0.0, 1.0, 0.0),
    "bank": (0.0, 0.0, 1.0),
}


def add(a: Vector, b: Vector) -> Vector:
    return tuple(x + y for x, y in zip(a, b, strict=True))


def normalize(row: Vector) -> Vector:
    """Layer normalization with unit scale and zero bias."""
    mean = sum(row) / len(row)
    variance = sum((x - mean) ** 2 for x in row) / len(row)
    return tuple((x - mean) / sqrt(variance + 1e-5) for x in row)


def attend(visible: list[Vector]) -> Vector:
    """One attention head with identity query, key and value projections."""
    query = visible[-1]
    scores = [sum(x * y for x, y in zip(query, key)) / sqrt(len(query))
              for key in visible]
    peak = max(scores)
    weights = [exp(score - peak) for score in scores]
    total = sum(weights)
    return tuple(sum(w * x for w, x in zip(weights, column)) / total
                 for column in zip(*visible))


def feed_forward(row: Vector) -> Vector:
    """Two ReLU features followed by a projection back to three dimensions."""
    a, b, _ = row
    left, right = max(0.0, a - b), max(0.0, b - a)
    return (0.5 * left, 0.5 * right, -0.25 * (left + right))


def decoder(tokens: list[str]) -> list[Vector]:
    """Return one contextual vector per token after one pre-norm block."""
    inputs = []
    for position, token in enumerate(tokens):
        if token not in EMBEDDINGS:
            raise ValueError(f"Unknown token {token!r}")
        inputs.append(add(EMBEDDINGS[token], (0.0, 0.0, position / 10)))

    rows = [normalize(row) for row in inputs]
    outputs = []
    for i, row in enumerate(inputs):
        # Only the prefix through i is visible to position i.
        mixed = add(row, attend(rows[:i + 1]))
        outputs.append(add(mixed, feed_forward(normalize(mixed))))
    return outputs


if __name__ == "__main__":
    for word in ("river", "money"):
        bank = decoder([word, "bank"])[-1]
        print(f"{word} bank ->", tuple(round(x, 3) for x in bank))
