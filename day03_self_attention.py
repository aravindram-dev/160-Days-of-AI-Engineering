"""Inspect the scores, weights and output of one causal attention head."""

from math import exp, sqrt
from typing import NamedTuple

from day02_transformer import EMBEDDINGS


class AttentionRow(NamedTuple):
    scores: list[float]
    weights: list[float]
    output: float


def softmax(scores: list[float]) -> list[float]:
    """Convert a nonempty row of scores into weights that sum to one."""
    peak = max(scores)
    terms = [exp(score - peak) for score in scores]
    total = sum(terms)
    return [term / total for term in terms]


def self_attention(tokens: list[str]) -> list[AttentionRow]:
    """Project each token into a two-dimensional query/key and scalar value."""
    keys = []
    values = []
    rows = []
    for token in tokens:
        if token not in EMBEDDINGS:
            raise ValueError(f"Unknown token {token!r}")
        x, y, z = EMBEDDINGS[token]
        query = (sqrt(2) * z, sqrt(2) * z)
        keys.append((x, y))
        values.append(x - y)

        # Only the current and earlier tokens have entered the lists.
        scores = [
            (query[0] * a + query[1] * b) / sqrt(len(query))
            for a, b in keys
        ]
        weights = softmax(scores)
        output = sum(w * v for w, v in zip(weights, values, strict=True))
        rows.append(AttentionRow(scores, weights, output))
    return rows


if __name__ == "__main__":
    for word in ("river", "money"):
        row = self_attention([word, "bank"])[-1]
        print(f"{word} bank")
        print("  scores", row.scores)
        print("  weights", [round(w, 3) for w in row.weights])
        print(f"  output {row.output:.3f}")
