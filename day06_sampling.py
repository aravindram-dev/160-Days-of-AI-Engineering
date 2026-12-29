"""Explore next-token probabilities with fixed logits and a seeded draw."""

from math import fsum, isfinite
from random import Random

from day03_self_attention import softmax


def distribution(logits: dict[str, float], temperature: float = 1.0,
                 top_p: float = 1.0) -> dict[str, float]:
    """Apply temperature, then keep the shortest prefix reaching top_p."""
    if not logits or not all(isfinite(x) for x in logits.values()):
        raise ValueError("provide at least one score and use only finite scores")
    if not isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")

    # Stable sorting keeps input order for ties.
    ranked = sorted(logits, key=logits.get, reverse=True)
    if temperature == 0:
        return {ranked[0]: 1.0}

    peak = logits[ranked[0]]
    scores = [(logits[token] - peak) / temperature for token in ranked]
    probabilities = softmax(scores)
    kept = {}
    mass = 0.0
    for token, probability in zip(ranked, probabilities, strict=True):
        kept[token] = probability
        mass += probability
        if top_p < 1 and mass >= top_p:
            break

    total = fsum(kept.values())
    return {token: weight / total for token, weight in kept.items()}


if __name__ == "__main__":
    logits = {"train": 3.0, "bus": 2.0, "taxi": 1.0, "ferry": 0.0}
    rng = Random(5)
    for temperature, top_p in [(1, 1), (0.5, 0.8), (1, 0.8), (2, 0.8)]:
        probs = distribution(logits, temperature, top_p)
        print(f"T={temperature} p={top_p}", {k: round(v, 3) for k, v in probs.items()})
        token = rng.choices(list(probs), weights=list(probs.values()))[0]
        print("We took the", token)
