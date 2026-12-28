"""Compare incremental attention with replaying each prefix from Day 03."""

from day02_transformer import EMBEDDINGS
from day03_self_attention import self_attention, softmax


class KVCache:
    """Keep one key and value per position for a single sequence and head."""

    def __init__(self) -> None:
        self._entries: list[tuple[tuple[float, float], float]] = []

    def __len__(self) -> int:
        return len(self._entries)

    def step(self, token: str) -> float:
        """Append one position and return its causal attention output."""
        if token not in EMBEDDINGS:
            raise ValueError(f"Unknown token {token!r}")
        x, y, z = EMBEDDINGS[token]
        self._entries.append(((x, y), x - y))

        # Day 03's query is sqrt(2) * (z, z). The score scaling cancels sqrt(2).
        scores = [z * (a + b) for (a, b), _ in self._entries]
        weights = softmax(scores)
        return sum(weight * value for weight, (_, value)
                   in zip(weights, self._entries, strict=True))


if __name__ == "__main__":
    tokens = ["river", "bank", "money", "bank"]
    cache = KVCache()
    replay_pairs = 0
    print("token   replay  cached  total KV pairs computed (replay/cache)")
    for stop, token in enumerate(tokens, 1):
        rows = self_attention(tokens[:stop])
        replay_pairs += len(rows)
        output = cache.step(token)
        print(f"{token:6} {rows[-1].output:7.3f} {output:7.3f}  "
              f"{replay_pairs}/{len(cache)}")
