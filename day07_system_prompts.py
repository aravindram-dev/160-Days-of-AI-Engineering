"""Build two tutor requests and check sample replies offline."""

import json

INSTRUCTIONS = {
    "hint": "Give one clue without revealing the answer.",
    "explain": "Explain the answer with a small example.",
}


def build_messages(question: str, mode: str) -> list[dict[str, str]]:
    """Let the application choose the instructions and keep the question separate."""
    if mode not in INSTRUCTIONS:
        raise ValueError("choose hint or explain")
    if not question.strip():
        raise ValueError("provide a question")
    prompt = (
        f"You tutor beginners in Python. {INSTRUCTIONS[mode]} "
        f'Return only a JSON object with one key "{mode}" and a nonblank string value.'
    )
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": question},
    ]


def read_reply(raw: str, mode: str) -> str:
    """Validate the reply's shape. A person still needs to assess the content."""
    if mode not in INSTRUCTIONS:
        raise ValueError("choose hint or explain")
    data = json.loads(raw)
    if not isinstance(data, dict) or set(data) != {mode}:
        raise ValueError(f"expected exactly one field named {mode}")
    value = data[mode]
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonblank string")
    return value.strip()


if __name__ == "__main__":
    question = "Why does len(set([4, 4, 9])) return 2?"
    samples = {
        "hint": '{"hint": "Write down each distinct number once. How many remain?"}',
        "explain": '{"explain": "A set keeps distinct values. Here only 4 and 9 remain."}',
    }
    for mode, sample in samples.items():
        print(json.dumps(build_messages(question, mode), indent=2))
        print("Sample reply:", read_reply(sample, mode))
