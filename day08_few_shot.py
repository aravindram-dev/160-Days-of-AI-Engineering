"""Compare zero-shot and few-shot requests for a library help desk."""

import json
from collections.abc import Iterable

RULE = (
    "Classify the library request. Reply with one label only. "
    "Use RENEW to extend an existing loan, HOLD to reserve a book, "
    "or OTHER for anything else."
)
LABELS = {"RENEW", "HOLD", "OTHER"}
EXAMPLES = (
    ("Can I keep my copy until Friday?", "RENEW"),
    ("Can you keep a copy for me until Friday?", "HOLD"),
    ("What time do you close on Friday?", "OTHER"),
)


def build_messages(request: str, examples: Iterable[tuple[str, str]] = ()) -> list[dict[str, str]]:
    """Alternate example requests and answers, leaving the new request unanswered."""
    if not request.strip():
        raise ValueError("provide a request")

    messages = [{"role": "system", "content": RULE}]
    target = " ".join(request.casefold().split())
    seen = set()
    for question, label in examples:
        key = " ".join(question.casefold().split())
        if not key or label not in LABELS:
            raise ValueError("each example needs a request and a valid label")
        if key == target:
            raise ValueError("keep the evaluation request out of the examples")
        if key in seen:
            raise ValueError("duplicate example request")
        seen.add(key)
        messages.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": label},
        ])

    messages.append({"role": "user", "content": request})
    return messages


if __name__ == "__main__":
    request = "My book is due tomorrow. Can I have another week?"
    for examples in ((), EXAMPLES):
        messages = build_messages(request, examples)
        print(f"{len(examples)} examples, {len(messages)} messages")
        print(json.dumps(messages, indent=2))
