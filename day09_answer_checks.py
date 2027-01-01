"""Check sample packing answers against the original quantities, offline."""

from typing import NamedTuple


class Claim(NamedTuple):
    boxes: int
    spare_slots: int


def check(items: int, capacity: int, claim: Claim) -> list[str]:
    """Return all failed checks for a proposed minimum-box packing."""
    numbers = (items, capacity, claim.boxes, claim.spare_slots)
    if any(type(value) is not int for value in numbers):
        raise ValueError("all quantities must be integers")
    if items < 0 or capacity <= 0:
        raise ValueError("items must be nonnegative and capacity must be positive")

    errors = []
    slots = claim.boxes * capacity
    if claim.boxes < 0:
        errors.append("negative box count")
    elif slots < items:
        errors.append("too few boxes")
    elif claim.boxes > 0 and slots - capacity >= items:
        errors.append("one fewer box would still fit")
    if claim.spare_slots < 0 or claim.spare_slots != slots - items:
        errors.append("incorrect spare slots")
    return errors


if __name__ == "__main__":
    for proposal in (Claim(4, 7), Claim(4, 5), Claim(5, 13)):
        failures = check(23, 7, proposal)
        print(proposal, "->", ", ".join(failures) or "verified")
