"""Operations and function signatures for eight-digit programs."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from itertools import product

OPS = ("REV", "ROT", "PAIR", "END", "INC", "REP")
SPLITS = {
    "primary": (("ROT", "END"), ("END", "ROT")),
    "secondary": (("ROT", "PAIR"), ("PAIR", "ROT")),
}
DIGITS = tuple(range(8))

State = tuple[int, ...]
Program = tuple[str, ...]


def apply_op(state: Iterable[int], op: str) -> State:
    """Apply one operation to a string of eight digits in base eight."""
    digits = tuple(state)
    if len(digits) != 8 or any(type(x) is not int or not 0 <= x < 8 for x in digits):
        raise ValueError("A state must contain exactly eight integers in [0, 7]")

    if op == "REV":
        return digits[::-1]
    if op == "ROT":
        return digits[1:] + digits[:1]
    if op == "PAIR":
        return tuple(digits[i ^ 1] for i in range(8))
    if op == "END":
        return (digits[-1], *digits[1:-1], digits[0])
    if op == "INC":
        return tuple((x + 1) % 8 for x in digits)
    if op == "REP":
        return tuple(1 if x == 0 else x for x in digits)
    raise ValueError(f"Unknown operation: {op}")


def execute(x: Iterable[int], program: Iterable[str]) -> list[State]:
    """Return the input and the state after each instruction."""
    states = [tuple(x)]
    for op in program:
        states.append(apply_op(states[-1], op))
    return states


def signature(program: Iterable[str]) -> tuple[State, State]:
    """Return the input position and symbol map for each output digit.

    Output i is symbols[x[permutation[i]]]. Position and symbol operations
    commute. If the symbol map is constant, every permutation gives the same
    function, so we use the identity permutation for all of them.
    """
    permutation = symbols = DIGITS
    for op in program:
        if op in ("INC", "REP"):
            symbols = apply_op(symbols, op)
        elif op in OPS:
            permutation = apply_op(permutation, op)
        else:
            raise ValueError(op)

    if len(set(symbols)) == 1:
        permutation = DIGITS
    return permutation, symbols


def signature_key(program: Iterable[str]) -> str:
    permutation, symbols = signature(program)
    return "".join(map(str, permutation)) + ":" + "".join(map(str, symbols))


def heldout_occurrences(
    program: Sequence[str], heldout: Sequence[Program]
) -> list[Program]:
    return [pair for pair in zip(program, program[1:]) if pair in heldout]


def enumerate_templates(max_depth: int = 4) -> Iterator[tuple[int, list[Program]]]:
    for depth in range(1, max_depth + 1):
        yield depth, list(product(OPS, repeat=depth))
