"""Interpreter and exact extensional function signatures (no torch dependency)."""

from itertools import product

OPS = ("REV", "ROT", "PAIR", "END", "INC", "REP")
SPLITS = {"primary": (("ROT", "END"), ("END", "ROT")),
          "secondary": (("ROT", "PAIR"), ("PAIR", "ROT"))}


def apply_op(state, op):
    s = tuple(state)
    if len(s) != 8 or any(type(v) is not int or not 0 <= v < 8 for v in s):
        raise ValueError("A state must contain exactly eight integers in [0, 7]")
    if op == "REV":
        return s[::-1]
    if op == "ROT":
        return s[1:] + s[:1]
    if op == "PAIR":
        return tuple(s[i ^ 1] for i in range(8))
    if op == "END":
        return (s[-1],) + s[1:-1] + (s[0],)
    if op == "INC":
        return tuple((v + 1) % 8 for v in s)
    if op == "REP":
        return tuple(1 if v == 0 else v for v in s)
    raise ValueError(f"Unknown operation: {op}")


def execute(x, program):
    states = [tuple(x)]
    for op in program:
        states.append(apply_op(states[-1], op))
    return states


def signature(program):
    """Output i equals symbol_map[input[permutation[i]]].

    Position and pointwise operations commute with each other. A nonconstant
    symbol map makes every input position distinguishable, so this signature
    is exact on all 8**8 inputs, rather than a finite fingerprint.
    """
    permutation = tuple(range(8))
    symbols = tuple(range(8))
    for op in program:
        if op in ("INC", "REP"):
            symbols = apply_op(symbols, op)
        elif op in OPS:
            permutation = apply_op(permutation, op)
        else:
            raise ValueError(op)
    if len(set(symbols)) == 1:
        permutation = tuple(range(8))
    return permutation, symbols


def signature_key(program):
    p, m = signature(program)
    return "".join(map(str, p)) + ":" + "".join(map(str, m))


def heldout_occurrences(program, heldout):
    return [pair for pair in zip(program, program[1:]) if pair in heldout]


def enumerate_templates(max_depth=4):
    for depth in range(1, max_depth + 1):
        yield depth, list(product(OPS, repeat=depth))
