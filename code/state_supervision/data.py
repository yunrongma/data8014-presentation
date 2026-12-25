"""Build and audit the primary and secondary program splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from .ops import (
    enumerate_templates,
    execute,
    heldout_occurrences,
    OPS,
    signature_key,
    SPLITS,
)

FILES = ("train", "id_val", "id_test", "combination", "depth")


def digest(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record_id(x, program) -> str:
    return hashlib.sha256(
        json.dumps([list(x), list(program)], separators=(",", ":")).encode()
    ).hexdigest()


def catalogue(split: str):
    """Group templates by depth, pair order and exact function."""
    heldout = SPLITS[split]
    allowed = {}
    candidates = defaultdict(lambda: defaultdict(list))
    for depth, templates in enumerate_templates():
        allowed[depth] = [p for p in templates if not heldout_occurrences(p, heldout)]
        if depth in (3, 4):
            for p in templates:
                occurrences = heldout_occurrences(p, heldout)
                if len(occurrences) == 1:
                    candidates[(depth, "-".join(occurrences[0]))][
                        signature_key(p)
                    ].append(p)
    training_functions = {
        signature_key(p) for templates in allowed.values() for p in templates
    }
    strata = {}
    for (depth, direction), functions in candidates.items():
        for unseen in (False, True):
            key = f"d{depth}/{direction}/{'unseen' if unseen else 'seen'}"
            strata[key] = {
                f: ps
                for f, ps in functions.items()
                if (f not in training_functions) == unseen
            }
            if not strata[key]:
                raise ValueError(f"Empty stratum: {key}")
    return allowed, training_functions, strata


def uniform_allowed_program(rng, depth, heldout):
    """Sample uniformly by weighting each next operation by its legal suffix count."""

    @lru_cache(None)
    def completions(last, remaining):
        if remaining == 0:
            return 1
        return sum(
            completions(op, remaining - 1) for op in OPS if (last, op) not in heldout
        )

    program = []
    for i in range(depth):
        last = program[-1] if program else None
        choices = [op for op in OPS if (last, op) not in heldout]
        weights = [completions(op, depth - i - 1) for op in choices]
        choice = rng.randrange(sum(weights))
        for op, weight in zip(choices, weights):
            if choice < weight:
                program.append(op)
                break
            choice -= weight
    return tuple(program)


def generate(
    output: str | Path,
    split: str = "primary",
    seed: int = 2026,
    train_size: int = 50_000,
    eval_size: int = 5_000,
) -> dict:
    """Write the five sets and their checksums in the original sampling order."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a frozen manifest: {output}")
    if train_size <= 0 or eval_size <= 0 or train_size % 4 or eval_size % 8:
        raise ValueError(
            "Use positive sizes divisible by 4 for training and 8 for evaluation"
        )
    allowed, training_functions, strata = catalogue(split)
    if train_size // 4 < max(map(len, allowed.values())):
        raise ValueError(
            "Training size cannot cover every allowed template; use at least 4800"
        )
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    used = set()
    operation_counts = Counter()
    rows_by_set = {}

    def make_row(program, stratum=None):
        while True:
            x = tuple(rng.randrange(8) for _ in range(8))
            identity = record_id(x, program)
            if identity not in used:
                used.add(identity)
                break
        f = signature_key(program)
        return {
            "id": identity,
            "x": x,
            "program": program,
            "function": f,
            "unseen": f not in training_functions,
            "stratum": stratum,
        }

    def balanced_templates(templates, n):
        result = []
        while len(result) < n:
            order = list(templates)
            rng.shuffle(order)
            result.extend(order[: n - len(result)])
        return result

    train = []
    for depth in range(1, 5):
        train.extend(
            make_row(p) for p in balanced_templates(allowed[depth], train_size // 4)
        )
    rows_by_set["train"] = train
    for name, depths in (("id_val", (1, 2, 3, 4)), ("id_test", (3, 4))):
        rows_by_set[name] = [
            make_row(p)
            for d in depths
            for p in balanced_templates(allowed[d], eval_size // len(depths))
        ]
    combination = []
    for key, functions in sorted(strata.items()):
        # Balance operation counts only after fixing the quota for each function.

        for f in balanced_templates(sorted(functions), eval_size // 8):
            candidates = list(functions[f])
            rng.shuffle(candidates)

            def imbalance(p):
                counts = operation_counts + Counter(p)
                return sum(counts[op] ** 2 for op in OPS)

            p = min(candidates, key=imbalance)
            operation_counts.update(p)
            combination.append(make_row(p, key))
    rows_by_set["combination"] = combination
    rows_by_set["depth"] = [
        make_row(uniform_allowed_program(rng, d, SPLITS[split]))
        for d in range(5, 9)
        for _ in range(eval_size // 4)
    ]
    metadata = {
        "schema_version": 1,
        "split": split,
        "seed": seed,
        "train_size": train_size,
        "eval_size": eval_size,
        "heldout": SPLITS[split],
        "training_functions": sorted(training_functions),
        "function_support": {key: len(fs) for key, fs in sorted(strata.items())},
        "sampling": "balanced function quotas; operation-balanced templates within function",
        "files": {},
    }
    for name, rows in rows_by_set.items():
        rng.shuffle(rows)
        path = output / f"{name}.jsonl"
        with path.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        metadata["files"][name] = {"sha256": digest(path), "examples": len(rows)}
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    stats = validate(output)
    (output / "audit.json").write_text(json.dumps(stats, indent=2) + "\n")
    return metadata


def read_rows(directory: str | Path, name: str, verify: bool = True) -> list[dict]:
    directory = Path(directory)
    if name not in FILES:
        raise ValueError(name)
    path = directory / f"{name}.jsonl"
    if verify:
        meta = json.loads((directory / "manifest.json").read_text())
        if digest(path) != meta["files"][name]["sha256"]:
            raise ValueError(f"Manifest checksum mismatch: {path}")
    return [json.loads(line) for line in path.read_text().splitlines()]


def validate(directory: str | Path) -> dict:
    """Check row IDs, template coverage, strata and depth counts."""
    if not __debug__:
        raise RuntimeError("Run data checks without Python optimization flags")
    directory = Path(directory)
    meta = json.loads((directory / "manifest.json").read_text())
    allowed, functions, strata = catalogue(meta["split"])
    heldout = SPLITS[meta["split"]]
    assert functions == set(meta["training_functions"])
    assert {k: len(v) for k, v in strata.items()} == meta["function_support"]
    all_ids = set()
    stats = {}
    for name in FILES:
        rows = read_rows(directory, name)
        assert len(rows) == meta["files"][name]["examples"]
        depths, operations, pairs, templates, function_counts, stratum_counts = [
            Counter() for _ in range(6)
        ]
        for row in rows:
            x, p = row["x"], tuple(row["program"])
            execute(x, p)
            assert row["id"] == record_id(x, p) and row["id"] not in all_ids
            all_ids.add(row["id"])
            assert row["function"] == signature_key(p)
            assert row["unseen"] == (row["function"] not in functions)
            hits = heldout_occurrences(p, heldout)
            if name == "combination":
                assert len(p) in (3, 4) and len(hits) == 1
                key = f"d{len(p)}/{'-'.join(hits[0])}/{'unseen' if row['unseen'] else 'seen'}"
                assert row["stratum"] == key and row["function"] in strata[key]
                stratum_counts[key] += 1
                function_counts[key + "/" + row["function"]] += 1
            else:
                assert not hits
                assert len(p) in (
                    (5, 6, 7, 8)
                    if name == "depth"
                    else (3, 4) if name == "id_test" else (1, 2, 3, 4)
                )
            depths[len(p)] += 1
            operations.update(p)
            pairs.update("-".join(pair) for pair in zip(p, p[1:]))
            templates[" ".join(p)] += 1
        if name in ("id_val", "id_test", "depth"):
            levels = {"id_val": (1, 2, 3, 4), "id_test": (3, 4), "depth": (5, 6, 7, 8)}[
                name
            ]
            assert depths == Counter(
                {k: meta["eval_size"] // len(levels) for k in levels}
            )
        if name == "train":
            expected = {" ".join(p) for ps in allowed.values() for p in ps}
            assert set(templates) == expected
            assert len(set(depths.values())) == 1
            for d, ps in allowed.items():
                counts = [templates[" ".join(p)] for p in ps]
                assert max(counts) - min(counts) <= 1
        elif name == "combination":
            assert set(stratum_counts) == set(strata)
            assert set(stratum_counts.values()) == {meta["eval_size"] // 8}
            for key, fs in strata.items():
                counts = [function_counts[key + "/" + f] for f in fs]
                assert max(counts) - min(counts) <= 1
        stats[name] = {
            "examples": len(rows),
            "depths": dict(depths),
            "operations": dict(operations),
            "pairs": dict(pairs),
            "unique_templates": len(templates),
            "strata": dict(stratum_counts),
        }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=SPLITS, default="primary")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-size", type=int, default=50000)
    parser.add_argument("--eval-size", type=int, default=5000)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.validate_only:
        print(json.dumps(validate(args.output), indent=2))
    else:
        metadata = generate(
            args.output, args.split, args.seed, args.train_size, args.eval_size
        )
        print(
            json.dumps(
                {k: v for k, v in metadata.items() if k != "training_functions"},
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
