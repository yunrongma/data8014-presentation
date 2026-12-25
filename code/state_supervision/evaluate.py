"""Score greedy decoding and bootstrap accuracy by function signature."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from .data import digest, FILES, read_rows
from .format import (
    ANSWER,
    DIGITS,
    encode_state,
    EOS,
    output_limit,
    parse_output,
    prompt,
    STATE,
)
from .model import generate
from .ops import apply_op, execute
from .train import choose_device, load_checkpoint, synchronize, write_json


def generate_tasks(model, tasks, batch_size, device):
    if not tasks:
        return []
    context = model.config.context
    # Group similar prefix/limit lengths and enforce the context bound per batch
    # so long-prefix/short-limit diagnostic tasks never mix with short-prefix/long-limit ones.
    order = sorted(range(len(tasks)), key=lambda i: (len(tasks[i][0]), tasks[i][1]))
    outputs = [None] * len(tasks)
    batch, cur_w, cur_l = [], 0, 0

    def flush(items):
        if not items:
            return
        decoded = generate(
            model, [tasks[i][0] for i in items], [tasks[i][1] for i in items], device
        )
        for idx, seq in zip(items, decoded):
            outputs[idx] = seq

    for i in order:
        w, lim = len(tasks[i][0]), tasks[i][1]
        if w + lim - 1 > context:
            raise ValueError("Generation would exceed context length")
        new_w, new_l = max(cur_w, w), max(cur_l, lim)
        if batch and (len(batch) >= batch_size or new_w + new_l - 1 > context):
            flush(batch)
            batch, cur_w, cur_l = [i], w, lim
        else:
            batch.append(i)
            cur_w, cur_l = new_w, new_l
    flush(batch)
    return outputs


def parse_chunk(tokens, final=False):
    if final:
        if len(tokens) != 10 or tokens[0] != ANSWER or tokens[-1] != EOS:
            return None
        tokens = tokens[1:-1]
    else:
        if len(tokens) != 9 or tokens[-1] != STATE:
            return None
        tokens = tokens[:-1]
    if any(v not in DIGITS for v in tokens):
        return None
    return tuple(DIGITS.index(v) for v in tokens)


def generated_states(tokens, depth):
    states = [parse_chunk(tokens[9 * t : 9 * (t + 1)]) for t in range(depth - 1)]
    states.append(parse_chunk(tokens[9 * (depth - 1) :], final=True))
    return states


def measure(row: dict, tokens: list[int], condition: str) -> dict:
    """Score the final answer separately from the trace and local updates."""
    gold = execute(row["x"], row["program"])
    parsed = parse_output(tokens, row, condition)
    result = {
        "id": row["id"],
        "function": row["function"],
        "depth": len(row["program"]),
        "unseen": row["unseen"],
        "stratum": row["stratum"],
        "format_valid": parsed is not None,
        "correct": parsed is not None and parsed["answer"] == gold[-1],
        "inference_tokens": len(tokens),
        "tokens": tokens,
    }
    if condition == "trace":
        states = generated_states(tokens, len(row["program"]))
        exact = [state == gold[t + 1] for t, state in enumerate(states)]
        result["complete_trace"] = parsed is not None and all(exact)
        result["first_deviation"] = next(
            (t + 1 for t, ok in enumerate(exact) if not ok), None
        )
        checks = []
        previous = tuple(row["x"])
        for op, state in zip(row["program"], states):
            expected = None if previous is None else apply_op(previous, op)
            checks.append(
                {
                    "parsed": state is not None and previous is not None,
                    "valid": expected is not None and state == expected,
                    "changed": None if expected is None else expected != previous,
                }
            )
            previous = state
        result["transitions"] = checks
    return result


def function_bootstrap(records, repetitions: int = 2000, seed: int = 2026):
    """Resample exact functions, retaining all questions for each selected function."""
    grouped = defaultdict(list)
    for record in records:
        grouped[record["function"]].append(int(record["correct"]))
    if not grouped:
        return None
    functions = sorted(grouped)
    sums = [sum(grouped[f]) for f in functions]
    counts = [len(grouped[f]) for f in functions]
    rng = random.Random(seed)
    estimates = []
    for _ in range(repetitions):
        sample = [rng.randrange(len(functions)) for _ in functions]
        estimates.append(sum(sums[i] for i in sample) / sum(counts[i] for i in sample))
    estimates.sort()
    return {
        "functions": len(functions),
        "accuracy": sum(sums) / sum(counts),
        "macro_function_accuracy": sum(s / n for s, n in zip(sums, counts))
        / len(functions),
        "ci95_descriptive": [
            estimates[int(0.025 * repetitions)],
            estimates[min(repetitions - 1, int(0.975 * repetitions))],
        ],
        "bootstrap_unit": "exact function signature",
        "bootstrap_repetitions": repetitions,
    }


def summarize(records):
    if not records:
        return {"examples": 0, "accuracy": None}
    result = {
        "examples": len(records),
        "accuracy": sum(r["correct"] for r in records) / len(records),
        "format_validity": sum(r["format_valid"] for r in records) / len(records),
        "inference_tokens": sum(r["inference_tokens"] for r in records),
        "function_bootstrap": function_bootstrap(records),
    }
    if "complete_trace" in records[0]:
        checks = [c for r in records for c in r["transitions"]]
        parsed = [c for c in checks if c["parsed"]]
        result.update(
            {
                "complete_trace_accuracy": sum(r["complete_trace"] for r in records)
                / len(records),
                "local_validity_all_expected_steps": sum(c["valid"] for c in checks)
                / len(checks),
                "local_validity_parsed_steps": (
                    sum(c["valid"] for c in parsed) / len(parsed) if parsed else None
                ),
                "parsed_transition_count": len(parsed),
                "expected_transition_count": len(checks),
                "first_deviation": dict(
                    Counter(str(r["first_deviation"]) for r in records)
                ),
            }
        )
        for changed in (True, False):
            subset = [c for c in parsed if c["changed"] == changed]
            result["changed" if changed else "unchanged"] = {
                "steps": len(subset),
                "local_validity": (
                    sum(c["valid"] for c in subset) / len(subset) if subset else None
                ),
            }
    return result


def grouped_summary(records):
    groups = defaultdict(list)
    groups["all"] = records
    for r in records:
        groups[f"depth/{r['depth']}"].append(r)
        groups["unseen" if r["unseen"] else "seen"].append(r)
        if r["stratum"]:
            groups[f"stratum/{r['stratum']}"].append(r)
            direction = r["stratum"].split("/")[1]
            groups[f"direction/{direction}"].append(r)
    return {key: summarize(value) for key, value in sorted(groups.items())}


def evaluate(args):
    torch.set_num_threads(args.threads)
    device = choose_device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    if checkpoint["identity"]["manifest_sha256"] != digest(
        Path(args.data) / "manifest.json"
    ):
        raise ValueError("Evaluation manifest differs from the training manifest")
    condition = checkpoint["identity"]["condition"]
    output = (
        Path(args.output)
        if args.output
        else Path(args.checkpoint).parent / "evaluation"
    )
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "checkpoint_sha256": digest(args.checkpoint),
        "identity": checkpoint["identity"],
        "updates": checkpoint["step"],
        "limited": args.limit is not None,
        "sets": {},
    }
    synchronize(device)
    started = time.perf_counter()
    for name in args.sets:
        rows = read_rows(args.data, name)
        if args.limit is not None:
            rows = rows[: args.limit]
        tasks = [
            (prompt(row), output_limit(len(row["program"]), condition)) for row in rows
        ]
        tokens = generate_tasks(model, tasks, args.batch_size, device)
        records = [measure(row, out, condition) for row, out in zip(rows, tokens)]
        with (output / f"{name}.jsonl").open("w") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
        summary["sets"][name] = grouped_summary(records)
        print(json.dumps({"set": name, **summary["sets"][name]["all"]}), flush=True)
    synchronize(device)
    summary["seconds"] = time.perf_counter() - started
    primary = summary["sets"].get("combination", {}).get("unseen")
    summary["primary_unseen_function_accuracy"] = (
        None if primary is None else primary["accuracy"]
    )
    write_json(output / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output")
    parser.add_argument(
        "--sets",
        nargs="+",
        choices=FILES[1:],
        default=["id_test", "combination", "depth"],
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--limit", type=int, help="Smoke test only; metadata records the subset"
    )
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
