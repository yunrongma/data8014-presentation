"""Measure next-step accuracy and continuations after a state edit."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from .data import digest, read_rows
from .evaluate import generate_tasks, generated_states, parse_chunk
from .format import encode_state, output_limit, parse_output, prompt, STATE, target
from .ops import apply_op, execute
from .train import choose_device, load_checkpoint, write_json


def trace_prefix(row, states, step):
    return prompt(row) + [
        token
        for state in states[1 : step + 1]
        for token in encode_state(state) + [STATE]
    ]


def continuation_outcome(
    row, prefix_tokens, suffix, start_step, start_state, expected_answer
):
    """Check every remaining transition against the supplied boundary state."""
    full_output = prefix_tokens[len(prompt(row)) :] + suffix
    parsed = parse_output(full_output, row, "trace")
    result = {
        "format_valid": parsed is not None,
        "valid_continuation": False,
        "answer_correct": False,
        "answer": None,
    }
    if parsed is None:
        return result
    states = parsed["states"] + [parsed["answer"]]
    previous = tuple(start_state)
    valid = True
    for op, state in zip(row["program"][start_step:], states[start_step:]):
        valid = valid and state == apply_op(previous, op)
        previous = state
    result.update(
        {
            "valid_continuation": valid,
            "answer_correct": parsed["answer"] == tuple(expected_answer),
            "success": valid and parsed["answer"] == tuple(expected_answer),
            "answer": list(parsed["answer"]),
        }
    )
    return result


def run_diagnostics(model, rows, device="cpu", batch_size=128, seed=2026):
    rng = random.Random(seed)
    free_outputs = generate_tasks(
        model,
        [(prompt(r), output_limit(len(r["program"]), "trace")) for r in rows],
        batch_size,
        device,
    )
    tasks, task_info, probes, interventions, repairs = [], [], [], [], []
    intervention_counts = Counter()

    def enqueue(kind, index, prefix, limit):
        tasks.append((prefix, limit))
        task_info.append((kind, index))

    for row, free in zip(rows, free_outputs):
        k = len(row["program"])
        gold = execute(row["x"], row["program"])
        states = generated_states(free, k)
        # Uniform one-step contextual probe per example, including final step.
        t = rng.randrange(1, k + 1)
        changed = gold[t] != gold[t - 1]
        probe = {
            "id": row["id"],
            "depth": k,
            "step": t,
            "operation": row["program"][t - 1],
            "changed": changed,
            "gold_state": list(gold[t]),
            "generated_eligible": False,
            "generated_expected": None,
            "generated_changed": None,
        }
        index = len(probes)
        probes.append(probe)
        enqueue(
            "gold_prefix", index, trace_prefix(row, gold, t - 1), 10 if t == k else 9
        )
        single = {"x": gold[t - 1], "program": [row["program"][t - 1]]}
        enqueue("single_operation", index, prompt(single), 10)
        # At t = 1 the prefix is empty and the input is the previous state.
        if all(s is not None for s in states[: t - 1]):
            prefix = prompt(row) + free[: 9 * (t - 1)]
            previous = tuple(row["x"]) if t == 1 else states[t - 2]
            expected = apply_op(previous, row["program"][t - 1])
            probe.update(
                {
                    "generated_eligible": True,
                    "generated_expected": list(expected),
                    "generated_changed": expected != previous,
                }
            )
            enqueue("generated_prefix", index, prefix, 10 if t == k else 9)
        if k > 1:
            t = rng.randrange(1, k)
            key = f"depth/{k}/step/{t}"
            intervention_counts[key + "/sampled"] += 1
            edited = list(gold[t])
            position = rng.randrange(8)
            old = edited[position]
            edited[position] = (old + rng.randrange(1, 8)) % 8
            alternate = execute(edited, row["program"][t:])[-1]
            eligible = alternate != gold[-1]
            intervention_counts[
                key + ("/eligible" if eligible else "/excluded_same_answer")
            ] += 1
            intervention = {
                "id": row["id"],
                "depth": k,
                "step": t,
                "position": position,
                "old": old,
                "new": edited[position],
                "eligible": eligible,
                "gold_answer": list(gold[-1]),
                "alternate_answer": list(alternate),
                "state": edited,
                "gold_state": list(gold[t]),
                "row": row,
            }
            index = len(interventions)
            interventions.append(intervention)
            if eligible:
                edited_states = gold[:t] + [tuple(edited)]
                prefix = trace_prefix(row, edited_states, t)
                sham_prefix = trace_prefix(row, gold, t)
                intervention["edited_prefix"] = prefix
                intervention["sham_prefix"] = sham_prefix
                remaining = output_limit(k, "trace") - 9 * t
                enqueue("substitution", index, prefix, remaining)
                enqueue("sham", index, sham_prefix, remaining)
        # First wrong intermediate state with a fully parseable prefix.
        # Only these errors are repairable; format failures stay in denominators
        # of the main evaluation and are explicitly ineligible for repair.
        for offset, state in enumerate(states[:-1]):
            if state is None:
                break
            if state != gold[offset + 1]:
                t = offset + 1
                original_prefix = prompt(row) + free[: 9 * t]
                repaired_prefix = original_prefix[:-9] + encode_state(gold[t]) + [STATE]
                repair = {
                    "id": row["id"],
                    "depth": k,
                    "step": t,
                    "row": row,
                    "original_state": list(state),
                    "gold_state": list(gold[t]),
                    "original_prefix": original_prefix,
                    "repaired_prefix": repaired_prefix,
                }
                index = len(repairs)
                repairs.append(repair)
                remaining = output_limit(k, "trace") - 9 * t
                enqueue("unedited", index, original_prefix, remaining)
                enqueue("repair", index, repaired_prefix, remaining)
                break

    outputs = generate_tasks(model, tasks, batch_size, device)
    for (kind, index), suffix in zip(task_info, outputs):
        if kind in ("gold_prefix", "single_operation", "generated_prefix"):
            probe = probes[index]
            state = parse_chunk(
                suffix,
                final=(kind == "single_operation" or probe["step"] == probe["depth"]),
            )
            expected = (
                probe["generated_expected"]
                if kind == "generated_prefix"
                else probe["gold_state"]
            )
            probe[kind] = {
                "format_valid": state is not None,
                "correct": state is not None and list(state) == expected,
                "predicted_state": state,
            }
        elif kind in ("substitution", "sham"):
            item = interventions[index]
            edited = kind == "substitution"
            outcome = continuation_outcome(
                item["row"],
                item["edited_prefix" if edited else "sham_prefix"],
                suffix,
                item["step"],
                item["state" if edited else "gold_state"],
                item["alternate_answer" if edited else "gold_answer"],
            )
            if edited:
                outcome["answer_category"] = (
                    "alternate"
                    if outcome["answer"] == item["alternate_answer"]
                    else (
                        "retained_original"
                        if outcome["answer"] == item["gold_answer"]
                        else "other_or_invalid"
                    )
                )
            item[kind] = outcome
        else:
            item = repairs[index]
            row = item["row"]
            prefix = item["repaired_prefix" if kind == "repair" else "original_prefix"]
            state = item["gold_state" if kind == "repair" else "original_state"]
            item[kind] = continuation_outcome(
                row,
                prefix,
                suffix,
                item["step"],
                state,
                execute(row["x"], row["program"])[-1],
            )

    def rate(items, kind, field="correct"):
        observations = [item[kind] for item in items if kind in item]
        return {
            "eligible": len(observations),
            "rate": (
                sum(bool(o.get(field, False)) for o in observations) / len(observations)
                if observations
                else None
            ),
        }

    probe_summary = {}
    probe_groups = {
        "all": probes,
        "changed": [p for p in probes if p["changed"]],
        "unchanged": [p for p in probes if not p["changed"]],
    }
    for op in sorted({p["operation"] for p in probes}):
        probe_groups[f"operation/{op}"] = [p for p in probes if p["operation"] == op]
    for group, subset in probe_groups.items():
        probe_summary[group] = {
            kind: rate(subset, kind)
            for kind in ("single_operation", "gold_prefix", "generated_prefix")
        }
    # Generated states may turn a changing operation into an unchanged one (or
    # vice versa), so report the actual generated-state strata as well.
    probe_summary["generated_state_strata"] = {
        "changed" if changed else "unchanged": rate(
            [p for p in probes if p["generated_changed"] == changed], "generated_prefix"
        )
        for changed in (True, False)
    }
    repair_pairs = Counter()
    for item in repairs:
        repair_pairs[
            f"unedited_{int(item['unedited']['answer_correct'])}/repaired_{int(item['repair']['answer_correct'])}"
        ] += 1
    summary = {
        "examples": len(rows),
        "seed": seed,
        "probes": probe_summary,
        "intervention_counts": dict(intervention_counts),
        "substitution": rate(interventions, "substitution", "success"),
        "sham": rate(interventions, "sham", "success"),
        "substitution_answer_categories": dict(
            Counter(
                i["substitution"]["answer_category"]
                for i in interventions
                if "substitution" in i
            )
        ),
        "repair_eligible_errors": len(repairs),
        "repair_ineligible_or_no_error": len(rows) - len(repairs),
        "repair": rate(repairs, "repair", "answer_correct"),
        "unedited": rate(repairs, "unedited", "answer_correct"),
        "repair_valid_continuation": rate(repairs, "repair", "success"),
        "unedited_valid_continuation": rate(repairs, "unedited", "success"),
        "repair_paired_outcomes": dict(repair_pairs),
        "inference_tokens": sum(map(len, free_outputs)) + sum(map(len, outputs)),
        "single_operation_format": "depth-one prompt and answer marker; contextual probes retain their original step format",
        "interpretation": "Edited prefixes can be out of distribution; original input remains visible. Read substitution, sham and repair jointly.",
    }
    details = {
        "probes": probes,
        "interventions": [
            {
                k: v
                for k, v in item.items()
                if k not in ("row", "edited_prefix", "sham_prefix")
            }
            for item in interventions
        ],
        "repairs": [
            {
                k: v
                for k, v in item.items()
                if k not in ("row", "original_prefix", "repaired_prefix")
            }
            for item in repairs
        ],
    }
    return summary, details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--set", choices=("id_test", "combination", "depth"), default="combination"
    )
    parser.add_argument("--output")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = choose_device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    if checkpoint["identity"]["condition"] != "trace":
        raise ValueError("State diagnostics require a Trace checkpoint")
    if checkpoint["identity"]["manifest_sha256"] != digest(
        Path(args.data) / "manifest.json"
    ):
        raise ValueError("Manifest mismatch")
    rows = read_rows(args.data, args.set)
    # Deterministic shuffle rather than selecting convenient model successes.
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.limit]
    started = time.perf_counter()
    summary, details = run_diagnostics(model, rows, device, args.batch_size, args.seed)
    summary.update(
        {
            "checkpoint_sha256": digest(args.checkpoint),
            "set": args.set,
            "seconds": time.perf_counter() - started,
        }
    )
    output = (
        Path(args.output)
        if args.output
        else Path(args.checkpoint).parent / "diagnostics" / args.set
    )
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", summary)
    write_json(output / "details.json", details)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
