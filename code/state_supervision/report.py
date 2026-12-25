"""Summarize base runs and compare models trained with the same seed."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

from .train import write_json


def collect(root):
    rows = []
    for path in sorted(Path(root).rglob("run.json")):
        run = json.loads(path.read_text())
        evaluation = path.parent / "evaluation" / "summary.json"
        if run["status"] != "complete" or not evaluation.exists():
            continue
        metrics = json.loads(evaluation.read_text())
        if metrics["limited"]:
            continue
        if metrics["checkpoint_sha256"] != run["checkpoint_sha256"]:
            raise ValueError(f"Stale evaluation: {evaluation}")
        cohort_fields = {
            key: run[key]
            for key in (
                "manifest_sha256",
                "source_sha256",
                "model_config",
                "epochs",
                "batch_size",
                "learning_rate",
                "data_seed",
                "budget",
                "weight_decay",
                "grad_clip",
                "dtype",
                "loss_reduction",
            )
        }
        cohort_fields["precision"] = run.get("precision", "fp32")
        cohort_fields["deterministic"] = run.get("deterministic", True)
        cohort = hashlib.sha256(
            json.dumps(cohort_fields, sort_keys=True).encode()
        ).hexdigest()
        for name, groups in metrics["sets"].items():
            for group, score in groups.items():
                rows.append(
                    {
                        "run": str(path.parent),
                        "cohort": cohort,
                        "split": run["split"],
                        "manifest": run["manifest_sha256"],
                        "parameters": run["parameters"],
                        "mode": run["mode"],
                        "condition": run["condition"],
                        "seed": run["seed"],
                        "set": name,
                        "group": group,
                        "accuracy": score["accuracy"],
                        "examples": score["examples"],
                        "flops": run["flops"],
                        "training_seconds": run["training_seconds"],
                        "training_examples": run["examples"],
                        "training_tokens": run["tokens"],
                        "inference_tokens": score["inference_tokens"],
                        "format_validity": score["format_validity"],
                    }
                )
    return rows


def summarize_rows(rows):
    groups = {}
    for row in rows:
        key = (row["cohort"], row["mode"], row["condition"], row["set"], row["group"])
        if row["seed"] in groups.setdefault(key, {}):
            raise ValueError(f"Duplicate seed for result group: {key}")
        groups[key][row["seed"]] = row
    aggregate = []
    for key, values in sorted(groups.items()):
        scores = [r["accuracy"] for r in values.values()]
        first = next(iter(values.values()))
        aggregate.append(
            {
                "cohort": key[0],
                "split": first["split"],
                "manifest": first["manifest"],
                "mode": key[1],
                "condition": key[2],
                "set": key[3],
                "group": key[4],
                "seeds": sorted(values),
                "seed_count": len(scores),
                "accuracy_mean": mean(scores),
                "accuracy_sd": stdev(scores) if len(scores) > 1 else None,
            }
        )
    paired = []
    for key, traces in sorted(groups.items()):
        cohort, mode, condition, name, group = key
        if condition != "trace":
            continue
        controls = ("answer", "filler", "copy") if mode == "sample" else ("answer",)
        for control in controls:
            baseline = groups.get((cohort, mode, control, name, group), {})
            seeds = sorted(set(traces) & set(baseline))
            if not seeds:
                continue
            deltas = [traces[s]["accuracy"] - baseline[s]["accuracy"] for s in seeds]
            first = next(iter(traces.values()))
            paired.append(
                {
                    "cohort": cohort,
                    "split": first["split"],
                    "manifest": first["manifest"],
                    "mode": mode,
                    "control": control,
                    "set": name,
                    "group": group,
                    "seeds": seeds,
                    "trace_minus_control_by_seed": dict(zip(seeds, deltas)),
                    "mean_difference": mean(deltas),
                    "sd_difference": stdev(deltas) if len(deltas) > 1 else None,
                }
            )
    return {
        "groups": aggregate,
        "paired_comparisons": paired,
        "note": "Only completed training and unrestricted evaluations are included. Missing seeds are reported explicitly.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs/formal")
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = collect(args.runs)
    if rows:
        with (output / "runs.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
    write_json(output / "summary.json", summarize_rows(rows))
    print(f"Collected {len(rows)} result groups in {output}")


if __name__ == "__main__":
    main()
