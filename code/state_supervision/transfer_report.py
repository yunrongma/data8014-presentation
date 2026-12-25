"""Compare direct and trace responses within each training budget."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from .data import read_rows
from .format import parse_output, target
from .transfer import ROOT, SEEDS, TASKS
from .transfer_suite import DATA, load_run, name, SETS, specs

KEYS = ("id_test", "unseen", "seen", "depth", "unseen_format", "d3", "d4")
OUT = Path("results/transfer")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)


def sources():
    data = {}
    for test in SETS:
        rows = read_rows(DATA, test)
        check(len(rows) == 5000, test)
        for row in rows:
            row["gold"] = target(row, "answer")[0]
        data[test] = rows
    return data


def verify(folder, run, data, response):
    ev = read_json(folder / "evaluation.json")
    check(ev["checkpoint_sha256"] == run["checkpoint_sha256"], folder)
    scores, unseen, values, valid = {}, {}, {}, []
    for test in SETS:
        all_y, seen = [], []
        path = folder / f"{response}-{test}.jsonl"
        with path.open() as f:
            for r, item in zip(data[test], map(json.loads, f), strict=True):
                tokens = item["tokens"]
                ok = parse_output(tokens, r, response) is not None
                correct = ok and tokens[-10:] == r["gold"]
                check(
                    item["id"] == r["id"]
                    and item["correct"] == correct
                    and item["format_valid"] == ok
                    and item["unseen"] == r["unseen"],
                    path,
                )
                all_y.append(correct)
                if test == "combination":
                    if r["unseen"]:
                        valid.append(ok)
                        unseen[r["id"]] = correct
                        values.setdefault(len(r["program"]), []).append(correct)
                    else:
                        seen.append(correct)
        check(ev[response][test]["all"]["accuracy"] == mean(all_y), path)
        if test == "combination":
            check(
                len(unseen) == len(seen) == 2500
                and len(values[3]) == len(values[4]) == 1250,
                path,
            )
            scores.update(
                unseen=mean(unseen.values()),
                seen=mean(seen),
                unseen_format=mean(valid),
                d3=mean(values[3]),
                d4=mean(values[4]),
            )
            check(scores["unseen"] == ev[response][test]["unseen"]["accuracy"], path)
        else:
            scores[test] = mean(all_y)
    return scores, unseen


def report(root, output):
    data = sources()
    entries, paired, groups, hits = [], [], {}, {}
    standard = None
    for spec in specs():
        mode, task, seed = spec
        folder = root / name(*spec)
        run = load_run(folder, spec)
        controls = [
            run[k]
            for k in (
                "model_config",
                "manifest_sha256",
                "precision",
                "data_seed",
                "max_lr",
                "weight_decay",
                "auxiliary_weight",
                "source_sha256",
            )
        ]
        if standard is None:
            standard = controls
        check(controls == standard, folder)
        check(
            (
                run["examples"] == run["auxiliary_rows"]
                if task != "step"
                else mode != "sample" or run["auxiliary_rows"] == 1500000
            ),
            folder,
        )
        for response in ["answer", "trace"] if task == "trace" else ["answer"]:
            scores, ok = verify(folder, run, data, response)
            entry = dict(
                mode=mode,
                task=task,
                response=response,
                seed=seed,
                **scores,
                **{
                    k: run[k]
                    for k in (
                        "updates",
                        "examples",
                        "auxiliary_rows",
                        "flops",
                        "target_tokens",
                    )
                },
            )
            entries.append(entry)
            groups.setdefault((mode, task, response), []).append(entry)
            hits[mode, task, response, seed] = ok
    means, differences = [], []
    for (mode, task, response), group in groups.items():
        check([r["seed"] for r in group] == list(SEEDS), group)
        means.append(
            dict(
                mode=mode,
                task=task,
                response=response,
                **{
                    k: mean(r[k] for r in group)
                    for k in (
                        *KEYS,
                        "updates",
                        "examples",
                        "auxiliary_rows",
                        "flops",
                        "target_tokens",
                    )
                },
                unseen_sd=stdev(r["unseen"] for r in group),
            )
        )
    for mode in ("sample", "compute"):
        for seed in SEEDS:
            a, b = [
                next(r for r in groups[mode, t, "answer"] if r["seed"] == seed)
                for t in ("trace", "filler")
            ]
            check(
                all(
                    a[k] == b[k]
                    for k in ("updates", "examples", "flops", "target_tokens")
                ),
                (a, b),
            )
        for label, left, right in [
            (
                "trace-direct minus repeat-direct",
                ("trace", "answer"),
                ("answer", "answer"),
            ),
            (
                "trace-direct minus filler-direct",
                ("trace", "answer"),
                ("filler", "answer"),
            ),
            ("trace-direct minus step-direct", ("trace", "answer"), ("step", "answer")),
            (
                "trace-output minus trace-direct",
                ("trace", "trace"),
                ("trace", "answer"),
            ),
        ]:
            deltas = []
            for seed in SEEDS:
                a, b = hits[(mode, *left, seed)], hits[(mode, *right, seed)]
                check(a.keys() == b.keys(), label)
                wins = sum(a[i] and not b[i] for i in a)
                losses = sum(b[i] and not a[i] for i in a)
                delta = 100 * (wins - losses) / len(a)
                paired.append(
                    dict(
                        mode=mode,
                        comparison=label,
                        seed=seed,
                        left_only=wins,
                        right_only=losses,
                        both=sum(a.values()) - wins,
                        neither=len(a) - sum(a.values()) - losses,
                        delta_pp=delta,
                    )
                )
                deltas.append(delta)
            differences.append(
                dict(
                    mode=mode,
                    comparison=label,
                    mean_pp=mean(deltas),
                    sd_pp=stdev(deltas),
                    **dict(zip(["s11", "s22", "s33"], deltas)),
                )
            )
    output.mkdir(exist_ok=True, parents=True)
    for key, records in (
        ("runs", entries),
        ("means", means),
        ("paired", paired),
        ("contrasts", differences),
    ):
        write_csv(output / (key + ".csv"), records)
    (output / "summary.json").write_text(
        json.dumps({"means": means, "contrasts": differences}, indent=2)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    report(args.root, args.output)


if __name__ == "__main__":
    main()
