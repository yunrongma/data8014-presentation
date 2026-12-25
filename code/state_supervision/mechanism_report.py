"""Summarize state placement, isolated steps and key masking."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from .data import digest, read_rows
from .format import target
from .masking import MODES
from .mechanism_suite import ROOT, SEEDS, specs
from .ops import SPLITS

ORDER = ("early", "middle", "late")
FROZEN = Path("runs/formal")
SETS = ("id_test", "combination", "depth")


def read(path):
    return json.loads(path.read_text())


def require(ok, label):
    if not ok:
        raise ValueError(label)


def dump(path, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def position(row):
    pairs = zip(row["program"], row["program"][1:])
    (a,) = [i for i, pair in enumerate(pairs, 1) if pair in SPLITS["primary"]]
    return a


def collect_run(directory, rows, manifest, condition, mode, seed):
    run = read(directory / "run.json")
    ev = read(directory / "evaluation/summary.json")
    require(
        run["status"] == "complete"
        and not ev["limited"]
        and run["updates"] == ev["updates"] == run["planned_updates"]
        and run["flops"] == run["planned_flops"]
        and run["checkpoint_sha256"]
        == ev["checkpoint_sha256"]
        == digest(directory / "final.pt")
        and run["manifest_sha256"] == manifest
        and (run["condition"], run["mode"], run["seed"]) == (condition, mode, seed)
        and all(run[k] == v for k, v in ev["identity"].items()),
        directory,
    )
    if mode == "compute":
        require(0 <= run["budget"] - run["flops"] < 4e11, directory)
    else:
        require(run["updates"] == 7820 and run["examples"] == 1000000, directory)
        if condition == "answer_step":
            require(run["independent_steps"] == 1500000, directory)
    groups = defaultdict(list)
    for name, source in rows.items():
        with (directory / "evaluation" / (name + ".jsonl")).open() as f:
            for row, rec in zip(source, map(json.loads, f), strict=True):
                require(rec["id"] == row["id"], directory)
                correct = int(rec["correct"])
                groups[name].append(correct)
                if name == "combination":
                    if row["unseen"]:
                        depth = len(row["program"])
                        groups["unseen"].append(correct)
                        groups["valid"].append(int(rec["format_valid"]))
                        groups[f"d{depth}"].append(correct)
                        # Compare final answer even when an auxiliary slot was malformed.
                        groups["answer_tail"].append(
                            int(rec["tokens"][-10:] == row["_answer"])
                        )
                        if depth == 4:
                            groups[f"pair{position(row)}"].append(correct)
                    else:
                        groups["seen"].append(correct)
        require(
            len(groups[name]) == 5000
            and mean(groups[name]) == ev["sets"][name]["all"]["accuracy"],
            directory,
        )
    require(
        len(groups["unseen"]) == 2500
        and mean(groups["unseen"]) == ev["primary_unseen_function_accuracy"],
        directory,
    )
    metrics = {key: mean(vals) for key, vals in groups.items()}
    # v1 training telemetry used positive role IDs only. Negative IDs mark
    # independent step rows, each with an answer marker, eight digits and EOS.
    target_tokens = run["target_tokens"]
    if condition == "answer_step":
        expected = 10 * (run["examples"] + run["independent_steps"])
        require(target_tokens in (10 * run["examples"], expected), directory)
        target_tokens = expected
        require(
            run["tokens"] >= target_tokens and run["padded_tokens"] >= run["tokens"],
            directory,
        )
    stats = dict(
        target_tokens=target_tokens,
        mode=mode,
        condition=condition,
        seed=seed,
        **metrics,
        updates=run["updates"],
        examples=run["examples"],
        tokens=run["tokens"],
        independent_steps=run.get("independent_steps", 0),
        flops=run["flops"],
        training_seconds=run["training_seconds"],
        source=run["source_sha256"],
    )
    return stats, run


def masks(root, rows, manifest):
    data = []
    ids = {r["id"]: len(r["program"]) for r in rows if r["unseen"]}
    for seed in SEEDS:
        path = root / "masking" / f"s{seed}"
        obj = read(path / "summary.json")
        require(
            obj["checkpoint_sha256"]
            == read(FROZEN / f"primary-sample-trace-s{seed}/run.json")[
                "checkpoint_sha256"
            ]
            and obj["identity"]["manifest_sha256"] == manifest,
            path,
        )
        seen = set()
        counts = defaultdict(lambda: dict(n=0, correct=0, valid=0, exact_suffix=0))
        with (path / "predictions.jsonl").open() as f:
            for r in map(json.loads, f):
                depth, step, mode = r["depth"], r["step"], r["mode"]
                key = (r["id"], step, mode)
                require(
                    key not in seen
                    and ids[key[0]] == depth
                    and 1 <= step < depth
                    and mode in MODES,
                    key,
                )
                seen.add(key)
                count = counts[f"d{depth}/s{step}/{mode}"]
                count["n"] += 1
                for field in ("correct", "valid", "exact_suffix"):
                    count[field] += int(r[field])
        require(len(seen) == 37500 and counts == obj["groups"], path)
        for mode in MODES:
            entries = [v for k, v in counts.items() if k.endswith("/" + mode)]
            n = sum(x["n"] for x in entries)
            data.append(
                dict(
                    seed=seed,
                    mode=mode,
                    n=n,
                    **{
                        k: sum(v[k] for v in entries) / n
                        for k in ("correct", "valid", "exact_suffix")
                    },
                )
            )
    return data


def report(root, output):
    data = Path("data/primary")
    rows = {key: read_rows(data, key) for key in SETS}
    manifest = digest(data / "manifest.json")
    for row in rows["combination"]:
        row["_answer"] = target(row, "answer")[0]
    baseline = [
        (c, m, s)
        for m in ("sample", "compute")
        for s in SEEDS
        for c in (
            ("answer", "filler", "copy", "trace")
            if m == "sample"
            else ("answer", "trace")
        )
    ]
    all_runs = []
    standard = None
    for c, m, seed in baseline + list(specs()):
        base = FROZEN if (c, m, seed) in baseline else root
        stats, run = collect_run(
            base / f"primary-{m}-{c}-s{seed}", rows, manifest, c, m, seed
        )
        controls = [
            run[k]
            for k in (
                "model_config",
                "precision",
                "batch_size",
                "data_seed",
                "learning_rate",
                "weight_decay",
                "epochs",
                "grad_clip",
                "deterministic",
            )
        ]
        if standard is None:
            standard = controls
        require(controls == standard, (c, m, seed))
        all_runs.append(stats)
    require(
        len({r["source"] for r in all_runs[len(baseline) :]}) == 1,
        "mixed extension code",
    )
    mask_rows = masks(root, rows["combination"], manifest)
    output.mkdir(exist_ok=True, parents=True)
    dump(output / "runs.csv", all_runs)
    dump(output / "masks.csv", mask_rows)
    grouped = defaultdict(list)
    for r in all_runs:
        grouped[r["mode"], r["condition"]].append(r)
    means = []
    for (m, c), records in grouped.items():
        require([r["seed"] for r in records] == list(SEEDS), (m, c))
        means.append(
            dict(
                mode=m,
                condition=c,
                **{
                    k: mean(r[k] for r in records)
                    for k in records[0]
                    if k not in ("mode", "condition", "seed", "source")
                },
                unseen_sd=stdev(r["unseen"] for r in records),
            )
        )
    dump(output / "means.csv", means)
    contrasts = []
    for m in ("sample", "compute"):
        for a, b in (("answer_step", "answer"), ("trace", "answer_step")):
            diffs = [
                100 * (x["unseen"] - y["unseen"])
                for x, y in zip(grouped[m, a], grouped[m, b])
            ]
            contrasts.append(
                dict(
                    mode=m,
                    contrast=a + " minus " + b,
                    mean_pp=mean(diffs),
                    sd_pp=stdev(diffs),
                    **dict(zip(["s11", "s22", "s33"], diffs)),
                )
            )
    dump(output / "paired.csv", contrasts)
    support = [
        sum(
            len(r["program"]) == 4 and r["unseen"] and position(r) == j
            for r in rows["combination"]
        )
        for j in (1, 2, 3)
    ]
    alignment = []
    for i, seed in enumerate(SEEDS):
        grid = [
            [grouped["sample", c][i]["pair" + str(j)] for j in (1, 2, 3)] for c in ORDER
        ]
        # Equal cell weights balance row and column main effects.
        matched = mean(grid[j][j] for j in range(3))
        unmatched = mean(grid[j][k] for j in range(3) for k in range(3) if j != k)
        alignment.append(
            dict(
                seed=seed,
                matched=matched,
                unmatched=unmatched,
                difference_pp=100 * (matched - unmatched),
            )
        )
    dump(output / "alignment.csv", alignment)
    detail = {
        "unseen_d4_pair_support": support,
        "means": means,
        "paired": contrasts,
        "alignment": alignment,
        "mask_means": {
            mode: {
                k: mean(r[k] for r in mask_rows if r["mode"] == mode)
                for k in ("correct", "valid", "exact_suffix")
            }
            for mode in MODES
        },
    }
    (output / "summary.json").write_text(json.dumps(detail, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=Path("results/mechanisms"))
    args = parser.parse_args()
    report(args.root, args.output)


if __name__ == "__main__":
    main()
