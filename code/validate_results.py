"""Check the archived results and data splits without running a model."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics as stats
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from state_supervision.data import FILES, generate, read_rows
from state_supervision.ops import SPLITS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data_and_results"
SEEDS = (11, 22, 33)
if not __debug__:
    raise SystemExit("Run without -O to enable the validation checks.")


def rows(filename):
    with (RESULTS / filename).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def placement(support):
    layouts = ("early", "middle", "late")
    records = rows("mechanisms/runs.csv")
    gaps, contrasts, middle, outer = [], [], [], []
    for seed in SEEDS:
        subset = {
            r["condition"]: r
            for r in records
            if int(r["seed"]) == seed and r["mode"] == "sample"
        }
        scores, other = [], []
        for j, layout in enumerate(layouts):
            key = "pair" + str(j + 1)
            cells = {name: float(subset[name][key]) for name in (*layouts, "outer")}
            for rate in cells.values():
                assert math.isclose(
                    rate * support[j], round(rate * support[j]), abs_tol=1e-8
                )
            scores.append(cells[layout])
            alternatives = [cells[k] for k in layouts if k != layout]
            other.extend(alternatives)
            margin = 100 * (cells[layout] - max(alternatives))
            gaps.append(margin)
            middle.append(cells["middle"])
            outer.append(cells["outer"])
            print(
                f"Seed {seed}, pair {j+1}-{j+2}, aligned {100*cells[layout]:.2f}%, "
                f"lead over best other single state {margin:.2f} pp"
            )
        contrasts.append(100 * (stats.mean(scores) - stats.mean(other)))
    assert len(gaps) == 9 and round(min(gaps), 2) == 11.81
    assert (
        round(stats.mean(contrasts), 2) == 46.35
        and round(stats.stdev(contrasts), 2) == 4.86
    )
    for values, expected in [
        (middle, [33.79, 99.72, 68.83]),
        (outer, [99.87, 57.12, 99.15]),
    ]:
        assert [round(100 * stats.mean(values[i::3]), 2) for i in range(3)] == expected
        print("Middle" if values is middle else "Outer", expected)


def counts(records, metric):
    n = correct = 0
    for item in records:
        info = item[metric]
        if info["eligible"]:
            raw = info["eligible"] * info["rate"]
            assert math.isclose(raw, round(raw), abs_tol=1e-8)
            n += info["eligible"]
            correct += round(raw)
    return correct, n


def statistical_checks():
    archive = json.loads((RESULTS / "all_24_runs_summary.json").read_text())
    for name, record in archive.items():
        lo, hi = record["comb_unseen_ci95"]
        assert 0 <= lo <= record["comb_unseen_acc"] <= hi <= 1, name
    print(f"Checked the bounds of {len(archive)} stored intervals. No resampling.")

    keys = ("cohort", "split", "manifest", "mode", "condition", "set", "group")
    grouped = {}
    for row in rows("runs.csv"):
        key = tuple(row[k] for k in keys)
        seed = int(row["seed"])
        scores = grouped.setdefault(key, {})
        assert seed not in scores, (key, seed)
        scores[seed] = float(row["accuracy"])
    summary = json.loads((RESULTS / "summary.json").read_text())
    for group in summary["groups"]:
        key = tuple(group[k] for k in keys)
        scores = grouped.pop(key)
        assert sorted(scores) == group["seeds"] == list(SEEDS), key
        assert len(scores) == group["seed_count"]
        assert math.isclose(
            stats.mean(scores.values()), group["accuracy_mean"], abs_tol=1e-12
        ), key
        assert math.isclose(
            stats.stdev(scores.values()), group["accuracy_sd"], abs_tol=1e-12
        ), key
    assert not grouped
    print(f"Checked means and standard deviations for {len(summary['groups'])} groups.")

    subset = [
        r
        for r in rows("runs.csv")
        if r["split"] == "primary"
        and r["mode"] == "sample"
        and r["condition"] == "trace"
        and r["set"] == "depth"
        and r["group"] == "depth/5"
    ]
    subset.sort(key=lambda r: int(r["seed"]))
    assert [int(r["seed"]) for r in subset] == list(SEEDS)
    valid, totals = [], []
    for seed, rec in zip(SEEDS, subset):
        run = archive[f"primary-sample-trace-s{seed}"]
        assert int(rec["examples"]) == 1250
        assert float(rec["accuracy"]) == run["depth_by_d"]["5"] == 0
        rate = float(rec["format_validity"])
        assert rate == run["depth_fmt_by_d"]["5"]
        assert math.isclose(rate * 1250, round(rate * 1250), abs_tol=1e-8)
        valid.append(round(rate * 1250))
        totals.append(int(rec["inference_tokens"]))
    assert valid == [0, 397, 0] and round(100 * sum(valid) / 3750, 2) == 10.59
    assert totals == [46250, 50247, 46250]
    assert [round(t / 1250, 2) for t in totals] == [37, 40.20, 37]
    print(
        "Five-step valid formats per 1,250, seeds 11/22/33:",
        valid,
        "token totals:",
        totals,
    )

    check_overlap(sum(int(r["examples"]) for r in subset))

    data = json.loads((RESULTS / "diagnostics_27_summary.json").read_text())
    probes = [
        data[f"primary-sample-trace-s{s}"]["depth"]["probes"]["all"] for s in SEEDS
    ]
    by_seed = [counts([p], "generated_prefix") for p in probes]
    assert by_seed == [(167, 412), (76, 433), (105, 386)]
    assert [round(100 * a / b, 2) for a, b in by_seed] == [40.53, 17.55, 27.20]
    a, b = counts(probes, "generated_prefix")
    mean_rate = 100 * stats.mean(n / d for n, d in by_seed)
    assert (a, b) == (348, 1231)
    assert round(mean_rate, 2) == 28.43 and round(100 * a / b, 2) == 28.27
    print(
        "Generated prefixes:",
        by_seed,
        f"seed mean {mean_rate:.2f}%, pooled {a}/{b} = {100*a/b:.2f}%",
    )


def check_overlap(total):
    """Use the two historical event totals to bound their overlap."""
    events = json.loads((RESULTS / "depth5_counts.json").read_text())
    assert (events["split"], events["mode"], events["condition"]) == (
        "primary", "sample", "trace"
    )
    assert events["depth"] == 5 and events["seeds"] == list(SEEDS)
    assert events["total"] == total
    first = events["first_error_at_step_one"]
    stopped = events["ended_at_37_tokens"]
    assert 0 <= first <= total and 0 < stopped <= total
    overlap = max(0, first + stopped - total)
    assert overlap == 2975
    assert (round(100 * overlap / total, 2), round(100 * overlap / stopped, 2)) == (
        79.33,
        90.04,
    )
    print(
        "Overlap lower bound from archived counts:",
        overlap,
        f"of {stopped} ({100*overlap/stopped:.2f}%).",
    )
    print(
        "The original event counts cannot be recomputed from the available aggregates."
    )


def diagnostics():
    data = json.loads((RESULTS / "diagnostics_27_summary.json").read_text())
    assert len(data) == 9
    for task in ("combination", "depth"):
        primary = [data[f"primary-sample-trace-s{s}"][task] for s in SEEDS]
        sham = counts(primary, "sham")
        edited = counts(primary, "substitution")
        assert (sham, edited) == (
            ((2997, 2997), (2827, 2997))
            if task == "combination"
            else ((34, 2964), (36, 2964))
        )
        print(
            task, "equal exposure, full continuation (unchanged / edited)", sham, edited
        )
        all_runs = [run[task] for run in data.values()]
        assert sum(r["examples"] for r in all_runs) == 9000
        answer, full = (
            counts(all_runs, k) for k in ("repair", "repair_valid_continuation")
        )
        assert (answer, full) == (
            ((7, 7), (7, 7)) if task == "combination" else ((1, 3949), (0, 3949))
        )
        print(
            task, "all models, repair (final answer / full continuation)", answer, full
        )


def support(root, split, regenerate):
    base = root / split
    manifest = json.loads((RESULTS / (split + "_manifest.json")).read_text())
    if regenerate:
        generate(base, split=split, seed=manifest["seed"])
    for f in FILES:
        raw = (base / (f + ".jsonl")).read_bytes().replace(b"\r\n", b"\n")
        variants = (raw, raw.replace(b"\n", b"\r\n"))
        assert manifest["files"][f]["sha256"] in {
            hashlib.sha256(v).hexdigest() for v in variants
        }, f
    seen = set(manifest["training_functions"])
    perms = {s.split(":")[0] for s in seen}
    comb = [r for r in read_rows(base, "combination") if r["function"] not in seen]
    assert len(comb) == 2500
    assert len({r["function"] for r in comb}) == {"primary": 35, "secondary": 31}[split]
    for depth in (3, 4):
        group = [r for r in comb if len(r["program"]) == depth]
        novel = sum(r["function"].split(":")[0] not in perms for r in group)
        assert len(group) == 1250 and novel == (0 if depth == 3 else 1250)
        print(split, depth, "unseen permutation", novel, "/", len(group))
    if split != "primary":
        return
    locations = Counter()
    for r in group:
        seq = r["program"]
        (index,) = [
            i for i, pair in enumerate(zip(seq, seq[1:])) if pair in SPLITS[split]
        ]
        locations[index] += 1
    totals = [locations[j] for j in range(3)]
    assert totals == [508, 234, 508]
    placement(totals)
    tasks = read_rows(base, "depth")
    sets = {4: [r for r in read_rows(base, "id_test") if len(r["program"]) == 4]}
    sets.update({d: [r for r in tasks if len(r["program"]) == d] for d in range(5, 9)})
    common = set.intersection(
        *[{r["function"] for r in items} for items in sets.values()]
    )
    n = [sum(r["function"] in common for r in items) for items in sets.values()]
    assert len(common) == 63 and n == [1101, 425, 398, 255, 250] and sum(n[1:]) == 1328
    assert sum(r["function"] in seen for r in tasks) == 2397
    print("Primary shared functions", len(common), "question counts by depth 4 to 8", n)
    # Exact all-correct and all-wrong totals determine every subset score.
    for name, rate in [("id_test", 1.0), ("depth", 0.0)]:
        results = [
            r
            for r in rows("runs.csv")
            if r["set"] == name
            and r["group"] == "all"
            and r["condition"] == "trace"
            and r["mode"] == "sample"
            and r["split"] == split
        ]
        assert sorted(int(r["seed"]) for r in results) == list(SEEDS)
        assert all(
            float(r["accuracy"]) == rate and int(r["examples"]) == 5000 for r in results
        )


def check_controls(root):
    """Check control groups and reconstruct the sampled intervention positions."""
    from random import Random
    from state_supervision.ops import execute

    sets_by_split = {}
    for split in ("primary", "secondary"):
        bank = {}
        seen = set()
        for name in FILES:
            records = read_rows(root / split, name)
            bank[name] = {(tuple(r["x"]), tuple(r["program"])) for r in records}
            assert len(bank[name]) == len(records) and bank[name].isdisjoint(seen)
            seen.update(bank[name])
        sets_by_split[split] = bank
    overlap = {
        n: len(sets_by_split["primary"][n] & sets_by_split["secondary"][n])
        for n in FILES
    }
    assert overlap == dict(
        train=37159, id_val=3720, id_test=2944, combination=0, depth=295
    )
    print("Between-split intersections of (input, program)", overlap)

    by_pair = [[], [], []]
    questions = read_rows(root / "primary", "combination")
    unseen = [r for r in questions if r["unseen"]]
    for q in unseen:
        seq = q["program"]
        if len(seq) == 4:
            (i,) = [
                j
                for j, pair in enumerate(zip(seq, seq[1:]))
                if pair in SPLITS["primary"]
            ]
            by_pair[i].append(q["function"])
    sigs = [set(group) for group in by_pair]
    assert [len(s) for s in sigs] == [13, 6, 13]
    assert not (sigs[1] & (sigs[0] | sigs[2]))
    changed = [sum(s.split(":")[1] != "01234567" for s in g) for g in by_pair]
    assert changed == [156, 0, 157]
    print(
        "Placement rows, distinct functions",
        list(map(len, sigs)),
        "nonidentity symbol maps",
        changed,
    )
    boundaries = sum(len(r["program"]) - 1 for r in unseen)
    assert (len(unseen), boundaries) == (2500, 6250)
    scores = sorted(
        (r for r in rows("mechanisms/masks.csv") if r["mode"] == "latest_only"),
        key=lambda r: int(r["seed"]),
    )
    assert [int(r["n"]) for r in scores] == [6250] * 3
    assert [round(100 * float(r["valid"]), 2) for r in scores[1:]] == [77.49, 77.34]
    assert (
        round(100 * (float(scores[1]["correct"]) - float(scores[2]["correct"])), 2)
        == 31.17
    )
    print(f"First boundaries {len(unseen)}/{boundaries} = {len(unseen)/boundaries:.0%}")

    dual = {
        (r["mode"], r["response"], int(r["seed"])): r
        for r in rows("transfer/runs.csv")
        if r["task"] == "trace"
    }
    for mode, direct in [("sample", 11.96), ("compute", 7.57)]:
        long_scores = []
        for seed in SEEDS:
            ans, trace = [dual[mode, kind, seed] for kind in ("answer", "trace")]
            assert float(trace["unseen"]) > float(ans["unseen"])
            assert float(ans["depth"]) > float(trace["depth"]) == 0
            long_scores.append(float(ans["depth"]))
        assert round(100 * stats.mean(long_scores), 2) == direct
        print("Dual task", mode, "direct vs trace on long programs", direct, "vs 0%")

    archive = json.loads((RESULTS / "diagnostics_27_summary.json").read_text())
    for task in ("combination", "depth"):
        runs = [archive[f"primary-sample-trace-s{s}"][task] for s in SEEDS]
        assert all(r["seed"] == 2026 and r["examples"] == 1000 for r in runs)
        items = read_rows(root / "primary", task)
        # The original diagnostics.py resets the RNG after shuffling questions.
        Random(2026).shuffle(items)
        rng = Random(2026)
        operations, expected, first = Counter(), Counter(), 0
        for row in items[:1000]:
            seq = row["program"]
            k = len(seq)
            step = rng.randrange(1, k + 1)
            operations[seq[step - 1]] += 1
            first += int(step == 1)
            # Another, independent draw specifies the edit and unchanged control.
            t = rng.randrange(1, k)
            prefix = f"depth/{k}/step/{t}/"
            expected[prefix + "sampled"] += 1
            gold = execute(row["x"], seq)
            state = list(gold[t])
            j = rng.randrange(8)
            state[j] = (state[j] + rng.randrange(1, 8)) % 8
            altered = execute(state, seq[t:])[-1] != gold[-1]
            expected[prefix + ("eligible" if altered else "excluded_same_answer")] += 1
        ns, correct = [], []
        for run in runs:
            assert expected == Counter(run["intervention_counts"])
            for op, n in operations.items():
                assert run["probes"]["operation/" + op]["gold_prefix"]["eligible"] == n
            eligible = {
                tuple(map(int, (k.split("/")[1], k.split("/")[3]))): v
                for k, v in run["intervention_counts"].items()
                if k.endswith("/eligible")
            }
            n = sum(v for (k, t), v in eligible.items() if k - t == 1)
            c, total = counts([run], "sham")
            assert sum(eligible.values()) == total
            ns.append(n)
            correct.append(c)
        if task == "combination":
            assert ns == [419] * 3 and correct == [999] * 3
            print(
                "Combination, unchanged, one remaining",
                sum(ns),
                "of",
                sum(ns),
                "correct",
            )
        else:
            assert ns == [215] * 3 and correct == [10, 6, 18]
            assert first == 171
            denominators = [
                r["probes"]["all"]["generated_prefix"]["eligible"] for r in runs
            ]
            assert denominators == [412, 433, 386]
            start = first * len(runs)
            assert (start, sum(denominators) - start) == (513, 718)
            print(
                f"First steps {start}/{sum(denominators)} ({start/sum(denominators):.2%}), "
                f"{sum(denominators)-start} nonempty prefixes"
            )
            upper = sum(correct) / sum(ns)
            assert round(upper * 100, 2) == 5.27
            print(
                f"Depth, unchanged, one remaining. Upper bound {sum(correct)}/{sum(ns)}"
                f" = {upper:.2%}. The success count in this subset is unknown."
            )


def check_runs() -> None:
    """Count trained models once, even if a checkpoint has two response modes."""
    base = json.loads((RESULTS / "all_24_runs_summary.json").read_text())
    plan = json.loads((RESULTS / "plan.json").read_text())
    expected = {
        f"{split}-{budget}-{method}-s{seed}"
        for split, budget, methods in [
            ("primary", "sample", ("answer", "trace", "filler", "copy")),
            ("primary", "compute", ("answer", "trace")),
            ("secondary", "compute", ("answer", "trace")),
        ]
        for method in methods
        for seed in SEEDS
    }
    assert len(plan) == 24 and {p["name"] for p in plan} == set(base) == expected
    assert sum(len(p["diagnostics"]) for p in plan) == 27
    for row in rows("runs.csv"):
        key = "-".join([row["split"], row["mode"], row["condition"], "s" + row["seed"]])
        record = base[key]
        assert int(row["parameters"]) == 4_738_816
        assert int(row["flops"]) == record["flops"]
        assert int(row["training_examples"]) == record["examples"]
        if row["mode"] == "compute":
            assert record["flops"] <= 720_192_000_000_000
        else:
            assert record["examples"] == 1_000_000
        groups = {
            ("id_test", "all"): "id_test_acc",
            ("combination", "seen"): "comb_seen_acc",
            ("combination", "unseen"): "comb_unseen_acc",
            ("depth", "all"): "depth_all_acc",
        }
        metric = groups.get((row["set"], row["group"]))
        if metric:
            assert math.isclose(float(row["accuracy"]), record[metric]), (key, metric)

    extra = {
        (mode, method, seed)
        for mode in ("sample", "compute")
        for method in ("early", "middle", "late", "outer", "answer_step")
        if mode == "sample" or method == "answer_step"
        for seed in SEEDS
    }
    mechanisms = rows("mechanisms/runs.csv")
    models = {(r["mode"], r["condition"], int(r["seed"])) for r in mechanisms}
    reused = {
        (r["mode"], r["condition"], r["seed"])
        for r in base.values()
        if r["split"] == "primary"
    }
    assert len(mechanisms) == len(models) and models == extra | reused
    dual = rows("transfer/runs.csv")
    responses = {(r["mode"], r["task"], int(r["seed"]), r["response"]) for r in dual}
    pairs = {
        (mode, task, seed)
        for mode in ("sample", "compute")
        for task in ("answer", "filler", "trace", "step")
        for seed in SEEDS
    }
    expected_responses = {(*key, "answer") for key in pairs}
    expected_responses.update((*key, "trace") for key in pairs if key[1] == "trace")
    assert len(dual) == len(responses) and responses == expected_responses
    assert len(base) + len(extra) + len(pairs) == 66

    for r in rows("transfer/means.csv"):
        selected = [
            item
            for item in dual
            if all(item[k] == r[k] for k in ("mode", "task", "response"))
        ]
        assert len(selected) == len(SEEDS)
        for metric in ("unseen", "depth", "seen", "id_test"):
            assert math.isclose(
                stats.mean(float(x[metric]) for x in selected),
                float(r[metric]),
                abs_tol=1e-12,
            )
    print("Checked 24 base, 18 additional and 24 dual-task runs.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, help="Parent of the primary and secondary directories"
    )
    args = parser.parse_args()
    check_runs()
    statistical_checks()
    diagnostics()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        data = args.data or work / "data"
        for split in SPLITS:
            support(data, split, args.data is None)
        check_controls(data)
    print("All checks passed.")


if __name__ == "__main__":
    main()
