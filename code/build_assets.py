"""Rebuild the LaTeX table rows and PGFPlots sources from the saved runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data_and_results"
OUTPUT = ROOT / "code" / "artifacts"
SEEDS = (11, 22, 33)
CONDITIONS = (
    ("primary", "sample", "answer"),
    ("primary", "sample", "filler"),
    ("primary", "sample", "copy"),
    ("primary", "sample", "trace"),
    ("primary", "compute", "answer"),
    ("primary", "compute", "trace"),
    ("secondary", "compute", "answer"),
    ("secondary", "compute", "trace"),
)


def read_json(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def read_csv(name: str) -> list[dict]:
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def percentage(value: float) -> str:
    return f"{100 * value:.2f}"


def cell(row: dict) -> str:
    return (
        "$"
        + percentage(row["accuracy_mean"])
        + r"\pm"
        + percentage(row["accuracy_sd"])
        + "$"
    )


def write_table(folder: Path, name: str, text: str) -> None:
    (folder / name).write_text(text + "\n", encoding="utf-8")


def base_groups() -> dict:
    """Check the summary against the three seed rows before using its mean and SD."""
    keys = ("split", "mode", "condition", "set", "group")
    scores = {}
    for row in read_csv("runs.csv"):
        group = tuple(row[key] for key in keys)
        seed = int(row["seed"])
        members = scores.setdefault(group, {})
        if seed in members:
            raise ValueError(f"Duplicate result for {group}, seed {seed}")
        members[seed] = float(row["accuracy"])
    groups = {}
    for row in read_json("summary.json")["groups"]:
        group = tuple(row[key] for key in keys)
        members = scores[group]
        if group in groups or set(members) != set(SEEDS):
            raise ValueError(f"Unexpected seeds or duplicate group for {group}")
        if not math.isclose(
            statistics.mean(members.values()), row["accuracy_mean"], abs_tol=1e-12
        ):
            raise ValueError(f"Different mean for {group}")
        if not math.isclose(
            statistics.stdev(members.values()), row["accuracy_sd"], abs_tol=1e-12
        ):
            raise ValueError(f"Different SD for {group}")
        groups[group] = row
    if groups.keys() != scores.keys():
        raise ValueError("CSV and JSON group names differ")
    return groups


def transfer_groups() -> dict:
    return {
        (row["mode"], row["task"], row["response"]): row
        for row in read_json("transfer/summary.json")["means"]
    }


PRE = r"""\documentclass[tikz,border=3pt]{standalone}
\usepackage{pgfplots,times}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.18,every axis/.append style={font=\small,tick label style={font=\small},label style={font=\small},title style={font=\small},axis line style={gray!65},grid style={gray!18},ymajorgrids=true,axis on top,legend style={font=\footnotesize,draw=none}}}
\definecolor{ans}{HTML}{386A93}
\definecolor{tra}{HTML}{2D7955}
\definecolor{fil}{HTML}{9299A5}
\definecolor{cop}{HTML}{C88A46}
\begin{document}
"""
POST = "\n\\end{document}\n"


def write_figure(folder: Path, name: str, body: str) -> None:
    (folder / f"{name}.tex").write_text(PRE + body + POST, encoding="utf-8")


def base_tables(tables, groups, runs) -> None:
    rows = []
    for split, mode, c in CONDITIONS:
        label = ("Primary" if split == "primary" else "Secondary") + (
            "/E" if mode == "sample" else "/C"
        )
        values = [
            groups[split, mode, c, s, gr]
            for s, gr in [
                ("id_test", "all"),
                ("combination", "seen"),
                ("combination", "unseen"),
                ("depth", "all"),
            ]
        ]
        rows.append(
            label
            + " & "
            + c.title()
            + " & "
            + " & ".join(cell(v) for v in values)
            + r" \\"
        )
    write_table(tables, "base_rows.tex", "\n".join(rows))
    strata = []
    for split, mode, c in CONDITIONS:
        directions = (
            ["END-ROT", "ROT-END"] if split == "primary" else ["PAIR-ROT", "ROT-PAIR"]
        )
        values = [
            groups[split, mode, c, "combination", f"stratum/d{d}/{di}/unseen"]
            for d in [3, 4]
            for di in directions
        ]
        strata.append(
            ("P" if split == "primary" else "S")
            + ("/E" if mode == "sample" else "/C")
            + " & "
            + c.title()
            + " & "
            + " & ".join(cell(v) for v in values)
            + r" \\"
        )
    write_table(tables, "strata_rows.tex", "\n".join(strata))
    resources = []
    for split, mode, c in CONDITIONS:
        records = [
            v
            for v in runs.values()
            if (v["split"], v["mode"], v["condition"]) == (split, mode, c)
        ]

        def mean(k):
            return statistics.mean(v[k] for v in records)

        resources.append(
            ("P" if split == "primary" else "S")
            + ("/E" if mode == "sample" else "/C")
            + " & "
            + c.title()
            + f" & {mean('updates'):,.0f} & {mean('examples'):,.0f} & {mean('flops')/1e12:,.2f} & {mean('training_seconds'):.1f} & {mean('peak_cuda_memory_bytes')/2**20:.1f}"
            + r" \\"
        )
    write_table(tables, "resource_rows.tex", "\n".join(resources))


def dual_table(tables, dual) -> None:
    rows = []
    for task, response, label in [
        ("answer", "answer", "Repeated Answer / direct"),
        ("filler", "answer", "Filler / direct"),
        ("step", "answer", "Isolated Step / direct"),
        ("trace", "answer", "Trace / direct"),
        ("trace", "trace", "Same Trace weights / trace"),
    ]:
        values = [dual[m, task, response] for m in ["sample", "compute"]]
        rows.append(
            label
            + " & "
            + " & ".join(
                "$"
                + percentage(v["unseen"])
                + r"\pm"
                + percentage(v["unseen_sd"])
                + "$"
                for v in values
            )
            + r" \\"
        )
    write_table(tables, "transfer_rows.tex", "\n".join(rows))


def placement_table(tables, mechanisms) -> None:
    placement = {
        x["condition"]: x for x in mechanisms["means"] if x["mode"] == "sample"
    }
    rows = []
    for pos, n in enumerate(mechanisms["unseen_d4_pair_support"], 1):
        cells = []
        for j, c in enumerate(["early", "middle", "late"], 1):
            s = percentage(placement[c][f"pair{pos}"])
            cells.append(r"\textbf{" + s + "}" if j == pos else s)
        rows.append(f"{pos}--{pos+1} & {n} & " + " & ".join(cells) + r" \\")
    write_table(tables, "placement_rows.tex", "\n".join(rows))


def probe_tables(tables, diagnostics) -> None:
    probe_rows = []
    intervention_rows = []
    for split, mode in [
        ("primary", "sample"),
        ("primary", "compute"),
        ("secondary", "compute"),
    ]:
        for setn in ["combination", "depth"]:
            probes = [
                diagnostics[f"{split}-{mode}-trace-s{s}"][setn] for s in [11, 22, 33]
            ]
            values = [
                statistics.mean(x["probes"]["all"][k]["rate"] for x in probes)
                for k in ["single_operation", "gold_prefix", "generated_prefix"]
            ]
            n = sum(x["probes"]["all"]["generated_prefix"]["eligible"] for x in probes)
            probe_rows.append(
                ("P" if split == "primary" else "S")
                + ("/E" if mode == "sample" else "/C")
                + " & "
                + ("Combination" if setn == "combination" else "Depth 5--8")
                + " & "
                + " & ".join(percentage(v) for v in values)
                + f" & {n:,}/3,000"
                + r" \\"
            )
        for seed in [11, 22, 33]:
            x = diagnostics[f"{split}-{mode}-trace-s{seed}"]["combination"]
            cats = x["substitution_answer_categories"]
            intervention_rows.append(
                ("P" if split == "primary" else "S")
                + ("/E" if mode == "sample" else "/C")
                + f" & {seed} & "
                + str(x["substitution"]["eligible"])
                + " & "
                + percentage(x["substitution"]["rate"])
                + " & "
                + percentage(x["sham"]["rate"])
                + " & "
                + str(cats.get("alternate", 0))
                + " & "
                + str(cats.get("retained_original", 0))
                + " & "
                + str(cats.get("other_or_invalid", 0))
                + " & "
                + str(x["repair_eligible_errors"])
                + r" \\"
            )
    write_table(tables, "probe_rows.tex", "\n".join(probe_rows))
    write_table(tables, "intervention_rows.tex", "\n".join(intervention_rows))


def mask_table(tables, mechanisms) -> None:
    mask_rows = []
    mask_labels = {
        "visible": "Full context",
        "hide_input": "Hide input",
        "hide_previous": "Hide previous string",
        "hide_latest": "Hide latest state",
        "latest_only": "Latest digits only",
        "no_digits": "Hide all state/input digits",
    }
    mask_records = read_csv("mechanisms/masks.csv")
    for mode in mask_labels:
        records = sorted(
            [x for x in mask_records if x["mode"] == mode], key=lambda x: int(x["seed"])
        )
        mu = mechanisms["mask_means"][mode]
        mask_rows.append(
            mask_labels[mode]
            + " & "
            + " & ".join(percentage(float(x["correct"])) for x in records)
            + " & "
            + percentage(mu["correct"])
            + " & "
            + percentage(mu["valid"])
            + r" \\"
        )
    write_table(tables, "mask_rows.tex", "\n".join(mask_rows))


def seed_table(tables, runs) -> None:
    run_rows = []
    for name, x in sorted(runs.items()):
        run_rows.append(
            name.replace("primary", "P")
            .replace("secondary", "S")
            .replace("sample", "E")
            .replace("compute", "C")
            + " & "
            + f"{x['training_seconds']:.1f}"
            + " & "
            + " & ".join(
                percentage(x[k])
                for k in [
                    "id_test_acc",
                    "comb_seen_acc",
                    "comb_unseen_acc",
                    "depth_all_acc",
                ]
            )
            + r" \\"
        )
    write_table(tables, "run_rows.tex", "\n".join(run_rows))


def paired_table(tables, transfer) -> None:
    paired_rows = []
    for x in transfer["contrasts"]:
        paired_rows.append(
            ("E" if x["mode"] == "sample" else "C")
            + " & "
            + x["comparison"]
            .replace("trace-output", "Trace output")
            .replace("trace-direct", "Trace direct")
            .replace("filler-direct", "Filler direct")
            .replace("repeat-direct", "Repeat direct")
            .replace("step-direct", "Step direct")
            .replace("minus", r"$-$")
            + " & "
            + " & ".join(
                f"{x[k]:+.2f}" for k in ["s11", "s22", "s33", "mean_pp", "sd_pp"]
            )
            + r" \\"
        )
    write_table(tables, "paired_transfer_rows.tex", "\n".join(paired_rows))


def table_macros(tables) -> None:
    macros = []
    for table in sorted(tables.glob("*_rows.tex")):
        name = "Report" + "".join(v.title() for v in table.stem.split("_"))
        macros.append(
            chr(92)
            + "newcommand{"
            + chr(92)
            + name
            + "}{%\n"
            + table.read_text().rstrip()
            + "%\n}\n"
        )
    write_table(tables, "table_macros.tex", "\n".join(macros))


def report_numbers(tables, groups, dual, mechanisms, diagnostics) -> None:
    facts = {}
    facts["PrimaryAnswer"] = (
        groups["primary", "sample", "answer", "combination", "unseen"]["accuracy_mean"]
        * 100
    )
    facts["PrimaryFiller"] = (
        groups["primary", "sample", "filler", "combination", "unseen"]["accuracy_mean"]
        * 100
    )
    facts["PrimaryCopy"] = (
        groups["primary", "sample", "copy", "combination", "unseen"]["accuracy_mean"]
        * 100
    )
    facts["SecondaryAnswer"] = (
        groups["secondary", "compute", "answer", "combination", "unseen"][
            "accuracy_mean"
        ]
        * 100
    )
    facts["SecondaryTrace"] = (
        groups["secondary", "compute", "trace", "combination", "unseen"][
            "accuracy_mean"
        ]
        * 100
    )
    facts["PlacementAligned"] = (
        statistics.mean(x["matched"] for x in mechanisms["alignment"]) * 100
    )
    facts["PlacementOther"] = (
        statistics.mean(x["unmatched"] for x in mechanisms["alignment"]) * 100
    )
    facts["PlacementGap"] = statistics.mean(
        x["difference_pp"] for x in mechanisms["alignment"]
    )
    facts["PlacementGapSD"] = statistics.stdev(
        x["difference_pp"] for x in mechanisms["alignment"]
    )
    facts["SampleDirect"] = dual["sample", "trace", "answer"]["unseen"] * 100
    facts["SampleTrace"] = dual["sample", "trace", "trace"]["unseen"] * 100
    facts["ComputeDirect"] = dual["compute", "trace", "answer"]["unseen"] * 100
    facts["ComputeTrace"] = dual["compute", "trace", "trace"]["unseen"] * 100
    facts["GoldPrefixDepth"] = (
        statistics.mean(
            diagnostics[f"primary-sample-trace-s{s}"]["depth"]["probes"]["all"][
                "gold_prefix"
            ]["rate"]
            for s in [11, 22, 33]
        )
        * 100
    )
    write_table(
        tables,
        "facts.tex",
        "\n".join(
            chr(92) + "newcommand{" + chr(92) + k + "}{" + f"{v:.2f}" + "}"
            for k, v in facts.items()
        ),
    )


def accuracy_figure(figures, groups) -> None:
    pairs = []
    for c in ["answer", "filler", "copy", "trace"]:
        x = groups["primary", "sample", c, "combination", "unseen"]
        pairs.append((x["accuracy_mean"] * 100, x["accuracy_sd"] * 100))
    body = r"""\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.05cm},width=7.0cm,height=5.15cm,ymin=0,ymax=115,ytick={0,25,50,75,100},ylabel={Strict accuracy (\%)}]
\nextgroupplot[title={(a) Primary: equal exposure},xtick={1,2,3,4},xticklabels={Answer,Filler,Copy,Trace},x tick label style={rotate=20,anchor=east},ybar,bar shift=0pt,bar width=15pt,xmin=.4,xmax=4.6]
"""
    for i, (c, (mu, sd)) in enumerate(zip(["ans", "fil", "cop", "tra"], pairs), 1):
        body += (
            r"\addplot+[fill="
            + c
            + ",draw="
            + c
            + r",error bars/.cd,y dir=both,y explicit] coordinates {("
            + str(i)
            + f",{mu:.8f}) +- (0,{sd:.8f})"
            + r"};"
            + "\n"
        )
    body += r"""\nextgroupplot[title={(b) Matched training FLOPs},xtick={1,2},xticklabels={Primary,Secondary},ybar,bar width=15pt,xmin=.4,xmax=2.6,ylabel={},legend style={at={(.5,-.24)},anchor=north,legend columns=2,fill=white},enlarge x limits=.12]
"""
    for c, col in [("answer", "ans"), ("trace", "tra")]:
        coords = " ".join(
            f"({i},{groups[s,'compute',c,'combination','unseen']['accuracy_mean']*100:.8f}) +- (0,{groups[s,'compute',c,'combination','unseen']['accuracy_sd']*100:.8f})"
            for i, s in [(1, "primary"), (2, "secondary")]
        )
        body += (
            r"\addplot+[fill="
            + col
            + ",draw="
            + col
            + r",error bars/.cd,y dir=both,y explicit] coordinates {"
            + coords
            + r"};"
            + "\n"
        )
    body += r"\legend{Answer,Trace}\end{groupplot}\end{tikzpicture}"
    write_figure(figures, "main_comparison", body)


def depth_figure(figures, runs) -> None:
    def depth_rate(cond, d, fmt=False):
        records = [
            v
            for v in runs.values()
            if (v["split"], v["mode"], v["condition"]) == ("primary", "sample", cond)
        ]
        return (
            statistics.mean(
                v["depth_fmt_by_d" if fmt else "depth_by_d"][str(d)] for v in records
            )
            * 100
        )

    body = r"""\begin{tikzpicture}\begin{axis}[width=13.8cm,height=5.0cm,xmin=4.8,xmax=8.2,ymin=-2,ymax=105,xtick={5,6,7,8},ytick={0,25,50,75,100},xlabel={Program depth (training: 1--4)},ylabel={Rate (\%)},legend style={at={(.98,.98)},anchor=north east}]
"""
    for cond, fmt, opts, label in [
        ("answer", False, "ans,mark=square*,thick", "Answer: final accuracy"),
        ("trace", False, "tra,mark=*,thick", "Trace: final accuracy"),
        ("trace", True, "tra,dashed,mark=triangle*,thick", "Trace: valid format"),
    ]:
        body += (
            r"\addplot+["
            + opts
            + "] coordinates {"
            + " ".join(f"({d},{depth_rate(cond,d,fmt):.8f})" for d in [5, 6, 7, 8])
            + r"};\addlegendentry{"
            + label
            + "}\n"
        )
    body += r"\end{axis}\end{tikzpicture}"
    write_figure(figures, "depth_boundary", body)


def mask_figure(figures, mechanisms) -> None:
    body = r"""\begin{tikzpicture}\begin{axis}[width=13.8cm,height=5.3cm,xmin=0,xmax=112,xtick={0,25,50,75,100},xmajorgrids=true,ymajorgrids=false,xlabel={Strict final-answer accuracy (\%)},ytick={1,2,3,4,5,6},yticklabels={Hide all digits,Latest digits only,Hide latest state,Hide previous string,Hide input,Full context},ymin=.4,ymax=6.6,xbar,bar width=10pt,nodes near coords,nodes near coords style={font=\small,/pgf/number format/fixed,/pgf/number format/precision=2},point meta=x]
"""
    for y, mode in enumerate(
        [
            "no_digits",
            "latest_only",
            "hide_latest",
            "hide_previous",
            "hide_input",
            "visible",
        ],
        1,
    ):
        col = "tra" if mode == "visible" else "ans"
        body += (
            r"\addplot+[fill="
            + col
            + ",draw="
            + col
            + ",bar shift=0pt,nodes near coords style={text=black}] coordinates {("
            + f"{mechanisms['mask_means'][mode]['correct']*100:.8f},{y}"
            + ")};\n"
        )
    body += r"\end{axis}\end{tikzpicture}"
    write_figure(figures, "masking", body)


def paired_figure(figures) -> None:
    response_rows = read_csv("transfer/runs.csv")
    body = (
        r"\begin{tikzpicture}\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.0cm},width=6.9cm,height=5cm,xmin=-.15,xmax=1.15,ymin=25,ymax=105,xtick={0,1},xticklabels={Direct,Trace},ytick={25,50,75,100},ylabel={Strict accuracy (\%)},legend style={at={(.5,.04)},anchor=south,legend columns=3,fill=white,font=\footnotesize,inner sep=1pt}]"
        + "\n"
    )
    for mode, title in [("sample", "20 epochs"), ("compute", "Matched training FLOPs")]:
        body += r"\nextgroupplot[title={" + title + "}]\n"
        for seed, col, mark in [
            (11, "ans", "*"),
            (22, "tra", "square*"),
            (33, "cop", "triangle*"),
        ]:
            v = [
                next(
                    float(x["unseen"]) * 100
                    for x in response_rows
                    if (x["mode"], x["task"], x["response"], int(x["seed"]))
                    == (mode, "trace", resp, seed)
                )
                for resp in ["answer", "trace"]
            ]
            body += (
                r"\addplot+["
                + col
                + ",thick,mark="
                + mark
                + "] coordinates {(0,"
                + str(v[0])
                + ") (1,"
                + str(v[1])
                + r")};\addlegendentry{Seed "
                + str(seed)
                + "}\n"
            )
    body += r"\end{groupplot}\end{tikzpicture}"
    write_figure(figures, "paired_modes", body)


def build(output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output}")
    tables = output / "tables"
    figures = output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    groups = base_groups()
    runs = read_json("all_24_runs_summary.json")
    mechanisms = read_json("mechanisms/summary.json")
    diagnostics = read_json("diagnostics_27_summary.json")
    dual = transfer_groups()

    base_tables(tables, groups, runs)
    dual_table(tables, dual)
    placement_table(tables, mechanisms)
    probe_tables(tables, diagnostics)
    mask_table(tables, mechanisms)
    seed_table(tables, runs)
    paired_table(tables, read_json("transfer/summary.json"))
    table_macros(tables)
    report_numbers(tables, groups, dual, mechanisms, diagnostics)

    accuracy_figure(figures, groups)
    depth_figure(figures, runs)
    mask_figure(figures, mechanisms)
    paired_figure(figures)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    build(args.output_dir)
    print(f"Wrote table and figure sources to {args.output_dir}")


if __name__ == "__main__":
    main()
