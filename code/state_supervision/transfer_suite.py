"""Train and evaluate the 24 dual-task models."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

from .data import digest, read_rows
from .evaluate import generate_tasks, grouped_summary, measure
from .format import output_limit
from .model import ModelConfig, Transformer
from .train import choose_device, write_json
from .transfer import BUDGET, ROOT, SEEDS, source_id, task_prompt, TASKS, VOCABULARY

SETS = ("id_test", "combination", "depth")
DATA = Path("data/primary")


def specs():
    for seed in SEEDS:
        for mode in ("sample", "compute"):
            for task in ("trace", "filler", "answer", "step"):
                yield mode, task, seed


def name(mode, task, seed):
    return f"{mode}-{task}-s{seed}"


def load_run(folder, spec):
    mode, task, seed = spec
    run = json.loads((folder / "run.json").read_text())
    if not (
        run["status"] == "complete"
        and run["source_sha256"] == source_id()
        and run["manifest_sha256"] == digest(DATA / "manifest.json")
        and (run["mode"], run["task"], run["seed"]) == spec
        and run["updates"] == run["planned_updates"]
        and run["flops"] == run["planned_flops"]
        and run["batch"] == 128
        and run["epochs"] == 20
        and run["checkpoint_sha256"] == digest(folder / "final.pt")
        and (
            run["examples"] == 1_000_000
            if mode == "sample"
            else 0 <= BUDGET - run["flops"] < 4e11
        )
    ):
        raise ValueError(folder)
    return run


def evaluate(folder, run, device):
    ck = torch.load(folder / "final.pt", weights_only=True, map_location="cpu")
    if (
        ck["vocabulary"] != list(VOCABULARY)
        or ck["step"] != run["updates"]
        or any(run[k] != v for k, v in ck["identity"].items())
    ):
        raise ValueError("Incompatible weights")
    model = Transformer(ModelConfig(**run["model_config"]))
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    metrics = {"checkpoint_sha256": run["checkpoint_sha256"]}
    for condition in ["answer", "trace"] if run["task"] == "trace" else ["answer"]:
        metrics[condition] = {}
        for test in SETS:
            rows = read_rows(DATA, test)
            tasks = [
                (
                    task_prompt(row, condition == "trace"),
                    output_limit(len(row["program"]), condition),
                )
                for row in rows
            ]
            generated = generate_tasks(model, tasks, 256, device)
            records = [
                measure(row, tokens, condition)
                for row, tokens in zip(rows, generated, strict=True)
            ]
            with (folder / f"{condition}-{test}.jsonl").open("w") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")
            metrics[condition][test] = grouped_summary(records)
    write_json(folder / "evaluation.json", metrics)
    return metrics


def suite(root, device):
    torch.set_num_threads(4)
    logs = root / "logs"
    logs.mkdir(exist_ok=True, parents=True)
    for spec in specs():
        mode, task, seed = spec
        label = name(*spec)
        folder = root / label
        if not (folder / "run.json").exists():
            print(time.ctime(), label, "train", flush=True)
            with (logs / (label + ".log")).open("a") as log:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "state_supervision.transfer",
                        "--device",
                        str(device),
                        "--task",
                        task,
                        "--mode",
                        mode,
                        "--seed",
                        str(seed),
                        "--output",
                        str(folder),
                    ],
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
        run = load_run(folder, spec)
        path = folder / "evaluation.json"
        ev = json.loads(path.read_text()) if path.exists() else {}
        if ev.get("checkpoint_sha256") != run["checkpoint_sha256"]:
            print(time.ctime(), label, "evaluate", flush=True)
            ev = evaluate(folder, run, device)
        print(
            label,
            {
                c: ev[c]["combination"]["unseen"]["accuracy"]
                for c in ("answer", "trace")
                if c in ev
            },
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    suite(args.root, choose_device(args.device))


if __name__ == "__main__":
    main()
