"""Run the 18 additional models on the primary split."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

SEEDS = (11, 22, 33)
CONDITIONS = ("answer_step", "early", "middle", "late", "outer")
ROOT = Path("runs/mechanisms")


def specs():
    for seed in SEEDS:
        for condition in CONDITIONS:
            yield condition, "sample", seed
        yield "answer_step", "compute", seed


def run(root=ROOT, device="cuda:0"):
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for condition, mode, seed in specs():
        name = f"primary-{mode}-{condition}-s{seed}"
        out = root / name

        def invoke(module, args):
            print(time.ctime(), name, module, flush=True)
            with (logs / f"{name}-{module}.log").open("a") as log:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "state_supervision." + module,
                        "--data",
                        "data/primary",
                        "--device",
                        device,
                        *args,
                    ],
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )

        record = out / "run.json"
        if (
            not record.exists()
            or json.loads(record.read_text())["status"] != "complete"
        ):
            resume = ["--resume"] if (out / "last.pt").exists() else []
            invoke(
                "train",
                [
                    "--condition",
                    condition,
                    "--mode",
                    mode,
                    "--seed",
                    str(seed),
                    "--output",
                    str(out),
                    *resume,
                ],
            )
        train = json.loads(record.read_text())
        if (train["status"], train["condition"], train["mode"], train["seed"]) != (
            "complete",
            condition,
            mode,
            seed,
        ):
            raise ValueError(name)
        summary = out / "evaluation/summary.json"
        if (
            not summary.exists()
            or json.loads(summary.read_text())["checkpoint_sha256"]
            != train["checkpoint_sha256"]
        ):
            invoke(
                "evaluate",
                ["--checkpoint", str(out / "final.pt"), "--batch-size", "256"],
            )
        print(
            name,
            json.loads(summary.read_text())["primary_unseen_function_accuracy"],
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.root, args.device)


if __name__ == "__main__":
    main()
