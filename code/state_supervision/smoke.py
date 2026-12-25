"""Check CPU training, checkpoint recovery, decoding and diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .data import generate, read_rows
from .diagnostics import run_diagnostics
from .evaluate import evaluate
from .train import load_checkpoint, parser as training_parser, train, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--full-model",
        action="store_true",
        help="Exercise the actual 4.74M architecture",
    )
    args = parser.parse_args()
    root = Path(args.output)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Smoke output must be empty")
    root.mkdir(parents=True, exist_ok=True)
    data = root / "data"
    generate(data, train_size=4800, eval_size=32)
    results = {}

    def run(condition, name, mode="sample", resume=False, updates=3):
        command = [
            "--data",
            str(data),
            "--output",
            str(root / name),
            "--condition",
            condition,
            "--mode",
            mode,
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--device",
            "cpu",
            "--threads",
            "2",
            "--max-updates",
            str(updates),
            "--skip-validation",
            "--save-every",
            "1",
        ]
        if not args.full_model:
            command += ["--width", "32", "--layers", "1"]
        if resume:
            command.append("--resume")
        return train(training_parser().parse_args(command))

    for condition in ("answer", "trace", "filler", "copy"):
        results[condition] = run(condition, condition)
    results["trace_compute"] = run("trace", "trace-compute", "compute")
    run("trace", "trace-resumed", updates=1)
    results["trace_resumed"] = run("trace", "trace-resumed", resume=True, updates=3)
    straight_model, _ = load_checkpoint(root / "trace" / "final.pt")
    resumed_model, _ = load_checkpoint(root / "trace-resumed" / "final.pt")
    identical = all(
        torch.equal(v, resumed_model.state_dict()[k])
        for k, v in straight_model.state_dict().items()
    )
    if not identical:
        raise AssertionError("Resumed and uninterrupted training differ")
    evaluation_args = argparse.Namespace(
        data=str(data),
        checkpoint=str(root / "trace" / "final.pt"),
        output=None,
        sets=["id_test", "combination", "depth"],
        batch_size=8,
        device="cpu",
        threads=2,
        limit=16,
    )
    metrics = evaluate(evaluation_args)
    summary, details = run_diagnostics(
        straight_model, read_rows(data, "combination")[:16], batch_size=8
    )
    write_json(root / "diagnostics.json", {"summary": summary, "details": details})
    write_json(
        root / "verification.json",
        {
            "purpose": "Functional smoke test, not research results",
            "full_model": args.full_model,
            "resume_identical": identical,
            "runs": results,
            "evaluation_seconds": metrics["seconds"],
            "diagnostic_examples": summary["examples"],
        },
    )
    print(
        json.dumps(
            {"smoke": "passed", "resume_identical": identical, "output": str(root)}
        )
    )


if __name__ == "__main__":
    main()
