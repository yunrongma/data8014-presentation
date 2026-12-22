"""Create/review the 24-run plan, then optionally execute with a persistent deadline."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from .data import digest, read_rows
from .model import ModelConfig
from .train import answer_budget, write_json


def experiment_specs():
    for seed in (11, 22, 33):
        for condition in ("answer", "trace", "filler", "copy"):
            yield "primary", "sample", condition, seed
        for split in ("primary", "secondary"):
            for condition in ("answer", "trace"):
                yield split, "compute", condition, seed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default="data")
    p.add_argument("--output", default="runs/formal")
    p.add_argument("--device", default="cpu", help="Explicitly select a free device for formal runs")
    p.add_argument("--hours", type=float, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--eval-batch-size", type=int, help="Optional larger batch size for evaluation/diagnostics only")
    p.add_argument("--precision", choices=("fp32", "tf32", "bf16"), default="fp32")
    p.add_argument("--no-deterministic", action="store_true")
    p.add_argument("--diagnostic-limit", type=int, default=1000)
    p.add_argument("--execute", action="store_true", help="Without this flag, only write the reviewable plan")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    eval_bs = args.eval_batch_size or args.batch_size
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root).resolve()
    # One explicit budget for BOTH held-out splits and all paired seeds.
    common_budget = answer_budget(read_rows(data_root / "primary", "train"), 20,
                                  args.batch_size, ModelConfig())
    plan = []
    for split, mode, condition, seed in experiment_specs():
        run = output / f"{split}-{mode}-{condition}-s{seed}"
        data = data_root / split
        train_cmd = [sys.executable, "-m", "state_supervision.train", "--data", str(data),
                     "--output", str(run), "--mode", mode, "--condition", condition,
                     "--seed", str(seed), "--device", args.device, "--batch-size", str(args.batch_size)]
        if args.precision != "fp32":
            train_cmd += ["--precision", args.precision]
        if args.no_deterministic:
            train_cmd += ["--no-deterministic"]
        if mode == "compute":
            train_cmd += ["--flop-budget", str(common_budget)]
        evaluation_cmd = [sys.executable, "-m", "state_supervision.evaluate", "--data", str(data),
                          "--checkpoint", str(run / "final.pt"), "--device", args.device,
                          "--batch-size", str(eval_bs)]
        diagnostics = [[sys.executable, "-m", "state_supervision.diagnostics", "--data", str(data),
                        "--checkpoint", str(run / "final.pt"), "--device", args.device,
                        "--batch-size", str(eval_bs), "--set", name,
                        "--limit", str(args.diagnostic_limit)] for name in ("id_test", "combination", "depth")] if condition == "trace" else []
        plan.append({"name": run.name, "train": train_cmd, "evaluate": evaluation_cmd, "diagnostics": diagnostics})
    plan_file = output / "plan.json"
    if plan_file.exists() and json.loads(plan_file.read_text()) != plan:
        raise ValueError("Existing plan differs; choose a new output directory")
    write_json(plan_file, plan)
    print(f"Wrote {len(plan)} runs to {plan_file}", flush=True)
    if not args.execute:
        return
    manifest_hashes = {split: digest(data_root / split / "manifest.json") for split in ("primary", "secondary")}
    session_path = output / "session.json"
    if session_path.exists():
        if not args.resume:
            raise FileExistsError("An execution session exists; use --resume to retain its original deadline")
        session = json.loads(session_path.read_text())
        if session["manifests"] != manifest_hashes or session["plan_sha256"] != digest(plan_file):
            raise ValueError("Session plan/manifests changed")
    else:
        now = time.time()
        session = {"started_unix": now, "deadline_unix": now + args.hours * 3600,
                   "manifests": manifest_hashes, "plan_sha256": digest(plan_file), "completed": []}
        write_json(session_path, session)
    for item in plan:
        run = output / item["name"]
        stages = [("train", item["train"]), ("evaluate", item["evaluate"])]
        stages += [(f"diagnostics-{i}", cmd) for i, cmd in enumerate(item["diagnostics"])]
        for stage, command in stages:
            key = item["name"] + "/" + stage
            if key in session["completed"]:
                continue
            if stage == "train" and (run / "last.pt").exists():
                command = command + ["--resume"]
            remaining = session["deadline_unix"] - time.time()
            if remaining <= 0:
                print("Persistent wall-clock budget exhausted; completed artifacts retained.")
                return
            log_dir = output / "logs"
            log_dir.mkdir(exist_ok=True)
            print(f"Running {key}; {remaining / 3600:.2f} hours remain", flush=True)
            try:
                with (log_dir / f"{item['name']}-{stage}.log").open("a") as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=remaining)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                session["last_failure"] = {"stage": key, "error": str(exc), "unix": time.time()}
                write_json(session_path, session)
                raise
            session["completed"].append(key)
            session.pop("last_failure", None)
            write_json(session_path, session)


if __name__ == "__main__":
    main()
