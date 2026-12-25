"""Train direct answers and an auxiliary task with shared weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import digest, read_rows
from .format import ExecutionDataset, pack_examples, prompt, target, TOKENS
from .model import ModelConfig, training_flops, Transformer
from .ops import execute
from .train import (
    atomic_save,
    batch_indices,
    choose_device,
    learning_rate,
    validation_loss,
    write_json,
)

VOCABULARY = (*TOKENS, "<aux>")
AUX = len(TOKENS)
TASKS = ("answer", "filler", "step", "trace")
SEEDS = (11, 22, 33)
BUDGET = 720_192_000_000_000
ROOT = Path("runs/transfer")


def task_prompt(row: dict, auxiliary: bool = False) -> list[int]:
    tokens = prompt(row)
    if auxiliary:
        tokens[-1] = AUX
    return tokens


def aux_examples(row, task):
    if task == "step":
        states = execute(row["x"], row["program"])
        subtasks = [
            {"x": states[i], "program": [op]}
            for i, op in enumerate(row["program"][:-1])
        ]
    else:
        subtasks = [row]
    for item in subtasks:
        pre = task_prompt(item, True)
        suffix, _ = target(item, "answer" if task == "step" else task)
        # Each auxiliary row receives inverse multiplicity weight at reduction.
        yield pre + suffix, [0] * len(pre) + [len(subtasks)] * len(suffix)


def source_id() -> str:
    files = ("transfer.py", "data.py", "train.py", "ops.py", "format.py", "model.py")
    return hashlib.sha256(
        "".join(digest(Path(__file__).with_name(n)) for n in files).encode()
    ).hexdigest()


def prepare(rows, task, device):
    main = ExecutionDataset(rows, "answer")
    groups, examples = [], []
    for r in rows:
        start = len(examples)
        examples.extend(aux_examples(r, task))
        groups.append(list(range(start, len(examples))))
    if not examples:
        raise ValueError("No auxiliary examples")
    return pack_examples(main.examples, device), pack_examples(examples, device), groups


def build(rows, groups, cfg, lengths, mode, epochs, batch, budget):
    plan, spent = [], 0
    for epoch, ids in batch_indices(len(rows), epochs, batch, 2026):
        count = sum(len(groups[i]) for i in ids)
        cost = training_flops(cfg, len(ids), lengths[0]) + training_flops(
            cfg, count, lengths[1]
        )
        if mode == "compute" and spent + cost > budget:
            break
        plan.append((epoch, ids, cost))
        spent += cost
    if not plan:
        raise ValueError("Budget too small")
    return plan, spent


def objective(model, main, aux):
    """Average the direct and auxiliary targets in separate forward passes."""

    def row_means(batch):
        ids, labels, roles = batch
        logits = model(ids, right_padded=True)
        ce = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
        return (ce * roles.ne(0)).sum(1) / roles.ne(0).sum(1).clamp_min(1)

    direct = row_means(main).mean()
    if aux[0].shape[0]:
        weights = aux[2].amax(1).float().reciprocal()
        auxiliary = (row_means(aux) * weights).sum() / weights.sum()
    else:
        auxiliary = direct.new_zeros(())
    return direct, auxiliary


def gather(packed, ids):
    return tuple(
        packed[key].index_select(0, ids) for key in ("input_ids", "labels", "roles")
    )


def train(args):
    device = choose_device(args.device)
    gpu = device.type == "cuda"
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if gpu:
        torch.cuda.set_device(device)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    out = Path(args.output)
    out.mkdir(exist_ok=True, parents=True)
    rows = read_rows(args.data, "train")
    val = ExecutionDataset(read_rows(args.data, "id_val"), "answer")
    valid = pack_examples(val.examples, device)
    main, aux, groups = prepare(rows, args.task, device)
    lengths = [t["input_ids"].size(1) for t in (main, aux)]
    cfg = ModelConfig(vocab_size=len(VOCABULARY), width=args.width, layers=args.layers)
    plan, spent = build(
        rows, groups, cfg, lengths, args.mode, args.epochs, args.batch, args.budget
    )
    capture = gpu and args.task != "step" and not args.eager
    identity = dict(
        task=args.task,
        mode=args.mode,
        seed=args.seed,
        model_config=asdict(cfg),
        source_sha256=source_id(),
        manifest_sha256=digest(Path(args.data) / "manifest.json"),
        training_widths=lengths,
        epochs=args.epochs,
        batch=args.batch,
        data_seed=2026,
        budget=args.budget if args.mode == "compute" else None,
        planned_flops=spent,
        planned_updates=len(plan),
        cuda_graph=capture,
        precision="fp32",
        max_lr=0.0003,
        weight_decay=0.01,
        auxiliary_weight=1.0,
    )
    if (out / "config.json").exists() and json.loads(
        (out / "config.json").read_text()
    ) != identity:
        raise ValueError(f"Configuration or source changed: {out}")
    if (out / "final.pt").exists():
        raise FileExistsError(out)
    write_json(out / "config.json", identity)
    model = Transformer(cfg).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.0003, weight_decay=0.01, fused=gpu, capturable=capture
    )
    start = 0
    totals = dict(
        examples=0,
        auxiliary_rows=0,
        flops=0,
        tokens=0,
        target_tokens=0,
        padded_tokens=0,
        elapsed=0.0,
    )
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        if ck["identity"] != identity:
            raise ValueError("Checkpoint identity mismatch")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start, totals = ck["step"], ck["totals"]
        del ck
    lr = torch.zeros((), device=device) if capture else None
    if capture:
        for g in opt.param_groups:
            g["lr"] = lr

    def update(a, b):
        opt.zero_grad(set_to_none=True)
        direct, extra = objective(model, a, b)
        (direct + extra).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return torch.stack([direct.detach(), extra.detach(), norm.detach()])

    graph = None
    if capture and start < len(plan) and len(rows) >= args.batch:
        # Indexing captured too. Zero LR leaves parameters intact during warmup.
        static = torch.arange(args.batch, device=device)
        saved = {
            p: {k: v.clone() for k, v in st.items()} for p, st in opt.state.items()
        }

        def full_update():
            return update(gather(main, static), gather(aux, static))

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                full_update()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = full_update()
        for p, st in opt.state.items():
            for k, v in st.items():
                if p in saved:
                    v.copy_(saved[p][k])
                else:
                    v.zero_()
        del saved

    def save(step):
        state = opt.state_dict()
        state["param_groups"] = [
            dict(g, lr=float(g["lr"])) for g in state["param_groups"]
        ]
        atomic_save(
            dict(
                model=model.state_dict(),
                optimizer=state,
                step=step,
                identity=identity,
                totals=totals,
                vocabulary=list(VOCABULARY),
            ),
            last,
        )

    before, clock = totals["elapsed"], time.perf_counter()
    # Trim abandoned log tail when resuming from an epoch checkpoint.
    history = out / "history.jsonl"
    if history.exists():
        lines = history.read_text().splitlines()
        history.write_text(
            "".join(l + "\n" for l in lines if json.loads(l)["step"] <= start)
        )
    with history.open("a") as log:
        for i in range(start, len(plan)):
            epoch, ids, cost = plan[i]
            model.train()
            rate = learning_rate(i, len(plan), 0.0003)
            if capture:
                lr.fill_(rate)
            else:
                for g in opt.param_groups:
                    g["lr"] = rate
            other = ids if args.task != "step" else [j for k in ids for j in groups[k]]
            ix = torch.tensor(ids, dtype=torch.long)
            ox = ix if other is ids else torch.tensor(other, dtype=torch.long)
            if graph is not None and len(ids) == args.batch:
                static.copy_(ix)
                graph.replay()
                metric = result
            else:
                metric = update(gather(main, ix.to(device)), gather(aux, ox.to(device)))
            step = i + 1
            totals["flops"] += cost
            totals["examples"] += len(ids)
            totals["auxiliary_rows"] += len(other)
            totals["padded_tokens"] += lengths[0] * len(ids) + lengths[1] * len(other)
            for name, field in (
                ("tokens", "token_counts"),
                ("target_tokens", "target_counts"),
            ):
                totals[name] += int(main[field][ix].sum() + aux[field][ox].sum())
            end = step == len(plan) or plan[step][0] != epoch
            stop = args.stop_at == step and step < len(plan)
            if step % 200 == 0 or step == 1 or end or stop:
                direct, extra, norm = metric.tolist()
                if not math.isfinite(direct + extra + norm):
                    raise ValueError(f"Nonfinite at {step}")
                event = dict(
                    step=step, epoch=epoch + 1, direct=direct, aux=extra, norm=norm
                )
                if end:
                    event["val"] = validation_loss(model, valid, args.batch, device)[
                        "final"
                    ]
                print(event, flush=True)
                log.write(json.dumps(event) + "\n")
                log.flush()
            if end or stop:
                totals["elapsed"] = before + time.perf_counter() - clock
                save(step)
            if stop:
                return
    if totals["flops"] != spent:
        raise ValueError("Incomplete run")
    atomic_save(
        dict(
            model=model.state_dict(),
            identity=identity,
            step=len(plan),
            vocabulary=list(VOCABULARY),
        ),
        out / "final.pt",
    )
    write_json(
        out / "run.json",
        dict(
            **identity,
            **totals,
            updates=len(plan),
            status="complete",
            checkpoint_sha256=digest(out / "final.pt"),
        ),
    )


def parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/primary")
    parser.add_argument("--output", required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--mode", choices=("compute", "sample"), default="sample")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--stop-at", type=int)
    parser.add_argument("--eager", action="store_true")
    return parser


if __name__ == "__main__":
    train(parser().parse_args())
