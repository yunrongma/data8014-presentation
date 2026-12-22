"""Paired, sample-matched or FLOP-matched training with resumable checkpoints."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import torch

from .data import digest, read_rows
from .format import CONDITIONS, ExecutionDataset, TOKENS, collate, losses, pack_examples
from .step_aux import StepDataset, step_losses
from .model import ModelConfig, Transformer, training_flops


def batch_indices(size, epochs, batch_size, data_seed=2026):
    for epoch in range(epochs):
        indices = list(range(size))
        random.Random(data_seed + epoch).shuffle(indices)
        for start in range(0, size, batch_size):
            yield epoch, indices[start:start + batch_size]


def build_plan(dataset, epochs, batch_size, cfg, data_seed=2026, budget=None):
    plan = []
    spent = 0
    for epoch, indices in batch_indices(len(dataset), epochs, batch_size, data_seed):
        length = max(len(dataset[i][0]) - 1 for i in indices)
        if isinstance(dataset, StepDataset):
            flat = dataset.expand(indices)
            length = max(len(dataset.examples[i][0]) - 1 for i in flat)
            cost = training_flops(cfg, len(flat), length)
        else:
            cost = training_flops(cfg, len(indices), length)
        if budget is not None and spent + cost > budget:
            break
        plan.append((epoch, indices, cost))
        spent += cost
    return plan, spent


def answer_budget(rows, epochs, batch_size, cfg, data_seed=2026):
    _, cost = build_plan(ExecutionDataset(rows, "answer"), epochs, batch_size, cfg, data_seed)
    return cost


def choose_device(value):
    if value != "auto":
        return torch.device(value)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def atomic_save(payload, path):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temp, path)


@torch.no_grad()
def validation_loss(model, dataset_or_packed, batch_size, device):
    model.eval()
    total = {"final": 0.0, "aux": 0.0, "total": 0.0}
    if isinstance(dataset_or_packed, dict):
        packed = dataset_or_packed
        n = packed["input_ids"].shape[0]
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            length = int(packed["lengths"][start:end].max().item())
            inp = packed["input_ids"][start:end, :length]
            lbl = packed["labels"][start:end, :length]
            rls = packed["roles"][start:end, :length]
            values = losses(model(inp, right_padded=True), lbl, rls)
            count = end - start
            for key in total:
                total[key] += values[key].item() * count
        return {k: v / n for k, v in total.items()}
    dataset = dataset_or_packed
    for start in range(0, len(dataset), batch_size):
        examples = dataset.examples[start:start + batch_size]
        batch = {k: v.to(device) for k, v in collate(examples).items()}
        values = losses(model(batch["input_ids"], right_padded=True), batch["labels"], batch["roles"])
        for key in total:
            total[key] += values[key].item() * len(examples)
    return {k: v / len(dataset) for k, v in total.items()}


def learning_rate(step, planned_updates, base):
    warmup = max(1, math.ceil(0.05 * planned_updates))
    if step < warmup:
        return base * (step + 1) / warmup
    phase = (step - warmup + 1) / max(1, planned_updates - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(phase, 1)))


def load_checkpoint(path, device="cpu"):
    # Checkpoints produced by this project contain only tensors and primitive
    # metadata. weights_only prevents arbitrary pickle execution on load.
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["vocabulary"] != list(TOKENS):
        raise ValueError("Checkpoint vocabulary mismatch")
    model = Transformer(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model"])
    return model.to(device), checkpoint


def train(args):
    device = choose_device(args.device)
    precision = getattr(args, "precision", "fp32")
    deterministic = not getattr(args, "no_deterministic", False)
    use_amp = device.type == "cuda" and precision == "bf16"
    use_tf32 = device.type == "cuda" and precision in ("tf32", "bf16")
    use_fused = device.type == "cuda"
    use_graph = device.type == "cuda" and not getattr(args, "no_cuda_graph", False)
    step_aux = args.condition == "answer_step"
    if step_aux:
        use_graph = False  # Independent rows vary with the depths of the source programs.
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats(device)
        torch.backends.cuda.matmul.allow_tf32 = use_tf32
        torch.backends.cudnn.allow_tf32 = use_tf32
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError(f"Use --resume or a new run directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.data, "train")
    val_rows = read_rows(args.data, "id_val")
    manifest_sha = digest(Path(args.data) / "manifest.json")
    manifest = json.loads((Path(args.data) / "manifest.json").read_text())
    source_hash = hashlib.sha256()
    for name in ("train.py", "model.py", "format.py", "ops.py", "data.py", "step_aux.py"):
        source_hash.update(name.encode())
        source_hash.update((Path(__file__).parent / name).read_bytes())
    cfg = ModelConfig(width=args.width, layers=args.layers, heads=args.heads)
    dataset = StepDataset(rows) if step_aux else ExecutionDataset(rows, args.condition)
    validation = ExecutionDataset(val_rows, args.condition)
    reference = answer_budget(rows, args.epochs, args.batch_size, cfg, args.data_seed)
    budget = (args.flop_budget or reference) if args.mode == "compute" else None
    plan, planned_flops = build_plan(dataset, args.epochs, args.batch_size, cfg, args.data_seed, budget)
    if not plan:
        raise ValueError("Budget is smaller than one update")
    dtype_label = "bfloat16" if precision == "bf16" else "float32"
    identity = {"manifest_sha256": manifest_sha, "split": manifest["split"],
                "source_sha256": source_hash.hexdigest(), "condition": args.condition, "mode": args.mode,
                "seed": args.seed, "data_seed": args.data_seed, "epochs": args.epochs,
                "batch_size": args.batch_size, "learning_rate": args.lr, "weight_decay": 0.01,
                "grad_clip": 1.0, "model_config": asdict(cfg), "budget": budget,
                "planned_updates": len(plan), "planned_flops": planned_flops,
                "precision": precision, "deterministic": deterministic,
                "loss_reduction": "per-example final mean + per-example auxiliary mean"}
    if step_aux:
        identity.update(loss_reduction="per-source final + mean independent steps per active source",
                        validation_scope="end-to-end answer only")
    model = Transformer(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01,
                                  fused=use_fused, capturable=use_graph)
    start_step = 0
    totals = {"flops": 0, "examples": 0, "tokens": 0, "padded_tokens": 0,
              "target_tokens": 0, "training_seconds": 0.0, "elapsed_seconds": 0.0}
    if args.resume:
        checkpoint = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
        if checkpoint["identity"] != identity:
            raise ValueError("Resume configuration/data differs from original run")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step, totals = checkpoint["step"], checkpoint["totals"]
    packed_train = pack_examples(dataset.examples, device)
    packed_val = pack_examples(validation.examples, device)
    max_t = int(packed_train["input_ids"].shape[1])

    # Set up optional CUDA Graph over full-sized batches; partial tail batches
    # (at most one per epoch) run eagerly with the exact same math.
    graph = None
    lr_tensor = None
    s_in = s_lb = s_rl = None
    bufs = {}
    has_full_batch = any(len(p[1]) == args.batch_size for p in plan[start_step:])
    if use_graph and has_full_batch:
        lr_tensor = torch.tensor(args.lr, device=device, dtype=torch.float32)
        for group in optimizer.param_groups:
            group["lr"] = lr_tensor
        s_in = torch.zeros((args.batch_size, max_t), dtype=torch.long, device=device)
        s_lb = torch.zeros((args.batch_size, max_t), dtype=torch.long, device=device)
        s_rl = torch.zeros((args.batch_size, max_t), dtype=torch.long, device=device)
        saved_params = [p.detach().clone() for p in model.parameters()]
        saved_opt_had_state = len(optimizer.state) > 0
        saved_opt_state = {
            p: {k: v.detach().clone() if torch.is_tensor(v) else v for k, v in st.items()}
            for p, st in optimizer.state.items()
        }

        def graph_step():
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(s_in, right_padded=True)
                values = losses(out, s_lb, s_rl)
            values["total"].backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            return values["total"].detach(), values["final"].detach(), values["aux"].detach(), gn.detach()

        model.train()
        side = torch.cuda.Stream(device=device)
        side.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(side):
            for _ in range(2):
                graph_step()
        torch.cuda.current_stream(device=device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            t_buf, f_buf, a_buf, g_buf = graph_step()
        bufs = {"total": t_buf, "final": f_buf, "aux": a_buf, "grad_norm": g_buf}
        # Restore exact initial/resumed weights and optimizer buffers in-place so
        # CUDA-Graph-captured storage addresses remain valid.
        with torch.no_grad():
            for p, old in zip(model.parameters(), saved_params):
                p.copy_(old)
            for p, st in optimizer.state.items():
                if saved_opt_had_state and p in saved_opt_state:
                    for k, v in saved_opt_state[p].items():
                        if torch.is_tensor(st[k]):
                            st[k].copy_(v)
                        else:
                            st[k] = v
                else:
                    for k, v in st.items():
                        if torch.is_tensor(v):
                            v.zero_()
                        elif isinstance(v, (int, float)):
                            st[k] = 0
        del saved_params, saved_opt_state

    run_started = time.perf_counter()
    previous_elapsed = totals["elapsed_seconds"]

    def payload(step):
        totals["elapsed_seconds"] = previous_elapsed + time.perf_counter() - run_started
        opt_state = optimizer.state_dict()
        # Keep serialized param_group lr as a plain float for checkpoint portability.
        opt_state["param_groups"] = [
            {**pg, "lr": float(pg["lr"].item()) if torch.is_tensor(pg["lr"]) else pg["lr"]}
            for pg in opt_state["param_groups"]
        ]
        return {"model": model.state_dict(), "optimizer": opt_state,
                "model_config": asdict(cfg), "vocabulary": list(TOKENS), "identity": identity,
                "step": step, "totals": dict(totals)}

    write_json(output / "config.json", identity)
    last_step = start_step
    try:
        with (output / "train.jsonl").open("a") as log:
            synchronize(device)
            segment_started = time.perf_counter()
            for step in range(start_step, len(plan)):
                if args.max_updates is not None and step >= args.max_updates:
                    break
                epoch, indices, cost = plan[step]
                lr = learning_rate(step, len(plan), args.lr)
                batch_rows = dataset.expand(indices) if step_aux else indices
                idx_cpu = torch.tensor(batch_rows, dtype=torch.long)
                model.train()
                if graph is not None and len(indices) == args.batch_size:
                    idx_dev = idx_cpu.to(device)
                    torch.index_select(packed_train["input_ids"], 0, idx_dev, out=s_in)
                    torch.index_select(packed_train["labels"], 0, idx_dev, out=s_lb)
                    torch.index_select(packed_train["roles"], 0, idx_dev, out=s_rl)
                    lr_tensor.fill_(lr)
                    graph.replay()
                    total_t, final_t, aux_t, gn_t = bufs["total"], bufs["final"], bufs["aux"], bufs["grad_norm"]
                    batch_padded = len(indices) * max_t
                else:
                    idx_dev = idx_cpu.to(device)
                    length = int(packed_train["lengths"][idx_cpu].max().item())
                    inp = packed_train["input_ids"].index_select(0, idx_dev)[:, :length]
                    lbl = packed_train["labels"].index_select(0, idx_dev)[:, :length]
                    rls = packed_train["roles"].index_select(0, idx_dev)[:, :length]
                    if lr_tensor is not None:
                        lr_tensor.fill_(lr)
                    else:
                        for group in optimizer.param_groups:
                            group["lr"] = lr
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        objective = step_losses if step_aux else losses
                        values = objective(model(inp, right_padded=True), lbl, rls)
                    values["total"].backward()
                    gn_t = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    total_t, final_t, aux_t = values["total"], values["final"], values["aux"]
                    batch_padded = len(batch_rows) * length
                if step_aux:
                    totals["independent_steps"] = totals.get("independent_steps", 0) + len(batch_rows) - len(indices)
                totals["flops"] += cost
                totals["examples"] += len(indices)
                totals["tokens"] += int(packed_train["token_counts"][idx_cpu].sum().item())
                totals["padded_tokens"] += batch_padded
                totals["target_tokens"] += int(packed_train["target_counts"][idx_cpu].sum().item())
                last_step = step + 1
                epoch_end = last_step == len(plan) or plan[last_step][0] != epoch
                stop_next = args.max_updates is not None and last_step >= args.max_updates
                should_log = last_step == 1 or last_step % args.log_every == 0 or stop_next
                if should_log or epoch_end or last_step % args.save_every == 0:
                    synchronize(device)
                    totals["training_seconds"] += time.perf_counter() - segment_started
                    loss_val = float(total_t.item())
                    if not math.isfinite(loss_val):
                        raise FloatingPointError(f"Nonfinite loss at update {last_step}")
                    if should_log:
                        event = {"step": last_step, "epoch": epoch + 1, "lr": lr,
                                 "final": float(final_t.item()), "aux": float(aux_t.item()),
                                 "total": loss_val, "grad_norm": float(gn_t.item()),
                                 "flops": totals["flops"]}
                        log.write(json.dumps(event) + "\n")
                        log.flush()
                        print(json.dumps(event), flush=True)
                    if epoch_end and not args.skip_validation:
                        event = {"step": last_step, "validation": validation_loss(model, packed_val, args.batch_size, device)}
                        log.write(json.dumps(event) + "\n")
                        log.flush()
                        print(json.dumps(event), flush=True)
                    if epoch_end or last_step % args.save_every == 0:
                        atomic_save(payload(last_step), output / "last.pt")
                    synchronize(device)
                    segment_started = time.perf_counter()
            synchronize(device)
            totals["training_seconds"] += time.perf_counter() - segment_started
        if not args.skip_validation:
            final_val = validation_loss(model, packed_val, args.batch_size, device)
        else:
            final_val = None
        checkpoint = payload(last_step)
        atomic_save(checkpoint, output / "last.pt")
        atomic_save(checkpoint, output / "final.pt")
        summary = {**identity, **totals, **model.metadata(), "updates": last_step,
                   "status": "complete" if last_step == len(plan) else "truncated",
                   "validation": final_val, "reference_answer_flops": reference,
                   "budget_unspent": None if budget is None else budget - totals["flops"],
                   "device": str(device), "torch_version": str(torch.__version__), "dtype": dtype_label,
                   "cuda_graph": graph is not None, "fused_optimizer": use_fused,
                   "timing_scope": "training_seconds includes index selection, forward, backward, optimizer and periodic synchronization; excludes validation/checkpointing",
                   "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                   "checkpoint_sha256": digest(output / "final.pt")}
        write_json(output / "run.json", summary)
        return summary
    except (Exception, KeyboardInterrupt) as exc:
        # Save only after completed updates; an interrupted update is rerun.
        # last.pt is retained rather than serializing a potentially half-updated optimizer.
        write_json(output / "failure.json", {"error": repr(exc), "last_completed_update": last_step})
        raise


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--condition", choices=CONDITIONS, required=True)
    p.add_argument("--mode", choices=("sample", "compute"), default="sample")
    p.add_argument("--seed", type=int, choices=(11, 22, 33), default=11)
    p.add_argument("--data-seed", type=int, default=2026)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--flop-budget", type=int)
    p.add_argument("--device", default="auto")
    p.add_argument("--precision", choices=("fp32", "tf32", "bf16"), default="fp32")
    p.add_argument("--no-deterministic", action="store_true")
    p.add_argument("--no-cuda-graph", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--max-updates", type=int, help="Smoke test only; run is marked truncated")
    p.add_argument("--skip-validation", action="store_true", help="Smoke test only")
    p.add_argument("--resume", action="store_true")
    return p


if __name__ == "__main__":
    print(json.dumps(train(parser().parse_args()), indent=2))
