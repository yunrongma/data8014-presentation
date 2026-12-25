"""Mask selected digit keys in a correct prefix without moving the tokens."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import digest, read_rows
from .format import parse_output, prompt, target
from .mechanism_suite import ROOT, SEEDS
from .train import choose_device, load_checkpoint, write_json

MODES = (
    "visible",
    "hide_input",
    "latest_only",
    "hide_latest",
    "hide_previous",
    "no_digits",
)


def hidden_indices(depth: int, step: int, mode: str) -> list[int]:
    """Mask digit keys, never separators, instructions or future generated digits."""
    if not 1 <= step < depth:
        raise ValueError("Use a nonfinal boundary")
    # At the first boundary the previous string is the original input.
    spans = [set(range(2, 10))]
    for j in range(step):
        start = 12 + depth + 9 * j
        spans.append(set(range(start, start + 8)))
    return sorted(
        {
            "visible": set(),
            "hide_input": spans[0],
            "latest_only": set.union(*spans[:-1]),
            "hide_latest": spans[-1],
            "hide_previous": spans[-2],
            "no_digits": set.union(*spans),
        }[mode]
    )


def last_logits(model, ids, keys):
    # Transformer.forward normally renumbers tokens after a masked key.
    # Explicit coordinates isolate the change in accessible content.
    positions = torch.arange(ids.shape[1], device=ids.device)[None, :]
    h = model.embedding(ids)
    for block in model.blocks:
        h = block(h, keys, positions)
    return F.linear(model.norm(h[:, -1]), model.embedding.weight)


@torch.inference_mode()
def decode(model, prefixes, hidden, limit, device):
    ids = torch.tensor(prefixes, device=device)
    n = ids.size(1)
    if n + limit - 1 > model.config.context:
        raise ValueError("Context overflow")
    keys = torch.ones((len(prefixes), n + limit), dtype=torch.bool, device=device)
    keys[:, hidden] = False
    for _ in range(limit):
        nxt = last_logits(model, ids, keys[:, : ids.size(1)]).argmax(-1)
        ids = torch.cat([ids, nxt[:, None]], dim=1)
    # Strict grammar rejects early EOS, so unused predictions cannot rescue a failure.
    return ids[:, n:].tolist()


def run(checkpoint, directory, rows, device, batch_size, manifest):
    model, meta = load_checkpoint(checkpoint, device)
    model.eval()
    ident = meta["identity"]
    if (ident["manifest_sha256"], ident["condition"], meta["step"]) != (
        manifest,
        "trace",
        ident["planned_updates"],
    ):
        raise ValueError("Expected a completed Trace model on the same manifest")
    started = time.perf_counter()
    directory.mkdir(exist_ok=True, parents=True)
    summary = {"checkpoint_sha256": digest(checkpoint), "identity": ident, "groups": {}}
    with (directory / "predictions.jsonl").open("w") as output:
        for depth in (3, 4):
            subset = [r for r in rows if len(r["program"]) == depth]
            targets = [target(r, "trace")[0] for r in subset]
            for step in range(1, depth):
                cut = 9 * step
                prefixes = [prompt(r) + gold[:cut] for r, gold in zip(subset, targets)]
                for mode in MODES:
                    hidden = hidden_indices(depth, step, mode)
                    counts = dict(n=0, correct=0, valid=0, exact_suffix=0)
                    for i in range(0, len(subset), batch_size):
                        suffixes = decode(
                            model,
                            prefixes[i : i + batch_size],
                            hidden,
                            9 * (depth - step) + 1,
                            device,
                        )
                        for j, suffix in enumerate(suffixes, i):
                            gold = targets[j]
                            parsed = parse_output(
                                gold[:cut] + suffix, subset[j], "trace"
                            )
                            flags = dict(
                                correct=parsed is not None
                                and suffix[-10:] == gold[-10:],
                                valid=parsed is not None,
                                exact_suffix=suffix == gold[cut:],
                            )
                            counts["n"] += 1
                            for key, value in flags.items():
                                counts[key] += int(value)
                            output.write(
                                json.dumps(
                                    dict(
                                        id=subset[j]["id"],
                                        depth=depth,
                                        step=step,
                                        mode=mode,
                                        suffix=suffix,
                                        **flags,
                                    )
                                )
                                + "\n"
                            )
                    key = f"d{depth}/s{step}/{mode}"
                    summary["groups"][key] = counts
                    print(directory, key, counts, flush=True)
    summary["seconds"] = time.perf_counter() - started
    write_json(directory / "summary.json", summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = [r for r in read_rows("data/primary", "combination") if r["unseen"]]
    for seed in SEEDS:
        source = Path(f"runs/formal/primary-sample-trace-s{seed}")
        if (
            digest(source / "final.pt")
            != json.loads((source / "run.json").read_text())["checkpoint_sha256"]
        ):
            raise ValueError("Stale Trace weights")
        run(
            source / "final.pt",
            args.root / "masking" / f"s{seed}",
            rows,
            choose_device(args.device),
            args.batch_size,
            digest("data/primary/manifest.json"),
        )


if __name__ == "__main__":
    main()
