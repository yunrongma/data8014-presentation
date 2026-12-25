"""Prompt and target tokens for direct answers and intermediate states."""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

from .ops import execute, OPS

TOKENS = (
    (
        "<pad>",
        "<bos>",
        "<eos>",
        "<input>",
        "<program>",
        "<execute>",
        "<state>",
        "<answer>",
        "<filler>",
    )
    + tuple(map(str, range(8)))
    + OPS
)
VOCAB = {token: i for i, token in enumerate(TOKENS)}
PAD, BOS, EOS, INPUT, PROGRAM, EXECUTE, STATE, ANSWER, FILLER = range(9)
DIGITS = tuple(VOCAB[str(v)] for v in range(8))
PARTIAL = ("early", "middle", "late", "outer")
CONDITIONS = ("answer", "trace", "filler", "copy", "answer_step") + PARTIAL


def state_slots(depth: int, condition: str) -> set[int]:
    """Return one-based state positions. All four layouts agree below depth four."""
    if condition == "trace":
        return set(range(1, depth))
    if condition not in PARTIAL or depth < 2:
        return set()
    if depth < 4:
        return {1}
    return {
        "early": {1},
        "middle": {depth // 2},
        "late": {depth - 1},
        "outer": {1, depth - 1},
    }[condition]


def encode_state(state):
    return [DIGITS[v] for v in state]


def prompt(row: dict) -> list[int]:
    return (
        [BOS, INPUT]
        + encode_state(row["x"])
        + [PROGRAM]
        + [VOCAB[o] for o in row["program"]]
        + [EXECUTE]
    )


def target(row: dict, condition: str) -> tuple[list[int], list[int]]:
    """Return target tokens and loss roles (1 for intermediate, 2 for final)."""
    if condition not in CONDITIONS:
        raise ValueError(condition)
    states = execute(row["x"], row["program"])
    aux = []
    if condition not in ("answer", "answer_step"):
        slots = state_slots(len(row["program"]), condition)
        for t, state in enumerate(states[1:-1], 1):
            if condition == "copy":
                symbols = encode_state(row["x"])
            elif t in slots:
                symbols = encode_state(state)
            else:
                symbols = [FILLER] * 8

            aux.extend(symbols + [STATE])
    final = [ANSWER] + encode_state(states[-1]) + [EOS]
    return aux + final, [1] * len(aux) + [2] * len(final)


def output_limit(depth: int, condition: str) -> int:
    return 10 if condition in ("answer", "answer_step") else 9 * depth + 1


def parse_output(tokens, row: dict, condition: str) -> dict | None:
    """Return the decoded states and answer if the output follows the grammar."""
    tokens = list(tokens)
    if EOS in tokens:
        tokens = tokens[: tokens.index(EOS) + 1]
    depth = len(row["program"])
    if len(tokens) != output_limit(depth, condition):
        return None
    aux_states = []
    offset = 0
    if condition not in ("answer", "answer_step"):
        slots = state_slots(depth, condition)
        for t in range(1, depth):
            symbols = tokens[offset : offset + 8]
            if tokens[offset + 8] != STATE:
                return None
            if t not in slots and condition != "copy":
                if symbols != [FILLER] * 8:
                    return None
            elif any(v not in DIGITS for v in symbols):
                return None
            else:
                aux_states.append(tuple(DIGITS.index(v) for v in symbols))
            offset += 9
    if tokens[offset] != ANSWER or tokens[-1] != EOS:
        return None
    symbols = tokens[offset + 1 : offset + 9]
    if any(v not in DIGITS for v in symbols):
        return None
    return {"states": aux_states, "answer": tuple(DIGITS.index(v) for v in symbols)}


class ExecutionDataset(Dataset):
    def __init__(self, rows, condition):
        self.rows = rows
        self.condition = condition
        self.examples = []
        for row in rows:
            prefix = prompt(row)
            suffix, roles = target(row, condition)
            self.examples.append((prefix + suffix, [0] * len(prefix) + roles))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def collate(examples):
    b = len(examples)
    length = max(len(tokens) - 1 for tokens, _ in examples)
    inputs = [[PAD] * length for _ in range(b)]
    labels = [[PAD] * length for _ in range(b)]
    roles = [[0] * length for _ in range(b)]
    mask = [[False] * length for _ in range(b)]
    for i, (tokens, groups) in enumerate(examples):
        n = len(tokens) - 1
        inputs[i][:n] = tokens[:-1]
        labels[i][:n] = tokens[1:]
        roles[i][:n] = groups[1:]
        mask[i][:n] = [True] * n
    return {
        "input_ids": torch.tensor(inputs, dtype=torch.long),
        "attention_mask": torch.tensor(mask, dtype=torch.bool),
        "labels": torch.tensor(labels, dtype=torch.long),
        "roles": torch.tensor(roles, dtype=torch.long),
    }


def pack_examples(examples, device):
    """Pad once per split and keep the sequence lengths on the CPU."""
    batch = collate(examples)
    lengths = batch["attention_mask"].sum(dim=1)
    target_counts = (batch["roles"] != 0).sum(dim=1)
    return {
        "input_ids": batch["input_ids"].to(device),
        "labels": batch["labels"].to(device),
        "roles": batch["roles"].to(device),
        "lengths": lengths,
        "token_counts": lengths,
        "target_counts": target_counts,
    }


def losses(logits: torch.Tensor, labels: torch.Tensor, roles: torch.Tensor) -> dict:
    """Average each loss over examples that contain the corresponding target."""
    token_loss = torch.nn.functional.cross_entropy(
        logits.float().transpose(1, 2), labels, reduction="none"
    )
    result = {}
    # A one-step program contributes only to the final loss.

    for name, role in (("final", 2), ("aux", 1)):
        mask = (roles == role).to(token_loss.dtype)
        counts = mask.sum(1)
        per_example = (token_loss * mask).sum(1) / counts.clamp_min(1.0)
        active = (counts > 0).to(token_loss.dtype)
        result[name] = (per_example * active).sum() / active.sum().clamp_min(1.0)
    result["total"] = result["final"] + result["aux"]
    return result
