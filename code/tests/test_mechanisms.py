"""Tests for state placement, independent steps and attention masks."""

from __future__ import annotations

import unittest

import torch

from state_supervision.format import (
    collate,
    ExecutionDataset,
    FILLER,
    output_limit,
    pack_examples,
    parse_output,
    PARTIAL,
    prompt,
    STATE,
    state_slots,
    target,
)
from state_supervision.masking import decode, hidden_indices, last_logits, MODES
from state_supervision.mechanism_suite import specs
from state_supervision.model import generate, ModelConfig, training_flops, Transformer
from state_supervision.ops import execute
from state_supervision.step_aux import step_losses, StepDataset
from state_supervision.train import build_plan


def example(k):
    return dict(x=list(range(8)), program=["REV", "INC", "ROT", "END"][:k])


class MechanismTests(unittest.TestCase):
    def test_position_and_grammar(self):
        for k in range(1, 5):
            row = example(k)
            targets = []
            for mode in PARTIAL:
                out, roles = target(row, mode)
                targets.append(out)
                self.assertEqual(len(out), output_limit(k, "trace"))
                self.assertEqual(roles, target(row, "trace")[1])
                slots = state_slots(k, mode)
                states = [execute(row["x"], row["program"])[i] for i in sorted(slots)]
                self.assertEqual(parse_output(out, row, mode)["states"], states)
                for step in range(1, k):
                    idx = (step - 1) * 9
                    wrong = out.copy()
                    wrong[idx] = FILLER if step in slots else 9
                    self.assertIsNone(parse_output(wrong, row, mode))
                    self.assertEqual(out[idx + 8], STATE)
            if k < 4:
                self.assertTrue(all(t == targets[0] for t in targets))
        self.assertEqual(
            [state_slots(4, mode) for mode in PARTIAL], [{1}, {2}, {3}, {1, 3}]
        )

    def test_independent_rows_and_weights(self):
        rows = [example(k) for k in (1, 2, 3, 4)]
        data = StepDataset(rows)
        self.assertEqual(len(data), 4)
        self.assertEqual(len(data.examples), 10)
        self.assertEqual(data.examples[:4], ExecutionDataset(rows, "answer").examples)
        for r, group in zip(rows, data.groups):
            states = execute(r["x"], r["program"])
            for j, a in enumerate(group[1:]):
                single = dict(x=states[j], program=[r["program"][j]])
                self.assertEqual(
                    data.examples[a][0], prompt(single) + target(single, "answer")[0]
                )
        packed = pack_examples(data.examples, "cpu")
        self.assertEqual(packed["target_counts"].tolist(), [10] * 10)
        batch = collate(data.examples)
        z = torch.randn(*batch["labels"].shape, 23, requires_grad=True)
        got = step_losses(z, batch["labels"], batch["roles"])
        row_loss = torch.stack(
            [
                torch.nn.functional.cross_entropy(pred[mask != 0], y[mask != 0])
                for pred, y, mask in zip(z, batch["labels"], batch["roles"])
            ]
        )
        ref = (
            row_loss[:4].mean()
            + torch.stack([row_loss[g[1:]].mean() for g in data.groups[1:]]).mean()
        )
        torch.testing.assert_close(ref, got["total"])
        got["total"].backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertEqual(
            step_losses(z[:1], batch["labels"][:1], batch["roles"][:1])["aux"], 0
        )
        self.assertEqual(output_limit(4, "answer_step"), 10)

    def test_budget(self):
        cfg = ModelConfig()
        data = StepDataset([example(i) for i in range(1, 5)])
        cost = training_flops(cfg, 10, 25)
        plan, spent = build_plan(data, 3, 4, cfg, budget=cost)
        self.assertEqual((len(plan), spent), (1, cost))
        self.assertEqual(len(set(specs())), 18)

    def test_mask_keys(self):
        torch.manual_seed(3)
        model = Transformer(ModelConfig(width=32, layers=2, heads=2)).eval()
        row = example(4)
        p = prompt(row) + target(row, "trace")[0][:27]
        ids = torch.tensor([p])
        keys = torch.ones_like(ids, dtype=torch.bool)
        torch.testing.assert_close(last_logits(model, ids, keys), model(ids)[:, -1])
        out = decode(model, [p], [], 10, "cpu")[0]
        normal = generate(model, [p], [10])[0]
        self.assertEqual(normal, out[: len(normal)])
        self.assertEqual(hidden_indices(4, 3, "hide_latest"), list(range(34, 42)))
        self.assertEqual(hidden_indices(4, 3, "hide_previous"), list(range(25, 33)))
        for mode in MODES[1:]:
            hidden = hidden_indices(4, 3, mode)
            self.assertTrue(all(9 <= p[i] <= 16 for i in hidden))
            mask = keys.clone()
            mask[:, hidden] = False
            changed = ids.clone()
            changed[:, hidden] = 1
            torch.testing.assert_close(
                last_logits(model, ids, mask), last_logits(model, changed, mask)
            )
