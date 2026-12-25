"""Tests for dual-task prompts, loss weights and training budgets."""

from __future__ import annotations

import unittest

import torch

from state_supervision.format import EXECUTE, FILLER, prompt, target
from state_supervision.model import ModelConfig, training_flops, Transformer
from state_supervision.ops import execute
from state_supervision.transfer import (
    AUX,
    aux_examples,
    build,
    gather,
    objective,
    prepare,
    task_prompt,
    TASKS,
    VOCABULARY,
)


def sample(depth):
    return dict(x=list(range(8)), program=["PAIR", "ROT", "INC", "END"][:depth])


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.rows = [sample(d) for d in range(1, 5)]
        self.cfg = ModelConfig(width=32, heads=2, layers=1, vocab_size=len(VOCABULARY))

    def test_prompts_and_labels(self):
        for r in self.rows:
            p = task_prompt(r)
            self.assertEqual(p, prompt(r))
            self.assertEqual(p[-1], EXECUTE)
            self.assertEqual(task_prompt(r, True), p[:-1] + [AUX])
            self.assertNotEqual(AUX, EXECUTE)
            for t in ("answer", "trace", "filler"):
                ((tokens, roles),) = list(aux_examples(r, t))
                expected = target(r, t)[0]
                self.assertEqual(tokens, p[:-1] + [AUX] + expected)
                self.assertEqual(roles, [0] * len(p) + [1] * len(expected))
                self.assertEqual(
                    tokens.count(FILLER),
                    8 * (len(r["program"]) - 1) if t == "filler" else 0,
                )
            states = execute(r["x"], r["program"])
            step_rows = list(aux_examples(r, "step"))
            self.assertEqual(len(step_rows), len(r["program"]) - 1)
            for i, (tokens, roles) in enumerate(step_rows):
                single = dict(x=states[i], program=[r["program"][i]])
                self.assertEqual(
                    tokens, task_prompt(single, True) + target(single, "answer")[0]
                )
                self.assertEqual(roles[-10:], [len(step_rows)] * 10)

    def test_equal_source_weight(self):
        torch.manual_seed(11)
        model = Transformer(self.cfg)
        for task in TASKS:
            main, aux, groups = prepare(self.rows, task, "cpu")
            a = gather(main, torch.arange(4))
            b = gather(aux, torch.arange(len(aux["lengths"])))
            d, extra = objective(model, a, b)

            def ce(batch):
                ids, labels, roles = batch
                return torch.stack(
                    [
                        torch.nn.functional.cross_entropy(
                            logits[mask != 0], y[mask != 0]
                        )
                        for logits, y, mask in zip(model(ids), labels, roles)
                    ]
                )

            torch.testing.assert_close(d, ce(a).mean())
            values = ce(b)
            ref = torch.stack([values[g].mean() for g in groups if g]).mean()
            torch.testing.assert_close(extra, ref)
            model.zero_grad(set_to_none=True)
            (d + extra).backward()
            self.assertTrue(torch.isfinite(model.embedding.weight.grad).all())
            if task == "step":
                loss = objective(
                    model, gather(main, torch.tensor([0])), gather(aux, torch.arange(0))
                )
                self.assertEqual(loss[1].item(), 0)

    def test_comparable_batches(self):
        baseline = None
        for task in TASKS:
            main, aux, groups = prepare(self.rows, task, "cpu")
            widths = [main["input_ids"].size(1), aux["input_ids"].size(1)]
            cost = training_flops(self.cfg, 4, 25) + training_flops(
                self.cfg,
                6 if task == "step" else 4,
                {"step": 22, "answer": 25}.get(task, 52),
            )
            plan, spent = build(
                self.rows, groups, self.cfg, widths, "compute", 4, 4, cost
            )
            self.assertEqual(spent, cost)
            self.assertEqual(len(plan), 1)
            if baseline is None:
                baseline = main
            for key in baseline:
                torch.testing.assert_close(main[key], baseline[key])
