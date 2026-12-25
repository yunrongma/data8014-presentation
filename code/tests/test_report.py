"""Check the examples, output layouts and run counts used in the report."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import torch

from state_supervision import mechanism_suite, suite, transfer_suite
from state_supervision.format import (
    ANSWER,
    EOS,
    FILLER,
    STATE,
    encode_state,
    losses,
    output_limit,
    parse_output,
    prompt,
    state_slots,
    target,
)
from state_supervision.ops import execute, signature
from state_supervision.step_aux import step_losses


class ReportExamples(unittest.TestCase):
    def test_three_step_trace(self):
        row = {"x": list(range(8)), "program": ["ROT", "END", "PAIR"]}
        states = execute(row["x"], row["program"])
        strings = ["".join(map(str, state)) for state in states]
        self.assertEqual(strings, ["01234567", "12345670", "02345671", "20436517"])
        self.assertEqual(len(prompt(row)), 15)
        tokens, roles = target(row, "trace")
        self.assertEqual(roles, [1] * 18 + [2] * 10)
        expected = (
            encode_state(states[1])
            + [STATE]
            + encode_state(states[2])
            + [STATE, ANSWER]
            + encode_state(states[3])
            + [EOS]
        )
        self.assertEqual(tokens, expected)
        self.assertEqual(parse_output(tokens, row, "trace")["answer"], states[-1])

    def test_permutation_and_function(self):
        short = signature(["ROT", "END", "PAIR"])
        long = signature(["ROT", "INC", "END", "PAIR"])
        self.assertEqual(short[0], long[0])
        self.assertNotEqual(short[1], long[1])

    def test_position_control(self):
        row = {"x": list(range(8)), "program": ["ROT", "ROT", "END", "PAIR"]}
        states = execute(row["x"], row["program"])
        layouts = {"early": {1}, "middle": {2}, "late": {3}, "outer": {1, 3}}
        for name, slots in layouts.items():
            with self.subTest(layout=name):
                self.assertEqual(state_slots(1, name), set())
                self.assertEqual(state_slots(2, name), {1})
                self.assertEqual(state_slots(3, name), {1})
                self.assertEqual(state_slots(4, name), slots)
                tokens, _ = target(row, name)
                self.assertEqual(len(tokens), 37)
                for step in range(1, 4):
                    start = 9 * (step - 1)
                    digits = (
                        encode_state(states[step]) if step in slots else [FILLER] * 8
                    )
                    self.assertEqual(tokens[start : start + 9], digits + [STATE])

    def test_early_stop_is_not_a_valid_five_step_output(self):
        row = {"x": list(range(8)), "program": ["ROT"] * 5}
        tokens, _ = target(row, "trace")
        self.assertEqual(len(tokens), 46)
        self.assertEqual(output_limit(8, "trace"), 73)
        tokens[36] = EOS
        self.assertIsNone(parse_output(tokens, row, "trace"))

    def test_trace_loss_averages_only_active_examples(self):
        logits = torch.tensor([[[0.0, 1.0], [0.0, 2.0]], [[0.0, 4.0], [0.0, 0.0]]])
        labels = torch.zeros((2, 2), dtype=torch.long)
        roles = torch.tensor([[1, 2], [2, 0]])
        nll = -logits.log_softmax(-1)[:, :, 0]
        result = losses(logits, labels, roles)
        torch.testing.assert_close(result["aux"], nll[0, 0])
        torch.testing.assert_close(result["final"], (nll[0, 1] + nll[1, 0]) / 2)

    def test_step_loss_weights_source_programs_equally(self):
        # The first source has one transition, the second has two, the third has none.
        logits = torch.tensor([[[0.0, x]] for x in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)])
        labels = torch.zeros((6, 1), dtype=torch.long)
        roles = torch.tensor([[2], [-1], [2], [-2], [-2], [2]])
        nll = -logits.log_softmax(-1)[:, 0, 0]
        result = step_losses(logits, labels, roles)
        final = nll[[0, 2, 5]].mean()
        auxiliary = (nll[1] + nll[3:5].mean()) / 2
        torch.testing.assert_close(result["final"], final)
        torch.testing.assert_close(result["aux"], auxiliary)
        torch.testing.assert_close(result["total"], final + auxiliary)


class ExperimentPlan(unittest.TestCase):
    def test_base_plan_matches_archive(self):
        root = Path(__file__).resolve().parents[2]
        archived = json.loads((root / "data_and_results/plan.json").read_text())
        args = suite.parser().parse_args(["--device", "cuda:0"])
        plan = suite.build_plan(
            args, Path("data"), Path("runs/formal"), 720_192_000_000_000
        )

        def commands(items):
            # The original plan stores absolute Windows paths.
            for item in items:
                for command in [item["train"], item["evaluate"], *item["diagnostics"]]:
                    flags = command[1:].copy()
                    for flag in ("--data", "--output", "--checkpoint"):
                        if flag in flags:
                            i = flags.index(flag) + 1
                            parts = flags[i].replace(chr(92), "/").split("/")
                            keep = 2 if flag == "--checkpoint" else 1
                            flags[i] = "/".join(parts[-keep:])
                    yield item["name"], flags

        self.assertEqual(list(commands(plan)), list(commands(archived)))

    def test_reported_runs(self):
        seeds = (11, 22, 33)
        base = {
            ("primary", "sample", method, seed)
            for method in ("answer", "trace", "filler", "copy")
            for seed in seeds
        }
        base.update(
            (split, "compute", method, seed)
            for split in ("primary", "secondary")
            for method in ("answer", "trace")
            for seed in seeds
        )
        mechanism = {
            (method, "sample", seed)
            for method in ("early", "middle", "late", "outer", "answer_step")
            for seed in seeds
        }
        mechanism.update(("answer_step", "compute", seed) for seed in seeds)
        dual = {
            (mode, task, seed)
            for mode in ("sample", "compute")
            for task in ("answer", "trace", "filler", "step")
            for seed in seeds
        }
        self.assertCountEqual(suite.experiment_specs(), base)
        self.assertCountEqual(mechanism_suite.specs(), mechanism)
        self.assertCountEqual(transfer_suite.specs(), dual)


if __name__ == "__main__":
    unittest.main()
