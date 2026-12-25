"""Tests for the interpreter, data splits, decoder and evaluation."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

import torch

from state_supervision.data import (
    catalogue,
    generate as generate_data,
    read_rows,
    validate,
)
from state_supervision.diagnostics import (
    continuation_outcome,
    run_diagnostics,
    trace_prefix,
)
from state_supervision.evaluate import measure
from state_supervision.format import (
    ANSWER,
    collate,
    DIGITS,
    encode_state,
    EOS,
    EXECUTE,
    ExecutionDataset,
    INPUT,
    losses,
    OPS,
    output_limit,
    PAD,
    parse_output,
    PROGRAM,
    prompt,
    STATE,
    target,
    TOKENS,
    VOCAB,
)
from state_supervision.model import generate, ModelConfig, training_flops, Transformer
from state_supervision.ops import apply_op, execute, signature
from state_supervision.train import answer_budget, build_plan, learning_rate


def row(program=("INC", "ROT", "END")):
    return {
        "id": "test",
        "x": list(range(8)),
        "program": list(program),
        "function": "test",
        "unseen": True,
        "stratum": "d3/ROT-END/unseen",
    }


class InterpreterOracle(torch.nn.Module):
    """Test double: follow displayed states, or deliberately recompute from x.

    This checks that intervention diagnostics distinguish the two behaviors,
    independently of whether a trained model has learned either behavior.
    """

    def __init__(self, recompute=False, corrupt=False):
        super().__init__()
        self.config = ModelConfig()
        self.recompute = recompute
        self.corrupt = corrupt

    def forward(self, tokens, mask=None):
        result = torch.zeros((*tokens.shape, len(TOKENS)), device=tokens.device)
        for i, sequence in enumerate(tokens.tolist()):
            sequence = [t for t in sequence if t != PAD]
            start = sequence.index(INPUT) + 1
            x = tuple(DIGITS.index(t) for t in sequence[start : start + 8])
            program = [
                TOKENS[t]
                for t in sequence[sequence.index(PROGRAM) + 1 : sequence.index(EXECUTE)]
            ]
            output = sequence[sequence.index(EXECUTE) + 1 :]
            if EOS in output:
                result[i, -1, EOS] = 100
                continue
            completed = min(len(output) // 9, len(program) - 1)
            previous = x
            if completed and not self.recompute:
                previous = tuple(
                    DIGITS.index(t)
                    for t in output[9 * (completed - 1) : 9 * (completed - 1) + 8]
                )
            elif self.recompute:
                previous = execute(x, program[:completed])[-1]
            state = apply_op(previous, program[completed])
            if self.corrupt and completed == 0 and len(program) > 1:
                state = ((state[0] + 1) % 8,) + state[1:]
            chunk = (
                encode_state(state) + [STATE]
                if completed < len(program) - 1
                else [ANSWER] + encode_state(state) + [EOS]
            )
            index = len(output) - 9 * completed
            result[i, -1, chunk[index]] = 100
        return result


class SemanticsTests(unittest.TestCase):
    def test_operations_and_noncommutativity(self):
        x = tuple(range(8))
        expected = {
            "REV": (7, 6, 5, 4, 3, 2, 1, 0),
            "ROT": (1, 2, 3, 4, 5, 6, 7, 0),
            "PAIR": (1, 0, 3, 2, 5, 4, 7, 6),
            "END": (7, 1, 2, 3, 4, 5, 6, 0),
            "INC": (1, 2, 3, 4, 5, 6, 7, 0),
            "REP": (1, 1, 2, 3, 4, 5, 6, 7),
        }
        for op, state in expected.items():
            self.assertEqual(apply_op(x, op), state)
        self.assertNotEqual(
            execute(x, ("ROT", "END"))[-1], execute(x, ("END", "ROT"))[-1]
        )
        with self.assertRaises(ValueError):
            apply_op([8] * 8, "ROT")

    def test_signature_against_execution_including_constant_maps(self):
        rng = random.Random(77)
        for _ in range(1000):
            p = [rng.choice(OPS) for _ in range(rng.randrange(1, 25))]
            x = [rng.randrange(8) for _ in range(8)]
            permutation, mapping = signature(p)
            self.assertEqual(
                tuple(mapping[x[i]] for i in permutation), execute(x, p)[-1]
            )
        constant_program = (["REP"] + ["INC"] * 7) * 7
        p, m = signature(["ROT"] + constant_program)
        self.assertEqual(len(set(m)), 1)
        self.assertEqual(p, tuple(range(8)))
        self.assertEqual(
            signature(constant_program), signature(["ROT"] + constant_program)
        )

    def test_function_support_both_splits(self):
        for split in ("primary", "secondary"):
            _, _, strata = catalogue(split)
            self.assertEqual(len(strata), 8)
            for key, functions in strata.items():
                if key.endswith("unseen"):
                    self.assertEqual(len(functions), 4 if key.startswith("d3") else 16)


class DataTests(unittest.TestCase):
    def test_frozen_reproducible_data_and_checksums(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "first", Path(tmp) / "second"
            a = generate_data(first, train_size=4800, eval_size=32)
            b = generate_data(second, train_size=4800, eval_size=32)
            self.assertEqual(a, b)
            self.assertEqual(validate(first)["combination"]["examples"], 32)
            with self.assertRaises(FileExistsError):
                generate_data(first)
            with (first / "id_test.jsonl").open("a") as handle:
                handle.write("{}\n")
            with self.assertRaises(ValueError):
                read_rows(first, "id_test")


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_causal_and_padding_invariance(self):
        torch.manual_seed(11)
        model = Transformer(ModelConfig(width=32, layers=1, heads=4)).eval()
        prefix = prompt(row())
        x = torch.tensor([prefix])
        with torch.no_grad():
            logits = model(x)
            padded = model(torch.tensor([[PAD, PAD] + prefix]))[:, 2:]
            extended = model(
                torch.tensor([prefix + [ANSWER] + encode_state(range(8))])
            )[:, : len(prefix)]
        torch.testing.assert_close(logits, padded, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(logits, extended, rtol=1e-4, atol=1e-5)

    def test_parameter_count_and_budget(self):
        self.assertEqual(Transformer().metadata()["parameters"], 4738816)
        rows = [row(["INC"] * d) for d in range(1, 5)] * 4
        cfg = ModelConfig(width=32, layers=1)
        budget = answer_budget(rows, 3, 4, cfg)
        answer_plan, answer_cost = build_plan(
            ExecutionDataset(rows, "answer"), 3, 4, cfg, budget=budget
        )
        trace_plan, trace_cost = build_plan(
            ExecutionDataset(rows, "trace"), 3, 4, cfg, budget=budget
        )
        self.assertEqual(answer_cost, budget)
        self.assertLess(len(trace_plan), len(answer_plan))
        self.assertLessEqual(trace_cost, budget)
        self.assertGreater(trace_cost + training_flops(cfg, 4, 52), budget)
        self.assertEqual(learning_rate(len(answer_plan) - 1, len(answer_plan), 3e-4), 0)

    def test_targets_masks_loss_and_backward(self):
        model = Transformer(ModelConfig(width=32, layers=1))
        for condition in ("answer", "trace", "filler", "copy"):
            r = row()
            tokens, _ = target(r, condition)
            self.assertEqual(len(tokens), output_limit(3, condition))
            self.assertIsNotNone(parse_output(tokens, r, condition))
            self.assertIsNone(parse_output(tokens[:-1], r, condition))
            self.assertIsNone(parse_output([EOS] + tokens[1:], r, condition))
            dataset = ExecutionDataset([r, row(["INC"])], condition)
            batch = collate(dataset.examples)
            self.assertEqual(int((batch["roles"] == 2).sum()), 20)
            values = losses(
                model(batch["input_ids"], batch["attention_mask"]),
                batch["labels"],
                batch["roles"],
            )
            self.assertTrue(torch.isfinite(values["total"]))
            values["total"].backward()
            self.assertTrue(torch.isfinite(model.embedding.weight.grad).all())
            model.zero_grad()


class DiagnosticTests(unittest.TestCase):
    def test_batched_generation_and_exact_metrics(self):
        oracle = InterpreterOracle()
        rows = [row(), row(["REP"]), row(["ROT"] * 8)]
        actual = generate(
            oracle,
            [prompt(r) for r in rows],
            [output_limit(len(r["program"]), "trace") for r in rows],
        )
        for r, tokens in zip(rows, actual):
            self.assertEqual(tokens, target(r, "trace")[0])
            metrics = measure(r, tokens, "trace")
            self.assertTrue(metrics["complete_trace"])
            self.assertTrue(all(t["valid"] for t in metrics["transitions"]))

    def test_state_following_and_recomputation_are_distinguished(self):
        rows = [row() for _ in range(12)]
        following, _ = run_diagnostics(InterpreterOracle(), rows, batch_size=4)
        recomputing, _ = run_diagnostics(
            InterpreterOracle(recompute=True), rows, batch_size=4
        )
        self.assertEqual(following["substitution"]["rate"], 1)
        self.assertEqual(following["sham"]["rate"], 1)
        self.assertEqual(recomputing["substitution"]["rate"], 0)
        self.assertEqual(
            recomputing["substitution_answer_categories"]["retained_original"],
            len(rows),
        )

    def test_repair_recovery_on_paired_errors(self):
        summary, details = run_diagnostics(
            InterpreterOracle(corrupt=True), [row() for _ in range(8)], batch_size=4
        )
        self.assertEqual(summary["repair_eligible_errors"], 8)
        self.assertEqual(summary["unedited"]["rate"], 0)
        self.assertEqual(summary["repair"]["rate"], 1)
        self.assertEqual(
            summary["repair_paired_outcomes"], {"unedited_0/repaired_1": 8}
        )

    def test_noop_interventions_are_excluded(self):
        rows = [row(["INC", "REP"]) for _ in range(60)]
        summary, details = run_diagnostics(InterpreterOracle(), rows, batch_size=8)
        excluded = sum(not i["eligible"] for i in details["interventions"])
        self.assertGreater(excluded, 0)
        self.assertEqual(summary["substitution"]["eligible"], len(rows) - excluded)


if __name__ == "__main__":
    unittest.main()
