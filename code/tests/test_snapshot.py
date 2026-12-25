"""Compare one input per program with the original implementation."""

from __future__ import annotations

import itertools
import sys
import unittest
from pathlib import Path

from state_supervision import evaluate, ops, transfer
from state_supervision import format as encoding

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from code_snapshot import evaluate as original_eval
from code_snapshot import format as original_encoding
from code_snapshot import ops as original_ops
from code_snapshot import transfer as original_transfer


class SnapshotTests(unittest.TestCase):
    def test_programs_up_to_depth_four(self):
        x = tuple(range(8))
        for depth in range(1, 5):
            for program in itertools.product(ops.OPS, repeat=depth):
                with self.subTest(program=program):
                    row = {
                        "id": "test",
                        "x": x,
                        "program": program,
                        "function": ops.signature_key(program),
                        "unseen": False,
                        "stratum": None,
                    }
                    self.assertEqual(
                        ops.execute(x, program), original_ops.execute(x, program)
                    )
                    self.assertEqual(
                        row["function"], original_ops.signature_key(program)
                    )
                    self.assertEqual(
                        encoding.prompt(row), original_encoding.prompt(row)
                    )
                    for method in encoding.CONDITIONS:
                        tokens, roles = encoding.target(row, method)
                        self.assertEqual(
                            (tokens, roles), original_encoding.target(row, method)
                        )
                        # Check a complete target and the same target without EOS.
                        for output in (tokens, tokens[:-1]):
                            self.assertEqual(
                                evaluate.measure(row, output, method),
                                original_eval.measure(row, output, method),
                            )
                    for task in transfer.TASKS:
                        self.assertEqual(
                            list(transfer.aux_examples(row, task)),
                            list(original_transfer.aux_examples(row, task)),
                        )


if __name__ == "__main__":
    unittest.main()
