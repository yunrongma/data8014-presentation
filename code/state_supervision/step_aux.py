"""Independent operation examples paired with the same end-to-end Answer batch."""
import torch.nn.functional as F

from .format import ExecutionDataset, prompt, encode_state, ANSWER, EOS
from .ops import execute


class StepDataset(ExecutionDataset):
    def __init__(self, rows):
        super().__init__(rows, "answer_step")
        self.groups = []
        for i, row in enumerate(rows):
            states = execute(row["x"], row["program"])
            count = len(row["program"]) - 1
            group = [i]
            for j, op in enumerate(row["program"][:-1]):
                prefix = prompt({"x": states[j], "program": [op]})
                tokens = prefix + [ANSWER] + encode_state(states[j + 1]) + [EOS]
                # Negative role tags carry the number of steps in this source.
                roles = [0] * len(prefix) + [-count] * 10
                group.append(len(self.examples))
                self.examples.append((tokens, roles))
            self.groups.append(group)

    def __len__(self):
        return len(self.groups)

    def expand(self, indices):
        return [j for i in indices for j in self.groups[i]]


def step_losses(logits, labels, roles):
    ce = F.cross_entropy(logits.float().transpose(1, 2), labels, reduction="none")
    per_row = (ce * roles.ne(0)).sum(1) / roles.ne(0).sum(1).clamp_min(1)
    main = roles.eq(2).any(1).float()
    counts = -roles.amin(1)
    weight = counts.gt(0).float() / counts.clamp_min(1)
    final = (per_row * main).sum() / main.sum().clamp_min(1)
    aux = (per_row * weight).sum() / weight.sum().clamp_min(1)
    return {"final": final, "aux": aux, "total": final + aux}

