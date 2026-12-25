# State placement and single-step supervision

Run these commands from `code/` after the primary split and base checkpoints
are available. The last command also reads the base evaluation records.

```bash
python3 run.py mechanism_suite --device cuda:0
python3 run.py masking --device cuda:0
python3 run.py mechanism_report
```

The four layouts use the same target length as Trace. Each missing state
uses eight filler tokens and the usual separator. At depth four the layouts
write the following states.

| Layout | Positions |
| --- | --- |
| Early | 1 |
| Middle | 2 |
| Late | 3 |
| Outer | 1 and 3 |

All four layouts write only the first state at depths two and three.
One-step programs have no intermediate state. The placement comparison
uses the 508, 234 and 508 four-step questions in the three pair locations.
The aligned comparison gives each location equal weight. Whole-set scores
weight locations by question count.

Answer + Step pairs the direct target with one independent sequence per
nonfinal transition. For each source program the loss averages the step
targets first. A one-step program contributes only to the direct term.
The four layouts use equal exposure. Answer + Step uses both budgets.
Together these conditions require 18 additional training runs.

The masking tests use the three original primary Trace models at equal
exposure. They keep rotary positions fixed and remove selected digit keys.
The previous string is the input at the first boundary. Each model has
2,500 such boundaries among the 6,250 tested.
