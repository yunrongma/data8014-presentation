# When Do Intermediate Execution Steps Improve Compositional Generalization?

DATA 8014 · Group 12 · Yunrong Ma and Haoqi Hu

The model reads eight digits and a sequence of operations. For example, ROT
takes `01234567` to `12345670`. END then swaps the endpoints to give
`02345671`. The primary split excludes ROT followed by END and the reverse
order from training. The secondary split uses ROT and PAIR.

## Verify the archived results

Run from the project root with Python 3.10 or newer.

```bash
python3 code/validate_results.py
```

The check uses only the Python standard library. It regenerates the two
splits in a temporary directory and compares their hashes with the archived
manifests. It also checks run counts, statistics, diagnostic summaries and
intervention groups. Pass `--data code/data` to use existing splits.

## Project layout

| Path | Contents |
| --- | --- |
| `code/state_supervision/` | Data generation, model, training and evaluation |
| `code/run.py` | Command line interface, also available through `code/run.sh` |
| `code/tests/` | Tests for data, targets, training and evaluation |
| `code_snapshot/` | Original implementation used for regression tests |
| `data_and_results/` | Archived CSV and JSON files for the 66 training runs |

## Reproduce the experiments

To set up a new Python environment, run these commands at the project root.

```bash
bash code/setup.sh
source code/.venv/bin/activate
```

If you prefer an existing environment, run `python3 -m pip install -e ./code`
instead. Run the tests and the short CPU check from `code/`.

```bash
cd code
python3 run.py test
python3 run.py smoke --output runs/smoke
```

The smoke test uses a small model and compares resumed training against an
uninterrupted run. Use a new output directory for each invocation. Pass
`--full-model` to check the six-layer architecture with the same short schedule.

### Base runs

```bash
bash run.sh data --output data/primary --split primary
bash run.sh data --output data/secondary --split secondary
bash run.sh data --output data/primary --validate-only
bash run.sh data --output data/secondary --validate-only
bash run.sh suite --data-root data --output runs/formal --device cuda:0
```

The last command writes a plan. To train, evaluate and collect the Trace
diagnostics, run the following commands on the training machine.

```bash
bash run.sh suite --data-root data --output runs/formal --device cuda:0 \
    --hours 30 --diagnostic-limit 1000 --execute
bash run.sh report --runs runs/formal --output results
```

Training uses batches of 128 programs. The base suite evaluates and runs
diagnostics in batches of 256, as recorded in `data_and_results/plan.json`.
Each model seed (11, 22, 33) uses the same data seed (2026). Equal exposure
means 20 epochs over 50,000 programs. The matched compute runs use the
primary Answer cost of 720.192 trillion training FLOPs. The next batch is
skipped if it would exceed the budget.

| Study | New training runs | Instructions |
| --- | ---: | --- |
| Answer, Trace, Filler and Copy | 24 | Commands above |
| State placement and Answer + Step | 18 | [MECHANISMS.md](code/MECHANISMS.md) |
| Direct answers with an auxiliary task | 24 | [TRANSFER.md](code/TRANSFER.md) |

The two responses of a dual-task Trace model use the same weights. The
masking and intervention tests also reuse existing models.

### Optional exports

```bash
python3 run.py assets --output-dir artifacts
```

This command exports LaTeX table rows and plot data from the archived
results to an empty directory. No TeX installation is required. New
training runs write to `runs/` and `results/` and leave the archive intact.

## Data coverage

The archive contains aggregate results. It excludes checkpoints and individual
predictions. The two event totals in `depth5_counts.json` came from the group’s
original presentation. The validator checks the sample size and computes the
overlap bound. Recounting either event would require individual predictions.

The validator checks the bounds of the stored confidence intervals without
repeating the bootstrap. For the depth test with one operation left, 34/645
(5.27%) is an upper bound. The archive gives 34 successes across all prefix
lengths combined.

Training checks the source version on resume. Use the corresponding original
source when resuming a checkpoint from an earlier version.
