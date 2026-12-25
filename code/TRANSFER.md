# Direct answers with an auxiliary task

Generate the primary split first, then run from `code/`.

```bash
python3 run.py transfer_suite --device cuda:0
python3 run.py transfer_report
```

Each model shares weights across two forward passes. The direct prompt ends
with `<execute>`. The auxiliary prompt ends with `<aux>`, the 24th token.
This adds 256 parameters to the base model, giving 4,739,072 in total.

| Auxiliary task | Target |
| --- | --- |
| Answer | Repeat the direct answer with the auxiliary marker |
| Filler | Fill every intermediate block, then write the answer |
| Step | Predict each nonfinal transition from the correct preceding state |
| Trace | Write each intermediate state and the answer |

The two losses have equal weights. For Step we average transitions within
each source program before averaging over sources with at least one transition.

Four tasks, two budgets and three seeds give 24 trained models. All 24
produce direct answers at test time. The six Trace models also produce traces
with the auxiliary marker. The resulting 30 response rows contain six paired
comparisons at fixed weights.
