# Report cross-check: 23 December 2026

The report was checked against `group_meeting_presentation_1222.zip`, the Desktop project's code and recorded results, the original 13-slide PPT, and the updated 17-slide PPT. This is a source-consistency review, not an independent rerun of model training.

## Changes made

- Clarified strict final-answer scoring: output grammar and all eight final digits must be correct; intermediate digit correctness is a separate measure. The parser in `code/state_supervision/format.py` and evaluation in `evaluate.py` implement this distinction.
- Clarified that fixed-placement models generate their designated states at test time. Gold states supervise training; ordinary evaluation does not supply them.
- Qualified the Answer+Step interpretation. Its equal-exposure result uses more training computation than Answer, so that gain does not isolate the effect of single-step information. The reported accuracies remain 74.03% at equal exposure and 51.63% at matched compute.
- Specified the diagnostic sampling population: 1,000 deterministically shuffled questions per set and model, with both seen and unseen functions in combination diagnostics. This differs from the main unseen-only metric. Within a split, sampled questions repeat across model seeds and budgets.
- Made the Step auxiliary-loss normalization precise: inverse multiplicity equalizes contributions among sources with nonfinal transitions; depth-one programs have no Step auxiliary row.
- Identified 11.96% direct versus 0% trace accuracy on longer programs as a result for the equal-exposure **Trace-auxiliary models**, rather than for every dual-task condition.
- Identified the 3,750 depth-five trajectories as the primary equal-exposure cohort. The 3,421 first-step deviations and 3,304 length-37 generations are explicitly attributed to original PPT slide 11 / updated PPT slide 14.
- Limited the AI-use statement to documented presentation/report assistance and the checks performed during report preparation. Earlier use of AI in experimental development or training was not established by the supplied records.

## Verification performed

- The 106 shared project/ZIP files are byte-identical. The source project adds `.gitignore` and the 17-slide PPT; the report directory is excluded from this original-material comparison.
- All 208 base summary means and sample SDs were recomputed from 624 per-run/per-group CSV rows. All 130 base seed-paired contrasts were checked.
- All 12 mechanism and 10 dual-task aggregate groups were checked against their per-seed CSVs. The placement contrast was recomputed with equal cell weights. Eight dual-task contrasts and their paired counts were checked.
- Results and resources for all 24 base runs agree between the per-run JSON and CSV. The 27 diagnostic summaries have consistent denominators; eligible combination substitutions total 8,982, and eligible secondary repairs total seven.
- Masking checks confirm 6,250 prefixes per seed and 18,750 continuations per condition. Hiding the latest state yields exactly 13 correct final answers.
- Both datasets were freshly regenerated with seed 2026. Their catalogues and support match the formal manifests. All ten JSONL hashes match the verification manifests under LF and formal manifests under CRLF.
- Interpreter examples and the seen/unseen program examples were checked against the supplied operations and catalogue.
- Experimental plot images in the original PPT are retained byte-for-byte on the corresponding updated slides. Literature descriptions were checked against the ten cited papers' primary records; no bibliography changes were needed.
- All 12 report table files and all eight figure source/PDF files are byte-identical to the prior report. Experimental source files and presentation files were not edited.

## Evidence limits retained

The curated ZIP contains summaries and selected cases, but no complete formal prediction files or checkpoints. The two depth-five trajectory counts can therefore be checked against the PPT, but cannot be independently recounted from the supplied raw artifacts. No new performance measurements or training runs were produced. Mechanistic explanations remain hypotheses; the report does not attribute length failure to positional encoding, infer an exclusive state-following circuit, or generalize a seven-case repair result.

Author contributions follow the user's stated allocation, with Yunrong Ma as lead contributor and sole presentation preparer. They are not an independently verified activity log. The AI-use paragraph documents known assistance and does not certify an unknown earlier development history.

Machine-readable checks are included under `evidence/crosscheck/`. A copy of the report before this revision is retained in the working-directory backup outside the Desktop project. The updated Desktop PDF and source ZIP correspond to the revised LaTeX files.
