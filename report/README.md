# DATA 8014 Group 12: Final Project Report

This is an English final project report in the official ICLR 2027 LaTeX style required by the supplied course guidelines. The main study is nine pages; references and detailed appendices follow separately.

The report was cross-checked against the Desktop project, ZIP, source code, and both presentations on 23 December 2026. See **REVIEW_NOTES.md** for the corrections and evidence limits. Experimental values, generated numerical tables, and figure files were preserved.

## Open or edit

- Read **DATA8014_Group12_Final_Report.pdf**.
- Edit **main.tex** for the main report.
- Edit **appendix.tex** for extended methods and numerical tables.
- Edit **statements.tex** for author contributions, AI use, and research transparency.
- Edit **references.bib** for the verified bibliography.

All source files, generated table definitions, vector figures, and template files needed to compile are included. No network access, model checkpoints, or experiment reruns are required for a normal LaTeX build.

## Overleaf

Upload the source ZIP as a new project, select **main.tex** as the main document, and use **pdfLaTeX**. Precompiled vector figure PDFs are included. The official style and bibliography style are included unchanged.

## Build locally

With TeX Live/MacTeX and latexmk:

    latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

The resulting main.pdf contains the complete report.

To regenerate the numerical tables and plot coordinates from the included evidence:

    python3 scripts/build_assets.py
    python3 scripts/compile_figures.py
    latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

Figure regeneration uses PGFPlots from TeX Live. The generator uses Python's standard library. Normal compilation does not run Python or PGFPlots.

To refresh evidence from the original project directory instead:

    python3 scripts/build_assets.py --project /path/to/data8014-presentation

This imports data_and_results/ and leaves the experimental source files unchanged.

## Report contents

1. Abstract and research motivation
2. Related work with verified references
3. Exact task semantics, function equivalence, data splits, architecture, supervision, budgets, and scoring
4. RQ1: state content, matched compute, program strata, state placement, isolated-step supervision, and dual-task response modes
5. RQ2: length extrapolation, prefix probes, early errors, and premature stopping
6. RQ3: state substitution, sham controls, repair, and fixed-position masking
7. Discussion, limitations, and conclusion
8. Appendices: transparency, semantic proof, full settings and resource accounting, all 24 base runs, stratified results, supplementary controls, seed-paired contrasts, full diagnostic tables, worked cases, and provenance

## Material alignment and numerical scope

All 106 files shared by the Desktop project and group_meeting_presentation_1222.zip are byte-identical. The Desktop folder adds .gitignore and the newer 17-slide presentation. The original 13-slide presentation remains the result reference.

The two datasets were regenerated with seed 2026. Their ten JSONL files match the verification manifests with LF line endings and the formal manifests after conversion to CRLF. This is a text-encoding difference, not a data difference.

The 208 base summary groups were checked against the per-seed CSV for means and sample standard deviations. The 12 mechanism and 10 dual-task groups were also checked against their per-seed CSVs. The latest-state masking count is exactly 13/18,750.

The report preserves the archived experimental results while narrowing unsupported causal interpretations. In particular, it does not claim that positional encoding was established as the cause of length failure, that placement proves subprogram reuse, or that seven repaired cases establish a general repair rate.

Full checkpoints, full training logs, raw complete predictions, and frozen dataset JSONL files are not included in the supplied presentation package. The report identifies this availability boundary. Its included evidence supports rebuilding displayed tables and plots, rather than a new independent rerun of all training.

## Authorship and required statements

The contribution statement follows the supplied instruction that Yunrong Ma was the lead contributor and prepared the presentation. Haoqi Hu is credited with substantive supporting work in literature review, experimental configuration and baseline verification, compute/reproducibility checks, and report review/revision.

Before submission, the authors should ensure the contribution and AI-use statements accurately describe their actual activities. Funding and competing-interest declarations were not recorded in the supplied materials and have not been invented.

## Template provenance

The original template files were obtained from the official ICLR repository:

- https://github.com/ICLR/Master-Template/blob/master/iclr2027/iclr2027_conference.sty
- https://github.com/ICLR/Master-Template/blob/master/iclr2027/iclr2027_conference.bst

The report overrides the running header to identify a DATA 8014 course report. It does not claim acceptance or publication at ICLR.

