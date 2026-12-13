# Final Report

> **Version** 1 | **Updated** 2026-12-12 | **Draft**

## Overview

This folder holds the source of the final report: `main.tex`, the data
figures and the Mermaid diagrams. It says how to rebuild the figures, render
the diagrams and compile the report. Placeholders in the report are marked
`TODO` (red in the PDF); search for `TODO` before submitting.

## Contents

| Path | Content |
|---|---|
| `main.tex` | The report |
| `figures/` | Data figures, PDF (and PNG copies for a quick look) |
| `diagrams/` | Mermaid sources of the four diagrams |
| `make_figures.py` | Makes every file in `figures/` from the repository |

## Steps

1. Data figures, from the repository root. They read `training-data/` and
   the stored SVM run in `reports/svm/`:

   ```text
   uv run python submissions/final-report/make_figures.py
   ```

2. Diagrams: render each `diagrams/*.mmd` to a PDF of the same name in
   `diagrams/`, for example with the Mermaid command line tool:

   ```text
   npx -p @mermaid-js/mermaid-cli mmdc -i diagram-system.mmd \
     -o diagram-system.pdf --pdfFit
   ```

3. Upload `main.tex`, `figures/*.pdf` and `diagrams/*.pdf` to Overleaf,
   keeping the two folders, and compile with pdfLaTeX.
