# Final Report

> **Version** 3 | **Updated** 2026-12-12 | **Draft**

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
| `diagrams/` | The two diagrams: Mermaid sources, PDF (and PNG copies) |
| `make_figures.py` | Makes every file in `figures/` from the repository |

## Steps

1. Data figures, from the repository root. They read `training-data/` and
   the stored training run of each model in `reports/<family>/training/`:

   ```text
   uv run python submissions/final-report/make_figures.py
   ```

2. Diagrams: the PDFs in `diagrams/` are rendered from the `.mmd` files
   next to them. After changing one, render it again with the Mermaid
   command line tool (version 12 fits the page to the diagram), from
   `diagrams/`:

   ```text
   npx -p @mermaid-js/mermaid-cli mmdc -i diagram-system.mmd \
     -o diagram-system.pdf
   ```

3. Upload `main.tex`, `figures/*.pdf` and `diagrams/*.pdf` to Overleaf,
   keeping the two folders, and compile with pdfLaTeX.
