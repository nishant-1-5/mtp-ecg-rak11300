# MTP report (LaTeX, IIT Mandi BTech format)

`main.tex` sets the layout (title page, front matter, section style); each chapter is in
`chapters/`. Figures are in `figures/` (copied from `docs/report/figures/`, which
`scripts/make_report_figures.py` generates). `main.pdf` is the compiled report.

## Compile

**Overleaf:** upload this folder (or zip it), set the main document to `main.tex`, compiler
pdfLaTeX. All packages are standard TeX Live packages.

**Locally** with the portable Tectonic in `.toolchain/tectonic/` (downloads packages on first run):

```powershell
cd docs/report/latex
..\..\..\.toolchain\tectonic\tectonic.exe -X compile main.tex
```

## Editing notes

- Declaration and Certificate pages are not included yet. Add them in
  `chapters/00_frontmatter.tex` before the Acknowledgements.
- After regenerating figures, copy them again: `Copy-Item docs/report/figures/*.png docs/report/latex/figures/`.
- File names and commands use `\code{...}`, which can break lines at `/` and `_`; use plain
  `_` inside it, not `\_`.
