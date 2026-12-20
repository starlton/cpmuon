#!/usr/bin/env bash
# Build paper/arxiv_source.tar.gz: the files arXiv needs to compile the report.
set -euo pipefail
cd "$(dirname "$0")/../paper"
latexmk -pdf -interaction=nonstopmode -halt-on-error paper.tex >/dev/null
figs=$(grep -o 'figures/[A-Za-z0-9_]*\.pdf' paper.tex | sort -u)
tar czf arxiv_source.tar.gz paper.tex paper.bbl refs.bib $figs
echo "wrote paper/arxiv_source.tar.gz with: paper.tex paper.bbl refs.bib $figs"
