# Build the GARNET theory report from data/*.json (written by run_cases.py).
PY ?= /opt/psi/conda-envs/x86_64/ra-standard_py312/bin/python

# The build starts from no auxiliary files: a .toc/.aux written with hyperref
# (cluster) does not parse without it (a local TeX lacking etoolbox.sty, where
# report.tex skips hyperref), and vice versa.
garnet-theory.pdf: report.tex make_figures.py $(wildcard data/*.json)
	$(PY) make_figures.py
	mkdir -p build
	rm -f build/report.aux build/report.toc build/report.out
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build report.tex >/dev/null
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build report.tex >/dev/null
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build report.tex | grep -iE "warning|overfull" || true
	cp build/report.pdf $@

clean:
	rm -rf build figures tables

.PHONY: clean
