PYTHON ?= python
PYTHONPATH := ../../../..

.PHONY: all figures clean

all: lra2d-adaptive-bdf.pdf

figures:
	MPLCONFIGDIR=/tmp/garnet-matplotlib PYTHONPATH=$(PYTHONPATH) $(PYTHON) make_figures.py
	MPLCONFIGDIR=/tmp/garnet-matplotlib PYTHONPATH=$(PYTHONPATH) $(PYTHON) make_figures_20261204.py

build/report.pdf: report.tex figures
	mkdir -p build
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build report.tex
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build report.tex

lra2d-adaptive-bdf.pdf: build/report.pdf
	cp build/report.pdf $@

clean:
	rm -rf build lra2d-adaptive-bdf.pdf figures
