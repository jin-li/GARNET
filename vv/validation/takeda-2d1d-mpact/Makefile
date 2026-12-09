PYTHON ?= python
PYTHONPATH := ../../..

.PHONY: all figures clean

all: takeda-2d1d-mpact.pdf

figures:
	MPLCONFIGDIR=/tmp/garnet-matplotlib PYTHONPATH=$(PYTHONPATH) $(PYTHON) make_figures.py

build/report.pdf: report.tex figures
	mkdir -p build
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build report.tex
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build report.tex

takeda-2d1d-mpact.pdf: build/report.pdf
	cp build/report.pdf $@

clean:
	rm -rf build takeda-2d1d-mpact.pdf figures tables
