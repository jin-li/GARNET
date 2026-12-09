# Shared rules for the V&V reports. A report Makefile sets REPORT (the PDF
# name without .pdf) and includes this file:
#     REPORT := analytic-diffusion
#     include ../../common/report.mk   (../../../common/report.mk under verification/*)
#
#   make          figures/tables from data/, then the PDF (no recomputation)
#   make data     rerun the cases (run_cases.py) and overwrite data/
PYTHON ?= python
# the repository root, from this file's own location (reports sit at different depths)
REPO := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))../..)
ENV := MPLCONFIGDIR=/tmp/garnet-matplotlib PYTHONPATH=$(REPO) OMP_NUM_THREADS=$${OMP_NUM_THREADS:-4}

.PHONY: all data figures clean

all: $(REPORT).pdf

data:
	$(ENV) $(PYTHON) run_cases.py

figures:
	$(ENV) $(PYTHON) make_figures.py

build/report.pdf: report.tex figures
	mkdir -p build
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build report.tex > build/latex.log
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build report.tex > build/latex.log

$(REPORT).pdf: build/report.pdf
	cp build/report.pdf $@

clean:
	rm -rf build $(REPORT).pdf figures tables
