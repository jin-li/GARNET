# SPH equivalence: formulation checks and HP-MR

The primary artifact is [vv-hpmr-sph.pdf](vv-hpmr-sph.pdf) (4 pages):
reaction-rate preservation, flux-volume vs fixed-k SPH on reflective and
vacuum colorsets (including the no-solution case), the D*mu gauge, SPH
kinetics, SPH of the HP-MR against SP3/SDP1/SDP2 references (refine 4 and 8,
drums in and out), SPH-DF on the pin-resolved HP-MR, and the tabulated
SPH-DF table in drum angle with its transient.

```bash
make PYTHON=python                 # figures, tables and PDF from data/
make data PYTHON=python            # rerun (~15 min, one thread)
python run_cases.py hpmr           # or a subset: formulation hpmr sphdf table snhom
```

`snhom` (tri-S_N assembly homogenization, test_hpmr_sn_homogenization.py) is
available but was not run for this edition and is not in the PDF.

Tests covered: `tests/verification/test_sph.py`, `test_sph_df.py`,
`test_sphdf_table.py`, `tests/validation/test_hpmr_sph.py`,
`test_hpmr_sph_reference_families.py`. The SPH audit and its GH200 evidence:
`docs/qa/sph_audit_2026-11-13.md`, `docs/qa/sph_audit_evidence/`.
