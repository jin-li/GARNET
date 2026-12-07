# Validation

Validation here means comparison with experimental data or with extremely
high-quality references such as Monte Carlo. Comparisons with other
deterministic codes, published deterministic solutions, closed-form solutions
or self-convergence are verification and live in
[`../verification/`](../verification/) and [`../benchmarks/`](../benchmarks/)
(see [`../README.md`](../README.md)).

| Evidence | Kind | Reference | Record |
|---|---|---|---|
| [`test_c5g7.py`](test_c5g7.py) | test (pytest) | OECD/NEA C5G7 MOX 2D: OpenMC/MCNP transport k = 1.18655 for every SPN/SDPN family; NEA MCNP pin powers for the pin-resolved diffusion case (slow) | [carreno2024-sdpn-vv](../../benchmark-results/carreno2024-sdpn-vv/) |
| Godiva (GeN-Foam `Godiva_SN` tutorial) | stored study, no test | critical experiment, k = 1.000, solved with GeN-Foam's own 23-group data (the 1D/3D S_N gap to the experiment is a property of those data) | [godiva-genfoam/](../../benchmark-results/godiva-genfoam/) · [PDF](../../benchmark-results/godiva-genfoam/godiva-genfoam.pdf) |
| FEMFFUSION SDP_N study (Carreño et al. 2024), C5G7 part | stored study; its homogenized and pin-resolved checks are `test_c5g7.py` | MCNP k = 1.18655, NEA MCNP pin powers, OpenMC flux traverses | [carreno2024-sdpn-vv/](../../benchmark-results/carreno2024-sdpn-vv/) · [PDF](../../benchmark-results/carreno2024-sdpn-vv/carreno2024-sdpn-vv.pdf) |
| Takeda model 1, 2D/1D transport vs MPACT | stored study on branch `2D-1D-transport-v2` (not on `main`), no test here | Takeda–Ikeda Monte Carlo eigenvalues (±60 pcm); MPACT for the code-to-code part | listed in [benchmark-results/README.md](../../benchmark-results/README.md#validation-experiment-or-monte-carlo-reference) |

The Brantley–Larsen part of the SDP_N study is compared with the paper's
deterministic results and is verification
([`../benchmarks/test_brantley_larsen_2d.py`](../benchmarks/test_brantley_larsen_2d.py)).
No other stored study has a Monte Carlo or experimental reference: the HP-MR
model only takes its pin layout from a Serpent deck (geometry, not a k or
power reference), and the HP-MR SPH study states that no S_N or Monte Carlo
reference exists. All records, sorted by reference type:
[benchmark-results/README.md](../../benchmark-results/README.md).
