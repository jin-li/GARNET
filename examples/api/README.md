# Model API examples

Short scripts that show the model API on cases with a known answer. Each one
reproduces a number of its V&V record, and
[tests/benchmarks/test_api_examples.py](../../tests/benchmarks/test_api_examples.py)
checks that it still does.

| Example | Shows | Reference | V&V record |
|---|---|---|---|
| [reflected_slab.py](reflected_slab.py) | `problem.to_model()`, `steady()` | exact eigenvalue (+0.44 pcm at 90 cells) | [reflected-slab](../../vv/verification/analytic/reflected-slab/) |
| [sp3_semianalytic.py](sp3_semianalytic.py) | `Model` by hand, `steady("sp3")` with P3 scattering | semi-analytic SP3 (+12.0 / +4.9 pcm at 50 cells) | [sp3-semianalytic](../../vv/verification/analytic/sp3-semianalytic/) |
| [hpmr_drum_worth.py](hpmr_drum_worth.py) | `build_hpmr2d(...).to_model()`, a drum-angle loop | the record's worth curve (polar absorber, refine 4) | [hpmr](../../vv/verification/code-to-code/hpmr/) |

The TWIGL benchmark (static k and the step and ramp transients) is
[examples/twigl_benchmark.py](../twigl_benchmark.py), checked by
[tests/benchmarks/test_model_twigl.py](../../tests/benchmarks/test_model_twigl.py).
