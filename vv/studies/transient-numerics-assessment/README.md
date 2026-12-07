> **Rendered report:** [transient-numerics-assessment.pdf](transient-numerics-assessment.pdf) (tables and plots from the stored records; `make` rebuilds it, there is no `make data`: the records are not recomputed).

# Transient numerics assessment: analytic probes

`analytic-probes.json` holds independent standard-library probes (point-kinetics BE vs lagged FTM, joined error-norm unit sensitivity, an illustrative cost model). They do not execute GARNET. Written by `tools/assess_transient_numerics.py`; discussed in [numerical_scaling_plan.md](../../../docs/numerical_scaling_plan.md) and [exponential_transformation_plan.md](../../../docs/exponential_transformation_plan.md).
