"""Coupling with thermal-hydraulic solvers of a water-cooled core (experimental).

docs/th_coupling.md. One interface -- a solver-neutral
:class:`ThermalProblem`, the :class:`ThermalParticipant` contract, a mesh map
and a host -- and one adapter for each solver in :mod:`garnet.th.adapters`.
"""

from .participant import (FEEDBACK_FIELDS, INPUTS, OPTIONAL_OUTPUTS, OUTPUTS,
                          REQUIRED_OUTPUTS, ThermalParticipant, ThermalSolveError,
                          ThermalStepInfo)
from .problem import Rod, Solid, Table, ThermalProblem, evaluate, is_constant
from .mapping import ChannelMap
from .driver import (CoupledSteadyResult, CoupledTransientResult, apply_feedback,
                     coupled_steady, coupled_transient)

__all__ = [
    "FEEDBACK_FIELDS", "INPUTS", "OPTIONAL_OUTPUTS", "OUTPUTS", "REQUIRED_OUTPUTS",
    "ChannelMap", "CoupledSteadyResult", "CoupledTransientResult",
    "Rod", "Solid", "Table", "ThermalParticipant", "ThermalProblem", "ThermalSolveError",
    "ThermalStepInfo", "apply_feedback", "coupled_steady", "coupled_transient", "evaluate", "is_constant",
]
