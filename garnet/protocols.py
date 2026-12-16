"""The implicit contracts of the transient steppers and the eigen engines,
written down as :class:`typing.Protocol` classes.

Nothing here changes a class: the steppers and engines conform (or not) by
their shape, and ``tests/verification/test_stepper_protocols.py`` checks
which do, on tiny models built through the public model API. The protocols
marked runtime-checkable work with ``isinstance``; that checks only that the
members are present (on Python >= 3.12 through
:func:`inspect.getattr_static`, so a member forwarded by ``__getattr__`` does
not count), never their signatures or behaviour. :func:`takes_exact_target`
checks the one signature that matters to a driver (``advance``'s
keyword-only ``to``).

Transient steppers
------------------
:class:`TransientStepper`, the core: what ``Model.stepper(...)`` returns for
every method. ``initialize(dt)`` solves the t = 0 state (critically adjusted,
``P(0) = 1``; ``Model.stepper`` has already called it), ``advance(dt)`` takes
one step of width ``dt`` (with adaptive control, one coupling window, the
controller's steps inside it) and returns the step's record (a
:class:`~garnet.kinetics_stepper.StepInfo` or, for the diffusion stepper and
the adaptive window stepper, the new time), ``restart()`` marks a
discontinuity before the next step (the multistep history restarts there),
``result()`` is the :class:`~garnet.transient.TransientResult` of the march
so far, ``time`` / ``power`` the clock and ``P/P0`` after the last accepted
step, ``flux`` the current scalar flux per group (backend arrays; read-only:
it may be the march's own arrays).

The ``on_step(t, flux, power)`` observer (:class:`OnStep`; given as
``solver_kwargs={"on_step": ...}`` to ``Model.stepper``, ``on_step=`` to
``Model.transient``): called once per accepted step, after the step, never
at t = 0 (``initialize``) and never for a rejected or failed trial of an
adaptive march. ``flux`` is a private copy (per group, grid layout; a
``(G, ...)`` array on the batched GPU diffusion path): the observer may keep
it across steps and write to it without changing the march.

:class:`CheckpointableStepper` adds the rollback contract of
:class:`garnet.rollback.Checkpointable`: ``save_state()`` returns an opaque
deep-copied snapshot that ``restore_state`` can return to any number of
times; ``state_to_bytes`` / ``state_from_bytes`` serialize it with a format
number and the problem's ``checkpoint_fingerprint()`` (a mismatch is
refused). A snapshot is self-contained (k0 and the rest of the t = 0 state
included), so it restores onto a *fresh* stepper of the same problem, and
the march after a restore is bit-identical to the march that never stopped.

:class:`ExactTargetStepper`: ``advance(dt, *, to=None)`` ends the step at
``to`` exactly (``time == to`` bit for bit; the problem is evaluated there),
not at ``time + dt``, which can miss an event or ``t_end`` by the last bit;
``exact_targets = True`` tells :func:`garnet.time_march.march` to pass the
schedule's step ends.

:class:`CoupledStepper`: what a coupling host (:mod:`garnet.coupling_backends`,
preCICE / MOOSE) uses besides the checkpoints: ``set_input`` (an external
field for ``materials_at(t, inputs)``, copied and checkpointed), ``inputs``,
``fission_rate_density()`` (its volume-weighted sum is ``power``) and
``solver`` (its grid).

:class:`MarchDriver`: the lower-level stepper that
:func:`garnet.time_march.march` and :class:`garnet.time_march.AdaptiveMarch`
drive (the fixed schedule, the adaptive BDF controller): an exact-target
``advance`` and the controller's hooks ``scheme``, ``error_state()``,
``startup_rates(h)``, ``G``, ``beta``, ``lam``, ``step_count``, ``solver``
(its ``on_step`` is held during a trial). Optional, looked up with
``getattr``: ``variable_dt``, ``startup_prediction``,
``precursor_transport_rates``, ``enable_order_selection`` /
``select_order`` (automatic order), ``external_error_state`` &c.

Conformance (checked by the test module; Python 3.12):

* :class:`~garnet.sn_stepper.SNTransientStepper` (``"sn"``, Cartesian 2-D and
  triangular), :class:`~garnet.sn2d1d_stepper.SN2D1DTransientStepper`
  (``"sn-2d1d"``) and :class:`~garnet.spn_stepper.SDPNTransientStepper`
  (``"sp1"``..``"sp7"``, ``"sdp1"``..``"sdp3"``), all on
  :class:`~garnet.kinetics_stepper.KineticsStepper`: every protocol
  (:class:`MarchDriver` included).
* :class:`~garnet.diffusion_stepper.DiffusionTransientStepper`
  (``"diffusion"``, fixed or adaptive): :class:`TransientStepper`,
  :class:`CheckpointableStepper`, :class:`CoupledStepper`. NOT
  :class:`ExactTargetStepper`: ``advance(dt)`` has no ``to`` and no
  ``exact_targets`` (a host lands on an event only through the constant-width
  anchoring ``n * dt``), and it returns the new time, not a ``StepInfo``.
* :class:`~garnet.diffusion_stepper.DiffusionDriverStepper` (inside the
  adaptive diffusion stepper): :class:`MarchDriver` and
  :class:`ExactTargetStepper`'s ``advance``; no ``flux`` and no byte
  checkpoints, so not a :class:`TransientStepper` (it is not a host's
  stepper).
* :class:`~garnet.time_march.AdaptiveWindowStepper` (an adaptive transport
  stepper, ``time=TimeControl(adaptive=AdaptiveBDF(...))``): NOT
  :class:`TransientStepper` at runtime: ``flux`` (and ``set_input``,
  ``inputs``, ``fission_rate_density``, ``solver``, ``exact_targets``) are
  forwarded to the inner stepper by ``__getattr__``, which
  ``isinstance`` does not see. Its ``advance(dt)`` has no ``to``, yet
  ``getattr(window, "exact_targets")`` answers the inner stepper's ``True``,
  so :func:`garnet.time_march._takes_targets` says it takes ``to=`` and
  :func:`garnet.time_march.march` would call ``advance(dt, to=...)`` on it
  and fail (a latent mismatch; nothing marches a window stepper that way
  today).
* :class:`garnet.steady_steppers.EigenStepper`, ``ConductionStepper``,
  ``ConductionTransientStepper``: :class:`garnet.rollback.Steppable` only
  (steady or thermal, no ``flux``/``result``/``restart``); not transient
  steppers.

Eigen engines
-------------
:class:`EigenSolver`: what the model layer's ``_eigen_solver`` (diffusion,
SP_N/SDP_N) and the S_N / 2D/1D builders of :mod:`garnet._model_transport`
return: ``solve(tol_k=..., tol_source=..., **kw)`` (``adjoint=`` on the
diffusion and SP_N/SDP_N solvers) returning an :class:`EigenPair`.
:class:`EigenPair`: ``k_eff``, ``flux`` (G arrays, engine layout),
``converged`` -- what the transient steppers read from their t = 0 solve and
from an ``initial_steady``. :class:`EigenReport` adds what the model's
reports read (``outer_iterations``, ``solve_seconds``): the diffusion /
SP_N :class:`garnet.solver.Result` (also ``inner_iterations``, ``device``,
``flux_numpy``) and the S_N :class:`garnet.sn.SNResult` (also ``n_sweeps``)
conform; the 2D/1D stepper's t = 0 ``_SteadyResult`` is an
:class:`EigenPair` whose report fields are forwarded from ``.raw`` (the
model reads ``.raw`` there).

:class:`TransientSolver`: what ``Model.transient`` / ``Model.stepper``
build per method (:class:`garnet.transient.TransientSolver`,
``TransientSPNSolver`` / ``TransientSDPNSolver``, ``TransientSNSolver``,
:class:`garnet.sn2d1d_stepper.TransientSN2D1DSolver`): ``grid``,
``kinetics``, ``problem_at``, ``on_step``, ``xp``, ``solve(t_end, dt, ...)``
returning a :class:`TransientResultLike`.
"""

from __future__ import annotations

import inspect
from typing import Any, Protocol, runtime_checkable

from .rollback import Checkpointable, Steppable

__all__ = [
    "Checkpointable", "Steppable",
    "TransientStepper", "CheckpointableStepper", "ExactTargetStepper", "CoupledStepper",
    "MarchDriver", "OnStep", "takes_exact_target",
    "EigenPair", "EigenReport", "EigenSolver", "TransientSolver", "TransientResultLike",
]


# ---- transient steppers -----------------------------------------------------------
@runtime_checkable
class TransientStepper(Protocol):
    """The core: a transient advanced one step (or one adaptive window) per
    :meth:`advance`, initialized at t = 0."""

    @property
    def time(self) -> float:
        """End of the last accepted step (0.0 after ``initialize``)."""
        ...

    @property
    def power(self) -> float:
        """``P/P0`` after the last accepted step (1.0 at t = 0)."""
        ...

    @property
    def flux(self) -> Any:
        """Current scalar flux per group (backend arrays; read-only)."""
        ...

    def initialize(self, dt: float) -> None:
        """Solve the t = 0 state; build the step operators for width ``dt``."""
        ...

    def advance(self, dt: float) -> Any:
        """One step (adaptive: one window) of width ``dt``, to ``time + dt``
        (anchored: ``n * dt`` exactly at a constant width)."""
        ...

    def restart(self) -> None:
        """The next step leaves a discontinuity: restart the history there."""
        ...

    def result(self) -> Any:
        """The :class:`~garnet.transient.TransientResult` of the march so far."""
        ...


@runtime_checkable
class CheckpointableStepper(TransientStepper, Checkpointable, Protocol):
    """A :class:`TransientStepper` with self-contained, bit-exact checkpoints."""

    def save_state(self) -> Any: ...

    def restore_state(self, snapshot: Any) -> None: ...

    def state_to_bytes(self, snapshot: Any = None) -> bytes: ...

    def state_from_bytes(self, data: bytes) -> Any: ...

    def checkpoint_fingerprint(self) -> dict:
        """What :meth:`state_from_bytes` requires to match."""
        ...


@runtime_checkable
class ExactTargetStepper(TransientStepper, Protocol):
    """A stepper whose step can end exactly at a given time. ``isinstance``
    sees only the members: check the signature with
    :func:`takes_exact_target`."""

    exact_targets: bool

    def advance(self, dt: float, *, to: float | None = None) -> Any:
        """One step of width ``dt`` ending at ``to`` exactly (``time + dt``
        when ``to`` is None)."""
        ...


@runtime_checkable
class CoupledStepper(CheckpointableStepper, Protocol):
    """What a coupling host (preCICE, MOOSE) uses besides the checkpoints."""

    inputs: dict
    solver: Any

    def set_input(self, name: str, values: Any) -> None: ...

    def fission_rate_density(self) -> Any: ...


@runtime_checkable
class MarchDriver(Protocol):
    """The stepper :func:`garnet.time_march.march` and
    :class:`garnet.time_march.AdaptiveMarch` drive."""

    solver: Any
    beta: Any
    lam: Any

    @property
    def G(self) -> int: ...

    @property
    def scheme(self) -> Any: ...

    @property
    def time(self) -> float: ...

    @property
    def step_count(self) -> int: ...

    @property
    def power(self) -> float: ...

    def initialize(self, dt: float) -> None: ...

    def advance(self, dt: float, *, to: float | None = None) -> Any: ...

    def restart(self) -> None: ...

    def error_state(self) -> list: ...

    def startup_rates(self, h: float) -> Any: ...

    def save_state(self) -> Any: ...

    def restore_state(self, snapshot: Any) -> None: ...

    def result(self) -> Any: ...


class OnStep(Protocol):
    """``on_step(t, flux, power)``: after each accepted step only (never at
    t = 0, never for a rejected trial); ``flux`` is a private copy."""

    def __call__(self, t: float, flux: Any, power: float) -> None: ...


def takes_exact_target(stepper) -> bool:
    """Whether ``stepper.advance`` takes ``to`` as a keyword-only argument
    defaulting to None (the signature :class:`ExactTargetStepper` promises;
    ``isinstance`` cannot check it)."""
    try:
        params = inspect.signature(stepper.advance).parameters
    except (AttributeError, TypeError, ValueError):
        return False
    to = params.get("to")
    return (to is not None and to.kind is inspect.Parameter.KEYWORD_ONLY
            and to.default is None)


# ---- eigen engines and transient solvers ------------------------------------------
@runtime_checkable
class EigenPair(Protocol):
    """An eigen solve's result as the steppers read it."""

    k_eff: float
    flux: Any
    converged: bool


@runtime_checkable
class EigenReport(EigenPair, Protocol):
    """An eigen solve's result as the model's reports read it."""

    outer_iterations: int
    solve_seconds: float


@runtime_checkable
class EigenSolver(Protocol):
    """A steady eigen engine, built and not yet solved."""

    def solve(self, *args: Any, **kwargs: Any) -> EigenPair: ...


@runtime_checkable
class TransientResultLike(Protocol):
    """The transient result every method returns (``result()`` of a stepper)."""

    times: Any
    power: Any
    k0: float
    steady: Any
    flux: Any
    precursors: Any
    time_scheme: str
    time_orders: list
    step_widths: list
    step_iterations: list


@runtime_checkable
class TransientSolver(Protocol):
    """A method's transient solver, as the model layer builds it."""

    grid: Any
    kinetics: Any
    problem_at: Any
    on_step: Any
    xp: Any

    def solve(self, t_end: float, dt: Any, *args: Any, **kwargs: Any) -> Any: ...
