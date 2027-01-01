# Coupling with thermal-hydraulic solvers (experimental)

This chapter describes the method behind `garnet.th`: the thermal problem and the
participant contract in brief, the mesh map, the coupled iterations of the
steady state and the transient, the equations of GARNET's own rod-and-channel
solver, the convergence tests and the limits. The interface is experimental; no
existing module depends on it. The full contract, the names and units of every
field and the benchmark criteria are in the [specification](../th_coupling.md);
the [User Manual chapter](../user/th-coupling.md) shows the calls. The
measurements quoted here are those of the records in
`vv/verification/th-coupling/`, named with each number.

## The thermal problem and the participant contract

A `ThermalProblem` describes closed parallel channels in which single-phase water
flows upward, with one representative fuel rod for each channel, in SI units:
the axial faces of the heated length, the number of rods (possibly fractional),
flow area, hydraulic diameter, mass flow and inlet temperature of each channel,
one pressure, the rod's radii, gap conductance, solid laws (constants or
piecewise-linear tables of temperature), the Doppler weight $a$ and the
fraction $f$ of a cell's power released directly in the coolant. The closures are
named: `"dittus-boelter"` for the film and `"if97"` for the water. Axial
conduction in rod and coolant and mixing between channels are not part of the
problem.

A participant is a `garnet.rollback.Steppable` with named inputs and outputs. Its
required input is the power of each TH cell (W); mass flow and inlet temperature
may replace the problem's values. Its required outputs are the Doppler
temperature $T_D=(1-a)T_{\rm centre}+aT_{\rm surface}$, the coolant temperature
at the cell's mean enthalpy, the coolant density, and the outlet enthalpy rise
$\Delta h_c$ of each channel, defined so that $W_c\Delta h_c$ is the heat carried
away. In steady mode `advance(dt)` solves the steady state of the current inputs
and moves a pseudo clock; in transient mode it integrates over `dt` with the
inputs held at their values at the end of the step. A snapshot can be restored
any number of times, the same state and inputs give the same outputs, and a
failed solve raises `ThermalSolveError` and changes nothing. Each participant
states `balance_tolerance`, the relative steady energy balance

```{math}
\left|\sum_c W_c\,\Delta h_c-\sum_{c,k}P_{ck}\right|\le
\varepsilon_{\rm bal}\sum_{c,k}P_{ck},
```

and lists in `limitations` where it departs from the problem. An adapter
implements only a steady solve and one transient step; the base class keeps the
clock, inputs, outputs and checkpoint.

## The mesh map

Neutronics cells $j$ and TH cells $(c,k)$ are related by overlap volumes
$V_{ck,j}$ (cm³). For a Cartesian or extruded neutronics mesh the map is a channel
number for each radial cell and the overlap lengths of the two axial meshes, with
the TH faces moved to the neutronics frame as
$z=z_{\rm offset}+100\,(z_{\rm faces}-z_{\rm faces,0})$. Power goes from the
neutronics power density $q_j$ (W/cm³) to the TH cells as

```{math}
P_{ck}=\sum_j V_{ck,j}\,q_j ,
```

and a field $u$ comes back to a neutronics cell as the overlap-weighted mean
$u_j=\sum_{ck}V_{ck,j}u_{ck}/\sum_{ck}V_{ck,j}$; a cell that overlaps no TH cell
receives the caller's fill value.

What the map conserves is power. The sum of $P$ equals the integral of $q$ over
the mapped parts of the cells for any pair of meshes; `to_channels` checks it at
every call against a relative tolerance of 1e-10, and the power of a cell that
lies only partly in the TH mesh is mapped for that part only, the rest being
reported as unmapped power. The field transfer is a volume average and conserves
nothing by itself. Faces of the two meshes closer than 1e-10 of the mesh height
are taken as the same face, so that meshes meant to match (centimetres against
metres) hand the fields over bit for bit. Measured on six random cases with 15
to 76 % of the power outside every channel: a relative defect of 2.8e-16 in the
total and 2.2e-16 in a single TH cell (`core.md`, section 1).

## Coupled steady state

The coupled steady state is the fixed point $x=G(x)$ of the three TH fields
$x=(T_D,T_{\rm cool},\rho)$ on the TH mesh. One evaluation of $G$ maps $x$ to the
neutronics cells, solves the neutronics problem with the cross sections of those
fields, maps the resulting power density to the TH cells and solves the thermal
steady state with that power. The next iterate is

```{math}
x_{n+1}=\omega\,G(x_n)+(1-\omega)\,x_n
```

with constant relaxation $\omega$ (default 1), or an Anderson step (Walker and
Ni's difference form with restart, `garnet.linalg.AndersonAccelerator`) when
`anderson_depth` exceeds 1. Anderson acts on the three fields stacked into one
vector, each divided by its tolerance, so that kelvins and kg/m³ weigh alike in
its least-squares problem. The iteration stops when, for each field,

```{math}
\max_{c,k}\,\left|G(x)-x\right|\le\tau_{\rm field},
```

with default tolerances 0.01 K (fuel), 0.001 K (coolant) and 0.01 kg/m³. The test
is on the residual, not on the last step: under relaxation the step is $\omega$
times the residual. The result is the evaluated state: $k$, flux and power belong
to the $x$ they were computed with, and $G(x)$ lies within the tolerances of it.
Starting fields are those given, else the participant's present fields, else its
response to zero power. An iteration that does not converge in `max_iterations`
is returned flagged, not raised.

The rate of the plain iteration is the spectral radius of the Jacobian of $G$.
On the four-assembly diffusion problem of `test_th_driver.py` it was 0.32508 (a
complex pair), against a measured 0.32400 over two periods; under relaxation the
rate is $1-\omega$ where that dominates (`core.md`, section 5). With mock solvers
of known spectrum, Anderson of depth 6 reached the same fixed point in 18
iterations against 356 (`core.md`, section 2).

The tolerances must stay above what the two solvers resolve with their own
stopping tests. On the four-assembly problem, with the eigenvalue stepper at
`tol_k = 1e-10` and `tol_source = 1e-9`, the fuel residual followed the coupling
rate down to about 5e-7 K and then fell at the rate of the warm-started
eigenvalue solve (`core.md`, section 5); the default fuel tolerance lies four
orders above that floor.

### Critical boron search

For a critical state the neutronics side is a stepper that adjusts the boron
concentration $B$ inside every evaluation of $G$: each `advance` repeats the
eigenvalue solve, warm-started from the previous flux, and moves $B$ by the
secant rule,

```{math}
B_{m+1}=\max\left(0,\;B_m+\operatorname{clip}\left(\frac{1-k_m}{s},\,
-400,\,400\right)\right),
```

with $s$ the slope of the last two solves (the first slope of a search is the one
the previous search ended with, the very first $-10^{-4}$ ppm$^{-1}$), until
$|k-1|\le 10^{-7}$, in at most 12 solves (`CriticalBoronStepper` in
`garnet/benchmarks/neacrp.py`). The boron is part of the stepper's state, not of
$x$: the host tests the TH fields only, $k$ is 1 by construction, and the boron of
each iteration reaches the history through the host's `monitor`. A converged
steady state therefore satisfies both the field tolerances and the eigenvalue
target; the boron's own change between the last iterations is not tested.

## Coupled transient

The transient marches in windows of width $w$ on the neutronics clock. Each
solver runs behind its own `RollbackController`, so a window can be repeated
from its start.

- **Explicit windows.** The neutronics advances over the window with the TH
  fields of the window start; then the participant advances over the same window
  with the window's power. One pass, no rollback. The feedback lags by one window,
  an error of first order in $w$.
- **Implicit windows.** The window is repeated, both solvers rolled back to its
  start before every repetition, with the neutronics given the latest estimate
  of the TH fields at the window end, until those fields stop changing: the same
  residual test, relaxation and Anderson step as in the steady state (Anderson's
  history restarts in each window). The first pass is the explicit one. A window
  that does not converge in `max_iterations` passes (default 30) is accepted as
  it is and flagged.

The power the thermal step receives is the mapped power at the window end
(`power="end"`, the default; the participant holds its inputs over a step, as its
contract says) or the mean of the mapped powers at start and end
(`power="mean"`), which deposits the energy of a fast power change at second order
in $w$ instead of first. If a solver raises inside a window, both are rolled back
to its start and the exception is raised again.

Starting a transient takes three steps in this order: hand the steady TH fields
to the transient neutronics stepper (`apply_feedback`, the mapping step the hosts
use themselves), initialise the stepper, and call
`thermal.start_transient(time=...)` with the neutronics start time.

The first-order gap between the schemes was measured three ways: with mock
solvers over 10 to 160 windows, amplitude-gap ratios 2.039, 2.034, 2.026, 2.016
(`core.md`, section 2); with GARNET's transient diffusion solver and the Rattle
participant, power-gap ratios 1.941 and 1.982 (`core.md`, section 5); and on
NEACRP case A2 to 0.5 s (criterion TP3-3), ratios 2.011 and 2.003
(`neacrp-coupled.md`).

## GARNET's rod-and-channel solver

The `internal` adapter solves the thermal problem with `garnet.th.channel`, an
independent implementation of the discrete equations of the Rattle thermal
engine's specification (sections 3 to 6, without mixing).

### Coolant

The unknowns are the enthalpies $h_k$ at the cell faces of each channel, with the
mass flow $W$ the same at every height. In a steady state the face enthalpies are
running sums of the cell powers,

```{math}
h_{k+1}=h_k+\frac{P_k}{W},
```

so the energy balance holds to rounding; no iteration is needed. The cell's bulk
temperature, density, viscosity, conductivity and Prandtl number are taken at
$h_c=h_k+\omega(h_{k+1}-h_k)$, with $\omega=1/2$ by default (second order in the
cell height in a steady state). The film coefficient is Dittus-Boelter on the
cladding outer surface,

```{math}
h_{\rm film}=0.023\,\mathrm{Re}^{0.8}\mathrm{Pr}^{0.4}\,\frac{k}{D_h},
\qquad \mathrm{Re}=\frac{W D_h}{A\,\mu},
```

with the bulk properties of the cell.

### Rod

Radial conduction in pellet, gap and cladding is written in the
conductivity-integral (Kirchhoff) variable $\theta=\int k\,dT$, in which steady
conduction is linear whatever $k(T)$ is. With $q'=(1-f)P_k/(n_{\rm rods}\Delta z_k)$
the linear power released in the pellet, uniformly over its cross-section, the
steady rod of a cell is marched from the coolant inward:

```{math}
T_{\rm co}-T_{\rm cool}=\frac{q'}{2\pi r_{\rm co}h_{\rm film}},\qquad
\int_{T_{\rm co}}^{T_{\rm ci}}k_{\rm clad}\,dT=\frac{q'\ln(r_{\rm co}/r_{\rm ci})}{2\pi},
```

```{math}
T_{\rm surface}-T_{\rm ci}=\frac{q'}{2\pi r_f h_{\rm gap}},\qquad
\int_{T_{\rm surface}}^{T_{\rm centre}}k_{\rm fuel}\,dT=\frac{q'}{4\pi}.
```

The gap conductance acts on the pellet surface. Fuel nodes sit at $n_f+1$ equally
spaced radii with face conductance $2\pi r/\Delta r$, cladding nodes at $n_c+1$
radii with the logarithmic conductance $2\pi/\ln(r_{j+1}/r_j)$. With a uniform
source the nodal $\theta$ values are exact for any number of rings. A material
law that is a piecewise-linear table has a piecewise-quadratic integral, which is
inverted in closed form, so $T(\theta)$ and $\theta(T)$ are exact for the law as
the problem defines it. The average fuel temperature is the trapezoidal rule in
$r^2$ over the nodes: exact for a constant conductivity, second order in the ring
width otherwise.

### Transient step

In time the rod obeys $\rho c\,\partial T/\partial t=r^{-1}\partial_r(rk\,
\partial_rT)+q'''$ (no source in the cladding) and the coolant stores energy in
each cell. The step is implicit Euler in the increments of the state, with the
coefficients of the old state (conductivities, heat capacities, film coefficient
with the new mass flow) and with $T(\theta)$ and $T(h)$ linearised about it: one
Newton linearisation per step. A steady state is therefore a fixed point of the
step, the residual a step leaves in the implicit Euler equations is of second
order in the increments, and the scheme is first order in the time step. The
coolant of a cell stores $M\,(h_s'-h_s)$ with
$h_s=h_k+\omega_t(h_{k+1}-h_k)$ and the density at $h_s$; the default
$\omega_t=1$ makes the storage upwind (no overshoot at any time step, first order
in the cell height in a transient). Thermal expansion of the coolant during a
step is neglected, so the energy the scheme conserves, to first order in the time
step, is the stored energy with the coolant's $U(h)=\int\rho\,dh$. Each cell gives
one tridiagonal system in the increments of the fuel nodes, the cladding nodes
and the upper face enthalpy; the elimination is carried in a form whose pivots
are sums of positive terms.

### Water and solid properties

Water properties are evaluated as functions in `garnet.th.water`: IAPWS-IF97
region 1 and the saturation line (region 4), the IAPWS 2008 viscosity without its
critical enhancement, and the 2011 thermal conductivity with the critical
enhancement in its industrial form. $T(p,h)$ is the IF97 backward equation
followed by two Newton steps. The coefficients and check values were typed from
memory of the releases; they reproduce the check values as typed and agree with
the `iapws` package on the states compared, but they have not been compared with
the IAPWS documents themselves (`internal.md`, section 1). Solid laws are
constants or `Table`s of temperature, piecewise linear and held constant outside
their range.

A face enthalpy at or above the end of the liquid range (saturation; 623.15 K
above 16.529 MPa), or below 273.15 K, raises `ThermalSolveError` naming the
channel and the cell. A cladding surface above saturation keeps the single-phase
film (there is no subcooled-boiling model); such cells are counted in the
diagnostics.

The solver's evidence (energy balance 2.2e-16, closed forms to 1.5e-14, second
order in the cell height, first order in time, the slowest radial mode against
the Bessel eigenvalue, the speed of a temperature front, comparison with the
Rattle engine) is in `vv/verification/th-coupling/internal.md`.

## Convergence measures and tolerances

- Steady coupling (`coupled_steady`): $\max\lvert G(x)-x\rvert$ of each field
  against 0.01 K (fuel temperature), 0.001 K (coolant temperature) and
  0.01 kg/m³ (density).
- Implicit window (`coupled_transient`): the same test at the window end, at most
  30 passes.
- Critical boron (`CriticalBoronStepper`): $\lvert k-1\rvert\le 10^{-7}$, at most
  12 eigenvalue solves.
- NEACRP eigenvalue solves (`garnet/benchmarks/neacrp.py`): `tol_k = 1e-8` and
  `tol_source = 1e-6`; `1e-10` and `1e-8` for the initial state of a transient.
- Energy balance of a participant (`balance_tolerance`): `internal` 1e-12,
  `rattle` 1e-13, `moose_thm` 2e-8, `genfoam` 1e-10, relative.
- Mesh map (`ChannelMap.to_channels`): relative power defect 1e-10.

The explicit scheme has no iteration; its result records the change of the fields
over each window as its residual.

## Limits

- The thermal problem is single-phase water in closed channels with one
  representative rod each; no boiling, no mixing, no axial conduction. Each
  adapter states its own departures in `limitations`; the specification's
  section 1 compares them. The interface makes the call, the units, the meshes,
  the output definitions and the handling of state the same for all four
  adapters; it does not make their models the same.
- The transient hosts have been run with one neutronics step per window on the
  NEACRP problems; sub-steps inside a window were run with mock solvers only, and
  adaptive steps inside a window were not run (`core.md`, section 6).
- CPU and NumPy only. The participants behind `PreciceAdapter` or
  `MooseExternalApp` have not been run.
- On the NEACRP benchmark three criteria failed and stay failed: TP3-8 for A2 and
  B2 on r = 4 and TP2-3 for B2 (`neacrp-coupled.md`). For TP3-8 the record
  separates what was measured from what was inferred (its section 5). Measured:
  the steady centre temperature follows the radial mesh of the neutronics.
  Inferred: the mesh accounts for 16.4 to 23.4 K of the 26.6 K (A2) and for 15.2
  to 22.1 K of the 27.8 K (B2); the criterion TP3-8b, written from that inference
  before the run on r = 8, was met. What would account for the rest depends on
  which rod the reference reports, which was not determined.
