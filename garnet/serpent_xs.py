"""Fixed-state Serpent ``*_res.m`` group constants, parsed without execution.

The diffusion adapter uses reduced absorption and scattering *production* to
preserve (n,xn) neutron multiplication. Physical absorption/collision scattering
remain available separately in the record. This is an infinite-spectrum reader,
not a B1, depletion, interpolation or transport-correction implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

import numpy as np

from .materials import Material
# Preserve historical private names for callers that used the scalar parser.
from ._serpent_literals import _ASSIGNMENT, _COUNTER, _NUMBER, _literal, _statements


_VECTOR_FIELDS = {
    "INF_TOT", "INF_ABS", "INF_RABSXS", "INF_NSF", "INF_CHIT", "INF_FLX",
    "CMM_DIFFCOEF", "INF_DIFFCOEF", "TRC_DIFFCOEF", "INF_FISS", "INF_KAPPA",
    # per-group out-scattering sums Serpent prints next to the matrices: the
    # row sums of INF_S0 / INF_SP0, which fixes the matrices' orientation
    "INF_SCATT0", "INF_SCATTP0",
}
_MATRIX_FIELDS = {"INF_S0", "INF_SP0"}
_MAX_MOMENT_ORDER = 7
_REFERENCE_FIELDS = {"IMP_KEFF", "INF_KINF", "ANA_KEFF", "TOT_LEAKRATE"}
_ADF_VOLUME_FIELDS = {"DF_HET_VOL_FLUX", "DF_HOM_VOL_FLUX"}
_ADF_SURFACE_FIELDS = {
    "DF_HET_SURF_FLUX", "DF_HOM_SURF_FLUX", "DF_SURF_DF",
    "DF_SURF_NET_CURR", "DF_SURF_IN_CURR", "DF_SURF_OUT_CURR",
}
_STATISTICAL_FIELDS = (_VECTOR_FIELDS | _MATRIX_FIELDS | _REFERENCE_FIELDS
                       | _ADF_VOLUME_FIELDS | _ADF_SURFACE_FIELDS)
_ADF_GEOMETRY_FIELDS = {"DF_N_SURF", "DF_VOLUME", "DF_SURF_AREA"}
_REQUIRED = {
    "VERSION", "GC_UNIVERSE_NAME", "MACRO_NG", "MACRO_E", "INF_TOT",
    "INF_ABS", "INF_RABSXS", "INF_NSF", "INF_FLX",
    "INF_S0", "INF_SP0",
}
# depletion state of a record (a depletion _res.m repeats each universe per step)
_BURNUP_FIELDS = {"BURN_STEP", "BURNUP", "BURN_DAYS"}
_KNOWN = (_REQUIRED | _STATISTICAL_FIELDS | _ADF_GEOMETRY_FIELDS | _BURNUP_FIELDS
          | {"MICRO_NG", "MICRO_E"})
_DIFFUSION_KEYS = {"cmm": "CMM_DIFFCOEF", "inf": "INF_DIFFCOEF", "trc": "TRC_DIFFCOEF"}
# kappa_fission units: INF_KAPPA is printed in MeV
_ENERGY_UNITS = {"MeV": 1.0, "J": 1.602176634e-13}
# the cross-section fields a diffusion Material is built from or checked with
# (the diffusion coefficients apart: only the selected one is used)
_XS_FIELDS = (_VECTOR_FIELDS | _MATRIX_FIELDS) - set(_DIFFUSION_KEYS.values())


def _microgroup_bounds(fields):
    """Return immutable boundaries, or None when both optional fields are absent.

    Lists/tuples are accepted as well as parser arrays. The micro-grid need
    not share the macro-grid's outer boundaries.
    """
    present = ('MICRO_NG' in fields, 'MICRO_E' in fields)
    if not any(present):
        return None
    if not all(present):
        raise ValueError('MICRO_NG/MICRO_E must both be present or both absent')
    ng = np.asarray(fields['MICRO_NG'])
    if (ng.dtype.kind not in 'iuf' or ng.shape != (1,)
            or not np.isfinite(ng[0]) or ng[0] < 1 or ng[0] != int(ng[0])):
        raise ValueError('MICRO_NG must contain one finite positive integer')
    bounds = np.asarray(fields['MICRO_E'])
    if (bounds.dtype.kind not in 'iuf' or bounds.shape != (int(ng[0]) + 1,)
            or not np.all(np.isfinite(bounds)) or np.any(bounds < 0)
            or not np.all(np.diff(bounds.astype(float)) < 0)):
        raise ValueError('MICRO_E must contain G+1 finite nonnegative strictly descending boundaries in MeV')
    return tuple(float(value) for value in bounds)


@dataclass(frozen=True)
class SerpentEstimate:
    """Means and printed relative errors; no covariance is inferred.

    A printed zero error is preserved and does not establish exactness.
    """

    mean: np.ndarray
    relative_error: np.ndarray

    @property
    def absolute_error(self):
        return np.abs(self.mean) * self.relative_error


@dataclass
class SerpentXSRecord:
    source: Path
    source_sha256: str
    record_index: int
    fields: dict

    def _error(self, field, message):
        return ValueError(f"{self.source.name}: record {self.record_index}, {field}: {message}")

    @property
    def version(self):
        return self.fields["VERSION"]

    @property
    def universe(self):
        return self.fields["GC_UNIVERSE_NAME"]

    @property
    def n_groups(self):
        return int(self.fields["MACRO_NG"][0])

    def _scalar(self, key):
        value = self.fields.get(key)
        return None if value is None else float(np.asarray(value).reshape(-1)[0])

    @property
    def burn_step(self):
        """Depletion step (``BURN_STEP``), or None when the file has none."""
        step = self._scalar("BURN_STEP")
        return None if step is None else int(step)

    @property
    def burnup(self):
        """Burnup in MWd/kgU (``BURNUP``, first entry), or None."""
        return self._scalar("BURNUP")

    @property
    def burn_days(self):
        """Irradiation time in days (``BURN_DAYS``, first entry), or None."""
        return self._scalar("BURN_DAYS")

    @property
    def energy_bounds_mev(self):
        return self.fields["MACRO_E"].copy()

    @property
    def micro_energy_bounds_mev(self):
        """Optional printed micro-group boundaries, separate from macro groups."""
        bounds = _microgroup_bounds(self.fields)
        return None if bounds is None else np.array(bounds)

    @property
    def n_micro_groups(self):
        """Optional micro-group count; None denotes unknown structure."""
        bounds = _microgroup_bounds(self.fields)
        return None if bounds is None else len(bounds) - 1

    @property
    def adf_surface(self):
        """Serpent's ADF surface name (``DF_SURFACE``), or None. With six
        faces the record does not say whether the surface is a hexagonal
        prism's sides or a cuboid's x-/x+/y-/y+/z-/z+: Serpent prints no
        surface type. The face order is Serpent's own; map it yourself."""
        value = self.fields.get("DF_SURFACE")
        return value if isinstance(value, str) else None

    @property
    def adf_symmetry(self):
        """Serpent's ADF symmetry option (``DF_SYM``), or None."""
        value = self.fields.get("DF_SYM")
        return None if value is None else int(np.asarray(value).reshape(-1)[0])

    @property
    def n_surfaces(self):
        """Number of ADF faces, preserving Serpent's native face order."""
        if "DF_N_SURF" not in self.fields:
            raise self._error("DF_N_SURF", "missing field for ADF surface data")
        return int(self.fields["DF_N_SURF"][0])

    def estimate(self, field):
        """Decode a recognized paired statistical field, preserving raw values.

        Only the recognized cross-section, reference and ADF fields decode
        here. Other Serpent output -- kinetics (``INF_INVV``, ``INF_CHID``,
        ``BETA_EFF``/``LAMBDA``), higher scattering moments (``INF_SP1``...),
        pin powers (``PPW_*``) -- stays in ``record.fields`` as printed:
        interleaved mean / relative-error pairs (``raw[::2]``, ``raw[1::2]``)."""
        if field not in _STATISTICAL_FIELDS:
            raise self._error(field, "not a recognized mean/error field")
        if field not in self.fields:
            raise self._error(field, "missing field")
        raw = self.fields[field]
        if not isinstance(raw, np.ndarray) or raw.size % 2:
            raise self._error(field, "expected interleaved mean/relative-error pairs")
        return SerpentEstimate(raw[::2].copy(), raw[1::2].copy())

    def adf_estimate(self, field):
        """Decode native ADF means/errors without rescaling or reordering.

        Surface estimates have shape (n_surfaces, G), face-major with group
        innermost; volume estimates have shape (G,). This supports both four
        and six faces. Six faces are ambiguous: a hexagonal prism's six sides
        or a cuboid's x-/x+/y-/y+/z-/z+, and Serpent prints no surface type
        (:attr:`adf_surface` and :attr:`adf_symmetry` keep what it prints).
        The faces are in Serpent's native order, NOT garnet.adf's
        x-, x+, y-, y+, z-, z+: map them before expand_region_side_factors. Heterogeneous surface fluxes are surface-average
        densities; partial and net currents are surface-integrated. Serpent
        2.2.2 net current is inward minus outward, so negative values are valid.
        DF_SURF_DF is the heterogeneous/homogeneous surface-flux ratio.
        Printed zero relative errors do not imply exact values.
        """
        if field not in _ADF_VOLUME_FIELDS | _ADF_SURFACE_FIELDS:
            raise self._error(field, "not a recognized ADF mean/error field")
        self._check_geometry()
        self._check_values({field})
        est = self.estimate(field)
        shape = ((self.n_surfaces, self.n_groups) if field in _ADF_SURFACE_FIELDS
                 else (self.n_groups,))
        if est.mean.size != int(np.prod(shape)):
            raise self._error(field, f"expected {int(np.prod(shape))} mean/error pairs")
        return SerpentEstimate(est.mean.reshape(shape), est.relative_error.reshape(shape))

    def _validate_layout(self):
        """Read time: what the record cannot be parsed without -- required
        fields, types, group and surface counts, field lengths. Values are
        checked when the record is used (:meth:`_check_values`), so one
        universe with, e.g., a negative CMM_DIFFCOEF (common for reflector or
        small universes) does not make the other records of the file
        unreadable."""
        for key in sorted(_REQUIRED):
            if key not in self.fields:
                raise self._error(key, "missing required field")
        for key in ("VERSION", "GC_UNIVERSE_NAME"):
            if not isinstance(self.fields[key], str) or not self.fields[key]:
                raise self._error(key, "expected a nonempty string")
        ng = self.fields["MACRO_NG"]
        if (not isinstance(ng, np.ndarray) or ng.size != 1
                or not np.isfinite(ng[0]) or ng[0] < 1 or ng[0] != int(ng[0])):
            raise self._error("MACRO_NG", "expected a positive integer")
        edges = self.fields["MACRO_E"]
        if (not isinstance(edges, np.ndarray) or edges.size != self.n_groups + 1
                or not np.all(np.isfinite(edges)) or np.any(edges < 0)
                or not np.all(np.diff(edges) < 0)):
            raise self._error("MACRO_E", "expected G+1 finite nonnegative descending boundaries in MeV")
        try:
            _microgroup_bounds(self.fields)
        except ValueError as exc:
            raise self._error("MICRO_NG/MICRO_E", str(exc)) from exc
        if "DF_N_SURF" in self.fields:
            ns = self.fields["DF_N_SURF"]
            if (not isinstance(ns, np.ndarray) or ns.size != 1
                    or not np.isfinite(ns[0]) or ns[0] < 1 or ns[0] != int(ns[0])):
                raise self._error("DF_N_SURF", "expected a positive integer")
        for key in {"DF_VOLUME", "DF_SURF_AREA"} & self.fields.keys():
            values = self.fields[key]
            expected = 1 if key == "DF_VOLUME" else self.n_surfaces
            if not isinstance(values, np.ndarray) or values.size != expected:
                raise self._error(key, f"expected {expected} values")
        if "BURN_STEP" in self.fields:
            step = np.asarray(self.fields["BURN_STEP"]).reshape(-1)
            if step.size < 1 or not np.isfinite(step[0]) or step[0] < 0 or step[0] != int(step[0]):
                raise self._error("BURN_STEP", "expected a nonnegative integer")
        for key in _STATISTICAL_FIELDS & self.fields.keys():
            est = self.estimate(key)
            expected = (self.n_groups ** 2 if key in _MATRIX_FIELDS else
                        self.n_surfaces * self.n_groups if key in _ADF_SURFACE_FIELDS else
                        self.n_groups if key in _VECTOR_FIELDS | _ADF_VOLUME_FIELDS else
                        3 if key == "ANA_KEFF" else 1)
            if est.mean.size != expected:
                raise self._error(key, f"expected {expected} mean/error pairs")

    def _check_values(self, keys):
        """Use time: finite means and relative errors, and the signs, of the
        fields a result is built from."""
        for key in sorted(set(keys) & self.fields.keys()):
            est = self.estimate(key)
            # Reduced absorption subtracts scattering multiplication and may be
            # signed (Material accepts it while the removal stays positive,
            # garnet.materials.net_absorption); so may the net current.
            if (not np.all(np.isfinite(est.mean))
                    or (key not in {"DF_SURF_NET_CURR", "INF_RABSXS"} and np.any(est.mean < 0))
                    or not np.all(np.isfinite(est.relative_error))
                    or np.any(est.relative_error < 0)):
                raise self._error(key, "means must be finite (nonnegative except net current and reduced absorption); "
                                  "relative errors must be finite and nonnegative")
            if key in {"CMM_DIFFCOEF", "INF_DIFFCOEF", "TRC_DIFFCOEF", "INF_TOT"} and np.any(est.mean <= 0):
                raise self._error(key, "values must be strictly positive")

    def _check_geometry(self):
        """Use time, ADF data: the cell volume and face areas."""
        for key in {"DF_VOLUME", "DF_SURF_AREA"} & self.fields.keys():
            values = self.fields[key]
            if not np.all(np.isfinite(values)) or np.any(values <= 0):
                raise self._error(key, "expected finite strictly positive values")

    def _check_scattering_orientation(self):
        """INF_S0 / INF_SP0 are read row-major as [from, to] (1->1, 1->2, ...).
        Serpent also prints the per-group out-scattering sums INF_SCATT0 /
        INF_SCATTP0; when present they must equal the ROW sums, so a file
        whose matrices are laid out the other way is refused instead of
        silently transposed. Tolerance: the printed precision (relative 1e-4
        of the largest sum) or five printed relative errors."""
        g = self.n_groups
        for matrix, sums in (("INF_S0", "INF_SCATT0"), ("INF_SP0", "INF_SCATTP0")):
            if sums not in self.fields:
                continue
            rows = self.estimate(matrix).mean.reshape(g, g).sum(axis=1)
            printed = self.estimate(sums)
            tolerance = np.maximum(1e-4 * np.max(np.abs(printed.mean)),
                                   5.0 * printed.absolute_error)
            if np.any(np.abs(rows - printed.mean) > tolerance):
                raise self._error(f"{matrix}/{sums}", "the matrix row sums differ from the printed "
                                  "out-scattering sums: the [from, to] layout does not hold for "
                                  "this file")

    def _validate(self, diffusion="cmm"):
        """Before building a Material: the layout, the values of the
        cross-section fields and of the selected diffusion coefficient, the
        spectrum, the power fields and the scattering orientation."""
        self._validate_layout()
        self._check_values(_XS_FIELDS | {_DIFFUSION_KEYS[diffusion]})
        fissile = np.any(self.estimate("INF_NSF").mean > 0)
        if "INF_CHIT" not in self.fields:
            if fissile:
                raise self._error("INF_CHIT", "missing required field for fissile material")
        else:
            chi = self.estimate("INF_CHIT").mean
            if not (not fissile and np.all(chi == 0)) and abs(float(chi.sum()) - 1.) > 1e-5:
                raise self._error("INF_CHIT", "spectrum must sum to one within 1e-5")
        if ("INF_FISS" in self.fields) != ("INF_KAPPA" in self.fields):
            raise self._error("INF_FISS/INF_KAPPA", "power fields must both be present or both absent")
        if self.estimate("INF_FLX").mean.sum() <= 0:
            raise self._error("INF_FLX", "flux must have a positive sum")
        self._check_scattering_orientation()

    def to_diffusion_material(self, diffusion="cmm", energy_unit="MeV"):
        """Map INF production balance, with reduced (not physical) absorption.

        Reduced absorption can be signed when scattering produces extra
        neutrons (Be, D2O): it becomes a negative ``sigma_a``, which
        ``Material`` accepts while the removal stays positive -- the
        reduced-absorption form of :func:`garnet.materials.net_absorption`.
        Values are checked here, for this record and the fields used (the
        selected diffusion coefficient only). Native moment loss uses total minus
        production scattering without this adapter.

        DIFFUSION ONLY. The Material carries ``total=INF_TOT`` (the true total)
        with P0 scattering only and no transport correction: given to an
        SP_N or S_N solver it would run uncorrected isotropic transport. It is
        validated for diffusion eigenpairs only; its name says "diffusion
        only". Do not interpret ``Material.sigma_a`` as a physical absorption
        tally, or assume these data validated for thermal feedback.
        CMM is the default; ``diffusion='inf'`` explicitly opts into Serpent's
        out-scattering diffusion approximation. ``diffusion='trc'`` selects native
        TRC_DIFFCOEF and requires documented correction data/provenance.
        No selection falls back or establishes physical applicability by itself.
        Paired INF_FISS and INF_KAPPA supply kappa_fission for normalized
        power shapes, in MeV/cm (``energy_unit="MeV"``, the default) or J/cm
        (``energy_unit="J"``, as garnet.femffusion builds it: use the same
        unit for every material of a model, or the power shape tilts); raw
        estimates and errors remain unchanged.
        Nonfissile regions with absent/zero chi use a benign first-group
        spectrum, which contributes no fission source.
        """
        keys = _DIFFUSION_KEYS
        if diffusion not in keys:
            raise self._error("diffusion", "use 'cmm', 'inf' or 'trc'")
        if energy_unit not in _ENERGY_UNITS:
            raise self._error("energy_unit", f"use one of {sorted(_ENERGY_UNITS)}")
        self._validate(diffusion)
        if keys[diffusion] not in self.fields:
            raise self._error(keys[diffusion], "missing field (no fallback to another diffusion coefficient)")
        reduced = self.estimate("INF_RABSXS").mean
        chi = (self.estimate("INF_CHIT").mean if "INF_CHIT" in self.fields
               else np.zeros(self.n_groups))
        if chi.sum() == 0:
            chi[0] = 1.
        else:
            chi /= chi.sum()
        kappa_fission = (self.estimate("INF_FISS").mean * self.estimate("INF_KAPPA").mean
                         * _ENERGY_UNITS[energy_unit]
                         if "INF_FISS" in self.fields else None)
        try:
            return self._material(keys[diffusion], reduced, chi, kappa_fission)
        except ValueError as exc:
            raise self._error("Material", str(exc)) from exc

    def _material(self, diffusion_key, reduced, chi, kappa_fission):
        return Material(
            diffusion=self.estimate(diffusion_key).mean,
            sigma_a=reduced,
            nu_sigma_f=self.estimate("INF_NSF").mean,
            sigma_s=self.estimate("INF_SP0").mean.reshape(self.n_groups, self.n_groups),
            chi=chi, total=self.estimate("INF_TOT").mean,
            kappa_fission=kappa_fission,
            name=f"Serpent universe {self.universe} (diffusion only: reduced absorption, "
                 "production scattering, P0)")

    def balance_diagnostics(self):
        """Report closure without fitting data or assigning a covariance model."""
        self._check_values({"INF_TOT", "INF_ABS", "INF_RABSXS", "INF_S0", "INF_SP0"})
        g = self.n_groups
        total = self.estimate("INF_TOT").mean
        absorb = self.estimate("INF_ABS").mean
        reduced = self.estimate("INF_RABSXS").mean
        s = self.estimate("INF_S0").mean.reshape(g, g)
        sp = self.estimate("INF_SP0").mean.reshape(g, g)
        residuals = {
            "collision_total_minus_absorption_scatter_out": total - absorb - s.sum(axis=1),
            "production_total_minus_reduced_absorption_production_out": total - reduced - sp.sum(axis=1),
            "reduction_minus_scattering_multiplication": absorb - reduced - (sp - s).sum(axis=1),
        }
        return {
            name: {"per_group_cm_inv": values.tolist(), "max_abs_cm_inv": float(np.max(np.abs(values)))}
            for name, values in residuals.items()
        }


def read_serpent_results(path, *, moment_orders=None):
    """Read generated result blocks as literals; never execute their control code.

    Record indices are zero-based file order, independent of MATLAB's ``idx``.
    Unsupported expressions in relevant fields and duplicate assignments fail.
    Unrelated output fields are retained when literal and otherwise ignored.
    ``moment_orders`` explicitly enables higher signed moment validation; use
    ``read_serpent_moment_results`` for the documented opt-in API.
    """
    orders = _moment_orders(moment_orders) if moment_orders is not None else None
    moment_fields = (
        {f"INF_{kind}{order}"
         for order in range(1, _MAX_MOMENT_ORDER + 1) for kind in ("S", "SP")}
        if orders is not None else set()
    )
    known = _KNOWN | moment_fields
    path = Path(path)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    records, fields, ignored = [], {}, set()

    def finish():
        if fields:
            record = (SerpentXSRecord(path, digest, len(records), fields.copy()) if orders is None
                      else SerpentMomentRecord(path, digest, len(records), fields.copy(), orders))
            record._validate_layout()      # values: when the record is used
            records.append(record)
            fields.clear()
            ignored.clear()

    try:
        for statement in _statements(raw.decode("utf-8")):
            if _COUNTER.fullmatch(statement):
                finish()
                continue
            match = _ASSIGNMENT.fullmatch(statement)
            if not match:
                # Unsupported indexing/assignment syntax must not hide a
                # relevant field (including after a malicious prefix).
                if re.match(r"^(?:" + "|".join(sorted(known)) + r")\b", statement):
                    raise ValueError(f"record {len(records)}: unsupported field assignment: {statement.split('=')[0].strip()}")
                continue
            key, spec, count, rhs = match.groups()
            if orders is not None and re.fullmatch(r"INF_SP?\d+", key) and key not in _MATRIX_FIELDS | moment_fields:
                raise ValueError(f"record {len(records)}, {key}: unsupported moment order")
            try:
                value = _literal(rhs)
            except ValueError as exc:
                if key in known:
                    raise ValueError(f"record {len(records)}, {key}: {exc}") from exc
                continue
            duplicate = key in fields
            mismatch = (isinstance(value, np.ndarray)
                        and value.size != (int(count) if count else 1))
            if key not in known and (duplicate or mismatch or key in ignored):
                # an unrecognized field is kept only when it reads cleanly;
                # otherwise it is ignored, not an error (2026-12-11)
                fields.pop(key, None)
                ignored.add(key)
                continue
            if duplicate:
                raise ValueError(f"record {len(records)}, {key}: duplicate assignment")
            if mismatch:
                raise ValueError(f"record {len(records)}, {key}: declared length differs from numeric data")
            fields[key] = value
        finish()
    except ValueError as exc:
        if str(exc).startswith(f"{path.name}:"):        # a record error names the file
            raise
        raise ValueError(f"{path.name}: {exc}") from exc
    if not records:
        raise ValueError(f"{path.name}: no Serpent XS records found")
    return records


def _select_record(records, path, *, universe, record_index, burn_step=None):
    """Select exactly one record by universe, zero-based record index and/or
    depletion step: the same contract for scalar and moment records."""
    selected = [record for record in records
                if (universe is None or record.universe == str(universe))
                and (record_index is None or record.record_index == record_index)
                and (burn_step is None or record.burn_step == burn_step)]
    if len(selected) != 1:
        depletion = any(record.burn_step is not None for record in records)
        available = [(record.record_index, record.universe)
                     + ((record.burn_step,) if depletion else ()) for record in records]
        raise ValueError(f"{Path(path).name}: selection matched {len(selected)} records; "
                         f"choose universe/record_index{'/burn_step' if depletion else ''}; "
                         f"available {available}"
                         + (" as (record_index, universe, burn_step)" if depletion else ""))
    return selected[0]


def read_serpent_xs(path, *, universe=None, record_index=None, burn_step=None):
    """Select exactly one universe/record; ambiguous selections are errors.
    ``burn_step`` selects a depletion step (``BURN_STEP``): a depletion
    ``_res.m`` repeats every universe once per step."""
    return _select_record(read_serpent_results(path), path, universe=universe,
                          record_index=record_index, burn_step=burn_step)


def _moment_orders(orders):
    orders = tuple(orders)
    if (not orders or any(type(order) is not int for order in orders)
            or orders != tuple(range(max(orders) + 1))
            or max(orders) > _MAX_MOMENT_ORDER):
        raise ValueError(f"moment orders must be consecutive integers 0..L, L <= {_MAX_MOMENT_ORDER}")
    return orders


@dataclass(frozen=True)
class NativeMomentEstimate:
    """Finite signed native means/reported pairs; error sign meaning unresolved.

    No absolute error, valid SE or covariance interpretation is supplied.
    """
    mean: np.ndarray
    reported_error: np.ndarray


@dataclass
class SerpentMomentRecord(SerpentXSRecord):
    required_orders: tuple = (0, 1, 2, 3)

    def moment_estimate(self, kind, order):
        if kind not in ("S", "SP") or type(order) is not int or not 0 <= order <= _MAX_MOMENT_ORDER:
            raise self._error("moment", f"use S/SP and integer order 0..{_MAX_MOMENT_ORDER}")
        key = f"INF_{kind}{order}"
        if key not in self.fields:
            raise self._error(key, "missing required moment")
        raw = self.fields[key]
        if (not isinstance(raw, np.ndarray) or raw.size != 2 * self.n_groups ** 2
                or not np.all(np.isfinite(raw))):
            raise self._error(key, "expected G² finite signed mean/reported-error pairs")
        return NativeMomentEstimate(raw[::2].reshape(self.n_groups, self.n_groups).copy(),
                                    raw[1::2].reshape(self.n_groups, self.n_groups).copy())

    def _validate_layout(self):
        """Read time, as the scalar record, plus the required and the printed moments."""
        super()._validate_layout()
        for order in range(1, _MAX_MOMENT_ORDER + 1):
            for kind in ("S", "SP"):
                if order in self.required_orders or f"INF_{kind}{order}" in self.fields:
                    self.moment_estimate(kind, order)

    def to_moment_material(self, *, orientation, orders=None):
        from .moment_materials import moment_material_from_record
        return moment_material_from_record(self, orientation=orientation, orders=orders)


def read_serpent_moment_results(path, *, required_orders=(0,1,2,3)):
    """Explicit opt-in signed S1..7/SP1..7 literal validation.

    Legacy readers remain unchanged. Field availability is not physical admission;
    native orientation must be supplied explicitly to the material adapter.
    """
    return read_serpent_results(path, moment_orders=required_orders)


def read_serpent_moment_xs(path, *, universe=None, record_index=None, burn_step=None,
                           required_orders=(0,1,2,3)):
    records = read_serpent_moment_results(path, required_orders=required_orders)
    return _select_record(records, path, universe=universe, record_index=record_index,
                          burn_step=burn_step)
