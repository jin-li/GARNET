"""Reader for Griffin / YakXs (ISOXML) multigroup cross-section libraries.

Griffin (the NEAMS transport code) and its MGXS tooling store macroscopic
multigroup cross sections in the ``<YakXs>`` XML format -- the format the
INL/ANL Virtual Test Bed ships its reactor libraries in (e.g. the HP-MR
microreactor's ``fullcore_xml_G11_endfb8_ss_tr.xml``). This module reads such
a library into GARNET ``Material`` objects so real, evaluated-nuclear-data
cross sections (here ENDF/B-8, with the true total and NO transport
correction, see below) can drive the GARNET solvers in place of hand-made
constants.

Format, as decoded from the VTB HP-MR library and verified by the balance
``Total = Absorption + sum_g' Scattering(g->g')`` closing to ~1e-5:

- one ``Multigroup_Cross_Section_Library`` per material, keyed by integer ID;
- each is tabulated on a temperature grid (``Tfuel``/``Tmod``), one ``Table``
  per grid node, selected here by ``grid_index`` (e.g. "3 3" ~ 800 K);
- inside a table, the ``pseudo`` isotope carries ``Total``, ``Absorption``
  (Sigma_a), ``nuFission``, ``FissionSpectrum`` (chi) and a Legendre-expanded
  ``Scattering`` matrix (``L`` attribute: moments P0..PL, NGroup rows each,
  without the (2l+1) factor);
- ``Total`` is the TRUE total cross section, not a transport cross section:
  Absorption + the P0 scattering out of each group reproduces it (to 1e-4 or
  better in the VTB HP-MR library, 5.7 % off for Be through (n,2n)), and the P1
  moments are large (Sigma_s1/Sigma_t up to 0.56 in the YH moderator). INL's
  Griffin model of the HP-MR reads this library with anisotropic S_N
  scattering (``NA = 2``). So the ``D = 1/(3 Total)`` that :func:`read_material`
  returns has NO transport correction: :func:`read_material` returns the
  library data as stored. :func:`prepare_material` (and, by default,
  :func:`volume_homogenize`) turns them into data for diffusion, SP_N and
  isotropic S_N; the moments with an anisotropic S_N solve are the other
  correct use. (Until 2026-11-16 this note called ``Total`` a transport cross
  section; it is not.)
- the ``Scattering`` ``Profile`` gives, per *sink* group, the ``first last``
  range of *source* groups scattering into it; the ``Value`` rows list those
  entries, so entry k of sink row g is Sigma_s(source=first+k -> g).

Preparing the data (:func:`prepare_material`, 2026-12-16). Two corrections,
both computed from the library's own numbers, no transport solve:

- net absorption, Sigma_a = Total - sum_g' P0(g -> g')
  (:func:`garnet.materials.net_absorption`). GARNET removes Sigma_a + the P0
  out-scatter from each group; a transport code given Total and the P0 matrix
  removes Total - P0(g -> g). They agree only if the library balance closes,
  and for Be it does not: the P0 matrix counts (n,2n) with its multiplicity,
  Total counts the reaction once, so with the stored Absorption every GARNET
  solver loses the (n,2n) gain (5.7 % of Total in Be's fastest group). The net
  absorption counts it once, as the transport balance does; it is negative
  where the gain exceeds capture.
- transport correction from the P1 moments
  (:func:`garnet.materials.transport_corrected`, method
  :data:`TRANSPORT_CORRECTION`): Total and the within-group P0 lowered by the
  same c_g, D = 1/(3 (Total - c_g)). The choice of method is measured, see
  :data:`TRANSPORT_CORRECTION`.

These libraries are region/pin level (fuel compact, moderator pin, heat pipe,
reflector, ...), not assembly-homogenized. :func:`volume_homogenize` mixes a
set of them by volume fraction -- the flat-flux homogenization that is the
*input* to a superhomogenization (SPH) correction. Rigorous SPH factors need a
region-wise transport flux reference and are applied on top (see the
``sph_factors`` argument), typically from a companion transport/FEMFFUSION run.
"""

from __future__ import annotations

import warnings
import xml.etree.ElementTree as ET

import numpy as np

from .materials import Material, net_absorption, transport_corrected

#: Transport correction :func:`prepare_material` and :func:`volume_homogenize`
#: apply by default (see :func:`garnet.materials.transport_corrected`).
#: Chosen by measurement (2026-12-16): the 2-D HP-MR core (refine 2 and 3,
#: polar absorber, tri S_N SCB 2x12) solved isotropically on corrected data
#: against the same core solved with P3 anisotropic scattering on the true
#: totals (net absorption in both). Out-scatter is the closest of the three
#: tried: k +391 pcm drums in, +185 pcm out, worth -2.1 % at refine 3 (+528,
#: +263, -2.4 % at refine 2); "diagonal" +546, +157, -4.0 %; an in-scatter
#: correction weighted with infinite-medium spectra +428, +178, -2.5 %.
#: Isotropic S_N on the uncorrected true totals is off by +2550 and +1174 pcm
#: with the worth 14 % low.
TRANSPORT_CORRECTION = "outscatter"

_ABSORPTION = ("net", "library")
_CORRECTIONS = (None, "outscatter", "diagonal")


def _check_preparation(transport_correction, absorption):
    if absorption not in _ABSORPTION:
        raise ValueError(f"absorption must be 'net' or 'library', got {absorption!r}")
    if transport_correction not in _CORRECTIONS:
        raise ValueError("transport_correction must be None, 'outscatter' or "
                         f"'diagonal', got {transport_correction!r}")


def prepare_material(material: Material, transport_correction=TRANSPORT_CORRECTION,
                     absorption: str = "net") -> Material:
    """Library data -> data for diffusion, SP_N and isotropic S_N.

    Only a material that carries Legendre scattering moments (P1 or higher)
    is treated as raw library data, i.e. one whose ``sigma_t`` is the TRUE
    total; any other material is returned unchanged: it is either prepared
    already (a transport-corrected total carries no moments) or isotropic
    data that have nothing to correct with.

    absorption : "net" (default) replaces the stored absorption by
        Total - sum_g' P0(g -> g') (:func:`garnet.materials.net_absorption`),
        which keeps the Be (n,2n) gain that the library absorption loses in
        every GARNET solver; "library" keeps the stored absorption.
    transport_correction : "outscatter" (default, :data:`TRANSPORT_CORRECTION`)
        or "diagonal" folds the P1 moment into Total, the within-group P0 and
        D (:func:`garnet.materials.transport_corrected`); the result carries no
        moments. None keeps the true total and the moments, for an
        anisotropic S_N solve (``scattering_order`` >= 1 of
        :class:`~garnet.tri_sn.TriSNTransportSolver`).

    ``absorption="library", transport_correction=None`` returns the material
    as stored. The net absorption is applied first: the out-scatter correction
    can push a within-group P0 below zero (the YH moderator's group 8), the
    stored diagonal is then clipped at zero, and a net absorption recomputed
    from the clipped matrix would be wrong. No solver reads that diagonal
    (diffusion ignores it, the S_N solvers take Total minus removal), so the
    clip is silent here.
    """
    _check_preparation(transport_correction, absorption)
    if material.scattering_order < 1:
        return material
    out = net_absorption(material) if absorption == "net" else material
    if transport_correction is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            # keep the name: the HP-MR lists are looked up by it ("void", ...)
            out = transport_corrected(out, transport_correction).replace(
                name=material.name)
    return out


def _isotope(path, mid, grid_index):
    root = ET.parse(path).getroot()
    libs = root.find("Multigroup_Cross_Section_Libraries")
    G = int(libs.get("NGroup"))
    lib = libs.find(f"Multigroup_Cross_Section_Library[@ID='{mid}']")
    if lib is None:
        raise KeyError(f"material {mid} not in {path}")
    table = lib.find(f"Table[@gridIndex='{grid_index}']")
    if table is None:
        avail = [t.get("gridIndex") for t in lib.findall("Table")]
        raise KeyError(f"grid index {grid_index!r} not in material {mid}; "
                       f"available: {avail}")
    return table.find("Isotope"), G


def read_velocity(path, mid, grid_index="3 3"):
    """Per-group neutron speeds v_g in cm/s from a Griffin/YakXs library.

    These are library data like everything else, and they are what a transient
    needs: v_g sets the prompt neutron generation time and therefore the prompt
    jump. Returns ``None`` when the library carries neither ``Velocity`` nor
    ``InverseVelocity`` -- some tabulations omit them, and a caller that gets
    None should say where its speeds came from instead of quietly inventing a
    group structure.

    (The vendored HP-MR ``.npz`` extracts carry these speeds as ``velocity``,
    read from the fuel compact, material 801 at "3 3", by
    ``tools/extract_hpmr_xs.py``, together with the delayed-neutron data.)
    """
    iso, G = _isotope(path, mid, grid_index)
    for tag in ("NeutronVelocity", "Velocity"):
        el = iso.find(tag)
        if el is not None:
            return np.array([float(x) for x in el.text.split()]).reshape(G)
    el = iso.find("InverseVelocity")
    if el is not None:
        inv = np.array([float(x) for x in el.text.split()]).reshape(G)
        if np.any(inv <= 0):
            raise ValueError(f"non-positive InverseVelocity in material {mid}")
        return 1.0 / inv
    return None


def read_kinetics(path, mid, grid_index="3 3"):
    """Delayed-neutron data and group speeds from the library, as a ``Kinetics``.

    Griffin ISOXML carries the whole kinetics set alongside the cross sections:
    ``NeutronVelocity`` (v_g), ``DNPlambda`` (precursor decay constants),
    ``DNFraction`` (beta per family) and ``DNSpectrum`` (the delayed emission
    spectrum). Reading them means a transient runs on the library's own
    kinetics rather than on a hand-entered placeholder -- which matters,
    because beta and lambda set the entire time scale of a sub-prompt
    transient.

    ``DNSpectrum`` is one spectrum shared by the families when it has G
    entries, or one per family when it has I x G.
    """
    from .materials import Kinetics

    iso, G = _isotope(path, mid, grid_index)

    def vec(tag):
        el = iso.find(tag)
        return None if el is None else np.array([float(x) for x in el.text.split()])

    v = read_velocity(path, mid, grid_index)
    lam = vec("DNPlambda")
    beta = vec("DNFraction")
    if v is None or lam is None or beta is None:
        raise KeyError(f"{path} material {mid} lacks NeutronVelocity/DNPlambda/"
                       f"DNFraction; it carries no kinetics data")
    chi_d = vec("DNSpectrum")
    if chi_d is not None and chi_d.size == len(lam) * G:
        chi_d = chi_d.reshape(len(lam), G)
    return Kinetics(velocities=v, beta=beta, decay=lam, chi_delayed=chi_d)


def temperature_grid(path, mid):
    """The library's tabulation axes, e.g. ``{'Tfuel': [...], 'Tmod': [...]}``.

    A Griffin library is usually tabulated over fuel and moderator temperature,
    and ``read_material``'s ``grid_index`` picks one node. Knowing the axes is
    what turns that into a *feedback*: read several nodes and interpolate,
    instead of layering an analytic law on a single node.
    """
    root = ET.parse(path).getroot()
    libs = root.find("Multigroup_Cross_Section_Libraries")
    lib = libs.find(f"Multigroup_Cross_Section_Library[@ID='{mid}']")
    if lib is None:
        raise KeyError(f"material {mid} not in {path}")
    axes = (lib.findtext("Tabulation") or "").split()
    return {a: np.array([float(x) for x in (lib.findtext(a) or "").split()])
            for a in axes}


def read_material(path, mid, grid_index="3 3", name=None) -> Material:
    """Read one library material (by integer ID) into a ``Material``.

    grid_index : the temperature-grid node "i j" to read (1-based Tfuel/Tmod
                 indices as a string, e.g. "3 3" for the 3rd node of each).

    The material is the library as stored: TRUE total, D = 1/(3 Total), the
    library absorption and the P0..PL moments. Pass it through
    :func:`prepare_material` (net absorption, transport correction) before a
    diffusion, SP_N or isotropic S_N solve; :func:`volume_homogenize` does so
    by default.

    Required tags: ``Total``, ``Absorption`` and ``Scattering``; a missing one
    raises ``KeyError`` instead of being read as zeros (a zero Total would make
    D infinite, a zero Absorption a non-absorbing material). Optional tags:
    ``nuFission``, ``FissionSpectrum`` and ``kappaFission`` -- non-fissile
    materials omit all three (the VTB HP-MR library does so for 225 of its 250
    tables) and are read as non-fissile. A material carrying
    ``FissionSpectrum`` or ``kappaFission`` without ``nuFission``, or a
    positive ``nuFission`` without ``FissionSpectrum``, is rejected as
    incomplete fission data.
    """
    iso, G = _isotope(path, mid, grid_index)

    def vec(tag, required=False):
        el = iso.find(tag)
        if el is None:
            if required:
                raise KeyError(f"{path} material {mid} grid {grid_index!r} lacks the "
                               f"required <{tag}> data")
            return None
        values = np.array([float(x) for x in el.text.split()])
        if values.size != G:
            raise ValueError(f"<{tag}> of material {mid} has {values.size} "
                             f"entries, expected NGroup={G}")
        return values

    total = vec("Total", required=True)
    sigma_a = vec("Absorption", required=True)
    nu_sigma_f = vec("nuFission")
    kappa_fission = vec("kappaFission")
    chi = vec("FissionSpectrum")
    if nu_sigma_f is None:
        if chi is not None or kappa_fission is not None:
            raise KeyError(f"{path} material {mid} carries FissionSpectrum/"
                           f"kappaFission but no nuFission")
        nu_sigma_f = np.zeros(G)
    elif np.any(nu_sigma_f > 0) and (chi is None or not chi.sum() > 0):
        raise KeyError(f"{path} material {mid} is fissile but has no "
                       f"FissionSpectrum")
    kappa_fission = np.zeros(G) if kappa_fission is None else kappa_fission
    chi = np.zeros(G) if chi is None else chi

    # Scattering moments: G profile/value rows per Legendre order. Profile row
    # g (sink) gives the source-group range; GARNET wants [l, source, sink].
    sc = iso.find("Scattering")
    if sc is None or sc.find("Profile") is None or sc.find("Value") is None:
        raise KeyError(f"{path} material {mid} grid {grid_index!r} lacks the "
                       f"required <Scattering> Profile/Value data")
    prof = [ln.split() for ln in sc.find("Profile").text.split("\n") if ln.strip()]
    val = [ln.split() for ln in sc.find("Value").text.split("\n") if ln.strip()]
    if len(prof) % G or len(prof) != len(val):
        raise ValueError(f"{path} material {mid}: scattering blocks are not whole "
                         f"multiples of NGroup={G}")
    moments = np.zeros((len(prof) // G, G, G))
    for l in range(moments.shape[0]):
        for sink in range(G):
            first, last = int(prof[l * G + sink][0]), int(prof[l * G + sink][1])
            for k, source in enumerate(range(first, last + 1)):
                moments[l, source - 1, sink] = float(val[l * G + sink][k])
    sigma_s = moments[0].copy()

    fissile = bool(np.any(nu_sigma_f > 0))
    if fissile and chi.sum() > 0:
        chi = chi / chi.sum()
    elif not fissile:
        chi = None
    return Material(name=name or f"griffin-{mid}", diffusion=1.0 / (3.0 * total),
                    sigma_a=sigma_a, nu_sigma_f=nu_sigma_f, sigma_s=sigma_s,
                    chi=chi, total=total,
                    kappa_fission=(kappa_fission
                                   if np.any(kappa_fission > 0) else None),
                    sigma_s_moments=moments if moments.shape[0] > 1 else None)


def read_library(path, ids, grid_index="3 3") -> dict:
    """Read several materials by ID into ``{id: Material}``."""
    return {mid: read_material(path, mid, grid_index) for mid in ids}


def volume_homogenize(materials, fractions, chi_from=None, name="homogenized",
                      sph_factors=None, transport_correction=TRANSPORT_CORRECTION,
                      absorption: str = "net") -> Material:
    """Flat-flux (volume-weighted) homogenization of several ``Material`` s.

    materials   : dict {id: Material} (all same group count).
    fractions   : dict {id: volume fraction}; need not sum to 1 (normalized).
    chi_from    : optional id whose fission spectrum to use as is. Default
                  None: the constituents' spectra weighted by their fission
                  production (fraction x sum_g nuSigma_f), which is the
                  emission spectrum of the mix under a flat flux and reduces to
                  the fuel's own spectrum when one constituent is fissile.
    sph_factors : optional per-group SPH factors mu applied to the homogenized
                  material (from a transport reference); default None = plain
                  volume homogenization. Every cross section, the scattering
                  moments and D are multiplied by mu, as in
                  :func:`garnet.sph._scale_material`.
    transport_correction, absorption : how each constituent that carries
                  Legendre scattering moments (raw library data, true total)
                  is prepared before mixing, see :func:`prepare_material`.
                  The defaults ("outscatter", "net") give data for diffusion,
                  SP_N and isotropic S_N: transport-corrected total, net
                  absorption, D = 1/(3 Sigma_tr), no moments.
                  ``transport_correction=None`` keeps the true total and
                  blends the moments (for anisotropic S_N);
                  ``absorption="library", transport_correction=None`` is a
                  plain blend of the data as given. Constituents without
                  moments are blended as given.

    Total, Sigma_a, nuSigma_f, kappaSigma_f, the scattering matrix and its
    Legendre moments are volume-averaged (exact reaction-rate conservation
    under a flat flux; a constituent without moments scatters isotropically).
    D is the harmonic average, i.e. 1/(3D) is volume-averaged like every other
    cross section: with prepared data that is D = 1/(3 <Sigma_tr>), with raw
    data 1/(3 <Total>). Times mu with SPH.

    Until 2026-12-16 this function took chi from one constituent, dropped the
    moments and set D = 1/(3 <Total>) from the uncorrected totals of raw
    library data, which no isotropic solver can use as is (the YH moderator's
    P1 moment is up to 56 % of its total). The preparation is linear in each
    constituent (net absorption and both corrections are), so preparing the
    constituents and blending equals blending and preparing, except for the
    clipped within-group diagonal no solver reads.
    """
    _check_preparation(transport_correction, absorption)
    ids = list(fractions)
    w = np.array([fractions[i] for i in ids], dtype=float)
    if w.ndim != 1 or np.any(w < 0.0) or not w.sum() > 0.0:
        raise ValueError(f"fractions must be non-negative with a positive sum, got {w}")
    w = w / w.sum()
    parts = [prepare_material(materials[i], transport_correction, absorption)
             for i in ids]
    G = parts[0].n_groups
    if any(m.n_groups != G for m in parts):
        raise ValueError("all materials must share the group count")

    def lin(values):
        return sum(wi * np.asarray(v, dtype=float) for wi, v in zip(w, values))

    total = lin([m.sigma_t for m in parts])
    sigma_a = lin([m.sigma_a for m in parts])
    nu_sigma_f = lin([m.nu_sigma_f for m in parts])
    sigma_s = lin([m.sigma_s for m in parts])
    # 1/(3D) is a cross section (the transport one), so it is the quantity
    # that averages linearly; for prepared parts it equals their total.
    diffusion = 1.0 / lin([1.0 / m.diffusion for m in parts])
    # kappaSigma_f is a macroscopic cross section like the rest, so it
    # volume-averages the same way. Dropping it (as this function used to)
    # silently demotes every downstream power edit to nu-weighting -- the exact
    # failure garnet.power.fission_energy_xs warns about, and invisible because
    # the fallback is legal. Absent from every constituent, it stays None.
    kappa = [m.kappa_fission for m in parts]
    kappa_fission = (lin([np.zeros(G) if kf is None else kf for kf in kappa])
                     if any(kf is not None for kf in kappa) else None)
    order = max(m.scattering_order for m in parts)
    moments = None
    if order > 0:
        moments = np.zeros((order + 1, G, G))
        for wi, m in zip(w, parts):
            own = (m.sigma_s_moments if m.sigma_s_moments is not None
                   else m.sigma_s[None])
            moments[:own.shape[0]] += wi * own

    if chi_from is not None:
        chi = materials[chi_from].chi
    else:
        production = np.array([wi * float(np.sum(m.nu_sigma_f))
                                for wi, m in zip(w, parts)])
        chi = (sum(p * m.chi for p, m in zip(production, parts)) / production.sum()
               if production.sum() > 0.0 else None)

    if sph_factors is not None:
        # D~ = mu D (IGE-335 Eq. 3.43). Taking D from the corrected total,
        # 1/(3 mu Sigma_t), would be D / mu: the non-standard convention the
        # 2026-11-13 SPH audit found to break the per-group gauge (finding F1).
        mu = np.asarray(sph_factors, dtype=float)
        diffusion = diffusion * mu
        total = total * mu
        sigma_a = sigma_a * mu
        nu_sigma_f = nu_sigma_f * mu
        sigma_s = sigma_s * mu[:, None]
        if moments is not None:
            moments = moments * mu[None, :, None]
        if kappa_fission is not None:
            kappa_fission = kappa_fission * mu

    fissile = bool(np.any(nu_sigma_f > 0))
    return Material(name=name, diffusion=diffusion, sigma_a=sigma_a,
                    nu_sigma_f=nu_sigma_f, sigma_s=sigma_s,
                    chi=chi if fissile else None, total=total,
                    kappa_fission=kappa_fission, sigma_s_moments=moments)
