"""Readers and writers for FEMFFUSION cross-section files.

FEMFFUSION (https://github.com/Zonni/FEMFFUSION) defines its materials in two
file formats; both are parsed here into GARNET ``Material`` lists so that
SPH-corrected constants produced with FEMFFUSION tooling drop straight into
the GARNET solvers. The semantics below mirror FEMFFUSION's own parsers
(``src/io/materials.cc`` and ``src/io/input_mat.cc``), which were read to pin
down the conventions:

- ``read_xsec`` -- the two-group ``.xsec`` format (``parse_xsec_2g``): a
  ``Materials`` section mapping assemblies to material ids, an ``XSecs``
  section with two lines per material

  .. code-block:: text

      id  Sigma_tr1  Sigma_a1  nuSigma_f1  Sigma_f1  Sigma_1->2
          Sigma_tr2  Sigma_a2  nuSigma_f2  Sigma_f2

  and optional ``Precursors`` / ``Velocity`` kinetics blocks. The fission
  spectrum is chi = (1, 0) by convention and D_g = 1/(3 Sigma_tr,g). The
  ``Sigma_f`` column is a plain fission cross section; it is stored as
  ``kappa_fission = energy_per_fission * Sigma_f`` (default 200 MeV in J, the
  same energy units as the library readers' ``kappaFission``). The
  group-independent kappa cancels in :func:`garnet.power.power_density`'s
  normalization to rated power, so only the Sigma_f shape matters. A 3-D
  file splits ``Materials`` into ``PLANE n`` blocks, one map per axial plane.

- ``read_material_xml`` -- the multigroup XML materials file
  (``input.mat.xml``): ``<materials ngroups="G">`` with one ``<mix>`` per
  material. In the file ``SigmaS`` is stored with row = TO group and
  column = FROM group (FEMFFUSION transposes on read, materials.cc:2502);
  it is transposed here to GARNET's ``sigma_s[from, to]``. The diffusion
  coefficient uses ``SigmaTR`` when present, else ``SigmaT``. A fissile mix
  must give its ``Chi``. ``SigF`` becomes ``kappa_fission`` as in
  ``read_xsec``; :func:`read_kinetics_xml` reads the kinetics blocks
  (``nprecursors``, ``Beta``, ``Lambda``, ``ChiD``, ``Velocities``) into a
  :class:`~garnet.Kinetics`.

:func:`write_material_xml` goes the other way, so a GARNET problem can be
posed to FEMFFUSION with identical data (kinetics included).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

from .materials import Kinetics, Material

_KEYWORDS = {"Materials", "XSecs", "Precursors", "Velocity"}


@dataclass
class XsecFile:
    """Contents of a FEMFFUSION two-group .xsec file.

    materials : list of Material; index i holds the file's material id i+1.
    core_map  : the raw ``Materials`` section as ragged rows of ids (the row
                label is dropped). Geometry placement -- rectangular or
                hexagonal stagger -- is up to the caller, as in FEMFFUSION.
                For a 3-D file (``PLANE n`` headers) it is instead a list of
                such maps, one per plane, bottom (``PLANE 1``) first.
    kinetics  : Kinetics from the Precursors/Velocity blocks, or None.
    n_planes  : number of ``PLANE`` blocks; 0 for a 2-D file.
    """

    materials: list
    core_map: list
    kinetics: Kinetics | None
    n_planes: int = 0


def _content_lines(path):
    """Yield (stripped) non-empty, non-comment lines."""
    for raw in open(path).read().splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            yield line


# Recoverable energy per fission (~200 MeV), in J.
ENERGY_PER_FISSION_J = 200.0e6 * 1.602176634e-19


def read_xsec(path, name_prefix: str = "",
              energy_per_fission: float = ENERGY_PER_FISSION_J) -> XsecFile:
    """Parse a FEMFFUSION two-group ``.xsec`` (Valkin/xsec_2g) file.

    ``energy_per_fission`` converts the file's Sigma_f column into
    ``kappa_fission`` (energy units, J by default).
    """
    lines = list(_content_lines(path))
    materials, core_map, kinetics, n_planes = [], [], None, 0
    beta = decay = velocities = None

    i = 0
    while i < len(lines):
        tok = lines[i].split()
        key = tok[0]
        if key == "Materials":
            i += 1
            planes = []
            while i < len(lines) and lines[i].split()[0] not in _KEYWORDS:
                row = lines[i].split()
                if row[0].upper() == "PLANE":
                    # A plane header, not a map row: reading it as one put a
                    # stray [n] row between planes and merged them all.
                    if len(row) != 2 or int(row[1]) != len(planes) + 1:
                        raise ValueError(f"{path}: expected 'PLANE {len(planes) + 1}', "
                                         f"got {lines[i]!r}")
                    if core_map and not planes:
                        raise ValueError(f"{path}: map rows before the first PLANE")
                    planes.append([])
                    i += 1
                    continue
                ids = [int(v) for v in row[1:]]  # drop row label
                (planes[-1] if planes else core_map).append(ids)
                i += 1
            if planes:
                core_map, n_planes = planes, len(planes)
        elif key == "XSecs":
            n_mats = int(tok[1])
            i += 1
            for m in range(1, n_mats + 1):
                first = lines[i].split()
                if int(first[0]) != m:
                    raise ValueError(f"{path}: expected material {m}, got {first[0]}")
                tr1, a1, nsf1, sf1, s12 = (float(v) for v in first[1:6])
                second = lines[i + 1].split()
                tr2, a2, nsf2, sf2 = (float(v) for v in second[:4])
                materials.append(Material(
                    name=f"{name_prefix}{m}",
                    diffusion=[1.0 / (3.0 * tr1), 1.0 / (3.0 * tr2)],
                    sigma_a=[a1, a2], nu_sigma_f=[nsf1, nsf2],
                    sigma_s=[[0.0, s12], [0.0, 0.0]], chi=[1.0, 0.0],
                    total=[tr1, tr2],
                    # None on non-fissile rows, like the library readers.
                    kappa_fission=([energy_per_fission * sf1,
                                    energy_per_fission * sf2]
                                   if sf1 > 0 or sf2 > 0 else None)))
                i += 2
        elif key == "Precursors":
            n_prec = int(tok[1])
            rows = [lines[i + 1 + k].split() for k in range(n_prec)]
            beta = [float(r[1]) for r in rows]
            decay = [float(r[2]) for r in rows]
            i += 1 + n_prec
        elif key == "Velocity":
            velocities = [float(v) for v in lines[i + 1].split()]
            i += 2
        else:
            i += 1

    if beta is not None and velocities is not None:
        kinetics = Kinetics(velocities=velocities, beta=beta, decay=decay)
    return XsecFile(materials=materials, core_map=core_map, kinetics=kinetics,
                    n_planes=n_planes)


def _xml_rows(element) -> np.ndarray:
    """Parse an XML block of ';'-terminated rows of floats."""
    rows = [r.split() for r in element.text.split(";") if r.strip()]
    return np.array([[float(v) for v in r] for r in rows])


def _mix_rows(path, mix):
    """``rows(tag, required=False)`` for one ``<mix>``: its block as an array,
    None when absent (ValueError when required)."""
    def rows(tag, required=False):
        el = mix.find(tag)
        if el is None:
            if required:
                raise ValueError(f"{path}: mix {mix.attrib['id']} lacks <{tag}>")
            return None
        return _xml_rows(el)
    return rows


def _sorted_mixes(root):
    return sorted(root.iter("mix"), key=lambda m: int(m.attrib["id"]))


def read_material_xml(path, energy_per_fission: float = ENERGY_PER_FISSION_J) -> list:
    """Parse a FEMFFUSION multigroup XML materials file (``input.mat.xml``).

    Returns the materials ordered by ``mix id``. Upscatter is preserved;
    ``total`` is set from SigmaT so the SP3 solver uses the file's data.

    ``Chi`` is normalized to sum to 1. A fissile mix (any ``NuSigF`` > 0)
    without a ``Chi`` that sums to more than zero raises ``ValueError``, as
    the Griffin and Serpent readers do: the fallback would put every fission
    neutron in group 1. A non-fissile mix may omit ``Chi`` or give zeros.

    ``SigF`` (FEMFFUSION's power weight) becomes ``kappa_fission =
    energy_per_fission * SigF`` (J by default), as in :func:`read_xsec` and the
    inverse of :func:`write_material_xml`; a mix without ``SigF``, or with an
    all-zero one, gets None (the power edit then falls back to nu-weighting
    for it). Before 2026-12-16 SigF was dropped. The kinetics blocks are read
    by :func:`read_kinetics_xml`. Not read: ``SigmaR`` (GARNET's removal is
    ``sigma_a`` plus out-scatter; FEMFFUSION uses ``SigmaR`` when present, so
    a file whose ``SigmaR`` differs from ``SigmaA`` + out-scatter poses a
    different problem to the two codes) and any other tag.
    """
    root = ET.parse(path).getroot()
    G = int(root.attrib["ngroups"])
    out = []
    for mix in _sorted_mixes(root):
        rows = _mix_rows(path, mix)
        sigma_t = rows("SigmaT")
        sigma_tr = rows("SigmaTR")
        sigma_a = rows("SigmaA", required=True).reshape(G)
        # File stores SigmaS[to, from]; GARNET wants sigma_s[from, to].
        sigma_s = rows("SigmaS", required=True).reshape(G, G).T
        nu_sig_f = rows("NuSigF", required=True).reshape(G)
        chi_el = rows("Chi")
        transport = sigma_tr if sigma_tr is not None else sigma_t
        if transport is None:
            raise ValueError(f"{path}: mix {mix.attrib['id']} needs SigmaT or SigmaTR")
        transport = transport.reshape(G)
        name_el = mix.find("name")
        sig_f = rows("SigF")
        kappa = (None if sig_f is None or not np.any(sig_f)
                 else energy_per_fission * sig_f.reshape(G))
        chi = None
        if chi_el is not None and chi_el.sum() > 0:
            chi = chi_el.reshape(G) / chi_el.sum()
        elif np.any(nu_sig_f > 0):
            # Material would default the spectrum to group 1, so every fission
            # neutron would silently be born in the fastest group. The Griffin
            # and Serpent readers refuse the same gap.
            raise ValueError(f"{path}: mix {mix.attrib['id']} is fissile (NuSigF > 0) "
                             "but has no <Chi>, or a <Chi> that sums to zero")
        out.append(Material(
            name=(name_el.text.strip() if name_el is not None and name_el.text
                  else f"mix-{mix.attrib['id']}"),
            diffusion=1.0 / (3.0 * transport),
            sigma_a=sigma_a, nu_sigma_f=nu_sig_f, sigma_s=sigma_s, chi=chi,
            total=sigma_t.reshape(G) if sigma_t is not None else None,
            kappa_fission=kappa))
    return out


def read_kinetics_xml(path) -> Kinetics | None:
    """The kinetics of a FEMFFUSION XML materials file, or None without any.

    Reads what :func:`write_material_xml` writes and FEMFFUSION's XML parser
    takes: ``nprecursors`` on ``<materials>`` and, per mix, ``Beta`` and
    ``Lambda`` (one value per family), ``ChiD`` (one delayed spectrum row per
    family) and ``Velocities`` (one per group). Rows index the mixes in
    ``mix id`` order, as :func:`read_material_xml` returns them, so per-
    material tables match that list.

    GARNET's :class:`~garnet.Kinetics` has one set of decay constants and
    one delayed spectrum for the whole core, so:

    - ``decay`` is the ``Lambda`` of the fissile mixes (``NuSigF`` > 0),
      which must agree (ValueError otherwise); non-fissile mixes make no
      precursors and their ``Lambda`` is not read.
    - ``beta`` is one row when every fissile mix gives the same ``Beta``,
      else one row per mix (non-fissile rows zero: they make no precursors).
    - ``velocities`` is one row when every mix gives the same, else one row
      per mix. Every mix must give ``Velocities``.
    - ``chi_delayed`` is None (each material's own ``Chi``) when every fissile
      mix's ``ChiD`` rows equal its ``Chi`` or it gives no ``ChiD``; otherwise
      the fissile mixes' common ``ChiD`` (ValueError when they differ).

    Before 2026-12-16 these blocks were not read at all (review of
    2026-12-15). Not read: FEMFFUSION's separate precursor file
    (``PREC_Filename``) and any other tag.
    """
    root = ET.parse(path).getroot()
    G = int(root.attrib["ngroups"])
    mixes = _sorted_mixes(root)
    has = "nprecursors" in root.attrib or any(
        mix.find(tag) is not None for mix in mixes for tag in ("Beta", "Lambda", "Velocities"))
    if not has:
        return None
    if "nprecursors" not in root.attrib:
        raise ValueError(f"{path}: kinetics blocks without <materials nprecursors=...>")
    I = int(root.attrib["nprecursors"])
    if I < 1:
        raise ValueError(f"{path}: nprecursors must be positive, got {I}")
    vel, beta, decay, chi_d, fissile = [], [], None, None, []
    chi_d_own = True          # every fissile ChiD equals its own Chi
    for mix in mixes:
        rows = _mix_rows(path, mix)
        mid = mix.attrib["id"]
        vel.append(rows("Velocities", required=True).reshape(G))
        nu_sig_f = rows("NuSigF", required=True).reshape(G)
        is_fissile = bool(np.any(nu_sig_f > 0))
        fissile.append(is_fissile)
        if not is_fissile:
            beta.append(np.zeros(I))
            continue
        b = rows("Beta", required=True).reshape(I)
        lam = rows("Lambda", required=True).reshape(I)
        beta.append(b)
        if decay is None:
            decay = lam
        elif not np.array_equal(lam, decay):
            raise ValueError(f"{path}: mix {mid} has Lambda {lam.tolist()}, another fissile "
                             f"mix {decay.tolist()}: GARNET's decay constants are global")
        cd = rows("ChiD")
        if cd is None:
            continue
        cd = cd.reshape(I, G) / cd.reshape(I, G).sum(axis=1, keepdims=True)
        chi = rows("Chi", required=True).reshape(G)
        if not np.allclose(cd, chi / chi.sum(), rtol=1e-12, atol=0.0):
            chi_d_own = False
        if chi_d is None:
            chi_d = cd
        elif not np.allclose(cd, chi_d, rtol=1e-12, atol=0.0):
            chi_d = False
    if decay is None:
        raise ValueError(f"{path}: kinetics blocks but no fissile mix to take Lambda from")
    if chi_d is False and not chi_d_own:
        raise ValueError(f"{path}: the fissile mixes have different ChiD that are not their "
                         "own Chi: GARNET's delayed spectrum is global")
    vel, beta = np.array(vel), np.array(beta)
    fissile_beta = beta[np.array(fissile)]
    return Kinetics(
        velocities=vel[0] if np.all(vel == vel[0]) else vel,
        beta=fissile_beta[0] if np.all(fissile_beta == fissile_beta[0]) else beta,
        decay=decay,
        chi_delayed=None if chi_d_own or chi_d is None else chi_d)


def _fmt(values) -> str:
    """Floats to text that reads back bit-identically (17 significant digits)."""
    return " ".join(f"{float(v):.17g}" for v in np.ravel(values))


def write_material_xml(materials, path,
                       energy_per_fission: float = ENERGY_PER_FISSION_J,
                       kinetics: Kinetics | None = None) -> None:
    """Write ``materials`` as a FEMFFUSION multigroup XML file (``XSEC_Type = XML``).

    The inverse of :func:`read_material_xml`: ``<mix id=i>`` is ``materials[i]``.
    Everything FEMFFUSION's diffusion operator uses is written explicitly, so
    nothing is re-derived on its side: ``SigmaTR = 1/(3D)`` (its D),
    ``SigmaR = Material.removal`` (its removal; without it FEMFFUSION would use
    SigmaT - SigmaS_gg) and ``SigmaS`` with row = TO group. ``SigmaT`` is
    ``Material.sigma_t``. ``SigF`` is the power weight: ``kappa_fission /
    energy_per_fission`` when present (the inverse of :func:`read_xsec`), else
    nu_sigma_f. Non-fissile materials get a zero ``Chi``, which FEMFFUSION
    requires of materials without delayed neutrons.

    ``kinetics`` adds ``nprecursors`` and, per mix, ``Beta``, ``Lambda``,
    ``ChiD`` (one row per family: ``kinetics.chi_delayed`` or the fissile
    chi) and ``Velocities``. Non-fissile mixes get zero ``Beta`` -- they make
    no precursors -- but the global ``Lambda`` and the first fissile
    material's ``Chi``/``ChiD`` (harmless: their nu*Sigma_f is zero). Two
    FEMFFUSION (main@1611f90) behaviours force this layout for a transient:
    it stores the prompt and delayed spectra of an XML material only when
    ``ChiD`` is present, and its default Implicit-Exponential scheme takes the
    decay constants and delayed spectra of material 0 for the whole core
    (``get_delayed_decay_constant(0, p)``) -- a non-fissile mix 0 with zero
    lambda would never release its precursors. The data must therefore share
    one set of decay constants and delayed spectra across the fissile mixes.
    """
    G = materials[0].n_groups
    head = f'<materials ngroups="{G}"'
    if kinetics is not None:
        I = kinetics.decay.size
        vel = np.broadcast_to(kinetics.velocities, (len(materials), G))
        beta = np.broadcast_to(kinetics.beta, (len(materials), I))
        chi_ref = next(m.chi for m in materials if m.is_fissile)
        head += f' nprecursors="{I}"'
    lines = ['<?xml version="1.0" encoding="utf-8"?>', head + ">"]
    for i, m in enumerate(materials):
        if m.n_groups != G:
            raise ValueError(f"material {i} has {m.n_groups} groups, expected {G}")
        sig_f = (m.kappa_fission / energy_per_fission if m.kappa_fission is not None
                 else m.nu_sigma_f)
        chi = m.chi if m.is_fissile else (np.zeros(G) if kinetics is None else chi_ref)
        scatter = ";\n      ".join(_fmt(row) for row in m.sigma_s.T)
        lines += [f'  <mix id="{i}">',
                  f"    <name>{m.name or f'mix-{i}'}</name>",
                  f"    <SigmaT> {_fmt(m.sigma_t)}; </SigmaT>",
                  f"    <SigmaTR> {_fmt(1.0 / (3.0 * m.diffusion))}; </SigmaTR>",
                  f"    <SigmaR> {_fmt(m.removal)}; </SigmaR>",
                  f"    <SigmaA> {_fmt(m.sigma_a)}; </SigmaA>",
                  f"    <SigmaS>\n      {scatter};\n    </SigmaS>",
                  f"    <Chi> {_fmt(chi)}; </Chi>",
                  f"    <NuSigF> {_fmt(m.nu_sigma_f)}; </NuSigF>",
                  f"    <SigF> {_fmt(sig_f)}; </SigF>"]
        if kinetics is not None:
            cd = kinetics.chi_delayed
            spectra = (np.tile(chi, (I, 1)) if cd is None else
                       np.broadcast_to(np.asarray(cd, float).reshape(-1, G), (I, G)))
            b = beta[i] if m.is_fissile else np.zeros(I)
            lam = kinetics.decay
            chid = ";\n      ".join(_fmt(row) for row in spectra)
            lines += [f"    <Beta> {_fmt(b)}; </Beta>",
                      f"    <Lambda> {_fmt(lam)}; </Lambda>",
                      f"    <ChiD>\n      {chid};\n    </ChiD>",
                      f"    <Velocities> {_fmt(vel[i])}; </Velocities>"]
        lines.append("  </mix>")
    lines.append("</materials>")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")

