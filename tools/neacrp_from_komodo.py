#!/usr/bin/env python3
"""Transcribe the NEACRP PWR rod-ejection inputs of KOMODO into one data file.

The NEACRP 3-D LWR core transient benchmark (H. Finnemann and A. Galati,
NEACRP-L-335 Revision 1, 1992) is distributed with the open-source nodal code
KOMODO (https://github.com/imronuke/KOMODO, MIT licence) as sample inputs:
six static inputs (critical boron search) and six transient inputs (rod
ejection). This script reads those text files and writes
``garnet/benchmarks/data/neacrp_pwr.json``: cross sections, their feedback
derivatives and rod increments, the core maps, the rod banks, the kinetics
data and the thermal card, each with its unit, plus the provenance and a
report of every difference found between the static and the transient inputs.

Usage, from the GARNET tree (the inputs are downloaded data: they are parsed
as text, nothing in them is executed, and the interpreter is started isolated
so that it imports nothing from their folder)::

    python -I tools/neacrp_from_komodo.py <folder with static/ and transient/> \
        --komodo-src <folder with mod_th.f90 mod_io.f90 mod_xsec.f90> \
        --output garnet/benchmarks/data/neacrp_pwr.json

``--komodo-src`` is optional. A few numbers of the thermal problem are not in
the inputs but in KOMODO's source (gap conductance, Doppler weight, densities,
material laws, its steam table). They are written below by hand with the line
that defines them; with ``--komodo-src`` each is checked against the source
text and the steam table is read from it, and the result says so.

Only the standard library is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

REPOSITORY = "https://github.com/imronuke/KOMODO"
TREE = "dec8c463e0c3c337db796e9569b044416868d083"
LICENCE = "MIT, Copyright (c) 2017 imronuke"
STATIC_PATH = "smpl/static/NEACRP"
TRANSIENT_PATH = "smpl/transient/NEACRP"
REPORT = ("H. Finnemann and A. Galati, NEACRP 3-D LWR core transient benchmark, "
          "final specifications, NEACRP-L-335 (Revision 1), OECD Nuclear Energy "
          "Agency, January 1992")

CASES = ("A1", "A2", "B1", "B2", "C1", "C2")
STATIC_SHARED = ("neacrp_xsec", "neacrp_geom", "neacrp_cbcs", "neacrp_ftem",
                 "neacrp_mtem", "neacrp_cden")

# Numbers of the thermal problem that live in KOMODO's source, not its inputs.
# (file, pattern that must occur in the file, key, value, unit, meaning)
SOURCE_CONSTANTS = (
    ("mod_th.f90", r"hg\s*=\s*1\.d4", "gap_conductance", 1.0e4, "W/(m^2 K)",
     "gap conductance (subroutines th_upd and th_trans)"),
    ("mod_th.f90", r"alp\s*=\s*0\.7_dp", "doppler_weight", 0.7, "-",
     "a in T_doppler = (1 - a) T_centre + a T_pellet_surface (th_upd)"),
    ("mod_th.f90", r"alpha\s*=\s*0\.7_dp", "doppler_weight_transient", 0.7, "-",
     "the same weight in th_trans"),
    ("mod_th.f90", r"fdens\s*=\s*10\.412e3", "fuel_density", 10.412e3, "kg/m^3",
     "UO2 density (th_trans)"),
    ("mod_th.f90", r"cdens\s*=\s*6\.6e3", "clad_density", 6.6e3, "kg/m^3",
     "cladding density (th_trans)"),
)
# Material laws and channel definitions: (file, pattern, key, expression, unit)
SOURCE_LAWS = (
    ("mod_th.f90",
     r"getkf\s*=\s*1\.05_dp\s*\+\s*2150\.0_dp\s*/\s*\(t\s*-\s*73\.15_dp\)",
     "fuel_conductivity", "1.05 + 2150/(T - 73.15)", "W/(m K), T in K"),
    ("mod_th.f90",
     r"getkc\s*=\s*7\.51_dp\s*\+\s*2\.09e-2_dp\s*\*\s*t\s*-\s*1\.45e-5_dp\s*\*\s*t\*\*2"
     r"\s*\+\s*7\.67e-9_dp\s*\*\s*t\*\*3",
     "clad_conductivity", "7.51 + 2.09e-2 T - 1.45e-5 T^2 + 7.67e-9 T^3",
     "W/(m K), T in K"),
    ("mod_th.f90",
     r"getcpf\s*=\s*162\.3_dp\s*\+\s*0\.3038_dp\s*\*\s*t\s*-\s*2\.391e-4_dp\s*\*\s*t\*\*2"
     r"\s*\+\s*6\.404e-8_dp\s*\*\s*t\*\*3",
     "fuel_specific_heat", "162.3 + 0.3038 T - 2.391e-4 T^2 + 6.404e-8 T^3",
     "J/(kg K), T in K"),
    ("mod_th.f90", r"getcpc\s*=\s*252\.54_dp\s*\+\s*0\.11474_dp\s*\*\s*t",
     "clad_specific_heat", "252.54 + 0.11474 T", "J/(kg K), T in K"),
    ("mod_th.f90",
     r"nu\s*=\s*0\.023_dp\s*\*\s*\(pr\*\*0\.4_dp\)\s*\*\s*\(re\*\*0\.8_dp\)",
     "heat_transfer", "Nu = 0.023 Pr^0.4 Re^0.8 (Dittus-Boelter)", "-"),
    ("mod_io.f90", r"dia\s*=\s*2\.\s*\*\s*rc", "rod_diameter",
     "d = 2 (fuel_radius + gap + clad)", "m"),
    ("mod_io.f90",
     r"dh\s*=\s*dia\s*\*\s*\(\(4\.\s*/\s*PI\)\s*\*\s*\(ppitch\s*/\s*dia\)\*\*2\s*-\s*1\.\)",
     "hydraulic_diameter", "d ((4/pi) (pitch/d)^2 - 1)", "m"),
    ("mod_io.f90", r"farea\s*=\s*ppitch\*\*2\s*-\s*0\.25\s*\*\s*PI\s*\*\s*dia\*\*2",
     "flow_area_per_fuel_pin", "pitch^2 - pi d^2/4", "m^2"),
    ("mod_io.f90", r"cflow\s*=\s*cmflow\s*/\s*real\(nfpin\)",
     "mass_flow_per_fuel_pin", "assembly mass flow / number of fuel pins", "kg/s"),
)
# How the cross sections are assembled (mod_xsec.f90); checked, not transcribed.
SOURCE_FORMULAS = (
    ("mod_xsec.f90", r"csigtr\(mat\(n\),\s*g\)\s*\*\s*\(bcon\s*-\s*rbcon\)",
     "boron: + c (B - B_ref), c per ppm"),
    ("mod_xsec.f90",
     r"fsigtr\(mat\(n\),\s*g\)\s*\*\s*\(sqrt\(ftem\(n\)\)\s*-\s*sqrt\(rftem\)\)",
     "fuel temperature: + f (sqrt(Tf) - sqrt(Tf_ref)), f per sqrt(K)"),
    ("mod_xsec.f90", r"msigtr\(mat\(n\),\s*g\)\s*\*\s*\(mtem\(n\)\s*-\s*rmtem\)",
     "moderator temperature: + m (Tm - Tm_ref), m per K"),
    ("mod_xsec.f90", r"lsigtr\(mat\(n\),\s*g\)\s*\*\s*\(cden\(n\)\s*-\s*rcden\)",
     "coolant density: + l (rho - rho_ref), l per g/cm^3"),
    ("mod_xsec.f90", r"rodh\s*=\s*coreh\s*-\s*pos0\s*-\s*bpos\(fbmap\(i,\s*j\)\)\s*\*\s*ssize",
     "rod tip: distance from the model top = height - zero_step_position - steps * step"),
    ("mod_xsec.f90", r"vfrac\s*=\s*\(rodh\s*-\s*dum\)\s*/\s*zdel\(k\)",
     "tip node: increment weighted by the rodded volume fraction"),
    ("mod_xsec.f90", r"d\(i,\s*g\)\s*=\s*1\._dp\s*/\s*\(3\._dp\s*\*\s*sigtr\(i,\s*g\)\)",
     "D = 1 / (3 sigtr)"),
)


# ---------------------------------------------------------------- reading

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def strip(text):
    """Lines without comments ('!' to end of line) and without blank lines."""
    out = []
    for raw in text.splitlines():
        line = raw.split("!", 1)[0].strip()
        if line:
            out.append(line)
    return out


def read_cards(path, static_dir):
    """{card name: [lines]} of a KOMODO input; 'FILE x' cards are resolved to
    the file of that base name in ``static_dir`` and noted in ``sources``."""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = strip(f.read())
    cards, sources, name = {}, {}, None
    for line in lines:
        if line.startswith("%"):
            name = line[1:].strip().upper()
            if name in cards:
                raise ValueError(f"{path}: card %{name} given twice")
            cards[name] = []
            sources[name] = "inline"
        elif name is not None:
            cards[name].append(line)
    for name, body in list(cards.items()):
        if body and body[0].split()[0].upper() == "FILE":
            ref = body[0].split(None, 1)[1].strip()
            local = os.path.join(static_dir, os.path.basename(ref))
            with open(local, encoding="utf-8", errors="replace") as f:
                cards[name] = strip(f.read())
            sources[name] = ref
    return cards, sources


def tokens(lines):
    """Fortran list-directed tokens of the lines, repeats ('8*21.606') expanded."""
    out = []
    for line in lines:
        for tok in re.split(r"[,\s]+", line.strip()):
            if not tok:
                continue
            if "*" in tok:
                count, value = tok.split("*", 1)
                out.extend([value] * int(count))
            else:
                out.append(tok)
    return out


def real(tok):
    return float(tok.replace("d", "e").replace("D", "E"))


class Stream:
    def __init__(self, lines, where):
        self.t = tokens(lines)
        self.i = 0
        self.where = where

    def reals(self, n):
        if self.i + n > len(self.t):
            raise ValueError(f"{self.where}: {n} more values expected")
        vals = [real(x) for x in self.t[self.i:self.i + n]]
        self.i += n
        return vals

    def ints(self, n):
        vals = self.reals(n)
        for v in vals:
            if v != int(v):
                raise ValueError(f"{self.where}: integer expected, got {v}")
        return [int(v) for v in vals]

    def rest(self):
        return self.t[self.i:]


# ---------------------------------------------------------------- cards

def parse_xsec(lines, where):
    s = Stream(lines, where)
    ng, nmat = s.ints(2)
    rows = [[s.reals(5 + ng) for _ in range(ng)] for _ in range(nmat)]
    if s.rest():
        raise ValueError(f"{where}: unexpected values after the table")
    return dict(groups=ng, compositions=nmat, table=rows)


def parse_table(s, nmat, ng):
    """nmat x ng rows of (sigtr, siga, nu_sigf, kappa_sigf, sigs to 1..ng)."""
    return [[s.reals(4 + ng) for _ in range(ng)] for _ in range(nmat)]


def parse_geom(lines, where):
    s = Stream(lines, where)
    nx, ny, nz = s.ints(3)
    geom = dict(nx=nx, ny=ny, nz=nz)
    geom["x_size"], geom["x_div"] = s.reals(nx), s.ints(nx)
    geom["y_size"], geom["y_div"] = s.reals(ny), s.ints(ny)
    geom["z_size"], geom["z_div"] = s.reals(nz), s.ints(nz)
    (n_planar,) = s.ints(1)
    geom["planar_of_layer"] = s.ints(nz)
    # KOMODO reads each map from j = ny down to 1: the first row is the row of
    # largest y ("north"); x runs west to east along a row.
    geom["planar"] = [[s.ints(nx) for _ in range(ny)] for _ in range(n_planar)]
    east, west, north, south, bottom, top = s.ints(6)
    geom["boundary"] = dict(east=east, west=west, north=north, south=south,
                            bottom=bottom, top=top)
    if s.rest():
        raise ValueError(f"{where}: unexpected values after the boundary line")
    return geom


def parse_crod(lines, where, nx, ny, nmat, ng):
    s = Stream(lines, where)
    nb, nstep = s.ints(2)
    pos0, step = s.reals(2)
    steps = s.reals(nb)
    bank_map = [s.ints(nx) for _ in range(ny)]
    table = parse_table(s, nmat, ng)
    return dict(n_banks=nb, max_steps=nstep, zero_step_position=pos0, step=step,
                bank_steps=steps, bank_map=bank_map, table=table)


def parse_feedback(lines, where, nmat, ng, n_head):
    s = Stream(lines, where)
    head = s.reals(n_head)
    return dict(head=head, table=parse_table(s, nmat, ng))


def parse_ther(lines, where):
    s = Stream(lines, where)
    (percent,) = s.reals(1)
    (power,) = s.reals(1)
    tin, flow = s.reals(2)
    rf, gap, clad, pitch = s.reals(4)
    pins, tubes = s.ints(2)
    (direct,) = s.reals(1)
    return dict(percent_power=percent, power=power, inlet_temperature=tin,
                assembly_mass_flow=flow, fuel_radius=rf, gap_width=gap,
                clad_thickness=clad, pin_pitch=pitch, fuel_pins=pins,
                guide_tubes=tubes, direct_fraction=direct)


def parse_ejct(lines, where, nb, ng, n_families=6):
    s = Stream(lines, where)
    banks = [s.reals(3) for _ in range(nb)]
    total, dt1, switch, dt2 = s.reals(4)
    beta, decay = s.reals(n_families), s.reals(n_families)
    velocity = s.reals(ng)
    return dict(banks=[dict(final_steps=b[0], start=b[1], speed=b[2]) for b in banks],
                time=dict(total=total, first_step=dt1, switch=switch, second_step=dt2),
                beta=beta, decay=decay, velocity=velocity)


def parse_case(path, static_dir):
    cards, sources = read_cards(path, static_dir)
    where = os.path.basename(path)
    out = dict(mode=cards["MODE"][0], title=" / ".join(cards.get("CASE", [])),
               card_source=sources)
    out["xsec"] = parse_xsec(cards["XSEC"], f"{where} %XSEC")
    ng, nmat = out["xsec"]["groups"], out["xsec"]["compositions"]
    out["geom"] = parse_geom(cards["GEOM"], f"{where} %GEOM")
    nx, ny = out["geom"]["nx"], out["geom"]["ny"]
    out["crod"] = parse_crod(cards["CROD"], f"{where} %CROD", nx, ny, nmat, ng)
    if "BCON" in cards:
        out["boron"] = parse_feedback(cards["BCON"], f"{where} %BCON", nmat, ng, 2)
        out["boron_card"] = "BCON"
    else:
        out["boron"] = parse_feedback(cards["CBCS"], f"{where} %CBCS", nmat, ng, 1)
        out["boron_card"] = "CBCS"
    out["ftem"] = parse_feedback(cards["FTEM"], f"{where} %FTEM", nmat, ng, 2)
    out["mtem"] = parse_feedback(cards["MTEM"], f"{where} %MTEM", nmat, ng, 2)
    out["cden"] = parse_feedback(cards["CDEN"], f"{where} %CDEN", nmat, ng, 2)
    out["ther"] = parse_ther(cards["THER"], f"{where} %THER")
    if "EJCT" in cards:
        out["ejct"] = parse_ejct(cards["EJCT"], f"{where} %EJCT",
                                 out["crod"]["n_banks"], ng)
    out["other_cards"] = sorted(set(cards) - {"MODE", "CASE", "XSEC", "GEOM", "CROD",
                                               "BCON", "CBCS", "FTEM", "MTEM", "CDEN",
                                               "THER", "EJCT"})
    return out


# ---------------------------------------------------------------- checks

def same(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def describe(a, b, path=""):
    """Leaves at which two nested structures differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                out.append(f"{path}{key}: only in one")
            else:
                out.extend(describe(a[key], b[key], f"{path}{key}."))
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path[:-1]}: lengths {len(a)} and {len(b)}"]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out.extend(describe(x, y, f"{path}{i}."))
        return out
    return [] if a == b else [f"{path[:-1]}: {a} against {b}"]


def cross_check(static, transient, coarse):
    """Every difference between the inputs, as sentences; and what agrees."""
    identical, differences = [], []

    def compare(label, a, b, keys, sink_same=True):
        for key in keys:
            d = describe(a[key], b[key])
            if d:
                differences.append(f"{label}, {key}: " + "; ".join(d[:12])
                                   + (f"; and {len(d) - 12} more" if len(d) > 12 else ""))
            elif sink_same:
                identical.append(f"{label}, {key}")

    quarter = ("A1", "A2", "B1", "B2")
    # 1. static against transient, case by case
    for case in CASES:
        s, t = static[case], transient[case]
        compare(f"{case} static against transient", s, t, ("xsec", "geom", "ftem", "mtem",
                                                           "cden"))
        compare(f"{case} static against transient, rod card", s["crod"], t["crod"],
                ("n_banks", "max_steps", "zero_step_position", "step", "bank_steps",
                 "bank_map", "table"))
        compare(f"{case} static against transient, boron derivatives", s["boron"],
                t["boron"], ("table",))
        if s["boron"]["head"][-1] != t["boron"]["head"][-1]:
            differences.append(f"{case}: boron reference {s['boron']['head'][-1]} (static) "
                               f"against {t['boron']['head'][-1]} (transient)")
        differences.append(
            f"{case}: the static input searches the critical boron (%CBCS, reference "
            f"{s['boron']['head'][0]} ppm); the transient input fixes it (%BCON) at "
            f"{t['boron']['head'][0]} ppm")
        compare(f"{case} static against transient, thermal card", s["ther"], t["ther"],
                tuple(s["ther"]))
    # 2. the cases against each other
    for group, names in (("static", static), ("transient", transient)):
        ref = names["A1"]
        for case in CASES[1:]:
            compare(f"{group} {case} against {group} A1", names[case], ref,
                    ("xsec", "ftem", "mtem", "cden"), sink_same=False)
            compare(f"{group} {case} against {group} A1, boron derivatives",
                    names[case]["boron"], ref["boron"], ("table",), sink_same=False)
            compare(f"{group} {case} against {group} A1, rod increments",
                    names[case]["crod"], ref["crod"],
                    ("max_steps", "zero_step_position", "step", "table"), sink_same=False)
            th_a, th_b = dict(names[case]["ther"]), dict(ref["ther"])
            for key in ("percent_power", "power"):
                th_a.pop(key), th_b.pop(key)
            if not same(th_a, th_b):
                differences.append(f"{group} {case} against A1, thermal card: "
                                   + "; ".join(describe(th_a, th_b)))
            if case in quarter:
                compare(f"{group} {case} against {group} A1", names[case], ref, ("geom",),
                        sink_same=False)
                compare(f"{group} {case} against {group} A1, bank map",
                        names[case]["crod"], ref["crod"], ("bank_map",), sink_same=False)
        compare(f"{group} C2 against {group} C1", names["C2"], names["C1"], ("geom",),
                sink_same=False)
        compare(f"{group} C2 against {group} C1, bank map", names["C2"]["crod"],
                names["C1"]["crod"], ("bank_map",), sink_same=False)
        identical.append(f"{group}: cross sections, feedback derivatives, rod increments, "
                         "rod geometry and thermal card (percent power and power apart) "
                         "of all six cases, unless listed as a difference")
    kin = [json.dumps({k: transient[c]["ejct"][k] for k in ("beta", "decay", "velocity")},
                      sort_keys=True) for c in CASES]
    if len(set(kin)) == 1:
        identical.append("transient: delayed-neutron data and velocities of all six cases")
    else:
        differences.append("transient: kinetics data differ between cases")
    # 3. the half core against the quarter core (maps mirrored about the centre column)
    q, h = static["A1"]["geom"], static["C1"]["geom"]
    centre = (h["nx"] - 1) // 2
    for p, (qm, hm) in enumerate(zip(q["planar"], h["planar"]), 1):
        east = [row[centre:] for row in hm]
        west = [row[centre::-1] for row in hm]
        if east != qm:
            differences.append(f"planar map {p}: east half of the half core differs from "
                               "the quarter core")
        elif west != qm:
            differences.append(f"planar map {p}: half core not mirror symmetric")
        else:
            identical.append(f"planar map {p}: both halves of the half-core map equal the "
                             "quarter-core map")
    qb, hb = static["A1"]["crod"]["bank_map"], static["C1"]["crod"]["bank_map"]
    cells = []
    for j, row in enumerate(hb):
        for i in range(centre + 1):
            for side, col in (("east", centre + i), ("west", centre - i)):
                if row[col] != qb[j][i]:
                    cells.append(f"row {j + 1} from north, {i} assemblies {side} of the "
                                 f"centre: bank {row[col]} against {qb[j][i]}")
    differences.append("bank map, half core against quarter core: "
                       + ("; ".join(cells) if cells else "none")
                       + " (bank 8 of the half core is the single ejected rod of series C)")
    for key in ("z_size", "z_div", "planar_of_layer"):
        if q[key] != h[key]:
            differences.append(f"geometry {key}: quarter and half core differ")
    # 4. the coarse variant
    d = describe(transient["A1"], coarse)
    differences.append("transient A1t_coarse against A1t: " + ("; ".join(d) if d else "none"))
    # 5. cards that are not transcribed
    for group, names in (("static", static), ("transient", transient)):
        for case in CASES:
            extra = names[case]["other_cards"]
            if extra:
                identical.append(f"{group} {case}: cards not transcribed (solver controls "
                                 f"and output): {', '.join('%' + e for e in extra)}")
    return identical, differences


def check_source(src):
    """Check the hand-written constants against KOMODO's source text."""
    texts, hashes = {}, {}
    for name in ("mod_th.f90", "mod_io.f90", "mod_xsec.f90"):
        path = os.path.join(src, name)
        with open(path, encoding="utf-8", errors="replace") as f:
            texts[name] = f.read()
        hashes[name] = sha256(path)
    missing = []
    for entry in SOURCE_CONSTANTS + SOURCE_LAWS:
        if not re.search(entry[1], texts[entry[0]]):
            missing.append(f"{entry[0]}: {entry[2]}")
    for name, pattern, meaning in SOURCE_FORMULAS:
        if not re.search(pattern, texts[name]):
            missing.append(f"{name}: {meaning}")
    if missing:
        raise SystemExit("KOMODO source does not contain: " + "; ".join(missing))
    table = {}
    for i, j, value in re.findall(r"stab\((\d+),\s*(\d+)\)\s*=\s*([0-9.eE+-]+)",
                                  texts["mod_io.f90"]):
        table[(int(i), int(j))] = float(value)
    rows = max(i for i, _ in table)
    steam = [[table[(i, j)] for j in range(1, 7)] for i in range(1, rows + 1)]
    return hashes, steam


# ---------------------------------------------------------------- output

def compact(obj, indent=0):
    """JSON with dictionaries indented and lists of numbers on one line."""
    pad = " " * indent
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        items = [f'{pad} {json.dumps(k)}: {compact(v, indent + 1)}' for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(obj, list):
        flat = all(not isinstance(v, (dict, list)) for v in obj)
        if flat:
            return json.dumps(obj)
        if all(isinstance(v, list) and all(not isinstance(w, (dict, list)) for w in v)
               for v in obj):
            rows = [f"{pad} {json.dumps(v)}" for v in obj]
            return "[\n" + ",\n".join(rows) + "\n" + pad + "]"
        items = [f"{pad} {compact(v, indent + 1)}" for v in obj]
        return "[\n" + ",\n".join(items) + "\n" + pad + "]"
    return json.dumps(obj)


def build(root, src=None):
    static_dir = os.path.join(root, "static")
    transient_dir = os.path.join(root, "transient")
    static = {c: parse_case(os.path.join(static_dir, c), static_dir) for c in CASES}
    transient = {c: parse_case(os.path.join(transient_dir, c + "t"), static_dir)
                 for c in CASES}
    coarse = parse_case(os.path.join(transient_dir, "A1t_coarse"), static_dir)
    identical, differences = cross_check(static, transient, coarse)

    files = {}
    for sub, names in (("static", CASES + STATIC_SHARED),
                       ("transient", tuple(c + "t" for c in CASES) + ("A1t_coarse",))):
        for name in names:
            files[f"{sub}/{name}"] = sha256(os.path.join(root, sub, name))
    sums = os.path.join(root, "SHA256SUMS")
    sums_checked = False
    if os.path.exists(sums):
        with open(sums, encoding="utf-8") as f:
            listed = dict(reversed(line.split()) for line in f if line.strip())
        bad = [k for k, v in files.items() if listed.get(k) != v]
        if bad:
            raise SystemExit("SHA256SUMS disagrees for: " + ", ".join(bad))
        sums_checked = True

    ref = transient["A1"]
    ng, nmat = ref["xsec"]["groups"], ref["xsec"]["compositions"]

    def feedback(key, unit, formula, head_names):
        card = ref[key]
        out = dict(unit=unit, formula=formula)
        out["reference"] = card["head"][-1]
        if len(head_names) == 2:
            out[head_names[0]] = card["head"][0]
        out["table"] = card["table"]
        return out

    def geometry(case):
        g = dict(static[case]["geom"])
        crod = static[case]["crod"]
        g["n_banks"] = crod["n_banks"]
        g["bank_map"] = crod["bank_map"]
        return g

    cases = {}
    for c in CASES:
        s, t = static[c], transient[c]
        moved = [(i + 1, b) for i, b in enumerate(t["ejct"]["banks"]) if b["speed"] != 0.0]
        if len(moved) != 1:
            raise SystemExit(f"{c}: expected one moving bank, found {len(moved)}")
        bank, move = moved[0]
        for i, b in enumerate(t["ejct"]["banks"]):
            if b["speed"] == 0.0 and b["final_steps"] != t["crod"]["bank_steps"][i]:
                raise SystemExit(f"{c}: bank {i + 1} has no speed but a new position")
        cases[c] = dict(
            geometry="half" if c.startswith("C") else "quarter",
            bank_steps=t["crod"]["bank_steps"],
            percent_power=t["ther"]["percent_power"],
            model_power=t["ther"]["power"],
            komodo_boron=t["boron"]["head"][0],
            ejected_bank=bank,
            ejection=dict(final_steps=move["final_steps"], start=move["start"],
                          speed=move["speed"]),
            komodo_time_steps=t["ejct"]["time"],
        )

    thermal = {k: v for k, v in ref["ther"].items() if k not in ("percent_power", "power")}
    data = dict(
        name="neacrp_pwr",
        description=("NEACRP 3-D PWR rod-ejection benchmark, cases A1 A2 B1 B2 C1 C2: "
                     "the numbers of the sample inputs of KOMODO, transcribed by "
                     "tools/neacrp_from_komodo.py. Do not edit by hand."),
        provenance=dict(
            benchmark=REPORT,
            repository=REPOSITORY, tree=TREE, licence=LICENCE,
            static_path=STATIC_PATH, transient_path=TRANSIENT_PATH,
            files_sha256=files, sha256sums_file_checked=sums_checked,
            note=("KOMODO's inputs are its author's transcription of the benchmark "
                  "report; the report itself was not available when this file was made"),
        ),
        units=dict(
            lengths="cm (thermal card: m)",
            cross_sections="1/cm; sigtr is the transport cross section, D = 1/(3 sigtr)",
            kappa_sigf="J/cm (energy released per unit flux and length)",
            sigs="sigs[g][h]: scattering from group g+1 to group h+1, 1/cm",
            table_rows=("table[composition][group] = [sigtr, siga, nu_sigf, kappa_sigf, "
                        "sigs to group 1, sigs to group 2]; the base table has chi "
                        "after kappa_sigf"),
            boron="ppm", temperatures="K", coolant_density="g/cm^3",
            rod_positions="steps; tip height above the model bottom = "
                          "zero_step_position + steps * step (cm)",
            time="s", velocity="cm/s", decay="1/s", power="W",
            maps=("first row = row of largest y in KOMODO (north), entries west to "
                  "east; 0 = outside the model"),
            boundary="0 zero flux, 1 zero incoming current, 2 reflective",
        ),
        groups=ng, compositions=nmat,
        xs=dict(
            order=("base, + boron, + fuel temperature, + moderator temperature, "
                   "+ coolant density, + rod increment * rodded fraction; in rodded "
                   "columns negative siga, nu_sigf, kappa_sigf and sigs are then set "
                   "to zero; D = 1/(3 sigtr), removal = siga + out-scatter"),
            base=ref["xsec"]["table"],
            rod=dict(unit="1/cm (kappa_sigf: J/cm), for a fully rodded node",
                     table=ref["crod"]["table"]),
            boron=feedback("boron", "per ppm", "+ c (B - reference)", ("value",))
            | dict(reference=ref["boron"]["head"][-1]),
            fuel_temperature=feedback("ftem", "per sqrt(K)",
                                      "+ f (sqrt(Tf) - sqrt(reference))",
                                      ("no_feedback_value", "reference")),
            moderator_temperature=feedback("mtem", "per K", "+ m (Tm - reference)",
                                           ("no_feedback_value", "reference")),
            coolant_density=feedback("cden", "per g/cm^3", "+ l (rho - reference)",
                                     ("no_feedback_value", "reference")),
        ),
        geometry=dict(quarter=geometry("A1"), half=geometry("C1")),
        rods=dict(zero_step_position=ref["crod"]["zero_step_position"],
                  step=ref["crod"]["step"], max_steps=ref["crod"]["max_steps"]),
        cases=cases,
        kinetics=dict(beta=ref["ejct"]["beta"], decay=ref["ejct"]["decay"],
                      velocity=ref["ejct"]["velocity"]),
        thermal=dict(card=thermal,
                     card_units=dict(inlet_temperature="K", assembly_mass_flow="kg/s",
                                     fuel_radius="m", gap_width="m", clad_thickness="m",
                                     pin_pitch="m", direct_fraction="-")),
    )
    data["xs"]["boron"].pop("value", None)
    source = dict(constants={}, laws={}, checked_against_source=False)
    for _, _, key, value, unit, meaning in SOURCE_CONSTANTS:
        source["constants"][key] = dict(value=value, unit=unit, meaning=meaning)
    for name, _, key, expr, unit in SOURCE_LAWS:
        source["laws"][key] = dict(expression=expr, unit=unit, file=name)
    source["pressure"] = dict(
        value=15.5e6, unit="Pa",
        meaning="pressure of KOMODO's built-in water table (file name st155bar, "
                "comment 'steam table at 15.5 MPa'); not on the thermal card")
    if src:
        hashes, steam = check_source(src)
        source["checked_against_source"] = True
        source["source_sha256"] = hashes
        source["water_table"] = dict(
            columns=["temperature K", "density g/cm^3", "enthalpy J/kg", "Prandtl number",
                     "kinematic viscosity 1e-6 m^2/s", "conductivity W/(m K)"],
            rows=steam,
            note="KOMODO's built-in table (mod_io.f90, inp_ther), linear in enthalpy")
    data["thermal"]["komodo_source"] = source
    data["cross_check"] = dict(
        compared=("each static input against its transient input (cross sections, "
                  "geometry, feedback derivatives, rod card, thermal card); every case "
                  "against case A1 within each set; the half-core maps against the "
                  "quarter-core maps; A1t_coarse against A1t"),
        agreements=len(identical), differences=differences)
    data["_identical"] = identical
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", help="folder holding static/ and transient/")
    ap.add_argument("--komodo-src", default=None,
                    help="folder with mod_th.f90, mod_io.f90, mod_xsec.f90 (optional)")
    ap.add_argument("--output", default=None, help="JSON file to write")
    ap.add_argument("--verbose", action="store_true",
                    help="also list every comparison that agreed")
    args = ap.parse_args(argv)
    data = build(args.root, args.komodo_src)
    identical = data.pop("_identical")
    text = compact(data) + "\n"
    json.loads(text)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
    if args.verbose:
        for line in identical:
            print(" =", line)
    print(f"{len(identical)} agreements, "
          f"{len(data['cross_check']['differences'])} differences")
    for line in data["cross_check"]["differences"]:
        print(" -", line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
