"""Figures, tables and numbers of the automatic BDF order-selection record (audit O15).

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py

Reads only order-selection.json (written by ramp_record.py, hpmr.py, lra.py);
nothing is recomputed. HP-MR errors are computed here from the stored power
histories, as the setup block defines them.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vv-common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
D = json.loads((R.root / "order-selection.json").read_text())
ENV = D["environment"]
CODE = {"before": "before O15", "noramp": "O15 without ramp", "after": "O15 (kept)"}


def oc(orders, nmax=5):
    o = np.asarray(orders, int)
    return [int(np.sum(o == q)) for q in range(1, nmax + 1)]


# ---------------------------------------------------------------- ramp
RAMP = D["ramp"]
RT = (1e-3, 1e-4, 1e-5, 1e-7)


def ramp(code, scheme, auto, rtol):
    return next(r for r in RAMP if r["code"] == code and r["scheme"] == scheme
                and r["automatic_order"] == auto and r["rtol"] == rtol)


rows = []
for rtol in RT:
    variants = [("before", "bdf5", True, "auto BDF5, before")]
    variants += [("after", f"bdf{q}", False, f"fixed BDF{q}") for q in range(1, 6)]
    variants += [("after", "bdf5", True, "auto BDF5, after")]
    for i, (code, sch, auto, lab) in enumerate(variants):
        r = ramp(code, sch, auto, rtol)
        rows.append([vv.e(rtol, 0) if i == 0 else "", lab, f"{r['steps']}", f"{r['rejected']}",
                     vv.e(r["final_power_error"], 2), " / ".join(str(c) for c in oc(r["orders"]))])
R.table("ramp.tex", "|r|l|r|r|r|l|",
        ["rtol", "variant", "steps", "rej.", "final $P$ err.", "steps at order 1/2/3/4/5"], rows,
        size="\\small")

# ---------------------------------------------------------------- HP-MR
HP = D["hpmr"]
REF = next(r for r in HP if r["label"] == "reference")
rt, rp = np.array(REF["times"]), np.array(REF["power"])


def hp_err(r):
    t, p = np.array(r["times"]), np.array(r["power"])
    return float(np.max(np.abs(p / np.interp(t, rt, rp) - 1)))


rows = []
for rtol in (1e-3, 1e-4):
    first = True
    for r in [x for x in HP if x["rtol"] == rtol]:
        lab = {"BE": "backward Euler", "fixed3": "fixed BDF3", "fixed5": "fixed BDF5",
               "auto": f"auto BDF5, {CODE[r['code']]}"}[r["label"]]
        rows.append([vv.e(rtol, 0) if first else "", lab, f"{r['steps']}", f"{r['rejected']}",
                     vv.e(hp_err(r), 2), f"{r['inner']}", f"{r['seconds']:.1f}",
                     " / ".join(str(c) for c in oc(r["orders"]))])
        first = False
R.table("hpmr.tex", "|r|l|r|r|r|r|r|l|",
        ["rtol", "variant", "steps", "rej.", "max $P$ err.", "inner its.", "CPU (s)",
         "order 1/2/3/4/5"], rows, size="\\small")

# ------------------------------------------------------------------ LRA
rows = []
for rtol in (1e-3, 1e-4, 1e-5):
    first = True
    for code in ("before", "noramp", "after"):
        r = next(x for x in D["lra"] if x["code"] == code and x["rtol"] == rtol)
        rows.append([vv.e(rtol, 0) if first else "", CODE[code], f"{r['steps']}", f"{r['rejected']}",
                     f"{r['switches']}", " / ".join(str(c) for c in r["orders"]),
                     vv.e(r["peak_err"], 1), vv.e(r["P3_err"], 1), vv.e(r["T3_err"], 1),
                     f"{r['seconds']:.1f}"])
        first = False
R.table("lra.tex", "|r|l|r|r|r|l|r|r|r|r|",
        ["rtol", "code", "steps", "rej.", "switches", "order 1/2/3/4/5", "peak $P$ err.",
         "$P$(3 s) err.", "$T$(3 s) err.", "CPU (s)"], rows, size="\\footnotesize")

# --------------------------------------------------------------- numbers
b, a = ramp("before", "bdf5", True, 1e-3), ramp("after", "bdf5", True, 1e-3)
R.number("rampBefore", f"{b['steps']} / {b['rejected']}, {vv.e(b['final_power_error'], 1)}")
R.number("rampAfter", f"{a['steps']} / {a['rejected']}, {vv.e(a['final_power_error'], 1)}")
hb = next(r for r in HP if r["label"] == "auto" and r["code"] == "before" and r["rtol"] == 1e-4)
ha = next(r for r in HP if r["label"] == "auto" and r["code"] == "after" and r["rtol"] == 1e-4)
R.number("hpInnerSave", f"{100 * (1 - ha['inner'] / hb['inner']):.0f}")
R.number("refSteps", REF["steps"])
R.number("runDate", ENV["date"])
R.number("runHost", ENV["host"])
R.write_numbers()

# --------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.6))
ax = axs[0]
for q in range(1, 6):
    rs = [ramp("after", f"bdf{q}", False, t) for t in RT]
    ax.loglog([r["steps"] for r in rs], [r["final_power_error"] for r in rs], "o-", ms=4,
              color=vv.CYCLE[q - 1], label=f"fixed BDF{q}")
for code, mk, c in (("before", "x--", "k"), ("after", "*-", "k")):
    rs = [ramp(code, "bdf5", True, t) for t in RT]
    ax.loglog([r["steps"] for r in rs], [r["final_power_error"] for r in rs], mk, color=c, ms=7,
              label=f"auto BDF5, {CODE[code]}")
ax.set(xlabel="accepted steps", ylabel="final relative power error",
       title="Exact-reference ramp (rtol $10^{-3}$ to $10^{-7}$)")
ax.legend(fontsize=6.5)
ax = axs[1]
for code, c in (("before", vv.C["grey"]), ("noramp", vv.C["blue"]), ("after", vv.C["red"])):
    rs = [x for x in HP if x["label"] == "auto" and x["code"] == code]
    ax.plot([r["inner"] for r in rs], [hp_err(r) for r in rs], "o-", color=c,
            label=f"auto BDF5, {CODE[code]}")
for lab, mk in (("BE", "s"), ("fixed3", "^"), ("fixed5", "v")):
    rs = [x for x in HP if x["label"] == lab]
    ax.plot([r["inner"] for r in rs], [hp_err(r) for r in rs], mk + ":", color="0.3", mfc="white",
            label={"BE": "backward Euler", "fixed3": "fixed BDF3", "fixed5": "fixed BDF5"}[lab])
ax.set(xscale="log", yscale="log", xlabel="inner iterations", ylabel="max relative power error",
       title="HP-MR 2D, 11 groups, slow drum ramp (rtol $10^{-3}$, $10^{-4}$)")
ax.legend(fontsize=6.5)
R.save_fig(fig, "error_work")

fig, axs = plt.subplots(1, 3, figsize=(10.0, 2.9), sharey=True)
for ax, code in zip(axs, ("before", "noramp", "after")):
    x = np.arange(1, 6)
    for k, rtol in enumerate((1e-3, 1e-4, 1e-5)):
        r = next(y for y in D["lra"] if y["code"] == code and y["rtol"] == rtol)
        ax.bar(x + (k - 1) * 0.27, np.array(r["orders"]) / r["steps"], 0.27, label=f"rtol {rtol:.0e}")
    ax.set(xlabel="BDF order", title=f"LRA-2D, {CODE[code]}", xticks=x)
axs[0].set_ylabel("fraction of accepted steps")
axs[0].legend(fontsize=6.5)
R.save_fig(fig, "lra_orders")
print("figures and tables written")
