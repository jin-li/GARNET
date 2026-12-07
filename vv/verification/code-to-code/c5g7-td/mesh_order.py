"""Spatial order check for the full-length traces: TD0-2 at s = 1, 2, 4 cells/pin.

Reads data/full/TD0-2_s{1,2,4}_dt0.01.json (run_full.py; all at dt 0.01 s, same
time grid), and writes
  data/mesh_order_TD0-2.json   per-time P(s), observed order, Richardson limit
  tables/mesh_order.tex        table for report.tex
  tables/mesh_order_numbers.tex  macros quoted in the text
Observed order p = log2((P2 - P1) / (P4 - P2)); Richardson limit
P_inf = P4 + (P4 - P2) / (2^p - 1); error of s = 2, 4 relative to P_inf.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CASE = "TD0-2"
TIMES = (0.01, 0.1, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0)

d = {s: json.loads((HERE / "data" / "full" / f"{CASE}_s{s}_dt0.01.json").read_text())
     for s in (1, 2, 4)}
t = np.asarray(d[4]["times"])
for s in (1, 2):
    assert np.allclose(np.asarray(d[s]["times"]), t), "time grids differ"
P = {s: np.asarray(d[s]["power"]) for s in d}
k = {s: d[s]["k0"] for s in d}

d12, d24 = P[2] - P[1], P[4] - P[2]
with np.errstate(invalid="ignore", divide="ignore"):  # t = 0: P = 1 at every s
    ratio = d12 / d24
p = np.log2(ratio)
P_inf = P[4] + d24 / (ratio - 1.0)
err2 = (P[2] - P_inf) / P_inf
err4 = (P[4] - P_inf) / P_inf
pk = float(np.log2((k[2] - k[1]) / (k[4] - k[2])))
k_inf = k[4] + (k[4] - k[2]) / (2.0 ** pk - 1.0)

rows = []
for tt in TIMES:
    i = int(np.argmin(abs(t - tt)))
    rows.append(dict(t=float(t[i]), P1=float(P[1][i]), P2=float(P[2][i]), P4=float(P[4][i]),
                     p=float(p[i]), P_inf=float(P_inf[i]),
                     err2_pct=100 * float(err2[i]), err4_pct=100 * float(err4[i])))
m = t > 0.005
summary = dict(
    case=CASE, dt=0.01,
    k0={str(s): k[s] for s in k}, k_order=pk, k_inf=k_inf,
    k_err_pcm={str(s): 1e5 * (k[s] - k_inf) for s in (2, 4)},
    order_min=float(p[m].min()), order_max=float(p[m].max()),
    max_err2_pct=100 * float(abs(err2[m]).max()), t_max_err2=float(t[m][np.argmax(abs(err2[m]))]),
    max_err4_pct=100 * float(abs(err4[m]).max()),
    err2_10s_pct=100 * float(err2[-1]), err4_10s_pct=100 * float(err4[-1]),
    wall_seconds={str(s): d[s]["wall_seconds"] for s in d},
    inners={str(s): d[s]["inners"] for s in d},
    provenance_s4=d[4]["provenance"],
    rows=rows,
)
(HERE / "data" / f"mesh_order_{CASE}.json").write_text(json.dumps(summary, indent=1))

lines = [r"\begin{tabular}{rrrrrrrr}", r"\hline",
         r"$t$ (s) & $P_{s=1}$ & $P_{s=2}$ & $P_{s=4}$ & $p$ & $P_\infty$ & "
         r"err $s{=}2$ (\%) & err $s{=}4$ (\%) \\", r"\hline"]
for r in rows:
    lines.append(f"{r['t']:.2f} & {r['P1']:.4f} & {r['P2']:.4f} & {r['P4']:.4f} & {r['p']:.2f} & "
                 f"{r['P_inf']:.4f} & {r['err2_pct']:+.2f} & {r['err4_pct']:+.2f} \\\\")
lines += [r"\hline",
          f"$k_0$ & {k[1]:.6f} & {k[2]:.6f} & {k[4]:.6f} & {pk:.2f} & {k_inf:.6f} & "
          f"{1e5 * (k[2] - k_inf):+.0f} pcm & {1e5 * (k[4] - k_inf):+.0f} pcm \\\\",
          r"\hline", r"\end{tabular}"]
(HERE / "tables" / "mesh_order.tex").write_text("\n".join(lines) + "\n")

S = summary
mac = {
    "moOrderMin": f"{S['order_min']:.2f}", "moOrderMax": f"{S['order_max']:.2f}",
    "moKOrder": f"{pk:.2f}",
    "moErrTwo": f"{S['max_err2_pct']:.1f}", "moErrFour": f"{S['max_err4_pct']:.1f}",
    "moErrTwoT": f"{S['t_max_err2']:.0f}",
    "moErrTwoEnd": f"{abs(S['err2_10s_pct']):.1f}", "moErrFourEnd": f"{abs(S['err4_10s_pct']):.2f}",
    "moKErrTwo": f"{abs(S['k_err_pcm']['2']):.0f}", "moKErrFour": f"{abs(S['k_err_pcm']['4']):.0f}",
    "moWallFour": f"{d[4]['wall_seconds'] / 3600:.1f}",
}
(HERE / "tables" / "mesh_order_numbers.tex").write_text(
    "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
print(json.dumps({k: v for k, v in S.items() if k not in ("rows", "provenance_s4")}, indent=1))
