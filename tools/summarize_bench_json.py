"""Print one line per benchmark result JSON (bench_takeda / bench_2d1d_hpmr /
bench_c5g7_3d, and assess_garnet_vs_femffusion: sweeps = inners, cells = CMFD blocks,
peak = the larger of host RSS and the CuPy pool).

    python tools/summarize_bench_json.py [--times] DIR_OR_FILE [...]

Columns: file stem, k, dk vs reference (pcm, Takeda only), converged, outers,
sweeps, CMFD cells, solve time (s), CMFD time (s), peak memory (MB).
``--times``: instead of memory, the component times (s): planes (within-group
solves), current sweeps, nodal, CMFD assembly, CMFD eigensolve.
``--fields=a,b,c``: instead, the file stem and those raw JSON fields.
"""

import json
import sys
from pathlib import Path


def rows(paths):
    for arg in paths:
        p = Path(arg)
        files = sorted(p.glob("*.json")) if p.is_dir() else [p]
        for f in files:
            yield f.stem, json.loads(f.read_text())


def main():
    args = sys.argv[1:]
    fields = [a.split("=", 1)[1].split(",") for a in args if a.startswith("--fields=")]
    args = [a for a in args if not a.startswith("--fields=")]
    if fields:
        # --fields=a,b,c: the stem and those raw fields (JSON), one line per file
        for stem, d in rows(args):
            print(stem, json.dumps({f: d.get(f) for f in fields[0]}, default=str))
        return
    times = "--times" in args
    args = [a for a in args if a != "--times"]
    tail = (f"{'planes':>7s} {'cursw':>7s} {'nodal':>7s} {'asm':>6s} {'cmfd':>7s}" if times
            else f"{'cmfd_s':>8s} {'peak_mb':>8s}")
    print(f"{'result':70s} {'k':>10s} {'dk_pcm':>8s} {'conv':>5s} {'outers':>6s} "
          f"{'sweeps':>6s} {'cells':>7s} {'solve_s':>8s} " + tail)
    for stem, d in rows(args):
        dk = d.get("dk_pcm")
        t = d.get("timings", {})
        if "counters" in d:
            # assess_garnet_vs_femffusion.py layout: counters and times nested, no peak_mb
            c = d["counters"]
            mem = d.get("memory", {})
            d = dict(d, outers=c["outers"], sweeps=c.get("inners", 0),
                     cmfd_cells=d.get("args", {}).get("cmfd_blocks", ""), solve_s=t["solve"],
                     peak_mb=max(mem.get("max_rss_bytes", 0),
                                 mem.get("gpu_pool_bytes", 0)) / 2**20)
            t = dict(t, cmfd_power=t.get("cmfd"))
        if times:
            rest = " ".join(f"{t.get(k, 0.0):7.1f}" for k in
                            ("planes", "current_sweeps", "nodal", "cmfd_assembly", "cmfd_power"))
        else:
            cmfd_s = t.get("cmfd_power")
            rest = (f"{'' if cmfd_s is None else f'{cmfd_s:8.1f}':>8s} "
                    f"{d.get('peak_mb', 0):8.0f}")
        print(f"{stem[:70]:70s} {d['k']:10.6f} "
              f"{'' if dk is None else f'{dk:8.1f}':>8s} "
              f"{str(d['converged']):>5s} {d['outers']:6d} {d.get('sweeps', 0):6d} "
              f"{str(d.get('cmfd_cells', '')):>7s} {d['solve_s']:8.1f} " + rest)


if __name__ == "__main__":
    main()
