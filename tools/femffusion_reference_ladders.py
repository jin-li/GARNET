"""FEMFFUSION reference ladders for the V&V review queue (cluster CPU job).

    python tools/femffusion_reference_ladders.py explore --out DIR
    python tools/femffusion_reference_ladders.py vver440 --out DIR --work DIR
    python tools/femffusion_reference_ladders.py noise   --out DIR --work DIR

Common options: --femffusion DIR (checkout; default $FEMFFUSION_DIR, then
/data/user/poncet_m/FEMFFUSION, then ~/FEMFFUSION, as tests/_femffusion.py),
--binary (default <checkout>/build-release/femffusion.exe, run with the
LD_LIBRARY_PATH of its build-info.json, as tools/run_femffusion.py does),
--timeout (seconds per FEMFFUSION run, default 10800).

explore
    Read-only: FEMFFUSION commit and status, binary and build info, the files
    of examples/2D_VVER440 and test/1D_noise_SPN, every .prm there in full,
    the first lines of the stored .out files, and the lines of src/test.cc
    that mention them. Written to DIR/explore.txt.

vver440
    examples/2D_VVER440/2D_VVER440_FE3.prm -- the inferred origin of
    garnet.benchmarks.vver440.K_REFERENCE = 1.00349 -- first as shipped (only
    the output file moved: tag vver440-asis), then FE degree / refinement
    ladders with EPS_Tolerance 1e-8 (tags vver440-fe<D>-r<R>; default
    3:0,3:1,3:2,3:3,4:0,4:1,4:2,5:0,5:1, run in that order).

noise
    test/1D_noise_SPN (FEMFFUSION's 1-D two-group noise case behind
    garnet.benchmarks.femffusion_noise; the reference there is one 60-element
    solve) at N_Refinements 0, 1, 2, 3 (60, 120, 240, 480 elements), one
    problem file per variant (--variants, default diffusion,sp3):
    "diffusion" 1D_noise_diffusion.prm, "sp3" 1D_noise_sp3.prm
    (Transport_Appr = SPN) and "fsp3" 1D_noise_fsp3.prm (Full_SPN, N = 3: the
    input behind DPHI*_SP3_REF). The stored outputs of the test directory are
    copied to DIR/noise-stored/ so the refinement-0 runs can be checked
    against the output the current reference was transcribed from.

Every run copies the input directory into WORK/<tag>/ (same relative path as
in the checkout) and runs femffusion.exe there, so nothing is written into the
checkout; input paths that exist only in the checkout are made absolute.
The prm is edited line by line ("set Key = Value"; other lines, comments and
subsections kept). Each run writes DIR/<tag>.json (k, DoFs, cells, timings,
the edited prm, return code, files produced), DIR/<tag>.log (stdout, stderr)
and DIR/<tag>.out (FEMFFUSION's output file), and one line to
DIR/progress.log. A failed run does not stop the ladder; the exit status is 1
if any run failed.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_femffusion import parse_out, parse_stdout, parse_time_v  # noqa: E402

VVER_DIR = "examples/2D_VVER440"
VVER_PRM = "2D_VVER440_FE3.prm"
NOISE_DIR = "test/1D_noise_SPN"
# Problem files of the noise case (1D.dyn.prm is only the dynamic-data include
# they read; passing it as the problem file fails in deal.II's parser).
NOISE_PRMS = {"diffusion": "1D_noise_diffusion.prm", "sp3": "1D_noise_sp3.prm",
              "fsp3": "1D_noise_fsp3.prm"}
MAX_COPY = 50e6           # bytes; larger outputs stay in WORK


def find_checkout(given):
    candidates = [given, os.environ.get("FEMFFUSION_DIR"), "/data/user/poncet_m/FEMFFUSION",
                  os.path.expanduser("~/FEMFFUSION")]
    for c in candidates:
        if c and os.path.isdir(c):
            return os.path.abspath(c)
    raise SystemExit(f"no FEMFFUSION checkout among {candidates}")


def git(root, *args):
    r = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def build_info(binary):
    path = os.path.join(os.path.dirname(binary), "build-info.json")
    return json.load(open(path)) if os.path.exists(path) else {}


# --- prm editing ---------------------------------------------------------------

def prm_key(line):
    """Key of a 'set Key = Value' line, else None."""
    text = line.split("#", 1)[0].strip()
    if not text.startswith("set ") or "=" not in text:
        return None
    return text[4:].split("=", 1)[0].strip()


def prm_value(line):
    return line.split("#", 1)[0].split("=", 1)[1].strip()


def edit_prm(src, dst, overrides, checkout, workdir):
    """Copy ``src`` to ``dst`` with ``overrides`` applied; relative input paths
    that exist in the checkout but not in ``workdir`` become absolute."""
    out, seen, entries = [], set(), {}
    for line in open(src).read().splitlines():
        key = prm_key(line)
        if key is not None and key in overrides:
            line = f"set {key} = {overrides[key]}"
            seen.add(key)
        elif key is not None:
            value = prm_value(line)
            if (value and " " not in value and not os.path.isabs(value)
                    and os.path.isfile(os.path.join(checkout, value))
                    and not os.path.isfile(os.path.join(workdir, value))):
                line = f"set {key} = {os.path.join(checkout, value)}"
        if key is not None:
            entries[key] = prm_value(line)
        out.append(line)
    for key, value in overrides.items():
        if key not in seen:
            out.append(f"set {key} = {value}")
            entries[key] = str(value)
    with open(dst, "w") as fh:
        fh.write("\n".join(out) + "\n")
    return entries


# --- one run -----------------------------------------------------------------

def run_case(a, tag, case_dir, prm_name, overrides):
    workdir = os.path.join(a.work, tag)
    if os.path.exists(workdir):
        shutil.rmtree(workdir)
    shutil.copytree(os.path.join(a.checkout, case_dir), os.path.join(workdir, case_dir))
    before = {os.path.join(dp, f) for dp, _, fs in os.walk(workdir) for f in fs}
    out_file = os.path.join(workdir, f"{tag}.out")
    overrides = dict(overrides, Output_Filename=out_file)
    prm = os.path.join(workdir, case_dir, f"{tag}.prm")
    entries = edit_prm(os.path.join(a.checkout, case_dir, prm_name), prm, overrides,
                       a.checkout, workdir)

    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    ldp = a.build_info.get("ld_library_path")
    if ldp:
        env["LD_LIBRARY_PATH"] = ldp + (":" + env["LD_LIBRARY_PATH"]
                                        if env.get("LD_LIBRARY_PATH") else "")
    cmd = ["/usr/bin/time", "-v", a.binary, "-f", prm]
    print(f"=== {tag}: {' '.join(cmd)} (cwd {workdir})", flush=True)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True,
                              timeout=a.timeout)
        rc, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        rc = "timeout"
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    wall = time.perf_counter() - t0
    with open(os.path.join(a.out, f"{tag}.log"), "w") as fh:
        fh.write(stdout + "\n--- stderr ---\n" + stderr)

    rec = dict(tag=tag, case_dir=case_dir, prm=prm_name, overrides=overrides,
               prm_entries=entries, returncode=rc, wall_outer=wall,
               femffusion=a.checkout, binary=a.binary, host=platform.node(),
               date=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    try:
        rec.update(parse_stdout(stdout))
        rec["process"] = parse_time_v(stderr)
    except Exception as exc:  # noqa: BLE001 -- keep the raw log either way
        rec["parse_error"] = repr(exc)
    if os.path.exists(out_file):
        try:
            parsed = parse_out(out_file)
            if "k" in parsed:
                rec["k_stdout"], rec["k"] = rec.get("k"), parsed.pop("k")
            rec["out_sections"] = sorted(parsed)
        except Exception as exc:  # noqa: BLE001
            rec["out_parse_error"] = repr(exc)
    produced = sorted({os.path.join(dp, f) for dp, _, fs in os.walk(workdir) for f in fs}
                      - before)
    rec["produced"] = [os.path.relpath(p, workdir) for p in produced]
    for p in produced:
        if p.endswith(".out") and os.path.getsize(p) <= MAX_COPY:
            name = os.path.basename(p)
            shutil.copy(p, os.path.join(a.out, name if name.startswith(tag) else f"{tag}-{name}"))
    with open(os.path.join(a.out, f"{tag}.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    ok = rc == 0 and rec.get("k") is not None
    line = (f"{'DONE' if ok else 'FAIL'} {tag} rc={rc} k={rec.get('k')} "
            f"dofs={rec.get('dofs')} cells={rec.get('cells')} wall={wall:.1f}s")
    with open(os.path.join(a.out, "progress.log"), "a") as fh:
        fh.write(line + "\n")
    print(line, flush=True)
    return ok


# --- commands ----------------------------------------------------------------

def explore(a):
    lines = [f"checkout: {a.checkout}", git(a.checkout, "log", "-1", "--format=commit %H %ad %s",
                                            "--date=iso"),
             "# git status --short", git(a.checkout, "status", "--short"),
             f"binary: {a.binary} exists={os.path.isfile(a.binary)}",
             f"build-info: {json.dumps(a.build_info, indent=1)}"]
    for d in (VVER_DIR, NOISE_DIR):
        full = os.path.join(a.checkout, d)
        lines.append(f"\n##### {d}")
        if not os.path.isdir(full):
            lines.append("MISSING")
            continue
        for name in sorted(os.listdir(full)):
            path = os.path.join(full, name)
            lines.append(f"  {name}  {os.path.getsize(path) if os.path.isfile(path) else 'dir'}")
        for name in sorted(os.listdir(full)):
            path = os.path.join(full, name)
            if name.endswith(".prm"):
                lines += [f"\n--- {d}/{name}", open(path, errors="replace").read()]
            elif name.endswith(".out"):
                head = open(path, errors="replace").read().splitlines()[:60]
                lines += [f"\n--- {d}/{name} (first 60 lines)"] + head
    test_cc = os.path.join(a.checkout, "src", "test.cc")
    if os.path.isfile(test_cc):
        lines.append("\n##### src/test.cc lines mentioning the two cases (+/- 3)")
        src = open(test_cc, errors="replace").read().splitlines()
        hits = [i for i, l in enumerate(src)
                if "1D_noise" in l or "VVER440" in l or "VVER_440" in l]
        for i in hits:
            lines += [f"{j + 1}: {src[j]}" for j in range(max(0, i - 3), min(len(src), i + 4))]
            lines.append("...")
    path = os.path.join(a.out, "explore.txt")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {path}", flush=True)
    return True


def vver440(a):
    ok = run_case(a, "vver440-asis", VVER_DIR, VVER_PRM, {})
    for item in a.runs.split(","):
        degree, refinements = (int(x) for x in item.split(":"))
        ok &= run_case(a, f"vver440-fe{degree}-r{refinements}", VVER_DIR, VVER_PRM,
                       dict(FE_Degree=degree, N_Refinements=refinements,
                            EPS_Tolerance=a.eps))
    return ok


def noise(a):
    stored = os.path.join(a.out, "noise-stored")
    os.makedirs(stored, exist_ok=True)
    for name in sorted(os.listdir(os.path.join(a.checkout, NOISE_DIR))):
        if name.endswith(".out"):
            shutil.copy(os.path.join(a.checkout, NOISE_DIR, name), stored)
    ok = True
    for variant in a.variants.split(","):
        if variant not in NOISE_PRMS:
            raise SystemExit(f"unknown noise variant {variant} (use {sorted(NOISE_PRMS)})")
        for r in (int(x) for x in a.refinements.split(",")):
            ok &= run_case(a, f"noise-{variant}-r{r}", NOISE_DIR, NOISE_PRMS[variant],
                           dict(N_Refinements=r))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("explore", "vver440", "noise"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=None, help="scratch directory for the runs")
    ap.add_argument("--femffusion", default=None)
    ap.add_argument("--binary", default=None)
    ap.add_argument("--timeout", type=float, default=10800.0)
    ap.add_argument("--runs", default="3:0,3:1,3:2,3:3,4:0,4:1,4:2,5:0,5:1",
                    help="vver440: DEGREE:REFINEMENTS list")
    ap.add_argument("--eps", default="1e-8", help="vver440 ladder EPS_Tolerance")
    ap.add_argument("--refinements", default="0,1,2,3", help="noise: N_Refinements list")
    ap.add_argument("--variants", default="diffusion,sp3", help="noise variants")
    a = ap.parse_args()
    a.checkout = find_checkout(a.femffusion)
    a.binary = os.path.abspath(a.binary or os.path.join(a.checkout, "build-release",
                                                        "femffusion.exe"))
    a.build_info = build_info(a.binary)
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    if a.command != "explore":
        if not a.work:
            raise SystemExit("--work is required")
        a.work = os.path.abspath(a.work)
        os.makedirs(a.work, exist_ok=True)
        if not os.access(a.binary, os.X_OK):
            raise SystemExit(f"FEMFFUSION binary not executable: {a.binary}")
    ok = dict(explore=explore, vver440=vver440, noise=noise)[a.command](a)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
