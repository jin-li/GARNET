"""A coupled face velocity across real preCICE (added 2026-12-26; design:
results/code-review-2026-12-15/velocity/DESIGN.md, step 7).

Run in the environment that has pyprecice (skipped elsewhere):

    envs/precice/bin/python -m pytest tests/benchmarks/test_precice_face_velocity.py

Two participants in separate processes, serial-explicit, three windows:

* "Fluid", a stand-in for a flow code on GARNET's mesh: it provides its face
  centres in its own (permuted) order and writes a vector face velocity per
  window; it reads GARNET's power on its own cell mesh.
* "GARNET": Model.precice_participant with face_reads on the face mesh it
  provides, mapped nearest-neighbour from "Fluid-Faces", which it also
  receives with api-access="true" for the coincidence gate.

Asserted: the face input reaches the stepper as GARNET's flat face vector
bit for bit (the mapping is a copy at coincident points), and a flow-code
mesh shifted by 3e-6 of a cell is refused by the gate, not mapped.
preCICE 3.5.0's just-in-time mapping (map_and_read_data) is experimental
API (it needs <precice-configuration experimental="true">), so GARNET reads
on a provided mesh instead (FIX_NOTES vf-1).

Broken on purpose (vf-7): the coincidence gate disabled -> the shifted run
is not refused.
"""

import os
import subprocess
import sys

import pytest

precice = pytest.importorskip("precice")

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CONFIG = """<?xml version="1.0" encoding="UTF-8" ?>
<precice-configuration>
  <log enabled="1"><sink filter="%Severity% > warning" /></log>
  <data:vector name="FaceVelocity" waveform-degree="0" />
  <data:scalar name="Power" waveform-degree="0" />
  <mesh name="Fluid-Faces" dimensions="3"><use-data name="FaceVelocity" /></mesh>
  <mesh name="GARNET-Faces" dimensions="3"><use-data name="FaceVelocity" /></mesh>
  <mesh name="GARNET-Cells" dimensions="3"><use-data name="Power" /></mesh>
  <mesh name="Fluid-Cells" dimensions="3"><use-data name="Power" /></mesh>
  <participant name="Fluid">
    <provide-mesh name="Fluid-Faces" />
    <provide-mesh name="Fluid-Cells" />
    <receive-mesh name="GARNET-Cells" from="GARNET" />
    <write-data name="FaceVelocity" mesh="Fluid-Faces" />
    <read-data name="Power" mesh="Fluid-Cells" />
    <mapping:nearest-neighbor direction="read" from="GARNET-Cells" to="Fluid-Cells"
                              constraint="consistent" />
  </participant>
  <participant name="GARNET">
    <provide-mesh name="GARNET-Faces" />
    <provide-mesh name="GARNET-Cells" />
    <receive-mesh name="Fluid-Faces" from="Fluid" api-access="true" />
    <read-data name="FaceVelocity" mesh="GARNET-Faces" />
    <write-data name="Power" mesh="GARNET-Cells" />
    <mapping:nearest-neighbor direction="read" from="Fluid-Faces" to="GARNET-Faces"
                              constraint="consistent" />
  </participant>
  <m2n:sockets acceptor="Fluid" connector="GARNET" exchange-directory="." />
  <coupling-scheme:serial-explicit>
    <participants first="Fluid" second="GARNET" />
    <max-time-windows value="3" />
    <time-window-size value="0.1" />
    <exchange data="FaceVelocity" mesh="Fluid-Faces" from="Fluid" to="GARNET"
              substeps="false" />
    <exchange data="Power" mesh="GARNET-Cells" from="GARNET" to="Fluid" substeps="false" />
  </coupling-scheme:serial-explicit>
</precice-configuration>
"""

COMMON = """
import os, sys
import numpy as np
import precice
from garnet import Kinetics, Material, Model
from garnet.coupling import cell_centroids
from garnet.precursor_drift import coupled_flow

SALT = Material(name="salt", diffusion=[1.4, 0.4], sigma_a=[0.010, 0.080],
                nu_sigma_f=[0.0062, 0.130], sigma_s=[[0.0, 0.018], [0.0, 0.0]],
                chi=[1.0, 0.0])
KIN2 = Kinetics(velocities=[1e7, 2e5], beta=[0.0012, 0.0024], decay=[0.08, 1.2],
                chi_delayed=[1.0, 0.0])
model = (Model(size=(20.0, 20.0), cells=(4, 4)).fill(SALT).set_boundary("vacuum")
         .set_kinetics(KIN2))
geo = model.face_geometry()
SPEEDS = (10.0, 12.0, 14.0)
mode = sys.argv[1]
"""

FLUID = COMMON + """
perm = np.random.default_rng(9).permutation(geo.size)
faces = geo.centroids[perm].copy()
if mode == "shifted":
    faces[0, 1] += 3e-6 * 5.0
p = precice.Participant("Fluid", "config.xml", 0, 1)
fids = p.set_mesh_vertices("Fluid-Faces", faces)
cids = p.set_mesh_vertices("Fluid-Cells", cell_centroids(model.grid))
p.initialize()
w = 0
while p.is_coupling_ongoing():
    dt = p.get_max_time_step_size()
    p.read_data("Fluid-Cells", "Power", cids, dt)
    p.write_data("Fluid-Faces", "FaceVelocity", fids,
                 np.tile([SPEEDS[w], 0.0, 0.0], (geo.size, 1)))
    p.advance(dt)
    w += 1
p.finalize()
print("FLUID DONE", w)
"""

GARNET = COMMON + """
stepper = model.stepper(0.3, 0.1, device="cpu", with_inputs=True, tol_step=1e-9,
                        precursor_flow=coupled_flow(model.grid, "face_u", location="face"))
p = precice.Participant("GARNET", "config.xml", 0, 1)
adapter = model.precice_participant(p, stepper, mesh="GARNET-Cells",
                                    face_reads={"FaceVelocity": "face_u"},
                                    face_mesh="GARNET-Faces", host_face_mesh="Fluid-Faces")
try:
    adapter.run()
except ValueError as err:
    print("REFUSED", err, flush=True)
    os._exit(3)
want = np.zeros(geo.size)
want[geo.offsets[0]:geo.offsets[1]] = SPEEDS[-1]
exact = np.array_equal(stepper.inputs["face_u"], want)
print("RESULT", "OK" if exact else "MISMATCH", "time", stepper.time, flush=True)
"""


def _run(tmp_path, mode, timeout=900):
    (tmp_path / "config.xml").write_text(CONFIG)
    (tmp_path / "fluid.py").write_text(FLUID)
    (tmp_path / "garnet_side.py").write_text(GARNET)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([REPO] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH")
                                                  else []))
    procs = {name: subprocess.Popen([sys.executable, f"{name}.py", mode], cwd=tmp_path,
                                    env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
             for name in ("fluid", "garnet_side")}
    out = {}
    try:
        out["garnet_side"] = procs["garnet_side"].communicate(timeout=timeout)[0]
    except subprocess.TimeoutExpired:                       # pragma: no cover
        for proc in procs.values():
            proc.kill()
        pytest.fail("the GARNET participant timed out")
    try:
        out["fluid"] = procs["fluid"].communicate(timeout=60)[0]
    except subprocess.TimeoutExpired:   # the partner left (a refused run): stop it
        procs["fluid"].kill()
        out["fluid"] = procs["fluid"].communicate()[0]
    return procs["garnet_side"].returncode, out


def test_face_velocity_crosses_precice_by_index(tmp_path):
    code, out = _run(tmp_path, "ok")
    assert code == 0, out["garnet_side"] + out["fluid"]
    assert "RESULT OK time 0.3" in out["garnet_side"], out["garnet_side"]
    assert "FLUID DONE 3" in out["fluid"], out["fluid"]


def test_a_shifted_flow_mesh_is_refused(tmp_path):
    code, out = _run(tmp_path, "shifted")
    assert code == 3 and "REFUSED" in out["garnet_side"], out["garnet_side"]
    assert "farther than tol" in out["garnet_side"]
