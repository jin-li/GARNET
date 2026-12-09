"""Write a preCICE configuration for the toy S_N <-> conduction coupling.

    python make_config.py OUT.xml explicit WINDOW N_WINDOWS
    python make_config.py OUT.xml implicit WINDOW N_WINDOWS [TOL [MAX_ITS]]

Same participants, meshes and mappings as the static steady configs; only the
coupling scheme block varies. Implicit windows converge on the relative
change of Temperature (no acceleration: plain Picard per window, the same
iteration the in-process tests use).
"""

import sys

HEAD = open(__file__.replace("make_config.py", "precice-config-explicit.xml")).read()
HEAD = HEAD[:HEAD.index("  <coupling-scheme:")]
HEAD = HEAD[:HEAD.index("<!--")] + HEAD[HEAD.index("-->") + 4:]   # drop the file's title comment

EXCHANGES = '''    <exchange data="Power" mesh="Neutronics-Mesh" from="Neutronics"
              to="Thermal" substeps="false" />
    <exchange data="Temperature" mesh="Neutronics-Mesh" from="Thermal"
              to="Neutronics" initialize="true" substeps="false" />
'''


def config(scheme, window, n_windows, tol=1e-11, max_its=100):
    body = (f'  <coupling-scheme:serial-{scheme}>\n'
            '    <participants first="Neutronics" second="Thermal" />\n'
            f'    <max-time-windows value="{n_windows}" />\n'
            f'    <time-window-size value="{window!r}" />\n')
    if scheme == "implicit":
        body += (f'    <max-iterations value="{max_its}" />\n'
                 '    <relative-convergence-measure data="Temperature" mesh="Neutronics-Mesh"'
                 f' limit="{tol!r}" />\n')
    body += EXCHANGES + f'  </coupling-scheme:serial-{scheme}>\n</precice-configuration>\n'
    return HEAD + body


if __name__ == "__main__":
    out, scheme, window, n = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
    extra = [float(sys.argv[5])] if len(sys.argv) > 5 else []
    extra += [int(sys.argv[6])] if len(sys.argv) > 6 else []
    with open(out, "w") as fh:
        fh.write(config(scheme, window, n, *extra))
