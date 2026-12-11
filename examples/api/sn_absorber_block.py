"""Discrete ordinates with the model API: an absorber block in a fuel square.

A one-group 40 x 40 cm fuel square, vacuum all round, with an 8 x 8 cm black
absorber at its centre. ``steady("sn", transport=SN(...))`` solves it with
Cartesian S_N; diffusion and SP3 on the same model show what transport adds
next to a strong absorber. In a thick, homogeneous square S_N must reproduce
diffusion (the diffusion limit), the independent check of the S_N path.

V&V record: vv/verification/analytic/sn-transport (data/physics.json:
absorber block, S_N 2x8 k = 0.845458, 4x16 0.847956, diffusion 0.809924,
SP3 0.849896; diffusion limit, S_N 3x12 1.282572 against diffusion 1.282758).

    python examples/api/sn_absorber_block.py
"""

from garnet import SN, Material, Model

FUEL = Material(name="fuel", diffusion=[1.1], sigma_a=[0.012], nu_sigma_f=[0.026], sigma_s=[[0.0]])
ABSORBER = Material(name="absorber", diffusion=[0.9], sigma_a=[0.20], nu_sigma_f=[0.0],
                    sigma_s=[[0.0]])
THICK = Material(name="thick", diffusion=[1 / 3], sigma_a=[0.2], nu_sigma_f=[0.26], sigma_s=[[0.0]])
TOL = dict(device="cpu", tol_k=1e-9, tol_source=1e-8)


def run(quadratures=((2, 8), (4, 16))):
    block = (Model(size=(40.0, 40.0), cells=(40, 40)).fill(FUEL)
             .add_box(ABSORBER, x=(16, 24), y=(16, 24)).set_boundary("vacuum"))
    k = {f"SN {p}x{a}": block.steady("sn", transport=SN(n_polar=p, n_azi=a), **TOL).k_eff
         for p, a in quadratures}
    k.update(diffusion=block.steady("diffusion", **TOL).k_eff, SP3=block.steady("sp3", **TOL).k_eff)
    thick = Model(size=(48.0, 48.0), cells=(12, 12)).fill(THICK).set_boundary("vacuum")
    limit = dict(k_sn=thick.steady("sn", transport=SN(n_polar=3, n_azi=12), **TOL).k_eff,
                 k_diffusion=thick.steady("diffusion", **TOL).k_eff)
    return dict(absorber_block=k, diffusion_limit=limit)


if __name__ == "__main__":
    out = run()
    for name, k in out["absorber_block"].items():
        print(f"absorber block, {name:9s}: k = {k:.6f}")
    lim = out["diffusion_limit"]
    print(f"thick square: S_N {lim['k_sn']:.6f}, diffusion {lim['k_diffusion']:.6f} "
          f"({(lim['k_sn'] - lim['k_diffusion']) * 1e5:+.1f} pcm)")
