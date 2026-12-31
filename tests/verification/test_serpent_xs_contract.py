"""Synthetic scalar-reader contract: record selection, ignored higher moments
and signed reduced absorption. No external XS or solver runs.

Since 2026-12-11 (staging integrate/prs-2026-12) a negative reduced absorption
converts: Material accepts a negative sigma_a while the removal stays positive
(garnet.materials.net_absorption), as Be and D2O universes need."""
import numpy as np
import pytest
from garnet.serpent_xs import read_serpent_xs


def write(tmp_path, overrides=None, extra=''):
    fields=dict(VERSION="'Serpent 2.2.2'",GC_UNIVERSE_NAME="'synthetic'",MACRO_NG='2',MACRO_E='[20 1 0]')
    vectors={'TOT':[1,2],'ABS':[.4,.8],'RABSXS':[.4,.6],'NSF':[.2,.1],'CHIT':[1,0],'FLX':[2,1],
             'FISS':[.1,.05],'KAPPA':[200,190],'DIFFCOEF':[1,.5]}
    for key,value in vectors.items():fields['INF_'+key]='['+' '.join(f'{x} 0' for x in value)+']'
    for order in range(4):
        for kind in ('S','SP'):
            values=([.2,.4,.1,1.3] if kind=='SP' else [.2,.3,.1,1.1]) if order==0 else [0,-.4,.2,-.1]
            fields[f'INF_{kind}{order}']='['+' '.join(f'{x} {(-.2 if order else 0)}' for x in values)+']'
    fields.update(overrides or {})
    lines=[]
    for key,value in fields.items():
        if value is None:continue
        count=len(value[1:-1]) if value.startswith("'") else len(value.strip('[]').split())
        lines.append(f'{key} (idx,[1:{count}]) = {value};')
    p=tmp_path/'synthetic.m';p.write_text('\n'.join(lines)+extra);return p


def test_higher_moment_fields_ignored_by_scalar_reader(tmp_path):
    p=write(tmp_path,{'INF_SP1':'[unrecognized_expression()]'})
    r=read_serpent_xs(p)
    assert 'INF_SP1' not in r.fields
    r.to_diffusion_material(diffusion='inf')
    assert read_serpent_xs(p).n_groups==2


def test_record_selection_diagnostics(tmp_path):
    reader = read_serpent_xs
    path = write(tmp_path)
    block = path.read_text()
    counter = "if (exist('idx', 'var')); idx = idx + 1; else; idx = 1; end;\n"
    path.write_text(counter + block + counter + block.replace("'synthetic'", "'other'"))

    assert reader(path, universe="other").record_index == 1
    assert reader(path, universe="other", record_index=1).universe == "other"
    for selection, matches in [({}, 2), ({"universe": "absent"}, 0),
                               ({"universe": "other", "record_index": 0}, 0)]:
        with pytest.raises(ValueError) as exc:
            reader(path, **selection)
        message = str(exc.value)
        assert path.name in message
        assert f"selection matched {matches} records" in message
        assert "available [(0, 'synthetic'), (1, 'other')]" in message

    path.write_text(counter + block + counter + block)
    with pytest.raises(ValueError, match="selection matched 2 records"):
        reader(path, universe="synthetic")
    assert reader(path, universe="synthetic", record_index=1).record_index == 1


def multiplying_scatter(tmp_path, overrides=None):
    """Two-group collision/production closure with extra scattering neutrons."""
    fields={
        'INF_TOT':'[1 0 2 0]',
        'INF_ABS':'[.2 0 .8 0]',
        'INF_RABSXS':'[-.1 0 .8 .05]',
        'INF_S0':'[.2 0 .6 0 .1 0 1.1 0]',
        'INF_SP0':'[.2 0 .9 0 .1 0 1.1 0]',
    }
    fields.update(overrides or {})
    return write(tmp_path,fields)


def _k_inf(loss, chi, nsf):
    """Largest eigenvalue of loss^-1 chi nsf^T (infinite medium)."""
    return max(np.linalg.eigvals(np.linalg.solve(loss, np.outer(chi, nsf))).real)


def test_signed_reduced_absorption_converts_and_keeps_the_xn_gain(tmp_path):
    """A record with (n,xn) gain larger than capture in group 1 (reduced
    absorption -0.1) converts to a Material with sigma_a = -0.1, removal
    positive. Its k_inf equals the one from Serpent's own production balance,
    diag(INF_TOT) - INF_SP0^T; clamping the absorption to zero (the gain lost)
    gives another k."""
    path=multiplying_scatter(tmp_path);before=path.read_bytes()
    record=read_serpent_xs(path)
    estimate=record.estimate('INF_RABSXS')
    np.testing.assert_array_equal(estimate.mean,[-.1,.8])
    np.testing.assert_array_equal(estimate.relative_error,[0.,.05])
    for values in record.balance_diagnostics().values():
        np.testing.assert_allclose(values['per_group_cm_inv'],0,atol=1e-15)
    material=record.to_diffusion_material(diffusion='inf')
    np.testing.assert_array_equal(material.sigma_a,[-.1,.8])
    assert np.all(material.removal>0)
    sp0=record.estimate('INF_SP0').mean.reshape(2,2)
    tot=record.estimate('INF_TOT').mean
    serpent=_k_inf(np.diag(tot)-sp0.T,material.chi,material.nu_sigma_f)
    scatter=material.sigma_s.copy();np.fill_diagonal(scatter,0)
    garnet=_k_inf(np.diag(material.removal)-scatter.T,material.chi,material.nu_sigma_f)
    assert garnet==pytest.approx(serpent,rel=1e-13)
    clamped=np.diag(material.removal-material.sigma_a+np.maximum(material.sigma_a,0))-scatter.T
    assert abs(_k_inf(clamped,material.chi,material.nu_sigma_f)/serpent-1)>1e-2
    assert path.read_bytes()==before


@pytest.mark.parametrize('field,value',[
    ('INF_RABSXS','[-.1 -.01 .8 .05]'),
    ('INF_RABSXS','[-.1 nan .8 .05]'),
    ('INF_RABSXS','[nan 0 .8 .05]'),
    ('INF_RABSXS','[-inf 0 .8 .05]'),
    ('INF_ABS','[-.2 0 .8 0]'),
    ('INF_TOT','[-1 0 2 0]'),
    ('INF_TOT','[0 0 2 0]'),
    ('INF_DIFFCOEF','[-1 0 .5 0]'),
    ('INF_DIFFCOEF','[0 0 .5 0]'),
])
def test_signed_reduced_absorption_does_not_relax_other_guards(tmp_path,field,value):
    # values are checked when the record is used (2026-12-11)
    with pytest.raises(ValueError,match=field):
        read_serpent_xs(multiplying_scatter(tmp_path,{field:value})).to_diffusion_material(diffusion='inf')
