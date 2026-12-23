"""
Tests for the Jacobian of `bipole`/`dipole(..., gradient=True)` w.r.t. res.

The Jacobian is computed by the optional dependency empygrad, at the level of
`fem` (`empygrad.fem_jac`); `bipole` and `dipole` carry it through the
integration over finite dipoles, the geometrical factors, the scaling with
strength and lengths, the current density (product rule), and the f->t
transform. The primal EM with `gradient=True` must equal EM without, and J
must match central finite differences of empymod with the same settings.

The tests that need empygrad are skipped if it is not installed.
"""
import sys
import importlib.util

import numpy as np
import pytest
from numpy.testing import assert_allclose

import empymod
from empymod import bipole, dipole
from empymod.utils import EMArray


needs_empygrad = pytest.mark.skipif(
    importlib.util.find_spec('empygrad') is None,
    reason="requires the optional dependency empygrad")


# ---------------------------------------------------------------------------
# Finite-difference reference
# ---------------------------------------------------------------------------

def fd_res(model, h=1e-4, func=empymod.dipole, **kwargs):
    """Fourth-order central FD of `func` (empymod.dipole) w.r.t. res.

    Returns an array of shape EM.shape + (nlayer, ). The step is relative,
    h*res[k], to cover the large range of res. The fourth order allows a
    relatively large step (truncation error ~h^4), which keeps the round-off
    error (~eps/h) small also where the field is large compared with its
    sensitivity (e.g., Hz of a VMD).
    """
    res = np.asarray(model['res'], dtype=float)
    cols = []
    for k in range(res.size):
        dh = h*res[k]
        em = []
        for fact in [2, 1, -1, -2]:
            r = res.copy()
            r[k] += fact*dh
            inp = {**model, 'res': r}
            em.append(np.asarray(func(**inp, verb=0, **kwargs)))
        cols.append((-em[0] + 8*em[1] - 8*em[2] + em[3])/(12*dh))
    return np.stack(cols, axis=-1)


def assert_jac_fd(J, model, h=1e-4, rtol=1e-6, func=empymod.dipole,
                  **kwargs):
    """Assert that J matches the central FD w.r.t. res, column by column.

    The absolute tolerance per column k is the larger of
    - 1e-6 times the maximum of the FD column, and
    - the round-off floor of the FD, 1e3 eps max|EM|/(h res[k]), which is
      relevant for insensitive columns (e.g., the air layer); the primal of
      empymod itself has a relative round-off error of up to ~1e3 eps (sums
      over the filter). For sensitive columns this floor is ~1e3 eps/h, which
      is negligible.
    """
    fd = fd_res(model, h, func, **kwargs)
    EM = np.asarray(func(**model, verb=0, **kwargs))
    res = np.asarray(model['res'], dtype=float)
    assert J.shape == EM.shape + (res.size, )
    for k in range(res.size):
        atol = max(1e-6*np.abs(fd[..., k]).max(),
                   1e3*np.finfo(float).eps*np.abs(EM).max()/(h*res[k]))
        assert_allclose(J[..., k], fd[..., k], rtol=rtol, atol=atol,
                        err_msg=f"Column res[{k}]")


# ---------------------------------------------------------------------------
# dipole: API and all ab
#
# Tests for `dipole(..., gradient=True)`: API and all `ab`.
#
# `dipole(..., gradient=True)` returns `(EM, J)`, where EM equals
# `empymod.dipole`, and `J[..., k]`, of the shape of EM, is the derivative of
# EM w.r.t. res[k]. The Jacobian is validated against central finite
# differences of `empymod.dipole` for all 36 `ab`, with the receiver in the
# source layer (with and without xdirect), below, and above the source layer.
# ---------------------------------------------------------------------------

DIP_MODEL = dict(
    src=[0., 0., 350.],
    rec=[[600., 1500., -900.], [200., -700., 400.], 600.],
    depth=[0., 300., 800., 1000.],
    res=np.array([2e14, 0.3, 2., 50., 5.]),
    aniso=np.array([1., 1.5, 2., 1.2, 1.]),
    freqtime=[0.3, 3.],
)

DIP_ABS = [11, 12, 13, 14, 15, 16, 21, 22, 23, 24, 25, 26, 31, 32, 33, 34,
           35, 36, 41, 42, 43, 44, 45, 46, 51, 52, 53, 54, 55, 56, 61, 62, 63,
           64, 65, 66]

# (zsrc, zrec, xdirect)
DIP_GEOM = [
    (350., 600., False),  # same layer, direct field in the wavenumber domain
    (350., 600., True),   # same layer, analytical direct field
    (100., 900., False),  # rec below src
    (900., 100., False),  # rec above src
]


def _dip_model(zsrc, zrec):
    """MODEL with the given source and receiver depths."""
    rec = DIP_MODEL['rec'][:2] + [zrec]
    return {**DIP_MODEL, 'src': [0., 0., zsrc], 'rec': rec}


@needs_empygrad
@pytest.mark.parametrize("zsrc, zrec, xdirect", DIP_GEOM)
@pytest.mark.parametrize("ab", DIP_ABS)
def test_dip_jacobian_vs_fd_all_ab(ab, zsrc, zrec, xdirect):
    """J must match central FD of empymod.dipole for all ab."""
    model = _dip_model(zsrc, zrec)
    EM, J = dipole(**model, ab=ab, xdirect=xdirect, verb=0, gradient=True)
    EM_ref = empymod.dipole(**model, ab=ab, xdirect=xdirect, verb=0)
    assert_allclose(EM, EM_ref, rtol=1e-12, atol=0)
    if ab in [36, 63]:  # Zero by definition
        assert np.all(J == 0)
    assert_jac_fd(J, model, ab=ab, xdirect=xdirect)


@needs_empygrad
def test_dip_primal_and_types():
    """EM equals empymod; EM is an EMArray, J a plain ndarray."""
    EM_ref = empymod.dipole(**DIP_MODEL, verb=0)

    EM = dipole(**DIP_MODEL, verb=0)
    assert isinstance(EM, EMArray)
    assert_allclose(EM, EM_ref, rtol=0, atol=0)

    EM, J = dipole(**DIP_MODEL, verb=0, gradient=True)
    assert isinstance(EM, EMArray)
    assert type(J) is np.ndarray
    assert_allclose(EM, EM_ref, rtol=1e-6, atol=0)


@needs_empygrad
@pytest.mark.parametrize("squeeze", [True, False])
@pytest.mark.parametrize("freqtime", [1., [0.3, 3.]])
@pytest.mark.parametrize("recx", [800., [800., 1600.]])
def test_dip_shape_and_squeeze(freqtime, recx, squeeze):
    """J[..., k] has the shape of EM, with and without squeeze."""
    model = {**DIP_MODEL, 'freqtime': freqtime, 'rec': [recx, 0., 600.]}
    EM, J = dipole(**model, squeeze=squeeze, verb=0, gradient=True)
    assert J.shape == EM.shape + (DIP_MODEL['res'].size, )

    # The squeezed Jacobian equals the unsqueezed one.
    _, Jfull = dipole(**model, squeeze=False, verb=0, gradient=True)
    assert Jfull.ndim == 4
    assert_allclose(J, Jfull.reshape(J.shape), rtol=0, atol=0)


@needs_empygrad
def test_dip_multiple_sources():
    """With several sources, J[:, :, i, :] is the Jacobian of source i."""
    srcx = [0., 100.]
    model = {**DIP_MODEL, 'src': [srcx, [0., 50.], 350.]}
    EM, J = dipole(**model, verb=0, gradient=True)
    assert J.shape == EM.shape + (DIP_MODEL['res'].size, )
    for i in range(2):
        single = {**DIP_MODEL, 'src': [srcx[i], [0., 50.][i], 350.]}
        EMi, Ji = dipole(**single, verb=0, gradient=True)
        assert_allclose(EM[:, :, i], EMi, rtol=1e-14, atol=0)
        assert_allclose(J[:, :, i, :], Ji, rtol=1e-14, atol=0)


def test_dip_not_implemented():
    """A user-defined res dict and a bandpass function are not supported."""
    def func_eta(inp, p_dict):
        return p_dict['etaH'], p_dict['etaV']

    res = {'res': DIP_MODEL['res'], 'func_eta': func_eta}
    with pytest.raises(NotImplementedError, match="res"):
        dipole(**{**DIP_MODEL, 'res': res}, verb=0, gradient=True)

    bandpass = {'func': lambda inp, p_dict: None}
    with pytest.raises(NotImplementedError, match="bandpass"):
        dipole(**DIP_MODEL, bandpass=bandpass, verb=0, gradient=True)


def test_dip_without_empygrad(monkeypatch):
    """gradient=False does not need empygrad; gradient=True raises."""
    # A `None` entry in sys.modules makes `import empygrad` fail.
    monkeypatch.setitem(sys.modules, 'empygrad', None)
    assert isinstance(dipole(**DIP_MODEL, verb=0), EMArray)
    for gradient in [False, np.False_, None]:
        EM = dipole(**DIP_MODEL, verb=0, gradient=gradient)
        assert isinstance(EM, EMArray)
    with pytest.raises(ImportError, match="pip install empygrad"):
        dipole(**DIP_MODEL, verb=0, gradient=True)


# ---------------------------------------------------------------------------
# dipole: realistic models
#
# Tests for `dipole(..., gradient=True)` on realistic models.
#
# The primal EM must equal `empymod.dipole`, and the Jacobian w.r.t. res must
# match central finite differences of `empymod.dipole`, for a marine CSEM
# model, a land CSEM model, a VMD/Hz (ab=66, magnetic source and receiver)
# model, and anisotropic variants (aniso != 1 makes d(etaV)/d(res) differ
# from d(etaH)/d(res), and changes the TM Gamma).
# ---------------------------------------------------------------------------

REAL_MODELS = {
    # Marine CSEM: air / seawater / resistive sediment.
    'marine': dict(
        src=[0., 0., 100.],
        rec=[[1000., 2000.], [0., 0.], 200.],
        depth=[0., 500.],
        res=np.array([1e20, 1.0, 100.0]),
        freqtime=[0.5, 1.0],
        ab=11,
    ),
    # Land CSEM: air / overburden / 100 m resistive target / halfspace; the
    # src and rec are just below the surface, in the overburden.
    'land': dict(
        src=[0, 0, 0.001],
        rec=[6000, 0, 0.0001],
        depth=[0, 2000, 2100],
        res=np.array([2e14, 10., 100., 10.]),
        freqtime=[1.0, 5.0],
        epermH=[0, 1, 1, 1],
        ab=11,
    ),
    # VMD source and Hz receiver (only PJ1, magnetic src and rec).
    'ab66': dict(
        src=[0, 0, 0.001],
        rec=[[2000., 4000.], [0., 0.], 0.001],
        depth=[0, 1000.],
        res=np.array([2e14, 50., 200.]),
        freqtime=[1.0, 10.0],
        epermH=[0, 1, 1],
        ab=66,
    ),
    # Marine CSEM with anisotropy.
    'marine_aniso': dict(
        src=[0., 0., 100.],
        rec=[[1000., 2000.], [0., 0.], 200.],
        depth=[0., 500.],
        res=np.array([1e20, 1.0, 100.0]),
        aniso=np.array([1.0, 2.0, 1.5]),
        freqtime=[0.5, 1.0],
        ab=11,
    ),
    # VMD/Hz with anisotropy.
    'ab66_aniso': dict(
        src=[0, 0, 0.001],
        rec=[[2000., 4000.], [0., 0.], 0.001],
        depth=[0, 1000.],
        res=np.array([2e14, 50., 200.]),
        aniso=np.array([1.0, 2.0, 1.5]),
        freqtime=[1.0, 10.0],
        epermH=[0, 1, 1],
        ab=66,
    ),
}


@needs_empygrad
@pytest.mark.parametrize("name", REAL_MODELS)
def test_real_primal_matches_empymod(name):
    """EM must equal empymod.dipole."""
    model = REAL_MODELS[name]
    EM, _ = dipole(**model, verb=0, gradient=True)
    EM_ref = empymod.dipole(**model, verb=0)
    assert_allclose(EM, EM_ref, rtol=1e-6, atol=0)


@needs_empygrad
@pytest.mark.parametrize("name", REAL_MODELS)
def test_real_jacobian_vs_fd(name):
    """J must match central FD w.r.t. res."""
    model = REAL_MODELS[name]
    _, J = dipole(**model, verb=0, gradient=True)
    assert_jac_fd(J, model)


# ---------------------------------------------------------------------------
# dipole: time domain
#
# Tests for the time-domain Jacobian, `dipole(..., signal=..., gradient=True)`.
#
# The f->t transform is linear, so the time-domain Jacobian is the transform
# of the frequency-domain Jacobian, column by column. The primal EM must equal
# `empymod.dipole`, and J must match central finite differences of
# `empymod.dipole` with the same signal and Fourier transform.
# ---------------------------------------------------------------------------

TIME_MODEL = dict(
    src=[0., 0., 100.],
    rec=[[1000., 2000.], [0., 0.], 200.],
    depth=[0., 500.],
    res=np.array([1e20, 1.0, 100.0]),
    freqtime=np.logspace(-3, 0, 6),  # 6 times from 1 ms to 1 s
    ab=11,
)

TIME_WAVEFORM = {'nodes': [0., 1e-3, 2e-3], 'amplitudes': [0., 1., 0.]}


@needs_empygrad
@pytest.mark.parametrize("signal", [0, -1, 1, TIME_WAVEFORM])
def test_time_primal_matches_empymod(signal):
    """EM must equal empymod.dipole."""
    EM, J = dipole(**TIME_MODEL, signal=signal, verb=0, gradient=True)
    EM_ref = empymod.dipole(**TIME_MODEL, signal=signal, verb=0)
    # Early times: small remainders of large sums, hence atol.
    atol = 1e-11*np.abs(EM_ref).max()
    assert_allclose(EM, EM_ref, rtol=1e-6, atol=atol)
    assert J.shape == EM.shape + (TIME_MODEL['res'].size, )
    assert np.isrealobj(J)


@needs_empygrad
@pytest.mark.parametrize("ft", ['dlf', 'fftlog'])
@pytest.mark.parametrize("signal", [0, -1, 1, TIME_WAVEFORM])
def test_time_jacobian_vs_fd(signal, ft):
    """J must match central FD w.r.t. res.

    The f->t transform amplifies the round-off error of the FD (small late
    times from large frequency-domain values; the FD error decreases with
    1/h), hence the larger step; the truncation error of the fourth-order FD
    is still ~1e-8.
    """
    _, J = dipole(**TIME_MODEL, signal=signal, ft=ft, verb=0, gradient=True)
    assert_jac_fd(J, TIME_MODEL, h=1e-2, signal=signal, ft=ft)


# ---------------------------------------------------------------------------
# dipole: Hankel transform settings
#
# Tests for the Jacobian with other Hankel transform settings.
#
# - ht='dlf': the Jacobian uses the same DLF as EM: the same filter, and
#   standard, lagged (pts_per_dec < 0), or splined (pts_per_dec > 0) DLF. It
#   must therefore match central finite differences of `empymod.dipole` with
#   the same settings.
# - ht='qwe' and ht='quad': EM uses QWE or QUAD, and the Jacobian the default
#   DLF. The Jacobian must then equal the one of ht='dlf' with default
#   settings, and match FD of the QWE primal up to the accuracy of the
#   transforms.
# ---------------------------------------------------------------------------

HT_MODEL = dict(
    src=[0., 0., 100.],
    rec=[[1000., 2000.], [0., 500.], 200.],
    depth=[0., 500.],
    res=np.array([1e20, 1.0, 100.0]),
    freqtime=[0.5, 1.0],
    ab=11,
)

HT_HTARGS = [
    {'dlf': 'key_101_2009'},       # other filter
    {'pts_per_dec': -1},           # lagged convolution DLF
    {'pts_per_dec': 10},           # splined DLF
    {'dlf': 'key_101_2009', 'pts_per_dec': 5},
]


@needs_empygrad
@pytest.mark.parametrize("ab", [11, 13, 66])
@pytest.mark.parametrize("htarg", HT_HTARGS)
def test_ht_dlf_settings_vs_fd(htarg, ab):
    """With the DLF settings of EM, J must match FD of empymod.dipole."""
    inp = {**HT_MODEL, 'ab': ab}
    EM, J = dipole(**inp, htarg=htarg, verb=0, gradient=True)
    EM_ref = empymod.dipole(**inp, htarg=htarg, verb=0)
    assert_allclose(EM, EM_ref, rtol=1e-6, atol=0)
    assert_jac_fd(J, inp, htarg=htarg)

    # The settings are used: J differs from the one of the default DLF.
    _, J_def = dipole(**inp, verb=0, gradient=True)
    assert not np.allclose(J, J_def, rtol=1e-12, atol=0)


# QUAD in the time domain is slow and adds nothing (the f->t transform is
# tested in the section on the time domain).
@needs_empygrad
@pytest.mark.parametrize("ht, signal",
                         [('qwe', None), ('qwe', 0), ('quad', None)])
def test_ht_qwe_quad_use_default_dlf(ht, signal):
    """For QWE/QUAD, EM equals empymod, and J the default-DLF Jacobian."""
    inp = {**HT_MODEL, 'signal': signal}
    if signal is not None:
        inp['freqtime'] = [1e-2, 1e-1]
    EM, J = dipole(**inp, ht=ht, verb=0, gradient=True)
    EM_ref = empymod.dipole(**inp, ht=ht, verb=0)
    assert_allclose(EM, EM_ref, rtol=0, atol=0)

    _, J_dlf = dipole(**inp, ht='dlf', verb=0, gradient=True)
    assert_allclose(J, J_dlf, rtol=1e-12, atol=0)


@needs_empygrad
def test_ht_qwe_vs_fd():
    """J (default DLF) matches FD of the QWE primal up to 1e-4.

    Not for QUAD: with default settings, the QUAD primal of this model differs
    by ~1 % from DLF and QWE, so an FD of it does not test J.
    """
    _, J = dipole(**HT_MODEL, ht='qwe', verb=0, gradient=True)
    fd = fd_res(HT_MODEL, h=1e-2, ht='qwe')
    for k in [1, 2]:  # The air layer is insensitive.
        assert_allclose(J[..., k], fd[..., k], rtol=0,
                        atol=1e-4*np.abs(fd[..., k]).max())


# ---------------------------------------------------------------------------
# dipole: loop over frequencies/offsets
#
# Tests for the Jacobian with `loop='freq'` and `loop='off'`.
#
# The loops split the kernel computation into chunks (one frequency or one
# offset at a time) to reduce memory. The Jacobian must be the same as without
# loop, and EM must equal `empymod.dipole` with the same loop.
# ---------------------------------------------------------------------------

LOOP_MODEL = dict(
    src=[0., 0., 100.],
    rec=[[1000., 2000., 3000.], [0., 300., -500.], 200.],
    depth=[0., 500.],
    res=np.array([1e20, 1.0, 100.0]),
    freqtime=[0.1, 0.5, 2.0],
)


@needs_empygrad
@pytest.mark.parametrize("xdirect", [False, True])
@pytest.mark.parametrize("ab", [11, 13, 66])
@pytest.mark.parametrize("loop", ['freq', 'off'])
def test_loop_loop_matches_default(loop, ab, xdirect):
    """EM equals empymod with the same loop; J equals J without loop."""
    inp = dict(**LOOP_MODEL, ab=ab, xdirect=xdirect, verb=0)
    EM, J = dipole(**inp, loop=loop, gradient=True)
    EM_ref = empymod.dipole(**inp, loop=loop)
    assert_allclose(EM, EM_ref, rtol=1e-6, atol=0)

    _, J_ref = dipole(**inp, gradient=True)
    assert_allclose(J, J_ref, rtol=1e-12, atol=0)


# ---------------------------------------------------------------------------
# dipole: direct field
#
# Tests for the Jacobian with the analytical direct field (`xdirect`).
#
# With xdirect=True and src and rec in the same layer, `fem` adds the
# analytical full-space field, and the wavenumber-domain part excludes it. The
# Jacobian adds the derivative of the full-space field (`kernel.fullspace`) to
# the Jacobian of the wavenumber-domain part. For a full-space (all layers
# equal), `fem` only computes the analytical field, but the Jacobian must
# still contain the wavenumber-domain part, as the derivatives of the
# reflection coefficients do not vanish; and if src and rec are in different
# layers, it must not contain the derivative of the analytical field, as the
# wavenumber-domain part then contains the full field.
# ---------------------------------------------------------------------------

XDIR_MODELS = {
    # Homogeneous full-space without interfaces.
    'fullspace': dict(
        src=[0., 0., 100.],
        rec=[[1000., 2000., 3000.], [300., -200., 500.], 150.],
        depth=[],
        res=np.array([10.0]),
        aniso=np.array([2.0]),
        freqtime=[0.5, 2.0],
    ),
    # Layers with equal parameters (a full-space), src and rec in the same
    # layer.
    'fullspace_layers_same': dict(
        src=[0., 0., 100.],
        rec=[[1000., 2000.], [300., -200.], 300.],
        depth=[0., 500.],
        res=np.array([10., 10., 10.]),
        freqtime=[0.5, 2.0],
    ),
    # Layers with equal parameters (a full-space), src and rec in different
    # layers (the analytical derivative must not be added: a double count).
    'fullspace_layers_diff': dict(
        src=[0., 0., 100.],
        rec=[[1000., 2000.], [300., -200.], 700.],
        depth=[0., 500.],
        res=np.array([10., 10., 10.]),
        freqtime=[0.5, 2.0],
    ),
    # Layered model, src and rec in the same layer.
    'same_layer': dict(
        src=[0., 0., 150.],
        rec=[[1000., 2000., 3000.], [300., -200., 500.], 250.],
        depth=[0., 500.],
        res=np.array([1e20, 1.0, 100.0]),
        aniso=np.array([1., 1.5, 2.]),
        freqtime=[0.5, 2.0],
    ),
}


@needs_empygrad
@pytest.mark.parametrize("xdirect", [True, False, None])
@pytest.mark.parametrize("ab", [11, 13, 21, 33, 15, 34, 66])
@pytest.mark.parametrize("name", XDIR_MODELS)
def test_xdir_jacobian_vs_fd(name, ab, xdirect):
    """EM equals empymod, and J matches central FD w.r.t. res."""
    model = {**XDIR_MODELS[name], 'ab': ab}
    EM, J = dipole(**model, xdirect=xdirect, verb=0, gradient=True)
    EM_ref = empymod.dipole(**model, xdirect=xdirect, verb=0)
    assert_allclose(EM, EM_ref, rtol=1e-6, atol=0)
    assert_jac_fd(J, model, xdirect=xdirect)


@needs_empygrad
@pytest.mark.parametrize("ab", [11, 13, 33, 66])
def test_xdir_xdirect_true_false_agree(ab):
    """In a full-space, xdirect=True and xdirect=False give the same J.

    They differ only in how the direct field is computed (analytically or
    with the DLF), so they agree up to the accuracy of the DLF.
    """
    model = {**XDIR_MODELS['fullspace'], 'ab': ab}
    _, J_true = dipole(**model, xdirect=True, verb=0, gradient=True)
    _, J_false = dipole(**model, xdirect=False, verb=0, gradient=True)
    assert_allclose(J_true, J_false, rtol=1e-6,
                    atol=1e-9*np.abs(J_true).max())


# ---------------------------------------------------------------------------
# bipole
#
# Tests for the Jacobian of `bipole(..., gradient=True)` w.r.t. res.
#
# bipole sums point-dipole responses over the integration points of finite
# dipoles and over the required `ab`s, with quadrature weights, geometrical
# factors, and a scaling for strength and lengths. All of these are linear, so
# the Jacobian is the same weighted sum of the point-dipole Jacobians. The only
# res-dependent factor is etaH of the receiver layer for current-density
# receivers (`mrec='j'`; product rule).
#
# The primal EM must equal `empymod.bipole`, and J must match central finite
# differences of `empymod.bipole` with the same settings.
# ---------------------------------------------------------------------------

# Marine model with a finite x-directed source.
BIP_MARINE = dict(
    src=[-50., 50., 0., 0., 100., 100.],
    rec=[np.arange(1, 6)*1000., np.zeros(5), 200., 0., 0.],
    depth=[0., 300., 1000.],
    res=np.array([1e20, 0.3, 1.0, 50.0]),
    freqtime=[0.5, 1.0],
)

# Rotated source and receivers, anisotropic layers.
BIP_ROTATED = dict(
    src=[0., 0., 100., 30., 20.],
    rec=[[1000., 2000.], [100., -300.], 200., -15., 40.],
    depth=[0., 300., 1000.],
    res=np.array([1e20, 0.3, 1.0, 50.0]),
    aniso=np.array([1., 1.5, 2., 1.2]),
    freqtime=[0.5, 1.0],
)

# Finite source crossing the interface at 250 m, receivers in both layers.
BIP_CROSSING = dict(
    src=[0., 30., 0., 0., 200., 300.],
    rec=[[1000., 1500.], [0., 200.], [220., 400.], 20., 10.],
    depth=[0., 250.],
    res=np.array([1e20, 0.5, 20.0]),
    freqtime=[0.5, 1.0],
)

# Homogeneous full-space with interfaces, src and rec in different layers.
BIP_FULLSPACE = dict(
    src=[0., 0., 100., 30., 20.],
    rec=[[1000., 2000.], [300., -200.], 700., -15., 40.],
    depth=[0., 500.],
    res=np.array([10., 10., 10.]),
    freqtime=[0.5, 2.0],
)


def _bip_check(model, **kwargs):
    """EM equals empymod.bipole, and J matches FD w.r.t. res."""
    h = kwargs.pop('h', 1e-4)
    EM, J = bipole(**model, verb=0, gradient=True, **kwargs)
    EM_ref = empymod.bipole(**model, verb=0, **kwargs)
    assert_allclose(EM, EM_ref, rtol=1e-6, atol=0)
    assert_jac_fd(J, model, h=h, func=empymod.bipole, **kwargs)
    return EM, J


@needs_empygrad
@pytest.mark.parametrize("srcpts", [1, 5])
def test_bip_marine(srcpts):
    _bip_check(BIP_MARINE, srcpts=srcpts)


@needs_empygrad
@pytest.mark.parametrize("srcpts,recpts,strength", [
    (1, 1, 0), (3, 1, 0), (1, 3, 0), (3, 2, 0), (3, 2, 10.)])
def test_bip_finite_dipoles(srcpts, recpts, strength):
    """Rotated finite dipoles; strength > 0 scales with the lengths."""
    model = {**BIP_ROTATED,
             'src': [-50., 50., -20., 20., 80., 120.],
             'rec': [[1000., 2000.], [1100., 2300.], [0., 100.], [50., 150.],
                     190., 230.]}
    _bip_check(model, srcpts=srcpts, recpts=recpts, strength=strength)


@needs_empygrad
@pytest.mark.parametrize("mrec", [False, True, 'j', 'b'])
@pytest.mark.parametrize("msrc", [False, True, 'b'])
def test_bip_src_rec_types(msrc, mrec):
    """Electric/magnetic sources and receivers, flux and current density.

    `mrec='j'` multiplies with etaH of the receiver layer (product rule); the
    receivers are in the anisotropic layer, so etaH != etaV. The flux
    multiplies with zetaH of the source or receiver layer; source and receivers
    are in different layers, with different magnetic permeabilities.
    """
    model = {**BIP_ROTATED,
             'rec': [[1000., 2000.], [100., -300.], 400., -15., 40.],
             'res': [1e20, 0.3, 2.0, 50.0],
             'mpermH': [1., 1.5, 2., 1.2], 'mpermV': [1., 1.2, 1.8, 1.]}
    _bip_check(model, msrc=msrc, mrec=mrec)


@pytest.mark.parametrize("srcz,recz", [
    ([100., 150.], [200., 250.]),  # Case 1: each src and each rec depth
    ([100., 100.], [200., 250.]),  # Case 2: each rec depth
    ([100., 150.], [200., 200.]),  # Case 3: each src depth
    ([100., 100.], [200., 200.]),  # Case 4: all in one go
])
@needs_empygrad
def test_bip_src_rec_depths(srcz, recz):
    """The four cases of how bipole loops over src and rec depths."""
    model = {**BIP_ROTATED,
             'src': [[0., 50.], [0., -50.], srcz, 30., 20.],
             'rec': [[1000., 2000.], [100., -300.], recz, -15., 40.]}
    EM, J = _bip_check(model)
    assert EM.shape == (2, 2, 2)


@needs_empygrad
@pytest.mark.parametrize("xdirect", [True, False, None])
@pytest.mark.parametrize("name", ['crossing', 'fullspace'])
def test_bip_xdirect(name, xdirect):
    """The direct field, also for integration points in different layers.

    For the full-space, src and rec are in different layers, where the
    derivative of the analytical full-space field must not be added.
    """
    model = BIP_CROSSING if name == 'crossing' else BIP_FULLSPACE
    _bip_check(model, srcpts=5, xdirect=xdirect)


@needs_empygrad
@pytest.mark.parametrize("signal", [0, -1, 1])
def test_bip_time_domain(signal):
    """Time domain; larger FD step, see test_time_jacobian_vs_fd."""
    model = {**BIP_MARINE, 'freqtime': np.logspace(-3, 0, 4)}
    _bip_check(model, h=1e-2, signal=signal, srcpts=3)


@needs_empygrad
@pytest.mark.parametrize("htarg", [{'pts_per_dec': -1}, {'pts_per_dec': 10},
                                   {'dlf': 'key_101_2009'}])
def test_bip_dlf_settings(htarg):
    """The Jacobian uses the same DLF as EM."""
    _bip_check(BIP_ROTATED, htarg=htarg)


@needs_empygrad
@pytest.mark.parametrize("ht", ['qwe', 'quad'])
def test_bip_qwe_quad_use_default_dlf(ht):
    """For QWE/QUAD, EM equals empymod, and J the default-DLF Jacobian."""
    EM, J = bipole(**BIP_ROTATED, ht=ht, verb=0, gradient=True)
    assert_allclose(EM, empymod.bipole(**BIP_ROTATED, ht=ht, verb=0),
                    rtol=0, atol=0)
    _, J_dlf = bipole(**BIP_ROTATED, verb=0, gradient=True)
    assert_allclose(J, J_dlf, rtol=1e-12, atol=0)


@needs_empygrad
@pytest.mark.parametrize("loop", ['freq', 'off'])
def test_bip_loop(loop):
    """EM equals empymod with the same loop; J equals J without loop."""
    EM, J = bipole(**BIP_ROTATED, loop=loop, verb=0, gradient=True)
    assert_allclose(EM, empymod.bipole(**BIP_ROTATED, loop=loop, verb=0),
                    rtol=1e-6, atol=0)
    _, J_ref = bipole(**BIP_ROTATED, verb=0, gradient=True)
    assert_allclose(J, J_ref, rtol=1e-12, atol=0)


@needs_empygrad
@pytest.mark.parametrize("squeeze", [True, False])
@pytest.mark.parametrize("freqtime", [1.0, [0.5, 1.0]])
@pytest.mark.parametrize("nrec", [1, 2])
def test_bip_types_and_shape(nrec, freqtime, squeeze):
    """EM is an EMArray, J a plain ndarray, J[..., k] has EM's shape."""
    rec = [[1000., 2000.][:nrec], [100., -300.][:nrec], 200., -15., 40.]
    model = {**BIP_ROTATED, 'rec': rec, 'freqtime': freqtime}
    EM, J = bipole(**model, squeeze=squeeze, verb=0, gradient=True)
    assert isinstance(EM, empymod.utils.EMArray)
    assert type(J) is np.ndarray
    assert J.shape == EM.shape + (BIP_ROTATED['res'].size, )
    _, J_sq = bipole(**model, verb=0, gradient=True)
    assert_allclose(J.ravel(), J_sq.ravel(), rtol=0, atol=0)


def test_old_empygrad(monkeypatch):
    """empygrad v0.1 (no fem_jac) raises a clear ImportError."""
    old = type(sys)('empygrad')
    old.__version__ = '0.1.0'
    monkeypatch.setitem(sys.modules, 'empygrad', old)
    with pytest.raises(ImportError, match="empygrad>=0.2; installed: 0.1.0"):
        dipole(**DIP_MODEL, verb=0, gradient=True)


def test_bip_without_empygrad(monkeypatch):
    """gradient=False does not need empygrad; gradient=True raises."""
    monkeypatch.setitem(sys.modules, 'empygrad', None)
    assert isinstance(bipole(**BIP_ROTATED, verb=0), EMArray)
    for gradient in [False, np.False_, None]:
        EM = bipole(**BIP_ROTATED, verb=0, gradient=gradient)
        assert isinstance(EM, EMArray)
    with pytest.raises(ImportError, match="pip install empygrad"):
        bipole(**BIP_ROTATED, verb=0, gradient=True)


def test_bip_res_dict_not_implemented():
    model = {**BIP_ROTATED, 'res': {'res': BIP_ROTATED['res'],
                                    'func_eta': lambda r, p: (p['etaH'],
                                                              p['etaV'])}}
    with pytest.raises(NotImplementedError, match="res"):
        bipole(**model, verb=0, gradient=True)


def test_bip_bandpass_not_implemented():
    bandpass = {'func': lambda inp, p_dict: None}
    with pytest.raises(NotImplementedError, match="bandpass"):
        bipole(**BIP_ROTATED, bandpass=bandpass, verb=0, gradient=True)


@needs_empygrad
@pytest.mark.parametrize("func", [dipole, bipole])
def test_positive_up(func):
    """Decreasing depths (positive z upwards): Jacobian in input order."""
    res = np.array([2e14, 0.3, 1.0, 50.0, 1.5])
    inp = {'res': res, 'freqtime': [0.1, 1.0], 'verb': 0, 'gradient': True}
    if func is dipole:  # [x, y, z]
        src, rec = [0, 0, 250], [[1000, 2000], [0, 0], 1100]
        fsrc = frec = [1, 1, -1]
    else:  # src: [x1, x2, y1, y2, z1, z2]; rec: [x, y, z, azimuth, dip]
        src, rec = [-50, 50, 0, 20, 250, 260], [[1000, 2000], 0, 1100, 0, 10]
        fsrc, frec = [1, 1, 1, 1, -1, -1], [1, 1, -1, 1, -1]

    def flip(coo, f):  # Positive z upwards: flip z (and dip)
        return [np.multiply(c, fi) for c, fi in zip(coo, f)]

    EMd, jacd = func(src=src, rec=rec, depth=[0, 300, 1000, 1200], **inp)
    EMu, jacu = func(src=flip(src, fsrc), rec=flip(rec, frec),
                     depth=[0, -300, -1000, -1200], **inp)
    assert_allclose(EMu, EMd, rtol=1e-12, atol=0)
    assert_allclose(jacu, jacd, rtol=1e-12, atol=1e-50)


@needs_empygrad
@pytest.mark.parametrize("func", [dipole, bipole])
def test_fourier_convergence(func, capsys):
    """Warn if the Fourier QWE converges for the field, but not for J."""
    ang = [] if func is dipole else [0, 0]
    inp = {'src': [0, 0, 250, *ang], 'rec': [2000, 0, 300, *ang],
           'depth': [0, 300, 1000, 1050], 'res': [1e8, .3, 1, 50, 1],
           'freqtime': [0.1, 1, 10], 'signal': 0, 'ft': 'qwe', 'verb': 1}
    func(**inp)
    assert "Fourier-quadrature did not converge" not in capsys.readouterr()[0]
    func(**inp, gradient='res')
    assert "Fourier-quadrature did not converge" in capsys.readouterr()[0]


@needs_empygrad
def test_laplace():
    """Laplace domain (negative frequencies): everything is real."""
    model = {**DIP_MODEL, 'freqtime': [-0.5, -1.0]}
    for ab in [11, 33, 16]:
        EM, J = dipole(**model, ab=ab, verb=0, gradient=True)
        assert np.isrealobj(EM) and np.isrealobj(J)
        assert_jac_fd(J, model, ab=ab)
    for mrec in [False, 'j']:
        _bip_check({**BIP_CROSSING, 'freqtime': [-0.5, -1.0]}, mrec=mrec)


# ---------------------------------------------------------------------------
# dipole and bipole: parameter names
# ---------------------------------------------------------------------------

NAMES = [(dipole, DIP_MODEL), (bipole, BIP_ROTATED)]


@needs_empygrad
@pytest.mark.parametrize("func, model", NAMES)
def test_names(func, model):
    """'res' is the same as True; a list returns a dict."""
    _, J = func(**model, verb=0, gradient=True)
    _, J_str = func(**model, verb=0, gradient='res')
    assert_allclose(J_str, J, rtol=0, atol=0)
    for gradient in [['res'], ('res', )]:
        _, J_list = func(**model, verb=0, gradient=gradient)
        assert list(J_list) == ['res']
        assert_allclose(J_list['res'], J, rtol=0, atol=0)


@needs_empygrad
@pytest.mark.parametrize("func, model", NAMES)
def test_wrong_names(func, model):
    """empygrad checks the names."""
    for gradient in [1, 0, []]:
        with pytest.raises(TypeError, match="must be True, a parameter name"):
            func(**model, verb=0, gradient=gradient)
    for gradient in ['nope', ['res', 'nope']]:
        with pytest.raises(ValueError, match=r"not available for \['nope'\]"):
            func(**model, verb=0, gradient=gradient)


@needs_empygrad
@pytest.mark.parametrize("signal", [None, 0])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("func", [dipole, bipole])
def test_several_parameters(func, sign, signal, monkeypatch):
    """Several parameters, with a made-up one: d/d(ln(res)) = res*d/d(res)."""
    import empygrad
    eta_seeds = empygrad.eta_seeds

    def fake_seeds(etaH, res, aniso, freq, gradient):
        fact = {'res': 1, 'lnres': res}
        seeds = eta_seeds(etaH, res, aniso, freq)
        return [np.concatenate([seed*fact[name] for name in gradient], axis=-1)
                for seed in seeds]

    res = np.array([2e14, 0.3, 1.0, 50.0, 1.5])
    inp = {'src': [0, 0, sign*250], 'rec': [[1000, 2000], [0, 0], sign*1100],
           'depth': sign*np.array([0, 300, 1000, 1200]), 'res': res,
           'freqtime': [0.1, 1.0], 'signal': signal, 'verb': 0}
    if func is bipole:  # Finite source, current density (product rule)
        inp['src'] = [-50, 50, 0, 20, sign*250, sign*260]
        inp['rec'] += [0, sign*10]
        inp['mrec'] = 'j'

    _, J = func(**inp, gradient='res')
    monkeypatch.setattr(empygrad, 'eta_seeds', fake_seeds)
    for gradient in [['res', 'lnres'], ['lnres', 'res']]:
        _, J_list = func(**inp, gradient=gradient)
        assert list(J_list) == gradient
        assert_allclose(J_list['res'], J, rtol=1e-10, atol=1e-50)
        assert_allclose(J_list['lnres'], J*res, rtol=1e-10, atol=1e-50)
