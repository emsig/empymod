r"""Tests of the C-kernel (`empymod._ckernel`, `ht='cdlf'`).

The Numba kernel (`empymod.kernel`) is the reference: the C-kernel must give
the same result, to rounding, for every case the Numba kernel handles. The
tests therefore compare the two directly, over all 35 source-receiver
combinations (<ab>, msrc, mrec) and every layer geometry the code branches on:

- receiver below / above / in the source layer;
- source and/or receiver in the first or the last layer;
- one, two, or more layers between source and receiver (loops in `fields`);
- source and receiver at the same depth, or less than 1 m apart;
- a single layer (fullspace), where no reflections are computed;
- direct field in the wavenumber domain (xdirect=False) or not.

The grid catches the direct-field bugs fixed in the C code; uninitialised
memory has its own test, as it only shows when the memory holds NaN. Then
model-level tests through `empymod.bipole/dipole` with `ht='cdlf'`.
"""
import os
import sys
import ctypes
import ctypes.util

import pytest
import numpy as np
from numpy.testing import assert_allclose
from scipy.constants import mu_0, epsilon_0

import empymod
from empymod import kernel, filters, _ckernel

# Model-level tests compare ht='cdlf' with ht='dlf'; with EMPYMOD_CKERNEL set
# (tests/conftest.py) both are C, and the comparison would prove nothing.
numba_reference = pytest.mark.skipif(
    bool(os.environ.get('EMPYMOD_CKERNEL')),
    reason="EMPYMOD_CKERNEL: ht='dlf' runs in C too")

pytestmark = pytest.mark.skipif(
    not os.path.isfile(os.path.join(_ckernel.path, 'wavenumber.so')),
    reason="C-kernel not built (run `make -C empymod`)")

# Both kernels do the same operations in nearly the same order; differences
# come only from rounding (e.g. x/(4pi) vs x*(1/(4pi)), libm vs LLVM exp).
RTOL = 1e-10


def allclose(actual, desired, rtol=RTOL):
    """assert_allclose with an atol relative to the largest value.

    Values many orders below the maximum (deep evanescent wavenumbers) only
    need to agree to an absolute tolerance; NaN/inf must be in the same places.
    """
    if desired is None:
        assert actual is None
        return
    finite = np.isfinite(desired)
    scale = np.max(np.abs(desired[finite])) if finite.any() else 0.0
    assert_allclose(actual, desired, rtol=rtol, atol=rtol*scale*1e-3)


def assert_close_to_max(actual, desired, rtol):
    """max|actual - desired| <= rtol * max|desired| (model responses)."""
    actual, desired = np.asarray(actual), np.asarray(desired)
    assert actual.shape == desired.shape
    scale = np.max(np.abs(desired))
    err = np.max(np.abs(actual - desired))
    assert err <= rtol*scale, f"max diff {err:.3e} > {rtol:g} * {scale:.3e}"


# All (ab, msrc, mrec) combinations (as in tests/create_data/kernel.py)
ABS = []
for mrec in [False, True]:
    for ab in (np.arange(1, 7)[None, :] +
               np.array([10, 20, 30])[:, None]).ravel():
        if ab == 36:
            continue
        msrc = ab % 10 > 3
        if mrec:
            msrc = not msrc
        ABS.append((int(ab), bool(msrc), bool(mrec)))


def model(nlayer=6, nfreq=3):
    """Strongly anisotropic, electric and magnetic layered model."""
    freq = np.array([0.003, 2.5, 1e6])[:nfreq]
    res = np.array([3, .3, 10, 4, 3, 1])[:nlayer]
    aniso = np.array([1, .5, 3, 1, 2, 1])[:nlayer]
    epermH = np.array([80, 100, 3, 8, 1, 1])[:nlayer]
    epermV = np.array([100, 30, 1, 10, 68, 9])[:nlayer]
    mpermH = np.array([.5, 100, 30, 1, 30, 1])[:nlayer]
    mpermV = np.array([2, 1, 30, 9, 50, 1])[:nlayer]
    depth = np.array([-np.inf, 0, 150, 300, 500, 600])[:nlayer]
    w = 2j*np.pi*freq
    filt = filters.Hankel().key_51_2012
    return {
        'depth': depth,
        'etaH': 1/res + np.outer(w, epermH*epsilon_0),
        'etaV': 1/(res*aniso*aniso) + np.outer(w, epermV*epsilon_0),
        'zetaH': np.outer(w, mpermH*mu_0),
        'zetaV': np.outer(w, mpermV*mu_0),
        'lambd': filt.base/np.array([0.001, 1, 100, 10000])[:, None],
    }


# (name, zsrc, zrec, nlayer); layers are found from the depths.
# Interfaces at 0, 150, 300, 500, 600 => layers 0 (z<0) .. 5 (z>=600).
GEOMETRIES = [
    ('rec-below-src-last', 100., 650., 6),       # nlsr = 5, rec in last
    ('rec-below-src-mid', 100., 520., 6),        # nlsr = 4, rec not last
    ('rec-below-adjacent', 200., 350., 6),       # nlsr = 2
    ('rec-above-src-first', 550., -30., 6),      # nlsr = 5, rec in first
    ('rec-above-src-mid', 550., 120., 6),        # nlsr = 4, rec not first
    ('rec-above-adjacent', 350., 200., 6),       # nlsr = 2
    ('src-first-rec-last', -50., 700., 6),       # src in first layer
    ('src-last-rec-first', 700., -50., 6),       # src in last layer
    ('same-layer-mid-down', 160., 280., 6),      # zrec > zsrc
    ('same-layer-mid-up', 280., 160., 6),        # zrec < zsrc
    ('same-layer-mid-equal', 220., 220., 6),     # zrec == zsrc
    ('same-layer-mid-close', 220., 220.4, 6),    # |zrec-zsrc| < 1
    ('same-layer-first', -80., -20., 6),         # both in first layer
    ('same-layer-last', 610., 650., 6),          # both in last layer
    ('two-layers-same', 50., 90., 2),            # nlayer = 2
    ('two-layers-across', -10., 30., 2),
    ('fullspace', 0., 0.7, 1),                   # nlayer = 1
]


def layer(z, depth):
    """Layer index of z (same convention as empymod.utils.get_layer_nr)."""
    return int(np.sum(depth <= z) - 1) if depth.size > 1 else 0


def geometry(name, zsrc, zrec, nlayer):
    inp = model(nlayer)
    inp['zsrc'], inp['zrec'] = zsrc, zrec
    inp['lsrc'] = layer(zsrc, inp['depth'])
    inp['lrec'] = layer(zrec, inp['depth'])
    return inp


@pytest.mark.parametrize("xdirect", [False, True])
@pytest.mark.parametrize("ab, msrc, mrec", ABS)
@pytest.mark.parametrize("geo", GEOMETRIES, ids=[g[0] for g in GEOMETRIES])
def test_wavenumber_and_greenfct_vs_numba(geo, ab, msrc, mrec, xdirect):
    inp = geometry(*geo)
    # A fullspace without direct field is zero everywhere; keep it anyway.
    args = dict(ab=ab, msrc=msrc, mrec=mrec, xdirect=xdirect, **inp)

    c_green = _ckernel.greenfct(**args)
    n_green = kernel.greenfct(**args)
    allclose(c_green[0], n_green[0])
    allclose(c_green[1], n_green[1])

    c_wave = _ckernel.wavenumber(**args)
    n_wave = kernel.wavenumber(**args)
    for c, n in zip(c_wave, n_wave):
        allclose(c, n)


REFL_GEOMETRIES = [g for g in GEOMETRIES if g[3] > 1]


@pytest.mark.parametrize("geo", REFL_GEOMETRIES,
                         ids=[g[0] for g in REFL_GEOMETRIES])
@pytest.mark.parametrize("TM", [True, False])
def test_reflections_and_fields_vs_numba(geo, TM):
    inp = geometry(*geo)
    e_zH = inp['etaH'] if TM else inp['zetaH']
    e_zV = inp['etaV'] if TM else inp['zetaV']
    z_eH = inp['zetaH'] if TM else inp['etaH']
    l2 = inp['lambd'][None, :, None, :]**2
    Gam = np.sqrt((e_zH/e_zV)[:, None, :, None]*l2 +
                  (z_eH*e_zH)[:, None, :, None])

    Rp, Rm = kernel.reflections(inp['depth'], e_zH, Gam, inp['lrec'],
                                inp['lsrc'])
    cRp, cRm = _ckernel.reflections(inp['depth'], e_zH, Gam, inp['lrec'],
                                    inp['lsrc'])
    assert cRp.shape == Rp.shape
    allclose(cRp, Rp)
    allclose(cRm, Rm)

    # Covers Rp.shape[2] != nlayer (the wrapper used to take nlayer from Rp).
    for ab in [11, 13, 16, 33]:
        Pu, Pd = kernel.fields(inp['depth'], Rp, Rm, Gam, inp['lrec'],
                               inp['lsrc'], inp['zsrc'], ab, TM)
        cPu, cPd = _ckernel.fields(inp['depth'], Rp, Rm, Gam, inp['lrec'],
                                   inp['lsrc'], inp['zsrc'], ab, TM)
        allclose(cPu, Pu)
        allclose(cPd, Pd)


@pytest.mark.skipif(sys.platform == 'win32',
                    reason="poisons the C runtime's malloc via libc")
@pytest.mark.parametrize("geo", ['same-layer-first', 'same-layer-last',
                                 'rec-above-src-first',
                                 'rec-below-src-last'])
def test_uninitialised_propagators(geo):
    # Wu/Wd were malloc'ed and, with the receiver in the first or
    # last layer, read before being written. They are then multiplied by
    # zero, which hides the bug unless the stale memory holds NaN/inf.
    # So: hand malloc NaN-filled blocks of exactly that size first.
    inp = geometry(*[g for g in GEOMETRIES if g[0] == geo][0])
    for ab in [11, 13, 33]:
        args = dict(ab=ab, msrc=False, mrec=False, xdirect=False, **inp)
        ref = kernel.greenfct(**args)
        _poison_heap(ref[0].nbytes)
        out = _ckernel.greenfct(**args)
        allclose(out[0], ref[0])
        allclose(out[1], ref[1])


def _poison_heap(nbytes, nblocks=16):
    """Leave freed, NaN-filled blocks of `nbytes` for the next mallocs."""
    libc = ctypes.CDLL(ctypes.util.find_library('c'))
    libc.malloc.restype = ctypes.c_void_p
    libc.malloc.argtypes = [ctypes.c_size_t]
    libc.free.argtypes = [ctypes.c_void_p]
    ptrs = [libc.malloc(nbytes) for _ in range(nblocks)]
    for ptr in ptrs:
        ctypes.memset(ptr, 0xFF, nbytes)  # all bits set: a NaN
    for ptr in reversed(ptrs):
        libc.free(ptr)


@pytest.mark.parametrize("ab, msrc, mrec", ABS)
def test_laplace_domain_real_inputs(ab, msrc, mrec):
    # Real eta/zeta (Laplace domain, freqtime < 0): real output, like Numba.
    inp = geometry('rec-below-src-mid', 100., 520., 6)
    for key in ['etaH', 'etaV', 'zetaH', 'zetaV']:
        inp[key] = np.abs(inp[key])
    args = dict(ab=ab, msrc=msrc, mrec=mrec, xdirect=False, **inp)
    for c, n in zip(_ckernel.wavenumber(**args), kernel.wavenumber(**args)):
        if n is not None:
            assert c.dtype == n.dtype == np.float64
        allclose(c, n)


@numba_reference
def test_dipole_laplace_domain():
    inp = dict(src=[0, 0, 100], rec=[np.arange(1, 11)*200, 0, 200],
               depth=[0, 300], res=[2e14, 10, 100], freqtime=[-1, -10],
               ab=12, verb=1)
    ref = empymod.dipole(ht='dlf', **inp)
    out = empymod.dipole(ht='cdlf', **inp)
    assert out.dtype == ref.dtype
    assert_close_to_max(out, ref, 1e-9)


def test_input_conversion():
    # Non-contiguous, integer, and 0-d array inputs are converted, not
    # misread as raw memory.
    inp = geometry('rec-below-src-mid', 100., 520., 6)
    args = dict(ab=11, msrc=False, mrec=False, xdirect=False, **inp)
    ref = kernel.wavenumber(**args)

    big = np.zeros((inp['etaH'].shape[0], 2*inp['etaH'].shape[1]),
                   dtype=complex)
    big[:, ::2] = inp['etaH']
    args2 = dict(args, etaH=big[:, ::2], lsrc=np.array(inp['lsrc']),
                 lrec=np.int64(inp['lrec']), zsrc=np.float32(100.))
    assert not args2['etaH'].flags['C_CONTIGUOUS']
    out = _ckernel.wavenumber(**args2)
    for c, n in zip(out, ref):
        allclose(c, n)


def test_not_built(monkeypatch, tmp_path):
    # empymod imports without the library; the error comes on first use.
    monkeypatch.setattr(_ckernel, '_LIB', None)
    monkeypatch.setattr(_ckernel, 'path', str(tmp_path))
    with pytest.raises(OSError, match="wavenumber.so"):
        _ckernel.greenfct(**geometry('x', 100., 520., 6), ab=11, msrc=False,
                          mrec=False, xdirect=False)


# Model-level: complete responses, through the full empymod pipeline.
#
# The DLF sum can be badly conditioned: for the land model (source just below
# the air interface, vertical components) sum|f_i PJ_i| / |sum f_i PJ_i|
# reaches 5e10. Kernel values that agree to 1e-13 then give responses that
# differ by up to ~1e-6 (relative to the largest value), between Numba and the
# pure-Python kernel just as between Numba and C. The tolerance is set per
# model from that measurement; the kernel tests above are the tight ones.
MODEL_RTOL = {'land-csem': 1e-5}

MODELS = {
    'land-csem': dict(src=[0, 0, 0.1], rec=[np.arange(1, 11)*500, 0, 0.2],
                      depth=[0, 300, 1000, 1200],
                      res=[2e14, 10, 100, 10, 100], freqtime=[0.1, 1, 10]),
    'marine-csem': dict(src=[0, 0, 950], rec=[np.arange(1, 21)*400, 0, 1000],
                        depth=[0, 1000, 2000, 2100],
                        res=[2e14, 0.3, 1, 50, 1], aniso=[1, 1, 1.5, 1, 2],
                        freqtime=[0.1, 0.5, 1]),
    'same-layer': dict(src=[0, 0, 500], rec=[np.arange(1, 11)*200, 50, 500],
                       depth=[0, 300, 1000], res=[2e14, 10, 3, 30],
                       freqtime=[1, 10]),
    'fullspace': dict(src=[0, 0, 0], rec=[np.arange(1, 11)*100, 0, 10],
                      depth=[], res=10, freqtime=[1, 10]),
}


@numba_reference
@pytest.mark.parametrize("name", list(MODELS))
@pytest.mark.parametrize("ab", [11, 12, 13, 31, 33, 14, 16, 41, 66])
@pytest.mark.parametrize("pts_per_dec", [0, -1, 10])
@pytest.mark.parametrize("xdirect", [False, None])
def test_dipole_cdlf_vs_dlf(name, ab, pts_per_dec, xdirect):
    inp = dict(MODELS[name], ab=ab, xdirect=xdirect, verb=1,
               htarg={'pts_per_dec': pts_per_dec})
    ref = empymod.dipole(ht='dlf', **inp)
    out = empymod.dipole(ht='cdlf', **inp)
    assert_close_to_max(out, ref, MODEL_RTOL.get(name, 1e-9))


@numba_reference
def test_bipole_time_domain_cdlf_vs_dlf():
    # Time domain: many frequencies, loop over offsets, finite-length dipole.
    inp = dict(src=[-50, 50, 0, 0, 100, 100], rec=[2000, 500, 200, 20, 0],
               depth=[0, 500, 525], res=[2e14, 20, 500, 20],
               freqtime=[0.01, 0.1, 1, 10], signal=0, srcpts=5,
               loop='off', verb=1)
    ref = empymod.bipole(ht='dlf', **inp)
    out = empymod.bipole(ht='cdlf', **inp)
    assert_close_to_max(out, ref, 1e-9)
