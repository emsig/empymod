import sys

import pytest
import numpy as np
from numpy.testing import assert_allclose

import empymod


def central_fd(func, res, h=1e-4, **kwargs):
    """Central finite-difference Jacobian with respect to `res`."""
    res = np.asarray(res, dtype=float)
    jac = []
    for k in range(res.size):
        res_p, res_m = res.copy(), res.copy()
        res_p[k] *= 1 + h
        res_m[k] *= 1 - h
        diff = func(res=res_p, **kwargs) - func(res=res_m, **kwargs)
        jac.append(diff/(2*h*res[k]))
    return np.stack(jac, axis=-1)


MODEL = {
    'depth': [0, 300, 1000, 1200],
    'res': [2e14, 0.3, 1, 50, 1],
    'verb': 0,
}


class TestGradient:

    def test_dipole(self):
        pytest.importorskip('empygrad')
        inp = {
            **MODEL,
            'src': [0, 0, 250],
            'rec': [np.arange(1, 11)*500, np.zeros(10), 300],
            'freqtime': [0.1, 1.0],
            'ab': 11,
        }

        # Without gradient: unchanged (also with explicit gradient=False).
        field = empymod.dipole(**inp)
        assert_allclose(empymod.dipole(**inp, gradient=False), field)

        # With gradient: (field, jac), field identical.
        out = empymod.dipole(**inp, gradient=True)
        assert isinstance(out, tuple)
        assert len(out) == 2
        em, jac = out
        assert_allclose(em, field)
        assert jac.shape == field.shape + (len(MODEL['res']), )

        # Jacobian vs central finite differences.
        fd = central_fd(empymod.dipole, **inp)
        assert_allclose(jac, fd, rtol=1e-5, atol=1e-6*np.abs(fd).max())

    def test_bipole(self):
        pytest.importorskip('empygrad')
        inp = {
            **MODEL,
            'src': [-50, 50, -20, 20, 240, 260],
            'rec': [np.arange(1, 6)*1000, np.zeros(5), 300, 20, 5],
            'freqtime': 0.5,
            'msrc': False,
            'mrec': True,
            'srcpts': 3,
        }

        field = empymod.bipole(**inp)
        em, jac = empymod.bipole(**inp, gradient=True)
        assert_allclose(em, field)
        assert jac.shape == field.shape + (len(MODEL['res']), )

        fd = central_fd(empymod.bipole, **inp)
        assert_allclose(jac, fd, rtol=1e-5, atol=1e-6*np.abs(fd).max())

    def test_missing_empygrad(self, monkeypatch):
        # A `None` entry in sys.modules makes `import empygrad` fail.
        monkeypatch.setitem(sys.modules, 'empygrad', None)
        inp = {**MODEL, 'src': [0, 0, 250, 0, 0], 'rec': [1000, 0, 300, 0, 0],
               'freqtime': 1.0}

        with pytest.warns(UserWarning, match='empygrad is missing'):
            assert empymod.dipole(**inp, gradient=True) is False
        with pytest.warns(UserWarning, match='empygrad is missing'):
            assert empymod.bipole(**inp, gradient=True) is False

        # Without gradient, empygrad is not needed.
        empymod.bipole(**inp)
        empymod.bipole(**inp, gradient=False)
