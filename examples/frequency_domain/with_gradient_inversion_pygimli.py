r"""
Inversion with pyGIMLi
======================

A 1D inversion of airborne frequency-domain EM data, using empymod as forward
modeller within the inversion framework of `pyGIMLi
<https://www.pygimli.org>`_. Survey, model, and data are the same as in the
example :ref:`sphx_glr_gallery_fdomain_with_gradient_inversion.py`, where the
Gauss-Newton inversion is written with NumPy only. Here, we only provide the
forward operator and its Jacobian, pyGIMLi does the rest.

We run two inversions:

1. **All subsurface layers are free**: 30 layers; a smooth inversion without
   any knowledge of the subsurface.
2. **Only the target layer is free**: the background and the interfaces of the
   target are known, and we invert for the resistivity of the target.

To install the requirements (use conda for pyGIMLi; with pip, the OpenMP
libraries of pyGIMLi and numba can clash on macOS):

.. code-block:: console

    conda install -c gimli -c conda-forge pygimli "empymod>=2.7"
    pip install empygrad

"""
import empymod
import numpy as np
import pygimli as pg
import matplotlib.pyplot as plt
plt.style.use('ggplot')

###############################################################################
# Survey
# ------
#
# A horizontal coplanar coil pair (vertical magnetic dipoles), 8 m apart, 30 m
# above the ground, at nine frequencies. The data are the in-phase and
# quadrature parts of the secondary field (``xdirect=None``), in ppm of the
# primary field.

freq = np.geomspace(300, 100e3, 9)  # Frequencies (Hz)

survey = {
    'src': [0, 0, -30, 0, 90],  # x, y, z, azimuth, dip: vertical, at 30 m
    'rec': [8, 0, -30, 0, 90],
    'freqtime': freq,
    'msrc': True,
    'mrec': True,
    'verb': 1,
}

# Primary field (free space) to normalize the data to ppm.
primary = empymod.bipole(depth=[], res=2e14, **survey)

###############################################################################
# empymod as a forward operator
# -----------------------------
#
# A forward operator in pyGIMLi needs a ``response``, which returns the
# predicted data, and optionally ``createJacobian``, which fills the Jacobian
# (otherwise, pyGIMLi computes it with finite differences). The model consists
# of the resistivities of the free layers; all other layers are fixed.
#
# By default, pyGIMLi inverts for the logarithm of the model, which keeps the
# resistivities positive. It applies the chain rule itself, so the Jacobian is
# the derivative with respect to resistivity, as returned by empymod.


class ForwardOperator(pg.Modelling):
    """empymod forward operator for the free layers of a layered model."""

    def __init__(self, depth, res, free):
        """Depths, resistivities, and which layers are free (all incl. air)."""
        super().__init__()
        self.depth = depth
        self.res = np.array(res, dtype=float)
        self.free = np.array(free, dtype=bool)
        self.n_params = int(self.free.sum())

        # 1D mesh with one cell per free layer, used for the regularization
        self.setMesh(pg.meshtools.createMesh1D(self.n_params))

        # Matrix for the Jacobian
        self.jac = pg.Matrix()
        self.setJacobian(self.jac)

    def resistivity(self, model):
        """Return the resistivities of all layers."""
        res = self.res.copy()
        res[self.free] = np.asarray(model)
        return res

    def response(self, model):
        """Return data [in-phase, quadrature] (ppm)."""
        field = empymod.bipole(
            depth=self.depth, res=self.resistivity(model), xdirect=None,
            **survey
        )
        ppm = 1e6*field/primary
        return np.r_[ppm.real, ppm.imag]

    def createJacobian(self, model):
        """Fill the Jacobian dd/dres, shape (n_data, n_params)."""
        _, jac = empymod.bipole(
            depth=self.depth, res=self.resistivity(model), xdirect=None,
            gradient='res', **survey
        )
        jppm = 1e6*jac[:, self.free]/primary[:, None]
        jppm = np.r_[jppm.real, jppm.imag]
        self.jac.resize(*jppm.shape)
        for i, row in enumerate(jppm):
            self.jac.setRow(i, row)


###############################################################################
# Model and synthetic data
# ------------------------
#
# The subsurface consists of 30 layers with thicknesses increasing with depth.
# The true model is a 100 Ωm background with a 10 Ωm layer between about 20 and
# 40 m depth. Gaussian noise with a standard deviation of 2 % plus 2 ppm is
# added.

depth = np.r_[0, np.cumsum(np.geomspace(2, 15, 29))]  # Interfaces (m)
zc = np.r_[depth[:-1] + np.diff(depth)/2, depth[-1]]
target = (zc >= 20) & (zc < 40)

res_air = 2e14
res_true = np.where(target, 10., 100.)

# Forward operator 1: All subsurface layers are free, only the air is fixed.
fop_all = ForwardOperator(
    depth=depth,
    res=np.r_[res_air, res_true],
    free=np.r_[False, np.ones(depth.size, dtype=bool)],
)

# Synthetic data
d_clean = fop_all.response(res_true)
std = 0.02*np.abs(d_clean) + 2.0
rng = np.random.default_rng(1234)
d_obs = d_clean + std*rng.standard_normal(d_clean.size)

# Forward operator 2: Air, overburden, target, and basement; only the target is
# free. The fixed layers have their true resistivities.
i_top, i_bottom = np.flatnonzero(np.diff(target)) + 1
depth_target = depth[[0, i_top, i_bottom]]
fop_target = ForwardOperator(
    depth=depth_target,
    res=[res_air, 100, 10, 100],
    free=[False, False, True, False],
)

###############################################################################
# Check the Jacobian
# ~~~~~~~~~~~~~~~~~~
#
# For any new forward operator it is worth comparing the Jacobian to finite
# differences; here for a random model and a random perturbation.

for name, fop in {'all': fop_all, 'target': fop_target}.items():
    res = 50*np.exp(0.3*rng.standard_normal(fop.n_params))
    dres = res*rng.standard_normal(fop.n_params)
    h = 1e-3
    fd = (fop.response(res + h*dres) - fop.response(res - h*dres))/(2*h)
    fop.createJacobian(res)
    error = np.linalg.norm(pg.utils.gmat2numpy(fop.jacobian()) @ dres - fd)
    error /= np.linalg.norm(fd)
    print(f"Relative difference to finite differences, {name:6s}: {error:.1e}")

###############################################################################
# Inversion
# ---------
#
# pyGIMLi minimizes
#
# .. math::
#
#     \phi(m) = \phi_d(m) + \lambda\,\phi_m(m) ,
#
# where :math:`\phi_d` is the data misfit and :math:`\phi_m` the
# regularization, with a Gauss-Newton scheme and a line search. The two
# inversions only differ in the forward operator and in the constraint type
# ``cType`` of the regularization. The trade-off parameter :math:`\lambda` is
# halved each iteration. The inversion stops when the data are fitted within
# the noise, :math:`\chi^2 = \phi_d/N \le 1`, or when the objective function
# hardly decreases any more.


def invert(fop, cType):
    """Run the inversion, starting from 50 Ωm; returns the inversion."""
    inversion = pg.Inversion(fop=fop)
    inversion.setRegularization(cType=cType)
    inversion.run(
        d_obs,
        absoluteError=std,
        startModel=np.full(fop.n_params, 50.0),
        isReference=True,  # Starting model is also the reference model
        lam=100,
        lambdaFactor=0.5,
        maxIter=30,
        verbose=False,
    )

    # Print a summary
    for i, chi2 in enumerate(inversion.chi2History):
        print(f"Iteration {i:2d}: chi^2 = {chi2:7.2f}")

    return inversion


###############################################################################
# All subsurface layers are free
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# The regularization is the first derivative (``cType=1``), which yields a
# smooth model.

inv_all = invert(fop_all, cType=1)

###############################################################################
# Only the target layer is free
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# With only one parameter there is nothing to smooth, so we use damping
# (``cType=0``), the closeness to the starting model.

inv_target = invert(fop_target, cType=0)

print(f"\nTarget resistivity: {inv_target.model[0]:.1f} Ωm (true: 10)")

# Data misfit of the true model
chi2_true = np.mean(((d_clean - d_obs)/std)**2)
print(f"chi^2 of the true model: {chi2_true:.2f}")

###############################################################################
# Results
# -------
#
# With all layers free, the inversion finds the conductive layer without any
# prior knowledge, but the recovered model is smooth. With only the target
# free, its resistivity is recovered well, as everything else is known.
#
# The second inversion does not reach :math:`\chi^2=1`, it stops because the
# objective function hardly decreases any more. There are only 18 data, and for
# this realization of the noise even the true model has a :math:`\chi^2` of
# 1.7. One parameter cannot fit the noise; 30 parameters can, so the first
# inversion fits the data better than the true model does.

fig, axs = plt.subplots(1, 3, figsize=(11, 4.5), constrained_layout=True,
                        gridspec_kw={'width_ratios': [1, 1.4, 1]})


def staircase(depth, res):
    """Return x, y to plot a layered model as a staircase."""
    return np.repeat(res, 2), np.r_[0, np.repeat(depth[1:], 2), 250]


ax = axs[0]
ax.plot(*staircase(depth, res_true), 'k', label='True')
ax.plot(*staircase(depth, np.full(depth.size, 50)), '0.5', ls='--',
        label='Start')
ax.plot(*staircase(depth, inv_all.model), 'C0', lw=2,
        label='All layers free')
res_target = fop_target.resistivity(inv_target.model)[1:]
ax.plot(*staircase(depth_target, res_target), 'C1--', lw=2,
        label='Only target free')
ax.set_xscale('log')
ax.set_xlim(3, 400)
ax.set_ylim(100, 0)
ax.set_xlabel('Resistivity (Ωm)')
ax.set_ylabel('Depth (m)')
ax.set_title('Model')
ax.legend(fontsize=8, loc='lower left')

ax = axs[1]
nf = freq.size
for i, (name, marker) in enumerate([('In-phase', 'o'), ('Quadrature', 's')]):
    sl = slice(i*nf, (i+1)*nf)
    ax.errorbar(freq, d_obs[sl], yerr=std[sl], fmt=marker, color='k', ms=4,
                label=f'{name}, observed')
    ax.plot(freq, fop_all.response(inv_all.model)[sl], 'C0', lw=2,
            label='All layers free' if i == 0 else None)
    ax.plot(freq, fop_target.response(inv_target.model)[sl], 'C1--', lw=2,
            label='Only target free' if i == 0 else None)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('Secondary field (ppm)')
ax.set_title('Data fit')
ax.legend(fontsize=8)

ax = axs[2]
ax.semilogy(inv_all.chi2History, 'C0o-', label='All layers free')
ax.semilogy(inv_target.chi2History, 'C1s--', label='Only target free')
ax.axhline(1, color='k', ls=':', label=r'$\chi^2=1$')
ax.axhline(chi2_true, color='0.5', ls='--', label='True model')
ax.set_xlabel('Iteration')
ax.set_ylabel(r'$\chi^2 = \phi_d/N$')
ax.set_title('Convergence')
ax.legend(fontsize=8)

###############################################################################

empymod.Report(['pygimli', 'pgcore', 'empygrad'])
