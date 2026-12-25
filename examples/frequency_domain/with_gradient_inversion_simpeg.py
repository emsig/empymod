r"""
Inversion with SimPEG
=====================

A 1D inversion of airborne frequency-domain EM data, using empymod as forward
modeller within the new, modular inversion framework of `SimPEG
<https://simpeg.xyz>`_. Survey, model, and data are the same as in the example
:ref:`sphx_glr_gallery_fdomain_with_gradient_inversion.py`, where the
Gauss-Newton inversion is written with NumPy only. Here, we only provide the
forward operator and its Jacobian, the framework does the rest.

We run two inversions:

1. **All subsurface layers are free**: 30 layers; a smooth inversion without
   any knowledge of the subsurface.
2. **Only the target layer is free**: the background and the interfaces of the
   target are known, and we invert for the resistivity of the target.

.. warning::

    The new inversion framework is **not stable yet**. It is under development
    in the repository `simpeg/inversion-design-ideas
    <https://github.com/simpeg/inversion-design-ideas>`_, and will eventually
    land in SimPEG. Its interface can change at any time. This example was
    written with version ``v0.0.1``.

To install the requirements:

.. code-block:: console

    pip install "empymod[grad]"
    pip install git+https://github.com/simpeg/inversion-design-ideas@v0.0.1

"""
import empymod
import discretize
import numpy as np
import inversion_ideas as ii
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
# empymod as a simulation
# -----------------------
#
# A simulation in the framework needs the number of parameters and data, a
# ``__call__`` that returns the predicted data, and a ``jacobian``. The model
# is :math:`m = \ln\rho` of the free layers; all other layers are fixed. With
# the chain rule, the Jacobian with respect to :math:`m_k` is
# :math:`\rho_k\,\partial d/\partial\rho_k`.
#
# The framework calls the simulation often with the same model (e.g., for the
# gradient and the Hessian); the decorator ``cache_on_model`` avoids computing
# the same result again.


class Simulation(ii.base.Simulation):
    """empymod simulation for the free layers of a layered model."""

    def __init__(self, depth, res, free):
        """Depths, resistivities, and which layers are free (all incl. air)."""
        self.depth = depth
        self.res = np.array(res, dtype=float)
        self.free = np.array(free, dtype=bool)

    @property
    def n_params(self):
        """Number of free layers."""
        return int(self.free.sum())

    @property
    def n_data(self):
        """Number of data (in-phase and quadrature)."""
        return 2*freq.size

    def resistivity(self, model):
        """Return the resistivities of all layers."""
        res = self.res.copy()
        res[self.free] = np.exp(model)
        return res

    @ii.decorators.cache_on_model
    def __call__(self, model):
        """Return data [in-phase, quadrature] (ppm)."""
        field = empymod.bipole(
            depth=self.depth, res=self.resistivity(model), xdirect=None,
            **survey
        )
        ppm = 1e6*field/primary
        return np.r_[ppm.real, ppm.imag]

    @ii.decorators.cache_on_model
    def jacobian(self, model):
        """Return the Jacobian dd/dm, shape (n_data, n_params)."""
        res = self.resistivity(model)
        _, jac = empymod.bipole(
            depth=self.depth, res=res, xdirect=None, gradient='res', **survey
        )
        jppm = 1e6*(jac*res)[:, self.free]/primary[:, None]
        return np.r_[jppm.real, jppm.imag]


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

# Simulation 1: All subsurface layers are free, only the air is fixed.
sim_all = Simulation(
    depth=depth,
    res=np.r_[res_air, res_true],
    free=np.r_[False, np.ones(depth.size, dtype=bool)],
)

# Synthetic data
d_clean = sim_all(np.log(res_true))
std = 0.02*np.abs(d_clean) + 2.0
rng = np.random.default_rng(1234)
d_obs = d_clean + std*rng.standard_normal(d_clean.size)

# Simulation 2: Air, overburden, target, and basement; only the target is free.
# The fixed layers have their true resistivities.
i_top, i_bottom = np.flatnonzero(np.diff(target)) + 1
depth_target = depth[[0, i_top, i_bottom]]
sim_target = Simulation(
    depth=depth_target,
    res=[res_air, 100, 10, 100],
    free=[False, False, True, False],
)

###############################################################################
# Check the Jacobian
# ~~~~~~~~~~~~~~~~~~
#
# For any new simulation it is worth comparing the Jacobian to finite
# differences; here for a random model and a random perturbation.

for name, sim in {'all': sim_all, 'target': sim_target}.items():
    m = np.log(50) + 0.3*rng.standard_normal(sim.n_params)
    dm = rng.standard_normal(sim.n_params)
    h = 1e-3
    fd = (sim(m + h*dm) - sim(m - h*dm))/(2*h)
    error = np.linalg.norm(sim.jacobian(m) @ dm - fd)/np.linalg.norm(fd)
    print(f"Relative difference to finite differences, {name:6s}: {error:.1e}")

###############################################################################
# Inversion
# ---------
#
# We minimize
#
# .. math::
#
#     \phi(m) = \phi_d(m) + \beta\,\phi_m(m) ,
#
# where :math:`\phi_d` is the data misfit and :math:`\phi_m` the
# regularization. The inversion is put together from independent building
# blocks, and each of them can be replaced by another one. The two inversions
# only differ in the simulation and the regularization. The trade-off parameter
# :math:`\beta` is halved each iteration. The inversion stops when the data are
# fitted within the noise, :math:`\chi = \phi_d/N < 1`, or when the model does
# not change any more; conditions can be combined with ``|`` and ``&``.


def invert(simulation, regularization, m0):
    """Run the inversion; returns the data misfit and the inversion."""

    # Data misfit
    data_misfit = ii.DataMisfit(d_obs, std, simulation)

    # Objective function; the starting beta balances the two terms
    beta = ii.hyperparams.CooledMultiplier(
        ii.utils.estimate_tradeoff_parameter(
            data_misfit, regularization, m0, seed=1234),
        cooling_factor=2,
    )
    phi = data_misfit + beta*regularization

    # Stop if the target misfit is reached or the model does not change
    stopping_criterion = (
        ii.conditions.ChiTarget(data_misfit) |
        ii.conditions.ModelChanged(rtol=1e-3)
    )

    # One Gauss-Newton step per beta
    inversion = ii.Inversion(
        phi,
        m0,
        minimizer=ii.minimize.GaussNewtonConjugateGradient(maxiter=1),
        directives=[beta.update],
        stopping_criterion=stopping_criterion,
        max_iterations=30,
        minimizer_kwargs={'preconditioner': ii.JacobiPreconditioner(phi)},
    )
    inversion.run(show_log=False)

    # Print a summary
    for i, model in enumerate(inversion.models):
        print(f"Iteration {i:2d}: chi = {data_misfit.chi_factor(model):7.2f}")

    return data_misfit, inversion


###############################################################################
# All subsurface layers are free
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# The regularization consists of the flatness (first derivative) and a small
# part of smallness (closeness to the starting model of 50 Ωm). It is defined
# on a 1D mesh, where the lower half-space has the thickness of the last layer.

thickness = np.diff(depth)
mesh = discretize.TensorMesh([np.r_[thickness, thickness[-1]]])

m0_all = np.full(sim_all.n_params, np.log(50))
reg_all = ii.create_tikhonov_regularization(
    mesh, alpha_s=1e-2, alpha_x=1.0, reference_model=m0_all)

misfit_all, inv_all = invert(sim_all, reg_all, m0_all)

###############################################################################
# Only the target layer is free
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# With only one parameter there is nothing to smooth, so smallness is enough.
# The mesh has the three subsurface layers, of which only the target is active;
# the thickness of the lower half-space has no influence.

mesh_target = discretize.TensorMesh([np.r_[np.diff(depth_target), 100]])

m0_target = np.full(sim_target.n_params, np.log(50))
reg_target = ii.Smallness(
    mesh_target, active_cells=sim_target.free[1:], reference_model=m0_target)

misfit_target, inv_target = invert(sim_target, reg_target, m0_target)

res_target = np.exp(inv_target.model[0])
print(f"\nTarget resistivity: {res_target:.1f} Ωm (true: 10)")

# Data misfit of the true model
chi_true = misfit_all.chi_factor(np.log(res_true))
print(f"chi of the true model: {chi_true:.2f}")

###############################################################################
# Results
# -------
#
# With all layers free, the inversion finds the conductive layer without any
# prior knowledge, but the recovered model is smooth. With only the target
# free, its resistivity is recovered well, as everything else is known.
#
# The second inversion does not reach :math:`\chi=1`, it stops because the
# model does not change any more. There are only 18 data, and for this
# realization of the noise even the true model has a :math:`\chi` of 1.7. One
# parameter cannot fit the noise; 30 parameters can, so the first inversion
# fits the data better than the true model does.

fig, axs = plt.subplots(1, 3, figsize=(11, 4.5), constrained_layout=True,
                        gridspec_kw={'width_ratios': [1, 1.4, 1]})


def staircase(depth, res):
    """Return x, y to plot a layered model as a staircase."""
    return np.repeat(res, 2), np.r_[0, np.repeat(depth[1:], 2), 250]


ax = axs[0]
ax.plot(*staircase(depth, res_true), 'k', label='True')
ax.plot(*staircase(depth, np.exp(m0_all)), '0.5', ls='--', label='Start')
ax.plot(*staircase(depth, np.exp(inv_all.model)), 'C0', lw=2,
        label='All layers free')
ax.plot(*staircase(depth_target, sim_target.resistivity(inv_target.model)[1:]),
        'C1--', lw=2, label='Only target free')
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
    ax.plot(freq, sim_all(inv_all.model)[sl], 'C0', lw=2,
            label='All layers free' if i == 0 else None)
    ax.plot(freq, sim_target(inv_target.model)[sl], 'C1--', lw=2,
            label='Only target free' if i == 0 else None)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('Secondary field (ppm)')
ax.set_title('Data fit')
ax.legend(fontsize=8)

ax = axs[2]
for misfit, inv, style, label in [
        (misfit_all, inv_all, 'C0o-', 'All layers free'),
        (misfit_target, inv_target, 'C1s--', 'Only target free')]:
    chi = [misfit.chi_factor(m) for m in inv.models]
    ax.semilogy(chi, style, label=label)
ax.axhline(1, color='k', ls=':', label=r'$\chi=1$')
ax.axhline(chi_true, color='0.5', ls='--', label='True model')
ax.set_xlabel('Iteration')
ax.set_ylabel(r'$\chi = \phi_d/N$')
ax.set_title('Convergence')
ax.legend(fontsize=8)

###############################################################################

empymod.Report(['inversion_ideas', 'simpeg', 'discretize', 'empygrad'])
