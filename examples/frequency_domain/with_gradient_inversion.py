r"""
Inversion with the Jacobian
===========================

A minimal 1D inversion of airborne frequency-domain EM data, using the Jacobian
returned by ``gradient='res'`` in a Gauss-Newton scheme. It uses only NumPy;
the point is to show how the Jacobian enters an inversion, not to provide a
production-ready inversion code (for that, see, e.g., `SimPEG
<https://simpeg.xyz>`_).

The system is simplified to a horizontal coplanar coil pair (vertical magnetic
dipoles), 8 m apart, 30 m above the ground, at nine frequencies. The data are
the in-phase and quadrature parts of the secondary field (``xdirect=None``), in
ppm of the primary field.

The computation of the Jacobian requires the optional dependency `empygrad
<https://github.com/emsig/empygrad>`_ (``pip install empygrad`` or
``conda install -c conda-forge empygrad``).

This example was contributed by Wouter Deleersnyder (`@WouterDls
<https://github.com/WouterDls>`_).

"""
import empymod
import numpy as np
import matplotlib.pyplot as plt
plt.style.use('ggplot')

###############################################################################
# Setup
# -----
#
# Survey and forward operator
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# The model consists of 30 layers with thicknesses increasing with depth, plus
# the air. We invert for :math:`m = \ln\rho` of the subsurface layers, which
# keeps the resistivities positive. With the chain rule, the Jacobian with
# respect to :math:`m_k` is :math:`\rho_k\,\partial d/\partial\rho_k`.

depth = np.r_[0, np.cumsum(np.geomspace(2, 15, 29))]  # Interfaces (m)
zc = np.r_[depth[:-1] + np.diff(depth)/2, depth[-1]]   # For plotting
freq = np.geomspace(300, 100e3, 9)                     # Frequencies (Hz)

survey = {
    'src': [0, 0, -30, 0, 90],  # x, y, z, azimuth, dip: vertical, at 30 m
    'rec': [8, 0, -30, 0, 90],
    'depth': depth,
    'freqtime': freq,
    'msrc': True,
    'mrec': True,
    'verb': 1,
}

# Primary field (free space) to normalize the data to ppm.
primary = empymod.bipole(**{**survey, 'depth': []}, res=2e14)


def forward(m, gradient=False):
    """Return data [in-phase, quadrature] (ppm), and optionally J = dd/dm."""
    res = np.r_[2e14, np.exp(m)]  # Air is fixed
    out = empymod.bipole(res=res, xdirect=None, gradient=gradient, **survey)
    if not gradient:
        ppm = 1e6*out/primary
        return np.r_[ppm.real, ppm.imag]
    field, jac = out
    ppm = 1e6*field/primary
    jppm = 1e6*jac[:, 1:]*res[1:]/primary[:, None]  # Chain rule: d/dln(rho)
    return np.r_[ppm.real, ppm.imag], np.r_[jppm.real, jppm.imag]


###############################################################################
# Synthetic data
# ~~~~~~~~~~~~~~
#
# A 100 Ωm background with a 10 Ωm layer between about 20 and 40 m depth.
# Gaussian noise with a standard deviation of 2 % plus 2 ppm is added.

m_true = np.full(depth.size, np.log(100))
m_true[(zc >= 20) & (zc < 40)] = np.log(10)

d_clean = forward(m_true)
std = 0.02*np.abs(d_clean) + 2.0
rng = np.random.default_rng(1234)
d_obs = d_clean + std*rng.standard_normal(d_clean.size)

###############################################################################
# Inversion
# ---------
#
# Gauss-Newton
# ~~~~~~~~~~~~
#
# We minimize
#
# .. math::
#
#     \phi(m) = \|W_d\,(d(m) - d^\text{obs})\|^2 + \beta\,\|R\,(m-m_0)\|^2 ,
#
# where :math:`W_d` contains the inverse data standard deviations, and
# :math:`R` is a first-difference operator (smoothness) with a small identity
# part (closeness to the starting model :math:`m_0`). Each iteration requires
# one call with ``gradient='res'`` and solves
#
# .. math::
#
#     (G^T G + \beta R^T R)\,\Delta m =
#     -G^T W_d\,(d(m) - d^\text{obs}) - \beta R^T R\,(m-m_0) ,
#
# with :math:`G = W_d J`, followed by a simple step-length halving. The
# regularization parameter :math:`\beta` is halved each iteration until the
# data misfit reaches the number of data, :math:`\phi_d \le N`.

nl = depth.size
Wd = 1/std
R = np.vstack([np.diff(np.eye(nl), axis=0), 0.01*np.eye(nl)])
RtR = R.T @ R

m0 = np.full(nl, np.log(50))  # Starting and reference model: 50 Ωm
m = m0.copy()
beta = 10.0
n_data = d_obs.size


def misfit(m, beta):
    phi_d = np.sum((Wd*(forward(m) - d_obs))**2)
    phi_m = np.sum((R @ (m - m0))**2)
    return phi_d, phi_d + beta*phi_m


phi_d_hist = [misfit(m, beta)[0]]
for it in range(20):
    d_pred, jac = forward(m, gradient='res')
    G = Wd[:, None]*jac
    rhs = -G.T @ (Wd*(d_pred - d_obs)) - beta*RtR @ (m - m0)
    dm = np.linalg.solve(G.T @ G + beta*RtR, rhs)

    phi_old = misfit(m, beta)[1]
    step = 1.0
    while misfit(m + step*dm, beta)[1] > phi_old and step > 1e-3:
        step /= 2
    m = m + step*dm

    phi_d = misfit(m, beta)[0]
    phi_d_hist.append(phi_d)
    print(f"Iteration {it+1:2d}: phi_d = {phi_d:8.2f} (target {n_data}); "
          f"beta = {beta:.3g}; step = {step:.3g}")
    if phi_d <= n_data:
        break
    beta /= 2

###############################################################################
# Results
# ~~~~~~~
#
# The recovered model is smooth, as imposed by the regularization; it locates
# the conductive layer, and the data are fitted within the noise. The
# resolution decreases with depth, and the deeper part of the model is
# increasingly governed by the regularization.

fig, axs = plt.subplots(1, 3, figsize=(11, 4.5), constrained_layout=True,
                        gridspec_kw={'width_ratios': [1, 1.4, 1]})


def staircase(m):
    """Return x, y to plot a layered model as a staircase."""
    zmax = 100
    return (np.repeat(np.exp(m), 2),
            np.r_[0, np.repeat(depth[1:], 2), zmax])


ax = axs[0]
ax.plot(*staircase(m_true), 'k', label='True')
ax.plot(*staircase(m0), 'C1--', label='Start')
ax.plot(*staircase(m), 'C0', lw=2, label='Recovered')
ax.set_xscale('log')
ax.set_xlim(5, 300)
ax.set_ylim(100, 0)
ax.set_xlabel('Resistivity (Ωm)')
ax.set_ylabel('Depth (m)')
ax.set_title('Model')
ax.legend()

ax = axs[1]
d_pred = forward(m)
nf = freq.size
for i, (name, c) in enumerate([('In-phase', 'C0'), ('Quadrature', 'C1')]):
    sl = slice(i*nf, (i+1)*nf)
    ax.errorbar(freq, d_obs[sl], yerr=std[sl], fmt='o', color=c, ms=4,
                label=f'{name}, observed')
    ax.plot(freq, d_pred[sl], '-', color=c, label=f'{name}, predicted')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('Secondary field (ppm)')
ax.set_title('Data fit')
ax.legend(fontsize=8)

ax = axs[2]
ax.semilogy(phi_d_hist, 'o-')
ax.axhline(n_data, color='k', ls='--', label=f'Target ({n_data})')
ax.set_xlabel('Iteration')
ax.set_ylabel(r'Data misfit $\phi_d$')
ax.set_title('Convergence')
ax.legend()

###############################################################################

empymod.Report()
