r"""
Airborne TEM: sensitivity in time
=================================

Sensitivity of an airborne time-domain EM (TEM) measurement to the subsurface,
computed from the Jacobian returned by ``gradient='res'``: which depths
contribute at which times after the current is switched off?

The system is simplified to a horizontal transmitter loop and a horizontal
receiver loop (vertical magnetic dipoles, ``msrc='b'``), 30 m above the ground
and 15 m apart, measuring the vertical magnetic field after switch-off
(``signal=-1``). Source and receiver are in the air layer; the Jacobian is
computed in the frequency domain and transformed to time like the field.

We use the normalized sensitivity

.. math::

    S_k = \frac{\partial \ln B}{\partial \ln\rho_k}
        = \frac{\rho_k}{B}\frac{\partial B}{\partial\rho_k} ,

the relative change of the field for a relative change of the resistivity of
layer :math:`k`.

The computation of the Jacobian requires the optional dependency `empygrad
<https://github.com/emsig/empygrad>`_ (``pip install empygrad`` or
``conda install -c conda-forge empygrad``).

This example was contributed by Wouter Deleersnyder (`@WouterDls
<https://github.com/WouterDls>`_).

"""
import empymod
import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import mu_0
plt.style.use('ggplot')

###############################################################################
# Model
# -----
#
# A 100 Ωm background with a 10 Ωm conductor between 60 and 90 m depth, above
# a 300 Ωm basement from 200 m. The model is discretized into 5 m thick layers
# down to 300 m, so that the Jacobian resolves the sensitivity in depth.

dz = 5
depth = np.arange(0, 300+dz, dz)  # Layer interfaces (m)
zc = depth + dz/2                 # Layer centers (m)

res = np.full(depth.size + 1, 100.0)
res[0] = 2e14                            # Air
res[1:][(zc >= 60) & (zc < 90)] = 10.0   # Conductor
res[1:][zc >= 200] = 300.0               # Basement

###############################################################################
# Field and Jacobian
# ------------------
#
# Compute
# ~~~~~~~

times = np.logspace(-5, -2, 31)  # Times after switch-off (s)

inp = {
    'src': [0, 0, -30, 0, 90],   # x, y, z, azimuth, dip: vertical, at 30 m
    'rec': [15, 0, -30, 0, 90],
    'depth': depth,
    'freqtime': times,
    'signal': -1,                # Switch-off
    'msrc': 'b',                 # Loop source (unit area)
    'mrec': True,                # Magnetic field H
    'verb': 1,
}

field, jac = empymod.bipole(res=res, gradient='res', **inp)

# B = mu_0 H; the factor cancels in the normalized sensitivity.
bfield = mu_0*field

# Normalized sensitivity; drop the air and the bottom half-space.
sens = (res*jac/field[:, None])[:, 1:-1]

###############################################################################
# Plot: model, decay curve, and sensitivity
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# Each column of the image is normalized to its maximum absolute value. The
# dashed line is the diffusion depth :math:`\sqrt{2t\rho/\mu_0}` of a 100 Ωm
# half-space, a rule of thumb for how deep the currents have diffused at time
# :math:`t`.
#
# At early times, the field is sensitive to the shallow subsurface. From about
# 0.1 ms onwards, the conductor dominates: the sensitivity is negative, as a
# more resistive conductor would yield a weaker field. Each 5 m layer below the
# conductor contributes little. In total, however, their contribution grows
# with time, to about 40 % at 10 ms, including the half-space below 300 m,
# which is not shown.

fig, axs = plt.subplots(
    1, 3, figsize=(11, 4.5), constrained_layout=True,
    gridspec_kw={'width_ratios': [1, 2, 3]})

# Model
ax = axs[0]
ax.plot(np.repeat(res[1:], 2), np.r_[0, np.repeat(depth[1:], 2), 300], 'k')
ax.set_xscale('log')
ax.set_xlim(5, 500)
ax.set_ylim(300, 0)
ax.set_xlabel('Resistivity (Ωm)')
ax.set_ylabel('Depth (m)')
ax.set_title('Model')

# Decay curve
ax = axs[1]
ax.loglog(times*1e3, bfield, 'k')
ax.set_xlabel('Time (ms)')
ax.set_ylabel('B (T)')
ax.set_title('Switch-off response')

# Sensitivity
ax = axs[2]
s_norm = sens/np.abs(sens).max(axis=1, keepdims=True)
im = ax.pcolormesh(times*1e3, zc[:-1], s_norm.T, cmap='RdBu_r', vmin=-1,
                   vmax=1, shading='nearest')
ax.plot(times*1e3, np.sqrt(2*times*100/mu_0), 'k--', label='Diffusion depth')
for z in [60, 90, 200]:
    ax.axhline(z, color='k', lw=0.5)
ax.set_xscale('log')
ax.set_ylim(300, 0)
ax.set_xlabel('Time (ms)')
ax.set_title('Normalized sensitivity')
ax.legend(loc='lower left')
fig.colorbar(im, ax=ax, label='(-)')

###############################################################################

empymod.Report()
