r"""
Depth sensitivity from the Jacobian
===================================

Which depths does a measurement see? The Jacobian obtained with
``gradient='res'`` answers this directly: discretize the subsurface into many
thin layers, and the derivative of the data with respect to the resistivity of
each layer is its sensitivity to that depth.

This example uses the normalized (logarithmic) amplitude sensitivity

.. math::

    S_k = \frac{\partial \ln|E|}{\partial \ln\rho_k}
        = \frac{\rho_k}{|E|^2}\,\Re\left(E^*
          \frac{\partial E}{\partial\rho_k}\right) ,

the relative change of the amplitude for a relative change of the resistivity
of layer :math:`k`. It is dimensionless and can therefore be compared between
frequencies and offsets.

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
# Model and survey
# ----------------
#
# A homogeneous half-space of 100 Ωm, discretized into 25 m thick layers down
# to 2.5 km, below which the half-space continues. Inline electric source and
# receiver (``ab=11``) just below the surface, at two offsets.

dz = 25
depth = np.arange(0, 2500+dz, dz)  # Layer interfaces (m)
res_hs = 100                       # Half-space resistivity (Ωm)
res = np.r_[2e14, np.full(depth.size, res_hs)]
zc = depth[:-1] + dz/2             # Centers of the finite layers (m)

freq = np.logspace(-1, 4, 41)      # Frequencies (Hz)
offsets = [500, 2000]              # Offsets (m)

###############################################################################
# Sensitivity
# -----------
#
# Compute
# ~~~~~~~
#
# One call per offset returns the field and the Jacobian for all frequencies
# and layers. We drop the columns of the air and of the bottom half-space,
# which are not thin layers.

sens = {}
for off in offsets:
    field, jac = empymod.dipole(
        src=[0, 0, 0.1], rec=[off, 0, 0.1], depth=depth, res=res,
        freqtime=freq, ab=11, gradient='res', verb=1)

    s = res*np.real(np.conj(field)[:, None]*jac)/np.abs(field)[:, None]**2
    sens[off] = s[:, 1:-1]

###############################################################################
# Depth and frequency
# ~~~~~~~~~~~~~~~~~~~
#
# Normalized per frequency to its maximum absolute value. The dashed line is
# the skin depth :math:`\delta \approx 503\sqrt{\rho/f}` m.
#
# At low frequencies, the offset defines which depths the measurement sees: for
# this half-space, the sensitivity is largest at a depth of about a fifth of
# the offset. At high frequencies, the skin depth is roughly the limit, and the
# measurement sees only the shallow part.

fig, axs = plt.subplots(1, 2, figsize=(9, 4.5), sharey=True,
                        constrained_layout=True)

for ax, off in zip(axs, offsets):
    s = sens[off]
    s_norm = s/np.abs(s).max(axis=1, keepdims=True)
    im = ax.pcolormesh(freq, zc, s_norm.T, cmap='RdBu_r', vmin=-1, vmax=1,
                       shading='nearest')
    ax.plot(freq, 503*np.sqrt(res_hs/freq), 'k--', label='Skin depth')
    ax.set_xscale('log')
    ax.set_ylim(2000, 0)
    ax.set_title(f'Inline Eₓₓ, offset {off} m')
    ax.set_xlabel('Frequency (Hz)')

axs[0].set_ylabel('Depth (m)')
axs[0].legend(loc='lower left')
fig.colorbar(im, ax=axs, label='Normalized sensitivity (-)')

###############################################################################
# Profiles
# ~~~~~~~~
#
# Without normalization, for the 2 km offset at selected frequencies. The
# sensitivity per 25 m layer is small, as each layer is thin; the sum over all
# layers (including the bottom half-space) is the sensitivity to the
# resistivity of the half-space as a whole.

fig, ax = plt.subplots(figsize=(5, 5), constrained_layout=True)

for f in [0.1, 1, 10, 100]:
    i = np.argmin(np.abs(freq - f))
    ax.plot(sens[2000][i], zc, label=f'{freq[i]:g} Hz')

ax.set_ylim(2000, 0)
ax.set_xlabel('∂ln|E|/∂lnρₖ (-)')
ax.set_ylabel('Depth (m)')
ax.set_title('Inline Eₓₓ, offset 2000 m')
ax.legend()

###############################################################################

empymod.Report()
