"""
Resistivity gradient (Jacobian)
===============================

Setting ``gradient='res'`` in :func:`empymod.model.dipole` or
:func:`empymod.model.bipole` returns, in addition to the electromagnetic field,
its analytical derivative with respect to the layer resistivities: the Jacobian
or sensitivity matrix, as required by gradient-based inversions.

The computation is delegated to the optional dependency `empygrad
<https://github.com/emsig/empygrad>`_, which has to be installed for this
example (``pip install empygrad`` or
``conda install -c conda-forge empygrad``).

This example

1. computes the field and its Jacobian for a simple marine CSEM model;
2. compares the analytical Jacobian to central finite differences; and
3. compares the computation time of both approaches as a function of the
   number of layers.

This example was contributed by Wouter Deleersnyder (`@WouterDls
<https://github.com/WouterDls>`_).

"""
import time

import empymod
import numpy as np
import matplotlib.pyplot as plt
plt.style.use('ggplot')
# sphinx_gallery_thumbnail_number = 2

###############################################################################
# Model and survey
# ----------------
#
# A shallow-marine model (air, sea water, background, resistive target,
# background) with an x-directed electric source 50 m above the seafloor and
# inline receivers on the seafloor (``ab=11``). Depth is positive downwards.

depth = [0, 300, 1000, 1100]   # Layer interfaces (m)
res = [2e14, 0.3, 1, 50, 1]    # Layer resistivities (Ωm)
names = ['air', 'water', 'background', 'target', 'basement']

offsets = np.arange(5, 81)*100  # Receiver offsets (m)

inp = {
    'src': [0, 0, 250],
    'rec': [offsets, np.zeros(offsets.size), 300],
    'depth': depth,
    'freqtime': 0.5,  # Frequency (Hz)
    'ab': 11,
    'verb': 1,
}

###############################################################################
# Field and Jacobian
# ------------------
#
# Analytical
# ~~~~~~~~~~
#
# With ``gradient='res'`` the function returns a tuple ``(field, jac)``; the
# Jacobian has the shape of the field plus a trailing axis over the layers,
# ``jac[..., k]`` being the derivative of the field with respect to ``res[k]``.

field, jac = empymod.dipole(res=res, gradient='res', **inp)

print(f"Field shape   : {field.shape}")
print(f"Jacobian shape: {jac.shape}")

###############################################################################
# Finite differences
# ~~~~~~~~~~~~~~~~~~
#
# For comparison, we compute the Jacobian with central finite differences
# (relative step ``h``), which costs two forward computations per layer.

h = 1e-4
jac_fd = np.zeros_like(jac)
for k in range(len(res)):
    res_p = np.array(res, dtype=float)
    res_m = res_p.copy()
    res_p[k] *= 1 + h
    res_m[k] *= 1 - h
    f_p = empymod.dipole(res=res_p, **inp)
    f_m = empymod.dipole(res=res_m, **inp)
    jac_fd[:, k] = (f_p - f_m)/(2*h*res[k])

###############################################################################
# Plot
# ~~~~
#
# The figure shows the amplitude of the field and the amplitude of the
# Jacobian per subsurface layer (analytical as lines, finite differences as
# dots), and the relative difference between the two. The sensitivity to the
# air is many orders of magnitude smaller and therefore not shown.
#
# The derivative with respect to a high resistivity, such as that of the
# target, is small. To compare layers, scale it with the resistivity,
# :math:`\rho_k\,\partial E/\partial\rho_k`; see also the normalized
# sensitivity in the example
# :ref:`sphx_glr_gallery_fdomain_with_gradient_depth_sensitivity.py`.

fig, (ax1, ax2, ax3) = plt.subplots(
    3, 1, figsize=(8, 9), sharex=True, constrained_layout=True)

ax1.set_title(f"Eₓₓ; f = {inp['freqtime']} Hz")
ax1.semilogy(offsets/1e3, field.amp(), 'k')
ax1.set_ylabel('|E| (V/(Am²))')

for k in range(1, len(res)):
    ax2.semilogy(offsets/1e3, np.abs(jac[:, k]), f'C{k}',
                 label=f'{names[k]} ({res[k]} Ωm)')
    ax2.semilogy(offsets/1e3, np.abs(jac_fd[:, k]), f'C{k}.', ms=3)
    rel = np.abs(jac[:, k] - jac_fd[:, k])/np.abs(jac[:, k])
    ax3.semilogy(offsets/1e3, rel, f'C{k}')

ax2.set_ylabel('|∂E/∂ρₖ| (V/(Am²Ωm))')
ax2.legend(title='Layer', fontsize=8)

ax3.set_ylabel('Relative difference (-)')
ax3.set_xlabel('Offset (km)')

###############################################################################
# Computation time
# ----------------
#
# Compute
# ~~~~~~~
#
# The analytical Jacobian requires a single call, whereas finite differences
# require repeated forward computations for ``n`` layers: ``2n`` for central
# differences, or ``n+1`` for one-sided (forward) differences, which are
# cheaper but less accurate. The air is not counted, as its resistivity is
# fixed. We compare all three for an increasing number of layers (taking the
# fastest of three runs).

n_layers = [5, 10, 20, 40, 80]


def build_model(n):
    """Return depth and res of an n-layer model below air."""
    depth = np.linspace(0, 2000, n)
    res = np.ones(n + 1)
    res[0] = 2e14   # air
    res[1::2] = 10.0
    return depth, res


def time_it(func, nrep=3):
    """Return the fastest of nrep runs of func."""
    times = []
    for _ in range(nrep):
        t0 = time.perf_counter()
        func()
        times.append(time.perf_counter() - t0)
    return min(times)


tinp = {
    'src': [0, 0, 0.1],
    'rec': [np.linspace(500, 5000, 20), np.zeros(20), 0.1],
    'freqtime': 1.0,
    'ab': 11,
    'verb': 0,
}


def analytical(depth, res):
    empymod.dipole(depth=depth, res=res, gradient='res', **tinp)


def central_diff(depth, res):
    for k in range(1, res.size):
        res_p, res_m = res.copy(), res.copy()
        res_p[k] *= 1 + h
        res_m[k] *= 1 - h
        empymod.dipole(depth=depth, res=res_p, **tinp)
        empymod.dipole(depth=depth, res=res_m, **tinp)


def forward_diff(depth, res):
    empymod.dipole(depth=depth, res=res, **tinp)  # Unperturbed field
    for k in range(1, res.size):
        res_p = res.copy()
        res_p[k] *= 1 + h
        empymod.dipole(depth=depth, res=res_p, **tinp)


# Warm-up (numba compilation)
analytical(*build_model(5))

t_ana, t_cd, t_fd = [], [], []
for n in n_layers:
    model = build_model(n)
    t_ana.append(time_it(lambda: analytical(*model)))
    t_cd.append(time_it(lambda: central_diff(*model)))
    t_fd.append(time_it(lambda: forward_diff(*model)))
    print(f"{n:3d} layers: analytical {t_ana[-1]:7.4f} s; "
          f"central {t_cd[-1]:7.4f} s; forward {t_fd[-1]:7.4f} s")

###############################################################################
# Plot
# ~~~~

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)

ax1.loglog(n_layers, t_cd, 'o-', label='Central differences (2n calls)')
ax1.loglog(n_layers, t_fd, 'd-', label='Forward differences (n+1 calls)')
ax1.loglog(n_layers, t_ana, 's-', label="Analytical (gradient='res')")
ax1.set_xlabel('Number of layers')
ax1.set_ylabel('Wall time (s)')
ax1.legend()

ax2.semilogx(n_layers, np.array(t_cd)/np.array(t_ana), 'o-',
             label='Central differences')
ax2.semilogx(n_layers, np.array(t_fd)/np.array(t_ana), 'd-',
             label='Forward differences')
ax2.axhline(1, color='k', lw=0.8, ls='--')
ax2.set_xlabel('Number of layers')
ax2.set_ylabel('Speed-up (FD / analytical)')
ax2.legend()

for ax in (ax1, ax2):
    ax.minorticks_off()
    ax.set_xticks(n_layers, [str(n) for n in n_layers])

###############################################################################

empymod.Report()
