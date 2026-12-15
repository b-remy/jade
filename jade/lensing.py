import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from jade.init import FIELD_MEAN, FIELD_STD, N, map_size


@partial(jax.vmap, in_axes=(-1, -1), out_axes=(-1))
def ks93inv(kE, kB):
    """Direct inversion of weak-lensing convergence to shear.
    This function provides the inverse of the Kaiser & Squires (1993) mass
    mapping algorithm, namely the shear is recovered from input E-mode and
    B-mode convergence maps.
    Parameters
    ----------
    kE, kB : array_like
        2D input arrays corresponding to the E-mode and B-mode (i.e., real and
        imaginary) components of convergence.
    Returns
    -------
    g1, g2 : tuple of numpy arrays
        Maps of the two components of shear.
    Raises
    ------
    AssertionError
        For input arrays of different sizes.
    See Also
    --------
    ks93
        For the forward operation (shear to convergence).
    """
    # Check consistency of input maps
    assert kE.shape == kB.shape

    # Compute Fourier space grids
    (nx, ny) = kE.shape
    k1, k2 = jnp.meshgrid(jnp.fft.fftfreq(ny), jnp.fft.fftfreq(nx))

    # Compute Fourier transforms of kE and kB
    kEhat = jnp.fft.fft2(kE)
    kBhat = jnp.fft.fft2(kB)

    # Apply Fourier space inversion operator
    p1 = k1 * k1 - k2 * k2
    p2 = 2 * k1 * k2
    k2 = k1 * k1 + k2 * k2
    # k2[0, 0] = 1  # avoid division by 0
    # k2 = jax.ops.index_update(k2, jax.ops.index[0, 0], 1) # avoid division by 0
    k2 = k2.at[0, 0].set(1)

    g1hat = (p1 * kEhat - p2 * kBhat) / k2
    g2hat = (p2 * kEhat + p1 * kBhat) / k2

    # Transform back to pixel space
    g1 = jnp.fft.ifft2(g1hat).real
    g2 = jnp.fft.ifft2(g2hat).real

    return g1, g2


def Operator(kE, field_mean=FIELD_MEAN, field_std=FIELD_STD):
    """
    Wrapping function for the Kaiser & Squires inversion from convergence to shear.
    Assuming zero B-modes.

    :param kE: 2D array of E-mode convergence map. shape (nx, ny, nc)
    :return: 2D array of shear map with shape (2, nx, ny, nc)
    """

    kB = jnp.zeros_like(kE)

    kE = kE * FIELD_STD + FIELD_MEAN

    g1, g2 = ks93inv(kE, kB)

    return jnp.stack([g1, g2], 0)


# ---------------------------------------------------------------------------
# Scale cuts
#
# Wavenumbers here are in cycles per pixel, the units of ``np.fft.fftfreq`` that
# ``ks93inv`` already uses: ``|k| <= 0.5`` per axis, Nyquist at 0.5. The flat-sky
# multipole follows the LensTools ``ConvergenceMap`` convention,
#
#     ell = 2 pi * fftfreq(n) / resolution_rad = 2 pi k / pix_rad,
#
# so for the 5 deg, 128-pixel maps of this repo ``ell_min = 72`` (one cycle
# across the map) and the per-axis Nyquist is ``ell = 4608``.
# ---------------------------------------------------------------------------


def pixel_size_rad(map_size_deg=map_size, n_pix=N):
    """Side of one pixel in radians."""
    return math.radians(map_size_deg) / n_pix


def ell_to_k(ell, map_size_deg=map_size, n_pix=N):
    """Flat-sky multipole -> wavenumber in cycles per pixel (LensTools convention)."""
    return ell * pixel_size_rad(map_size_deg, n_pix) / (2.0 * math.pi)


def k_to_ell(k, map_size_deg=map_size, n_pix=N):
    """Wavenumber in cycles per pixel -> flat-sky multipole. Inverse of :func:`ell_to_k`."""
    return 2.0 * math.pi * k / pixel_size_rad(map_size_deg, n_pix)


def scale_cut_mask(nx, ny, k_max):
    """Low-pass mask ``|k| <= k_max`` on the ``fft2`` grid of an ``(nx, ny)`` map.

    Depends on ``|k|`` only, so it is Hermitian-symmetric (``M(k) = M(-k)``,
    including the Nyquist lines of an even grid): the projector it defines maps
    real fields to real fields and is symmetric and idempotent. The ``k = 0``
    mode is always kept.
    """
    kx, ky = np.meshgrid(np.fft.fftfreq(nx), np.fft.fftfreq(ny), indexing="ij")
    return np.sqrt(kx**2 + ky**2) <= k_max


def scale_cut(x, k_max, axes=(-3, -2)):
    """Remove every Fourier mode with ``|k| > k_max`` from the maps in ``x``.

    ``P = F^{-1} M F`` with the mask of :func:`scale_cut_mask`. It is an
    orthogonal projector (``P = P^T = P^2``), linear, and it commutes with the
    Kaiser & Squires operator (both are Fourier multipliers on a periodic grid),
    so cutting the shear and cutting the convergence are the same thing.

    Args:
        x: real array whose ``axes`` are the two map axes; defaults fit both a
            convergence ``(N, N, n_bins)`` and a shear ``(2, N, N, n_bins)``.
        k_max: cut in cycles per pixel (see :func:`ell_to_k`). ``None`` returns
            ``x`` unchanged.
    """
    if k_max is None:
        return x
    axes = tuple(a % x.ndim for a in axes)
    mask = scale_cut_mask(x.shape[axes[0]], x.shape[axes[1]], k_max)
    shape = [1] * x.ndim
    shape[axes[0]], shape[axes[1]] = mask.shape
    mask = jnp.asarray(mask.reshape(shape), dtype=x.dtype)
    return jnp.fft.ifft2(mask * jnp.fft.fft2(x, axes=axes), axes=axes).real
