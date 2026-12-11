"""Gaussian filtering through the FFT, with the same truncated kernel and the same edges as
``cupyx.scipy.ndimage.gaussian_filter(..., mode="nearest")``.

The direct filter reads ``2 * int(truncate * sigma + 0.5) + 1`` voxels per axis, so its cost grows with sigma; the
FFT's does not. The input is padded by the kernel's radius with its edge values (what ``mode="nearest"`` reads),
transformed once, multiplied by the transforms of the three 1-D kernels (scipy's own kernel, truncated where scipy
truncates it, order 0 or a derivative), and transformed back; the padding is then cut away. Every output voxel is
the same weighted sum as the direct filter's, up to float32 rounding, which the FFT spreads over the array
(relative to the array's largest values, not to each voxel's own).

Opt-in: :func:`hybrid` gives a ``gaussian_filter`` that takes this route for kernels of at least *min_radius*
voxels and the direct one below it; pass it wherever adaptiveST takes ``gaussian_filter``.
"""

from __future__ import annotations

import numpy as np

_KERNELS: dict = {}


def _kernel1d(sigma: float, order: int, radius: int) -> np.ndarray:
    """scipy's ``_gaussian_kernel1d``: the sampled, normalised Gaussian (or its *order*-th derivative) on
    ``[-radius, radius]``, as a convolution kernel (index ``radius + m`` is the weight at offset ``m``)."""
    x = np.arange(-radius, radius + 1)
    phi = np.exp(-0.5 / (sigma * sigma) * x**2)
    phi = phi / phi.sum()
    if order == 0:
        return phi
    e = np.arange(order + 1)
    q = np.zeros(order + 1)
    q[0] = 1
    D = np.diag(e[1:], 1)
    P = np.diag(np.ones(order) / -(sigma * sigma), -1)
    for _ in range(order):
        q = (D + P).dot(q)
    return (x[:, None] ** e).dot(q) * phi


def _spectrum(sigma, order, radius, length, real, xp):
    """The DFT (length *length*; half of it when *real*) of the kernel placed circularly about index 0."""
    key = (float(sigma), int(order), int(radius), int(length), bool(real))
    if key not in _KERNELS:
        k = _kernel1d(float(sigma), int(order), int(radius))
        h = np.zeros(length)
        m = np.arange(-radius, radius + 1)
        np.add.at(h, m % length, k)
        f = np.fft.rfft(h) if real else np.fft.fft(h)
        _KERNELS[key] = xp.asarray(f.astype(np.complex64))
        if len(_KERNELS) > 512:
            _KERNELS.pop(next(iter(_KERNELS)))
    return _KERNELS[key]


def _seq(v, n):
    return [v] * n if np.isscalar(v) else list(v)


def fft_gaussian_filter(input, sigma, order=0, output=None, mode="nearest", cval=0.0, truncate=4.0, radius=None):
    """``cupyx.scipy.ndimage.gaussian_filter`` (``mode="nearest"`` only) through the FFT; same arguments."""
    import cupy as cp
    from cupyx.scipy import fft as cfft

    if mode != "nearest":
        raise ValueError("fft_gaussian_filter reproduces mode='nearest' only")
    a = cp.asarray(input)
    nd = a.ndim
    sig = [float(s) for s in _seq(sigma, nd)]
    orders = [int(o) for o in _seq(order, nd)]
    rad = [int(truncate * s + 0.5) if radius is None else int(_seq(radius, nd)[i]) for i, s in enumerate(sig)]
    rad = [r if s > 1e-15 else 0 for r, s in zip(rad, sig)]
    work = cp.float64 if a.dtype == cp.float64 else cp.float32
    # Pad by the radius with edge values (what "nearest" reads), then on up to a size cuFFT likes; the
    # extra is edge values too and is never read by the kept voxels.
    lens = [cfft.next_fast_len(n + 2 * r, real=(i == nd - 1)) for i, (n, r) in enumerate(zip(a.shape, rad))]
    pads = [(r, L - n - r) for n, r, L in zip(a.shape, rad, lens)]
    p = cp.pad(a.astype(work, copy=False), pads, mode="edge")
    F = cfft.rfftn(p, overwrite_x=True)
    del p
    for ax in range(nd):
        if sig[ax] <= 1e-15 and orders[ax] == 0:
            continue
        k = _spectrum(sig[ax], orders[ax], rad[ax], lens[ax], ax == nd - 1, cp)
        if F.dtype == cp.complex128:
            k = k.astype(cp.complex128)
        sh = [1] * nd
        sh[ax] = k.size
        F *= k.reshape(sh)
    y = cfft.irfftn(F, s=lens, overwrite_x=True)
    del F
    y = y[tuple(slice(r, r + n) for r, n in zip(rad, a.shape))]
    if output is None:
        out_dtype = a.dtype if a.dtype.kind == "f" else work
        return cp.ascontiguousarray(y.astype(out_dtype, copy=False))
    if isinstance(output, cp.ndarray):
        output[...] = y
        return output
    return cp.ascontiguousarray(y.astype(output, copy=False))


def hybrid(min_radius: int = 12):
    """A ``gaussian_filter`` that filters through the FFT when the largest kernel radius is at least
    *min_radius* voxels (and the edges are "nearest"), and with cupyx's direct filter otherwise."""
    from cupyx.scipy.ndimage import gaussian_filter as direct

    def gaussian_filter(input, sigma, order=0, output=None, mode="reflect", cval=0.0, truncate=4.0, radius=None):
        nd = getattr(input, "ndim", 0)
        rmax = max(int(truncate * float(s) + 0.5) for s in _seq(sigma, max(nd, 1)))
        if mode == "nearest" and nd >= 2 and rmax >= min_radius:
            return fft_gaussian_filter(input, sigma, order, output, mode, cval, truncate, radius)
        kw = {} if radius is None else {"radius": radius}
        return direct(input, sigma, order=order, output=output, mode=mode, cval=cval, truncate=truncate, **kw)

    gaussian_filter.min_radius = min_radius
    return gaussian_filter
