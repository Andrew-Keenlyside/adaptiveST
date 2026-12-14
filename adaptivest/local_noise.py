"""The image's noise at each voxel, from that voxel's own window, and the noise factors ``K`` it implies.

Nothing here samples the rest of the volume or uses a noise model: a voxel's values come from
its window and, through the window's averaging, the windows around it (at most a window's width away).

**The noise spectrum at x.** The window around x (``noise_window`` voxels, 128 by
default) is split into frequency bands and tiled by 4³ sub-windows (a quarter of
its width: 32³). In each band, the noise power is the smallest band power among
the sub-windows, corrected for the bias of a minimum over noisy estimates (Martin
2001: the expected minimum of N Gamma variables). Signal and noise are
uncorrelated, so a band's power can never be less than its noise; where tissue
texture is patchy, the quietest sub-window holds little else. The log of that
minimum is then averaged over the window (a Gaussian, s.d. a sixth of it, cut at
3 s.d.), so the maps are smooth, and capped at the window's mean band power.

**The level correction.** Real noise is not equally strong everywhere in a window,
and a plain minimum then picks a quieter spot and reads low. So each sub-window's
band power is first divided by its noise level: its power above 0.5 cycles/voxel
(beyond the Nyquist frequency of every axis, where an image sampled at or above
its resolution holds noise only), relative to the window's. The minimum is taken
over these and scaled back by the window's mean level. This assumes the level
varies alike at all frequencies, and that the image has noise above 0.5
cycles/voxel (an upsampled or low-pass filtered image does not).

**Bands.** ``B/2`` bands of equal coefficient count, ``B = ceil(2 pi rho_max)``
(the block that resolves the largest window's frequencies), from the window's
spectral resolution (3 s.d. of the Gaussian window's transform) to the cube's
corner. Equal counts give each band the same statistical precision.

**The noise layer** is one draw of Gaussian noise with that spectrum: white noise
split into the same bands, each band scaled at each voxel to its local noise
power.

**K(x).** The tensor is computed on the image and on the image plus the layer.
``K`` at a voxel is the window's sum of squared angles between the two
directions over its sum of ``S`` (the perturbation factor), over the voxels in
the linear range (``K S`` and the angle below half a random axis's). Larger
windows use tensors on a 2× or 4× lattice.

Approximations: each tile computes these window statistics from its own context,
so near a tile's faces the windows are truncated, and the bands are split by a
transform of the whole tile. The noise layer is drawn by voxel position in the
volume when the tile's origin is given (:func:`white_noise`), so two tiles add
the same noise to the same voxel and their maps agree closely; without an
origin each tile has its own draw and chunkings agree only statistically. In
neither case do they agree to the bit.
"""

from __future__ import annotations

import functools
import math

import numpy as np

from .adaptive import (
    _PRODUCTS,
    SIGMA0,
    SLAB,
    V_RANDOM,
    _fused,
    _gradients,
    _kernel,
    _lattice_reach,
    _radius,
    _Windows,
    eigvals_sym3,
    perturbation_factor,
    smallest_eigvec,
)

#: Frequencies (cycles/voxel) above this are the sub-windows' noise-level reference: beyond the Nyquist
#: frequency of every axis, in the cube's corners only.
LEVEL_BAND = 0.5

#: The noise draw's seed: fixed, so a run is reproducible on the CPU and the GPU alike.
SEED = 0

#: Side (voxels) of the blocks the positioned noise draw is made in: block ``(i, j, k)`` covers the
#: volume's voxels ``[32 i, 32 i + 32)`` on each axis and has its own generator.
DRAW_BLOCK = 32
#: Added to a block's index to seed its generator (seeds are not negative; a tile's halo reaches
#: below voxel 0 of the volume).
_DRAW_OFFSET = 1 << 20


def cell(noise_window: float) -> int:
    """The coarse cell (voxels) of the band-power and K maps: a sixteenth of the window, at least 1."""
    return max(1, int(round(float(noise_window) / 16.0)))


def subwindow(noise_window: float) -> int:
    """The minimum statistics' sub-window (voxels): a quarter of the window, a whole number of cells."""
    return 4 * cell(noise_window)


def pool_reach(noise_window: float) -> int:
    """Voxels a window average reads beyond its cell: the Gaussian's radius plus one cell."""
    return _radius(float(noise_window) / 6.0, 3.0) + cell(noise_window)


def band_edges(rho_max: float, noise_window: float, bands: int = 0) -> np.ndarray:
    """``B/2 + 1`` edges (cycles/voxel) of the bands of equal coefficient count, independent of any tile
    (*bands* above 0: that many bands instead of B/2)."""
    B = int(math.ceil(2.0 * math.pi * float(rho_max)))
    nb = max(2, B // 2) if not bands else max(2, int(bands))
    f = np.fft.fftfreq(B)
    kk = np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + f[None, None, :] ** 2).ravel()
    kres = 3.0 / (2.0 * math.pi * (float(noise_window) / 6.0))
    kk = np.sort(kk[kk >= kres])
    inner = kk[np.minimum((np.arange(1, nb) * len(kk)) // nb, len(kk) - 1)]
    return np.concatenate([[kres], inner, [math.sqrt(3.0) / 2.0 + 1e-6]])


def white_noise(origin, shape, workers: int = 8, out=None) -> np.ndarray:
    """Unit white noise (host float32, *shape*) for the voxels ``[origin, origin + shape)`` of a volume.

    The value at a voxel depends only on its position in the volume, never on
    the tile it is read in: the volume is cut into blocks of :data:`DRAW_BLOCK`
    voxels from voxel 0 and each block is drawn by a generator seeded with
    :data:`SEED` and the block's index. *origin* may be negative (a halo beyond
    the volume's first face). *workers* threads draw rows of blocks at once (each block has its own
    generator, so the numbers do not depend on it). *out*: a float32 array of *shape* to draw into (e.g.
    page-locked memory the GPU copies from), returned.
    """
    lo = np.asarray([int(o) for o in origin], dtype=np.int64)
    shape = tuple(int(n) for n in shape)
    hi = lo + np.asarray(shape, dtype=np.int64)
    B = DRAW_BLOCK
    if out is None:
        out = np.empty(shape, dtype=np.float32)
    elif tuple(out.shape) != shape or out.dtype != np.float32:
        raise ValueError(f"out {out.shape} {out.dtype} is not float32 {shape}")
    first, last = lo // B, -(-hi // B)

    def row(bz):
        for by in range(int(first[1]), int(last[1])):
            for bx in range(int(first[2]), int(last[2])):
                seed = [SEED, bz + _DRAW_OFFSET, by + _DRAW_OFFSET, bx + _DRAW_OFFSET]
                blk = np.random.default_rng(seed).standard_normal((B, B, B), dtype=np.float32)
                b0 = np.asarray([bz, by, bx], dtype=np.int64) * B
                s, e = np.maximum(lo, b0), np.minimum(hi, b0 + B)
                dst = tuple(slice(int(a - o), int(b - o)) for a, b, o in zip(s, e, lo))
                src = tuple(slice(int(a - o), int(b - o)) for a, b, o in zip(s, e, b0))
                out[dst] = blk[src]

    rows = range(int(first[0]), int(last[0]))
    if int(workers) > 1 and len(rows) > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(min(int(workers), len(rows))) as ex:
            list(ex.map(row, rows))
    else:
        for bz in rows:
            row(bz)
    return out


def padded_shape(shape, noise_window: float) -> tuple:
    """The shape :class:`LocalNoise` works on for a tile of *shape*: each side rounded up to whole cells
    (:func:`cell`). Its white noise (:func:`white_noise` at the tile's origin) may be drawn ahead and passed
    in as ``white``."""
    c = cell(noise_window)
    return tuple(-(-int(n) // c) * c for n in shape)


_DEVICE_NOISE = {}

_DEVICE_NOISE_SRC = r"""
__device__ __forceinline__ unsigned long long mix64(unsigned long long z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
extern "C" __global__ void draw(float* out, const long long n, const long long z0, const long long y0,
                                const long long x0, const long long ny, const long long nx,
                                const unsigned long long seed) {
    long long i = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (i >= n) return;
    long long x = i % nx, r = i / nx, y = r % ny, z = r / ny;
    unsigned long long key = ((unsigned long long)(z + z0 + (1LL << 20)) << 42)
                           ^ ((unsigned long long)(y + y0 + (1LL << 20)) << 21)
                           ^ (unsigned long long)(x + x0 + (1LL << 20));
    unsigned long long h = mix64(key ^ mix64(seed));
    unsigned long long g = mix64(h ^ 0xD1B54A32D192ED03ULL);
    // two uniforms in (0, 1] and [0, 1), 53 bits each; Box-Muller, one normal per voxel
    double u1 = ((h >> 11) + 1.0) * (1.0 / 9007199254740992.0);
    double u2 = (g >> 11) * (1.0 / 9007199254740992.0);
    out[i] = (float)(sqrt(-2.0 * log(u1)) * cospi(2.0 * u2));
}"""


def white_noise_device(origin, shape, seed: int = SEED):
    """Unit white noise (a cupy float32 array of *shape*) for the voxels ``[origin, origin + shape)`` of a
    volume, drawn on the GPU: each voxel's value is a hash of its position in the volume (and *seed*), turned
    into a normal by Box-Muller. Like :func:`white_noise` it depends only on the position, never on the tile;
    it is a different draw from :func:`white_noise` (not the same numbers). Coordinates up to 2^20 from 0."""
    import cupy as cp

    if "k" not in _DEVICE_NOISE:
        _DEVICE_NOISE["k"] = cp.RawKernel(_DEVICE_NOISE_SRC, "draw")
    shape = tuple(int(n) for n in shape)
    out = cp.empty(shape, dtype=cp.float32)
    n = out.size
    z0, y0, x0 = (int(o) for o in origin)
    _DEVICE_NOISE["k"](((n + 255) // 256,), (256,),
                       (out, np.int64(n), np.int64(z0), np.int64(y0), np.int64(x0), np.int64(shape[1]),
                        np.int64(shape[2]), np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF)))
    return out


_FUSED = {}

_FUSED_SRC = r"""
extern "C" __global__ void cell_power(const float* band, float* out, const long long nz, const long long ny,
                                      const long long nx, const int c) {
    // out (nz/c, ny/c, nx/c): the mean of band^2 over each cell of c^3 voxels
    long long cz = nz / c, cy = ny / c, cx = nx / c;
    long long i = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (i >= cz * cy * cx) return;
    long long x = i % cx, r = i / cx, y = r % cy, z = r / cy;
    float s = 0.0f;
    for (int a = 0; a < c; a++)
        for (int b = 0; b < c; b++) {
            const float* p = band + ((z * c + a) * ny + (y * c + b)) * nx + x * c;
            for (int e = 0; e < c; e++) s += p[e] * p[e];
        }
    out[i] = s / (float)(c * c * c);
}
extern "C" __global__ void up_axpy(const float* fld, const float* a, float* acc,
                                   const int* iz, const float* wz, const int* iy, const float* wy,
                                   const int* ix, const float* wx, const long long nz, const long long ny,
                                   const long long nx, const long long cy, const long long cx,
                                   const long long sz, const long long sy, const long long sx) {
    // acc += fld * (a interpolated linearly from its cells to the voxel), one voxel per thread
    long long i = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (i >= nz * ny * nx) return;
    long long x = i % nx, r = i / nx, y = r % ny, z = r / ny;
    const float* p = a + ((long long)iz[z] * cy + iy[y]) * cx + ix[x];
    float fz = wz[z], fy = wy[y], fx = wx[x];
    float c00 = p[0] * (1.0f - fx) + p[sx] * fx;
    float c01 = p[sy] * (1.0f - fx) + p[sy + sx] * fx;
    float c10 = p[sz] * (1.0f - fx) + p[sz + sx] * fx;
    float c11 = p[sz + sy] * (1.0f - fx) + p[sz + sy + sx] * fx;
    float c0 = c00 * (1.0f - fy) + c01 * fy;
    float c1 = c10 * (1.0f - fy) + c11 * fy;
    acc[i] += fld[i] * (c0 * (1.0f - fz) + c1 * fz);
}
"""


def _fused_kernel(name):
    """The noise stage's fused GPU kernels: ``band_of`` (one band's coefficients, the rest zero, into a given
    array), ``cell_power`` (mean square per cell) and ``up_axpy`` (add a field times a cell map interpolated to
    the voxels); compiled once."""
    import cupy as cp

    if name not in _FUSED:
        if name == "band_of":
            _FUSED[name] = cp.ElementwiseKernel(
                "complex64 F, int32 shell, int32 b", "complex64 out",
                "out = (shell == b) ? F : complex<float>(0.0f, 0.0f)", "adaptivest_band_of")
        else:
            _FUSED[name] = cp.RawModule(code=_FUSED_SRC).get_function(name)
    return _FUSED[name]


def band_hats(nb: int, terms: int) -> np.ndarray:
    """(*terms*, *nb*) piecewise-linear functions of the band index: function j is 1 at band
    ``j (nb - 1) / (terms - 1)``, falling linearly to 0 at its neighbours' peaks."""
    t = np.linspace(0.0, nb - 1.0, int(terms))
    return np.clip(1.0 - np.abs(np.arange(nb)[None, :] - t[:, None]) / (t[1] - t[0]), 0.0, None)


def _weighted_field(F, shell, phi, pshape, buf):
    """The half spectrum *F* with band b's coefficients times ``phi[b]`` (none below the first band), back in
    space (float32, *pshape*); on the GPU through *buf* as :func:`_band_field`."""
    if isinstance(F, np.ndarray):
        w = np.concatenate([[0.0], np.asarray(phi, np.float64)]).astype(np.float32)
        return np.fft.irfftn(F * w[shell + 1], s=pshape, axes=(0, 1, 2)).astype(np.float32)
    import cupy as cp
    import cupyx.scipy.fft as cfft

    if "weighted" not in _FUSED:
        _FUSED["weighted"] = cp.ElementwiseKernel(
            "complex64 F, int32 shell, raw float32 phi", "complex64 out",
            "out = (shell >= 0) ? F * phi[shell] : complex<float>(0.0f, 0.0f)", "adaptivest_band_weighted")
    _FUSED["weighted"](F, shell, cp.asarray(np.asarray(phi, np.float32)), buf)
    return cfft.irfftn(buf, s=pshape, axes=(0, 1, 2), overwrite_x=True)


def _band_field(F, shell, b, pshape, buf):
    """Band *b* of the half spectrum *F* back in space (float32, *pshape*): on the GPU the band is written
    into *buf* (overwritten by the transform); on the CPU ``irfftn(F * (shell == b))``."""
    if isinstance(F, np.ndarray):
        return np.fft.irfftn(F * (shell == b), s=pshape, axes=(0, 1, 2)).astype(np.float32)
    import cupyx.scipy.fft as cfft

    _fused_kernel("band_of")(F, shell, np.int32(b), buf)
    return cfft.irfftn(buf, s=pshape, axes=(0, 1, 2), overwrite_x=True)


def _cell_power(band, c, xp):
    """The mean of ``band**2`` over each cell of ``c**3`` voxels."""
    if xp is np or c == 1:
        return _bsum(band * band, c) / float(c**3)
    nz, ny, nx = (int(n) for n in band.shape)
    out = xp.empty((nz // c, ny // c, nx // c), dtype=xp.float32)
    n = out.size
    _fused_kernel("cell_power")(((n + 255) // 256,), (256,),
                                (xp.ascontiguousarray(band), out, np.int64(nz), np.int64(ny), np.int64(nx),
                                 np.int32(c)))
    return out


def _ndi(xp):
    if xp is np:
        import scipy.ndimage as ndi
    else:
        import cupyx.scipy.ndimage as ndi
    return ndi


def _bsum(x, c):
    if c == 1:
        return x
    z, y, w = (s // c for s in x.shape)
    return x.reshape(z, c, y, c, w, c).sum(axis=(1, 3, 5))


@functools.lru_cache(maxsize=4096)
def _expected_min(n: int, m: float) -> float:
    """E[min of *n* Gamma(*m*, 1/*m*)] (mean 1)."""
    from scipy.integrate import quad
    from scipy.special import gammaincc

    m = max(float(m), 0.5)
    return float(quad(lambda x: gammaincc(m, m * x) ** n, 0, np.inf, limit=200)[0])


def _tile_min(a, q: int, n: int, xp):
    """At each cell, the minimum of *a* over the ``n³`` positions ``q`` cells apart that tile the window
    around it (edges clamped)."""
    offs = [int(round((i - (n - 1) / 2.0) * q)) for i in range(n)]
    pad = max(abs(o) for o in offs)
    for ax in range(3):
        if pad == 0:
            break
        w = [(0, 0)] * 3
        w[ax] = (pad, pad)
        p = xp.pad(a, w, mode="edge")
        m = None
        for o in offs:
            sl = [slice(None)] * 3
            sl[ax] = slice(pad + o, pad + o + a.shape[ax])
            m = p[tuple(sl)] if m is None else xp.minimum(m, p[tuple(sl)])
        a = m
    return a


def _interp_matrix(n_out: int, n_cells: int, c: int, xp, lo: int = 0):
    """Linear interpolation from cell centres (``c i + (c - 1)/2``) to voxels ``lo..lo+n_out``, clamped."""
    pos = (np.arange(lo, lo + n_out) - (c - 1) / 2.0) / c
    i0 = np.clip(np.floor(pos).astype(int), 0, max(n_cells - 2, 0))
    fr = np.clip(pos - i0, 0.0, 1.0) if n_cells > 1 else np.zeros(n_out)
    A = np.zeros((n_out, n_cells), np.float32)
    A[np.arange(n_out), i0] += 1.0 - fr
    if n_cells > 1:
        A[np.arange(n_out), i0 + 1] += fr
    return xp.asarray(A)


class Upsampler:
    """Coarse cell maps to the voxels of a region (slices; the whole grid when a shape), by separable
    linear interpolation."""

    def __init__(self, region, cells, c, xp):
        self.xp = xp
        region = tuple(r if isinstance(r, slice) else slice(0, int(r)) for r in region)
        self.region, self.cells, self.c = region, tuple(int(m) for m in cells), int(c)
        self.A = [_interp_matrix(r.stop - r.start, int(m), c, xp, r.start) for r, m in zip(region, cells)]
        self._idx = None

    def __call__(self, a):
        xp = self.xp
        a = xp.asarray(a, dtype=xp.float32)
        a = xp.tensordot(self.A[0], a, axes=(1, 0))
        a = xp.tensordot(self.A[1], a, axes=(1, 1)).transpose(1, 0, 2)
        return xp.tensordot(a, self.A[2], axes=(2, 1))

    def axpy(self, a, fld, acc):
        """``acc += fld * self(a)`` (in place), on the GPU in one pass without the interpolated map; the
        same interpolation (to float32 rounding: the products are summed in another order)."""
        xp = self.xp
        if xp is np:
            acc += fld * self(a)
            return acc
        if self._idx is None:
            idx = []
            for r, m in zip(self.region, self.cells):
                pos = (np.arange(r.start, r.stop) - (self.c - 1) / 2.0) / self.c
                i0 = np.clip(np.floor(pos).astype(int), 0, max(m - 2, 0))
                fr = np.clip(pos - i0, 0.0, 1.0) if m > 1 else np.zeros(len(pos))
                idx += [xp.asarray(i0.astype(np.int32)), xp.asarray(fr.astype(np.float32))]
            self._idx = idx
        nz, ny, nx = (int(n) for n in fld.shape)
        cz, cy, cx = self.cells
        steps = (cy * cx if cz > 1 else 0, cx if cy > 1 else 0, 1 if cx > 1 else 0)
        a = xp.ascontiguousarray(xp.asarray(a, dtype=xp.float32))
        n = nz * ny * nx
        _fused_kernel("up_axpy")(((n + 255) // 256,), (256,),
                                 (xp.ascontiguousarray(fld), a, acc, *self._idx, np.int64(nz), np.int64(ny),
                                  np.int64(nx), np.int64(cy), np.int64(cx), *(np.int64(v) for v in steps)))
        return acc


def _taper(n: int, w: int, xp):
    t = np.ones(n, np.float32)
    w = int(min(w, n // 2))
    if w > 0:
        r = 0.5 - 0.5 * np.cos(np.pi * (np.arange(w) + 0.5) / w)
        t[:w] = r
        t[-w:] = r[::-1]
    return xp.asarray(t)


class LocalNoise:
    """The noise of a tile, measured voxel by voxel from its window, and the tile plus one draw of it.

    The tile is padded (reflected) to whole cells; every map covers the padded tile.
    *origin*, the position in the volume of the tile's first voxel, makes the
    noise layer's draw follow the volume (:func:`white_noise`); None draws one
    array per tile. *white*: that draw made ahead. *keep_totals* False keeps the bands' total powers
    (``Pt``) only as the weighted sum :meth:`share` needs (a third of the maps' memory). *bands*: see
    :func:`band_edges`. *stream*: the layer and the sums :meth:`share` needs are made here, one band at a
    time, and no band's map is kept (``Pn`` and ``Pt`` are None): the noise maps' memory is the bands above
    :data:`LEVEL_BAND` only, held until their turn. The same layer; the share to float32 rounding on the GPU
    (its sum over the bands taken in band order). *terms* (2 or more, fewer than the bands): the layer's
    weight over the bands at each cell (the noise maps' amplitude per band) is fitted by *terms*
    piecewise-linear functions of the band index (:func:`band_hats`, least squares) and the layer drawn with
    one transform per function instead of one per band; the noise maps and the share are unchanged.
    """

    def __init__(self, tile, rho_max, noise_window, gaussian_filter, xp, origin=None, draw="host", white=None,
                 keep_totals=True, bands=0, stream=False, terms=0):
        ndi = _ndi(xp)
        self.white = white
        self.origin = None if origin is None else tuple(int(o) for o in origin)
        if draw not in ("host", "device"):
            raise ValueError(f"draw must be 'host' or 'device', got {draw!r}")
        self.draw = draw
        W = float(noise_window)
        c, L = cell(W), subwindow(W)
        self.xp, self.c, self.shape = xp, c, tuple(int(n) for n in tile.shape)
        pshape = tuple(-(-n // c) * c for n in self.shape)
        img = xp.asarray(tile, dtype=xp.float32)
        if pshape != self.shape:
            img = xp.pad(img, [(0, p - n) for p, n in zip(pshape, self.shape)], mode="reflect")
        self.pshape, N = pshape, float(np.prod(pshape))
        edges = band_edges(rho_max, W, bands)
        nb = len(edges) - 1
        self.kmid = 0.5 * (edges[:-1] + edges[1:])
        tp = _taper(pshape[0], L, xp)[:, None, None] * _taper(pshape[1], L, xp)[None, :, None]
        tp = tp * _taper(pshape[2], L, xp)[None, None, :]
        F = xp.fft.rfftn((img - img.mean()) * tp)
        del tp
        fz = xp.fft.fftfreq(pshape[0]).astype(xp.float32)[:, None, None]
        fy = xp.fft.fftfreq(pshape[1]).astype(xp.float32)[None, :, None]
        fx = xp.fft.rfftfreq(pshape[2]).astype(xp.float32)[None, None, :]
        kmag = xp.sqrt(fz * fz + fy * fy + fx * fx)
        shell = (xp.searchsorted(xp.asarray(edges, dtype=xp.float32), kmag, side="right") - 1).astype(
            xp.int32
        )
        shell = xp.where(kmag < float(edges[0]), -1, xp.minimum(shell, nb - 1))
        del kmag
        herm = xp.full(fx.shape, 2.0, dtype=xp.float32)
        herm[..., 0] = 1.0
        if pshape[2] % 2 == 0:
            herm[..., -1] = 1.0
        counts = xp.bincount(
            (shell + 1).ravel(), weights=xp.broadcast_to(herm, shell.shape).ravel(), minlength=nb + 1
        )
        self.frac = np.asarray(counts[1:].get() if xp is not np else counts[1:], float) / N
        cells = tuple(n // c for n in pshape)
        q, n_side = L // c, int(round(W / L))
        sw = W / 6.0 / c
        gw = lambda a: gaussian_filter(a, sw, mode="nearest", truncate=3.0)  # noqa: E731
        box = lambda a, n: ndi.uniform_filter(a, n, mode="nearest") if n > 1 else a  # noqa: E731
        self.up = Upsampler(pshape, cells, c, xp)
        level = [b for b in range(nb) if edges[b] >= LEVEL_BAND] or [nb - 1]
        buf = None if xp is np else xp.empty_like(F)
        if stream:
            # the bands that set each sub-window's level first, held until their turn below
            held = {b: _cell_power(_band_field(F, shell, b, pshape, buf), c, xp) for b in level}
            ref = sum(held[b] for b in level)
        else:
            # one array for every band's power; each band's noise map is later written over its own power
            E = xp.empty((nb,) + cells, dtype=xp.float32)
            for b in range(nb):
                band = _band_field(F, shell, b, pshape, buf)
                E[b] = _cell_power(band, c, xp)
                del band
            del F, buf
            ref = sum(E[b] for b in level)
        # each sub-window's noise level: its power above the axes' Nyquist frequency, relative to the window's
        refsub = box(ref, q)
        refsub = xp.maximum(refsub, 1e-12 * float(xp.maximum(refsub.max(), 1e-30)))
        refwin = box(ref, q * n_side)
        del ref

        def noise(e, b):
            """Band *b*'s noise map and total power from its power *e*."""
            mn = _tile_min(box(e, q) / refsub, q, n_side, xp) * refwin
            mn = mn / _expected_min(n_side**3, L**3 * self.frac[b] / 2.0)
            tot = gw(e)
            floor = 1e-12 * float(xp.maximum(tot.max(), 1e-30)) if xp is np else 1e-12 * xp.maximum(tot.max(), 1e-30)
            return xp.minimum(xp.exp(gw(xp.log(xp.maximum(mn, floor)))), tot), tot

        wt = self._share_weights()
        self._ptw = None if keep_totals and not stream else xp.zeros(cells, dtype=xp.float32)
        self._layer = self._sn = None
        self.terms = int(terms) if 2 <= int(terms) < nb else 0
        self.hats = band_hats(nb, self.terms) if self.terms else None
        Pn = Pt = None
        if stream:
            if self.terms:
                # each cell's band weights projected on the functions (sum_b hat_j(b) w_b), the fit made after
                fit = [xp.zeros(cells, dtype=xp.float32) for _ in range(self.terms)]
            else:
                Fw = xp.fft.rfftn(self._white())
                layer = xp.zeros(pshape, dtype=xp.float32)
            sn = xp.zeros(cells, dtype=xp.float32)
            for b in range(nb):
                e = held.pop(b) if b in held else _cell_power(_band_field(F, shell, b, pshape, buf), c, xp)
                pn, tot = noise(e, b)
                del e
                w = np.float32(wt[b])
                self._ptw += w * tot
                sn += w * pn
                del tot
                amp = xp.sqrt(pn / max(self.frac[b], 1e-30))
                del pn
                if self.terms:
                    for j in np.flatnonzero(self.hats[:, b]):
                        fit[j] += np.float32(self.hats[j, b]) * amp
                else:
                    fld = _band_field(Fw, shell, b, pshape, buf)
                    self.up.axpy(amp, fld, layer)
                    del fld
                del amp
            del F
            if self.terms:
                layer = self._fitted_layer(fit, shell, buf)
                del fit
            else:
                del Fw
            del buf
            self._layer, self._sn, shell = layer, sn, None
        else:
            # each band's noise map written over its band power once that is read (with keep_totals False the
            # total powers are kept only as the sum share() needs)
            Pn = E
            Pt = xp.empty((nb,) + cells, dtype=xp.float32) if keep_totals else None
            for b in range(nb):
                pn, tot = noise(E[b], b)
                Pn[b] = pn
                if keep_totals:
                    Pt[b] = tot
                else:
                    self._ptw += np.float32(wt[b]) * tot
                del pn, tot
            del E
        self.Pn, self.Pt, self.cells, self.shell, self.nb = Pn, Pt, cells, shell, nb

    def _white(self):
        """The white noise of the layer (the device's array module): given, or drawn now."""
        xp = self.xp
        if self.white is not None:
            white, self.white = self.white, None
            if tuple(white.shape) != self.pshape:
                raise ValueError(f"white noise {tuple(white.shape)} is not the padded tile's {self.pshape}")
        elif self.draw == "device" and xp is not np:
            white = white_noise_device(self.origin or (0, 0, 0), self.pshape)
        elif self.origin is None:
            white = np.random.default_rng(SEED).standard_normal(self.pshape, dtype=np.float32)
        else:
            white = white_noise(self.origin, self.pshape)
        return xp.asarray(white)

    def _share_weights(self):
        """Per band, the weight of its power in the gradient power at :data:`SIGMA0` (:meth:`share`)."""
        k = self.kmid
        return ((2 * np.pi * k) ** 2 * np.exp(-((2 * np.pi * k * SIGMA0) ** 2))).astype(np.float32)

    def layer(self):
        """One draw of the tile's local noise (the tile's shape). With *stream* the one made with the maps
        (given once)."""
        xp = self.xp
        crop = tuple(slice(0, n) for n in self.shape)
        if self._layer is not None:
            layer, self._layer = self._layer, None
            return layer[crop]
        if self.Pn is None:
            raise RuntimeError("the streamed layer was taken already")
        if self.terms:
            proj = [xp.zeros(self.cells, dtype=xp.float32) for _ in range(self.terms)]
            for b in range(self.nb):
                amp = xp.sqrt(self.Pn[b] / max(self.frac[b], 1e-30))
                for j in np.flatnonzero(self.hats[:, b]):
                    proj[j] += np.float32(self.hats[j, b]) * amp
                del amp
            return self._fitted_layer(proj, self.shell, None)[crop]
        Fw = xp.fft.rfftn(self._white())
        layer = xp.zeros(self.pshape, dtype=xp.float32)
        buf = None if xp is np else xp.empty_like(Fw)
        for b in range(self.nb):
            fld = _band_field(Fw, self.shell, b, self.pshape, buf)
            self.up.axpy(xp.sqrt(self.Pn[b] / max(self.frac[b], 1e-30)), fld, layer)
            del fld
        del Fw, buf
        return layer[crop]

    def _fitted_layer(self, proj, shell, buf):
        """The layer (padded tile) from each cell's projections *proj* of its band weights on the functions
        ``self.hats``: the least-squares coefficients, and each function's band-weighted draw of the white
        noise added with its coefficients interpolated to the voxels."""
        xp, H = self.xp, self.hats
        mix = np.linalg.inv(H @ H.T)
        Fw = xp.fft.rfftn(self._white())
        if buf is None and xp is not np:
            buf = xp.empty_like(Fw)
        layer = xp.zeros(self.pshape, dtype=xp.float32)
        for j in range(self.terms):
            a = xp.zeros(proj[0].shape, dtype=xp.float32)
            for k in range(self.terms):
                a += np.float32(mix[j, k]) * proj[k]
            fld = _weighted_field(Fw, shell, H[j], self.pshape, buf)
            self.up.axpy(a, fld, layer)
            del fld, a
        del Fw, buf
        return layer

    def share(self):
        """The noise's share of the gradient power at :data:`SIGMA0`, at each voxel of the tile."""
        xp = self.xp
        if self._sn is not None:
            s = self._sn / xp.maximum(self._ptw, 1e-30)
        else:
            w = xp.asarray(self._share_weights())[:, None, None, None]
            tw = (w * self.Pt).sum(0) if self.Pt is not None else self._ptw
            s = (w * self.Pn).sum(0) / xp.maximum(tw, 1e-30)
        return self.up(s)[tuple(slice(0, n) for n in self.shape)]


def _lattice_tensor(grads, r, d, truncate, gaussian_filter, xp, crop=None):
    """(6, ...) tensor at window *r* on every *d*-th voxel: a pre-smoothing at d/2, subsample, the rest;
    only the lattice points in *crop* (slices of the lattice) are kept."""
    crop = (slice(None),) * 3 if crop is None else crop
    out = None
    for i, (p, q) in enumerate(_PRODUCTS):
        prod = grads[p] * grads[q]
        if d == 1:
            sm = gaussian_filter(prod, r, mode="nearest", truncate=truncate)
        else:
            b = d / 2.0
            pre = gaussian_filter(prod, b, mode="nearest", truncate=truncate)[::d, ::d, ::d]
            sm = gaussian_filter(pre, math.sqrt(r * r - b * b) / d, mode="nearest", truncate=truncate)
            del pre
        del prod
        sm = sm[crop]
        if out is None:
            out = xp.empty((6,) + sm.shape, dtype=xp.float32)
        out[i] = sm
        del sm
    return out


def _directions(S, xp, want_s=False):
    """Smallest eigenvectors (3 arrays) of *S* (6, ...), and the perturbation factor when *want_s*."""
    if _fused(xp):
        *e, Sf = _kernel("directions")(*S)
        return e, (Sf if want_s else None)
    e = [xp.empty(S.shape[1:], dtype=xp.float32) for _ in range(3)]
    Sf = xp.empty(S.shape[1:], dtype=xp.float32) if want_s else None
    for z in range(0, S.shape[1], SLAB):
        sl = slice(z, z + SLAB)
        l1, l2, l3 = eigvals_sym3(S[:, sl], xp)
        if want_s:
            Sf[sl] = perturbation_factor(l1, l2, l3, xp)
        for a, v in zip(e, smallest_eigvec(S[:, sl], l3.astype(xp.float32), xp)):
            a[sl] = v
        del l1, l2, l3
    return e, Sf


def _lattice_step(r, c, cap=0):
    """The lattice step K's tensor at window *r* is computed on: 1, 2 or 4 voxels, dividing the cell *c*;
    with *cap* (1, 2 or 4, :attr:`AdaptiveScales.k_stride`) at most *cap*, whatever the cell."""
    d = 1 if r < 2.8 else (2 if r < 8 else 4)
    if cap:
        return min(d, int(cap))
    d = min(d, c)
    while c % d:
        d //= 2
    return d


def _presmoothed(grads, d, truncate, gaussian_filter, xp):
    """The 6 gradient products pre-smoothed at d/2 and subsampled every *d*-th voxel (the first step of
    :func:`_lattice_tensor`, shared by every rho on that lattice)."""
    out = []
    for p, q in _PRODUCTS:
        prod = grads[p] * grads[q]
        out.append(xp.ascontiguousarray(gaussian_filter(prod, d / 2.0, mode="nearest", truncate=truncate)[::d, ::d, ::d]))
        del prod
    return out


def _lattice_finish(pre, r, d, truncate, gaussian_filter, xp, crop):
    """(6, ...) tensor at window *r* from :func:`_presmoothed` products: the rest of :func:`_lattice_tensor`."""
    b = d / 2.0
    out = None
    for i, a in enumerate(pre):
        sm = gaussian_filter(a, math.sqrt(r * r - b * b) / d, mode="nearest", truncate=truncate)[crop]
        if out is None:
            out = xp.empty((6,) + sm.shape, dtype=xp.float32)
        out[i] = sm
        del sm
    return out


def _angles2(S1, e0, xp):
    """theta^2 between the smallest eigenvectors of *S1* (6, ...) and *e0* (3 arrays), float32."""
    if _fused(xp):
        return _kernel("angle2")(*S1, *e0)
    th2 = e0[0]  # the angle, slab by slab, over the clean direction's storage
    for z in range(0, S1.shape[1], SLAB):
        sl = slice(z, z + SLAB)
        e1 = smallest_eigvec(S1[:, sl], eigvals_sym3(S1[:, sl], xp)[2].astype(xp.float32), xp)
        dot = xp.abs(e0[0][sl] * e1[0] + e0[1][sl] * e1[1] + e0[2][sl] * e1[2])
        th2[sl] = xp.arccos(xp.clip(dot, 0.0, 1.0)) ** 2
        del e1, dot
    return th2


class KMaps:
    """``K(x)`` at each derivative scale and grid rho, from the tile and the tile plus its noise draw.

    Measured only where it is read: over *region* (slices of the tile; all of it
    when None), pooled from the angles within the window's reach of it. Computed
    when first asked for and kept as coarse cells; :meth:`at` returns the voxels
    of a region of the tile (beyond the measured cells, their edge values).
    """

    def __init__(self, tile, noisy, support, scales, gaussian_filter, xp, region=None):
        W = float(scales.noise_window)
        self.c = c = cell(W)
        self.xp, self.gf, self.scales = xp, gaussian_filter, scales
        self.shape = tuple(int(n) for n in tile.shape)
        self.pshape = tuple(-(-n // c) * c for n in self.shape)
        pad = [(0, p - n) for p, n in zip(self.pshape, self.shape)]
        grow = (lambda a: xp.pad(a, pad, mode="reflect")) if any(p for _, p in pad) else (lambda a: a)
        self.img, self.noisy = (
            grow(xp.asarray(tile, dtype=xp.float32)),
            grow(xp.asarray(noisy, dtype=xp.float32)),
        )
        valid = (xp.asarray(tile) != 0) if support is None else (xp.asarray(support) > 0)
        self.valid = grow(valid.astype(xp.float32)) > 0
        self.support = None if support is None else grow(xp.asarray(support, dtype=xp.float32))
        region = tuple(slice(0, n) for n in self.shape) if region is None else region
        R = pool_reach(W)
        self.lo = tuple(max(0, (r.start - R) // c * c) for r in region)
        self.hi = tuple(min(p, -(-(r.stop + R) // c) * c) for r, p in zip(region, self.pshape))
        self.cells = tuple((h - a) // c for a, h in zip(self.lo, self.hi))
        self.sw = W / 6.0 / c
        self._k, self._up = {}, {}

    def _row(self, s, last: bool = False):
        """K at derivative scale *s* for every grid rho (coarse cells).

        The gradients of the tile and of its noisy copy are computed once for all rhos; the rhos that
        share a lattice step share its pre-smoothed, subsampled products (:func:`_presmoothed`).
        """
        xp, gf, t, c = self.xp, self.gf, self.scales.truncate, self.c
        pool = lambda a: gf(a, self.sw, mode="nearest", truncate=3.0)  # noqa: E731
        steps = [_lattice_step(r, c, getattr(self.scales, "k_stride", 0)) for r in self.scales.rho_grid]
        # Everything on the part of the tile the measured cells read (each window's reach of them), its
        # start on a node of every lattice: the same values there as on the whole tile.
        dmax = max(steps)
        reach = max(_radius(r, t) if d == 1 else _lattice_reach(r, d, t) for r, d in zip(self.scales.rho_grid, steps))
        G = tuple(slice(max(0, a - reach) // dmax * dmax, min(p, h + reach))
                  for a, h, p in zip(self.lo, self.hi, self.pshape))
        rs = _radius(s, t)
        Gc = tuple(slice(max(0, g.start - rs), min(p, g.stop + rs)) for g, p in zip(G, self.pshape))
        sup = None if self.support is None else self.support[Gc]
        inG = tuple(slice(g.start - q.start, g.stop - q.start) for g, q in zip(G, Gc))
        grads = [tuple(xp.ascontiguousarray(q[inG]) for q in _gradients(self.img[Gc], s, t, gf, xp, sup))]
        grads.append(tuple(xp.ascontiguousarray(q[inG]) for q in _gradients(self.noisy[Gc], s, t, gf, xp, sup)))
        if last:
            self.noisy = self.support = sup = None  # (*last*: no other scale is measured from them)
        pre = {}
        row = []
        win = _Windows(True, t, gf, xp) if getattr(self.scales, "window_cascade", False) else None
        for i, (r, d) in enumerate(zip(self.scales.rho_grid, steps)):
            # the nodes covering the measured cells (a step above the cell: the nodes whose span holds them)
            crop = tuple(slice(a // d, -(-h // d)) for a, h in zip(self.lo, self.hi))
            if d > 1 and d not in pre:
                if d > c and d // 2 in pre:
                    # a step above the cell: the half step's products smoothed by the rest of d/2, every 2nd node
                    h = d // 2
                    rest = math.sqrt((d / 2.0) ** 2 - (h / 2.0) ** 2) / h
                    pre = {d: [[xp.ascontiguousarray(gf(a, rest, mode="nearest", truncate=t)[::2, ::2, ::2])
                                for a in ps] for ps in pre[h]]}
                else:
                    pre = {d: [_presmoothed(g, d, t, gf, xp) for g in grads]}
            if d > 1 and all(e == d or e > c for e in steps[i + 1 :]):
                grads = None  # the later rhos need only these pre-smoothed products (or ones made from them)
            if d == 1:
                # this window's reach of the cells only
                rr = _radius(r, t)
                sub = tuple(slice(max(g.start, a - rr) - g.start, min(g.stop, h + rr) - g.start)
                            for a, h, g in zip(self.lo, self.hi, G))
                at = tuple(slice(a - g.start - q.start, h - g.start - q.start)
                           for a, h, g, q in zip(self.lo, self.hi, G, sub))
                S0 = _lattice_tensor([q[sub] for q in grads[0]], r, d, t, gf, xp, at)
            else:
                at = tuple(slice((a - g.start) // d, -(-(h - g.start) // d)) for a, h, g in zip(self.lo, self.hi, G))
                S0 = self._windowed(win, 0, pre[d][0], r, d, at)
            e0, Sf = _directions(S0, xp, want_s=True)
            del S0
            if d == 1:
                S1 = _lattice_tensor([q[sub] for q in grads[1]], r, d, t, gf, xp, at)
            else:
                S1 = self._windowed(win, 1, pre[d][1], r, d, at)
            th2 = _angles2(S1, e0, xp)
            del S1, e0
            m = self.valid[::d, ::d, ::d][crop] & xp.isfinite(Sf) & (Sf > 0)
            Sf = xp.where(m, Sf, 0.0).astype(xp.float32)
            th2 = xp.where(m, th2, 0.0).astype(xp.float32)
            if d > c:
                # each node's values for every cell of its span, then the measured cells
                Sf, th2, m = (self._to_cells(a, d) for a in (Sf, th2, m))
            cc = max(1, c // d)
            m1 = m & (th2 < V_RANDOM / 2)
            K0 = pool(_bsum(th2 * m1, cc)) / xp.maximum(pool(_bsum(Sf * m1, cc)), 1e-30)
            del m1
            K0v = K0
            for ax in range(3):
                K0v = xp.repeat(K0v, cc, axis=ax)
            m2 = m & (Sf * K0v < V_RANDOM / 2)
            del K0v
            row.append(
                (pool(_bsum(th2 * m2, cc)) / xp.maximum(pool(_bsum(Sf * m2, cc)), 1e-30)).astype(xp.float32)
            )
            del th2, Sf, m, m2, K0
        del grads, pre
        return row

    def _windowed(self, win, which, pre, r, d, at):
        """(6, ...) tensor at window *r* on the *d* lattice over the nodes *at*, from *pre* (the tile's products,
        *which* 0, or the noisy copy's, 1): :func:`_lattice_finish`, or with *win* (window_cascade) from the
        last window on this lattice."""
        if win is None:
            return _lattice_finish(pre, r, d, self.scales.truncate, self.gf, self.xp, at)
        return self.xp.ascontiguousarray(win.at((which, d), pre, r, d)[(slice(None),) + tuple(at)])

    def _to_cells(self, a, d):
        """Values at the nodes of a lattice step *d* above the cell, each repeated over the cells of its span,
        over the measured cells."""
        xp, rep = self.xp, d // self.c
        for ax in range(3):
            a = xp.repeat(a, rep, axis=ax)
        off = tuple((lo % d) // self.c for lo in self.lo)
        return xp.ascontiguousarray(a[tuple(slice(o, o + n) for o, n in zip(off, self.cells))])

    def park(self, on_host: bool):
        """Move the tile, its noisy copy and the masks to host memory (*on_host*) or back to the device,
        so the other passes have the device while K is not being measured. No-op on numpy."""
        if self.xp is np or self.img is None:
            return
        names = ("img", "noisy", "valid", "support")
        for n in names:
            a = getattr(self, n)
            if a is not None:
                setattr(self, n, a.get() if on_host else self.xp.asarray(a))

    def prepare(self, sigmas, release: bool = True):
        """Measure ``K`` at each of *sigmas* now, then (*release*) drop the tile and its noisy copy (the
        noisy copy as soon as the last scale's gradients are taken)."""
        self.park(False)
        todo = [s for s in dict.fromkeys(sigmas) if s not in self._k]
        for i, s in enumerate(todo):
            self._k[s] = self._row(s, last=release and i == len(todo) - 1)
        if release:
            self.img = self.noisy = self.valid = self.support = None

    def at(self, s, k, region):
        """``K`` at derivative scale *s* and the *k*-th grid rho over *region* (slices of the tile)."""
        if s not in self._k:
            self._k[s] = self._row(s)
        key = tuple((r.start, r.stop) for r in region)
        if key not in self._up:
            rel = tuple(slice(r.start - a, r.stop - a) for r, a in zip(region, self.lo))
            self._up = {key: Upsampler(rel, self.cells, self.c, self.xp)}
        return self._up[key](self._k[s][k])
