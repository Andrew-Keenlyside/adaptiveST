"""Locally adaptive structure-tensor scales: each voxel its own ``sigma`` and ``rho``, from the image.

Every voxel gets its own integration scale ``rho`` and derivative scale ``sigma``,
from the image alone, in voxels. Nothing is calibrated per dataset and nothing is
sampled from the rest of the volume: the noise and the noise factors ``K`` are
measured in each voxel's own window (:mod:`adaptivest.local_noise`).

**The grids** are sampled in log scale at ratio sqrt(2) (two samples per octave,
the usual scale-space sampling): ``rho`` from :data:`RHO_MIN` = sqrt(2)
(Lindeberg's smallest integration factor over a unit derivative scale) to the
configured ``rho_max``; ``sigma`` from :data:`SIGMA0` = 0.5 to
``rho_max / sqrt(2)``. Both lie on the lattice ``2^(k/2)`` when ``rho_max`` does.

**rho(x): the smallest window that reaches a target angular precision.** At a
derivative scale ``s``, the tensor at each grid ``rho`` predicts the angular
variance of its smallest eigenvector as ``V = K(x; s, rho) * S``, with ``S =
sum_i (l_i + l_3) / (l_i - l_3)^2`` (first-order eigenvector perturbation:
large eigenvalue gaps, a well-determined direction). ``K(x; s, rho)`` is measured
in x's window: the mean squared angle by which one draw of the window's own
noise moves the direction, over the mean ``S``. ``V`` is smoothed over
:data:`V_SMOOTH` voxels; ``rho(x)`` is where it first falls to
``precision_deg^2``, interpolated in ``log rho`` (the grid's top where it never
does), and ``log rho`` is smoothed over :data:`RHO_SMOOTH` voxels.

**The derivative scale: integrated (default) or selected.** Both read the
Lindeberg response ``R(s) = s^2 |grad L_s|^2``, averaged with a Gaussian of
width ``rho(x)`` (windows at the grid ``rho`` blended in ``log rho``), at every
grid ``s``.

- ``sigma_rule="integrate"`` (default since 0.7.0): no scale is chosen. The
  tensor is ``sum_s s^2 S(s, rho) / sum_s s^2 tr S(s, rho)`` over every grid
  sigma: each scale's trace-normalised tensor, weighted by its share of ``R``.
  ``sigma(x)`` is the R-weighted geometric mean of ``s``. A choice between two
  peaks of ``R`` flips where they trade places, which drew sharp edges in the
  sigma map inside textured tissue; a weighted sum moves continuously.
  With ``scale_window`` above 0 (off by default) each scale has its own window,
  ``sqrt(rho(x)^2 + (scale_window * s)^2)`` (or, ``scale_window_rule="larger"``, the larger of the
  two terms): a derivative scale is never averaged over less than that multiple of itself, so a
  window holds the structure it reads (``rho(x)`` alone is the noise test's window and can be
  smaller than the coarse scales that carry the weight).
- ``sigma_rule="select"`` (0.6.1): ``sigma(x)`` is where ``R`` first stops
  rising over ``s``: its first peak, or its first shoulder (a positive local
  minimum of the slope in ``log s``); the flattest slope where there is
  neither. The tensor blends the trace-normalised tensors at the neighbouring
  grid ``(sigma, rho)`` bilinearly in ``(log sigma, log rho)``.

**Three passes**, so the first ``rho`` is not skewed by an assumed ``sigma``:
``rho`` at :data:`SIGMA0` (the smallest derivative scale, nearly no
smoothing); ``sigma`` over that ``rho``; ``rho`` again at ``sigma(x)`` (``V``
blended between the grid sigmas). :func:`adaptivest.eigen` reads FA and the
direction from the tensor as from a fixed one.

**Chunking** changes the result slightly: the scale search and the blend are
local filters inside the halo, but the noise and ``K`` are window statistics
each tile measures from its own context. The noise layer itself is drawn by
position in the volume, so tiles add the same noise to the same voxels.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

SQRT2 = math.sqrt(2.0)
#: The smallest integration scale (voxels): Lindeberg's smallest integration factor sqrt(2).
RHO_MIN = SQRT2
#: The first pass's derivative scale and the smallest of the sigma grid (voxels).
SIGMA0 = 0.5
#: Default largest integration scale (voxels).
RHO_MAX = 16.0
#: Smoothing of the predicted variance and of log rho (voxels).
V_SMOOTH = 2.0
RHO_SMOOTH = 2.0
#: How the derivative scale enters the tensor (:attr:`AdaptiveScales.sigma_rule`).
SIGMA_RULES = ("integrate", "select")
#: How rho(x) and a derivative scale combine into that scale's window (:attr:`AdaptiveScales.scale_window_rule`).
SCALE_WINDOW_RULES = ("squares", "larger")
#: E[theta^2] of a random axis against a fixed one: no prediction is worse.
V_RANDOM = math.pi - 2.0
#: Default target angular precision (degrees).
PRECISION_DEG = 15.0
#: Default width (voxels) of the window the noise and the noise factors are measured in.
NOISE_WINDOW = 128.0
#: z-planes per slab of the per-voxel eigen steps: bounds their float64 temporaries.
SLAB = 16

#: One pass with the integrated tensor: sigma read off the blend's sums (True) or from its own step
#: beforehand (False, the earlier route; the same numbers to rounding, kept for benchmarks).
_SIGMA_FROM_BLEND = True
#: With sigma from the blend, the rho search computed only where the core's rho reads it (True; the same rho
#: at the core to rounding) or over the whole block (False, as before; kept for benchmarks).
_RHO_CROPPED = True
#: The rho/sigma grid weights in one GPU kernel (True) or as array expressions (False, as before).
_LOG_WEIGHTS_FUSED = True

# Tensor component order: [zz, yy, xx, zy, zx, yx].
_PRODUCTS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _radius(s: float, truncate: float) -> int:
    return int(float(truncate) * float(s) + 0.5)


def log_grid(lo: float, hi: float, ratio: float = SQRT2) -> tuple:
    """``lo`` to ``hi`` sampled uniformly in log scale, steps at most *ratio* (both ends included)."""
    lo, hi = float(lo), float(hi)
    if hi <= lo:
        return (lo,)
    n = int(math.ceil(math.log(hi / lo) / math.log(ratio) - 1e-9))
    return tuple(float(x) for x in np.geomspace(lo, hi, n + 1))


def rho_grid(rho_max: float) -> tuple:
    """The integration scales the rho search tries (voxels): :data:`RHO_MIN` to *rho_max*, log-spaced.

    Parameters
    ----------
    rho_max : float
        The largest window (voxels), :attr:`AdaptiveScales.rho_max`.

    Returns
    -------
    tuple of float
        The grid, both ends included, at steps of a ratio of at most sqrt(2).
    """
    return log_grid(RHO_MIN, rho_max)


def sigma_grid(rho_max: float) -> tuple:
    """The derivative scales (voxels): :data:`SIGMA0` to ``rho_max / sqrt(2)``, log-spaced.

    Parameters
    ----------
    rho_max : float
        The largest window (voxels), :attr:`AdaptiveScales.rho_max`.

    Returns
    -------
    tuple of float
        The grid, both ends included, at steps of a ratio of at most sqrt(2).
    """
    return log_grid(SIGMA0, max(SIGMA0, float(rho_max) / SQRT2))


@dataclass(frozen=True)
class AdaptiveScales:
    """The per-run settings: the precision target, the Gaussian truncation, the grids' top and the noise window.

    A frozen dataclass: give any of the attributes below as keyword arguments, e.g.
    ``AdaptiveScales(precision_deg=10, rho_max=16)``; an invalid value raises ValueError.
    :meth:`as_dict` and :meth:`from_dict` save and restore the settings.
    """

    #: Target angular s.d. (degrees) of each direction under the image's noise; smaller gives larger windows.
    precision_deg: float = PRECISION_DEG
    #: Gaussian kernel radius in s.d.
    truncate: float = 3.0
    #: Largest window (voxels); also sets sigma's range, the halo and much of the cost.
    rho_max: float = RHO_MAX
    #: Width (voxels) of the window the noise and ``K`` are measured in at each voxel.
    noise_window: float = NOISE_WINDOW
    #: Passes of the rho search: 2, rho at SIGMA0, sigma over it, rho again at sigma(x); 1, the first rho
    #: and the sigma over it (about 5 times faster; directions in tissue move by a median 0.5 degrees).
    passes: int = 2
    #: Lattice step (1, 2 or 4 voxels) the scale searches evaluate the larger windows on, as ``K`` does:
    #: the tensor, its variance and the windowed energies at a window of 2.8 voxels or more are computed
    #: on every *stride*-th voxel (window below 8 voxels: at most 2) and interpolated to the voxels. 1 (the
    #: default) is the full-resolution search, unchanged.
    stride: int = 1
    #: How the derivative scale enters the tensor. "integrate" (the default since 0.7.0): the tensor is
    #: the sum over every grid sigma of the scale-normalised tensors ``s^2 S(s, rho)``, normalised by
    #: their total trace, so each scale counts in proportion to its share of the normalised gradient
    #: energy R(s) in the voxel's window; ``sigma(x)`` is the R-weighted geometric mean of s and sets
    #: the second rho. "select" (0.6.1): sigma(x) is R's first peak or shoulder and the tensor is blended
    #: at the neighbouring grid sigma only.
    sigma_rule: str = "integrate"
    #: The smallest window a derivative scale is averaged over, as a multiple of that scale. With a
    #: value above 0, derivative scale ``s`` has its own window (at most ``rho_max``), built from
    #: ``rho(x)`` and ``scale_window * s`` as :attr:`scale_window_rule` says, both in the integrated
    #: tensor and in the windowed energies sigma is read from. ``rho(x)`` itself, the window the
    #: noise test asks for, is found as before. 0 (the default): every scale is averaged over
    #: ``rho(x)``. Needs ``sigma_rule="integrate"``.
    scale_window: float = 0.0
    #: How the window of scale ``s`` is built when ``scale_window`` is above 0. "squares" (the
    #: default): ``sqrt(rho(x)^2 + (scale_window * s)^2)``, a Gaussian of width rho(x) followed by one
    #: of width ``scale_window * s``; the window never falls below ``scale_window * s`` and keeps
    #: rho(x)'s own variation everywhere. "larger": the larger of ``rho(x)`` and ``scale_window * s``;
    #: where the scale's term wins, rho(x) no longer affects the window.
    scale_window_rule: str = "squares"
    #: Where the noise layer's white noise is drawn. "host" (the default): numpy generators by block of
    #: the volume, on the CPU. "device": a hash of each voxel's position in the volume, on the GPU (no CPU
    #: work or transfer per tile); equally independent of the tile, but a different draw.
    noise_draw: str = "host"
    #: Lattice step (1, 2 or 4 voxels) the integrated tensor evaluates its larger windows on, as
    #: ``stride`` does for the scale search: the gradient products are pre-smoothed at d/2 on every d-th
    #: voxel (aligned to the volume, so tiles agree), smoothed to the window there and interpolated
    #: linearly back to the voxels. A window of 2.8 voxels or more is eligible (below 8 voxels: at most 2).
    #: 1 (the default) computes every window at full resolution, unchanged.
    blend_stride: int = 1
    #: Lattice step (1, 2 or 4 voxels) the integrated tensor computes its larger derivative scales on: a
    #: scale s of at least 2 d (d at most *gradient_stride*) is differentiated on every d-th voxel of the
    #: image (and the mask) smoothed at d/2, at the remaining sqrt(s^2 - (d/2)^2) / d steps, and its
    #: tensors are windowed there and interpolated linearly back to the voxels, as ``blend_stride`` does
    #: for the windows. Only where every window of the scale is at least d voxels. 1 (the default)
    #: computes every scale at full resolution, unchanged.
    gradient_stride: int = 1
    #: Frequency bands the noise is measured and drawn in: 0 (the default) gives ``ceil(2 pi rho_max) / 2``
    #: (50 at rho_max 16); fewer, wider bands of equal coefficient count describe the noise spectrum more
    #: coarsely and need proportionally fewer transforms of the tile (two per band).
    noise_bands: int = 0
    #: Transforms the noise layer (the noise draw ``K`` is measured with) is made with. 0 (the default): one
    #: per band, each band's draw weighted by its own noise map. n of 2 or more (fewer than the bands): at
    #: each cell the bands' weights are fitted by n piecewise-linear functions of the band index (least
    #: squares), and the layer is the sum of n draws, each with its function's spectrum, weighted by the
    #: fitted coefficients: n transforms instead of one per band. The noise maps are unchanged.
    noise_layer_terms: int = 0
    #: Each window of a lattice smoothed from the window before it (a Gaussian of
    #: ``sqrt(r_k^2 - r_(k-1)^2)``) instead of from the products, in ``K``, the rho search and the
    #: integrated tensor: shorter kernels, and truncated Gaussians do not combine exactly, so the values move
    #: slightly. False (the default): every window from the products.
    window_cascade: bool = False
    #: Largest lattice step (voxels) ``K``'s windows are evaluated on. 0 (the default): at most the noise
    #: cell (2 voxels at a 32-voxel noise window, 4 from 64 voxels up). 1, 2 or 4: at most that, whatever the
    #: cell; a step above the cell counts each node's angle for every cell it covers, its products
    #: pre-smoothed from the half step's.
    k_stride: int = 0

    def __post_init__(self):
        if int(self.noise_bands) < 0 or int(self.noise_bands) == 1:
            raise ValueError(f"noise_bands must be 0 (the default count) or at least 2, got {self.noise_bands!r}")
        if int(self.noise_layer_terms) < 0 or int(self.noise_layer_terms) == 1:
            raise ValueError(f"noise_layer_terms must be 0 (every band) or at least 2, got {self.noise_layer_terms!r}")
        if self.k_stride not in (0, 1, 2, 4):
            raise ValueError(f"k_stride must be 0 (up to the noise cell), 1, 2 or 4, got {self.k_stride!r}")
        if self.passes not in (1, 2):
            raise ValueError(f"passes must be 1 or 2, got {self.passes!r}")
        if self.stride not in (1, 2, 4):
            raise ValueError(f"stride must be 1, 2 or 4, got {self.stride!r}")
        if self.blend_stride not in (1, 2, 4):
            raise ValueError(f"blend_stride must be 1, 2 or 4, got {self.blend_stride!r}")
        if self.gradient_stride not in (1, 2, 4):
            raise ValueError(f"gradient_stride must be 1, 2 or 4, got {self.gradient_stride!r}")
        if self.noise_draw not in ("host", "device"):
            raise ValueError(f"noise_draw must be 'host' or 'device', got {self.noise_draw!r}")
        if self.sigma_rule not in SIGMA_RULES:
            raise ValueError(f"sigma_rule must be one of {SIGMA_RULES}, got {self.sigma_rule!r}")
        if not float(self.scale_window) >= 0.0:
            raise ValueError(f"scale_window must be 0 or more, got {self.scale_window!r}")
        if self.scale_window > 0.0 and self.sigma_rule != "integrate":
            raise ValueError('scale_window needs sigma_rule="integrate"')
        if self.scale_window_rule not in SCALE_WINDOW_RULES:
            raise ValueError(f"scale_window_rule must be one of {SCALE_WINDOW_RULES}, got {self.scale_window_rule!r}")

    @property
    def rho_grid(self) -> tuple:
        """The integration scales searched (voxels): :func:`rho_grid` at :attr:`rho_max`."""
        return rho_grid(self.rho_max)

    @property
    def sigma_grid(self) -> tuple:
        """The derivative scales (voxels): :func:`sigma_grid` at :attr:`rho_max`."""
        return sigma_grid(self.rho_max)

    def halo(self) -> int:
        """Voxels of context a tile reads: the three passes and the blend, plus the noise window's pooling."""
        from .local_noise import pool_reach

        # A lattice reads a little beyond the window (its pre-smoothing, a cell of interpolation): a few
        # voxels, in the Gaussian tails, kept to two cells rather than grown at every step of the chain.
        lattice = 2 * self.stride if self.stride > 1 else 0
        return chain_halo(self.rho_max, self.truncate, self.passes) + pool_reach(self.noise_window) + lattice

    def equivalent_scales(self) -> tuple[float, float]:
        """``(sigma, rho)`` whose fixed-scale halo (``st_halo_voxels``) equals :meth:`halo`, for the stage's planners."""
        sig = float(max(self.sigma_grid))
        return sig, (self.halo() - _radius(sig, self.truncate)) / float(self.truncate)

    def as_dict(self) -> dict:
        """The settings as a plain dict (for JSON or a hash), read back by :meth:`from_dict`.

        ``stride`` at 1, ``scale_window`` at 0 (with its rule) and ``sigma_rule="select"`` are left
        out, so settings that earlier versions could save give the same dict as they did then.
        """
        d = asdict(self)
        if d["stride"] == 1:
            del d["stride"]  # the default leaves the settings (and their hashes) as they were
        if d["sigma_rule"] == "select":
            del d["sigma_rule"]  # 0.6.1's rule: its settings (and their hashes) as they were
        if not d["scale_window"]:
            del d["scale_window"]  # the default leaves the settings (and their hashes) as they were
            del d["scale_window_rule"]  # no window of its own: the rule changes nothing
        if d["noise_draw"] == "host":
            del d["noise_draw"]  # the default leaves the settings (and their hashes) as they were
        if d["blend_stride"] == 1:
            del d["blend_stride"]  # the default leaves the settings (and their hashes) as they were
        if d["gradient_stride"] == 1:
            del d["gradient_stride"]  # the default leaves the settings (and their hashes) as they were
        if d["noise_bands"] == 0:
            del d["noise_bands"]  # the default leaves the settings (and their hashes) as they were
        for key, default in (("noise_layer_terms", 0), ("window_cascade", False), ("k_stride", 0)):
            if d[key] == default:
                del d[key]  # the default leaves the settings (and their hashes) as they were
        return d

    @classmethod
    def from_dict(cls, d: dict | AdaptiveScales | None) -> AdaptiveScales | None:
        """Settings from a dict of :meth:`as_dict`; an :class:`AdaptiveScales` or None comes back as it is.

        A missing key takes its default, except ``sigma_rule``: settings saved before 0.7.0 carry no
        rule, ran with "select", and load as "select".

        Parameters
        ----------
        d : dict, AdaptiveScales or None
            The saved settings.

        Returns
        -------
        AdaptiveScales or None
        """
        if d is None or isinstance(d, AdaptiveScales):
            return d
        return cls(
            precision_deg=float(d.get("precision_deg", PRECISION_DEG)),
            truncate=float(d.get("truncate", 3.0)),
            rho_max=float(d.get("rho_max", RHO_MAX)),
            noise_window=float(d.get("noise_window") or NOISE_WINDOW),
            passes=int(d.get("passes", 2)),
            stride=int(d.get("stride", 1)),
            # Settings saved before 0.7.0 carry no rule: they ran (and reproduce with) "select".
            sigma_rule=str(d.get("sigma_rule", "select")),
            scale_window=float(d.get("scale_window") or 0.0),
            scale_window_rule=str(d.get("scale_window_rule", "squares")),
            noise_draw=str(d.get("noise_draw", "host")),
            blend_stride=int(d.get("blend_stride", 1)),
            gradient_stride=int(d.get("gradient_stride", 1)),
            noise_bands=int(d.get("noise_bands", 0)),
            noise_layer_terms=int(d.get("noise_layer_terms", 0)),
            window_cascade=bool(d.get("window_cascade", False)),
            k_stride=int(d.get("k_stride", 0)),
        )


def chain_halo(rho_max: float, truncate: float, passes: int = 2) -> int:
    """Voxels of context the chain reads: rho (first pass), sigma over it, rho again at sigma(x) (when
    *passes* is 2), the blend."""
    t = float(truncate)
    r_rho = _radius(max(rho_grid(rho_max)), t)
    r_sig = _radius(max(sigma_grid(rho_max)), t)
    smooth = _radius(V_SMOOTH, t) + _radius(RHO_SMOOTH, t)
    first = _radius(SIGMA0, t) + r_rho + smooth  # rho at SIGMA0, at a voxel
    sig = max(first, r_sig + r_rho)  # sigma at a voxel: rho there, and the windowed energies
    if int(passes) == 1:
        return max(sig, r_sig + r_rho)  # the blend at a voxel reads its own scales only
    second = smooth + max(sig, r_sig + r_rho)  # rho again: V at neighbours, each at its own sigma
    return max(second, r_sig + r_rho)  # the blend at a voxel


# ---------------------------------------------------------------------------
# Array-module helpers (numpy or cupy)
# ---------------------------------------------------------------------------


def _free(xp):
    """Return cupy's cached blocks to the device between the large stages (no-op on numpy)."""
    if xp is not np:
        xp.get_default_memory_pool().free_all_blocks()


def _xp_of(a):
    try:
        import cupy

        return cupy.get_array_module(a)
    except ImportError:  # pragma: no cover - CPU-only installs
        return np


_ORDERS = ([1, 0, 0], [0, 1, 0], [0, 0, 1])


def _filter1d_of(gaussian_filter):
    """The 1-D Gaussian filter of the module *gaussian_filter* comes from (scipy's or cupyx's own), else None."""
    import scipy.ndimage as sn

    if gaussian_filter is sn.gaussian_filter:
        return sn.gaussian_filter1d
    try:
        import cupyx.scipy.ndimage as cn
    except ImportError:  # pragma: no cover - CPU-only installs
        return None
    return cn.gaussian_filter1d if gaussian_filter is cn.gaussian_filter else None


def _derivatives(v, s, truncate, gaussian_filter, smooth):
    """``[v smoothed (when *smooth*),] d/dz, d/dy, d/dx`` of *v* at derivative scale *s* (``mode="nearest"``).

    ``gaussian_filter`` filters one axis after the other (z, y, x); the four results share their first
    passes (the z smoothing for three of them, then the y smoothing for two), so with scipy's or cupyx's own
    filter they are made from 9 one-axis passes instead of 12, each the same pass on the same input: the
    same numbers. Any other *gaussian_filter* is called once per result."""
    f1 = _filter1d_of(gaussian_filter)
    if f1 is None or int(float(truncate) * float(s) + 0.5) <= 0:
        out = [gaussian_filter(v, s, order=o, mode="nearest", truncate=truncate) for o in _ORDERS]
        return ([gaussian_filter(v, s, mode="nearest", truncate=truncate)] if smooth else []) + out
    k = dict(mode="nearest", truncate=truncate)
    P = f1(v, s, axis=0, **k)
    Q = f1(P, s, axis=1, **k)
    gx = f1(Q, s, axis=2, order=1, **k)
    g0 = f1(Q, s, axis=2, **k) if smooth else None
    del Q
    gy = f1(f1(P, s, axis=1, order=1, **k), s, axis=2, **k)
    del P
    gz = f1(f1(f1(v, s, axis=0, order=1, **k), s, axis=1, **k), s, axis=2, **k)
    return ([g0] if smooth else []) + [gz, gy, gx]


def _ndc_gradients(mv, m, s, truncate, gaussian_filter, xp, scale=1.0):
    """``(gz, gy, gx)`` of the normalised convolution ``G*(mv) / G*(m)`` at derivative scale *s*, times
    *scale* (``mv`` the image times the support *m*): ``(G'*mv G*m - G*mv G'*m) / (G*m)^2``, zero where
    ``G*m`` is at most 1e-3. With scipy's or cupyx's own filter the eight filtered arrays share their first
    one-axis passes and each gradient is formed as soon as its two derivatives exist, so no more arrays are
    held at once than with one call per filtered array: the same numbers."""
    f1 = _filter1d_of(gaussian_filter)
    fused = xp is not np and all(a.dtype == xp.float32 for a in (mv, m))

    def form(dv, dc, c, cv, inv2):
        if fused and dv.dtype == xp.float32 and dv.flags.c_contiguous:
            return _ew("ndc_form")(dc, c, cv, inv2, dv)  # over dv, which is not read again: no temporaries
        return ((dv * c - cv * dc) * inv2).astype(xp.float32)

    def weights(c):
        if fused and c.dtype == xp.float32:
            return _ew("ndc_inv2")(c, np.float32(scale), scale != 1.0)
        ok = c > 1e-3
        inv2 = xp.where(ok, 1.0 / xp.where(ok, c, 1.0) ** 2, 0.0).astype(xp.float32)
        return inv2 if scale == 1.0 else inv2 / np.float32(scale)

    if f1 is None or int(float(truncate) * float(s) + 0.5) <= 0:
        c, *dc = _derivatives(m, s, truncate, gaussian_filter, True)
        cv, *dv = _derivatives(mv, s, truncate, gaussian_filter, True)
        inv2 = weights(c)
        return tuple(form(a, b, c, cv, inv2) for a, b in zip(dv, dc))
    k = dict(mode="nearest", truncate=truncate)
    Pm = f1(m, s, axis=0, **k)
    Q = f1(Pm, s, axis=1, **k)
    c, dcx = f1(Q, s, axis=2, **k), f1(Q, s, axis=2, order=1, **k)
    Pv = f1(mv, s, axis=0, **k)
    Q = f1(Pv, s, axis=1, **k)
    cv, dvx = f1(Q, s, axis=2, **k), f1(Q, s, axis=2, order=1, **k)
    del Q
    inv2 = weights(c)
    gx = form(dvx, dcx, c, cv, inv2)
    del dvx, dcx
    dcy = f1(f1(Pm, s, axis=1, order=1, **k), s, axis=2, **k)
    del Pm
    dvy = f1(f1(Pv, s, axis=1, order=1, **k), s, axis=2, **k)
    del Pv
    gy = form(dvy, dcy, c, cv, inv2)
    del dvy, dcy
    dcz = f1(f1(f1(m, s, axis=0, order=1, **k), s, axis=1, **k), s, axis=2, **k)
    dvz = f1(f1(f1(mv, s, axis=0, order=1, **k), s, axis=1, **k), s, axis=2, **k)
    gz = form(dvz, dcz, c, cv, inv2)
    return gz, gy, gx


def _gradients(vol, s, truncate, gaussian_filter, xp, support=None):
    """``(gz, gy, gx)`` at derivative scale *s*, float32.

    With *support* (0/1 where the image counts) the gradient is that of the
    normalised convolution ``G*(m I) / G*(m)`` (normalised differential
    convolution): only the supported intensities shape it, and the step where
    the support ends is never differentiated. Zero where the window holds no
    support.
    """
    v = xp.asarray(vol, dtype=xp.float32)
    if support is None:
        return tuple(_derivatives(v, s, truncate, gaussian_filter, False))
    m = xp.asarray(support, dtype=xp.float32)
    return _ndc_gradients(m * v, m, s, truncate, gaussian_filter, xp)


def _tensor(grads, r, truncate, gaussian_filter, xp, dtype, support=None):
    """(6, ...) tensor at window *r* from one set of gradients; with *support*, only supported voxels'
    outer products are averaged (not renormalised: fewer samples, a larger predicted variance)."""
    S = xp.empty((6,) + grads[0].shape, dtype=dtype)
    for i, (p, q) in enumerate(_PRODUCTS):
        prod = grads[p] * grads[q]
        if support is not None:
            prod = prod * support
        gaussian_filter(prod.astype(dtype, copy=False), r, mode="nearest", output=S[i], truncate=truncate)
    return S


def eigvals_sym3(S, xp):
    """``(l1, l2, l3)`` descending, of the symmetric tensors ``S`` (6, ...) [zz, yy, xx, zy, zx, yx]; closed form."""
    a11, a22, a33, a12, a13, a23 = (S[i].astype(xp.float64, copy=False) for i in range(6))
    p1 = a12 * a12 + a13 * a13 + a23 * a23
    q = (a11 + a22 + a33) / 3.0
    b11, b22, b33 = a11 - q, a22 - q, a33 - q
    p2 = b11 * b11 + b22 * b22 + b33 * b33 + 2.0 * p1
    p = xp.sqrt(p2 / 6.0)
    safe = p > 1e-300
    inv = xp.where(safe, 1.0 / xp.where(safe, p, 1.0), 0.0)
    c11, c22, c33, c12, c13, c23 = b11 * inv, b22 * inv, b33 * inv, a12 * inv, a13 * inv, a23 * inv
    det = c11 * (c22 * c33 - c23 * c23) - c12 * (c12 * c33 - c23 * c13) + c13 * (c12 * c23 - c22 * c13)
    r = xp.clip(det / 2.0, -1.0, 1.0)
    phi = xp.arccos(r) / 3.0
    l1 = q + 2.0 * p * xp.cos(phi)
    l3 = q + 2.0 * p * xp.cos(phi + 2.0 * math.pi / 3.0)
    l2 = 3.0 * q - l1 - l3
    return l1, l2, l3


def perturbation_factor(l1, l2, l3, xp):
    """``S = (l1 + l3)/(l1 - l3)^2 + (l2 + l3)/(l2 - l3)^2``: small where the smallest eigenvector is well determined.

    Where the tensor is zero (``l1 == 0``: a flat region, such as constant padding) the direction is
    undefined and ``S`` is ``+inf``; callers treat a non-finite ``S`` as a random direction. The
    eigenvalues are taken in float64, so the gap's floor ``1e-12 * |l1|`` does not underflow when squared.
    """
    l1, l2, l3 = (xp.asarray(a, dtype=xp.float64) for a in (l1, l2, l3))
    scale = xp.abs(l1)
    flat = ~(scale > 0)  # also where l1 is NaN
    eps = xp.where(flat, 1.0, 1e-12 * scale)
    s = (l1 + l3) / xp.maximum(l1 - l3, eps) ** 2 + (l2 + l3) / xp.maximum(l2 - l3, eps) ** 2
    return xp.where(flat, xp.inf, s)


_LOGW = {}

_LOGW_SRC = """
    T lx = log(x);
    T a = lg[0], b = lg[m];
    lx = lx < a ? a : (lx > b ? b : lx);
    long long N = _ind.size();
    for (int k = 0; k <= m; ++k) W[k * N + i] = (T)0;
    for (int k = 0; k < m; ++k) {
        T lo = lg[k], hi = lg[k + 1];
        bool inside = (lx >= lo) && ((lx < hi) || ((k == m - 1) && (lx <= hi)));
        if (inside) {
            T t = (lx - lo) / dl[k];
            T u = (T)1 - t;
            W[k * N + i] = u;
            W[(k + 1) * N + i] = t;
            if (u != (T)0 && !used[k]) used[k] = 1;
            if (t != (T)0 && !used[k + 1]) used[k + 1] = 1;
            break;
        }
    }
"""


def _log_weights_gpu(x, lg, xp):
    """:func:`_log_weights` on the GPU in one pass (one kernel writes every grid point's weights and marks
    the grid points with any weight): the same numbers."""
    if "k" not in _LOGW:
        _LOGW["k"] = xp.ElementwiseKernel("T x, raw T lg, raw T dl, int32 m", "raw T W, raw int32 used", _LOGW_SRC,
                                         "adaptivest_log_weights", options=("--fmad=false",))
    m = len(lg) - 1
    dt = x.dtype
    W = xp.empty((m + 1,) + x.shape, dtype=dt)
    lgd = xp.asarray(np.asarray(lg, dtype=dt))
    dld = xp.asarray(np.asarray([float(lg[k + 1]) - float(lg[k]) for k in range(m)], dtype=dt))
    used = xp.zeros(m + 1, dtype=xp.int32)
    _LOGW["k"](xp.ascontiguousarray(x), lgd, dld, np.int32(m), W, used)
    used = used.get()
    return {k: W[k] for k in range(m + 1) if used[k]}


def _log_weights(x, grid, xp):
    """{index: weight array} for linear interpolation of ``log x`` on ``log grid`` (clamped)."""
    lg = np.log(np.asarray(grid, float))
    if len(lg) == 1:
        return {0: xp.ones(x.shape, dtype=xp.float64)}
    if xp is not np and _LOG_WEIGHTS_FUSED and x.dtype in (np.float32, np.float64) and x.size > 0:
        return _log_weights_gpu(x, lg, xp)
    lx = xp.clip(xp.log(x), float(lg[0]), float(lg[-1]))
    out = {}
    for k in range(len(lg) - 1):
        lo, hi = float(lg[k]), float(lg[k + 1])
        inside = (lx >= lo) & ((lx < hi) | ((k == len(lg) - 2) & (lx <= hi)))
        t = (lx - lo) / (hi - lo)
        for j, w in ((k, xp.where(inside, 1.0 - t, 0.0)), (k + 1, xp.where(inside, t, 0.0))):
            if bool(w.any()):
                out[j] = out[j] + w if j in out else w
    return out


def _scale_weights(rho, s, scales, xp, base=None):
    """Weights over the rho grid of the window derivative scale *s* is averaged over at each voxel:
    ``rho`` itself, or with ``scales.scale_window`` the window :attr:`AdaptiveScales.scale_window_rule`
    builds from ``rho`` and ``scale_window * s`` (the grid's ends clamp it).

    *base*, the weights of *rho* alone, is returned where the scale's own window is rho everywhere
    (so the common weights are computed once). A NaN rho stays NaN.
    """
    grid = scales.rho_grid
    lo = min(float(scales.scale_window) * float(s), max(grid))
    if lo <= 0.0 or (scales.scale_window_rule == "larger" and lo <= min(grid)):
        return _log_weights(rho, grid, xp) if base is None else base
    if scales.scale_window_rule == "larger":
        win = xp.maximum(rho, rho.dtype.type(lo))
    else:
        win = xp.sqrt(rho * rho + rho.dtype.type(lo * lo))
    return _log_weights(win, grid, xp)


_GW = {}

_GW_HEAD = """
    T r = rho;
    T win;
    if (rule == 1) win = sqrt(r * r + lo2);
    else if (rule == 2) win = (r > lo || r != r) ? r : lo;
    else win = r;
    T lx = log(win);
    T a = lg[0], b = lg[m];
    lx = lx < a ? a : (lx > b ? b : lx);
"""
_GW_LOOP = """
    for (int j = 0; j < m; ++j) {
        T lo_ = lg[j], hi = lg[j + 1];
        bool inside = (lx >= lo_) && ((lx < hi) || ((j == m - 1) && (lx <= hi)));
        if (inside) {
            T t = (lx - lo_) / dl[j];
            BODY
            break;
        }
    }
"""


class _GridWeights:
    """The weights over the rho grid of derivative scale *s*'s windows at each voxel (:func:`_scale_weights`),
    one grid point at a time: :attr:`used` lists the grid points with any weight, :meth:`times` gives
    ``(factor * w_k).astype(float32)``. On the GPU a kernel computes each from *rho* when asked, in *rho*'s
    dtype as :func:`_scale_weights` does (the same numbers), so no grid point's weights are held beyond their
    use; on the CPU the weights of :func:`_scale_weights` are kept."""

    def __init__(self, rho, s, scales, xp, base=None):
        self.xp, self.rho = xp, rho
        grid = scales.rho_grid
        self.lg = np.log(np.asarray(grid, float))
        if xp is np or len(grid) == 1 or not _LOG_WEIGHTS_FUSED or rho.dtype not in (np.float32, np.float64):
            self.wr = _scale_weights(rho, s, scales, xp, base)
            self.used = [k for k, w in self.wr.items() if bool(w.any())]
            return
        self.wr = None
        lo = min(float(scales.scale_window) * float(s), max(grid))
        if lo <= 0.0 or (scales.scale_window_rule == "larger" and lo <= min(grid)):
            self.rule = 0
        else:
            self.rule = 2 if scales.scale_window_rule == "larger" else 1
        dt = rho.dtype.type
        self.lo, self.lo2 = dt(lo), dt(lo * lo)
        m = len(grid) - 1
        self.args = (xp.asarray(self.lg.astype(rho.dtype)),
                     xp.asarray(np.asarray([float(self.lg[k + 1]) - float(self.lg[k]) for k in range(m)], rho.dtype)),
                     np.int32(m), np.int32(self.rule), self.lo, self.lo2)
        if "used" not in _GW:
            ins = "T rho, raw T lg, raw T dl, int32 m, int32 rule, T lo, T lo2"
            _GW["used"] = xp.ElementwiseKernel(
                ins, "raw int32 used",
                _GW_HEAD + _GW_LOOP.replace("BODY", "if ((T)1 - t != (T)0 && !used[j]) used[j] = 1; "
                                                    "if (t != (T)0 && !used[j + 1]) used[j + 1] = 1;"),
                "adaptivest_grid_used", options=("--fmad=false",))
            _GW["times"] = xp.ElementwiseKernel(
                ins + ", int32 want, T ss", "float32 out",
                "T w = (T)0;\n" + _GW_HEAD + _GW_LOOP.replace(
                    "BODY", "if (want == j) w = (T)1 - t; else if (want == j + 1) w = t;") + "out = (float)(ss * w);",
                "adaptivest_grid_times", options=("--fmad=false",))
        used = xp.zeros(m + 1, dtype=xp.int32)
        self.rho = xp.ascontiguousarray(rho)
        _GW["used"](self.rho, *self.args, used)
        u = used.get()
        self.used = [k for k in range(m + 1) if u[k]]

    def times(self, k, factor):
        if self.wr is not None:
            return (factor * self.wr[k]).astype(self.xp.float32)
        return _GW["times"](self.rho, *self.args, np.int32(k), self.rho.dtype.type(factor))


def scale_window_at(rho, sigma, scales: "AdaptiveScales"):
    """The window (voxels) a derivative scale equal to *sigma* is averaged over where the noise window
    is *rho*: ``sqrt(rho^2 + (scale_window * sigma)^2)`` or the larger of ``rho`` and ``scale_window *
    sigma`` (:attr:`AdaptiveScales.scale_window_rule`), at most ``rho_max``; *rho* when ``scale_window``
    is 0. Arrays or numbers; one number per voxel for what is otherwise a window per scale.

    Parameters
    ----------
    rho : float or array_like
        The noise test's window rho(x) (voxels).
    sigma : float or array_like
        The derivative scale (voxels).
    scales : AdaptiveScales
        The settings: ``scale_window``, ``scale_window_rule`` and ``rho_max``.

    Returns
    -------
    float or numpy.ndarray
        The window (voxels).
    """
    f = float(scales.scale_window)
    if f <= 0.0:
        return rho
    if scales.scale_window_rule == "larger":
        win = np.maximum(rho, f * sigma)
    else:
        win = np.sqrt(np.square(rho) + np.square(f * sigma))
    return np.minimum(win, float(scales.rho_max))


def smallest_eigvec(S, l3, xp):
    """The eigenvector of *l3* (the smallest eigenvalue) of ``S`` (6, ...): the largest cross product of
    the rows of ``S - l3 I``, normalised; float32."""
    a0, a1, a2 = (S[i] - l3 for i in range(3))
    zy, zx, yx = S[3], S[4], S[5]
    r0, r1, r2 = (a0, zy, zx), (zy, a1, yx), (zx, yx, a2)

    def cross(u, w):
        return (u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0])

    cs = [cross(r0, r1), cross(r0, r2), cross(r1, r2)]
    nn = xp.stack([c[0] ** 2 + c[1] ** 2 + c[2] ** 2 for c in cs])
    best = xp.argmax(nn, axis=0)
    out = [xp.where(best == 0, cs[0][i], xp.where(best == 1, cs[1][i], cs[2][i])) for i in range(3)]
    norm = xp.sqrt(out[0] ** 2 + out[1] ** 2 + out[2] ** 2) + 1e-30
    return [(o / norm).astype(xp.float32) for o in out]


# ---------------------------------------------------------------------------
# The per-voxel eigen steps fused into one GPU kernel each
# ---------------------------------------------------------------------------
# The same arithmetic as eigvals_sym3, perturbation_factor and smallest_eigvec, in the same order and
# precision, without contracting to FMA: one pass per voxel instead of ~40 kernels and their float64
# temporaries. Used on cupy arrays; numpy runs the functions above.

_FUSED_PREAMBLE = r"""
__device__ __forceinline__ void eig3(float s0, float s1, float s2, float s3, float s4, float s5,
                                     double& l1, double& l2, double& l3) {
    double a11 = s0, a22 = s1, a33 = s2, a12 = s3, a13 = s4, a23 = s5;
    double p1 = a12 * a12 + a13 * a13 + a23 * a23;
    double q = (a11 + a22 + a33) / 3.0;
    double b11 = a11 - q, b22 = a22 - q, b33 = a33 - q;
    double p2 = b11 * b11 + b22 * b22 + b33 * b33 + 2.0 * p1;
    double p = sqrt(p2 / 6.0);
    bool safe = p > 1e-300;
    double inv = safe ? 1.0 / (safe ? p : 1.0) : 0.0;
    double c11 = b11 * inv, c22 = b22 * inv, c33 = b33 * inv, c12 = a12 * inv, c13 = a13 * inv, c23 = a23 * inv;
    double det = c11 * (c22 * c33 - c23 * c23) - c12 * (c12 * c33 - c23 * c13) + c13 * (c12 * c23 - c22 * c13);
    double r = det / 2.0;
    r = r < -1.0 ? -1.0 : (r > 1.0 ? 1.0 : r);
    double phi = acos(r) / 3.0;
    l1 = q + 2.0 * p * cos(phi);
    l3 = q + 2.0 * p * cos(phi + %(third)r);
    l2 = 3.0 * q - l1 - l3;
}
__device__ __forceinline__ double nmax(double a, double b) {  // numpy's maximum: NaN propagates
    return (a > b || isnan(a)) ? a : b;
}
__device__ __forceinline__ double pfactor(double l1, double l2, double l3) {
    if (!(fabs(l1) > 0.0)) return __longlong_as_double(0x7ff0000000000000LL);  // +inf: zero tensor (or NaN): direction undefined
    double eps = 1e-12 * fabs(l1);
    double d1 = nmax(l1 - l3, eps), d2 = nmax(l2 - l3, eps);
    return (l1 + l3) / pow(d1, 2.0) + (l2 + l3) / pow(d2, 2.0);
}
__device__ __forceinline__ void evec3(float s0, float s1, float s2, float s3, float s4, float s5, float l3,
                                      float& o0, float& o1, float& o2) {
    float a0 = s0 - l3, a1 = s1 - l3, a2 = s2 - l3;
    // rows (a0, zy, zx), (zy, a1, yx), (zx, yx, a2); cross products 01, 02, 12
    float c[3][3] = {
        {s3 * s5 - s4 * a1, s4 * s3 - a0 * s5, a0 * a1 - s3 * s3},
        {s3 * a2 - s4 * s5, s4 * s4 - a0 * a2, a0 * s5 - s3 * s4},
        {a1 * a2 - s5 * s5, s5 * s4 - s3 * a2, s3 * s5 - a1 * s4}};
    int best = 0;
    float bn = powf(c[0][0], 2.0f) + powf(c[0][1], 2.0f) + powf(c[0][2], 2.0f);
    for (int j = 1; j < 3; ++j) {
        float n = powf(c[j][0], 2.0f) + powf(c[j][1], 2.0f) + powf(c[j][2], 2.0f);
        if (isnan(bn)) break;  // numpy's argmax: the first NaN wins
        if (n > bn || isnan(n)) { bn = n; best = j; }
    }
    float norm = sqrtf(powf(c[best][0], 2.0f) + powf(c[best][1], 2.0f) + powf(c[best][2], 2.0f)) + 1e-30f;
    o0 = c[best][0] / norm; o1 = c[best][1] / norm; o2 = c[best][2] / norm;
}
""" % {"third": 2.0 * math.pi / 3.0}

_S6 = "float32 s0, float32 s1, float32 s2, float32 s3, float32 s4, float32 s5"
_KERNELS = {}


def _kernel(name):
    """The fused cupy kernel *name* (compiled once)."""
    if name not in _KERNELS:
        import cupy

        body, params, outs = {
            # V = clip(K * S, 1e-8, V_RANDOM), V_RANDOM where not finite
            "variance": (
                "double l1, l2, l3; eig3(s0, s1, s2, s3, s4, s5, l1, l2, l3);"
                "double v = (double)kk * pfactor(l1, l2, l3);"
                "v = v < 1e-8 ? 1e-8 : (v > %(vr)r ? %(vr)r : v);"
                "out = isfinite(v) ? (float)v : (float)%(vr)r;" % {"vr": V_RANDOM},
                _S6 + ", T kk",
                "float32 out",
            ),
            # the smallest eigenvector and the perturbation factor
            "directions": (
                "double l1, l2, l3; eig3(s0, s1, s2, s3, s4, s5, l1, l2, l3);"
                "sf = (float)pfactor(l1, l2, l3);"
                "evec3(s0, s1, s2, s3, s4, s5, (float)l3, e0, e1, e2);",
                _S6,
                "float32 e0, float32 e1, float32 e2, float32 sf",
            ),
            # eigenvalues (descending) and the smallest eigenvalue's eigenvector; NaN direction where the
            # eigenvalues do not sum above 0 (a zero tensor: masked out or flat), as eigen() gives
            "eigen": (
                "double l1, l2, l3; eig3(s0, s1, s2, s3, s4, s5, l1, l2, l3);"
                "v0 = (float)l1; v1 = (float)l2; v2 = (float)l3;"
                "if (l1 + l2 + l3 > 0.0) { evec3(s0, s1, s2, s3, s4, s5, (float)l3, e0, e1, e2); }"
                "else { e0 = nanf(\"\"); e1 = nanf(\"\"); e2 = nanf(\"\"); }",
                _S6,
                "float32 v0, float32 v1, float32 v2, float32 e0, float32 e1, float32 e2",
            ),
            # theta^2 between the smallest eigenvector and (f0, f1, f2)
            "angle2": (
                "double l1, l2, l3; eig3(s0, s1, s2, s3, s4, s5, l1, l2, l3);"
                "float e0, e1, e2; evec3(s0, s1, s2, s3, s4, s5, (float)l3, e0, e1, e2);"
                "float dot = fabsf(f0 * e0 + f1 * e1 + f2 * e2);"
                "dot = dot < 0.0f ? 0.0f : (dot > 1.0f ? 1.0f : dot);"
                "th2 = powf(acosf(dot), 2.0f);",
                _S6 + ", float32 f0, float32 f1, float32 f2",
                "float32 th2",
            ),
        }[name]
        _KERNELS[name] = cupy.ElementwiseKernel(
            params, outs, body, f"adaptivest_{name}", preamble=_FUSED_PREAMBLE, options=("--fmad=false",)
        )
    return _KERNELS[name]


def _fused(xp) -> bool:
    return xp is not np


def eigen_gpu(S):
    """The tensor's eigen-analysis on the GPU, one fused kernel per voxel: ``values`` (3, ...) float32
    descending and ``direction`` (3, ...) float32, the smallest eigenvalue's eigenvector (NaN where the
    eigenvalues do not sum above 0), as cupy arrays.

    Closed form (the same arithmetic as the scale searches' kernels) rather than :func:`eigen`'s
    ``numpy.linalg.eigh``: the two agree to rounding except where two eigenvalues nearly coincide, where
    the direction is undefined anyway; the sign is arbitrary in both.

    Parameters
    ----------
    S : cupy.ndarray
        Tensors ``(6, ...)`` in the order of :data:`COMPONENTS`, float32.

    Returns
    -------
    dict
        ``values`` and ``direction``, cupy arrays ``(3, ...)``.
    """
    import cupy

    S = cupy.asarray(S, dtype=cupy.float32)
    out = _kernel("eigen")(S[0], S[1], S[2], S[3], S[4], S[5])
    return {"values": cupy.stack(out[:3]), "direction": cupy.stack(out[3:])}


_EW = {}


def _ew(name):
    """Small elementwise cupy kernels for the scale searches (compiled once, ``--fmad=false`` so every
    result is the bit pattern of the unfused numpy-style expression)."""
    if name not in _EW:
        import cupy

        spec = {
            # the normalised convolution's weight: 1 / c^2 where c > 1e-3 (cupy's ``c ** 2`` is powf), else 0;
            # divided by scale when *divide*
            "ndc_inv2": (
                "float32 c, float32 scale, bool divide",
                "float32 out",
                "if (c > 1e-3f) { out = 1.0f / powf(c, 2.0f); if (divide) out = out / scale; } else { out = 0.0f; }",
            ),
            # a normalised-convolution gradient, (dv c - cv dc) inv2, written over dv
            "ndc_form": (
                "float32 dc, float32 c, float32 cv, float32 inv2",
                "float32 dv",
                "float a = dv * c; float b = cv * dc; dv = (a - b) * inv2;",
            ),
            # v += w * vk, in place (v is the output)
            "axpy": ("float32 w, float32 vk", "float32 v", "v = v + w * vk;"),
            # lv = log(max(v, 1e-8)); first rho: lrho = hit ? lr0 : nan
            "rho_first": (
                "float32 v, float32 tgt, float64 lr0",
                "float32 lv, float64 lrho",
                'lv = logf(fmaxf(v, 1e-8f)); lrho = (lv <= tgt) ? lr0 : nan("");',
            ),
            # later rhos: lv, and lrho where a voxel first reaches the target (interpolated between rhos)
            "rho_next": (
                "float32 v, float32 prev, float32 tgt, float32 lo, float32 dl",
                "float32 lv, float64 lrho",
                "lv = logf(fmaxf(v, 1e-8f));"
                "if ((lv <= tgt) && isnan(lrho)) {"
                "  float f = (prev - tgt) / fmaxf(prev - lv, 1e-12f);"
                "  f = f < 0.0f ? 0.0f : (f > 1.0f ? 1.0f : f);"
                "  lrho = (double)(lo + f * dl); }",
            ),
            # E = s^2 (gz^2 + gy^2 + gx^2)
            "energy": (
                "float32 gz, float32 gy, float32 gx, float32 ss",
                "float32 E",
                "E = ss * (gz * gz + gy * gy + gx * gx);",
            ),
            # acc += float32(w * f), w float64, f float32 promoted
            "acc": (
                "float64 w, float32 f",
                "float32 acc",
                "acc = acc + (float)(w * (double)f);",
            ),
            # L = log(max(acc, 1e-30)); d = (L - prev) / du
            "slope": (
                "float32 acc, float32 prev, float32 du",
                "float32 L, float32 d",
                "L = logf(fmaxf(acc, 1e-30f)); d = (L - prev) / du;",
            ),
        }[name]
        _EW[name] = cupy.ElementwiseKernel(
            spec[0], spec[1], spec[2], f"adaptivest_{name}", options=("--fmad=false",)
        )
    return _EW[name]


# ---------------------------------------------------------------------------
# The per-tile passes
# ---------------------------------------------------------------------------


def _variance_from(S, kk, scales, gaussian_filter, xp, smooth=V_SMOOTH):
    """The smoothed predicted variance from the tensors *S* (6, ...); *kk* is ``K`` over the same voxels (or one number).

    The per-voxel eigen step runs in z-slabs of :data:`SLAB` planes (it needs no neighbours), so its
    float64 temporaries stay small; the filters run on the whole block.
    """
    per_voxel = getattr(kk, "ndim", 0) > 0
    if _fused(xp):
        V = _kernel("variance")(*S, kk if per_voxel else float(kk))
        del S
        return gaussian_filter(V, smooth, mode="nearest", truncate=scales.truncate)
    V = xp.empty(S.shape[1:], dtype=xp.float32)
    for z in range(0, V.shape[0], SLAB):
        sl = slice(z, z + SLAB)
        l1, l2, l3 = eigvals_sym3(S[:, sl], xp)
        s = perturbation_factor(l1, l2, l3, xp)
        fin = xp.isfinite(s)  # an undefined direction (S = inf) is a random one
        v = xp.clip((kk[sl] if per_voxel else kk) * xp.where(fin, s, 0.0), 1e-8, V_RANDOM)
        V[sl] = xp.where(fin & xp.isfinite(v), v, V_RANDOM)
        del l1, l2, l3, v, s, fin
    del S
    return gaussian_filter(V, smooth, mode="nearest", truncate=scales.truncate)


def _variance_at(grads, k_index, kk, scales, gaussian_filter, xp, support=None):
    """The smoothed predicted variance at the *k_index*-th grid rho, from gradients at one derivative scale.

    *kk* is ``K`` at each voxel (or one number).
    """
    t = scales.truncate
    S = _tensor(grads, scales.rho_grid[k_index], t, gaussian_filter, xp, xp.float32, support)
    return _variance_from(S, kk, scales, gaussian_filter, xp)


def _step(r, stride):
    """The lattice step the window *r* is evaluated on at the setting *stride* (1, 2 or 4): the steps of ``K``."""
    d = 1 if r < 2.8 else (2 if r < 8 else 4)
    return max(1, min(d, int(stride)))


def _lattice_up(a, shape, d, xp):
    """*a*, values at every *d*-th voxel (from 0), to *shape* by separable linear interpolation (edges clamped)."""
    a = xp.asarray(a, dtype=xp.float32)
    for ax, n in enumerate(shape):
        m = a.shape[ax]
        pos = np.arange(n) / float(d)
        i0 = np.minimum(np.floor(pos).astype(np.int64), m - 1)
        i1 = np.minimum(i0 + 1, m - 1)
        w = np.clip(pos - i0, 0.0, 1.0).astype(np.float32)
        wsh = [1, 1, 1]
        wsh[ax] = n
        w = xp.asarray(w.reshape(wsh))
        a = xp.take(a, xp.asarray(i0), axis=ax) * (1.0 - w) + xp.take(a, xp.asarray(i1), axis=ax) * w
    return a.astype(xp.float32, copy=False)


def _lattice_up_at(a, offset, n, d, xp):
    """*a* (values at every *d*-th voxel from the lattice's node 0) at the voxels ``offset + [0, n)`` (per axis,
    in voxels from node 0) by separable linear interpolation (edges clamped)."""
    a = xp.asarray(a, dtype=xp.float32)
    for ax in range(a.ndim):
        m = a.shape[ax]
        pos = (int(offset[ax]) + np.arange(int(n[ax]))) / float(d)
        i0 = np.clip(np.floor(pos).astype(np.int64), 0, m - 1)
        i1 = np.minimum(i0 + 1, m - 1)
        w = np.clip(pos - i0, 0.0, 1.0).astype(np.float32)
        wsh = [1] * a.ndim
        wsh[ax] = int(n[ax])
        w = xp.asarray(w.reshape(wsh))
        a = xp.take(a, xp.asarray(i0), axis=ax) * (1.0 - w) + xp.take(a, xp.asarray(i1), axis=ax) * w
    return a.astype(xp.float32, copy=False)


def _lattice_reach(r, d, truncate):
    """Voxels the lattice route at window *r*, step *d*, reads beyond a voxel: one cell of interpolation and
    of alignment, the lattice smoothing, and the pre-smoothing at d/2."""
    return 2 * d + _radius(math.sqrt(r * r - (d / 2.0) ** 2) / d, truncate) * d + _radius(d / 2.0, truncate)


def _lattice_products(grads, d, truncate, gaussian_filter, xp, support=None):
    """The 6 gradient products smoothed at d/2 and kept at every *d*-th voxel (shared by every window on that lattice)."""
    out = []
    for p, q in _PRODUCTS:
        prod = grads[p] * grads[q]
        if support is not None:
            prod = prod * support
        sm = gaussian_filter(prod, d / 2.0, mode="nearest", truncate=truncate)
        out.append(xp.ascontiguousarray(sm[::d, ::d, ::d]))
        del prod, sm
    return out


def _lattice_smooth(a, r, d, truncate, gaussian_filter):
    """*a* (pre-smoothed at d/2, on the *d* lattice) smoothed up to the window *r*."""
    return gaussian_filter(a, math.sqrt(r * r - (d / 2.0) ** 2) / d, mode="nearest", truncate=truncate)


def _lattice_tensor_at(pre, r, d, truncate, gaussian_filter, xp):
    """(6, ...) tensor at window *r* on the *d* lattice from :func:`_lattice_products`."""
    S = xp.empty((6,) + pre[0].shape, dtype=xp.float32)
    for i, a in enumerate(pre):
        S[i] = _lattice_smooth(a, r, d, truncate, gaussian_filter)
    return S


class _Windows:
    """(6, ...) tensors at rising windows on lattices, from pre-smoothed products (:func:`_lattice_smooth`);
    with *cascade* each from the last window made under the same key (a lattice, or a source and lattice), by
    a Gaussian of ``sqrt(r^2 - r_last^2) / d`` lattice steps (:attr:`AdaptiveScales.window_cascade`)."""

    def __init__(self, cascade, truncate, gaussian_filter, xp):
        self.on, self.t, self.gf, self.xp, self.last = bool(cascade), truncate, gaussian_filter, xp, {}

    def at(self, key, pre, r, d):
        xp, prev = self.xp, (self.last.get(key) if self.on else None)
        if prev is not None and prev[0] < r:
            r0, S0 = prev
            S = xp.empty_like(S0)
            sl = math.sqrt(r * r - r0 * r0) / d
            for i in range(S0.shape[0]):
                self.gf(S0[i], sl, mode="nearest", truncate=self.t, output=S[i])
        else:
            S = xp.stack([_lattice_smooth(a, r, d, self.t, self.gf) for a in pre])
        if self.on:
            self.last[key] = (r, S)
        return S


def _inset(a, m):
    """*a* without *m* voxels at every face (the whole of it when *m* is 0 or too large)."""
    m = int(m)
    if m <= 0 or any(n <= 2 * m for n in a.shape):
        return a
    return a[(slice(m, -m),) * a.ndim]


def _variance_at_rho(lvs, lr, lrho, focus, xp):
    """``exp`` of ``ln V`` (*lvs*: one array per grid rho searched, over the *focus* inset) interpolated
    linearly in ``log rho`` at *lrho*, as the search interpolates; float32, NaN outside the inset."""
    x = _inset(lrho, focus)
    if len(lvs) == 1:
        lv = lvs[0]
    else:
        x = xp.clip(x, float(lr[0]), float(lr[len(lvs) - 1]))
        lv = xp.zeros(x.shape, dtype=xp.float32)
        for k in range(len(lvs) - 1):
            lo, hi = float(lr[k]), float(lr[k + 1])
            inside = (x >= lo) & ((x < hi) | (k == len(lvs) - 2))
            f = ((x - lo) / (hi - lo)).astype(xp.float32)
            lv = xp.where(inside, lvs[k] + f * (lvs[k + 1] - lvs[k]), lv)
    m = int(focus)
    whole = m <= 0 or any(n <= 2 * m for n in lrho.shape)
    out = xp.full(lrho.shape, xp.nan, dtype=xp.float32)
    out[(slice(None) if whole else slice(m, -m),) * out.ndim] = xp.exp(lv)
    return out


def rho_map(
    block,
    scales: AdaptiveScales,
    gaussian_filter,
    xp,
    sigma=None,
    *,
    kmap,
    early_stop=True,
    focus=0,
    support=None,
    variance=None,
):
    """rho(x) (voxels): at :data:`SIGMA0` when *sigma* is None, else with each voxel's derivative scale
    ``sigma(x)`` (V blended between the grid sigmas).

    *kmap* ``(s, k)`` gives ``K`` at derivative scale ``s`` and the ``k``-th grid
    rho over *block* (an array, or a number for every voxel). V is computed one
    grid rho at a time and the search stops once every voxel of *block* inside
    *focus* voxels of its faces has reached the precision (*early_stop*): the
    later rhos cannot change a voxel that has, so there the result is the same
    either way. Outside that inset the result is not used. *support* limits the
    gradients and their averages to the supported voxels.

    *variance*, a dict, receives ``predicted_variance`` when given: the smoothed V (radians^2) at the
    returned rho, its log interpolated in ``log rho`` between the grid rhos as the search interpolates
    (NaN outside the *focus* inset). It is ``precision_deg^2`` where the search crossed it, before log rho
    is smoothed; larger where it never did (rho at the grid's top), smaller where the first rho reached it.
    """
    t = scales.truncate
    if sigma is None:
        sources = [(None, SIGMA0, _gradients(block, SIGMA0, t, gaussian_filter, xp, support))]
    else:
        grid = scales.sigma_grid
        ws = _log_weights(xp.clip(sigma, min(grid), max(grid)), grid, xp)
        # One source's gradients at a time (recomputed at each rho): many sigmas would not fit at once.
        sources = [(w.astype(xp.float32), grid[i], None) for i, w in ws.items()]
        del ws
    target = 2.0 * math.log(math.radians(scales.precision_deg))
    lr = np.log(np.asarray(scales.rho_grid, float))
    lrho, prev = None, None
    lvs = [] if variance is not None else None  # ln V at each grid rho searched, inside the focus inset
    pre = {}  # (source, step) -> that source's products on the lattice, shared by every window on it
    win = _Windows(scales.window_cascade, t, gaussian_filter, xp)
    fused = _fused(xp)
    for k in range(len(lr)):
        d = _step(scales.rho_grid[k], scales.stride)
        if d > 1:
            v = None
            for i, (w, s, grads) in enumerate(sources):
                if (i, d) not in pre:
                    g = grads if grads is not None else _gradients(block, s, t, gaussian_filter, xp, support)
                    pre[(i, d)] = _lattice_products(g, d, t, gaussian_filter, xp, support)
                    del g
                kk = kmap(s, k)
                kk = kk[::d, ::d, ::d] if getattr(kk, "ndim", 0) > 0 else kk
                S = win.at((i, d), pre[(i, d)], scales.rho_grid[k], d)
                vk = _variance_from(S, kk, scales, gaussian_filter, xp, V_SMOOTH / d)
                del S
                vk = vk if w is None else w[::d, ::d, ::d] * vk
                v = vk if v is None else v + vk
                del vk
            v = _lattice_up(v, block.shape, d, xp)
        elif sources[0][0] is None:
            _, s, grads = sources[0]
            v = _variance_at(grads, k, kmap(s, k), scales, gaussian_filter, xp, support)
        else:
            v = xp.zeros(block.shape, dtype=xp.float32)
            for w, s, _ in sources:
                grads = _gradients(block, s, t, gaussian_filter, xp, support)
                vk = _variance_at(grads, k, kmap(s, k), scales, gaussian_filter, xp, support)
                del grads
                if fused:
                    _ew("axpy")(w, vk, v)
                else:
                    v += w * vk
                del vk
        if fused:
            if lrho is None:
                lv, lrho = _ew("rho_first")(v, np.float32(target), np.float64(lr[0]))
            else:
                lv = xp.empty_like(v)
                _ew("rho_next")(
                    v,
                    prev,
                    np.float32(target),
                    np.float32(lr[k - 1]),
                    np.float32(float(lr[k] - lr[k - 1])),
                    lv,
                    lrho,
                )
            del v
        else:
            lv = xp.log(xp.maximum(v, 1e-8))
            del v
            hit = lv <= target
            if lrho is None:
                lrho = xp.where(hit, float(lr[0]), xp.nan)
            else:
                new = hit & xp.isnan(lrho)
                f = xp.clip((prev - target) / xp.maximum(prev - lv, 1e-12), 0.0, 1.0)
                lrho = xp.where(new, float(lr[k - 1]) + f * float(lr[k] - lr[k - 1]), lrho)
        prev = lv
        if lvs is not None:
            lvs.append(xp.ascontiguousarray(_inset(lv, focus)))
        if early_stop and not bool(xp.isnan(_inset(lrho, focus)).any()):
            break
    del sources, prev, pre, win
    lrho = xp.where(xp.isnan(lrho), float(lr[-1]), lrho)
    lrho = gaussian_filter(lrho, RHO_SMOOTH, mode="nearest", truncate=t)
    if lvs is not None:
        variance["predicted_variance"] = _variance_at_rho(lvs, lr, lrho, focus, xp)
        del lvs
    return xp.exp(lrho)


def _rho_map_cropped(block, scales: AdaptiveScales, gaussian_filter, xp, *, kmap, focus, support=None,
                     variance=None, early_stop=True):
    """:func:`rho_map` at :data:`SIGMA0` (*sigma* None), each step computed only where rho inside the *focus*
    inset reads it: log rho is smoothed there from its values within RHO_SMOOTH's radius, which come from V
    smoothed within V_SMOOTH's radius, from the tensors over the windows' reach. Inside the inset less
    RHO_SMOOTH's radius (the core the caller reads) rho is :func:`rho_map`'s, to rounding (K is interpolated
    over a smaller region); elsewhere NaN. *kmap* ``(s, k, sub)`` gives K over *sub* (slices of *block*).
    Lattice windows (``scales.stride``) are evaluated on the nodes :func:`rho_map` uses."""
    t = scales.truncate
    shape = tuple(int(n) for n in block.shape)
    focus = int(focus)
    F = tuple(slice(focus, n - focus) for n in shape)  # where log rho is needed (before its smoothing)
    rv = _grow(F, _radius(V_SMOOTH, t), shape)  # where V is needed before its smoothing (full resolution)
    steps = [_step(r, scales.stride) for r in scales.rho_grid]
    dmax = max(steps)
    reach = max(
        _radius(r, t) + _radius(V_SMOOTH, t) if d == 1 else _lattice_reach(r, d, t) + d * _radius(V_SMOOTH / d, t)
        for r, d in zip(scales.rho_grid, steps)
    )
    g = _grow(F, reach, shape)
    g = tuple(slice(a.start - a.start % dmax, a.stop) for a in g)  # lattice nodes where rho_map has them
    gc = _grow(g, _radius(SIGMA0, t), shape)
    grads = _gradients(block[gc], SIGMA0, t, gaussian_filter, xp, None if support is None else support[gc])
    grads = tuple(xp.ascontiguousarray(a[_within(g, gc)]) for a in grads)
    sup = None if support is None else xp.ascontiguousarray(support[g])
    gshape = tuple(a.stop - a.start for a in g)
    target = 2.0 * math.log(math.radians(scales.precision_deg))
    lr = np.log(np.asarray(scales.rho_grid, float))
    lrho, prev = None, None
    lvs = [] if variance is not None else None
    pre = {}
    win = _Windows(scales.window_cascade, t, gaussian_filter, xp)
    fused = _fused(xp)
    for k in range(len(lr)):
        d, r = steps[k], scales.rho_grid[k]
        if d > 1:
            if d not in pre:
                pre[d] = _lattice_products(grads, d, t, gaussian_filter, xp, sup)
            kk = kmap(SIGMA0, k, g)
            kk = kk[::d, ::d, ::d] if getattr(kk, "ndim", 0) > 0 else kk
            S = win.at(d, pre[d], r, d)
            v = _variance_from(S, kk, scales, gaussian_filter, xp, V_SMOOTH / d)
            del S, kk
            v = xp.ascontiguousarray(_lattice_up(v, gshape, d, xp)[_within(F, g)])
        else:
            need = _grow(rv, _radius(r, t), shape)
            S = _tensor(tuple(a[_within(need, g)] for a in grads), r, t, gaussian_filter, xp, xp.float32,
                        None if sup is None else sup[_within(need, g)])
            S = xp.ascontiguousarray(S[(slice(None), *_within(rv, need))])
            v = _variance_from(S, kmap(SIGMA0, k, rv), scales, gaussian_filter, xp)
            del S
            v = xp.ascontiguousarray(v[_within(F, rv)])
        if fused:
            if lrho is None:
                lv, lrho = _ew("rho_first")(v, np.float32(target), np.float64(lr[0]))
            else:
                lv = xp.empty_like(v)
                _ew("rho_next")(v, prev, np.float32(target), np.float32(lr[k - 1]),
                                np.float32(float(lr[k] - lr[k - 1])), lv, lrho)
            del v
        else:
            lv = xp.log(xp.maximum(v, 1e-8))
            del v
            hit = lv <= target
            if lrho is None:
                lrho = xp.where(hit, float(lr[0]), xp.nan)
            else:
                new = hit & xp.isnan(lrho)
                f = xp.clip((prev - target) / xp.maximum(prev - lv, 1e-12), 0.0, 1.0)
                lrho = xp.where(new, float(lr[k - 1]) + f * float(lr[k] - lr[k - 1]), lrho)
        prev = lv
        if lvs is not None:
            lvs.append(lv)
        if early_stop and not bool(xp.isnan(lrho).any()):
            break
    del grads, sup, pre, prev, win
    lrho = xp.where(xp.isnan(lrho), float(lr[-1]), lrho)
    lrho = gaussian_filter(lrho, RHO_SMOOTH, mode="nearest", truncate=t)
    full = xp.full(shape, xp.nan, dtype=lrho.dtype)
    full[F] = lrho
    if lvs is not None:
        variance["predicted_variance"] = _variance_at_rho(lvs, lr, full, focus, xp)
        del lvs
    return xp.exp(full)


def _windowed_energy(E, wr, scales: AdaptiveScales, gaussian_filter, xp, fused):
    """``E`` averaged over each voxel's window: Gaussians of the rho grid, mixed by the weights *wr*
    (from :func:`_log_weights`); windows of a lattice step above 1 summed on the lattice, interpolated once."""
    t = scales.truncate
    acc = xp.zeros(E.shape, dtype=xp.float32)
    lat, epre = {}, {}
    for k, w in wr.items():
        r = scales.rho_grid[k]
        d = _step(r, scales.stride)
        if d == 1:
            f = gaussian_filter(E, r, mode="nearest", truncate=t)
            if fused:
                _ew("acc")(w, f, acc)
            else:
                acc += (w * f).astype(xp.float32)
            del f
            continue
        if d not in epre:
            epre[d] = xp.ascontiguousarray(gaussian_filter(E, d / 2.0, mode="nearest", truncate=t)[::d, ::d, ::d])
        part = (w[::d, ::d, ::d] * _lattice_smooth(epre[d], r, d, t, gaussian_filter)).astype(xp.float32)
        lat[d] = part if d not in lat else lat[d] + part
    for d, part in lat.items():
        acc += _lattice_up(part, E.shape, d, xp)
    return acc


def sigma_integrated(
    block, rho, scales: AdaptiveScales, gaussian_filter, xp, *, early_stop=True, focus=0, support=None, crop=False
):
    """sigma(x) (voxels) for ``sigma_rule="integrate"``: the geometric mean of the grid scales s, each
    weighted by the Lindeberg response ``R(s)``, ``s^2 |grad L_s|^2`` averaged over a window of rho(x).

    The tensor itself is integrated over every grid sigma (:func:`tensor_from_scales`); this mean is the
    scale the second rho is measured at and the ``sigma`` map. Every scale is read, so *early_stop* and
    *focus* (kept for the call signature of :func:`sigma_map`) change nothing. With
    ``scales.scale_window`` each scale's energy is averaged over that scale's own window
    (:attr:`AdaptiveScales.scale_window_rule`).

    *crop*: sigma is computed only inside the *focus* inset (SIGMA0 outside it), each scale's gradients and
    energy only on the part of the block that inset reads (its windows, then its own radius): the same
    values there, for less work and memory. Needs ``stride`` 1 (else the whole block, as without it).
    """
    if crop and int(focus) > 0 and scales.stride == 1 and all(n > 2 * int(focus) for n in block.shape):
        return _sigma_integrated_cropped(block, rho, scales, gaussian_filter, xp, int(focus), support)
    t = scales.truncate
    grid = scales.sigma_grid
    wr0 = _log_weights(rho, scales.rho_grid, xp)
    fused = _fused(xp)
    num = den = None
    for s in grid:
        wr = _scale_weights(rho, s, scales, xp, wr0)  # this scale's own window (scale_window)
        gz, gy, gx = _gradients(block, s, t, gaussian_filter, xp, support)
        if fused:
            E = _ew("energy")(gz, gy, gx, np.float32(s * s))
        else:
            E = (s * s) * (gz * gz + gy * gy + gx * gx)
        if support is not None:
            E = E * support
        del gz, gy, gx
        acc = _windowed_energy(E, wr, scales, gaussian_filter, xp, fused).astype(xp.float64)
        del E
        if num is None:
            num, den = acc * math.log(s), acc
        else:
            num += acc * math.log(s)
            den += acc
        del acc
    lu = xp.where(den > 0, num / xp.where(den > 0, den, 1.0), math.log(SIGMA0))
    return xp.exp(xp.clip(lu, math.log(min(grid)), math.log(max(grid))))


def _sigma_integrated_cropped(block, rho, scales, gaussian_filter, xp, focus, support):
    """:func:`sigma_integrated` inside the *focus* inset only (see its *crop*)."""
    t = scales.truncate
    grid = scales.sigma_grid
    shape = tuple(int(n) for n in block.shape)
    inner = tuple(slice(focus, n - focus) for n in shape)
    rho_i = rho[inner]
    wr0 = _log_weights(rho_i, scales.rho_grid, xp)
    fused = _fused(xp)
    num = den = None
    for s in grid:
        wr = _scale_weights(rho_i, s, scales, xp, wr0)
        reach = max((_radius(scales.rho_grid[k], t) for k in wr), default=0)
        ecrop = _grow(inner, reach, shape)
        gcrop = _grow(ecrop, _radius(s, t), shape)
        sup = None if support is None else support[gcrop]
        gz, gy, gx = _gradients(block[gcrop], s, t, gaussian_filter, xp, sup)
        if fused:
            E = _ew("energy")(gz, gy, gx, np.float32(s * s))
        else:
            E = (s * s) * (gz * gz + gy * gy + gx * gx)
        if sup is not None:
            E = E * sup
        del gz, gy, gx
        E = E[_within(ecrop, gcrop)]
        acc = xp.zeros(rho_i.shape, dtype=xp.float32)
        for k, w in wr.items():
            r = scales.rho_grid[k]
            need = _grow(inner, _radius(r, t), shape)
            f = gaussian_filter(xp.ascontiguousarray(E[_within(need, ecrop)]), r, mode="nearest", truncate=t)
            f = xp.ascontiguousarray(f[_within(inner, need)])
            if fused:
                _ew("acc")(w, f, acc)
            else:
                acc += (w * f).astype(xp.float32)
            del f
        del E
        acc = acc.astype(xp.float64)
        if num is None:
            num, den = acc * math.log(s), acc
        else:
            num += acc * math.log(s)
            den += acc
        del acc
    lu = xp.where(den > 0, num / xp.where(den > 0, den, 1.0), math.log(SIGMA0))
    out = xp.full(shape, SIGMA0, dtype=xp.float64)
    out[inner] = xp.exp(xp.clip(lu, math.log(min(grid)), math.log(max(grid))))
    return out


def _sigma_step(block, rho, scales: AdaptiveScales, gaussian_filter, xp, crop=False, **kw):
    """The sigma step of the chain under the settings' rule. *crop* (integrate rule only): sigma is
    computed only inside the *focus* inset, each scale on the crop of the block that inset reads."""
    if scales.sigma_rule == "integrate":
        return sigma_integrated(block, rho, scales, gaussian_filter, xp, crop=crop, **kw)
    return sigma_map(block, rho, scales, gaussian_filter, xp, **kw)


def sigma_map(
    block, rho, scales: AdaptiveScales, gaussian_filter, xp, *, early_stop=True, focus=0, support=None
):
    """sigma(x) (voxels): where the Lindeberg response, averaged over a window of rho(x), first stops rising.

    ``R(s)`` is ``s^2 |grad L_s|^2`` averaged over the window; ``D`` its slope
    ``d log R / d log s`` between neighbouring grid scales (at their log midpoint).
    sigma is the first of: a peak of ``R`` (``D`` crosses zero; the crossing
    interpolated linearly), or a shoulder (``D`` has a local minimum that is still
    positive; a parabola through the three slopes). Where there is neither, the
    midpoint of the flattest slope. A peak is where a first-peak search finds it; a
    shoulder is a peak that a rising background (a strong edge in a small window)
    has tilted upwards, so sigma moves continuously from one to the other.

    Scales are taken in increasing order and the search stops once every voxel
    of *block* inside *focus* voxels of its faces has a peak or a shoulder
    (*early_stop*): each is read from the slopes up to it, so there the result
    is the same either way. Outside that inset it is not used.
    *support* limits the gradients and the windowed energies to the supported voxels.
    """
    t = scales.truncate
    grid = scales.sigma_grid
    if len(grid) < 2:
        return xp.full(rho.shape, grid[0], dtype=xp.float64)
    u = np.log(np.asarray(grid, float))
    mid = (u[:-1] + u[1:]) / 2
    wr = _log_weights(rho, scales.rho_grid, xp)
    D = []  # the last three slopes
    fused = _fused(xp)
    out = done = best = best_u = prev = None
    for n, s in enumerate(grid):
        gz, gy, gx = _gradients(block, s, t, gaussian_filter, xp, support)
        if fused:
            E = _ew("energy")(gz, gy, gx, np.float32(s * s))
        else:
            E = (s * s) * (gz * gz + gy * gy + gx * gx)
        if support is not None:
            E = E * support
        del gz, gy, gx
        acc = _windowed_energy(E, wr, scales, gaussian_filter, xp, fused)
        del E
        if fused and prev is not None:
            L, d = _ew("slope")(acc, prev, np.float32(u[n] - u[n - 1]))
        else:
            L = xp.log(xp.maximum(acc, xp.float32(1e-30)))
        del acc
        if prev is None:
            prev = L
            continue
        if not fused:
            d = ((L - prev) / (u[n] - u[n - 1])).astype(xp.float32)
        prev = L
        j = n - 1  # the midpoint index of d
        if out is None:
            out = xp.zeros(d.shape, dtype=xp.float64)
            done = xp.zeros(d.shape, dtype=bool)
            best, best_u = xp.abs(d), xp.full(d.shape, mid[0], dtype=xp.float64)
        else:
            flatter = xp.abs(d) < best
            best = xp.where(flatter, xp.abs(d), best)
            best_u = xp.where(flatter, mid[j], best_u)
        D = (D + [d])[-3:]
        if len(D) >= 2:
            # A peak of R between midpoints j-1 and j.
            a, b = D[-2], D[-1]
            peak = (a > 0) & (b <= 0) & ~done
            f = a.astype(xp.float64) / xp.where(peak, a - b, 1.0)
            out = xp.where(peak, mid[j - 1] + f * (mid[j] - mid[j - 1]), out)
            done |= peak
            del f, peak
        if len(D) == 3:
            # A shoulder: a positive local minimum of D at midpoint j-1.
            y0, y1, y2 = (x.astype(xp.float64) for x in D)
            sh = (y1 > 0) & (y1 < y0) & (y1 <= y2) & ~done
            den = y0 - 2.0 * y1 + y2
            off = xp.clip(0.5 * (y0 - y2) / xp.where(den > 0, den, 1.0), -0.5, 0.5)
            out = xp.where(sh, mid[j - 1] + off * (mid[j] - mid[j - 1]), out)
            done |= sh
            del y0, y1, y2, sh, den, off
        if early_stop and n + 1 < len(grid) and bool(_inset(done, focus).all()):
            break
    del D, prev
    out = xp.where(done, out, best_u)
    return xp.exp(xp.clip(out, u[0], u[-1]))


def scale_maps(
    block,
    scales: AdaptiveScales,
    gaussian_filter,
    xp,
    *,
    kmap,
    iterations: int = 1,
    trace=None,
    support=None,
):
    """``(sigma(x), rho(x))``: rho at SIGMA0, sigma over it, then *iterations* x (rho at sigma(x)[, sigma again]).

    Production runs one iteration and keeps the first pass's sigma. *trace*
    (a list) receives ``(sigma, rho)`` after every pass, recomputing sigma over
    each new rho, for studying convergence. *kmap* is as for :func:`rho_map`.
    """
    # What the core needs: rho and sigma of the first pass within the smoothings of it, the
    # second rho within its own smoothing. The early stops look only there.
    t = scales.truncate
    smooth = _radius(V_SMOOTH, t) + _radius(RHO_SMOOTH, t)
    halo = chain_halo(scales.rho_max, t)
    f1 = max(0, halo - smooth) if trace is None else 0
    f2 = max(0, halo - _radius(RHO_SMOOTH, t)) if trace is None else 0
    kw = dict(support=support, kmap=kmap)
    rho = rho_map(block, scales, gaussian_filter, xp, focus=f1, **kw)
    sig = _sigma_step(block, rho, scales, gaussian_filter, xp, focus=f1, support=support)
    if trace is not None:
        trace.append((sig, rho))
    for it in range(int(iterations)):
        rho = rho_map(
            block, scales, gaussian_filter, xp, sigma=sig, focus=f2 if it + 1 == iterations else f1, **kw
        )
        if trace is not None or it + 1 < iterations:
            sig_next = _sigma_step(block, rho, scales, gaussian_filter, xp, focus=f1, support=support)
            if trace is not None:
                trace.append((sig_next, rho))
            if it + 1 < iterations:
                sig = sig_next
    return sig, rho


def tile_scales(
    tile, scales: AdaptiveScales, gaussian_filter, xp, *, margin: int = 0, support=None, origin=None, crop=False,
    variance=None, sigma: bool = True, white=None,
):
    """The noise and the scale maps of a padded tile.

    *origin* is the position in the volume of the tile's first voxel (its
    margin included); given, the noise layer is drawn by position in the
    volume, so tiles that overlap add the same noise to the same voxels.

    Returns ``(block, support, margin, sigma, rho, noise)``: *tile* without the
    noise window's pooling reach (up to *margin*), its support, the margin left,
    and over that block sigma(x), rho(x) and the noise's share of the gradient
    power at :data:`SIGMA0`. The noise and ``K`` are measured over the whole tile.
    *variance*, a dict, receives the last rho search's ``predicted_variance`` over the block
    (:func:`rho_map`). *sigma* False (one pass only) skips the sigma step and returns None for sigma:
    :func:`adaptive_tensor_block` reads sigma off the integrated tensor's sums instead. *white*: the noise
    layer's white noise drawn ahead (:func:`~adaptivest.local_noise.white_noise` at *origin* over
    :func:`~adaptivest.local_noise.padded_shape`), e.g. by a reader thread; None draws it here.
    """
    from .local_noise import KMaps, LocalNoise, pool_reach

    tile = xp.asarray(tile, dtype=xp.float32)
    # the noise one band at a time (no band's map kept); its share map is made once K is measured
    ln = LocalNoise(tile, scales.rho_max, scales.noise_window, gaussian_filter, xp, origin=origin,
                    draw=scales.noise_draw, white=white, keep_totals=False, bands=scales.noise_bands, stream=True,
                    terms=scales.noise_layer_terms)
    noisy = tile + ln.layer()
    P = min(int(margin), pool_reach(scales.noise_window))
    if any(n <= 2 * P for n in tile.shape):
        P = 0
    region = tuple(slice(P, n - P) for n in tile.shape)
    # What the core reads of K: the first rho within both smoothings of the second pass's sigma
    # (sigma at a voxel reads rho there), each within the smoothings of V and log rho.
    t = scales.truncate
    smooth = _radius(V_SMOOTH, t) + _radius(RHO_SMOOTH, t)
    m = int(margin) - P
    # One pass: the core reads K within one set of smoothings; two: within both passes' smoothings.
    layers = 1 if scales.passes == 1 else 2
    kreach = max(0, m - layers * smooth)
    near = (
        tuple(slice(P + kreach, n - P - kreach) for n in tile.shape) if m > layers * smooth else region
    )
    km = KMaps(tile, noisy, support, scales, gaussian_filter, xp, region=near)
    del noisy
    _free(xp)
    block = tile[region]
    sup = None if support is None else support[region]
    cache = {}

    def kmap(s, k, sub=None):
        """K at scale s, grid rho k over the block (*sub*: slices of the block)."""
        key = (s, k, None if sub is None else tuple((a.start, a.stop) for a in sub))
        if key not in cache:
            if (s, k) != next(iter(cache), (None, None, None))[:2]:
                cache.clear()  # one (s, k) at a time: rho_map asks in order
            reg = region if sub is None else tuple(
                slice(r.start + a.start, r.start + a.stop) for r, a in zip(region, sub))
            cache[key] = km.at(s, k, reg)
        return cache[key]

    # The passes of scale_maps, with K measured for the second pass's sigmas before it, so the tile and
    # its noisy copy are released while it runs. The second pass's rho is read only at the core, so only
    # the sigmas within its smoothings of the core are needed; elsewhere sigma is clamped to their range.
    if scales.passes == 1:
        # rho and sigma are read at the core only: rho's early stop looks within log rho's smoothing of it.
        km.prepare([SIGMA0])
        _free(xp)
        share = _region_copy(ln.share(), region, xp)
        del ln
        focus = max(0, m - _radius(RHO_SMOOTH, t))
        if not sigma and _RHO_CROPPED and focus > 0 and all(n > 2 * focus for n in block.shape):
            # sigma comes from the blend, which reads rho at the core only: search where the core reads
            rho = _rho_map_cropped(block, scales, gaussian_filter, xp, kmap=kmap, focus=focus, support=sup,
                                   variance=variance)
            return block, sup, m, None, rho, share
        rho = rho_map(
            block, scales, gaussian_filter, xp, kmap=kmap, focus=focus, support=sup, variance=variance,
        )
        if not sigma:
            # The integrated tensor reads its own sigma off the windowed responses it sums (the same
            # numbers as sigma_integrated, to rounding): the caller takes sigma from the blend.
            return block, sup, m, None, rho, share
        sig = _sigma_step(block, rho, scales, gaussian_filter, xp, focus=max(0, m), support=sup, crop=crop)
        return block, sup, m, sig, rho, share
    halo = chain_halo(scales.rho_max, t)
    f1, f2 = max(0, halo - smooth), max(0, halo - _radius(RHO_SMOOTH, t))
    km.prepare([SIGMA0], release=False)
    km.park(True)
    _free(xp)
    share = _region_copy(ln.share(), region, xp)
    del ln
    rho = rho_map(block, scales, gaussian_filter, xp, kmap=kmap, focus=f1, support=sup)
    sig = _sigma_step(block, rho, scales, gaussian_filter, xp, focus=f1, support=sup)
    grid = scales.sigma_grid
    used = _inset(sig, max(0, m - smooth)) if m > smooth else sig
    lo_s, hi_s = (
        float(xp.clip(used.min(), min(grid), max(grid))),
        float(xp.clip(used.max(), min(grid), max(grid))),
    )
    del used
    i_lo = max(0, int(np.searchsorted(grid, lo_s, side="right")) - 1)
    i_hi = min(len(grid) - 1, int(np.searchsorted(grid, hi_s, side="left")))
    sig2 = xp.clip(sig, grid[i_lo], grid[i_hi])
    need = [grid[i] for i in _log_weights(sig2, grid, xp)]
    _free(xp)
    km.prepare(need)
    _free(xp)
    rho = rho_map(block, scales, gaussian_filter, xp, sigma=sig2, kmap=kmap, focus=f2, support=sup, variance=variance)
    del sig2
    return block, sup, int(margin) - P, sig, rho, share


def _region_copy(a, region, xp):
    """*a* over *region* (slices), its own array (the rest released)."""
    if all(r.start == 0 and r.stop == n for r, n in zip(region, a.shape)):
        return a
    return xp.ascontiguousarray(a[region])


def _grow(inner, pad, shape):
    """*inner* (slices) grown by *pad* voxels on every side, clipped to *shape*."""
    return tuple(slice(max(0, s.start - pad), min(n, s.stop + pad)) for s, n in zip(inner, shape))


def _within(inner, outer):
    """*inner* in the coordinates of *outer* (both slices of the same array)."""
    return tuple(slice(i.start - o.start, i.stop - o.start) for i, o in zip(inner, outer))


def _at_least_f32(a, xp):
    return a.astype(xp.float32) if a.dtype.itemsize < 4 else a


def blend_halo(scales: AdaptiveScales) -> int:
    """Voxels of context :func:`tensor_from_scales` reads: the largest grid sigma's gradients over the
    largest grid rho's window (the scale search is not redone, so far less than :meth:`AdaptiveScales.halo`).

    Parameters
    ----------
    scales : AdaptiveScales
        The settings.

    Returns
    -------
    int
        The margin (voxels) :func:`tensor_from_scales` needs on every side: 82 at the defaults.
    """
    t = scales.truncate
    return _radius(max(scales.sigma_grid), t) + _radius(max(scales.rho_grid), t)


def _grad_step(s, gradient_stride):
    """The lattice step derivative scale *s* is differentiated on at the setting *gradient_stride* (1, 2 or 4):
    the largest power of two d, at most *gradient_stride*, with s at least 2 d."""
    d = 1
    while 2 * d <= int(gradient_stride) and s >= 2.0 * (2 * d) - 1e-9:
        d *= 2
    return d


def _smooth_decimate(a, d, truncate, xp, start=(0, 0, 0)):
    """*a* smoothed with a Gaussian of d/2 voxels (edges as ``mode="nearest"``) at every *d*-th voxel from
    *start*: smoothed along one axis and kept there before the next axis is smoothed, which gives the same
    values as smoothing the whole array first, for a fraction of the work."""
    if d == 1:
        return a
    if xp is np:
        from scipy.ndimage import gaussian_filter1d
    else:
        from cupyx.scipy.ndimage import gaussian_filter1d
    for ax in range(a.ndim):
        a = gaussian_filter1d(a, d / 2.0, axis=ax, mode="nearest", truncate=truncate)
        sl = [slice(None)] * a.ndim
        sl[ax] = slice(int(start[ax]), None, d)
        a = xp.ascontiguousarray(a[tuple(sl)])
    return a


def _lattice_gradients(mv, m, s, d, truncate, gaussian_filter, xp):
    """``(gz, gy, gx)`` per voxel at derivative scale *s*, on the lattice of step *d*, from *mv* (the image
    times the support; the image when *m* is None) and *m* (the support), both smoothed at d/2 and kept at
    every d-th voxel: :func:`_gradients` with the remaining ``sqrt(s^2 - (d/2)^2) / d`` lattice steps."""
    sl = math.sqrt(s * s - (d / 2.0) ** 2) / d
    if m is None:
        return tuple((a / d).astype(xp.float32) for a in _derivatives(mv, sl, truncate, gaussian_filter, False))
    return _ndc_gradients(mv, m, sl, truncate, gaussian_filter, xp, scale=float(d))


class _BlendLevel:
    """The integrated tensor's sums on the lattice of step *d* (nodes at volume positions that are multiples
    of d, covering *inner* and one node beyond it), weighted with rho at the nodes and interpolated linearly
    to the voxels once at the end: one interpolation per lattice instead of one per (scale, window)."""

    def __init__(self, inner, org, d, rho, scales, xp, want_sigma):
        self.d, self.inner, self.xp = d, inner, xp
        self.a0 = tuple(i.start - ((o + i.start) % d) for i, o in zip(inner, org))
        self.n = tuple((i.stop - 1 - a) // d + 2 for i, a in zip(inner, self.a0))
        r = rho
        for ax, (a, n, i) in enumerate(zip(self.a0, self.n, inner)):
            ix = np.clip(a + d * np.arange(n) - i.start, 0, (i.stop - i.start) - 1)
            r = xp.take(r, xp.asarray(ix), axis=ax)
        self.rho = r
        self.wr0 = _log_weights(r, scales.rho_grid, xp) if xp is np else None
        self.acc = xp.zeros((6,) + self.n, dtype=xp.float32)
        self.tot = xp.zeros(self.n, dtype=xp.float32)
        self.R = xp.zeros(self.n, dtype=xp.float32) if want_sigma else None
        self.num = xp.zeros(self.n, dtype=xp.float64) if want_sigma else None
        self.den = xp.zeros(self.n, dtype=xp.float64) if want_sigma else None
        self._w = (None, None)

    def weights(self, s, scales):
        if self._w[0] != s:
            self._w = (s, _GridWeights(self.rho, s, scales, self.xp, self.wr0))
        return self._w[1]

    def add(self, S, start, s, k, scales):
        """Adds window *k*'s tensors of scale *s*, ``S`` (6, ...) on this lattice from the block position
        *start* (a node), over this level's nodes."""
        d = self.d
        off = tuple((a - b) // d for a, b in zip(self.a0, start))
        S = S[(slice(None),) + tuple(slice(o, o + n) for o, n in zip(off, self.n))]
        w = self.weights(s, scales).times(k, s * s)
        self.acc += w[None] * S
        tr = w * (S[0] + S[1] + S[2])
        self.tot += tr
        if self.R is not None:
            self.R += tr

    def end_scale(self, s):
        if self.R is not None:
            R = self.R.astype(self.xp.float64)
            self.num += R * math.log(s)
            self.den += R
            self.R[...] = 0.0

    def finish(self, acc, tot, num, den):
        xp, d = self.xp, self.d
        off = tuple(i.start - a for i, a in zip(self.inner, self.a0))
        core = tuple(i.stop - i.start for i in self.inner)
        for i in range(6):
            acc[i] += _lattice_up_at(self.acc[i], off, core, d, xp)
        tot += _lattice_up_at(self.tot, off, core, d, xp)
        if num is not None:
            num += _lattice_up_at(self.num, off, core, d, xp).astype(xp.float64)
            den += _lattice_up_at(self.den, off, core, d, xp).astype(xp.float64)


def _align_down(a, o, d):
    """The largest block position at or below *a* whose volume position (*o* + it) is a multiple of *d*."""
    return a - ((o + a) % d)


def _pyramid_scale(block, support, s, ds, pairs, scales, gaussian_filter, xp, inner, shape, org, lev):
    """Scale *s*'s windows (*pairs* of grid rho index and weight) on the lattice of step *ds*, added to *lev*:
    the image and the support smoothed at ds/2 and kept at every ds-th voxel, differentiated there at
    ``sqrt(s^2 - (ds/2)^2) / ds`` steps; the products smoothed at half a step (the lattice route's
    pre-smoothing, which the support has had already) and times the support, then windowed as
    :func:`_lattice_smooth` does. False (nothing added) when the lattice would read beyond the block."""
    t = scales.truncate
    rw = max(_radius(math.sqrt(scales.rho_grid[k] ** 2 - (ds / 2.0) ** 2) / ds, t) for k, _ in pairs)
    rg = _radius(math.sqrt(s * s - (ds / 2.0) ** 2) / ds, t)
    rp = _radius(ds / 2.0, t)
    # lattice nodes the windows are evaluated on (the level's nodes plus the windows' reach), those the
    # gradients are needed on (plus the derivative's reach), and the voxels the smoothing reads
    lo = [_align_down(i.start - ds * (rw + 1), o, ds) for i, o in zip(inner, org)]
    nl = [(i.stop - 1 + ds * (rw + 2) - a) // ds + 1 for i, a in zip(inner, lo)]
    go = [a - ds * rg for a in lo]
    ng = [n + 2 * rg for n in nl]
    p0 = [a - rp for a in go]
    p1 = [a + ds * (n - 1) + rp + 1 for a, n in zip(go, ng)]
    if any(a < 0 for a in p0) or any(b > n for b, n in zip(p1, shape)):
        return False
    preg = tuple(slice(a, b) for a, b in zip(p0, p1))
    v = xp.asarray(block[preg], dtype=xp.float32)
    start = (rp, rp, rp)
    if support is None:
        mv, m = _smooth_decimate(v, ds, t, xp, start), None
    else:
        sp = xp.asarray(support[preg], dtype=xp.float32)
        mv = _smooth_decimate(sp * v, ds, t, xp, start)
        m = _smooth_decimate(sp, ds, t, xp, start)
        del sp
    del v
    mv = mv[tuple(slice(0, n) for n in ng)]
    m = None if m is None else m[tuple(slice(0, n) for n in ng)]
    g = _lattice_gradients(mv, m, s, ds, t, gaussian_filter, xp)
    del mv
    lat = tuple(slice(rg, rg + n) for n in nl)
    g = tuple(xp.ascontiguousarray(a[lat]) for a in g)
    m = None if m is None else xp.ascontiguousarray(m[lat])
    pre = []
    for p, q in _PRODUCTS:
        prod = gaussian_filter(g[p] * g[q], 0.5, mode="nearest", truncate=t)
        pre.append(prod if m is None else prod * m)
        del prod
    del g, m
    win = _Windows(scales.window_cascade, t, gaussian_filter, xp)
    for k, _ in pairs:
        S = win.at(ds, pre, scales.rho_grid[k], ds)
        lev.add(S, lo, s, k, scales)
        del S
    del win
    lev.end_scale(s)
    return True


def _integrated_blend(block, sigma, rho, scales, gaussian_filter, tensor_dtype, xp, inner, shape, support, origin=None,
                      sigma_out=None, core_only=False):
    """``sigma_rule="integrate"``: ``sum_s s^2 S(s, rho(x)) / sum_s s^2 tr S(s, rho(x))`` over every grid
    sigma, each ``S`` blended between the neighbouring grid rho. A scale's share of the result is its share
    of the windowed Lindeberg response ``R(s) = s^2 tr S(s, rho)``, and its direction enters trace-
    normalised. *sigma* is not used except that a NaN there, as in rho, gives a zero tensor (None: rho
    alone). With ``scales.scale_window`` scale ``s`` has its own window (:attr:`AdaptiveScales.scale_window_rule`).
    With ``scales.blend_stride`` above 1, a window whose lattice route fits in the block's margin is
    computed on its lattice (aligned to the volume by *origin*, the block's first voxel there); with
    ``scales.gradient_stride`` above 1, so is a large derivative scale (:func:`_pyramid_scale`). Lattice
    results are summed on their lattice and interpolated to the voxels once per lattice.

    *sigma_out*, a dict, receives ``sigma`` over *inner*: the R-weighted geometric mean of the grid sigmas,
    ``exp(sum_s R(s) log s / sum_s R(s))``, clipped to the grid (SIGMA0 where no scale responds): the
    windowed responses :func:`sigma_integrated` computes, read off the sums made here."""
    t = scales.truncate
    org = (0,) * len(shape) if origin is None else tuple(int(o) for o in origin)
    room = min(min(i.start, n - i.stop) for i, n in zip(inner, shape))
    rho = _at_least_f32(xp.asarray(rho), xp)
    ok = xp.isfinite(rho)
    if sigma is not None:
        ok = ok & xp.isfinite(_at_least_f32(xp.asarray(sigma), xp))
    rho = xp.where(ok, rho, xp.nan)
    wr0 = _log_weights(rho, scales.rho_grid, xp) if xp is np else None
    core = tuple(s.stop - s.start for s in inner)
    acc = xp.zeros((6,) + core, dtype=xp.float32)
    tot = xp.zeros(core, dtype=xp.float32)
    want = sigma_out is not None
    num = xp.zeros(core, dtype=xp.float64) if want else None
    den = xp.zeros(core, dtype=xp.float64) if want else None
    levels = {}

    def level(d):
        if d not in levels:
            levels[d] = _BlendLevel(inner, org, d, rho, scales, xp, want)
        return levels[d]

    if bool(ok.any()):
        for s in scales.sigma_grid:
            # This scale's own window: rho(x), or with scale_window the window scale_window_rule builds.
            gw = _GridWeights(rho, s, scales, xp, wr0)
            pairs = [(k, None) for k in gw.used]
            if not pairs:
                continue
            ds = _grad_step(s, scales.gradient_stride)
            while ds > 1 and min(scales.rho_grid[k] for k, _ in pairs) < ds:
                ds //= 2  # every window at least the step: the lattice's pre-smoothing stays inside it
            if ds > 1 and _pyramid_scale(block, support, s, ds, pairs, scales, gaussian_filter, xp, inner, shape,
                                         org, level(ds)):
                continue
            step = {}
            for k, _ in pairs:
                d = _step(scales.rho_grid[k], scales.blend_stride)
                if d > 1 and _lattice_reach(scales.rho_grid[k], d, t) + _radius(s, t) > room:
                    d = 1  # the lattice route would read beyond the block: full resolution
                step[k] = d
            reach = max(
                _radius(scales.rho_grid[k], t) if step[k] == 1 else _lattice_reach(scales.rho_grid[k], step[k], t)
                for k, _ in pairs
            )
            crop = _grow(_grow(inner, reach, shape), _radius(s, t), shape)
            sup = None if support is None else support[crop]
            grads = _gradients(block[crop], s, t, gaussian_filter, xp, sup)
            lat = {}
            win = _Windows(scales.window_cascade, t, gaussian_filter, xp)
            R = xp.zeros(core, dtype=xp.float32) if want else None
            for k, _ in pairs:
                d = step[k]
                if d > 1:
                    r = scales.rho_grid[k]
                    if d not in lat:
                        # The lattice: nodes on volume positions that are multiples of d, covering inner
                        # with every window of this step on it; the products pre-smoothed around it.
                        far = max(_lattice_reach(scales.rho_grid[j], d, t) for j, e in step.items() if e == d)
                        far -= _radius(d / 2.0, t)
                        lreg = _grow(inner, far - d, shape)
                        lreg = tuple(
                            slice(max(0, a.start - ((o + a.start) % d)), a.stop) for a, o in zip(lreg, org)
                        )
                        preg = _grow(lreg, _radius(d / 2.0, t), shape)
                        g = tuple(xp.ascontiguousarray(gr[_within(preg, crop)]) for gr in grads)
                        sp = None if support is None else support[preg]
                        st = tuple(a.start - b.start for a, b in zip(lreg, preg))
                        pre = []
                        for pp, qq in _PRODUCTS:
                            prod = g[pp] * g[qq]
                            if sp is not None:
                                prod = prod * sp
                            sm = _smooth_decimate(prod, d, t, xp, st)
                            n = tuple(-(-(a.stop - a.start) // d) for a in lreg)
                            pre.append(xp.ascontiguousarray(sm[tuple(slice(0, m) for m in n)]))
                            del sm, prod
                        del g, sp
                        lat[d] = (pre, tuple(a.start for a in lreg))
                    pre, lstart = lat[d]
                    S = win.at(d, pre, r, d)
                    level(d).add(S, lstart, s, k, scales)
                    del S
                    continue
                need = _grow(inner, _radius(scales.rho_grid[k], t), shape)
                S = _tensor(
                    tuple(gr[_within(need, crop)] for gr in grads),
                    scales.rho_grid[k],
                    t,
                    gaussian_filter,
                    xp,
                    xp.float32,
                    None if support is None else support[need],
                )[(slice(None), *_within(inner, need))]
                w = gw.times(k, s * s)
                acc += w[None] * S
                tr = w * (S[0] + S[1] + S[2])
                tot += tr
                if want:
                    R += tr
                del S, w, tr
            del grads, lat, win
            if want:
                R = R.astype(xp.float64)
                num += R * math.log(s)
                den += R
                del R
            for lv in levels.values():
                lv.end_scale(s)
    for lv in levels.values():
        lv.finish(acc, tot, num, den)
    levels.clear()
    acc *= (xp.where(tot > 0, 1.0 / xp.where(tot > 0, tot, 1.0), 0.0)).astype(xp.float32)[None]
    if want:
        grid = scales.sigma_grid
        lu = xp.where(den > 0, num / xp.where(den > 0, den, 1.0), math.log(SIGMA0))
        sig = xp.exp(xp.clip(lu, math.log(min(grid)), math.log(max(grid))))
        sigma_out["sigma"] = xp.where(ok, sig, xp.nan)
        del num, den, lu, sig
    if core_only:
        return acc.astype(tensor_dtype, copy=False)
    out = xp.zeros((6,) + shape, dtype=tensor_dtype)
    out[(slice(None), *inner)] = acc
    return out


def tensor_from_scales(
    block,
    sigma,
    rho,
    scales: AdaptiveScales,
    *,
    gaussian_filter,
    tensor_dtype,
    xp=None,
    margin: int = 0,
    support=None,
    origin=None,
    sigma_out=None,
    core_only: bool = False,
):
    """``S`` ``(6, *block.shape)`` at *tensor_dtype* from given scale maps: the blend step alone.

    *sigma* and *rho* (voxels) cover *block* without *margin* on every side;
    the tensor is computed there (zero in the margin). Under
    ``sigma_rule="integrate"`` it is summed over every grid sigma at the
    voxel's rho (*sigma* is not needed); under ``"select"`` it blends the
    trace-normalised tensors at the neighbouring grid ``(sigma, rho)``
    bilinearly in ``(log sigma, log rho)``. A NaN scale gives a zero tensor.
    *margin* of at least :func:`blend_halo` gives the same tensor as a whole
    volume would.

    Parameters
    ----------
    block : array
        The image, indexed (z, y, x): the maps' region plus *margin* voxels on every side
        (a numpy or a cupy array).
    sigma, rho : array_like
        The scale maps (voxels), as from :func:`scale_maps_chunk`; *block*'s shape without
        *margin* on every side. Stored maps may be float16.
    scales : AdaptiveScales
        The settings the maps were computed with.
    gaussian_filter : callable
        ``scipy.ndimage.gaussian_filter`` for a numpy *block*, ``cupyx.scipy.ndimage.gaussian_filter``
        for a cupy one.
    tensor_dtype : dtype
        The returned tensor's dtype, e.g. ``numpy.float32``.
    xp : module, optional
        ``numpy`` or ``cupy``; by default the module of *block*.
    margin : int
        Voxels of context on every side of *block*.
    support : array, optional
        0/1 of *block*'s shape: every gradient and every average sees only the supported
        voxels (a mask, as in :func:`adaptive_structure_tensor`).
    origin : tuple of int, optional
        The block's first voxel in the volume: aligns the lattices of ``blend_stride`` and
        ``gradient_stride`` to the volume, so tiles agree.
    sigma_out : dict, optional
        Under ``sigma_rule="integrate"``: receives ``sigma`` over the block without *margin*, read
        off the integrated tensor's sums (:func:`sigma_integrated`'s numbers, to rounding). *sigma*
        may then be None.
    core_only : bool
        Return the tensor over the block without *margin* only, ``(6, *inner)``, without the zero margin.

    Returns
    -------
    array
        ``(6, *block.shape)`` at *tensor_dtype*, an *xp* array in the order of
        :data:`COMPONENTS`; zero in the margin.

    Raises
    ------
    ValueError
        If the maps' shape is not *block*'s without *margin*.
    """
    xp = _xp_of(block) if xp is None else xp
    t = scales.truncate
    shape = tuple(int(n) for n in block.shape)
    m = int(margin)
    inner = tuple(slice(m, n - m) for n in shape)
    want = tuple(s.stop - s.start for s in inner)
    for name, a in (("sigma", sigma), ("rho", rho)):
        if a is not None and tuple(int(n) for n in a.shape) != want:
            raise ValueError(f"scale map {name} {tuple(a.shape)} does not cover the block {shape} without margin {m}")
    if sigma is None and scales.sigma_rule != "integrate":
        raise ValueError('sigma=None needs sigma_rule="integrate"')
    # Stored maps may be float16: weigh them at float32 at least.
    if scales.sigma_rule == "integrate":
        return _integrated_blend(
            block, sigma, rho, scales, gaussian_filter, tensor_dtype, xp, inner, shape, support, origin, sigma_out,
            core_only,
        )
    ws = _log_weights(_at_least_f32(xp.asarray(sigma), xp), scales.sigma_grid, xp)
    wr = _log_weights(_at_least_f32(xp.asarray(rho), xp), scales.rho_grid, xp)
    acc = xp.zeros((6,) + tuple(s.stop - s.start for s in inner), dtype=xp.float32)
    for i, wsi in ws.items():
        pairs = [(k, wrk) for k, wrk in wr.items() if bool((wsi * wrk).any())]
        if not pairs:
            continue
        # The gradients only where this sigma's tensors read them; each tensor only where inner reads it.
        reach = max(_radius(scales.rho_grid[k], t) for k, _ in pairs)
        crop = _grow(_grow(inner, reach, shape), _radius(scales.sigma_grid[i], t), shape)
        sup = None if support is None else support[crop]
        grads = _gradients(block[crop], scales.sigma_grid[i], t, gaussian_filter, xp, sup)
        for k, wrk in pairs:
            need = _grow(inner, _radius(scales.rho_grid[k], t), shape)
            S = _tensor(
                tuple(gr[_within(need, crop)] for gr in grads),
                scales.rho_grid[k],
                t,
                gaussian_filter,
                xp,
                xp.float32,
                None if support is None else support[need],
            )[(slice(None), *_within(inner, need))]
            tr = S[0] + S[1] + S[2]
            w = ((wsi * wrk) / xp.where(tr > 0, tr, 1.0) * (tr > 0)).astype(xp.float32)
            acc += w[None] * S
            del S, tr, w
        del grads
    if core_only:
        return acc.astype(tensor_dtype, copy=False)
    out = xp.zeros((6,) + shape, dtype=tensor_dtype)
    out[(slice(None), *inner)] = acc
    return out


def adaptive_tensor_block(
    block,
    scales: AdaptiveScales,
    *,
    gaussian_filter,
    tensor_dtype,
    xp=None,
    maps=None,
    margin: int = 0,
    support=None,
    origin=None,
    crop: bool = False,
    predicted_variance: bool = False,
    white=None,
    core_only: bool = False,
):
    """``S`` (6, *block.shape) at *tensor_dtype*: the tensor at each voxel's own (sigma, rho), blended.

    *maps*, a dict, receives ``rho``, ``sigma`` and ``noise`` (the noise's share
    of the gradient power at :data:`SIGMA0`) when given, and with *predicted_variance*
    also ``predicted_variance``: V at the final rho (:func:`rho_map`). *margin* (voxels) is
    context only: the tensor is computed for the block without it (zero there),
    each (sigma, rho) pair only where that part uses it. *support* (0/1, the
    block's shape) restricts every gradient and every average to the supported
    voxels: the tensor sees only their intensities. *origin* is the position
    in the volume of the block's first voxel (see :func:`tile_scales`). *white*: the noise layer's white
    noise drawn ahead (see :func:`tile_scales`). *core_only*: the tensor and the maps over the block
    without *margin* only (``(6, *core)`` and ``core``), the part a caller keeps; the same values there.
    """
    xp = _xp_of(block) if xp is None else xp
    full = tuple(int(n) for n in block.shape)
    # With lattice windows or lattice scales the blend reads the whole margin (the noise pooling's too):
    # keep the tile.
    whole = (block, support) if (scales.blend_stride > 1 or scales.gradient_stride > 1) else None
    # One pass, integrated tensor: sigma is read off the blend's own sums, not computed beforehand.
    fold = _SIGMA_FROM_BLEND and scales.passes == 1 and scales.sigma_rule == "integrate"
    pv = {} if maps is not None and predicted_variance else None
    block, support, m, sig, rho, share = tile_scales(
        block, scales, gaussian_filter, xp, margin=margin, support=support, origin=origin, crop=crop, variance=pv,
        sigma=not fold, white=white,
    )
    off = (full[0] - block.shape[0]) // 2
    shape = tuple(int(n) for n in block.shape)
    placed = tuple(slice(off, off + n) for n in shape)
    m = m if all(n > 2 * m for n in shape) else 0
    inner = tuple(slice(m, n - m) for n in shape)
    M = int(margin)
    # the caller's core (the block without margin) in block and in inner coordinates
    core_b = tuple(slice(M - off, n - (M - off)) for n in shape)
    core_i = tuple(slice(a.start - i.start, a.stop - i.start) for a, i in zip(core_b, inner))
    if core_only and not all(0 <= a.start <= a.stop <= n for a, n in zip(core_b, shape)):
        raise ValueError("core_only needs the margin inside the tile")
    if maps is not None:
        extra = () if pv is None else (("predicted_variance", pv.pop("predicted_variance")),)
        for key, a in (("rho", rho), ("noise", share)) + (() if fold else (("sigma", sig),)) + extra:
            if core_only:
                maps[key] = xp.ascontiguousarray(a[core_b], dtype=xp.float32)
                continue
            out = xp.full(full, xp.nan, dtype=xp.float32)
            out[placed] = a
            maps[key] = out
    del share
    # the blend reads rho and sigma over inner only: the rest released before it runs
    rho = xp.ascontiguousarray(rho[inner])
    sig = None if sig is None else xp.ascontiguousarray(sig[inner])
    bo = None if origin is None else tuple(int(o) + off for o in origin)
    so = {} if fold else None
    if whole is not None and m > 0:
        # The blend on the whole tile, its maps the same core: S lands where it would have.
        wb, ws = whole
        wb = xp.asarray(wb, dtype=xp.float32)
        ws = None if ws is None else xp.asarray(ws, dtype=xp.float32)
        S = tensor_from_scales(
            wb, None if fold else sig, rho, scales, gaussian_filter=gaussian_filter,
            tensor_dtype=tensor_dtype, xp=xp, margin=m + off, support=ws, origin=origin, sigma_out=so,
            core_only=core_only,
        )
        del wb, ws, whole
    else:
        del whole
        S = tensor_from_scales(
            block,
            None if fold else sig,
            rho,
            scales,
            gaussian_filter=gaussian_filter,
            tensor_dtype=tensor_dtype,
            xp=xp,
            margin=m,
            support=support,
            origin=bo,
            sigma_out=so,
            core_only=core_only,
        )
        if shape != full and not core_only:
            out = xp.zeros((6,) + full, dtype=tensor_dtype)
            out[(slice(None), *placed)] = S
            S = out
    del rho, sig
    if core_only:
        # S covers inner: keep the core (the same region unless the margin was too wide for the block)
        if any(a.start != 0 or a.stop != i.stop - i.start for a, i in zip(core_i, inner)):
            S = xp.ascontiguousarray(S[(slice(None), *core_i)])
        if fold and maps is not None:
            maps["sigma"] = xp.ascontiguousarray(so["sigma"][core_i], dtype=xp.float32)
        return S
    if fold and maps is not None:
        out = xp.full(full, xp.nan, dtype=xp.float32)
        out[tuple(slice(off + i.start, off + i.stop) for i in inner)] = so["sigma"]
        maps["sigma"] = out
    return S


# ---------------------------------------------------------------------------
# Whole volumes
# ---------------------------------------------------------------------------


def _mirror_index(lo: int, hi: int, n: int) -> np.ndarray:
    """Indices into ``[0, n)`` for positions ``lo..hi-1``, mirrored about the first and last voxels' centres."""
    i = np.arange(lo, hi)
    if n == 1:
        return np.zeros_like(i)
    p = 2 * (n - 1)
    i = np.mod(i, p)
    return np.where(i < n, i, p - i)


def _read_padded(volume, origin, size, halo, dtype=np.float32):
    """The region ``[origin - halo, origin + size + halo)`` of *volume*, as *dtype* (None: the volume's own),
    mirrored beyond its faces.

    Beyond a face the volume is reflected about the face voxel (``numpy.pad`` mode "reflect", repeated
    for halos longer than the volume). A mirror keeps the image's texture and noise statistics; a
    replicated edge voxel is a slab with no variation across the face, which the minimum-statistics
    noise estimate read as noise-free, so rho came out low within about half the noise window of
    every face.
    """
    shape = np.asarray(volume.shape)
    lo, hi = np.asarray(origin) - halo, np.asarray(origin) + np.asarray(size) + halo
    if np.all(lo >= 0) and np.all(hi <= shape):
        return np.asarray(volume[tuple(slice(int(x), int(y)) for x, y in zip(lo, hi))], dtype)
    idx = [_mirror_index(int(a), int(b), int(n)) for a, b, n in zip(lo, hi, shape)]
    box = tuple(slice(int(i.min()), int(i.max()) + 1) for i in idx)
    a = np.asarray(volume[box], dtype)
    return a[np.ix_(*[i - int(i.min()) for i in idx])]


#: Peak device bytes per voxel of a padded tile (measured: 76-93 at rho_max 16 on cupy, chunks 64-128), for "auto".
BYTES_PER_TILE_VOXEL = 100
#: Fraction of the free memory "auto" plans to use.
MEMORY_FRACTION = 0.9


def _free_bytes(xp) -> int:
    """Memory the next tile may use: free device memory plus cupy's cached pool (GPU), or available RAM."""
    if xp is np:
        import os

        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES") * 0.5)
    free, _ = xp.cuda.runtime.memGetInfo()
    return int(free + xp.get_default_memory_pool().free_bytes())


def auto_chunk(shape, scales: AdaptiveScales, xp) -> int | None:
    """The largest chunk (a multiple of 32, at least 32) whose padded tile fits in free memory;
    None when the whole volume fits as one tile.

    The free memory is the device's free memory plus cupy's cached pool on the GPU, or half of
    the available RAM on the CPU. The plan uses 0.9 of it, at 100 bytes per voxel of the
    padded tile: the chunk with :meth:`AdaptiveScales.halo` on every side.

    Parameters
    ----------
    shape : tuple of int
        The volume's shape (z, y, x).
    scales : AdaptiveScales
        The settings; their halo pads each chunk.
    xp : module
        ``numpy`` (plan for the CPU) or ``cupy`` (plan for the current GPU).

    Returns
    -------
    int or None
        The chunk side (voxels), or None for one tile.
    """
    H = scales.halo()
    tile = int((MEMORY_FRACTION * _free_bytes(xp) / BYTES_PER_TILE_VOXEL) ** (1.0 / 3.0))
    if all(n + 2 * H <= tile for n in shape):
        return None
    return max(32, (tile - 2 * H) // 32 * 32)


def _chunks(shape, chunk):
    step = [int(chunk)] * 3 if chunk else list(shape)
    for z in range(0, shape[0], step[0]):
        for y in range(0, shape[1], step[1]):
            for x in range(0, shape[2], step[2]):
                o = (z, y, x)
                yield o, tuple(min(st, n - a) for st, n, a in zip(step, shape, o))


def _keep(mask, threshold, volume, dst):
    """Which voxels of the chunk *dst* are computed: *mask* nonzero, or ``volume > threshold``; None: all."""
    if mask is not None:
        return np.asarray(mask[dst]) != 0
    if threshold is not None:
        return np.asarray(volume[dst]) > threshold
    return None


def _support(mask, threshold, pad, origin, size, halo, xp):
    """The padded chunk's support (0/1 float32): *mask* nonzero or ``pad > threshold``; None: everything."""
    if mask is not None:
        return xp.asarray((_read_padded(mask, origin, size, halo) != 0).astype(np.float32))
    if threshold is not None:
        return (pad > threshold).astype(xp.float32)
    return None


def _over_chunks(volume, scales, chunk, xp, run):
    """Calls ``run(chunk)`` with *chunk* resolved; under "auto", again with smaller chunks on a device
    out-of-memory (the result does not depend on the chunk)."""
    shape = tuple(int(n) for n in volume.shape)
    auto = chunk == "auto"
    c = auto_chunk(shape, scales, xp) if auto else chunk
    while True:
        try:
            return run(c)
        except Exception as err:  # noqa: BLE001 - only a cupy out-of-memory is retried
            if not (auto and xp is not np and type(err).__name__ == "OutOfMemoryError"):
                raise
            xp.get_default_memory_pool().free_all_blocks()
            c = max(32, int((c or max(shape)) * 0.75) // 32 * 32) if (c or max(shape)) > 32 else None
            if c is None:
                raise


def adaptive_structure_tensor(
    volume,
    scales: AdaptiveScales | None = None,
    *,
    mask=None,
    threshold: float | None = None,
    chunk: int | str | None = "auto",
    gpu: bool | None = None,
    return_maps: bool = False,
    predicted_variance: bool = False,
    tensor: bool = False,
):
    """The structure tensor at each voxel's own ``(sigma, rho)``: ``(6, Z, Y, X)`` float32 on the host.

    *scales* holds the settings (:class:`AdaptiveScales`; its defaults when None).
    *mask* (nonzero to keep), or else ``volume > threshold``, isolates a
    structure: its gradients come only from the kept intensities (normalised
    differential convolution, so the mask's edge is never differentiated), its
    tensor and scale searches average only kept voxels, and elsewhere the tensor
    is zero (direction undefined in :func:`adaptivest.eigen`) with NaN maps.
    Chunks with nothing to keep are skipped. The noise spectrum ignores the mask.
    *chunk* (voxels per side) bounds memory: each chunk is read with the
    method's halo. ``"auto"`` takes the largest that fits the free memory; None
    computes the volume in one piece. The volume's edges are handled by edge
    replication. *return_maps* also returns ``{"sigma", "rho", "noise"}``: the
    scales in voxels, and the noise's share of the gradient power at sigma 0.5.
    Runs on the GPU (cupy) when there is one; *gpu* False forces the CPU.

    Parameters
    ----------
    volume : array_like
        The image, indexed (z, y, x): a numpy array, or anything sliced like one (a
        zarr array, a memmap). Only one padded chunk is read at a time.
    scales : AdaptiveScales, optional
        The settings; their defaults when None.
    mask : array_like, optional
        Nonzero to keep; the volume's shape.
    threshold : float, optional
        Keep ``volume > threshold`` (when there is no *mask*).
    chunk : int, "auto" or None
        Voxels per side of a chunk.
    gpu : bool or None
        None: the GPU when cupy sees one, else the CPU. True: the GPU. False: the CPU.
    return_maps : bool
        Also return the maps.
    predicted_variance : bool
        With *return_maps*, the maps also hold ``predicted_variance``: the predicted angular
        variance (radians^2) the rho search reads at the final rho (:func:`rho_map`).
    tensor : bool
        With *return_maps*, the maps also hold ``tensor``: the returned tensor *S* itself (the one
        :func:`adaptivest.eigen` decomposes), components last, ``(Z, Y, X, 6)`` float32, in the order of
        :data:`COMPONENTS` (zz, yy, xx, zy, zx, yx). Nothing else changes.

    Returns
    -------
    S : numpy.ndarray
        ``(6, Z, Y, X)`` float32 in the order of :data:`COMPONENTS`.
    maps : dict of numpy.ndarray
        With *return_maps* only: ``sigma``, ``rho`` and ``noise`` (and ``predicted_variance``),
        each ``(Z, Y, X)`` float32, NaN outside the mask.
    """
    from .tensor import backend

    scales = AdaptiveScales() if scales is None else scales
    xp, gf = backend(gpu)
    gpu = xp is not np
    shape = tuple(int(n) for n in volume.shape)
    H = scales.halo()
    keys = ("sigma", "rho", "noise") + (("predicted_variance",) if predicted_variance else ())

    def run(chunk):
        S = np.zeros((6,) + shape, np.float32)
        maps = {k: np.full(shape, np.nan, np.float32) for k in keys} if return_maps else None
        for origin, size in _chunks(shape, chunk):
            dst = tuple(slice(a, a + n) for a, n in zip(origin, size))
            keep = _keep(mask, threshold, volume, dst)
            if keep is not None and not keep.any():
                continue
            pad = xp.asarray(_read_padded(volume, origin, size, H))
            got = {} if return_maps else None
            St = adaptive_tensor_block(
                pad,
                scales,
                gaussian_filter=gf,
                tensor_dtype=xp.float32,
                xp=xp,
                maps=got,
                margin=H,
                support=_support(mask, threshold, pad, origin, size, H, xp),
                origin=tuple(int(o) - H for o in origin),
                predicted_variance=predicted_variance,
            )
            core = tuple(slice(H, H + n) for n in size)
            Sc = St[(slice(None), *core)]
            Sc = Sc.get() if gpu else np.asarray(Sc)
            S[(slice(None), *dst)] = Sc if keep is None else Sc * keep
            if return_maps:
                for key in keys:
                    m = got[key][core]
                    m = m.get() if gpu else np.asarray(m)
                    maps[key][dst] = m if keep is None else np.where(keep, m, np.nan)
            del pad, St, Sc, got
            if gpu:
                xp.get_default_memory_pool().free_all_blocks()
        if return_maps and tensor:
            maps["tensor"] = np.ascontiguousarray(np.moveaxis(S, 0, -1))
        return (S, maps) if return_maps else S

    return _over_chunks(volume, scales, chunk, xp, run)


def scale_maps_chunk(
    volume,
    origin,
    size,
    scales: AdaptiveScales | None = None,
    *,
    support_mask=None,
    threshold: float | None = None,
    gpu: bool | None = None,
    backend=None,
) -> dict:
    """``{"sigma", "rho", "noise"}`` (host float32, shape *size*) for the chunk of *volume* at *origin*.

    The chunk is read with :meth:`AdaptiveScales.halo` of context (edge
    replicated outside the volume) and its noise layer is drawn by position in
    the volume, so any chunking of a volume gives closely agreeing maps (not
    identical: the noise windows are cut at each tile's faces). *support_mask* / *threshold* are
    *mask* / *threshold* of :func:`adaptive_structure_tensor` (the gradients
    and averages see only the kept voxels); the maps are not masked here.
    *backend*, ``(xp, gaussian_filter)``, overrides *gpu*.

    Parameters
    ----------
    volume : array_like
        The whole image, indexed (z, y, x); only the chunk and its halo are read.
    origin : tuple of int
        The chunk's first voxel (z, y, x) in *volume*.
    size : tuple of int
        The chunk's shape (z, y, x).
    scales : AdaptiveScales, optional
        The settings; their defaults when None.
    support_mask : array_like, optional
        Nonzero to keep; the volume's shape.
    threshold : float, optional
        Keep ``volume > threshold`` (when there is no *support_mask*).
    gpu : bool or None
        None: the GPU when cupy sees one, else the CPU. True: the GPU. False: the CPU.
    backend : tuple, optional
        ``(xp, gaussian_filter)``: the array module (numpy or cupy) and its Gaussian filter.

    Returns
    -------
    dict of numpy.ndarray
        ``sigma`` and ``rho`` (voxels) and ``noise`` (the noise's share of the gradient
        power at sigma 0.5), each of shape *size*, float32.
    """
    from .tensor import backend as _backend

    scales = AdaptiveScales() if scales is None else scales
    xp, gf = _backend(gpu) if backend is None else backend
    H = scales.halo()
    origin = tuple(int(o) for o in origin)
    size = tuple(int(n) for n in size)
    pad = xp.asarray(_read_padded(volume, origin, size, H))
    _, _, m, sig, rho, share = tile_scales(
        pad,
        scales,
        gf,
        xp,
        margin=H,
        support=_support(support_mask, threshold, pad, origin, size, H, xp),
        origin=tuple(o - H for o in origin),
    )
    core = tuple(slice(m, m + n) for n in size)
    out = {}
    for key, a in (("sigma", sig[core]), ("rho", rho[core]), ("noise", share[core])):
        a = a.astype(xp.float32)
        out[key] = a.get() if xp is not np else np.asarray(a)
    del pad, sig, rho, share
    _free(xp)
    return out


def scale_maps_volume(
    volume,
    scales: AdaptiveScales | None = None,
    *,
    mask=None,
    threshold: float | None = None,
    chunk: int | str | None = "auto",
    gpu: bool | None = None,
) -> dict:
    """``{"sigma", "rho", "noise"}`` over *volume*, without the tensor (see :func:`adaptive_structure_tensor`).

    Exported as ``adaptivest.scale_maps``. The chunks, the halo and the mask work as in
    :func:`adaptive_structure_tensor`.

    Parameters
    ----------
    volume : array_like
        The image, indexed (z, y, x): a numpy array, or anything sliced like one (a
        zarr array, a memmap).
    scales : AdaptiveScales, optional
        The settings; their defaults when None.
    mask : array_like, optional
        Nonzero to keep; the volume's shape.
    threshold : float, optional
        Keep ``volume > threshold`` (when there is no *mask*).
    chunk : int, "auto" or None
        Voxels per side of a chunk: ``"auto"`` takes the largest that fits the free memory,
        None computes the volume in one piece.
    gpu : bool or None
        None: the GPU when cupy sees one, else the CPU. True: the GPU. False: the CPU.

    Returns
    -------
    dict of numpy.ndarray
        ``sigma`` and ``rho`` (voxels) and ``noise`` (the noise's share of the gradient
        power at sigma 0.5), each ``(Z, Y, X)`` float32, NaN outside the mask.
    """
    from .tensor import backend

    scales = AdaptiveScales() if scales is None else scales
    xp, gf = backend(gpu)
    shape = tuple(int(n) for n in volume.shape)

    def run(chunk):
        out = {k: np.full(shape, np.nan, np.float32) for k in ("sigma", "rho", "noise")}
        for origin, size in _chunks(shape, chunk):
            dst = tuple(slice(a, a + n) for a, n in zip(origin, size))
            keep = _keep(mask, threshold, volume, dst)
            if keep is not None and not keep.any():
                continue
            got = scale_maps_chunk(
                volume, origin, size, scales, support_mask=mask, threshold=threshold, backend=(xp, gf)
            )
            for key, a in got.items():
                out[key][dst] = a if keep is None else np.where(keep, a, np.nan)
        return out

    return _over_chunks(volume, scales, chunk, xp, run)
