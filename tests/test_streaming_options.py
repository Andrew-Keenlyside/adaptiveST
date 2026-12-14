"""Opt-in streaming options: crop (same numbers), noise_draw="device", blend_stride, and the defaults unchanged."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter as sgf

from adaptivest import AdaptiveScales
from adaptivest import adaptive as AD


def _vol(n=72, seed=0):
    rng = np.random.default_rng(seed)
    v = sgf(rng.standard_normal((n, n, n)).astype(np.float32), (1.0, 3.0, 3.0))
    sup = np.ones_like(v)
    sup[:, :, : n // 6] = 0
    return v, sup


def test_defaults_serialise_as_before():
    d = AdaptiveScales(passes=1).as_dict()
    assert "noise_draw" not in d and "blend_stride" not in d
    s = AdaptiveScales(passes=1, noise_draw="device", blend_stride=4)
    assert AdaptiveScales.from_dict(s.as_dict()) == s
    with pytest.raises(ValueError):
        AdaptiveScales(blend_stride=3)
    with pytest.raises(ValueError):
        AdaptiveScales(noise_draw="gpu")


def test_sigma_crop_same_numbers_inside_focus():
    v, sup = _vol()
    sc = AdaptiveScales(rho_max=4.0, passes=1, truncate=3.0)
    rho = np.full(v.shape, 2.5, np.float32) + (np.arange(v.shape[0], dtype=np.float32) / v.shape[0])[:, None, None]
    focus = 18
    a = AD.sigma_integrated(v, rho, sc, sgf, np, focus=focus, support=sup)
    b = AD.sigma_integrated(v, rho, sc, sgf, np, focus=focus, support=sup, crop=True)
    inner = (slice(focus, -focus),) * 3
    np.testing.assert_array_equal(a[inner], b[inner])


def test_device_noise_by_position():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("no CUDA device")
    except Exception:  # noqa: BLE001
        pytest.skip("no CUDA device")
    from adaptivest.local_noise import white_noise_device

    a = white_noise_device((0, 0, 0), (64, 64, 64))
    b = white_noise_device((-5, 7, 11), (64, 64, 64))
    assert bool(cp.array_equal(a[:59, 7:, 11:], b[5:, :57, :53]))
    assert abs(float(a.mean())) < 0.01 and abs(float(a.std()) - 1) < 0.01


def test_blend_stride_close_to_full_resolution():
    v, sup = _vol(96, seed=2)
    sc1 = AdaptiveScales(rho_max=8.0, passes=1, truncate=3.0)
    sc4 = AdaptiveScales(rho_max=8.0, passes=1, truncate=3.0, blend_stride=4)
    m = 40
    inner = (slice(m, -m),) * 3
    core = tuple(n - 2 * m for n in v.shape)
    rho = np.full(core, 6.0, np.float32)
    sig = np.full(core, 1.0, np.float32)
    S1 = AD.tensor_from_scales(v, sig, rho, sc1, gaussian_filter=sgf, tensor_dtype=np.float32, margin=m, support=sup)
    S4 = AD.tensor_from_scales(v, sig, rho, sc4, gaussian_filter=sgf, tensor_dtype=np.float32, margin=m, support=sup,
                               origin=(0, 0, 0))
    a, b = S1[(slice(None), *inner)], S4[(slice(None), *inner)]
    tr = a[0] + a[1] + a[2]
    ok = tr > np.percentile(tr, 10)
    rel = np.abs(b - a).max(0)[ok] / tr[ok]
    assert np.median(rel) < 0.01 and np.percentile(rel, 99) < 0.05
