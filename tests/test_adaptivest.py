"""adaptiveST: grids, eigenvalues, the local noise, fixed vs adaptive, chunking, masking, both lanes."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

import adaptivest as ast
from adaptivest import adaptive as ad
from adaptivest import local_noise as ln

#: Small settings so the CPU tests stay quick: rho up to 4, a 32-voxel noise window.
SCALES = ast.AdaptiveScales(precision_deg=15.0, truncate=2.0, rho_max=4.0, noise_window=32.0)


def _tubes(n=40, period=6.0, width=1.5, noise=0.2, seed=0):
    """Gaussian tubes along x on a square lattice, plus smoothed noise."""
    z, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    dz = np.mod(z + period / 2, period) - period / 2
    dy = np.mod(y + period / 2, period) - period / 2
    img = np.exp(-(dz**2 + dy**2) / (2 * width**2))[:, :, None] * np.ones((1, 1, n))
    rng = np.random.default_rng(seed)
    return (img + noise * gaussian_filter(rng.standard_normal((n, n, n)), 0.7)).astype(np.float32)


def test_closed_form_eigenvalues_match_eigh():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(300, 3, 3))
    M = A @ np.swapaxes(A, 1, 2)
    S = np.stack([M[:, 0, 0], M[:, 1, 1], M[:, 2, 2], M[:, 0, 1], M[:, 0, 2], M[:, 1, 2]])
    np.testing.assert_allclose(np.stack(ad.eigvals_sym3(S, np), 1), np.linalg.eigvalsh(M)[:, ::-1], atol=1e-9)


def test_grids_are_log_spaced_at_root_two():
    r, s = ast.rho_grid(16.0), ast.sigma_grid(16.0)
    assert r[0] == pytest.approx(np.sqrt(2)) and r[-1] == pytest.approx(16.0)
    assert s[0] == pytest.approx(0.5) and s[-1] == pytest.approx(16.0 / np.sqrt(2))
    for g in (r, s):
        assert np.allclose(np.diff(np.log(g)), np.log(np.sqrt(2)))


def test_fixed_tensor_finds_the_tube_direction():
    vol = _tubes(noise=0.05)
    e = ast.eigen(ast.structure_tensor(vol, sigma=1.0, rho=2.0, gpu=False))
    core = (slice(None), *(slice(10, 30),) * 3)
    assert np.median(np.abs(e["direction"][core][2])) > 0.95  # tubes run along x


def _angle(a, b):
    return np.degrees(np.arccos(np.clip(np.abs((a * b).sum(0)), 0, 1)))


def test_halo_is_the_chain_plus_the_noise_pooling():
    assert ad.chain_halo(16.0, 3.0) == 94
    assert ast.AdaptiveScales().halo() == 94 + 64 + 8
    assert ast.AdaptiveScales.from_dict(SCALES.as_dict()) == SCALES
    old = {"precision_deg": 15.0, "truncate": 3.0, "k_sigma": [0.5], "k": [[1.0]], "noise_window": 0.0}
    # Settings saved before 0.7.0 carry no sigma_rule: they ran, and reload as, 0.6.1's "select".
    assert ast.AdaptiveScales.from_dict(old) == ast.AdaptiveScales(sigma_rule="select")


def test_band_edges_cover_the_window_resolution_to_the_corner():
    e = ln.band_edges(16.0, 128.0)
    assert len(e) == 51 and np.all(np.diff(e) > 0)
    assert e[0] == pytest.approx(3.0 / (2 * np.pi * 128.0 / 6.0)) and e[-1] > np.sqrt(3) / 2


def test_local_noise_of_white_noise_is_its_variance():
    """Pure white noise of variance 4: every band's noise power is 4 per unit spectral density, all of the
    gradient power is noise, and the drawn layer has variance 4 (away from the volume's tapered faces)."""
    rng = np.random.default_rng(2)
    vol = 2.0 * rng.standard_normal((112, 112, 112)).astype(np.float32)
    noise = ln.LocalNoise(vol, 4.0, 32.0, gaussian_filter, np)
    inner = (slice(24, -24),) * 3  # cells of 2 voxels: 48 voxels in
    psd = np.median(noise.Pn[(slice(None), *inner)] / noise.frac[:, None, None, None], axis=(1, 2, 3))
    assert np.all((psd > 3.4) & (psd < 4.6))
    assert np.median(noise.share()[48:-48, 48:-48, 48:-48]) > 0.95
    assert 3.6 < noise.layer()[48:-48, 48:-48, 48:-48].var() < 4.4


def test_local_noise_is_not_biased_low_by_a_patchy_noise_level():
    """White noise whose level varies by 20% over a sub-window's width: the plain minimum would pick the quiet
    patches; with each sub-window divided by its own noise level, the estimate stays at the window's power."""
    rng = np.random.default_rng(4)
    m = gaussian_filter(rng.standard_normal((112, 112, 112)), 8.0, mode="wrap")
    vol = ((1.0 + 0.2 * m / m.std()) * rng.standard_normal((112, 112, 112))).astype(np.float32)
    noise = ln.LocalNoise(vol, 4.0, 32.0, gaussian_filter, np)
    inner = (slice(24, -24),) * 3
    ratio = noise.Pn.sum(0)[inner] / noise.Pt.sum(0)[inner]
    assert 0.9 < np.median(ratio) <= 1.0


def test_local_noise_follows_a_step_in_the_noise():
    n = 96
    rng = np.random.default_rng(3)
    amp = np.where(np.arange(n) < n // 2, 0.1, 0.2)[:, None, None]
    vol = (_tubes(n, noise=0.0) + amp * rng.standard_normal((n, n, n))).astype(np.float32)
    noise = ln.LocalNoise(vol, 4.0, 32.0, gaussian_filter, np)
    hi_band = noise.Pn[-5:].sum(0)  # cells of 2 voxels; the step at cell 24, 20 voxels from it and the faces
    lo, hi = np.median(hi_band[9:15, 8:-8, 8:-8]), np.median(hi_band[33:39, 8:-8, 8:-8])
    assert 2.5 < hi / lo < 6.0  # variance ratio 4


def test_scale_window_is_off_by_default_and_round_trips():
    assert ast.AdaptiveScales().scale_window == 0.0 and "scale_window" not in ast.AdaptiveScales().as_dict()
    sw = ast.AdaptiveScales(**{**SCALES.as_dict(), "scale_window": float(np.sqrt(2)), "scale_window_rule": "larger"})
    assert ast.AdaptiveScales.from_dict(sw.as_dict()) == sw and sw.halo() == SCALES.halo()
    sq = ast.AdaptiveScales(**{**SCALES.as_dict(), "scale_window": 1.0})
    assert sq.scale_window_rule == "squares" and ast.AdaptiveScales.from_dict(sq.as_dict()) == sq
    assert "scale_window_rule" not in SCALES.as_dict()
    with pytest.raises(ValueError):
        ast.AdaptiveScales(scale_window=1.0, scale_window_rule="sum")
    with pytest.raises(ValueError):
        ast.AdaptiveScales(sigma_rule="select", scale_window=1.0)
    with pytest.raises(ValueError):
        ast.AdaptiveScales(scale_window=-1.0)
    rho, sig = np.array([2.0, 2.0, 3.0]), np.array([1.0, 2.5, 20.0])
    np.testing.assert_allclose(ast.scale_window_at(rho, sig, sw), [2.0, 2.5 * np.sqrt(2), 4.0])  # capped at rho_max 4
    assert ast.scale_window_at(rho, sig, SCALES) is rho
    np.testing.assert_allclose(ast.scale_window_at(rho, sig, sq), [np.sqrt(5.0), np.sqrt(4.0 + 6.25), 4.0])


def test_scale_window_gives_each_scale_its_own_window():
    """Scale s is averaged over the larger of rho and scale_window * s: the tensor a plain sum gives."""
    sw = ast.AdaptiveScales(
        **{**SCALES.as_dict(), "scale_window": float(np.sqrt(2)), "scale_window_rule": "larger", "passes": 1}
    )
    vol = _tubes(24, noise=0.2)
    rho = np.full(vol.shape, 2.0, np.float32)
    T = ast.tensor_from_scales(vol, rho, rho, sw, gaussian_filter=gaussian_filter, tensor_dtype=np.float32, xp=np)
    acc, tot = np.zeros((6,) + vol.shape, np.float32), np.zeros(vol.shape, np.float32)
    for s in sw.sigma_grid:
        S = ast.structure_tensor(vol, sigma=s, rho=min(max(2.0, np.sqrt(2) * s), sw.rho_max), truncate=sw.truncate, gpu=False)
        acc += (s * s) * S
        tot += (s * s) * (S[0] + S[1] + S[2])
    np.testing.assert_allclose(T, acc / tot, rtol=2e-4, atol=1e-6)
    # off: every scale over rho, a different tensor; on: sigma is read from the same per-scale windows
    off = ast.AdaptiveScales(**{**SCALES.as_dict(), "passes": 1})
    T0 = ast.tensor_from_scales(vol, rho, rho, off, gaussian_filter=gaussian_filter, tensor_dtype=np.float32, xp=np)
    assert not np.allclose(T, T0, rtol=1e-3)
    a = ad.sigma_integrated(vol, rho, off, gaussian_filter, np)
    b = ad.sigma_integrated(vol, rho, sw, gaussian_filter, np)
    assert a.shape == b.shape == vol.shape and not np.allclose(a, b, rtol=1e-3)
    S, maps = ast.adaptive_structure_tensor(vol, sw, chunk=None, return_maps=True, gpu=False)
    assert np.isfinite(S).all() and np.isfinite(maps["sigma"]).all()


def test_scale_window_squares_adds_the_scale_to_rho_in_quadrature():
    """rho 2 and scale 2 at scale_window 1: a window of sqrt(8), exactly a grid rho of the test settings."""
    sq = ast.AdaptiveScales(**{**SCALES.as_dict(), "scale_window": 1.0, "passes": 1})
    assert sq.scale_window_rule == "squares" and np.isclose(np.sqrt(8.0), sq.rho_grid[2])
    vol = _tubes(24, noise=0.2)
    rho = np.full(vol.shape, 2.0, np.float32)
    w = ad._scale_weights(rho, 2.0, sq, np)
    assert set(w) == {2} and np.allclose(w[2], 1.0)
    # every scale's window exceeds rho, and never the grid's top
    for s in sq.sigma_grid:
        win = ast.scale_window_at(2.0, s, sq)
        assert 2.0 < win <= sq.rho_max
    S, maps = ast.adaptive_structure_tensor(vol, sq, chunk=None, return_maps=True, gpu=False)
    off = ast.AdaptiveScales(**{**SCALES.as_dict(), "passes": 1})
    S0, maps0 = ast.adaptive_structure_tensor(vol, off, chunk=None, return_maps=True, gpu=False)
    assert np.isfinite(S).all() and not np.allclose(S, S0, rtol=1e-3)
    np.testing.assert_allclose(maps["rho"], maps0["rho"], rtol=1e-6)  # one pass: the noise test's rho is untouched


def test_white_noise_depends_only_on_the_position_in_the_volume():
    a = ln.white_noise((5, -3, 40), (40, 40, 40))
    b = ln.white_noise((0, -32, 32), (64, 96, 64))
    np.testing.assert_array_equal(a, b[5:45, 29:69, 8:48])
    assert a.dtype == np.float32 and abs(float(b.mean())) < 0.01 and abs(float(b.std()) - 1.0) < 0.01
    # neighbouring blocks are different draws
    assert not np.array_equal(b[:32, :32, :32], b[32:, :32, :32])


def test_positioned_noise_draw_brings_chunkings_closer(monkeypatch):
    """Tiles add the same noise to the same voxels; with one draw per tile (0.7.0) rho differs more.

    Mean |log rho| between chunkings: 0.025 positioned against 0.120 per tile. (With the edge-replicated
    padding used before, rho on this small volume sat at the grid's floor, 1.43 against 1.41, so the
    chunkings agreed to 0.007 for that reason.)
    """
    vol = _tubes(30, noise=0.2)

    def spread():
        whole = ast.scale_maps(vol, SCALES, chunk=None, gpu=False)["rho"]
        parts = ast.scale_maps(vol, SCALES, chunk=15, gpu=False)["rho"]
        return float(np.abs(np.log(parts / whole)).mean())

    positioned = spread()
    monkeypatch.setattr(
        ln, "white_noise", lambda origin, shape: np.random.default_rng(ln.SEED).standard_normal(shape, dtype=np.float32)
    )
    per_tile = spread()
    assert positioned < 0.04 and positioned < 0.4 * per_tile


def test_adaptive_tensor_agrees_between_chunkings():
    """The noise and K are window statistics of each tile, the noise draw follows the volume: chunkings agree closely."""
    vol = _tubes(30, noise=0.2)
    a, ma = ast.adaptive_structure_tensor(vol, SCALES, return_maps=True, gpu=False)
    b, mb = ast.adaptive_structure_tensor(vol, SCALES, chunk=15, return_maps=True, gpu=False)
    da, db = ast.eigen(a)["direction"], ast.eigen(b)["direction"]
    assert np.median(_angle(da, db)) < 2.0
    assert abs(np.median(np.log(mb["rho"] / ma["rho"]))) < 0.05
    assert ma["rho"].min() >= SCALES.rho_grid[0] - 1e-6 and ma["rho"].max() <= SCALES.rho_max + 1e-6
    assert np.isfinite(ma["noise"]).all() and 0 <= ma["noise"].min() and ma["noise"].max() <= 1 + 1e-6


@pytest.mark.parametrize("rule", ["integrate", "select"])
def test_tensor_from_stored_scales_reproduces_the_one_shot_tensor(rule):
    """Maps first, then the blend with only blend_halo of context: the tensor the whole chain gives."""
    scales = ast.AdaptiveScales(**{**SCALES.as_dict(), "sigma_rule": rule})
    vol = _tubes(30, noise=0.2)
    S, maps = ast.adaptive_structure_tensor(vol, scales, chunk=None, return_maps=True, gpu=False)
    h = ast.blend_halo(scales)
    assert h < scales.halo()
    pad = ad._read_padded(vol, (0, 0, 0), vol.shape, h)
    for dtype in (np.float32, np.float16):
        T = ast.tensor_from_scales(
            pad,
            maps["sigma"].astype(dtype),
            maps["rho"].astype(dtype),
            scales,
            gaussian_filter=gaussian_filter,
            tensor_dtype=np.float32,
            xp=np,
            margin=h,
        )[(slice(None), *(slice(h, -h),) * 3)]
        if dtype is np.float32:
            np.testing.assert_allclose(T, S, rtol=1e-5, atol=1e-7)
        assert np.percentile(_angle(ast.eigen(T)["direction"], ast.eigen(S)["direction"]), 99) < 0.5


def test_nan_scales_give_a_zero_tensor():
    vol = _tubes(20)
    sig = np.full((10,) * 3, np.nan, np.float32)
    T = ast.tensor_from_scales(
        vol[5:15, 5:15, 5:15], sig, sig, SCALES, gaussian_filter=gaussian_filter, tensor_dtype=np.float32, xp=np
    )
    assert not T.any()


def test_scale_maps_chunk_matches_the_volume_driver():
    vol = _tubes(30, noise=0.2)
    whole = ast.scale_maps(vol, SCALES, chunk=15, gpu=False)
    part = ast.scale_maps_chunk(vol, (15, 0, 15), (15, 15, 15), SCALES, gpu=False)
    for k in ("sigma", "rho", "noise"):
        np.testing.assert_array_equal(part[k], whole[k][15:, :15, 15:])


def test_one_pass_is_a_shorter_chain_that_agrees_with_two():
    one = ast.AdaptiveScales(**{**SCALES.as_dict(), "passes": 1})
    assert ast.AdaptiveScales.from_dict(one.as_dict()) == one
    assert one.halo() < SCALES.halo()
    assert ast.AdaptiveScales().halo() == 166 and ast.AdaptiveScales(passes=1).halo() == 154
    with pytest.raises(ValueError):
        ast.AdaptiveScales(passes=3)
    vol = _tubes(30, noise=0.2)
    a = ast.eigen(ast.adaptive_structure_tensor(vol, SCALES, gpu=False))["direction"]
    b, mb = ast.adaptive_structure_tensor(vol, one, return_maps=True, gpu=False)
    assert np.median(_angle(a, ast.eigen(b)["direction"])) < 3.0
    assert mb["rho"].min() >= one.rho_grid[0] - 1e-6 and mb["rho"].max() <= one.rho_max + 1e-6
    # The chunked one-pass maps: the same chain per chunk.
    part = ast.scale_maps_chunk(vol, (15, 0, 15), (15, 15, 15), one, gpu=False)
    whole = ast.scale_maps(vol, one, chunk=15, gpu=False)
    np.testing.assert_array_equal(part["rho"], whole["rho"][15:, :15, 15:])


@pytest.mark.parametrize("rule", ["integrate", "select"])
def test_adaptive_finds_the_tube_direction(rule):
    vol = _tubes(36, noise=0.1)
    scales = ast.AdaptiveScales(**{**SCALES.as_dict(), "sigma_rule": rule})
    e = ast.eigen(ast.adaptive_structure_tensor(vol, scales, gpu=False))
    core = (slice(None), *(slice(8, 28),) * 3)
    assert np.median(np.abs(e["direction"][core][2])) > 0.95


def _tubes_on_a_step(step, n=48):
    """The tube lattice (period 6: a Lindeberg scale of about 6 / 2 pi = 0.95) with a step across z at n/2."""
    vol = _tubes(n, noise=0.05).astype(np.float64)
    vol[n // 2 :] += step
    return vol


#: sigma grid 0.5 .. 5.66, so a search that runs off the top is plain to see.
EDGE_SCALES = ast.AdaptiveScales(truncate=2.0, rho_max=8.0)


@pytest.mark.parametrize("step", [1.0, 3.0, 10.0])
def test_sigma_finds_the_texture_scale_beside_a_strong_edge(step):
    # In a small window a strong step adds a response that keeps rising with sigma, so the texture's peak
    # is tilted into a shoulder. A first-peak search found no peak there and took the grid's top
    # (5.66 for steps 3 and 10); the shoulder is still the texture.
    n = 48
    vol = _tubes_on_a_step(step, n)
    s = ad.sigma_map(vol, np.full(vol.shape, 1.5), EDGE_SCALES, gaussian_filter, np, early_stop=False)
    far, band = s[8:16, 8:40, 8:40], s[n // 2 - 2 : n // 2 + 2, 8:40, 8:40]
    assert np.median(far) == pytest.approx(0.95, abs=0.1)
    assert band.max() < 2.0


def test_sigma_moves_continuously_as_an_edge_grows():
    # The step's share of the response grows with its height: sigma at the step rises with it, without a jump.
    n = 48
    band = []
    for step in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0):
        vol = _tubes_on_a_step(step, n)
        s = ad.sigma_map(vol, np.full(vol.shape, 1.5), EDGE_SCALES, gaussian_filter, np, early_stop=False)
        band.append(float(np.median(s[n // 2 - 2 : n // 2 + 2, 8:40, 8:40])))
    assert np.all(np.diff(band) > -0.05)
    assert np.max(np.diff(np.log(band))) < np.log(np.sqrt(2))  # never more than one grid step at a time


def test_sigma_early_stop_changes_nothing_in_the_focus():
    vol = _tubes_on_a_step(3.0)
    rho = np.full(vol.shape, 1.5)
    full = ad.sigma_map(vol, rho, EDGE_SCALES, gaussian_filter, np, early_stop=False)
    early = ad.sigma_map(vol, rho, EDGE_SCALES, gaussian_filter, np, early_stop=True, focus=8)
    np.testing.assert_array_equal(early[8:-8, 8:-8, 8:-8], full[8:-8, 8:-8, 8:-8])


def test_more_noise_gives_larger_windows():
    quiet = ast.scale_maps(_tubes(30, noise=0.05), SCALES, gpu=False)["rho"]
    noisy = ast.scale_maps(_tubes(30, noise=2.0), SCALES, gpu=False)["rho"]
    assert np.median(noisy) > 2.0 * np.median(quiet)


@pytest.mark.gpu

def test_gpu_matches_cpu():
    pytest.importorskip("cupy")
    vol = _tubes(30, noise=0.2)
    a, ma = ast.adaptive_structure_tensor(vol, SCALES, gpu=False, return_maps=True)
    b, mb = ast.adaptive_structure_tensor(vol, SCALES, gpu=True, return_maps=True)
    assert np.median(_angle(ast.eigen(a)["direction"], ast.eigen(b)["direction"])) < 0.5
    assert abs(np.median(np.log(mb["rho"] / ma["rho"]))) < 0.01


def test_full_mask_changes_nothing():
    vol = _tubes(30, noise=0.2)
    a, ma = ast.adaptive_structure_tensor(vol, SCALES, gpu=False, return_maps=True)
    b, mb = ast.adaptive_structure_tensor(
        vol, SCALES, mask=np.ones(vol.shape, bool), gpu=False, return_maps=True
    )
    assert np.median(_angle(ast.eigen(a)["direction"], ast.eigen(b)["direction"])) < 0.5
    assert abs(np.median(np.log(mb["rho"] / ma["rho"]))) < 0.01


def test_mask_isolates_the_kept_structure():
    """Tubes along x end at a bright slab: next to the edge the step's gradient (along x) pulls the free
    tensor off the tubes; masked to the tubes, the edge is never differentiated and the direction holds."""
    n = 36
    keep = np.broadcast_to(np.arange(n) < n // 2, (n, n, n)).copy()  # x < n/2
    vol = np.where(keep, _tubes(n, noise=0.05), 3.0).astype(np.float32)
    band = (slice(8, 28), slice(8, 28), slice(n // 2 - 3, n // 2))  # kept voxels next to the edge
    free = ast.eigen(ast.adaptive_structure_tensor(vol, SCALES, gpu=False))["direction"]
    held, maps = ast.adaptive_structure_tensor(vol, SCALES, mask=keep, return_maps=True, gpu=False)
    held = ast.eigen(held)["direction"]
    assert np.median(np.abs(held[2][band])) > 0.95 > np.median(np.abs(free[2][band]))
    assert np.isnan(held[:, ~keep]).all() and np.isnan(maps["rho"][~keep]).all()


def test_auto_chunk_fits_the_memory(monkeypatch):
    H = SCALES.halo()
    monkeypatch.setattr(ad, "_free_bytes", lambda xp: 10**12)
    assert ad.auto_chunk((40, 40, 40), SCALES, np) is None  # one tile
    tile = 32 + 2 * H + 5
    monkeypatch.setattr(
        ad, "_free_bytes", lambda xp: int(tile**3 * ad.BYTES_PER_TILE_VOXEL / ad.MEMORY_FRACTION)
    )
    assert ad.auto_chunk((4000, 4000, 4000), SCALES, np) == 32


# ---------------------------------------------------------------------------
# The strided scale search
# ---------------------------------------------------------------------------

STRIDE_BASE = dict(truncate=2.0, rho_max=8.0, noise_window=32.0)


def _scales(stride):
    return ast.AdaptiveScales(**STRIDE_BASE, stride=stride)


def test_stride_is_validated_and_keeps_the_default_settings_unchanged():
    assert ast.AdaptiveScales().stride == 1
    assert "stride" not in ast.AdaptiveScales().as_dict()
    assert ast.AdaptiveScales.from_dict(ast.AdaptiveScales(stride=2).as_dict()).stride == 2
    assert ast.AdaptiveScales.from_dict(ast.AdaptiveScales().as_dict()) == ast.AdaptiveScales()
    assert ast.AdaptiveScales().halo() == 94 + 64 + 8
    assert ast.AdaptiveScales(stride=2).halo() > ast.AdaptiveScales().halo()
    with pytest.raises(ValueError):
        ast.AdaptiveScales(stride=3)


def test_lattice_interpolation_is_exact_for_a_linear_ramp():
    z, y, x = np.meshgrid(np.arange(11), np.arange(10), np.arange(9), indexing="ij")
    ramp = (z + 2.0 * y - x).astype(np.float32)
    for d in (2, 4):
        up = ad._lattice_up(ramp[::d, ::d, ::d], ramp.shape, d, np)
        assert up.dtype == np.float32 and up.shape == ramp.shape
        inside = tuple(slice(0, (n - 1) // d * d + 1) for n in ramp.shape)
        np.testing.assert_allclose(up[inside], ramp[inside], atol=1e-4)


def test_stride_one_is_the_unstrided_result_bit_for_bit():
    vol = _tubes(30, seed=3)
    a = ast.scale_maps(vol, ast.AdaptiveScales(**STRIDE_BASE), gpu=False, chunk=None)
    b = ast.scale_maps(vol, _scales(1), gpu=False, chunk=None)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


@pytest.mark.parametrize("stride", [2, 4])
def test_strided_maps_have_the_shape_and_dtype_and_stay_near_the_full_search(stride):
    # Tubes of a known period (6 voxels, width 1.5) with one K for every voxel, so that only the stride differs.
    vol = _tubes(40, noise=0.1, seed=1)
    kmap = lambda s, k: 0.3 * (k + 1)  # noqa: E731
    maps = {}
    for st in (1, stride):
        sc = _scales(st)
        rho0 = ad.rho_map(vol, sc, gaussian_filter, np, kmap=kmap)
        sig = ad.sigma_map(vol, rho0, sc, gaussian_filter, np)
        rho = ad.rho_map(vol, sc, gaussian_filter, np, sigma=sig, kmap=kmap)
        maps[st] = {"sigma": sig, "rho": rho}
    c = (slice(12, 28),) * 3  # away from the faces
    for k in ("sigma", "rho"):
        got, ref = maps[stride][k], maps[1][k]
        assert got.shape == vol.shape and np.isfinite(got).all()
        assert got.dtype == ref.dtype
        dl = np.abs(np.log(got[c]) - np.log(ref[c]))
        assert np.median(dl) < 0.05, (k, np.median(dl))
        assert np.percentile(dl, 95) < 0.25, (k, np.percentile(dl, 95))
    # The known scale: sigma stays at the texture's scale, not the top of the grid.
    assert np.median(maps[stride]["sigma"][c]) < 3.0


def test_scale_maps_chunk_with_a_stride_returns_float32_maps_of_the_chunk_shape():
    vol = _tubes(30, noise=0.1)
    out = ast.scale_maps_chunk(vol, (0, 0, 0), (12, 12, 12), _scales(2), gpu=False)
    assert set(out) == {"sigma", "rho", "noise"}
    for a in out.values():
        assert a.shape == (12, 12, 12) and a.dtype == np.float32


def test_strided_search_finds_the_tube_direction():
    vol = _tubes(36, noise=0.1)
    strided = ast.AdaptiveScales(**{**SCALES.as_dict(), "stride": 2})
    e = ast.eigen(ast.adaptive_structure_tensor(vol, strided, gpu=False))
    core = (slice(None), *(slice(8, 28),) * 3)
    assert np.median(np.abs(e["direction"][core][2])) > 0.95


@pytest.mark.gpu
def test_strided_gpu_matches_cpu():
    pytest.importorskip("cupy")
    vol = _tubes(40)
    for stride in (2, 4):
        a = ast.scale_maps(vol, _scales(stride), gpu=False, chunk=None)
        b = ast.scale_maps(vol, _scales(stride), gpu=True, chunk=None)
        for k in ("sigma", "rho"):
            assert b[k].dtype == np.float32
            dl = np.abs(np.log(a[k]) - np.log(b[k]))
            # The lanes differ as much with stride 1 (K at the edge-replicated tile, see test_gpu_matches_cpu:
            # median 0.002 sigma, 0.04 rho, 2 % of voxels beyond 0.3); the stride adds nothing to it.
            assert np.median(dl) < 0.06 and (dl > 0.3).mean() < 0.03, (stride, k)


# ---------------------------------------------------------------------------
# The sigma rule: integrate (default since 0.7.0) or select (0.6.1)
# ---------------------------------------------------------------------------


def test_sigma_rule_defaults_and_old_settings_keep_their_rule():
    assert ast.AdaptiveScales().sigma_rule == "integrate"
    assert ast.AdaptiveScales().as_dict()["sigma_rule"] == "integrate"
    sel = ast.AdaptiveScales(sigma_rule="select")
    assert "sigma_rule" not in sel.as_dict()  # 0.6.1's settings dict, unchanged
    assert ast.AdaptiveScales.from_dict(sel.as_dict()) == sel
    assert ast.AdaptiveScales.from_dict(ast.AdaptiveScales().as_dict()) == ast.AdaptiveScales()
    old = {"precision_deg": 15.0, "truncate": 3.0, "rho_max": 16.0, "noise_window": 128.0, "passes": 2}
    assert ast.AdaptiveScales.from_dict(old).sigma_rule == "select"  # saved before 0.7.0
    assert ast.AdaptiveScales().halo() == ast.AdaptiveScales(sigma_rule="select").halo()
    with pytest.raises(ValueError):
        ast.AdaptiveScales(sigma_rule="first")


def test_integrated_tensor_is_the_scale_normalised_sum():
    """With rho on the grid, the blend is sum_s s^2 S(s, rho) / sum_s s^2 tr S(s, rho) over every grid sigma."""
    vol = _tubes(40, noise=0.2).astype(np.float64)
    r = SCALES.rho_grid[2]
    m = ast.blend_halo(SCALES)
    inner = (slice(m, vol.shape[0] - m),) * 3
    sig = np.ones(vol[inner].shape)
    T = ast.tensor_from_scales(vol, sig, np.full(sig.shape, r), SCALES, gaussian_filter=gaussian_filter,
                               tensor_dtype=np.float64, xp=np, margin=m)[(slice(None), *inner)]
    num = sum(s * s * ast.structure_tensor(vol, s, r, truncate=SCALES.truncate, gpu=False).astype(np.float64)
              for s in SCALES.sigma_grid)
    want = (num / (num[0] + num[1] + num[2]))[(slice(None), *inner)]
    np.testing.assert_allclose(T, want, rtol=2e-4, atol=1e-6)


def test_integrated_sigma_moves_smoothly_as_an_edge_grows():
    """No scale is chosen: sigma at a step rises steadily with its height (tenths of the tube contrast
    apart: well under a grid step each), and away from the step it stays at the texture's scale."""
    n = 48
    band = []
    for step in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0):
        vol = _tubes_on_a_step(step, n)
        s = ad.sigma_integrated(vol, np.full(vol.shape, 1.5), EDGE_SCALES, gaussian_filter, np)
        band.append(float(np.median(s[n // 2 - 2 : n // 2 + 2, 8:40, 8:40])))
        assert float(np.median(s[8:16, 8:40, 8:40])) == pytest.approx(0.95, abs=0.1)
    assert np.all(np.diff(band) > 0)
    assert np.max(np.diff(np.log(band))) < 0.5 * np.log(np.sqrt(2))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_zero_tensor_has_an_undefined_direction_without_a_warning(dtype):
    import warnings

    z = np.zeros(4, dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = ad.perturbation_factor(z, z, z, np)
        S = np.zeros((6, 2, 2, 2), dtype)
        V = ad._variance_from(S, 1e-3, ad.AdaptiveScales(), gaussian_filter, np)
    assert np.all(np.isposinf(s))
    assert np.allclose(V, ad.V_RANDOM)
    l1, l2, l3 = (np.array([3.0]), np.array([2.0]), np.array([1.0]))
    assert ad.perturbation_factor(l1, l2, l3, np)[0] == pytest.approx(4 / 4 + 3 / 1)


def test_padding_mirrors_the_volume_beyond_its_faces():
    vol = np.arange(5 * 4 * 3, dtype=np.float32).reshape(5, 4, 3)
    got = ad._read_padded(vol, (0, 0, 0), (5, 4, 3), 2)
    assert np.array_equal(got, np.pad(vol, 2, mode="reflect"))
    long = ad._read_padded(vol, (1, 1, 1), (2, 2, 1), 7)  # halo longer than the volume: repeated mirrors
    ref = np.pad(vol, 9, mode="reflect")[3:3 + 16, 3:3 + 16, 3:3 + 15]
    assert np.array_equal(long, ref)
    inner = ad._read_padded(vol, (2, 1, 1), (1, 2, 1), 1)  # inside: a plain read
    assert np.array_equal(inner, vol[1:4, 0:4, 0:3])


@pytest.mark.gpu
def test_rho_near_the_volume_faces_matches_the_interior():
    """Edge-replicated padding read as noise-free: rho fell to under half within half the noise window."""
    pytest.importorskip("cupy")
    rng = np.random.default_rng(0)
    n, d = 160, 4.0
    u = rng.standard_normal(3)
    u /= np.linalg.norm(u)
    e1 = np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    z, y, x = (np.arange(n, dtype=np.float32) - n / 2 for _ in range(3))
    Z, Y, X = z[:, None, None], y[None, :, None], x[None, None, :]
    a, b = e1[0] * Z + e1[1] * Y + e1[2] * X, e2[0] * Z + e2[1] * Y + e2[2] * X
    r = np.hypot(a - 2 * d * np.round(a / (2 * d)), b - 2 * d * np.round(b / (2 * d)))
    vol = (np.clip(d / 2 - r + 0.5, 0, 1) + rng.normal(0, 0.5, (n, n, n))).astype(np.float32)
    sc = ast.AdaptiveScales(rho_max=8, noise_window=64, passes=1)
    rho = np.asarray(ast.scale_maps(vol, sc, chunk=n, gpu=True)["rho"])
    zz, yy, xx = np.indices(rho.shape)
    dist = np.minimum.reduce([zz, yy, xx, n - 1 - zz, n - 1 - yy, n - 1 - xx])
    centre = np.median(rho[dist >= n // 2 - 8])
    for lo in (0, 8, 16, 24):
        assert np.median(rho[(dist >= lo) & (dist < lo + 8)]) / centre > 0.9


def test_predicted_variance_is_off_by_default_and_is_the_grid_variance_at_the_final_rho():
    """The optional map changes no other output; it is ln V of the grid rhos, interpolated at the returned rho."""
    vol = _tubes(30, noise=0.2)
    one = ast.AdaptiveScales(**{**SCALES.as_dict(), "passes": 1})
    target = np.radians(SCALES.precision_deg) ** 2
    for sc in (SCALES, one):
        S0, m0 = ast.adaptive_structure_tensor(vol, sc, return_maps=True, gpu=False)
        S1, m1 = ast.adaptive_structure_tensor(vol, sc, return_maps=True, gpu=False, predicted_variance=True)
        assert set(m0) == {"sigma", "rho", "noise"}
        np.testing.assert_array_equal(S0, S1)
        for k in m0:
            np.testing.assert_array_equal(m0[k], m1[k])
        V = m1["predicted_variance"]
        assert V.dtype == np.float32 and np.isfinite(V).all() and V.min() > 0 and V.max() <= ad.V_RANDOM
        top = m1["rho"] >= sc.rho_max * (1 - 1e-6)
        assert (V[top] >= target * (1 - 1e-4)).all()  # never reached: V above the target
    # rho_map alone, K a number (reaching the target mid-grid): V is the grid's ln V interpolated in log rho
    # at the returned rho.
    grads = ad._gradients(vol, ad.SIGMA0, SCALES.truncate, gaussian_filter, np)
    K, out = 1e-3 * target / np.median(ad._variance_at(grads, 2, 1e-3, SCALES, gaussian_filter, np)), {}
    rho = ad.rho_map(vol, SCALES, gaussian_filter, np, kmap=lambda s, k: K, variance=out)
    np.testing.assert_array_equal(rho, ad.rho_map(vol, SCALES, gaussian_filter, np, kmap=lambda s, k: K))
    lv = np.stack([np.log(np.maximum(ad._variance_at(grads, k, K, SCALES, gaussian_filter, np), 1e-8))
                   for k in range(len(SCALES.rho_grid))])
    lr, x = np.log(SCALES.rho_grid), np.log(rho)
    k = np.clip(np.searchsorted(lr, x, side="right") - 1, 0, len(lr) - 2)
    f = (x - lr[k]) / (lr[k + 1] - lr[k])
    lo, hi = np.take_along_axis(lv, k[None], 0)[0], np.take_along_axis(lv, (k + 1)[None], 0)[0]
    np.testing.assert_allclose(out["predicted_variance"], np.exp(lo + f * (hi - lo)), rtol=1e-4)
    inside = (rho > SCALES.rho_grid[0] * 1.01) & (rho < SCALES.rho_max * 0.99)
    assert abs(np.median(np.log(out["predicted_variance"][inside] / target))) < 0.1  # the search's target


def test_tensor_option_returns_the_tensor_whose_eigen_analysis_gives_the_outputs():
    """Off by default; on, no other output changes, and the returned (Z, Y, X, 6) tensor decomposes into the
    returned eigenvalues and direction."""
    vol = _tubes(30, noise=0.2)
    one = ast.AdaptiveScales(**{**SCALES.as_dict(), "passes": 1})
    S0, m0 = ast.adaptive_structure_tensor(vol, one, return_maps=True, gpu=False)
    S1, m1 = ast.adaptive_structure_tensor(vol, one, return_maps=True, gpu=False, tensor=True)
    assert set(m0) == {"sigma", "rho", "noise"} and set(m1) == {"sigma", "rho", "noise", "tensor"}
    np.testing.assert_array_equal(S0, S1)
    for k in m0:
        np.testing.assert_array_equal(m0[k], m1[k])
    T = m1["tensor"]
    assert T.dtype == np.float32 and T.shape == vol.shape + (6,)
    np.testing.assert_array_equal(T, np.moveaxis(S1, 0, -1))
    e = ast.eigen(S1)
    zz, yy, xx, zy, zx, yx = (T[..., i].astype(np.float64) for i in range(6))
    M = np.stack([np.stack([zz, zy, zx], -1), np.stack([zy, yy, yx], -1), np.stack([zx, yx, xx], -1)], -2)
    w, v = np.linalg.eigh(M)  # ascending
    np.testing.assert_allclose(w[..., ::-1], np.moveaxis(e["values"], 0, -1), rtol=1e-5, atol=1e-6 * w.max())
    d = np.moveaxis(e["direction"], 0, -1).astype(np.float64)
    ok = np.isfinite(d).all(-1) & ((w[..., 1] - w[..., 0]) > 0.01 * np.abs(w[..., 1]))
    assert ok.sum() > 100
    ang = np.degrees(np.arccos(np.clip(np.abs((v[..., :, 0] * d).sum(-1)), 0, 1)))
    assert ang[ok].max() < 0.1
