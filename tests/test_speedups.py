"""Speed changes: sigma from the integrated tensor's sums (same numbers), large derivative scales on lattices
(close to full resolution), the lattice sums, and the defaults unchanged."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter as sgf

from adaptivest import AdaptiveScales
from adaptivest import adaptive as AD


def _tubes(n, radius=3.0, spacing=10.0, noise=0.3, seed=0):
    """Parallel tubes along an oblique axis, plus noise."""
    rng = np.random.default_rng(seed)
    u = np.array([0.6, 0.48, 0.64])
    u /= np.linalg.norm(u)
    e1 = np.cross(u, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    z, y, x = np.indices((n, n, n), dtype=np.float32) - n / 2
    a = e1[0] * z + e1[1] * y + e1[2] * x
    b = e2[0] * z + e2[1] * y + e2[2] * x
    r = np.hypot(a - spacing * np.round(a / spacing), b - spacing * np.round(b / spacing))
    v = np.clip(radius - r + 0.5, 0, 1) + rng.normal(0, noise, (n, n, n))
    return sgf(v, 0.7).astype(np.float32)


def _angles(Sa, Sb, sel):
    da = np.moveaxis(AD.smallest_eigvec(Sa, AD.eigvals_sym3(Sa, np)[2], np), 0, -1)[sel]
    db = np.moveaxis(AD.smallest_eigvec(Sb, AD.eigvals_sym3(Sb, np)[2], np), 0, -1)[sel]
    return np.degrees(np.arccos(np.clip(np.abs((da * db).sum(-1)), 0, 1)))


def test_defaults_serialise_as_before():
    assert "gradient_stride" not in AdaptiveScales(passes=1).as_dict()
    s = AdaptiveScales(passes=1, gradient_stride=4)
    assert AdaptiveScales.from_dict(s.as_dict()) == s
    with pytest.raises(ValueError):
        AdaptiveScales(gradient_stride=3)


def test_grad_step():
    assert [AD._grad_step(s, 4) for s in AdaptiveScales(rho_max=16).sigma_grid] == [1, 1, 1, 1, 1, 1, 2, 2, 4, 4]
    assert [AD._grad_step(s, 2) for s in AdaptiveScales(rho_max=16).sigma_grid] == [1, 1, 1, 1, 1, 1, 2, 2, 2, 2]
    assert all(AD._grad_step(s, 1) == 1 for s in AdaptiveScales(rho_max=16).sigma_grid)


@pytest.mark.parametrize("d", [2, 4])
def test_smooth_decimate_is_smoothing_then_keeping_every_dth_voxel(d):
    a = np.random.default_rng(1).standard_normal((37, 29, 33)).astype(np.float32)
    st = (1, 0, 3)
    ref = sgf(a, d / 2.0, mode="nearest", truncate=3.0)[st[0]::d, st[1]::d, st[2]::d]
    np.testing.assert_allclose(AD._smooth_decimate(a, d, 3.0, np, st), ref, rtol=0, atol=1e-6 * np.abs(a).max())


def test_one_pass_sigma_from_the_blend_is_the_sigma_step():
    """passes=1, integrate: the tile takes sigma from the blend's sums; same tensor, same sigma to rounding."""
    n, H = 24, None
    sc = AdaptiveScales(rho_max=4.0, noise_window=16.0, passes=1, truncate=3.0, scale_window=1.0)
    H = sc.halo()
    vol = _tubes(n + 2 * H)
    sup = np.ones_like(vol)
    sup[:, :, : (n + 2 * H) // 3] = 0
    origin = (-H, -H, -H)
    got = {}
    S = AD.adaptive_tensor_block(vol, sc, gaussian_filter=sgf, tensor_dtype=np.float32, xp=np, maps=got, margin=H,
                                 support=sup, origin=origin)
    block, bsup, m, sig, rho, _ = AD.tile_scales(vol, sc, sgf, np, margin=H, support=sup, origin=origin, sigma=True)
    m = m if all(k > 2 * m for k in block.shape) else 0
    inner = tuple(slice(m, k - m) for k in block.shape)
    off = (vol.shape[0] - block.shape[0]) // 2
    ref = AD.tensor_from_scales(block, sig[inner], rho[inner], sc, gaussian_filter=sgf, tensor_dtype=np.float32,
                                xp=np, margin=m, support=bsup, origin=tuple(o + off for o in origin))
    place = tuple(slice(off, off + k) for k in block.shape)
    np.testing.assert_array_equal(S[(slice(None), *place)], ref)
    core = tuple(slice(off + i.start, off + i.stop) for i in inner)
    rel = np.abs(got["sigma"][core] / sig[inner] - 1)
    assert rel.max() < 1e-5
    assert np.isnan(got["sigma"][:off]).all()


@pytest.mark.parametrize("gstride", [2, 4])
def test_lattice_scales_close_to_full_resolution(gstride):
    """gradient_stride: wide smooth tubes (sigma near 3.5, so the large scales carry the tensor), a support
    face through the core, rho varying 2 to 16: tensor, direction and sigma against full resolution.
    Measured: direction at most 0.14 deg, sigma 0.3 % and the tensor 0.45 % at the 99th percentile."""
    sc1 = AdaptiveScales(rho_max=16.0, passes=1, truncate=3.0, scale_window=1.0)
    sc2 = AdaptiveScales(rho_max=16.0, passes=1, truncate=3.0, scale_window=1.0, gradient_stride=gstride)
    m, n = AD.blend_halo(sc1) + 16, 24
    vol = sgf(_tubes(n + 2 * m, radius=9.0, spacing=30.0), 3.0).astype(np.float32)
    sup = np.ones_like(vol)
    sup[:, :, : vol.shape[2] // 2 - 4] = 0
    rng = np.random.default_rng(2)
    rho = sgf(np.exp(rng.uniform(np.log(2.0), np.log(16.0), (n, n, n))), 2.0).astype(np.float32)
    a, b = {}, {}
    S1 = AD.tensor_from_scales(vol, None, rho, sc1, gaussian_filter=sgf, tensor_dtype=np.float32, xp=np, margin=m,
                               support=sup, origin=(5, 6, 7), sigma_out=a)
    S2 = AD.tensor_from_scales(vol, None, rho, sc2, gaussian_filter=sgf, tensor_dtype=np.float32, xp=np, margin=m,
                               support=sup, origin=(5, 6, 7), sigma_out=b)
    inner = (slice(None),) + (slice(m, m + n),) * 3
    S1, S2 = S1[inner], S2[inner]
    sel = sup[(slice(m, m + n),) * 3] > 0
    ang = _angles(S1, S2, sel)
    rel = np.abs(b["sigma"][sel] / a["sigma"][sel] - 1)
    fro = np.sqrt(((S2 - S1) ** 2).sum(0))[sel] / np.sqrt((S1**2).sum(0))[sel]
    assert ang.max() < 0.5 and np.percentile(rel, 99) < 0.01 and np.percentile(fro, 99) < 0.02


def test_stream_maps_matches_the_whole_volume_function(tmp_path):
    """stream_maps (CPU) without shrinking or growing to FFT sides: the same maps and directions as
    adaptive_structure_tensor at the same chunk; with both (the defaults) it runs, and stores only the mask's
    voxels."""
    import zarr

    from adaptivest import adaptive_structure_tensor, eigen, stream_maps

    sc = AdaptiveScales(rho_max=4.0, noise_window=16.0, passes=1, truncate=3.0, scale_window=1.0)
    vol = _tubes(48)
    mask = np.zeros(vol.shape, np.uint8)
    mask[4:44, 6:40, 10:46] = 1
    S, maps = adaptive_structure_tensor(vol, sc, mask=mask, chunk=32, gpu=False, return_maps=True)
    E = eigen(S)
    rep = stream_maps(vol, str(tmp_path / "m.zarr"), sc, mask=mask, box=32, chunk=16, gpu=False, shrink=False,
                      log=None, fft_sizes=False)
    assert rep["boxes_computed"] == 8 and rep["mask_voxels"] == int(mask.sum())
    g = zarr.open_group(str(tmp_path / "m.zarr"), mode="r")
    use = np.asarray(g["mask"][:])
    assert np.array_equal(np.asarray(g["tissue"][:]), mask > 0) and use.sum() > 0.99 * mask.sum()
    for k in ("sigma", "rho", "noise"):
        np.testing.assert_array_equal(np.asarray(g[k][:])[use], maps[k][use])
    d = np.asarray(g["dir"][:])[use]
    ref = np.moveaxis(E["direction"], 0, -1)[use]
    assert np.abs((d * ref).sum(-1)).min() > 1 - 1e-6
    rep2 = stream_maps(vol, str(tmp_path / "s.zarr"), sc, mask=mask, box=32, chunk=16, gpu=False, log=None)
    g2 = zarr.open_group(str(tmp_path / "s.zarr"), mode="r")
    assert rep2["mask_voxels"] == int(mask.sum())
    assert not np.asarray(g2["mask"][:])[mask == 0].any()
    assert np.isfinite(np.asarray(g2["sigma"][:])[np.asarray(g2["mask"][:])]).all()


def test_white_noise_threads_draw_the_same_numbers():
    from adaptivest.local_noise import white_noise

    a = white_noise((-40, 7, 100), (70, 65, 33), workers=1)
    b = white_noise((-40, 7, 100), (70, 65, 33), workers=8)
    np.testing.assert_array_equal(a, b)


def test_white_noise_given_ahead_is_the_layer_drawn_here():
    """LocalNoise with the white noise passed in (as stream_maps's reader draws it) gives the same layer."""
    from adaptivest.local_noise import LocalNoise, padded_shape, white_noise

    tile = _tubes(37)
    org = (3, -5, 11)
    a = LocalNoise(tile, 4.0, 16.0, sgf, np, origin=org).layer()
    w = white_noise(org, padded_shape(tile.shape, 16.0))
    b = LocalNoise(tile, 4.0, 16.0, sgf, np, origin=org, white=w).layer()
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        LocalNoise(tile, 4.0, 16.0, sgf, np, origin=org, white=w[1:]).layer()


def test_fused_noise_kernels_match_the_unfused_route():
    """GPU: the band masking, per-cell power and the layer's interpolate-and-add kernels give the unfused
    route's maps and layer, to float32 rounding."""
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001
        pytest.skip("no GPU")
    import cupyx.scipy.ndimage as cndi

    from adaptivest import local_noise as LN

    tile = _tubes(50)
    org = (0, 13, -7)
    fused = LN.LocalNoise(cp.asarray(tile), 8.0, 16.0, cndi.gaussian_filter, cp, origin=org)
    lf = fused.layer().get()
    saved = (LN._band_field, LN._cell_power, LN.Upsampler.axpy)
    try:
        LN._band_field = lambda F, shell, b, pshape, buf: cp.fft.irfftn(F * (shell == b), s=pshape,
                                                                         axes=(0, 1, 2)).astype(cp.float32)
        LN._cell_power = lambda band, c, xp: LN._bsum(band * band, c) / float(c**3)

        def axpy(self, a, fld, acc):
            acc += fld * self(a)
            return acc
        LN.Upsampler.axpy = axpy
        plain = LN.LocalNoise(cp.asarray(tile), 8.0, 16.0, cndi.gaussian_filter, cp, origin=org)
        lp = plain.layer().get()
    finally:
        LN._band_field, LN._cell_power, LN.Upsampler.axpy = saved
    for a, b in ((fused.Pn, plain.Pn), (fused.Pt, plain.Pt)):
        np.testing.assert_allclose(a.get(), b.get(), rtol=1e-4, atol=1e-7 * float(b.max()))
    np.testing.assert_allclose(lf, lp, rtol=0, atol=1e-5 * float(np.abs(lp).max()))


@pytest.mark.parametrize("stride", [1, 4])
def test_cropped_rho_search_is_the_whole_block_search_at_the_core(stride):
    """One pass, sigma from the blend: the rho search computed only where the core's rho reads it gives the
    whole-block search's rho, tensor and predicted variance at the core (to rounding)."""
    sc = AdaptiveScales(rho_max=8.0, noise_window=16.0, passes=1, truncate=3.0, scale_window=1.0, stride=stride)
    H = sc.halo()
    n = 24
    vol = _tubes(n + 2 * H, noise=3.0)  # rho over most of the grid (lattice steps used at stride 4)
    sup = np.ones(vol.shape, np.float32)
    sup[: H + 5] = 0  # a support edge through the core
    out = []
    for cropped in (False, True):
        AD._RHO_CROPPED = cropped
        try:
            maps = {}
            S = AD.adaptive_tensor_block(vol, sc, gaussian_filter=sgf, tensor_dtype=np.float32, xp=np, maps=maps,
                                         margin=H, support=sup, origin=(-H, 3 - H, 5 - H), predicted_variance=True)
        finally:
            AD._RHO_CROPPED = True
        core = (slice(H, H + n),) * 3
        out.append((S[(slice(None), *core)], {k: v[core] for k, v in maps.items()}))
    (S0, m0), (S1, m1) = out
    assert m0["rho"].max() > 2 * m0["rho"].min()
    for k in ("rho", "sigma", "noise", "predicted_variance"):
        np.testing.assert_allclose(m1[k], m0[k], rtol=1e-5, err_msg=k)
    np.testing.assert_allclose(S1, S0, rtol=1e-4, atol=1e-6 * float(np.abs(S0).max()))


def _ref_gradients(v, m, s, gf, xp):
    """_gradients as before the passes were shared: one gaussian_filter call per result."""
    orders = ([1, 0, 0], [0, 1, 0], [0, 0, 1])
    if m is None:
        return [gf(v, s, order=o, mode="nearest", truncate=3.0) for o in orders]
    mv = m * v
    c = gf(m, s, mode="nearest", truncate=3.0)
    cv = gf(mv, s, mode="nearest", truncate=3.0)
    ok = c > 1e-3
    inv2 = xp.where(ok, 1.0 / xp.where(ok, c, 1.0) ** 2, 0.0).astype(xp.float32)
    return [((gf(mv, s, order=o, mode="nearest", truncate=3.0) * c - cv * gf(m, s, order=o, mode="nearest",
                                                                           truncate=3.0)) * inv2).astype(xp.float32)
            for o in orders]


@pytest.mark.parametrize("gpu", [False, True])
def test_shared_pass_gradients_are_the_same_numbers(gpu):
    if gpu:
        cp = pytest.importorskip("cupy")
        try:
            cp.cuda.runtime.getDeviceCount()
        except Exception:  # noqa: BLE001
            pytest.skip("no GPU")
        import cupyx.scipy.ndimage as cndi
        xp, gf = cp, cndi.gaussian_filter
    else:
        xp, gf = np, sgf
    v = xp.asarray(_tubes(40, noise=1.0))
    m = xp.asarray((_tubes(40, noise=1.0, seed=3) > 0.2).astype(np.float32))
    for s in (0.5, 1.41, 3.7):
        for sup in (None, m):
            got = AD._gradients(v, s, 3.0, gf, xp, sup)
            ref = _ref_gradients(v, sup, s, gf, xp)
            for a, b in zip(got, ref):
                assert a.dtype == b.dtype and bool((a == b).all())


@pytest.mark.parametrize("window", [16.0, 32.0])
def test_k_maps_on_the_part_their_cells_read_are_the_whole_tile_maps(window):
    """K measured from the part of the tile its cells read: the same cells as from the whole tile (window 32:
    cells of 2 voxels, windows on the 2-voxel lattice)."""
    from adaptivest import local_noise as LN

    sc = AdaptiveScales(rho_max=8.0, noise_window=window, passes=1, truncate=3.0)
    n = 131
    tile = _tubes(n, noise=1.5)
    noisy = tile + LN.LocalNoise(tile, sc.rho_max, sc.noise_window, sgf, np, origin=(0, 0, 0)).layer()
    sup = (_tubes(n, noise=1.0, seed=5) > -0.5).astype(np.float32)
    region = (slice(58, 76), slice(52, 83), slice(61, 71))
    km = LN.KMaps(tile, noisy, sup, sc, sgf, np, region=region)
    assert {LN._lattice_step(r, km.c) for r in sc.rho_grid} == ({1} if window == 16 else {1, 2})
    assert all(a > 0 for a in km.lo)
    got = km._row(0.5)
    # the whole tile: the earlier route (gradients and windows over all of it, then cropped)
    t, c = sc.truncate, km.c
    grads = [AD._gradients(a, 0.5, t, sgf, np, km.support) for a in (km.img, km.noisy)]
    for i, r in enumerate(sc.rho_grid):
        d = LN._lattice_step(r, c)
        crop = tuple(slice(a // d, h // d) for a, h in zip(km.lo, km.hi))
        S0 = LN._lattice_tensor(grads[0], r, d, t, sgf, np, crop)
        S1 = LN._lattice_tensor(grads[1], r, d, t, sgf, np, crop)
        e0, Sf = LN._directions(S0, np, want_s=True)
        th2 = LN._angles2(S1, e0, np)
        m = km.valid[::d, ::d, ::d][crop] & np.isfinite(Sf) & (Sf > 0)
        Sf, th2 = np.where(m, Sf, 0.0).astype(np.float32), np.where(m, th2, 0.0).astype(np.float32)
        cc = c // d
        pool = lambda a: sgf(a, km.sw, mode="nearest", truncate=3.0)  # noqa: E731
        m1 = m & (th2 < AD.V_RANDOM / 2)
        K0 = pool(LN._bsum(th2 * m1, cc)) / np.maximum(pool(LN._bsum(Sf * m1, cc)), 1e-30)
        K0v = K0
        for ax in range(3):
            K0v = np.repeat(K0v, cc, axis=ax)
        m2 = m & (Sf * K0v < AD.V_RANDOM / 2)
        ref = (pool(LN._bsum(th2 * m2, cc)) / np.maximum(pool(LN._bsum(Sf * m2, cc)), 1e-30)).astype(np.float32)
        np.testing.assert_array_equal(got[i], ref, err_msg=f"rho {r}")


@pytest.mark.parametrize("opts", [{"scale_window": 1.0}, {"scale_window": 1.0, "blend_stride": 2, "gradient_stride": 2},
                                  {"sigma_rule": "select"}])
def test_core_only_is_the_core_of_the_full_return(opts):
    sc = AdaptiveScales(rho_max=4.0, noise_window=16.0, passes=1, truncate=3.0, **opts)
    H = sc.halo()
    n = 12
    vol = _tubes(n + 2 * H, noise=1.0)
    sup = (_tubes(n + 2 * H, noise=1.0, seed=4) > -0.3).astype(np.float32)
    kw = dict(gaussian_filter=sgf, tensor_dtype=np.float32, xp=np, margin=H, support=sup, origin=(-H, 7, 2),
              predicted_variance=True)
    m_full, m_core = {}, {}
    S = AD.adaptive_tensor_block(vol, sc, maps=m_full, **kw)
    Sc = AD.adaptive_tensor_block(vol, sc, maps=m_core, core_only=True, **kw)
    core = (slice(H, H + n),) * 3
    np.testing.assert_array_equal(Sc, S[(slice(None), *core)])
    assert sorted(m_full) == sorted(m_core)
    for k in m_full:
        np.testing.assert_array_equal(m_core[k], m_full[k][core], err_msg=k)


def _xp_gf(gpu):
    if not gpu:
        return np, sgf
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001
        pytest.skip("no GPU")
    import cupyx.scipy.ndimage as cndi

    return cp, cndi.gaussian_filter


@pytest.mark.parametrize("gpu", [False, True])
def test_lattice_gradient_scale_is_the_same_numbers(gpu):
    """The normalised-convolution gradients times a lattice step's 1/d (GPU: one fused kernel per gradient,
    written over its derivative): the unfused expression's numbers."""
    xp, gf = _xp_gf(gpu)
    v = xp.asarray(_tubes(36, noise=1.0))
    m = xp.asarray((_tubes(36, noise=1.0, seed=3) > 0.2).astype(np.float32))
    for d in (2.0, 4.0):
        got = AD._ndc_gradients(m * v, m, 1.3, 3.0, gf, xp, scale=d)
        # the unfused route, with inv2 / d
        c = gf(m, 1.3, mode="nearest", truncate=3.0)
        cv = gf(m * v, 1.3, mode="nearest", truncate=3.0)
        ok = c > 1e-3
        inv2 = xp.where(ok, 1.0 / xp.where(ok, c, 1.0) ** 2, 0.0).astype(xp.float32) / np.float32(d)
        ref = [((gf(m * v, 1.3, order=o, mode="nearest", truncate=3.0) * c
                 - cv * gf(m, 1.3, order=o, mode="nearest", truncate=3.0)) * inv2).astype(xp.float32)
               for o in ([1, 0, 0], [0, 1, 0], [0, 0, 1])]
        for a, b in zip(got, ref):
            assert a.dtype == xp.float32 and bool((a == b).all())


@pytest.mark.parametrize("gpu", [False, True])
def test_noise_one_band_at_a_time_is_the_kept_maps_route(gpu):
    """LocalNoise with *stream* (each band's power, noise map and layer part made in turn, no band map kept):
    the same layer; the share to float32 rounding (bitwise on the CPU, where both sum the bands in order)."""
    from adaptivest.local_noise import LocalNoise, padded_shape, white_noise

    xp, gf = _xp_gf(gpu)
    tile = _tubes(45, noise=1.2)[:, :44, :43]
    org = (-7, 5, 11)
    w = white_noise(org, padded_shape(tile.shape, 16.0))
    kept = LocalNoise(xp.asarray(tile), 6.0, 16.0, gf, xp, origin=org, white=w.copy(), keep_totals=False)
    one = LocalNoise(xp.asarray(tile), 6.0, 16.0, gf, xp, origin=org, white=w.copy(), stream=True)
    assert one.Pn is None and one.Pt is None and one.shell is None
    a, b = kept.layer(), one.layer()
    assert a.shape == tile.shape and bool((a == b).all())
    sa, sb = kept.share(), one.share()
    if gpu:
        assert float(xp.abs(sa - sb).max()) <= 1e-6 * float(xp.abs(sa).max())
    else:
        assert bool((sa == sb).all())
    with pytest.raises(RuntimeError):
        one.layer()


def test_fft_side_is_the_next_7_smooth_multiple():
    from adaptivest.stream import fft_side

    assert [fft_side(n) for n in (512, 584, 664, 600, 601)] == [512, 588, 672, 600, 630]
    assert fft_side(97, 4) == 100 and fft_side(1, 2) == 2


def test_stream_maps_staged_small_type_inputs_are_the_same_maps(tmp_path):
    """GPU: a uint8 volume sent in its own type from page-locked staging (made float32 on the GPU) gives the
    same stored maps as sending float32 from ordinary memory."""
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001
        pytest.skip("no GPU")
    import zarr

    from adaptivest import stream_maps

    sc = AdaptiveScales(rho_max=4.0, noise_window=16.0, passes=1, truncate=3.0, scale_window=1.0)
    vol = np.clip(_tubes(56) * 120 + 60, 0, 255).astype(np.uint8)
    mask = (vol > 90).astype(np.uint8)
    out = {}
    for staged in (False, True):
        p = str(tmp_path / f"s{int(staged)}.zarr")
        stream_maps(vol if staged else vol.astype(np.float32), p, sc, mask=mask, box=32, chunk=16, gpu=True,
                    log=None, pinned=staged)
        out[staged] = zarr.open_group(p, mode="r")
    for k in ("tissue", "mask", "sigma", "rho", "noise", "dir", "eigenvalues"):
        a, b = np.asarray(out[False][k][:]), np.asarray(out[True][k][:])
        assert np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" else np.array_equal(a, b), k


def test_new_approximate_settings_serialise_and_are_checked():
    """noise_layer_terms, window_cascade and k_stride: left out of the saved settings at their defaults, read
    back when set, bad values refused."""
    assert not {"noise_layer_terms", "window_cascade", "k_stride"} & set(AdaptiveScales(passes=1).as_dict())
    s = AdaptiveScales(passes=1, noise_layer_terms=8, window_cascade=True, k_stride=4)
    assert AdaptiveScales.from_dict(s.as_dict()) == s
    for bad in (dict(noise_layer_terms=1), dict(noise_layer_terms=-2), dict(k_stride=3)):
        with pytest.raises(ValueError):
            AdaptiveScales(**bad)


def test_band_functions_fit_a_straight_line_exactly():
    """The least-squares fit by the piecewise-linear functions of the band index reproduces any weight that is
    linear in the band index (the functions sum to 1 at every band)."""
    from adaptivest.local_noise import band_hats

    H = band_hats(50, 8)
    assert H.shape == (8, 50) and np.allclose(H.sum(0), 1.0)
    w = 3.0 + 0.25 * np.arange(50)
    np.testing.assert_allclose(H.T @ np.linalg.solve(H @ H.T, H @ w), w, rtol=1e-12)


@pytest.mark.parametrize("gpu", [False, True])
def test_band_weighted_transform_is_the_weighted_sum_of_the_bands(gpu):
    from adaptivest import local_noise as LN

    xp, _ = _xp_gf(gpu)
    rng = np.random.default_rng(3)
    pshape, nb = (20, 18, 16), 6
    F = xp.fft.rfftn(xp.asarray(rng.standard_normal(pshape).astype(np.float32))).astype(xp.complex64)
    shell = xp.asarray(rng.integers(-1, nb, F.shape).astype(np.int32))
    phi = rng.uniform(0.2, 2.0, nb).astype(np.float32)
    buf = None if xp is np else xp.empty_like(F)
    ref = sum(float(phi[b]) * LN._band_field(F, shell, b, pshape, buf) for b in range(nb))
    got = LN._weighted_field(F, shell, phi, pshape, buf)
    assert float(xp.abs(got - ref).max()) <= 1e-5 * float(xp.abs(ref).max())


def test_noise_layer_from_terms_is_close_to_every_band_and_the_same_both_routes():
    """noise_layer_terms: the layer drawn from the fitted band weights follows the every-band layer (the same
    white noise), with the same power to a few percent; the kept-maps route gives the same layer."""
    from adaptivest.local_noise import LocalNoise, padded_shape, white_noise

    tile = _tubes(48, noise=1.2)
    org = (3, -5, 8)
    w = white_noise(org, padded_shape(tile.shape, 16.0))
    full = LocalNoise(tile, 8.0, 16.0, sgf, np, origin=org, white=w.copy(), stream=True).layer()
    fit = LocalNoise(tile, 8.0, 16.0, sgf, np, origin=org, white=w.copy(), stream=True, terms=6).layer()
    kept = LocalNoise(tile, 8.0, 16.0, sgf, np, origin=org, white=w.copy(), terms=6).layer()
    np.testing.assert_array_equal(fit, kept)
    r = np.corrcoef(full.ravel(), fit.ravel())[0, 1]
    assert r > 0.95, r
    assert abs(fit.std() / full.std() - 1.0) < 0.05


def test_window_cascade_is_close_to_each_window_from_the_products():
    """window_cascade: each window from the last one, close to the direct windows away from the faces; off,
    the direct windows (the numbers as before)."""
    rng = np.random.default_rng(2)
    pre = [sgf(rng.standard_normal((40, 40, 40)), 1.0).astype(np.float32) for _ in range(6)]
    direct, casc = AD._Windows(False, 3.0, sgf, np), AD._Windows(True, 3.0, sgf, np)
    inner = (slice(None),) + (slice(14, -14),) * 3
    for r in (2.83, 4.0, 5.66, 8.0):
        Sd, Sc = direct.at(2, pre, r, 2), casc.at(2, pre, r, 2)
        np.testing.assert_array_equal(Sd, np.stack([AD._lattice_smooth(a, r, 2, 3.0, sgf) for a in pre]))
        assert np.abs(Sc - Sd)[inner].max() <= 0.02 * np.abs(Sd[inner]).max(), r


@pytest.mark.parametrize("window, cap", [(32.0, 2), (64.0, 4), (32.0, 4)])
def test_k_stride(window, cap):
    """k_stride at what the cell allows: the same K; above it (4 at a 2-voxel cell) the same K at the windows
    below 8 voxels, and close at the window of 8 (on every 4th voxel)."""
    from adaptivest import local_noise as LN

    n = 131
    tile = _tubes(n, noise=1.5)
    sup = (_tubes(n, noise=1.0, seed=5) > -0.5).astype(np.float32)
    region = (slice(56, 76), slice(52, 84), slice(60, 72))
    rows = {}
    for k in (0, cap):
        sc = AdaptiveScales(rho_max=8.0, noise_window=window, passes=1, truncate=3.0, k_stride=k)
        noisy = tile + LN.LocalNoise(tile, sc.rho_max, sc.noise_window, sgf, np, origin=(0, 0, 0)).layer()
        rows[k] = LN.KMaps(tile, noisy, sup, sc, sgf, np, region=region)._row(0.5)
    above = LN.cell(window) < cap
    for i, (a, b) in enumerate(zip(rows[0], rows[cap])):
        assert a.shape == b.shape
        if above and i == len(rows[0]) - 1:
            assert np.isfinite(b).all() and np.median(np.abs(b - a) / np.maximum(np.abs(a), 1e-12)) < 0.1
        else:
            np.testing.assert_array_equal(a, b, err_msg=f"row {i}")
