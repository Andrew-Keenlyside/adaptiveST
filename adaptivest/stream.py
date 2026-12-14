"""Large volumes on one GPU, box by box, from zarr to zarr: the adaptive tensor's direction, eigenvalues and
scale maps at every voxel (every mask voxel when a mask is given).

:func:`stream_maps` keeps the GPU busy: a reader thread fetches the next box's padded image and mask while
the GPU computes the current one, and a writer thread stores the previous one. Per box, on the GPU: the
adaptive tensor (:func:`adaptive_tensor_block`), then its eigen-analysis at every voxel of the box
(:func:`eigen_gpu`); only the results come back to the host. A box that holds no mask voxel is skipped,
and a box is shrunk to the part that holds mask voxels before it is padded.

The store holds, chunked ``(chunk,) * 3``: ``tissue`` (bool, the mask), ``mask`` (bool, the voxels with a
direction and a sigma), ``sigma``, ``rho``, ``noise`` (float32) and ``dir``, ``eigenvalues`` (float32,
``(Z, Y, X, 3)``: the smallest eigenvalue's eigenvector in (z, y, x), the eigenvalues descending); NaN
outside ``mask``. The same arrays as FibreGraph's maps stage writes.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .adaptive import AdaptiveScales, _read_padded, adaptive_tensor_block, eigen_gpu
from .local_noise import cell, padded_shape, white_noise
from .tensor import backend, eigen

__all__ = ["stream_maps", "fft_side", "BYTES_PER_PADDED_VOXEL"]

#: GPU memory per voxel of a padded box that the box size is planned with (one pass, sigma from the
#: blend), with the stream-ordered allocator (cudaMallocAsync) :func:`stream_maps` uses: the most it held
#: on 496^3 and 512^3 tiles was 54 B (stride 4, blend_stride 2, gradient_stride 4) and 68 B (strides 1).
BYTES_PER_PADDED_VOXEL = 80
#: The same with cupy's default memory pool (where the stream-ordered allocator is not supported), which
#: holds more for the same arrays (78 B measured with the strides above).
BYTES_PER_PADDED_VOXEL_DEFAULT_POOL = 120
#: The share of the free GPU memory a box is planned to use.
MEMORY_SHARE = 0.85


def _level0(a):
    """A zarr group path or group (its array ``"0"``), a zarr array or any array: the level-0 array."""
    if isinstance(a, (str, os.PathLike)):
        import zarr

        g = zarr.open(str(a), mode="r")
        return g["0"] if hasattr(g, "keys") and "0" in g else g
    if hasattr(a, "keys") and "0" in a:
        return a["0"]
    return a


def _boxes(shape, box):
    out = []
    for z in range(0, shape[0], box):
        for y in range(0, shape[1], box):
            for x in range(0, shape[2], box):
                lo = np.array([z, y, x])
                out.append((lo, np.minimum(lo + box, shape)))
    return out


def _auto_box(scales, chunk, free_bytes, per_voxel=BYTES_PER_PADDED_VOXEL):
    """The largest box (a multiple of *chunk*) whose padded tile fits in *free_bytes*."""
    H = scales.halo()
    side = int((MEMORY_SHARE * free_bytes / per_voxel) ** (1.0 / 3.0))
    return max(chunk, (side - 2 * H) // chunk * chunk)


def _smooth7(n: int) -> bool:
    for p in (2, 3, 5, 7):
        while n % p == 0:
            n //= p
    return n == 1


def fft_side(n: int, step: int = 2) -> int:
    """The smallest multiple of *step* at least *n* with no prime factor above 7: the sides the noise
    stage's FFTs are fast on (a side with a large prime factor, e.g. 584 = 8 x 73, took up to 1.7x as long
    per transform as the next 7-smooth side)."""
    m = -(-int(n) // step) * step
    while not _smooth7(m):
        m += step
    return m


class _Staging:
    """Page-locked host buffers of a fixed size in two sets, used in turn: the reader thread fills one box's
    inputs while the GPU copies the previous box's from the other. Copies from page-locked memory run at the
    bus's rate; from ordinary memory the driver stages them through a buffer of its own."""

    def __init__(self, cap, kinds):
        import cupyx

        self.cap = int(cap)
        self.sets = [{k: cupyx.empty_pinned(self.cap, np.dtype(dt)) for k, dt in kinds.items()} for _ in range(2)]

    def get(self, slot, key, shape):
        """Set *slot*'s buffer *key* as an array of *shape*; None when it does not fit (or there is no slot)."""
        n = int(np.prod(shape))
        if slot is None or key not in self.sets[slot] or n > self.cap:
            return None
        return self.sets[slot][key][:n].reshape(shape)


def _sent_dtype(dtype) -> np.dtype:
    """The type an image goes to the GPU in: its own when it is a small integer or float16 (made float32
    there, the same values), else float32."""
    dt = np.dtype(dtype)
    return dt if (dt.kind in "ui" and dt.itemsize <= 2) or dt == np.float16 else np.dtype(np.float32)


@contextlib.contextmanager
def _stream_ordered_allocator(xp, use: bool):
    """cupy allocates with cudaMallocAsync in this thread while open (when *use* and the device supports
    it): it holds far less beyond the live arrays than cupy's default pool. Yields whether it is used."""
    ok = False
    if use and xp is not np:
        try:
            dev = xp.cuda.Device().id
            ok = bool(xp.cuda.runtime.deviceGetAttribute(xp.cuda.runtime.cudaDevAttrMemoryPoolsSupported, dev))
        except Exception:  # noqa: BLE001 - an older driver or runtime: the default pool
            ok = False
    if not ok:
        yield False
        return
    pool = xp.cuda.MemoryAsyncPool()
    with xp.cuda.using_allocator(pool.malloc):
        try:
            yield True
        finally:
            xp.cuda.Device().synchronize()
            pool.free_all_blocks()


def stream_maps(
    image,
    out,
    scales: AdaptiveScales | None = None,
    *,
    mask=None,
    box: int | str = "auto",
    chunk: int = 64,
    gpu: bool | None = None,
    shrink: bool = True,
    resume: bool = True,
    log=print,
    fft_sizes: bool = True,
    async_alloc: bool = True,
    pinned: bool = True,
):
    """Adaptive tensor maps of a large volume, box by box on one GPU, into a zarr group.

    Parameters
    ----------
    image : zarr array, zarr group or path, or array
        The volume (z, y, x); a group or a path gives its array ``"0"``.
    out : str
        Path of the zarr group to write (created, or reopened with *resume*).
    scales : AdaptiveScales, optional
        The settings (default :class:`AdaptiveScales`).
    mask : same kinds as *image*, optional
        Nonzero where the tissue is: every gradient and average sees only those voxels, boxes without
        any are skipped, and results are stored there only. None: everywhere.
    box : int or "auto"
        Box side (a multiple of *chunk*); "auto": the largest that fits the free GPU memory at
        :data:`BYTES_PER_PADDED_VOXEL` per padded voxel (:data:`BYTES_PER_PADDED_VOXEL_DEFAULT_POOL`
        without the stream-ordered allocator).
    chunk : int
        Chunk side of the stored arrays.
    gpu : bool, optional
        None: the GPU when there is one.
    shrink : bool
        Compute each box only over the part that holds mask voxels (the rest keeps the store's fill).
    resume : bool
        Skip boxes a previous run finished (recorded in ``<out>.done.json``).
    log : callable or None
        Called with one line per box.
    fft_sizes : bool
        Grow each computed box (not what is stored) until its padded side is one the FFTs are fast on
        (:func:`fft_side`): a few more voxels instead of up to 1.7x the noise stage's time.
    async_alloc : bool
        Allocate on the GPU with cudaMallocAsync while running (where supported): less memory held beyond
        the live arrays, so larger boxes fit.
    pinned : bool
        Stage each box's inputs in page-locked host memory (two sets of the largest padded box: image and
        mask in their stored type when that is a small integer, white noise float32), copied to the GPU at
        the bus's rate. The image and mask go in their stored type and are made float32 on the GPU.

    Returns
    -------
    dict
        boxes, boxes computed, mask and usable voxels, the box side and halo, and seconds: total, on the
        GPU (tensor and eigen), waiting for reads, waiting for writes.
    """
    scales = AdaptiveScales() if scales is None else scales
    xp, gf = backend(gpu)
    gpu = xp is not np
    with _stream_ordered_allocator(xp, async_alloc) as stream_ordered:
        return _stream_maps(image, out, scales, xp, gf, gpu, mask, box, chunk, shrink, resume, log, fft_sizes,
                            stream_ordered, pinned)


def _stream_maps(image, out, scales, xp, gf, gpu, mask, box, chunk, shrink, resume, log, fft_sizes, stream_ordered,
                 pinned):
    import zarr

    img = _level0(image)
    msk = None if mask is None else _level0(mask)
    shape = tuple(int(n) for n in img.shape)
    H = scales.halo()
    c = cell(scales.noise_window)
    if box == "auto":
        free = xp.cuda.runtime.memGetInfo()[0] + xp.get_default_memory_pool().free_bytes() if gpu else 8 << 30
        per = BYTES_PER_PADDED_VOXEL if stream_ordered else BYTES_PER_PADDED_VOXEL_DEFAULT_POOL
        box = _auto_box(scales, chunk, free, per)
    box = int(box)
    if box % chunk:
        raise ValueError(f"box {box} is not a multiple of chunk {chunk}")
    done_path = str(out) + ".done.json"
    done = json.load(open(done_path)) if (resume and os.path.exists(done_path)) else None
    if done is None:
        g = zarr.open_group(str(out), mode="w")
        c3 = (chunk,) * 3
        for k in ("tissue", "mask"):
            g.create_array(k, shape=shape, chunks=c3, dtype="bool", fill_value=False)
        for k in ("sigma", "rho", "noise"):
            g.create_array(k, shape=shape, chunks=c3, dtype="float32", fill_value=np.nan)
        for k in ("dir", "eigenvalues"):
            g.create_array(k, shape=shape + (3,), chunks=c3 + (3,), dtype="float32", fill_value=np.nan)
        g.attrs.update(dict(adaptivest_settings=scales.as_dict(), box=box, chunk=chunk, halo=H))
        done = {}
    g = zarr.open_group(str(out), mode="r+")
    boxes = [(lo, hi) for lo, hi in _boxes(shape, box) if ",".join(map(str, lo)) not in done]
    send = _sent_dtype(img.dtype)
    staging = None
    if gpu and pinned and boxes:
        sides = [min(box, n) + 2 * H for n in shape]
        cap = int(np.prod([fft_side(m, c) if fft_sizes else -(-m // c) * c for m in sides]))
        kinds = {"img": send}
        if msk is not None:
            kinds["sup"] = np.uint8
        if scales.noise_draw == "host":
            kinds["white"] = np.float32
        staging = _Staging(cap, kinds)
    T = dict(gpu=0.0, read_wait=0.0, write_wait=0.0, upload=0.0, tensor=0.0, eigen_maps=0.0, download=0.0)

    def mark(key, t0):
        if gpu:
            xp.cuda.Device().synchronize()
        T[key] += time.time() - t0
        return time.time()
    t_start = time.time()

    def read(lo, hi, slot=None):
        """The box's mask (shrunk to its mask voxels) and its padded image and support, on the host (in
        staging set *slot*)."""
        sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        tissue = np.ones(tuple(int(b - a) for a, b in zip(lo, hi)), bool) if msk is None else np.asarray(msk[sl]) != 0
        if not tissue.any():
            return None
        origin = tuple(int(a) for a in lo)
        if shrink and msk is not None:
            ext = [np.flatnonzero(tissue.any(axis=tuple(j for j in range(3) if j != i))) for i in range(3)]
            tissue = tissue[tuple(slice(int(e[0]), int(e[-1]) + 1) for e in ext)]
            origin = tuple(o + int(e[0]) for o, e in zip(origin, ext))
        size = tissue.shape
        return (origin, size, tissue) + padded(origin, size, slot)

    def padded(origin, size, slot=None):
        """The padded image (as *send*), its support (bool or uint8), and the noise layer's white noise drawn
        ahead (host draw only), for the box grown (with *fft_sizes*) to a padded side the FFTs are fast on; in
        staging set *slot* when given and they fit."""
        if fft_sizes:
            size = tuple(fft_side(n + 2 * H, c) - 2 * H for n in size)
        pad = _read_padded(img, origin, size, H, dtype=send)
        buf = None if staging is None else staging.get(slot, "img", pad.shape)
        if buf is not None:
            buf[...] = pad
            pad = buf
        sup = None
        if msk is not None:
            m = _read_padded(msk, origin, size, H, dtype=None)
            buf = None if staging is None else staging.get(slot, "sup", m.shape)
            sup = np.not_equal(m, 0) if buf is None else np.not_equal(m, 0, out=buf.view(bool))
            del m
        white = None
        if scales.noise_draw == "host":
            wshape = padded_shape(pad.shape, scales.noise_window)
            white = white_noise(tuple(o - H for o in origin), wshape,
                                out=None if staging is None else staging.get(slot, "white", wshape))
        return pad, sup, white

    def compute(origin, size, tissue, pad, sup, white):
        """Tensor, scale maps and eigen-analysis of one box; host arrays to store."""
        got = {}
        t0 = time.time()
        p = xp.asarray(pad)
        p = p if p.dtype == xp.float32 else p.astype(xp.float32)
        s_ = None if sup is None else xp.asarray(sup).astype(xp.float32)
        white = None if white is None else xp.asarray(white)
        t0 = mark("upload", t0)
        S = adaptive_tensor_block(p, scales, gaussian_filter=gf, tensor_dtype=xp.float32, xp=xp, maps=got,
                                  margin=H, support=s_, origin=tuple(o - H for o in origin), white=white,
                                  core_only=True)
        del p, s_
        # the box as stored (it was computed grown to a fast FFT side)
        keep = tuple(slice(0, n) for n in size)
        if tuple(S.shape[1:]) != tuple(size):
            S = xp.ascontiguousarray(S[(slice(None),) + keep])
        maps = {k: got[k][keep] for k in ("sigma", "rho", "noise")}
        del got
        t0 = mark("tensor", t0)
        if gpu:
            E = eigen_gpu(S)
            d, ev = E["direction"], E["values"]
        else:
            E = eigen(S)
            d, ev = E["direction"].astype(np.float32), E["values"].astype(np.float32)
        del S, E
        t = xp.asarray(tissue)
        usable = t & xp.isfinite(d).all(0) & xp.isfinite(maps["sigma"])
        nan = np.float32(np.nan)
        res = dict(tissue=t, mask=usable)
        for k, v in maps.items():
            res[k] = xp.where(usable, v.astype(xp.float32), nan)
        res["dir"] = xp.where(usable[..., None], xp.moveaxis(d, 0, -1), nan)
        res["eigenvalues"] = xp.where(usable[..., None], xp.moveaxis(ev, 0, -1), nan)
        t0 = mark("eigen_maps", t0)
        host = {k: (v.get() if gpu else np.asarray(v)) for k, v in res.items()}
        mark("download", t0)
        del res, d, ev, maps, usable, t
        _release()
        return host

    def _release():
        if gpu:
            xp.get_default_memory_pool().free_all_blocks()

    def run_box(item):
        """compute(), retried as 8 half boxes on a device out-of-memory (with its arrays released first)."""
        try:
            return [(item[0], item[1], compute(*item))]
        except Exception as err:  # noqa: BLE001 - only a cupy out-of-memory is retried
            if not (gpu and type(err).__name__ == "OutOfMemoryError"):
                raise
        _release()
        origin, size, tissue = item[:3]
        del item
        h = [max(1, (n + 1) // 2) for n in size]
        parts = []
        for z in range(0, size[0], h[0]):
            for y in range(0, size[1], h[1]):
                for x in range(0, size[2], h[2]):
                    t = tissue[z:z + h[0], y:y + h[1], x:x + h[2]]
                    if not t.any():
                        continue
                    o = (origin[0] + z, origin[1] + y, origin[2] + x)
                    parts.extend(run_box((o, t.shape, t) + padded(o, t.shape)))
        return parts

    def write(parts):
        for origin, size, host in parts:
            sl = tuple(slice(o, o + n) for o, n in zip(origin, size))
            for k, v in host.items():
                g[k][sl + ((slice(None),) if v.ndim == 4 else ())] = v

    n_tis = n_use = n_run = 0
    with ThreadPoolExecutor(1) as rpool, ThreadPoolExecutor(1) as wpool:
        nxt = rpool.submit(read, *boxes[0], 0) if boxes else None
        pending = None
        for i, (lo, hi) in enumerate(boxes):
            t0 = time.time()
            item = nxt.result()
            T["read_wait"] += time.time() - t0
            # the next box's inputs in the other staging set: this box's are read by the GPU until compute ends
            nxt = rpool.submit(read, *boxes[i + 1], (i + 1) % 2) if i + 1 < len(boxes) else None
            key = ",".join(str(int(v)) for v in lo)
            if item is None:
                done[key] = [0, 0, 0.0]
                continue
            t1 = time.time()
            parts = run_box(item)
            if gpu:
                xp.cuda.Device().synchronize()
            dt = time.time() - t1
            T["gpu"] += dt
            t2 = time.time()
            if pending is not None:
                pending.result()
            T["write_wait"] += time.time() - t2
            pending = wpool.submit(write, parts)
            tis = sum(int(p[2]["tissue"].sum()) for p in parts)
            use = sum(int(p[2]["mask"].sum()) for p in parts)
            n_tis, n_use, n_run = n_tis + tis, n_use + use, n_run + 1
            done[key] = [tis, use, round(dt, 2)]
            if log is not None:
                grown = tuple(int(n) - 2 * H for n in item[3].shape)
                log(f"box {i + 1}/{len(boxes)} at {key}: computed {tuple(item[1])}"
                    f"{'' if grown == tuple(item[1]) else f' as {grown}'} (+{H} halo) in {dt:.1f} s"
                    f"{'' if len(parts) == 1 else f' as {len(parts)} parts'}; mask voxels {tis:,}")
            if pending is not None and (n_run % 8 == 0):
                pending.result()
                json.dump(done, open(done_path + ".tmp", "w"))
                os.replace(done_path + ".tmp", done_path)
        if pending is not None:
            t2 = time.time()
            pending.result()
            T["write_wait"] += time.time() - t2
    json.dump(done, open(done_path + ".tmp", "w"))
    os.replace(done_path + ".tmp", done_path)
    return dict(boxes=len(boxes), boxes_computed=n_run, mask_voxels=n_tis, usable_voxels=n_use, box=box, halo=H,
                stream_ordered_allocator=stream_ordered, seconds={k: round(v, 1) for k, v in T.items()} | {"total": round(time.time() - t_start, 1)})
