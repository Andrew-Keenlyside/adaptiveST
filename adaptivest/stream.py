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

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .adaptive import AdaptiveScales, _read_padded, adaptive_tensor_block, eigen_gpu
from .local_noise import padded_shape, white_noise
from .tensor import backend, eigen

__all__ = ["stream_maps", "BYTES_PER_PADDED_VOXEL"]

#: GPU memory per voxel of a padded box that the box size is planned with (one pass, sigma from the
#: blend; measured peaks were below this on 456^3 and 584^3 tiles).
BYTES_PER_PADDED_VOXEL = 120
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


def _auto_box(scales, chunk, free_bytes):
    """The largest box (a multiple of *chunk*) whose padded tile fits in *free_bytes*."""
    H = scales.halo()
    side = int((MEMORY_SHARE * free_bytes / BYTES_PER_PADDED_VOXEL) ** (1.0 / 3.0))
    return max(chunk, (side - 2 * H) // chunk * chunk)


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
        :data:`BYTES_PER_PADDED_VOXEL` per padded voxel.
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

    Returns
    -------
    dict
        boxes, boxes computed, mask and usable voxels, the box side and halo, and seconds: total, on the
        GPU (tensor and eigen), waiting for reads, waiting for writes.
    """
    import zarr

    scales = AdaptiveScales() if scales is None else scales
    xp, gf = backend(gpu)
    gpu = xp is not np
    img = _level0(image)
    msk = None if mask is None else _level0(mask)
    shape = tuple(int(n) for n in img.shape)
    H = scales.halo()
    if box == "auto":
        free = xp.cuda.runtime.memGetInfo()[0] + xp.get_default_memory_pool().free_bytes() if gpu else 8 << 30
        box = _auto_box(scales, chunk, free)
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
    T = dict(gpu=0.0, read_wait=0.0, write_wait=0.0)
    t_start = time.time()

    def read(lo, hi):
        """The box's mask (shrunk to its mask voxels) and its padded image and support, on the host."""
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
        return (origin, size, tissue) + padded(origin, size)

    def padded(origin, size):
        """The padded image, its support, and the noise layer's white noise drawn ahead (host draw only)."""
        pad = _read_padded(img, origin, size, H)
        sup = None if msk is None else (_read_padded(msk, origin, size, H) != 0).astype(np.float32)
        white = None
        if scales.noise_draw == "host":
            white = white_noise(tuple(o - H for o in origin), padded_shape(pad.shape, scales.noise_window))
        return pad, sup, white

    def compute(origin, size, tissue, pad, sup, white):
        """Tensor, scale maps and eigen-analysis of one box; host arrays to store."""
        got = {}
        p = xp.asarray(pad)
        s_ = None if sup is None else xp.asarray(sup)
        S = adaptive_tensor_block(p, scales, gaussian_filter=gf, tensor_dtype=xp.float32, xp=xp, maps=got,
                                  margin=H, support=s_, origin=tuple(o - H for o in origin), white=white)
        del p, s_
        core = tuple(slice(H, H + n) for n in size)
        S = xp.ascontiguousarray(S[(slice(None), *core)])
        maps = {k: got[k][core] for k in ("sigma", "rho", "noise")}
        del got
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
        host = {k: (v.get() if gpu else np.asarray(v)) for k, v in res.items()}
        del res, d, ev, maps, usable, t
        if gpu:
            xp.get_default_memory_pool().free_all_blocks()
        return host

    def run_box(item):
        """compute(), retried as 8 half boxes on a device out-of-memory (with its arrays released first)."""
        try:
            return [(item[0], item[1], compute(*item))]
        except Exception as err:  # noqa: BLE001 - only a cupy out-of-memory is retried
            if not (gpu and type(err).__name__ == "OutOfMemoryError"):
                raise
        xp.get_default_memory_pool().free_all_blocks()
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
        nxt = rpool.submit(read, *boxes[0]) if boxes else None
        pending = None
        for i, (lo, hi) in enumerate(boxes):
            t0 = time.time()
            item = nxt.result()
            T["read_wait"] += time.time() - t0
            nxt = rpool.submit(read, *boxes[i + 1]) if i + 1 < len(boxes) else None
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
                log(f"box {i + 1}/{len(boxes)} at {key}: computed {tuple(item[1])} (+{H} halo) in {dt:.1f} s"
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
                seconds={k: round(v, 1) for k, v in T.items()} | {"total": round(time.time() - t_start, 1)})
