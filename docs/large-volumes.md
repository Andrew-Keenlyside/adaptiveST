# Working with large volumes

## Chunks

[`adaptive_structure_tensor`][adaptivest.adaptive_structure_tensor] and
[`scale_maps`][adaptivest.scale_maps] work through the volume in cubic chunks.
Each chunk is read with a halo of context around it, computed, and its core written into
the result. Only each padded chunk is read into memory, so the input can be a zarr array
or a NumPy memmap:

```python
import zarr
import adaptivest as ast

volume = zarr.open("volume.zarr", mode="r")       # (Z, Y, X)
S = ast.adaptive_structure_tensor(volume, chunk="auto")
```

`chunk` sets the side of a chunk in voxels:

- `"auto"` (the default) takes the largest chunk, a multiple of 32, whose padded tile fits
  in free memory: free device memory and CuPy's cached pool on the GPU, half of the
  available RAM on the CPU. On a GPU out-of-memory error it tries again with smaller
  chunks. [`auto_chunk`][adaptivest.auto_chunk] gives the size it would pick.
- An integer fixes the side.
- `None` computes the volume in one piece.

The results are returned whole, in host memory: the tensor takes 24 bytes per voxel
(6 float32 components) and the maps 12 (3 float32 maps). For a volume whose results do
not fit, compute and store chunk by chunk, as in [Splitting the work](#splitting-the-work).

**Chunking changes the result slightly:** the noise is drawn by position in the volume,
so tiles add the same noise to the same voxels, but each tile's noise windows are cut at
its faces.

## Halo

A chunk is read with [`AdaptiveScales.halo()`][adaptivest.AdaptiveScales.halo]
voxels of context on every side, mirrored beyond the volume's faces. At the defaults
this is 166 voxels: the scale chain's 94 plus the noise window's pooling reach, 72. A
fixed σ 1, ρ 3 needs 12.

```python
scales = ast.AdaptiveScales()
scales.halo()           # 166
ast.blend_halo(scales)  # 82: the context the tensor step alone needs
```

Near a volume's faces the windows see the mirrored volume, not tissue: ρ matches the interior, but
structure within about ρ of a face is folded back on itself (see [Limitations](limitations.md)).

## Cost

- **Halo:** 166 voxels at the defaults ([above](#halo)).
- **Memory:** `chunk="auto"` plans for about 100 bytes per voxel of the padded tile and
  picks 128 on a 12 GB GPU (460³ tile, 9.1 GiB planned); the measured peak is about 78
  bytes per voxel (7.6 GB).
- **Speed:** about 95 s per 128³ chunk on an RTX A2000 (12 GB) with 0.6.1, and 135 s on
  an RTX A6000 shared with another job with the current version
  (`validation/benchmark.py`); much slower on the CPU. `K`, measured at each grid σ the
  core uses, took 38% of that run. Integrating σ (0.7.0) blends the tensor at every grid σ
  but drops the search, and cost about the same as 0.6.1 overall (within ±20% per
  dataset). Fused GPU kernels (default) gave 1.17x in 0.6.0; `stride=2` 1.4x or more
  (1.4–2.9x in repeated runs on the shared GPU).

Lowering `rho_max` or `noise_window` cuts all three.

## Splitting the work

To split the work, compute the maps once
([`scale_maps`][adaptivest.scale_maps] or
[`scale_maps_chunk`][adaptivest.scale_maps_chunk]), store them (float16 is
enough) and build the tensor where it is needed with
[`tensor_from_scales`][adaptivest.tensor_from_scales]. The tensor step does not
redo the scale search, so it needs only [`blend_halo(scales)`][adaptivest.blend_halo]
of context (82 voxels at the defaults) rather than the full halo.

```python
import numpy as np
from scipy.ndimage import gaussian_filter    # cupyx.scipy.ndimage's, for CuPy blocks
import adaptivest as ast

scales = ast.AdaptiveScales()
origin, size = (256, 0, 128), (128, 128, 128)


def padded(volume, origin, size, m):
    """The chunk at origin, with m voxels of context on every side (mirrored beyond the volume's faces)."""
    lo = [o - m for o in origin]
    hi = [o + n + m for o, n in zip(origin, size)]
    inside = tuple(slice(max(a, 0), min(b, s)) for a, b, s in zip(lo, hi, volume.shape))
    pad = [(max(0, -a), max(0, b - s)) for a, b, s in zip(lo, hi, volume.shape)]
    return np.pad(np.asarray(volume[inside], np.float32), pad, mode="reflect")


# Step 1: the maps of one chunk (read with scales.halo() of context), stored at float16
maps = ast.scale_maps_chunk(volume, origin, size, scales)
sigma = maps["sigma"].astype(np.float16)
rho = maps["rho"].astype(np.float16)

# Step 2, later or elsewhere: the tensor of that chunk from the stored maps
m = ast.blend_halo(scales)
block = padded(volume, origin, size, m)
S = ast.tensor_from_scales(
    block, sigma, rho, scales, gaussian_filter=gaussian_filter, tensor_dtype=np.float32, margin=m
)
S = S[:, m:-m, m:-m, m:-m]                   # (6, 128, 128, 128): the chunk's tensor
```

A chunk's maps depend only on the volume around it (its noise is drawn by position in
the volume), so chunks can be computed independently and in any order. Keep the settings
with the maps
([`as_dict()`](settings.md#saving-and-reusing-the-settings)): the tensor step needs the
same `AdaptiveScales`.
