# Quick start

```python
import numpy as np
import adaptivest as ast

volume = np.load("volume.npy")                     # (Z, Y, X); zarr / memmap arrays work too

# Fixed scales: one sigma and one rho for every voxel
S = ast.structure_tensor(volume, sigma=1.0, rho=3.0)
e = ast.eigen(S)               # e["direction"] (3, Z, Y, X), e["fa"], e["linearity"], e["planarity"]

# Adaptive scales: a sigma and rho per voxel, the noise measured in each voxel's own window
S, maps = ast.adaptive_structure_tensor(volume, return_maps=True)   # mask=... isolates a structure
e = ast.eigen(S)
maps["sigma"], maps["rho"]                          # each voxel's (mean) derivative scale and window, in voxels
maps["noise"]                                       # the noise's share of the gradient power there

rgb = ast.dec(e["direction"][:, 64])                # direction-encoded colour of slice 64
```

## What comes back

Results come back as NumPy arrays; `gpu=False` forces the CPU.

- **The tensor** `S` is `(6, Z, Y, X)` float32. Its components are ordered
  `[zz, yy, xx, zy, zx, yx]` ([`ast.COMPONENTS`][adaptivest.COMPONENTS]).
- **The direction** is the eigenvector of the smallest eigenvalue, in (z, y, x)
  components, with an arbitrary sign: the direction the image does not change along,
  such as a fibre's. It is NaN where the tensor is zero.
- **The eigenvalues** `e["values"]` are `(3, Z, Y, X)`, largest first:
  λ1 ≥ λ2 ≥ λ3.
- **FA**, **linearity** `(λ2 − λ3)/λ1` (tube-like: two strong gradient directions) and
  **planarity** `(λ1 − λ2)/λ1` (edge- or sheet-like).
- **The maps** (`return_maps=True`): `sigma` and `rho` in voxels, and `noise`, the
  noise's share of the gradient power at σ 0.5.
- **Direction-encoded colour** [`dec`][adaptivest.dec]: RGB = |x|, |y|, |z|,
  optionally weighted (for example by intensity).

## Changing the settings

The settings are held in [`AdaptiveScales`][adaptivest.AdaptiveScales]:

```python
scales = ast.AdaptiveScales(precision_deg=10, rho_max=16)
S = ast.adaptive_structure_tensor(volume, scales)
```

See [Settings](settings.md) for what each one does, and for masking.

## A complete example

[`examples/compare_fixed_adaptive.py`](https://github.com/Andrew-Keenlyside/adaptiveST/blob/main/examples/compare_fixed_adaptive.py)
computes fixed and adaptive tensors on a volume and writes DEC slices and the scale maps
beside it:

```bash
python examples/compare_fixed_adaptive.py VOLUME.npy [--threshold T] [--sigma 1 --rho 3] [--cpu]
```

VOLUME is a (Z, Y, X) `.npy`. The script needs matplotlib.
