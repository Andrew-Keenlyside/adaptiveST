# Changelog

All notable changes to adaptiveST. Versions follow [semantic versioning](https://semver.org/); releases
are on [PyPI](https://pypi.org/project/adaptiveST/) and tagged in this repository.

## Unreleased

### Changed
- **The noise layer is drawn by position in the volume.** The layer used to measure `K` was one draw per
  tile, so the same voxel got different noise in neighbouring tiles and ρ stepped at tile faces.
  `local_noise.white_noise(origin, shape)` draws 32³ blocks from voxel 0, each seeded by its block index;
  `adaptive_structure_tensor`, `scale_maps` and `scale_maps_chunk` pass each tile's origin.
  - On a mouse 1.7 µm crop under two tilings, the mean |ρ difference| between tilings fell from 0.164 to
    0.013 voxels.
  - Results change numerically, because the draw is different.

### Added
- `AdaptiveScales.scale_window` (default 0, off) and `scale_window_rule` (`"squares"`, the default, or
  `"larger"`). With `scale_window` above 0, each derivative scale has its own smallest window, so no scale
  is averaged over less than `scale_window` × s. `scale_window_at(rho, sigma, scales)` gives that window.
  It needs `sigma_rule="integrate"`.
- Documentation site, validation scripts for the README's figures and numbers, a CPU example on a
  synthetic phantom, continuous integration, a contributing guide, a code of conduct and a citation file.

### Fixed
- **ρ was too small near a volume's faces.** Beyond a face the volume was padded by repeating the face
  voxel. That slab has no variation across the face, and the minimum-statistics noise estimate read it as
  noise-free, so `K` and ρ fell near every face. At the defaults, on a phantom, ρ was 0.26 of the interior
  value within 32 voxels of a face and recovered by about 64 voxels. The volume is now mirrored beyond
  its faces (`numpy.pad` mode "reflect"); ρ at the face is within 8% of the interior. Results change
  within about 64 voxels of a volume's faces.
- **No NaN where a tensor is zero.** Where all three eigenvalues are zero (flat regions), the perturbation
  factor was 0/0 = NaN, with a RuntimeWarning on the CPU. It is now +inf, which callers already read as an
  undefined direction, so the maps are unchanged.
- A test expected settings saved before 0.7.0 to reload with the new default `sigma_rule`. They reload,
  by design, with `"select"`.

## 0.7.0 — 26 November 2026

- **σ is integrated over every grid scale by default** (`sigma_rule="integrate"`). Each scale's
  trace-normalised tensor is weighted by its share of Lindeberg's response.
  - `maps["sigma"]` is the response-weighted geometric mean.
  - `sigma_rule="select"` reproduces 0.6.1.
  - Settings saved before 0.7.0 load as `"select"`.

## 0.6.1 — 25 November 2026

- First PyPI release: MIT licence and package metadata. Code identical to 0.6.0.

## 0.6.0 — 25 November 2026

- Fused CuPy kernels for the elementwise work of the ρ and σ searches, on by default. The maps are
  bit-identical; it is about 1.17× faster.
- `stride` option (1, 2 or 4; default 1): the larger windows of the scale searches are evaluated on a
  lattice and interpolated.

## 0.5.0 — 23 November 2026

- σ at the first peak or shoulder of the scale response.

## 0.4.0 — 22 November 2026

- `passes` setting: 1 stops after the first ρ and its σ (about 5× faster, shorter halo). The default
  stays 2.

## 0.3.0 — 22 November 2026

- `tensor_from_scales`: the tensor blended from stored maps, with `blend_halo` of context.
- `scale_maps_chunk`: one chunk's maps, for task-parallel runs.
- Faster `K` and eigen steps, same output.

## 0.2.x — 21 November 2026

- The noise and `K` are measured in each voxel's own window (local noise by minimum statistics).
- Each sub-window is divided by its own noise level; tiled minimum (0.2.1).

## 0.1 — 20 November 2026

- First version: 3D structure tensors at fixed or per-voxel adaptive scales.
