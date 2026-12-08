# API reference

The public names are those in `adaptivest.__all__`. Import the package as
`import adaptivest as ast`. Volumes are indexed (z, y, x); scales are in voxels. Results
come back as NumPy arrays.

| Name | |
|---|---|
| [`structure_tensor`][adaptivest.structure_tensor] | fixed-scale tensor, (6, Z, Y, X) |
| [`adaptive_structure_tensor`][adaptivest.adaptive_structure_tensor] | per-voxel-scale tensor, and optionally its maps |
| [`eigen`][adaptivest.eigen] | `values`, `direction`, `fa`, `linearity`, `planarity` |
| [`dec`][adaptivest.dec] | direction-encoded colour |
| [`COMPONENTS`][adaptivest.COMPONENTS] | the tensor's component order |
| [`AdaptiveScales`][adaptivest.AdaptiveScales] | the settings; `as_dict()` / `from_dict()` save and reuse them |
| [`PRECISION_DEG`][adaptivest.PRECISION_DEG], [`RHO_MAX`][adaptivest.RHO_MAX], [`RHO_MIN`][adaptivest.RHO_MIN], [`SIGMA0`][adaptivest.SIGMA0] | defaults and grid ends |
| [`rho_grid`][adaptivest.rho_grid], [`sigma_grid`][adaptivest.sigma_grid] | the scale grids for a `rho_max` |
| [`scale_window_at`][adaptivest.scale_window_at] | the window a derivative scale is averaged over (`scale_window`) |
| [`scale_maps`][adaptivest.scale_maps] | `{"sigma", "rho", "noise"}` maps only |
| [`scale_maps_chunk`][adaptivest.scale_maps_chunk] | one chunk's maps, read with `scales.halo()` of context |
| [`tensor_from_scales`][adaptivest.tensor_from_scales] | the blend step from stored maps; needs `blend_halo(scales)` of margin |
| [`blend_halo`][adaptivest.blend_halo] | the context `tensor_from_scales` reads |
| [`auto_chunk`][adaptivest.auto_chunk] | the chunk `chunk="auto"` picks |

## Tensors

::: adaptivest.structure_tensor

::: adaptivest.adaptive_structure_tensor

::: adaptivest.eigen

::: adaptivest.dec

::: adaptivest.COMPONENTS

## Settings

::: adaptivest.AdaptiveScales

::: adaptivest.PRECISION_DEG

::: adaptivest.RHO_MAX

::: adaptivest.RHO_MIN

::: adaptivest.SIGMA0

::: adaptivest.rho_grid

::: adaptivest.sigma_grid

::: adaptivest.scale_window_at

## Scale maps and chunks

::: adaptivest.scale_maps

::: adaptivest.scale_maps_chunk

::: adaptivest.tensor_from_scales

::: adaptivest.blend_halo

::: adaptivest.auto_chunk
