# adaptiveST

3D structure tensors for volumetric images, at fixed scales or with **each voxel's own
derivative scale σ and integration scale ρ, chosen from the image itself**. CuPy on a
CUDA GPU by default; NumPy/SciPy on the CPU where there is none.

!!! note "Origin"
    This work is derived from a collaboration with Isabella Hezhao
    ([1ssot0pe](https://github.com/1ssot0pe)):
    [Structure_Tensor_HiP-CT](https://github.com/1ssot0pe/Structure_Tensor_HiP-CT).

## Statement of need

The structure tensor measures the local orientation of a 3D image, such as the direction
of fibres. It has two scales: σ, the derivative scale, selects the texture whose
orientation is measured, and ρ, the integration scale, sets the window the gradients are
averaged over. Larger ρ averages away more noise and blurs more structure. One fixed
(σ, ρ) is a compromise wherever noise and contrast vary.

adaptiveST gives each voxel the smallest window that meets a stated precision, and a
derivative scale matched to its local texture. Nothing is calibrated, and nothing is
sampled from elsewhere in the volume: each voxel's noise is measured in its own window.
It is for anyone who measures orientation in large 3D images, for example for
tractography in X-ray tomography or microscopy volumes. The examples in these pages are
brain tissue: human at 20 µm (HiP-CT) and 0.85 µm, macaque at 7 µm and mouse at 1.7 µm.

## What it does

- **Fixed-scale tensors:** [`structure_tensor`][adaptivest.structure_tensor], one
  σ and one ρ for every voxel.
- **Adaptive tensors:** [`adaptive_structure_tensor`][adaptivest.adaptive_structure_tensor],
  a σ and ρ per voxel, and maps of those scales and of the local noise.
- **Eigen-analysis:** [`eigen`][adaptivest.eigen] gives the direction, FA,
  linearity and planarity; [`dec`][adaptivest.dec] gives direction-encoded colour.
- **Masks:** a mask or a threshold isolates a structure, such as white matter.
- **Large volumes:** volumes are processed in chunks that fit in memory; zarr and memmap
  arrays work as input. The scale maps can be computed once, stored, and turned into
  tensors later.

## Where to go next

- [Installation](installation.md): pip, the GPU extra, and installing from source.
- [Quick start](quickstart.md): fixed and adaptive tensors in a few lines.
- [Method](method.md): how σ and ρ are chosen at each voxel.
- [Settings](settings.md): what each setting does, and masking.
- [Working with large volumes](large-volumes.md): chunks, halo, memory and splitting the work.
- [Validation](validation.md): phantoms, five native-resolution datasets and convergence.
- [Limitations](limitations.md) and the [API reference](api.md).
