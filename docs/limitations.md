# Limitations

- **Texture that fills a window is counted as noise** (see
  [The local noise and K](method.md#the-local-noise-and-k)), which overstates ρ: by about
  a third in deep grey matter. A regular fibre array is counted as noise entirely.
  Odd/even half-reconstructions would give the true local noise.
- **Near a volume's faces** the large windows and the noise window see edge replication,
  not tissue, within about the halo. On the GPU, `K` falls towards zero where two faces
  meet. Compute on a larger volume than you need.
- **The noise draw is isotropic within each band**; axis-dependent noise (CT streaks) is
  not reproduced.
- **Chunking changes the result slightly:** the noise is drawn by position in the volume,
  so tiles add the same noise to the same voxels, but each tile's noise windows are cut at
  its faces.
- **Bright specks and strong edges get small windows,** and bias is not modelled: the
  rule limits noise only. At a sharp tissue interface the integrated σ also leans to the
  coarse scales, so the tensor reads the interface's orientation; mask the structure to
  avoid it (see [Masking](settings.md#masking)).
- **ρ's precision target assumes one σ.** It is met at the mean σ; the integrated tensor,
  which adds coarser and less noisy scales, is usually more precise than that.
- **FA and linearity change meaning with the scales,** which differ from voxel to voxel.
- **The noise estimate assumes noise above 0.5 cycles/voxel.** Each sub-window's noise
  level is read there; an upsampled or low-pass filtered image has none.
