# Limitations

- **Texture that fills a window is counted as noise** (see
  [The local noise and K](method.md#the-local-noise-and-k)), which overstates ρ. A regular fibre array is counted as noise entirely.
  Odd/even half-reconstructions would give the true local noise. On regular or densely
  packed fibre phantoms the estimate reads 0.94–1.00 of the gradient power where the true
  noise share is 0.53–0.88, so ρ is 1.3–2× the window chosen with the true noise.
- **Crossings and isotropic texture get large windows.** At a crossing ρ was about 2.7×
  the window chosen with the true noise in a phantom; texture with no orientation drives ρ
  to `rho_max`.
- **Near a volume's faces** the windows see the volume mirrored, not tissue. The mirror keeps the
  texture and noise statistics, so ρ there matches the interior, but any structure within about ρ of a face
  is folded back on itself. Compute on a larger volume than you need where the faces matter.
- **The noise draw is isotropic within each band**; axis-dependent noise (CT streaks) is
  not reproduced. Noise that is stronger along some directions than others also biases the
  directions themselves: at σ near 0.5 they turn toward the direction where the noise is
  weakest, and a larger ρ does not remove this. In a phantom whose noise had no power
  along one axis, fibres across that axis read along it (median error 73° at ρ 2, 89° at
  ρ 16); whitening with the true noise brought the error to 0.4–8°.
  Estimated from the image, the noise's directional shape is not yet good enough to correct
  this: texture inflates the estimate, and on real white-matter cores a correction built
  from it reversed the lean rather than removing it. Check for an orientation
  preference that weakens as σ grows.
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
