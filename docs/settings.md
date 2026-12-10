# Settings

The method's settings are held in [`AdaptiveScales`][adaptivest.AdaptiveScales];
`mask`, `threshold` and `chunk` are arguments of
[`adaptive_structure_tensor`][adaptivest.adaptive_structure_tensor] and
[`scale_maps`][adaptivest.scale_maps].

```python
import adaptivest as ast

scales = ast.AdaptiveScales(precision_deg=15, rho_max=16, noise_window=128)
S, maps = ast.adaptive_structure_tensor(volume, scales, mask=mask, return_maps=True)  # mask: nonzero to keep
```

| Setting | Default | Meaning |
|---|---|---|
| `precision_deg` | 15 | target angular s.d. θ of each direction under the image's noise; smaller gives larger windows |
| `rho_max` | 16 | largest window (voxels); also sets σ's range, the halo and much of the cost |
| `noise_window` | 128 | width (voxels) of the window each voxel's noise and `K` are measured in |
| `mask` / `threshold` | none | the structure to isolate (see [Masking](#masking)) |
| `chunk` | `"auto"` | tile side; `"auto"` takes the largest padded tile that fits free memory |
| `truncate` | 3 | Gaussian kernel radius in s.d. |
| `sigma_rule` | `"integrate"` | `"select"`: 0.6.1's first peak of R and a tensor at that σ; settings saved by 0.6.1 load as `"select"` |
| `scale_window` | `0` | above 0: each derivative scale s gets its own window, at most `rho_max`, so no scale is averaged over a window smaller than `scale_window` × s. ρ(x) is still the noise test's window. Needs `sigma_rule="integrate"` |
| `scale_window_rule` | `"squares"` | how that window is built: `"squares"`, √(ρ(x)² + (`scale_window` × s)²), keeps ρ(x)'s variation everywhere; `"larger"`, the larger of ρ(x) and `scale_window` × s |

Two more settings trade accuracy for speed:

- `passes` (default 2): `passes=1` stops after the first ρ and its σ (faster, less
  accurate).
- `stride` (default 1): `stride=2` or `4` evaluates the larger windows on a lattice and
  interpolates (about 1.4x faster, ρ within 0.005 in log ρ at the median, 0.08 at the 99th percentile).

Lowering `rho_max` or `noise_window` cuts the halo, the memory and the time (see
[Cost](large-volumes.md#cost)).

## Choosing θ from a tracker's tolerance

A tracker that rejects links more than α apart wrongly rejects a correct link with
probability about

$$
p \approx \exp\!\left( -\frac{\alpha^2}{2\theta^2} \right),
\qquad \text{so} \qquad
\theta = \frac{\alpha}{\sqrt{2 \ln(1/p)}}.
$$

α = 40° and p = 5% give θ ≈ 16°.

## Masking

`mask` (nonzero to keep) or `threshold` (keep `volume > threshold`) isolates a structure,
such as white matter. Gradients are those of the normalised convolution

$$
\frac{G * (m \cdot I)}{G * m},
$$

so the mask's edge is never differentiated; only kept voxels are averaged (without
renormalising, so windows grow near the edge); outside the mask the tensor is zero and
the maps NaN, and empty chunks are skipped. The noise spectrum ignores the mask; `K` uses
the kept voxels.

On I74 at 20 µm (version 0.2.x), more than 40 voxels inside a white-matter mask nothing
changed; within 5 voxels of its edge an unmasked tensor followed the edge's contrast
(direction 6° away, median). That core was not recorded; `validation/masking.py` repeats
the comparison on a core you choose.

## Saving and reusing the settings

`AdaptiveScales.as_dict()` gives the settings as a plain dict, and
`AdaptiveScales.from_dict()` builds them again:

```python
d = scales.as_dict()                 # e.g. stored as JSON beside the results
scales = ast.AdaptiveScales.from_dict(d)
```

`as_dict()` leaves out `stride` when it is 1, `scale_window` (and its rule) when it is 0,
and `sigma_rule` when it is `"select"`, so settings that earlier versions could save give
the same dict as they did then. Settings saved before 0.7.0 carry no `sigma_rule` and
load as `"select"`, the rule they ran with.
