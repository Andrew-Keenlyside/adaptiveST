# Validation

This page summarises the README's results: line-pair phantoms with known directions,
five native-resolution datasets, the convergence of the scale passes and the noise
estimate. See also the [`validation/` folder](https://github.com/Andrew-Keenlyside/adaptiveST/tree/main/validation)
in the repository and its README.

## Line-pair phantoms

![adaptiveST 0.7.0 on line-pair phantoms](phantoms.png)

*Parallel cylinders of diameter d separated by gaps of d (period 2d), contrast 1, in white
noise. **a–d** the phantoms (shown along the image axes; in the runs the fibre direction and
lattice rotation are random): across and along the fibres at d 4, across at d 8, and d 4
with noise s.d. 0.58. **e–l** 12 diameters × 12 noise levels × 6 replicates, each with
its own fibre direction, lattice rotation, phase and noise draw; the median over each 32³
core, geometric mean over replicates and 95% CI. e–h against diameter, i–l against noise.
**e,i** σ; **f,j** ρ; **g,k** direction error; **h,l** estimated / true noise share.
Dashed: in e,i the σ predicted from the noise-free phantom's response plus noise² × the
filters' response to white noise (calculated); in g,k the same replicates without noise.
Open markers: ρ ≥ 6, where a 32³ core holds few independent windows. Grey band: period
≤ 2.5 voxels.*

- **σ is what the integration predicts**, within 0.5% at 133 of 144 points (median 0.2%, at most
  1.6%; dashed under the solid lines in e and i). It is not period/2π: the R-weighted mean of a single sinusoid
  on this grid is 0.8–1.7 × period/2π, and noise pulls weight to the finest scales.
- **At low noise the error is close to the phantom's own floor**: the same replicates without
  noise give nearly the same error (for d ≥ 4, 0.04–0.12° without noise against 0.06–0.13°
  with it; 0.5–1° at d 2). Near the sampling limit (d ≤ 1.25) nothing reads the lattice.
- **Scatter at high noise is the test, not the method**: once ρ ≥ 6 a 32³ core holds about
  one independent window, so each replicate is one draw.

Against 0.6.1 on the same 864 phantoms (same seeds), the integrated tensor's median
direction error is 1.11× lower (geometric mean) and lower in 460. Thick fibres gain most:
1.36× lower for d ≥ 3.5 (lower in 279 of 360), 2.2× at noise s.d. ≥ 1 (e.g. 17° → 4.0° at
d 8, noise 4). Thin fibres (d 1.5–3) lose 1.14×, at low and high noise alike (14° → 21° at
d 1.5, noise 4; 0.13° → 0.22° at d 3, noise 0.02).

## Five native-resolution datasets

![Adaptive scales on five datasets, and convergence of the scale passes](local_noise.png)

*a–g: default settings (adaptiveST 0.7.0) on 128³ cores, each computed with 166 voxels of
real tissue around it; the centre (z, y) plane of each core. Rows: S-21-46 (human, HiP-CT)
at 20 µm, a cortex core across the grey/white boundary and a deep-brain core; macaque at
7 µm and mouse at 1.7 µm, both in the subthalamic region; I74 (human) at 0.85 µm.
**a** image; **b** share of the σ 0.5 gradient power the local noise model calls noise;
**c** ρ(x); **d** σ(x), the R-weighted geometric mean of the grid scales; **e** direction,
DEC (R = |x|, G = |y|, B = |z|) with adaptive scales; **f** DEC at one fixed σ and ρ per
core, the adaptive means (inset); **g** **e** weighted by intensity. h–j: how far each
further scale pass moves the directions (see [Convergence of the passes](#convergence-of-the-passes)).*

| | noise share (5–95%) | ρ median (10–90%) | σ median | at `rho_max` |
|---|---|---|---|---|
| S-21-46 20 µm, cortex | 0.70–0.95 | 10.6 (4.6–15.6) | 2.39 | 4% |
| S-21-46 20 µm, deep brain | 0.52–0.92 | 5.5 (3.0–9.7) | 1.26 | 0% |
| Macaque 7 µm | 0.79–0.96 | 10.3 (4.2–15.9) | 1.21 | 8% |
| Mouse 1.7 µm | 0.60–0.81 | 4.7 (2.8–7.8) | 1.29 | 0% |
| I74 0.85 µm | 0.54–0.72 | 7.4 (3.8–13.6) | 1.74 | 1% |

- **σ and ρ are smooth maps.** ρ follows contrast (4.7 median in the mouse, about 10 in
  the macaque and the human cortex); σ stays near 1.2–1.3, higher at 0.85 µm (1.7).
- **Adaptive directions are more coherent than fixed ones** at the same mean scales:
  compare the two DEC columns.
- **σ rises at sharp tissue interfaces** (the yellow band at the grey/white boundary,
  σ up to 5.7): a step edge has the same R at every scale, so the coarse scales share the
  weight and the tensor there follows the boundary.

## Convergence of the passes

*Panels h–j of the [five-dataset figure](#five-native-resolution-datasets), measured with
0.6.0 (σ selected). Angle each update moves the directions over a 128³ core with 192 voxels
around it, for six iterations of the chain `(0.5, ρ₀) → (σ₀, ρ₀) → (σ₀, ρ₁) → (σ₁, ρ₁) → …`:
h median, i 90th and j 99th percentile (solid: ρ updates; dashed: σ updates; shaded: what
the default computes). Macaque STN at 7 µm and mouse STN at 1.7 µm (the cores of rows 3
and 4) and human I74 deep brain at 20 µm. Not yet measured with the integrated σ.*

The first σ and ρ updates move directions by a median 3–4° and 0.5–1.4°; every later update moves them by under 0.03°. At the median the second update is 80–350
times smaller than the first (30–80 times at the 90th percentile). On I74, 0.4% of
voxels keep moving by more than 1° per pass, alternating between two states.

## The noise estimate

Against LADAF-2021-17's medium (an independent noise reference) the local noise estimate of version 0.2.1 read 0.88–0.98 of the true gradient noise in pure
medium, within about 5% above 0.55 cycles/voxel, and 2.6× too high in dense deep grey matter,
where texture fills every sub-window. That run's script was not kept;
`validation/noise_reference.py` repeats the check. See [The local noise and K](method.md#the-local-noise-and-k).
