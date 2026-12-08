# Method

## The two scales

| | What it does |
|---|---|
| **σ**, the derivative scale | The image is differentiated with Gaussian derivatives of s.d. σ. It selects the texture whose orientation is measured (the filter responds most to a period of about 2πσ). |
| **ρ**, the integration scale | The gradients' outer products are averaged with a Gaussian of s.d. ρ. Larger ρ averages away more noise and blurs more structure. |

Below, $\mathbf{S}(\sigma, \rho)$ is the structure tensor at derivative scale σ and
integration scale ρ, with eigenvalues $\lambda_1 \ge \lambda_2 \ge \lambda_3$. The
direction is the eigenvector of $\lambda_3$.

## Adaptive scales

One fixed (σ, ρ) is a compromise wherever noise and contrast vary. Adaptive scales give
each voxel the smallest window that meets a stated precision, and a derivative scale
matched to its local texture.

### ρ(x): the smallest window that reaches the target precision θ

For each ρ on the grid, the direction's angular variance is predicted as

$$
V = K(x; \sigma, \rho)\, S,
\qquad
S = \frac{\lambda_1 + \lambda_3}{(\lambda_1 - \lambda_3)^2}
  + \frac{\lambda_2 + \lambda_3}{(\lambda_2 - \lambda_3)^2}
$$

(first-order perturbation of the smallest eigenvector: large eigenvalue gaps, a
well-determined direction). ρ(x) is where V, smoothed over 2 voxels, first falls to θ²,
interpolated in log ρ; where it never does, ρ(x) is the grid's top. log ρ is then
smoothed over 2 voxels. θ is the setting `precision_deg`.

### σ: integrated over every scale, weighted by Lindeberg's response

For each σ on the grid, $R(s)$ is $s^2 |\nabla L_s|^2$ averaged over the voxel's window,
which is $s^2 \operatorname{tr} \mathbf{S}(s, \rho)$. The tensor is

$$
\frac{\sum_s s^2\, \mathbf{S}(s, \rho)}{\sum_s s^2 \operatorname{tr} \mathbf{S}(s, \rho)}
$$

over every grid scale $s$: each scale's trace-normalised tensor, weighted by its share
of R. `maps["sigma"]` is the R-weighted geometric mean of s,

$$
\sigma(x) = \exp\!\left( \frac{\sum_s R(s) \log s}{\sum_s R(s)} \right),
$$

and sets the second ρ. No scale is chosen, so nothing flips: selecting R's first peak
(0.6.1, `sigma_rule="select"`) drew sharp edges in σ where two textures meet, e.g. a
fibre bundle seen through a small window.

**The 0.6.1 rule** (`sigma_rule="select"`): σ(x) is where R first stops rising over s:
its first peak, or its first shoulder (a positive local minimum of the slope in log s);
the flattest slope where there is neither. The tensor blends the trace-normalised
tensors at the neighbouring grid (σ, ρ) bilinearly in (log σ, log ρ).

**A window per scale** (optional, `scale_window` above 0). By default every derivative
scale is averaged over ρ(x). With `scale_window` = $c$ above 0, scale $s$ gets its own
window, at most `rho_max`, so no scale is averaged over a window smaller than $c\,s$.
With `scale_window_rule="squares"` (the default)

$$
\rho_s(x) = \min\!\left( \sqrt{\rho(x)^2 + (c\, s)^2},\ \rho_{\max} \right),
$$

which keeps ρ(x)'s variation everywhere; with `"larger"`,
$\rho_s(x) = \min\!\big( \max(\rho(x),\ c\, s),\ \rho_{\max} \big)$. ρ(x) is still the
noise test's window. This needs `sigma_rule="integrate"`. See [Settings](settings.md).

### Passes

ρ at σ = 0.5; σ over that window; ρ again at each voxel's σ. Further passes change the
directions very little (see [Convergence of the passes](validation.md#convergence-of-the-passes)).

### Grids

Both grids are log-spaced at ratio √2: ρ from √2 to `rho_max`, σ from 0.5 to
`rho_max/√2`. The tensor blends between the neighbouring grid ρ in log ρ. At the default
`rho_max` of 16 the grids are:

- ρ: 1.41, 2, 2.83, 4, 5.66, 8, 11.3, 16;
- σ: 0.5, 0.71, 1, 1.41, 2, 2.83, 4, 5.66, 8, 11.3.

[`rho_grid`][adaptivest.rho_grid] and [`sigma_grid`][adaptivest.sigma_grid]
return them for any `rho_max`.

## The local noise and K

Nothing is calibrated, and nothing is sampled from elsewhere in the volume. Each voxel's
noise spectrum is measured in its own window (`noise_window`, 128 voxels): per frequency
band, the bias-corrected minimum band power over the window's 4³ sub-windows (Martin's
minimum statistics), after dividing each sub-window by its own noise level above
0.5 cycles/voxel. One draw of Gaussian noise with that spectrum is added to the image.
$K$ is the window's sum of squared angles between the clean and noisy directions over its
sum of $S$:

$$
K = \frac{\sum_{\text{window}} \theta_{\text{clean, noisy}}^2}{\sum_{\text{window}} S}.
$$

`maps["noise"]` is the noise's share of the gradient power at σ 0.5.

The estimate is the power common to every sub-window. Against LADAF-2021-17's medium (an
independent noise reference) version 0.2.1 read 0.88–0.98 of the true gradient noise in pure medium, within about 5% above
0.55 cycles/voxel, and 2.6× too high in dense deep grey matter, where texture fills every
sub-window (that run's script was not kept; `validation/noise_reference.py` repeats the check). A regular fibre array is counted as noise
entirely. See [Limitations](limitations.md).
