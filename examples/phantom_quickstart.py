"""Fixed against adaptive scales on a synthetic fibre phantom, on the CPU, with nothing to download.

    python examples/phantom_quickstart.py [--png out.png] [--full]

The phantom (64^3): parallel cylinders of diameter 4 voxels on a square lattice of period 8 (a line
pair), running along a known oblique direction, contrast 1, in white Gaussian noise whose s.d. is
0.5 in the left half (x < 32) and 2.0 in the right half. The script computes

- a fixed-scale structure tensor (sigma 1, rho 3: one window everywhere), and
- the adaptive tensor (each voxel's own sigma and rho, the noise measured in its own window),

then prints, for each half, the median angle between each method's direction and the true fibre
direction, and the ranges of the adaptive rho and sigma. Voxels within 8 of the volume's faces and
of the boundary between the halves are left out of the statistics.

By default the adaptive settings are reduced to keep the run short on a CPU (under 3 minutes
with 4 threads): `rho_max=8` and `noise_window=32` (the package defaults are 16 and 128; their
halo of 166 voxels makes the padded tile 396^3 for this 64^3 volume, which takes far longer on a
CPU). `--full` uses the defaults.

What to expect (adaptiveST 0.7.0 on 4 threads of an AMD Threadripper PRO 3975WX: fixed 0.5 s,
adaptive 168 s, 2 min 49 s in all; the numbers may differ slightly with the library versions):

    region                fixed σ1 ρ3   adaptive   adaptive ρ (10-90%)   adaptive σ (10-90%)
    left (noise 0.5)            1.31°      1.87°    2.55 (2.17-2.91)       0.91 (0.89-0.92)
    right (noise 2)            13.93°     10.86°    6.58 (5.05-7.84)       0.73 (0.71-0.74)

The adaptive windows are about 2.5 times larger in the noisy half, where its direction error is
lower than the fixed window's; in the quiet half it takes a smaller window than the fixed rho 3
(it takes the smallest window that meets its precision target, 15 degrees, not the most precise
one), so its error there is a little higher. In the noisy half the adaptive rho is capped by
rho_max 8 here; with the defaults (rho_max 16) it would grow further. Beyond the volume's faces the
package repeats the face's voxels (edge padding), which makes streaks normal to each face; both
methods read those as fibres near the faces (the red and green rims in the figure), and the
adaptive windows shrink towards the faces. The statistics leave out 8 voxels at each face.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import adaptivest as ast

N = 64
D = 4.0  # cylinder diameter (voxels); period 2 D
NOISE = (0.5, 2.0)  # noise s.d. in the left and right halves (contrast 1)
U = np.array([0.6, 0.48, 0.64]) / np.linalg.norm([0.6, 0.48, 0.64])  # fibre direction (z, y, x)


def phantom(n=N, d=D, u=U, seed=0):
    """Cylinders of diameter d on a square lattice of period 2d, along u; intensity 10 + 1 inside."""
    a = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(u, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    p = 2.0 * d
    z, y, x = np.meshgrid(*(np.arange(n, dtype=np.float64) - n / 2,) * 3, indexing="ij")
    pa = e1[0] * z + e1[1] * y + e1[2] * x
    pb = e2[0] * z + e2[1] * y + e2[2] * x
    da, db = pa - p * np.round(pa / p), pb - p * np.round(pb / p)
    clean = 10.0 + np.clip(d / 2 - np.sqrt(da * da + db * db) + 0.5, 0.0, 1.0)
    sd = np.where(np.arange(n)[None, None, :] < n // 2, NOISE[0], NOISE[1])
    noisy = clean + sd * np.random.default_rng(seed).standard_normal((n, n, n))
    return noisy.astype(np.float32)


def angle_to(u, direction):
    """Angle (degrees) between the axis u and each direction (3, ...), sign-free."""
    c = np.abs(np.tensordot(u, np.asarray(direction, dtype=np.float64), axes=(0, 0)))
    return np.degrees(np.arccos(np.clip(c, 0.0, 1.0)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--png", help="save a figure (needs matplotlib)")
    p.add_argument("--full", action="store_true", help="the package's default settings (slow on a CPU)")
    a = p.parse_args()

    vol = phantom()
    scales = ast.AdaptiveScales() if a.full else ast.AdaptiveScales(rho_max=8.0, noise_window=32.0)
    print(f"adaptiveST {ast.__version__}; phantom {N}^3, d {D:g}, noise s.d. {NOISE[0]} | {NOISE[1]} (left | right)")
    print(f"adaptive settings: {scales.as_dict()} (halo {scales.halo()} voxels)")

    t = time.time()
    fixed = ast.eigen(ast.structure_tensor(vol, sigma=1.0, rho=3.0, gpu=False))
    t_fixed = time.time() - t
    t = time.time()
    S, maps = ast.adaptive_structure_tensor(vol, scales, chunk=None, gpu=False, return_maps=True)
    adapt = ast.eigen(S)
    t_adapt = time.time() - t
    print(f"fixed tensor {t_fixed:.1f} s, adaptive tensor {t_adapt:.1f} s")

    m = 8  # margin left out: the volume's faces and the boundary between the halves
    inner = np.zeros(vol.shape, bool)
    inner[m:-m, m:-m, m:-m] = True
    x = np.arange(N)[None, None, :]
    halves = {f"left (noise {NOISE[0]:g})": inner & (x < N // 2 - m), f"right (noise {NOISE[1]:g})": inner & (x >= N // 2 + m)}
    err_f, err_a = angle_to(U, fixed["direction"]), angle_to(U, adapt["direction"])
    print(f"\n{'region':20s} {'fixed σ1 ρ3':>12s} {'adaptive':>10s}   adaptive ρ (10-90%)   adaptive σ (10-90%)")
    for name, sel in halves.items():
        r10, r90 = np.percentile(maps["rho"][sel], [10, 90])
        s10, s90 = np.percentile(maps["sigma"][sel], [10, 90])
        print(f"{name:20s} {np.median(err_f[sel]):11.2f}° {np.median(err_a[sel]):9.2f}°   "
              f"{np.median(maps['rho'][sel]):5.2f} ({r10:.2f}-{r90:.2f})      "
              f"{np.median(maps['sigma'][sel]):5.2f} ({s10:.2f}-{s90:.2f})")
    print("(median angle between each method's direction and the true fibre direction)")

    if a.png:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib is not installed: no figure")
            return
        k = N // 2
        fig, ax = plt.subplots(1, 5, figsize=(17, 3.6))
        ax[0].imshow(vol[k], cmap="gray")
        ax[0].set_title("image (centre z plane)")
        ax[1].imshow(ast.dec(fixed["direction"][:, k]))
        ax[1].set_title("DEC, fixed σ 1, ρ 3")
        ax[2].imshow(ast.dec(adapt["direction"][:, k]))
        ax[2].set_title("DEC, adaptive")
        for i, (key, lab) in enumerate((("rho", "ρ(x), voxels"), ("sigma", "σ(x), voxels")), start=3):
            h = ax[i].imshow(maps[key][k])
            ax[i].set_title(lab)
            plt.colorbar(h, ax=ax[i], fraction=0.046)
        for x_ in ax:
            x_.set_xticks([])
            x_.set_yticks([])
        fig.tight_layout()
        fig.savefig(a.png, dpi=90)
        print("written", a.png)


if __name__ == "__main__":
    main()
