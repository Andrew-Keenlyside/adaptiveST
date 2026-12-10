"""Line-pair phantoms: the README's phantom figure and its comparison with 0.6.1.

Parallel cylinders of diameter d on a square lattice of period 2d (a line of d, a gap of d), contrast
1 (intensity 10 + 1 inside, a 1-voxel ramp), in white Gaussian noise of s.d. `noise`. Each
(diameter, noise) point is run REPS times; each replicate has its own fibre direction (uniform on
the sphere), lattice rotation about it, lattice phase and noise draw, all from one seed,
``hash((round(100 d), round(1e4 noise), rep)) % 2**32``. The maps and the tensor are taken over a 32^3
core computed with the package halo (166 voxels at the defaults) of phantom around it; each
replicate records the medians over its core.

Subcommands (each writes or reads JSON / JSONL):

    run      the sweep (12 diameters x 12 noise levels x 6 replicates = 864 runs; resumable)
    theory   the predicted integrated sigma (dashed lines in e, i)
    clean    the same replicates without noise (dashed lines in g, k)
    summary  the README's numbers about one sweep (sigma against the prediction, the noise-free floor)
    compare  the README's paired comparison of two sweeps (0.7.0 against 0.6.1, same seeds)
    plot     the README figure (docs/phantoms.png)

Reproduce the README (about 1.5-2 h per sweep on an RTX A6000; far longer on a CPU):

    python validation/phantoms.py run --out runs/reps_070.jsonl                       # 0.7.0 defaults
    python validation/phantoms.py run --out runs/reps_061.jsonl --sigma-rule select   # 0.6.1's rule
    python validation/phantoms.py theory --runs runs/reps_070.jsonl --out runs/sigma_theory.json
    python validation/phantoms.py clean  --runs runs/reps_070.jsonl --out runs/clean_bias.jsonl
    python validation/phantoms.py summary --runs runs/reps_070.jsonl --theory runs/sigma_theory.json \
        --clean runs/clean_bias.jsonl
    python validation/phantoms.py compare --new runs/reps_070.jsonl --base runs/reps_061.jsonl
    python validation/phantoms.py plot --runs runs/reps_070.jsonl --theory runs/sigma_theory.json \
        --clean runs/clean_bias.jsonl --out runs/phantoms.png

The README's own records are in validation/reference/ (reps_070.jsonl, reps_061.jsonl,
sigma_theory.json, clean_bias.jsonl): `summary`, `compare` and `plot` run on them in seconds.

Smoke test (2 replicates of 3 x 3 points of the same grid and seeds):

    python validation/phantoms.py run --quick --out /tmp/reps_quick.jsonl

Noise draws: the phantom's noise comes from the array module's generator (cupy on the GPU, numpy on
the CPU), as in the README runs, which used the GPU. A CPU run draws different noise from the same
seeds, so its numbers agree with the README statistically, not to the digit. The direction, lattice
and phase come from numpy and are the same on both.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C  # noqa: E402

CORE = 32
DIAMETERS = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0]
NOISES = [float(f"{v:.4g}") for v in np.geomspace(0.02, 4.0, 12)]
REPS = 6
QUICK_DIAMETERS = [2.0, 4.0, 8.0]
QUICK_NOISES = [NOISES[2], NOISES[7], NOISES[10]]  # 0.05241, 0.5825, 2.471: points of the full grid
QUICK_REPS = 2


def seed_of(d, noise, rep) -> int:
    """The replicate's seed (Python's tuple-of-int hash is fixed across runs and platforms since 3.8)."""
    return hash((round(d * 100), round(noise * 1e4), rep)) % 2**32


def scales_from(args):
    from adaptivest import AdaptiveScales

    kw = dict(sigma_rule=args.sigma_rule)
    if args.rho_max is not None:
        kw["rho_max"] = args.rho_max
    if args.noise_window is not None:
        kw["noise_window"] = args.noise_window
    return AdaptiveScales(**kw)


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def run_one(d, noise, rep, sc, xp, gf, core=CORE):
    import adaptivest
    from adaptivest.adaptive import SIGMA0, _free, _gradients, adaptive_tensor_block

    seed = seed_of(d, noise, rep)
    rng = np.random.default_rng(seed)
    u, e1, e2 = C.random_frame(rng)
    phase = rng.uniform(0, 1, 2)
    H = sc.halo()
    n = core + 2 * H
    clean = C.line_pair_phantom(n, d, e1, e2, phase, xp)
    nz = (noise * xp.random.default_rng(seed).standard_normal(clean.shape, dtype=xp.float32)).astype(xp.float32)
    vol = clean + nz
    del clean
    sl = (slice(H, H + core),) * 3

    def gp(v):  # gradient power at SIGMA0 over the core
        return sum(g * g for g in _gradients(v, SIGMA0, sc.truncate, gf, xp))[sl].mean()

    true_share = float(gp(nz) / gp(vol))
    del nz
    _free(xp)
    maps = {}
    S = adaptive_tensor_block(vol, sc, gaussian_filter=gf, tensor_dtype=xp.float32, xp=xp, maps=maps, margin=H)
    e = adaptivest.eigen(C.to_host(S[(slice(None),) + sl]))
    ang = C.axis_angle_deg(u, e["direction"])
    out = dict(diameter=d, noise=noise, rep=rep, seed=int(seed), u=u.tolist(), true_noise_share=true_share)
    for k, name in (("sigma", "sigma"), ("rho", "rho"), ("noise", "noise_share")):
        out[name] = float(np.median(C.to_host(maps[k][sl])))
    out["rho_at_max"] = float(np.mean(C.to_host(maps["rho"][sl]) >= sc.rho_max * 0.999))
    out["angle_median"] = float(np.median(ang))
    out["angle_p90"] = float(np.percentile(ang, 90))
    del vol, S, maps
    _free(xp)
    return out


def cmd_run(args):
    xp, gf = C.setup_backend(args)
    sc = scales_from(args)
    diam = args.diameters or (QUICK_DIAMETERS if args.quick else DIAMETERS)
    noises = args.noises or (QUICK_NOISES if args.quick else NOISES)
    reps = args.reps or (QUICK_REPS if args.quick else REPS)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["diameter"], r["noise"], r["rep"]) for r in C.read_jsonl(out)} if out.exists() else set()
    todo = [(d, s, k) for k in range(reps) for d in diam for s in noises if (d, s, k) not in done]
    C.log("versions", C.versions(), "device", C.device_name(xp))
    C.log("settings", sc.as_dict(), "halo", sc.halo(), "core", args.core, "points", len(diam) * len(noises),
          "reps", reps, "to do", len(todo), "->", out)
    t0 = time.time()
    for i, (d, s, k) in enumerate(todo):
        t = time.time()
        r = run_one(d, s, k, sc, xp, gf, core=args.core)
        r["seconds"] = round(time.time() - t, 1)
        r["sigma_rule"] = sc.sigma_rule
        with open(out, "a") as f:
            f.write(json.dumps(r) + "\n")
        el = time.time() - t0
        C.log(f"{i + 1}/{len(todo)} d {d} noise {s} rep {k}: sigma {r['sigma']:.3f} rho {r['rho']:.2f} "
              f"angle {r['angle_median']:.2f} deg  {r['seconds']} s; eta {el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min")


# ---------------------------------------------------------------------------
# theory: the predicted integrated sigma
# ---------------------------------------------------------------------------


def cmd_theory(args):
    """sigma = exp(sum_s R(s) log s / sum_s R(s)) with R(s) = s^2 |grad L_s|^2 over a window. The phantom is
    stationary and the noise independent of it, so E R(s) = Ec(s) + noise^2 En(s): Ec from the noise-free
    phantom (the lowest-noise replicates' own frames and phases), En from unit white noise, both through
    the package's own discrete filters. Also: the same for a pure sinusoid of the line-pair period."""
    from adaptivest import AdaptiveScales
    from adaptivest.adaptive import _gradients

    xp, gf = C.setup_backend(args)
    sc = AdaptiveScales()
    G = np.asarray(sc.sigma_grid)
    n, c = args.n, args.window
    sl = (slice((n - c) // 2, (n + c) // 2),) * 3

    def energy(vol):
        out = []
        for s in G:
            g = _gradients(vol, s, sc.truncate, gf, xp)
            out.append(float((s * s) * sum((x * x)[sl].mean() for x in g)))
        return np.array(out)

    En = energy(xp.random.default_rng(1).standard_normal((n, n, n), dtype=xp.float32))
    rows = C.read_jsonl(args.runs)
    diam = sorted({r["diameter"] for r in rows})
    noises = sorted({r["noise"] for r in rows})
    Ec, sd, sine = {}, {}, {}
    for d in diam:
        es, ss = [], []
        for r in [r for r in rows if r["diameter"] == d and r["noise"] == noises[0]]:
            rng = np.random.default_rng(r["seed"])
            u, e1, e2 = C.random_frame(rng)
            phase = rng.uniform(0, 1, 2)
            vol = C.line_pair_phantom(n, d, e1, e2, phase, xp)
            es.append(energy(vol))
            ss.append(float(vol[sl].std()))
        Ec[d], sd[d] = np.mean(es, 0), float(np.mean(ss))
        z, y, x = (xp.arange(n, dtype=xp.float32) - n / 2 for _ in range(3))
        k = 2 * math.pi / (2 * d) * np.array([0.48, 0.6, 0.64]) / np.linalg.norm([0.48, 0.6, 0.64])
        sine[d] = energy(xp.sin(k[0] * z[:, None, None] + k[1] * y[None, :, None] + k[2] * x[None, None, :]))
        C.log("d", d, "contrast s.d.", round(sd[d], 4))
    lg = np.log(G)

    def pred(R):
        return float(np.exp((R * lg).sum() / R.sum()))

    noise_all = NOISES if not args.only_run_noises else noises
    out = dict(grid=G.tolist(), En=En.tolist(), Ec={str(d): Ec[d].tolist() for d in Ec}, contrast_sd={str(d): v for d, v in sd.items()},
               sigma_pred={str(d): {str(s): pred(Ec[d] + s * s * En) for s in sorted(set(noise_all) | set(noises))} for d in Ec},
               sigma_sine={str(d): pred(sine[d]) for d in sine})
    C.write_json(args.out, out)
    C.log("written", args.out)


# ---------------------------------------------------------------------------
# clean: the noise-free floor
# ---------------------------------------------------------------------------


def cmd_clean(args):
    import adaptivest
    from adaptivest.adaptive import _free, adaptive_tensor_block

    xp, gf = C.setup_backend(args)
    sc = scales_from(args)
    H = sc.halo()
    n = args.core + 2 * H
    sl = (slice(H, H + args.core),) * 3
    rows = C.read_jsonl(args.runs)
    low = min(r["noise"] for r in rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as out:
        for r in [r for r in rows if r["noise"] == low]:
            rng = np.random.default_rng(r["seed"])
            u, e1, e2 = C.random_frame(rng)
            phase = rng.uniform(0, 1, 2)
            vol = C.line_pair_phantom(n, r["diameter"], e1, e2, phase, xp)
            maps = {}
            S = adaptive_tensor_block(vol, sc, gaussian_filter=gf, tensor_dtype=xp.float32, xp=xp, maps=maps, margin=H)
            e = adaptivest.eigen(C.to_host(S[(slice(None),) + sl]))
            ang = C.axis_angle_deg(u, e["direction"])
            rec = dict(diameter=r["diameter"], noise=r["noise"], rep=r["rep"], u=u.tolist(), e1=e1.tolist(),
                       clean_angle_median=float(np.median(ang)), noisy_angle_median=r["angle_median"],
                       clean_rho=float(np.median(C.to_host(maps["rho"][sl]))), noisy_rho=r["rho"])
            out.write(json.dumps(rec) + "\n")
            out.flush()
            C.log("d", rec["diameter"], "rep", rec["rep"], "clean", round(rec["clean_angle_median"], 3),
                  "noisy", round(rec["noisy_angle_median"], 3))
            del vol, S, maps
            _free(xp)
    C.log("written", args.out)


# ---------------------------------------------------------------------------
# summary and compare: the README's numbers
# ---------------------------------------------------------------------------


def by_point(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r["diameter"], r["noise"])].append(r)
    return by


def cmd_summary(args):
    rows = C.read_jsonl(args.runs)
    by = by_point(rows)
    print(f"{len(rows)} replicates, {len(by)} points, {min(len(v) for v in by.values())}+ per point")
    if args.theory:
        T = json.load(open(args.theory))
        dev = []
        for (d, s), rs in sorted(by.items()):
            p = T["sigma_pred"].get(str(d), {}).get(str(s))
            if p is None:
                continue
            dev.append((abs(C.gmean([r["sigma"] for r in rs]) / p - 1), d, s))
        dev = np.array([x[0] for x in dev]), dev
        worst = max(dev[1])
        print("\nsigma against the prediction (README: 'within 0.5% at every point'):")
        print(f"  |measured / predicted - 1|: median {100 * np.median(dev[0]):.2f}%, max {100 * worst[0]:.2f}% "
              f"(d {worst[1]}, noise {worst[2]}); points above 0.5%: {(dev[0] > 0.005).sum()} of {len(dev[0])}")
        ratio = {float(d): v / (2 * float(d) / (2 * math.pi)) for d, v in T["sigma_sine"].items()}
        print("  sinusoid of the line-pair period: integrated sigma / (period / 2 pi) = "
              f"{min(ratio.values()):.2f}-{max(ratio.values()):.2f} (README: 0.8-1.7)")
    if args.clean:
        cl = C.read_jsonl(args.clean)
        a = np.array([c["clean_angle_median"] for c in cl])
        b = np.array([c["noisy_angle_median"] for c in cl])
        d = np.array([c["diameter"] for c in cl])
        print(f"\nnoise-free floor (README: 0.04-0.12 deg for d >= 4, 0.5-1 deg at d 2), noise {cl[0]['noise']}:")
        for name, m in (("d >= 4", d >= 4), ("d = 2", d == 2)):
            if m.any():
                print(f"  {name}: noise-free {a[m].min():.3f}-{a[m].max():.3f} deg; with noise {b[m].min():.3f}-{b[m].max():.3f}")
        print(f"  replicate by replicate: correlation of log errors {np.corrcoef(np.log(a), np.log(b))[0, 1]:.4f}, "
              f"largest difference {np.abs(a - b)[d >= 2].max():.3f} deg (d >= 2)")
    low = min(s for _, s in by)
    est = {d: np.median([r["noise_share"] for r in rs]) for (d, s), rs in by.items() if s == low}
    true = {d: np.median([r["true_noise_share"] for r in rs]) for (d, s), rs in by.items() if s == low}
    print(f"\nnoise share at noise {low} (README: 'a regular fibre array is counted as noise entirely'):")
    print(f"  estimated {min(est.values()):.3f}-{max(est.values()):.3f} (median over each point's replicates), "
          f"true {min(true.values()):.4f}-{max(true.values()):.4f}")
    big = [(d, s) for (d, s), rs in by.items() if np.median([r["rho"] for r in rs]) >= 6]
    print(f"\npoints with median rho >= 6 (open markers): {len(big)}")
    small = [rs for (d, s), rs in by.items() if d <= 1.25]
    if small:
        print(f"d <= 1.25: median direction error {np.median([r['angle_median'] for rs in small for r in rs]):.1f} deg")


def cmd_compare(args):
    new = {(r["diameter"], r["noise"], r["rep"]): r for r in C.read_jsonl(args.new)}
    base = {(r["diameter"], r["noise"], r["rep"]): r for r in C.read_jsonl(args.base)}
    keys = sorted(set(new) & set(base))
    same_seed = all(new[k]["seed"] == base[k]["seed"] for k in keys)
    print(f"{len(keys)} paired replicates; same seeds: {same_seed}")

    def paired(f, label, readme):
        ks = [k for k in keys if f(k)]
        lr = np.array([math.log(base[k]["angle_median"] / new[k]["angle_median"]) for k in ks])
        if not len(lr):
            return
        g = math.exp(lr.mean())
        word = f"{g:.2f}x lower" if g >= 1 else f"{1 / g:.2f}x higher"
        print(f"  {label:32s} new error {word} (geometric mean), lower in {(lr > 0).sum()} of {len(lr)}   [README: {readme}]")

    print("median direction error, new against base:")
    paired(lambda k: True, "all", "1.11x lower, in 460 of 864")
    paired(lambda k: k[0] >= 3.5, "d >= 3.5", "1.36x lower, in 279 of 360")
    paired(lambda k: k[0] >= 3.5 and k[1] >= 1, "d >= 3.5, noise s.d. >= 1", "2.2x lower")
    paired(lambda k: 1.5 <= k[0] <= 3, "d 1.5-3", "1.14x higher")

    def point(d, s):
        ks = [k for k in keys if k[0] == d and k[1] == s]
        if ks:
            print(f"  d {d:g}, noise {s:g}: {C.gmean([base[k]['angle_median'] for k in ks]):.3g} -> "
                  f"{C.gmean([new[k]['angle_median'] for k in ks]):.3g} deg (geometric mean of {len(ks)})")

    print("examples [README: 17 -> 4.0 at d 8, noise 4; 14 -> 21 at d 1.5, noise 4; 0.13 -> 0.22 at d 3, noise 0.02]:")
    for d, s in ((8.0, 4.0), (1.5, 4.0), (3.0, 0.02)):
        point(d, s)


# ---------------------------------------------------------------------------
# plot: the README figure
# ---------------------------------------------------------------------------


def cmd_plot(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats

    rows = C.read_jsonl(args.runs)
    for r in rows:
        r["share_ratio"] = r["noise_share"] / r["true_noise_share"]
    T = json.load(open(args.theory)) if args.theory else None
    clean = {}
    if args.clean:
        cl = defaultdict(list)
        for c in C.read_jsonl(args.clean):
            cl[c["diameter"]].append(math.log(c["clean_angle_median"]))
        clean = {d: math.exp(np.mean(v)) for d, v in cl.items()}
    D = sorted({r["diameter"] for r in rows})
    N = sorted({r["noise"] for r in rows})
    by = by_point(rows)

    def summary(key, d, s):
        v = np.log([max(r[key], 1e-6) for r in by[(d, s)]])
        if len(v) == 0:
            return np.nan, np.nan, np.nan
        m = v.mean()
        if len(v) < 2:
            return math.exp(m), np.nan, np.nan
        h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
        return math.exp(m), math.exp(m - h), math.exp(m + h)

    def theory(key, d, s):
        if key == "sigma" and T is not None:
            return T["sigma_pred"].get(str(d), {}).get(str(s), np.nan)
        if key == "angle_median":
            return clean.get(d, np.nan)
        return np.nan

    INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e8e7e3"
    BLUES = ["#9ec5f4", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
                         "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.major.size": 2, "ytick.major.size": 2, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42,
                         "svg.fonttype": "none"})
    COLS = [("sigma", "σ (voxels)"), ("rho", "ρ (voxels)"), ("angle_median", "Direction error (°)"),
            ("share_ratio", "Noise share ratio")]
    YT = {"sigma": [0.5, 1, 2], "rho": [1, 2, 5, 10], "angle_median": [0.1, 1, 10, 100], "share_ratio": [1, 10, 100]}
    noise_lines = N[::2]
    diam_lines = [d for d in (1.5, 2.0, 3.0, 4.0, 6.0, 8.0) if d in D] or D
    oranges = [plt.cm.Oranges(v) for v in np.linspace(0.35, 1.0, len(diam_lines))]

    W = 7.2  # 183 mm
    ML, MR, MT, MB = 0.38, 1.12, 0.20, 0.50
    GX, GY = 0.58, 0.42
    AW = AH = (W - ML - MR - 3 * GX) / 4
    GI = 0.24
    Hh = MT + MB + GY + GI + 3 * AH
    YLAB = 0.27
    fig = plt.figure(figsize=(W, Hh))
    axes = np.array([[fig.add_axes([(ML + j * (AW + GX)) / W, (MB + (1 - i) * (AH + GY)) / Hh, AW / W, AH / Hh])
                      for j in range(4)] for i in range(2)])
    iaxes = [fig.add_axes([(ML + j * (AW + GX)) / W, (MB + 2 * AH + GY + GI) / Hh, AW / W, AH / Hh]) for j in range(4)]

    # Row a-d: the generator's own output, fibres along z and the lattice on y and x for display
    NV, t = 48, 0.0
    E1, E2 = np.array([0.0, math.cos(t), math.sin(t)]), np.array([0.0, -math.sin(t), math.cos(t)])

    def vol(d, noise=0.0, seed=0):
        v = C.line_pair_phantom(NV, d, E1, E2, (0.0, 0.0), np)
        return v + noise * np.random.default_rng(seed).standard_normal(v.shape).astype(np.float32) if noise else v

    def stretch(a, noise):
        if not noise:
            return np.clip(a - 10.0, 0, 1)
        m, sd = a.mean(), a.std()
        return np.clip((a - (m - 2.5 * sd)) / (5 * sd), 0, 1)

    c = NV // 2
    imgs = [(stretch(vol(4)[c], 0), "Across fibres, d = 4"), (stretch(vol(4)[:, :, c], 0), "Along fibres, d = 4"),
            (stretch(vol(8)[c], 0), "Across fibres, d = 8"), (stretch(vol(4, 0.583, 1)[c], 0.583), "d = 4, noise s.d. 0.58")]
    for ax, (a, title) in zip(iaxes, imgs):
        ax.imshow(a, cmap="gray", vmin=0, vmax=1, interpolation="nearest", origin="lower")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, fontsize=6.5, loc="left", pad=3)
    iaxes[0].plot([2.5, 12.5], [2.5, 2.5], color="white", lw=1.2)
    iaxes[0].text(2.5, 4, "10 voxels", color="white", fontsize=5.5, ha="left", va="bottom",
                  bbox=dict(facecolor="black", alpha=0.6, lw=0, pad=1))
    for row, (xs, lines, colours, xlabel, ltitle, key_of) in enumerate((
            (D, noise_lines, BLUES, "Fibre diameter d (voxels)", "Noise s.d.", lambda x, v: (x, v)),
            (N, diam_lines, oranges, "Noise s.d. (contrast 1)", "Diameter (voxels)", lambda x, v: (v, x)))):
        for cidx, (key, ylabel) in enumerate(COLS):
            ax = axes[row, cidx]
            if row == 0:
                ax.axvspan(0.9, 1.37, color="#d9d8d4", alpha=0.5, lw=0, zorder=0)
            for line_value, col in zip(lines, colours):
                pts = [key_of(x, line_value) for x in xs]
                s = np.array([summary(key, *p) for p in pts])
                one = np.array([bool(by[p]) and np.median([r["rho"] for r in by[p]]) >= 6 for p in pts])
                ax.fill_between(xs, s[:, 1], s[:, 2], color=col, alpha=0.2, lw=0)
                ax.plot(xs, s[:, 0], "-", color=col, lw=0.9, label=f"{line_value:.2g}")
                ax.plot(np.array(xs)[~one], s[~one, 0], "o", color=col, ms=1.8)
                ax.plot(np.array(xs)[one], s[one, 0], "o", mfc="white", mec=col, mew=0.6, ms=2.4)
                th = np.array([theory(key, *p) for p in pts], dtype=float)
                if np.isfinite(th).any():
                    ax.plot(xs, th, "--", color=col, lw=0.6, alpha=0.9, dashes=(3, 2))
            if key == "sigma":
                ax.axhline(0.5, color=MUTED, lw=0.5, ls=":")
            if key == "rho":
                for v in (math.sqrt(2), 16):
                    ax.axhline(v, color=MUTED, lw=0.5, ls=":")
                ax.axhline(6, color=MUTED, lw=0.5, ls="-.", alpha=0.6)
            if key == "angle_median":
                ax.axhline(15, color=MUTED, lw=0.5, ls=":")
                ax.text(xs[-1], 15, "target 15° ", va="bottom", ha="right", fontsize=5.5, color=MUTED)
            if key == "share_ratio":
                ax.axhline(1, color=MUTED, lw=0.5, ls=":")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{x:.2g}" if (row == 1 or x in (1, 1.5, 2, 3, 4, 6, 8)) else "" for x in xs],
                               rotation=0 if row == 0 else 90)
            ax.set_xlim(xs[0] / 1.1, xs[-1] * 1.1)
            ax.minorticks_off()
            ax.set_yticks(YT[key])
            ax.set_yticklabels([f"{v:g}" for v in YT[key]])
            ax.grid(color=GRID, lw=0.4)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.yaxis.set_label_coords(-YLAB / AW, 0.5)
            ax.yaxis.label.set_verticalalignment("center")
        h, lab = axes[row, 0].get_legend_handles_labels()
        if row == 0:
            h += [plt.Line2D([], [], color=MUTED, lw=0, marker="o", mfc="white", mec=MUTED, mew=0.6, ms=2.4),
                  plt.matplotlib.patches.Patch(color="#d9d8d4", alpha=0.5)]
            lab += ["ρ ≥ 6", "Period ≤ 2.5 voxels"]
        else:
            h += [plt.Line2D([], [], color=MUTED, lw=0.9, marker="o", ms=1.8),
                  plt.Line2D([], [], color=MUTED, lw=0.6, ls="--", dashes=(3, 2))]
            lab += ["Measured, 95% CI", "Predicted / no noise"]
        axes[row, 3].legend(h, lab, title=ltitle, alignment="left", fontsize=5.5, title_fontsize=5.5, frameon=False,
                            loc="center left", bbox_to_anchor=(1 + 0.12 / AW, 0.5),
                            handlelength=1.6, handletextpad=0.5, borderaxespad=0, labelspacing=0.35)
    for i, ax in enumerate(iaxes + list(axes.ravel())):
        pos = ax.get_position()
        fig.text(pos.x0 - YLAB / W, pos.y1, "abcdefghijkl"[i], fontsize=8, fontweight="bold", va="top", ha="center")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300)
    C.log("written", args.out)


# ---------------------------------------------------------------------------


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def settings(q):
        q.add_argument("--sigma-rule", default="integrate", choices=("integrate", "select"),
                       help='"select" reproduces 0.6.1 (the README compares 0.7.0 against it)')
        q.add_argument("--rho-max", type=float, default=None, help="override (not the README's settings)")
        q.add_argument("--noise-window", type=float, default=None, help="override (not the README's settings)")
        q.add_argument("--core", type=int, default=CORE)
        C.add_backend_args(q)

    q = sub.add_parser("run", help="the replicate sweep")
    q.add_argument("--out", required=True, help="JSONL, appended to (resumes)")
    q.add_argument("--quick", action="store_true", help="3 diameters x 3 noise levels x 2 replicates")
    q.add_argument("--diameters", type=float, nargs="+")
    q.add_argument("--noises", type=float, nargs="+")
    q.add_argument("--reps", type=int)
    settings(q)
    q.set_defaults(func=cmd_run)

    q = sub.add_parser("theory", help="predicted integrated sigma")
    q.add_argument("--runs", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--n", type=int, default=160, help="phantom side (voxels)")
    q.add_argument("--window", type=int, default=48, help="central window averaged (voxels)")
    q.add_argument("--only-run-noises", action="store_true", help="predict only at the noise levels in --runs")
    C.add_backend_args(q)
    q.set_defaults(func=cmd_theory)

    q = sub.add_parser("clean", help="the lowest-noise replicates without noise")
    q.add_argument("--runs", required=True)
    q.add_argument("--out", required=True)
    settings(q)
    q.set_defaults(func=cmd_clean)

    q = sub.add_parser("summary", help="the README's numbers about one sweep")
    q.add_argument("--runs", required=True)
    q.add_argument("--theory")
    q.add_argument("--clean")
    q.set_defaults(func=cmd_summary)

    q = sub.add_parser("compare", help="paired comparison of two sweeps with the same seeds")
    q.add_argument("--new", required=True)
    q.add_argument("--base", required=True)
    q.set_defaults(func=cmd_compare)

    q = sub.add_parser("plot", help="the README figure")
    q.add_argument("--runs", required=True)
    q.add_argument("--theory")
    q.add_argument("--clean")
    q.add_argument("--out", required=True, help="PNG (or .pdf, .svg)")
    q.set_defaults(func=cmd_plot)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
