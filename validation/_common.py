"""Shared helpers for the validation scripts: settings file, data reading, backend, phantoms, angles."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference"
DATASETS_TOML = HERE / "datasets.toml"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------------------
# datasets.toml and reading cores
# ---------------------------------------------------------------------------


def load_datasets(path=DATASETS_TOML) -> dict:
    try:
        import tomllib
    except ImportError:  # Python 3.10
        try:
            import tomli as tomllib
        except ImportError:
            sys.exit("reading datasets.toml needs Python 3.11 or `pip install tomli`")
    with open(path, "rb") as f:
        return tomllib.load(f)


def parse_data_args(pairs) -> dict:
    """``["key=/path", ...]`` -> ``{key: path}``."""
    out = {}
    for p in pairs or []:
        if "=" not in p:
            sys.exit(f"--data takes KEY=PATH, got {p!r}")
        k, v = p.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def parse_zyx(text):
    v = [int(round(float(x))) for x in text.replace(" ", "").split(",")]
    if len(v) != 3:
        raise ValueError(f"expected z,y,x, got {text!r}")
    return tuple(v)


class Source:
    """A level-0 array, read as (z, y, x) float32 cubes, whatever its storage."""

    def __init__(self, path, fmt="zarr", array="0", axes="zyx"):
        self.path, self.fmt, self.axes = str(path), fmt, axes
        if axes not in ("zyx", "xyz"):
            raise ValueError("axes must be 'zyx' or 'xyz'")
        if fmt == "zarr":
            import zarr

            z = zarr.open(self.path, mode="r")
            self.arr = z[array] if array and not hasattr(z, "shape") else z
            shape = tuple(int(n) for n in self.arr.shape)
        elif fmt == "npy":
            self.arr = np.load(self.path, mmap_mode="r")
            shape = tuple(int(n) for n in self.arr.shape)
        elif fmt == "tiff-dir":
            from PIL import Image

            self.files = sorted(os.path.join(self.path, f) for f in os.listdir(self.path)
                                if f.lower().endswith((".tif", ".tiff")))
            if not self.files:
                raise FileNotFoundError(f"no .tif files in {self.path}")
            h, w = np.asarray(Image.open(self.files[0])).shape[:2]
            shape = (len(self.files), h, w)
        else:
            raise ValueError(f"unknown format {fmt!r}")
        self.shape = shape[::-1] if axes == "xyz" else shape  # (z, y, x)

    def read(self, start, size) -> np.ndarray:
        """``[start, start + size)`` in (z, y, x), float32; must lie inside the array."""
        start = [int(s) for s in start]
        size = [int(n) for n in (size if np.ndim(size) else (size,) * 3)]
        if any(s < 0 or s + n > m for s, n, m in zip(start, size, self.shape)):
            raise ValueError(f"box start {start} size {size} is outside the array {self.shape} (z, y, x)")
        if self.fmt == "tiff-dir":
            from PIL import Image

            a = np.stack([np.asarray(Image.open(self.files[k]))[start[1]:start[1] + size[1], start[2]:start[2] + size[2]]
                          for k in range(start[0], start[0] + size[0])])
        elif self.axes == "xyz":
            sl = tuple(slice(s, s + n) for s, n in zip(start[::-1], size[::-1]))
            a = np.asarray(self.arr[sl]).transpose(2, 1, 0)
        else:
            a = np.asarray(self.arr[tuple(slice(s, s + n) for s, n in zip(start, size))])
        return np.ascontiguousarray(a, dtype=np.float32)

    def cube(self, centre, n) -> tuple[np.ndarray, tuple]:
        """The n^3 cube centred on *centre* (z, y, x) and its start."""
        start = tuple(int(c) - n // 2 for c in centre)
        return self.read(start, n), start


def open_dataset(key, path, config=None) -> Source:
    cfg = (config or load_datasets())[key]
    return Source(path, cfg.get("format", "zarr"), cfg.get("array", "0"), cfg.get("axes", "zyx"))


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


def backend(gpu: bool | None):
    """``(xp, gaussian_filter)``; *gpu* None takes the GPU when there is one."""
    from adaptivest.tensor import backend as _backend

    return _backend(gpu)


def add_backend_args(p):
    g = p.add_mutually_exclusive_group()
    g.add_argument("--gpu", dest="gpu", action="store_true", default=None, help="force the GPU (cupy)")
    g.add_argument("--cpu", dest="gpu", action="store_false", help="force the CPU (numpy/scipy)")
    p.add_argument("--pool-limit-gb", type=float, default=None,
                   help="cap cupy's memory pool (GB); the GPU may be shared")


def setup_backend(args):
    xp, gf = backend(args.gpu)
    if xp is not np and getattr(args, "pool_limit_gb", None):
        xp.get_default_memory_pool().set_limit(size=int(args.pool_limit_gb * 2**30))
    return xp, gf


def to_host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def device_name(xp) -> str:
    if xp is np:
        import platform

        return f"CPU ({platform.processor() or platform.machine()}, {os.cpu_count()} threads)"
    props = xp.cuda.runtime.getDeviceProperties(xp.cuda.Device().id)
    name = props["name"]
    return name.decode() if isinstance(name, bytes) else str(name)


def versions() -> dict:
    import adaptivest

    return {"adaptivest": adaptivest.__version__, "adaptivest_file": adaptivest.__file__,
            "numpy": np.__version__, "python": sys.version.split()[0]}


# ---------------------------------------------------------------------------
# Line-pair phantoms (the same phantom as the README phantom runs)
# ---------------------------------------------------------------------------


def random_frame(rng):
    """Fibre direction u (uniform on the sphere) and the lattice axes e1, e2, rotated at random about u."""
    u = rng.standard_normal(3)
    u /= np.linalg.norm(u)
    a = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(u, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    t = rng.uniform(0, np.pi / 2)  # the square lattice repeats every 90 degrees
    e1, e2 = np.cos(t) * e1 + np.sin(t) * e2, -np.sin(t) * e1 + np.cos(t) * e2
    return u, e1, e2


def line_pair_phantom(n, d, e1, e2, phase, xp=np):
    """Cylinders of diameter *d* on a square lattice of period 2d (a line of d, a gap of d) in the plane
    (e1, e2), running along e1 x e2; intensity 10 + 1 inside with a 1-voxel ramp. float32, n^3."""
    p = 2.0 * d
    z, y, x = (xp.arange(n, dtype=xp.float32) - n / 2 for _ in range(3))
    Z, Y, X = z[:, None, None], y[None, :, None], x[None, None, :]
    a = e1[0] * Z + e1[1] * Y + e1[2] * X + phase[0] * p
    b = e2[0] * Z + e2[1] * Y + e2[2] * X + phase[1] * p
    da = a - p * xp.round(a / p)
    db = b - p * xp.round(b / p)
    r = xp.sqrt(da * da + db * db)
    return (10.0 + xp.clip(d / 2 - r + 0.5, 0.0, 1.0)).astype(xp.float32)


def axis_angle_deg(u, directions):
    """Angle (degrees) between the axis *u* and each column of *directions* (3, N), sign-free and stable
    at small angles (chord form, float64)."""
    dirn = np.asarray(directions, dtype=np.float64).reshape(3, -1)
    c = np.abs(np.asarray(u, dtype=np.float64) @ dirn)
    chord = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * c))
    return np.degrees(2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0)))


def pairwise_angle_deg(a, b):
    """Angle (degrees) between two direction fields (3, ...), sign-free, chord form, float64."""
    a = np.asarray(a, dtype=np.float64).reshape(3, -1)
    b = np.asarray(b, dtype=np.float64).reshape(3, -1)
    sgn = np.where((a * b).sum(0) < 0, -1.0, 1.0)
    chord = np.sqrt(((a - sgn * b) ** 2).sum(0))
    return np.degrees(2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0)))


def gmean(values):
    v = np.asarray(values, dtype=np.float64)
    return float(math.exp(np.mean(np.log(v))))


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
