# Installation

adaptiveST needs Python 3.10 or later, NumPy (1.24 or later) and SciPy (1.10 or later).
CuPy is optional: with it, the work runs on a CUDA GPU.

## From PyPI

```bash
pip install adaptiveST          # CPU
pip install "adaptiveST[gpu]"   # + CuPy (CUDA 12)
```

The `gpu` extra installs `cupy-cuda12x`, the CuPy build for CUDA 12. adaptiveST imports
it as `cupy`; for another CUDA version, install the matching CuPy package instead (see
[CuPy's installation guide](https://docs.cupy.dev/en/stable/install.html)).

## From source

```bash
git clone https://github.com/Andrew-Keenlyside/adaptiveST.git
cd adaptiveST
pip install -e .                # or -e ".[gpu]"
```

Other extras: `test` (pytest) and `docs` (MkDocs, Material for MkDocs and mkdocstrings,
to build these pages with `mkdocs serve` or `mkdocs build`).

## GPU or CPU

CuPy on a CUDA GPU is used by default; NumPy/SciPy on the CPU where there is none.
`structure_tensor`, `adaptive_structure_tensor`, `scale_maps` and `scale_maps_chunk` take
`gpu`:

- `gpu=None` (the default) runs on the GPU when CuPy imports and sees a CUDA device, and
  on the CPU otherwise;
- `gpu=True` runs on the GPU (CuPy must be installed);
- `gpu=False` forces the CPU.

Results come back as NumPy arrays either way. `eigen` and `dec` run on the CPU with NumPy;
`tensor_from_scales` runs where its input block is (a CuPy array runs on the GPU). The
CPU runs the same method, much more slowly (see [Cost](large-volumes.md#cost)).

To check whether the GPU will be used:

```python
from adaptivest.tensor import gpu_available
gpu_available()     # True when CuPy imports and sees a CUDA device
```

## Tests

```bash
pytest -q             # CPU
pytest -q -m gpu      # CuPy against NumPy
```

## Versions

Since 0.7.0 the derivative scale is integrated by default; 0.6.1 selected it, and
`sigma_rule="select"` reproduces that (see [Settings](settings.md)).
