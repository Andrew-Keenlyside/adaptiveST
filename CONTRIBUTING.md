# Contributing to adaptiveST

Thank you for your interest. Bug reports, questions, documentation fixes and code are all welcome.

## Reporting a problem or asking a question

Open an issue at <https://github.com/Andrew-Keenlyside/adaptiveST/issues>. Templates are provided for bug
reports and feature requests. For a bug, please include:

- the adaptiveST version (`python -c "import adaptivest; print(adaptivest.__version__)"`), Python version,
  operating system, and whether you ran on the GPU (CuPy and CUDA versions) or the CPU;
- the settings (`AdaptiveScales(...)`, or `scales.as_dict()`), the volume's shape and dtype, and the
  chunking;
- a minimal script that shows the problem, ideally on a synthetic volume (see
  `examples/phantom_quickstart.py`), and what you expected instead.

Questions about using the package are welcome as issues too.

## Development setup

```bash
git clone https://github.com/Andrew-Keenlyside/adaptiveST.git
cd adaptiveST
pip install -e ".[test]"          # CPU
pip install -e ".[test,gpu]"      # + CuPy (CUDA 12)
pip install -e ".[docs]"          # to build the documentation
```

## Tests

```bash
pytest -m "not gpu"               # CPU tests: these run on every pull request
pytest tests/test_fused_kernels.py  # GPU tests: need CuPy and a CUDA device; skipped without one
```

- Run the tests that cover the code you change. New behaviour needs a test.
- Tests use small synthetic volumes and should finish in seconds.
- A change that alters results should say so in the pull request and in `CHANGELOG.md`, with a measurement
  of how much.

## Documentation

```bash
mkdocs serve                      # live preview at http://127.0.0.1:8000
mkdocs build --strict             # what CI runs
```

The API reference is generated from docstrings, so document new public functions and parameters there.

## Pull requests

1. Fork the repository and branch from `main`.
2. Keep each pull request to one change. Describe what it changes and why, and how you checked it.
3. Add an entry under "Unreleased" in `CHANGELOG.md`.
4. Keep the style of the surrounding code: line length 110 (`ruff` settings are in `pyproject.toml`).
5. CI must pass: CPU tests on Python 3.10–3.12, and a strict documentation build.

## Code of conduct

Everyone taking part is expected to follow the [code of conduct](CODE_OF_CONDUCT.md).
