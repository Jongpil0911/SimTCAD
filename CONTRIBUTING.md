# Contributing to SimTCAD

Thank you for your interest in SimTCAD. Contributions of all kinds are welcome: bug reports, fixes, tests, documentation, examples and new physical models.

## Getting started

```bash
git clone https://github.com/Jongpil0911/SimTCAD.git
cd SimTCAD
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -m "not slow and not network and not gpu"
```

## Workflow

1. Open an issue first for larger changes so the approach can be discussed.
2. Fork the repository and create a branch from `main`.
3. Make your change, add or update tests, and run the test suite.
4. Update the documentation when behaviour or interfaces change.
5. Open a pull request describing what changed and why, and how it was tested.

## Guidelines

- **Physics models** must cite their source: the original publication or openly available course material. Please add the reference to the relevant file in `docs/` and, where possible, a test that checks the model against the published formula or published measured data.
- **Validation** is based on published literature data, analytic results and comparisons with openly available reference results. Please do not add results obtained from proprietary tools.
- **Clean-room rule**: do not contribute code, text, parameter files or UI copied from proprietary software or its manuals.
- **Style**: follow the existing code style (PEP 8 for Python). Keep public APIs documented with docstrings.
- **Language**: public documentation, code comments and commit messages are written in English.
- If you used generative AI tools to produce a contribution, please say so in the pull request.

## Reporting bugs

Use the bug report template and include the SimTCAD version, Python version, operating system, the deck or script that reproduces the problem, and the full error output.

## Code of conduct

All participants are expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
