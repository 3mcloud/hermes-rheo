# Contributing to hermes-rheo

Bug reports, feature requests and pull requests are welcome. By taking part
you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Reporting bugs and requesting features

Open a [GitHub issue](https://github.com/3mcloud/hermes-rheo/issues/new/choose)
using the matching template. For a bug, include:

- the `hermes-rheo` version (`import hermes_rheo; print(hermes_rheo.__version__)`)
  and Python version;
- the instrument and export format (for TRIOS: *Send To LIMS* or
  *Export → To Plain Text (full)*);
- a minimal script and, if possible, a small data file that reproduces the
  problem. Remove confidential sample information before attaching data.

Report security vulnerabilities privately, as described in
[SECURITY.md](SECURITY.md).

## Setting up a development environment

The project uses [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/3mcloud/hermes-rheo
cd hermes-rheo
uv sync --all-extras
uv run pytest
```

[pyRheo](https://github.com/mirandi1/pyRheo) is not on PyPI. Tests that need
it are skipped unless it is installed:

```bash
uv pip install git+https://github.com/mirandi1/pyRheo.git
```

## Making a change

1. Branch from `develop` and open the pull request against `develop`.
2. Keep each pull request focused on one change.
3. Add or update tests in `tests/` for any change in behaviour. New file
   readers need a small anonymized test file in `tests/fileio/test_data/`.
4. Write docstrings in the
   [NumPy format](https://numpydoc.readthedocs.io/en/latest/format.html) and
   cite the method's source for new transforms.
5. Update the documentation (`docs/source/`), tutorials and
   [CHANGELOG.md](CHANGELOG.md) when user-facing behaviour changes.
6. Use [Conventional Commits](https://www.conventionalcommits.org/) for
   commit messages (`feat:`, `fix:`, `docs:`, `test:`, ...).

Before pushing, run the same checks as CI:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## Building the documentation

```bash
uv run sphinx-build -b html docs/source docs/build/html   # API reference
cd tutorial_notebooks && myst start                       # tutorial book (needs mystmd)
```

Tutorial notebooks are committed with their outputs; re-run a notebook after
changing it.

## License

Contributions are released under the [MIT License](LICENSE).
