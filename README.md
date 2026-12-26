# vote_simulation

![PyPI version](https://img.shields.io/pypi/v/vote-simulation.svg)

A simulation framework, built on top of [SVVAMP](https://github.com/francois-durand/svvamp), for large-scale comparison of social choice (voting) rules.

* Created by **[Ambre Laqueuvre](https://github.com/Ambraser)**
  * PyPI: https://pypi.org/user/ambraser/
* PyPI package: https://pypi.org/project/vote_simulation/
* Free software: MIT License

## Features

* **Simulation engine** — orchestrates a full experiment pipeline: for every combination of generative model × number of voters × number of candidates × iteration, it generates (or loads) a profile, applies every configured voting rule, and writes the results. Everything is controlled by a central TOML configuration file which ensure reproductibility.
* **Extensible voting rules registry** with all availiable rules findable in the documentation and the possibility of adding some. 
* **Extensible profile generator registry**, from either [SVVAMP](https://github.com/francois-durand/svvamp) or custom R profile generator. 
* **Result models and visualisation** — aggregate results across the whole parameter space, build scalar-metric pivot tables, and plot 2D/3D metric heatmaps, comparison grids, and distance matrices between rules.
* **Streamlit graphical interface** (`vote-sim-ui`) provides a visual interface to use the library. It can be strarted either from docker (for deployment), from the `just ui` command or from a bat file (for local windows use).

## Documentation

Documentation is built with [Zensical](https://zensical.org/) and deployed to GitHub Pages.

* **Live site:** https://Ambraser.github.io/vote_simulation/
* **Preview locally:** `just docs-serve` (serves at http://localhost:8000)
* **Build:** `just docs-build`

API documentation is auto-generated from docstrings using [mkdocstrings](https://mkdocstrings.github.io/).

Docs deploy automatically on push to `main` via GitHub Actions. To enable this, go to your repo's Settings > Pages and set the source to **GitHub Actions**.

## Quickstart

Install the package:

```bash
uv add vote_simulation
# or: pip install vote_simulation
```

Run the full pipeline from a TOML configuration (see `config/simulation.toml` for a template):

```python
from vote_simulation.simulation.simulation import simulation_from_config

simulation_from_config("config/simulation.toml")
```

See [docs/getting_start.md](docs/getting_start.md) and [docs/usage.md](docs/usage.md) for the full workflow, or run `just ui` to use the graphical interface instead.

## Development

To set up for local development:

```bash
# Clone your fork
git clone git@github.com:Ambraser/vote_simulation.git
cd vote_simulation

# Install dependencies (including dev/test/lint groups) into a local virtual env
uv sync
```

If you'd rather have the `vote-sim-ui` command available globally with live updates as you edit the source, install it as an editable uv tool instead:

```bash
uv tool install --editable .
```

Run the Streamlit UI locally:

```bash
just ui
```

If port 8501 is already in use, the launcher now falls back to the first free port starting at 8501. You can still force a port explicitly:

```bash
just ui --server.port 8502
```

Run tests:

```bash
uv run pytest
```

Run quality checks (format, lint, type check, test):

```bash
just qa
```

## Author

vote_simulation was created in 2026 by Ambre Laqueuvre.

Built with [Cookiecutter](https://github.com/cookiecutter/cookiecutter) and the [audreyfeldroy/cookiecutter-pypackage](https://github.com/audreyfeldroy/cookiecutter-pypackage) project template.
