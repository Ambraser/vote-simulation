# vote_simulation

![PyPI version](https://img.shields.io/pypi/v/vote-simulation.svg)

A simulation framework, built on top of [SVVAMP](https://github.com/francois-durand/svvamp), for large-scale comparison of social choice (voting) rules.

* Created by **[Ambre Laqueuvre](https://github.com/Ambraser)**
  * PyPI: https://pypi.org/user/ambraser/
* PyPI package: https://pypi.org/project/vote_simulation/
* Free software: MIT License

## Features

* **Simulation engine** — orchestrates a full experiment pipeline: for every combination of generative model × number of voters × number of candidates × iteration, it loads a cached election profile (or generates and persists a new one), applies every configured voting rule, and writes the results, all driven by a single TOML configuration file.
* **Extensible voting rules registry** with a wide range of rules available out of the box:
  * *Score-based*: Plurality, Borda, Approval, K-Approval, Range Voting, Majority Judgment, Veto, STAR
  * *Elimination-based*: IRV, Two-Round, Baldwin, Nanson, Coombs, Bucklin, Iterated Bucklin, Exhaustive Ballot, IRV Average, IRV Duels
  * *Condorcet-based*: Copeland, Maximin, Schulze, Kemeny, Ranked Pairs (Tideman), Slater, Split Cycle, Woodall, Young, Kim–Roush, Black, Dodgson, Condorcet-IRV variants, Smith-IRV, ICRV
  * *Depth-function*, *Lp-distance*, *K-Random Poisson Approval*, and *random baseline* rules (random winner, random dictator)
  * Custom rules can be registered with `register_rule(code, builder)`
* **Tie / co-winner resolution** tailored to each rule family (score-based, elimination-based, Condorcet-based, ...).
* **Extensible profile generator registry**, including Impartial Culture, Uniform, Euclidean Box, von Mises–Fisher (hypercircle/hypersphere), IANC, Ladder, Perturbed Culture, Spheroid, Unanimous, Uniform Few Rankings, Gaussian Well, and six R-backed Dirichlet Diffusion Dynamics (DDD) generators (requires R with the `MASS` and `randcorr` packages). Custom generators can be registered with `register_generator(code, builder)`.
* **Winner-quality metrics** (social acceptability, utility/rank distributions, tie detection, ...), fully vectorised with NumPy.
* **Result models and visualisation** — aggregate results across the whole parameter space, build scalar-metric pivot tables, and plot 2D/3D metric heatmaps, comparison grids, and distance matrices (Binary, Jaccard, or custom distances) between rules.
* **Streamlit graphical interface** (`vote-sim-ui`) with tabs for configuration, data generation, simulation (with live progress/log streaming and job cancellation), and result exploration; runs simulations in a background thread so the UI stays responsive.
* **Docker deployment** for lightweight production hosting (auto-restart, resource limits, git-based updates) — see [DEPLOY_DOCKER.md](DEPLOY_DOCKER.md).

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
git clone git@github.com:your_username/vote_simulation.git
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
