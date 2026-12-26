# Getting started
## Install latest stable release

To install vote_simulation, run this command in your terminal:

```sh
uv add vote_simulation
```

Or if you prefer to use `pip`:

```sh
pip install vote_simulation
```

## From source

The source files for vote_simulation can be downloaded from the [Github repo](https://github.com/Ambraser/vote-simulation).

You can also clone the public repository:

```sh
git clone https://github.com/Ambraser/vote-simulation
```

Once you have a copy of the source, you can install it with:

```sh
cd vote_simulation
uv sync
```



## Recommended workflow

The typical workflow is:

1. prepare a TOML config file,
2. run the simulation (data generation is handled automatically),
3. inspect the results.

An example config lives in `demo/getting_started/config.toml`. You can also try the following TOML file

### TOML config file

```toml
[simulation]
output_base_path = "data"
generative_models = ["UNI"]
rule_codes = ["PLU1", "BORD", "SCHU"]
candidates = [3, 14]
voters = [11, 101]
iterations = 10
seed = 161
```

Copy this into a `simulation.toml` file and adjust as needed.

### Run the pipeline
In a python file (in the same folder) use the following code. 

```python
from vote_simulation.simulation.simulation import simulation_from_config

results = simulation_from_config("simulation.toml", reload=True, compute_metrics=True)
```
### Output structure

The pipeline writes files with this structure:

```text
data/
├── gen/
│   └── <MODEL>_v<VOTERS>_c<CANDIDATES>/
│       ├── iter_0001.parquet
│       └── ...
├── sim_result/
│   └── <MODEL>_v<VOTERS>_c<CANDIDATES>/
│       ├── iter_0001.parquet
│       └── ...
└── results/
    └── <MODEL>_v<VOTERS>_c<CANDIDATES>.parquet   ← series cache
```

### Results

You now can explore your results.

```py
#Matrix of dissimilarity 
results.plot_mean_distance_matrix(row_param="n_voters", col_param="n_candidates")

#Matrix of metrics 
results..plot_metrics_rules_matrix(
    stat="mean", save_path="results/metrics_rules_matrix.png"
)
```

For detailled approach and exhaustive informations, see References and explore the demo folder of the github repo. 