# Clustering and Optimisation Framework

Python project for clustering particle-collection data, training surrogate regression models, and generating analysis outputs.

The notebook is a reference. The main workflow runs from `main.py`, which calls the reusable code inside `src/clustering_optimization_framework`.

The present implementation is configured for particle collection data. However, the framework can be customized for other datasets where a user wants to couple clustering with optimisation: clustering identifies meaningful operating regions, the selected cluster provides data-driven bounds, and the optimisation step searches for improved solutions within those bounds.

In the intended workflow, trained machine-learning models are first used to predict responses for a larger candidate dataset. This predicted dataset acts as a surrogate dataset for clustering. The best cluster from this surrogate dataset is then used to derive optimisation bounds.

### Uncertainty-aware and robust optimisation

A surrogate-optimal design can look good for the wrong reasons. The surrogate may be wrong there (model uncertainty), or a small drift in the operating conditions may move it off its optimum (operating uncertainty). The robust study in `scripts/robust/` handles both kinds of uncertainty:

1. **Surrogates with uncertainty** (`milestone1.py`). LightGBM and HistGradientBoosting bootstrap ensembles, a Gaussian process and a neural-network ensemble are fitted for collision efficiency `eta_c` and rebound fraction `R_f`. Whole operating points (`D`, `v_f`, `V`) are held out together. On those held-out points, the script checks whether each model's predicted spread actually tracks its errors, using rank correlation, binned calibration and error-retention curves.
2. **Calibrated variance model.** Each surrogate's raw ensemble spread is calibrated on grouped out-of-fold predictions. The calibrated model std is `scale * ensemble std`, plus a constant noise floor.
3. **Optimisation strategies compared** (`optimise.py`). For each particle size `d_p`, NSGA-II searches `D`, `v_f`, `V` and the surface charge `q_tilde = Q_p / d_p^2`, maximising `eta_c` and minimising `R_f` under each strategy:

   | Method | Objective scored for each candidate | Accounts for |
   |---|---|---|
   | **A, deterministic** | Ensemble mean at the nominal design | Nothing (baseline) |
   | **B, model-aware** | Mean ∓ λ · calibrated model std | Model uncertainty |
   | **C, robust** (drift *a* = 1, 5, 10 %) | Mean over *K* perturbed copies (`V`, `v_f`, `q_tilde` drifting by ±*a*) ∓ λ · √(model variance + operating variance) | Model and operating uncertainty |

   λ = 1.645 makes the objective a 5 % worst-case quantile. In C, the nominal `V` and `v_f` ranges are shrunk by the drift level, so that drift never pushes a design outside the data and clipping cannot make a boundary design look falsely stable. The NN ensemble drives every method. A LightGBM ensemble re-runs method A (`A-LGBM`) as a cross-check.
4. **Fair comparison.** Every method's final designs are re-scored by the same surrogate, with fresh perturbation draws at 0, 1, 5 and 10 % drift. They are compared on worst-case hypervolume, on the compromise design closest to the ideal point, and on win/tie/loss counts against A (0.5 % tie margin). `summarise.py` reports the price of robustness (nominal performance given up) against its benefit (worst-case performance gained).
5. **Follow-up checks** (`checks.py`):
   - `fairness`: runs A inside C's shrunk range, to separate C's objective from its range restriction.
   - `convergence`: compares 400 generations against 150.
   - `lambda`: tests sensitivity to λ ∈ {0, 0.5, 1, 1.645, 2}.

## Project Structure

```text
.
|-- main.py                     # Core pipeline: surrogates -> clustering -> bounds -> NSGA-II
|-- data/
|   |-- raw/                    # Input CSV/XLSX files
|   |-- reference/              # Fixed tables used by the paper scripts (e.g. optima_table_s4.csv)
|   |-- interim/
|   `-- processed/
|-- scripts/                    # One folder per study; each script has --help
|   |-- benchmarks/run_benchmarks.py   # Clustering-guided starts on standard test problems
|   |-- robust/
|   |   |-- milestone1.py       # Surrogate ensembles and their uncertainty
|   |   |-- optimise.py         # Deterministic (A), model-aware (B), robust (C) NSGA-II
|   |   |-- checks.py           # Fairness, convergence and lambda follow-up checks
|   |   `-- summarise.py        # Summary tables of optimise.py and checks.py
|   `-- shap/
|       |-- regimes.py          # Shared regime definitions and TreeSHAP helper
|       |-- optima_shap.py      # Local SHAP of the Table S4 optima, averaged by regime
|       `-- regime_waterfalls.py
|-- notebooks/                  # Original notebooks kept for reference
|-- outputs/                    # Generated CSV files, plots and cached models
|-- src/clustering_optimization_framework/
|   |-- config.py               # Paths and column names
|   |-- runtime.py              # Thread limits, logging, torch device selection
|   |-- data.py, modeling.py, clustering.py, optimization.py, pipeline.py
|   |-- benchmark.py            # Surrogate cross-validation and Optuna tuning
|   |-- benchmark_suite.py      # Test-problem benchmark used by scripts/benchmarks
|   |-- experiments.py          # Multi-seed ablation, hypervolume / IGD+
|   |-- uncertainty.py          # Ensembles, GP, NN with predictive uncertainty
|   |-- robust_optimization.py  # Robust NSGA-II, assessment, hypervolume tables
|   |-- interpretation.py, visualization.py
|-- tests/
|-- trash/                      # Retired scripts (git-ignored), kept for reference only
|-- requirements.txt
`-- pyproject.toml
```

## How To Run

Put your dataset file in:

```text
data/raw/
```

Then run:

```bash
python main.py
```

By default, the pipeline automatically selects the best cluster. It scores clusters using:

- higher collection efficiency, if available
- higher collision efficiency, if available
- lower rebound probability, if available

If you want to specify the file manually:

```bash
python main.py --data data/raw/your_dataset.xlsx
```

If clustering data and model-training data are different files:

```bash
python main.py --data data/raw/master_data.xlsx --training-data data/raw/training_data.csv
```

If you want to force a specific cluster instead of automatic best-cluster selection:

```bash
python main.py --cluster 1
```

To export optimization bounds from the selected best cluster:

```bash
python main.py --export-bounds
```

This creates:

```text
outputs/cluster_<selected_cluster>_optimization_bounds.json
```

To run clustering and optimization together:

```bash
python main.py --run-optimization
```

This automatically:

1. selects the best cluster
2. exports scaled min/max bounds to JSON
3. reads that JSON
4. runs NSGA-II optimization
5. saves Pareto results

To run optimization using your own bounds JSON (physical units):

```bash
python main.py --run-optimization --bounds configs/optimization_bounds.json
```

Bounds JSON files exported by earlier versions held *scaled* values and are rejected; re-export them.

To constrain solutions to the selected cluster itself instead of its min/max box:

```bash
python main.py --run-optimization --bounds-mode membership
```

## Reproducing the paper analyses

```bash
python main.py \
    --data data/raw/Unsupervised_ML_Datasets.xlsx \
    --training-data data/raw/unsupervised_learning_true_data_1.csv \
    --benchmark-models --shap --cluster-diagnostics \
    --run-optimization --ablation --seeds 10 --plots
```

| Flag | What it produces |
|---|---|
| `--benchmark-models` | Repeated 5-fold CV (3 repeats) of LightGBM vs RF, extra trees, hist. GB, GPR, MLP, SVR, k-NN, polynomial ridge: `benchmark_cv_summary.csv`, out-of-fold parity plots |
| `--tune-trials N` | Optuna TPE re-tuning of LightGBM under CV: `tuned_params.json`, `tuning_trials_*.csv` |
| `--shap` | TreeSHAP importance and beeswarm/dependence plots for every surrogate |
| `--cluster-diagnostics` | Inertia, silhouette, Davies-Bouldin, Calinski-Harabasz for k = 2..10, and bootstrap ARI stability for the chosen k |
| `--ablation` | Full domain (with and without physics constraints) vs cluster box vs cluster membership, over `--seeds` seeds: hypervolume, IGD+, convergence speed, extrapolation rate, Mann-Whitney tests |

Every run writes `run_config.json` with the arguments, data paths and package versions.

## Optimisation formulation

- Decision variables are in physical units. Each surrogate applies the scaler it was trained with.
- `N` is fixed by `d_p` (one particle count per size class), so it is interpolated from `d_p`, not optimised.
- `Q_p` must stay inside the charge range observed for the current `d_p`
  (inequality constraints, see `CONDITIONAL_BOUND_FEATURES` in `config.py`).
- Objectives are the raw surrogate predictions (maximise `eta_c`, minimise `R_f`), so values are comparable across generations.
- Clustering uses inputs and predicted responses by default (`--cluster-features inputs` for inputs only).
- `extrapolation_rate` in the ablation is the share of Pareto solutions farther from their nearest training sample than 95% of training samples are from theirs: a proxy for where the surrogate is untrustworthy.

## Studies in `scripts/`

```bash
# Benchmark of clustering-guided starts on ZDT/DTLZ/MW/... problems
python scripts/benchmarks/run_benchmarks.py --seeds 10 --plots

# Robust optimisation study (run in this order; --quick for a smoke test)
python scripts/robust/milestone1.py
python scripts/robust/optimise.py          # caches surrogates in outputs/robust/models
python scripts/robust/checks.py fairness   # also: convergence, lambda
python scripts/robust/summarise.py         # or: summarise.py optimisation | checks

# SHAP of the Table S4 optima (needs data/reference/optima_table_s4.csv)
python scripts/shap/optima_shap.py         # trains and saves outputs/shap/models/lightgbm_7inputs.joblib
python scripts/shap/regime_waterfalls.py --accept-surrogate-mismatch
```

The robust scripts take `--device auto|cpu|cuda` (default `auto`: CUDA when available).

## What `main.py` Does

1. Loads the dataset.
2. Trains available LightGBM models if the target columns exist.
3. Uses the trained models to predict response columns for the larger candidate dataset.
4. Saves the predicted surrogate dataset.
5. Runs KMeans clustering on the surrogate dataset.
6. Selects the best cluster unless a cluster is supplied manually.
7. Creates cluster min, max, and centroid constraints.
8. Optionally exports optimization bounds to JSON.
9. Optionally runs NSGA-II optimization.
10. Saves generated files into `outputs/`.

Typical generated files:

```text
outputs/model_metrics.csv
outputs/surrogate_dataset.csv
outputs/clustered_data.csv
outputs/clustered_data_scaled.csv
outputs/constraint_ranges.csv
outputs/constraint_ranges_scaled.csv
outputs/cluster_<selected_cluster>_ranges.csv
outputs/cluster_<selected_cluster>_ranges_scaled.csv
outputs/cluster_<selected_cluster>_optimization_bounds.json
outputs/all_pareto_solutions.csv
outputs/pareto_front.csv
```

## Development

```bash
pytest
```

Tests run on synthetic data (`tests/synthetic.py`) with the same schema and couplings as the real dataset.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
