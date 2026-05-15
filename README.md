# Clustering and Optimisation Framework

Python project for clustering particle-collection data, training surrogate regression models, and generating analysis outputs.

The notebook is a reference. The main workflow runs from `main.py`, which calls the reusable code inside `src/clustering_optimization_framework`.

The present implementation is configured for particle collection data. However, the framework can be customized for other datasets where a user wants to couple clustering with optimisation: clustering identifies meaningful operating regions, the selected cluster provides data-driven bounds, and the optimisation step searches for improved solutions within those bounds.

In the intended workflow, trained machine-learning models are first used to predict responses for a larger candidate dataset. This predicted dataset acts as a surrogate dataset for clustering. The best cluster from this surrogate dataset is then used to derive optimisation bounds.

## Project Structure

```text
.
|-- main.py
|-- data/
|   |-- raw/          # Put input CSV/XLSX files here
|   |-- interim/
|   `-- processed/
|-- notebooks/        # Original notebook kept for reference
|-- outputs/          # Generated CSV files and plots
|-- src/
|   `-- clustering_optimization_framework/
|       |-- pipeline.py
|       |-- data.py
|       |-- modeling.py
|       |-- clustering.py
|       |-- optimization.py
|       |-- visualization.py
|       `-- config.py
|-- tests/
|-- requirements.txt
|-- pyproject.toml
`-- .gitignore
```

## Installation

Run these commands from the project folder:

```bash
cd F:\Clustering_and_optimisation\Clustering-and-Optimisation-Framework
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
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

To run optimization using your own bounds JSON:

```bash
python main.py --run-optimization --bounds configs/optimization_bounds.json
```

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

## Module Roles

`main.py` is the file you run.

`pipeline.py` controls the full workflow.

`data.py` loads and saves CSV/Excel files.

`modeling.py` trains collision, rebound, and collection-efficiency models.

`clustering.py` runs KMeans and creates constraint ranges.

`optimization.py` contains the NSGA-II optimisation helper.

`visualization.py` contains plotting helpers.

`config.py` stores common paths and column names.

## Development

```bash
pytest
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
