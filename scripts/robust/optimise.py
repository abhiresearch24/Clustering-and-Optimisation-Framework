"""Per-particle-size deterministic (A), model-aware (B) and combined robust (C) NSGA-II.

Surrogates are refitted on all COMSOL data: the NN ensemble drives every method, and a
LightGBM ensemble re-runs method A as a cross-check. Each surrogate gets a variance model
(scale * ensemble std, plus a constant noise floor) fitted on grouped out-of-fold
predictions. All final designs are re-scored by the NN with fresh perturbation draws
at 0%, 1%, 5% and 10%, so every method is compared on the same footing.
"""

from clustering_optimization_framework.runtime import limit_blas_threads

# One BLAS thread per worker: fits and replicates run in parallel processes.
limit_blas_threads()

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from clustering_optimization_framework.config import (  # noqa: E402
    FEATURE_PARTICLE_DIAMETER,
    SHORT_NAMES,
)
from clustering_optimization_framework.data import save_dataframe  # noqa: E402
from clustering_optimization_framework.robust_optimization import (  # noqa: E402
    ASSESS_LEVELS,
    DECISION_VARIABLES,
    DEFAULT_LAMBDA,
    DEFAULT_MODELS_PATH,
    DRIFT_LEVELS,
    ROBUST_DIR,
    Method,
    Surrogate,
    assess,
    front_compromise,
    hypervolume_table,
    move_to_device,
    optimise,
)
from clustering_optimization_framework.runtime import log  # noqa: E402
from clustering_optimization_framework.uncertainty import (  # noqa: E402
    DEFAULT_NN_CONFIG,
    DESIGN_COLUMNS,
    INPUTS_RAW_CHARGE,
    INPUTS_SURFACE_CHARGE,
    TARGETS,
    BootstrapEnsemble,
    ColumnSurrogate,
    NeuralEnsemble,
    design_bounds,
    fit_variance_model,
    group_labels,
    lightgbm_factory,
    load_true_data,
    out_of_fold,
)
from clustering_optimization_framework.visualization import save_figure  # noqa: E402

METHOD_COLORS = {"A": "tab:gray", "B": "tab:blue", "C1": "tab:green", "C5": "tab:orange", "C10": "tab:red", "A-LGBM": "black"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROBUST_DIR / "optimisation")
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS_PATH)
    parser.add_argument("--sizes", type=float, nargs="+", default=None, help="Particle sizes (default: all 21).")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--pop-size", type=int, default=100)
    parser.add_argument("--n-gen", type=int, default=150)
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--assess-draws", type=int, default=256)
    parser.add_argument("--sweep-lambdas", type=float, nargs="*", default=[0.0, 0.5, 1.0, 2.0],
                        help="Extra lambda values for B and C(5%%), first seed only.")
    parser.add_argument("--nn-members", type=int, default=20)
    parser.add_argument("--lgbm-members", type=int, default=30)
    parser.add_argument("--device", default="auto", help="Torch device for the NN: auto, cpu or cuda.")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.sizes = args.sizes or [1.0, 4.0]
        args.seeds, args.pop_size, args.n_gen, args.draws, args.assess_draws = 1, 40, 20, 16, 32
        args.sweep_lambdas, args.nn_members, args.lgbm_members = [1.0], 3, 5
    return args


def lightgbm_params() -> dict:
    """Tuned LightGBM settings from milestone 1 (raw Q_p input)."""
    tuning = pd.read_csv(ROBUST_DIR / "milestone1" / "tuning.csv")
    rows = tuning[(tuning["model"] == "lightgbm") & (tuning["charge_input"] == "Q_p")]
    return {target: json.loads(rows[rows["target"] == SHORT_NAMES[target]]["params"].item()) for target in TARGETS}


def fit_surrogates(df: pd.DataFrame, args) -> tuple[dict, pd.DataFrame]:
    """NN and LightGBM ensembles on all data, with variance models from grouped OOF."""
    groups = group_labels(df)
    X = df[DESIGN_COLUMNS]
    nn_settings = {k: v for k, v in DEFAULT_NN_CONFIG.items() if k != "charge_input"}
    params = lightgbm_params()
    builders = {
        "nn": lambda target: ColumnSurrogate(NeuralEnsemble(args.nn_members, **nn_settings), INPUTS_SURFACE_CHARGE),
        "lgbm": lambda target: ColumnSurrogate(BootstrapEnsemble(lightgbm_factory(params[target]), args.lgbm_members), INPUTS_RAW_CHARGE),
    }
    surrogates, rows = {"nn": {}, "lgbm": {}}, []
    for kind, build in builders.items():
        for target in TARGETS:
            y = df[target].to_numpy()
            mean, std = out_of_fold(lambda: build(target), X, y, groups)
            variance = fit_variance_model(y, mean, std)
            surrogates[kind][target] = Surrogate(build(target).fit(X, y), variance)
            rows.append({"surrogate": kind, "target": SHORT_NAMES[target], "oof_mae": float(np.abs(y - mean).mean()),
                         "scale": variance.scale, "noise_std": variance.noise_std,
                         "mean_raw_std": float(std.mean())})
            log(f"fitted {kind} / {SHORT_NAMES[target]}: scale {variance.scale:.2f}, noise {variance.noise_std:.4f}")
    return surrogates, pd.DataFrame(rows)


def load_or_fit(df: pd.DataFrame, args) -> tuple[dict, pd.DataFrame]:
    if args.models.exists() and not args.quick:
        cached = joblib.load(args.models)
        return cached["surrogates"], cached["calibration"]
    surrogates, calibration = fit_surrogates(df, args)
    if not args.quick:
        args.models.parent.mkdir(parents=True, exist_ok=True)
        partial = args.models.with_suffix(".partial")  # renamed only once fully written
        joblib.dump({"surrogates": surrogates, "calibration": calibration}, partial)
        partial.replace(args.models)
    return surrogates, calibration


def method_plan(args) -> list[tuple[str, Method, str, bool]]:
    """(key, method, surrogate kind, all seeds?) for every run at one particle size."""
    plan = [
        ("A", Method("A", False), "nn", True),
        ("B", Method("B", True, 0.0, DEFAULT_LAMBDA), "nn", True),
        *[(f"C{int(level * 100)}", Method("C", True, level, DEFAULT_LAMBDA), "nn", True) for level in DRIFT_LEVELS],
        ("A-LGBM", Method("A", False), "lgbm", True),
    ]
    for lam in args.sweep_lambdas:
        plan.append((f"B lam={lam:g}", Method("B", True, 0.0, lam), "nn", False))
        plan.append((f"C5 lam={lam:g}", Method("C", True, 0.05, lam), "nn", False))
    return plan


def plot_size(assessed: pd.DataFrame, d_p: float, out: Path) -> None:
    """Fronts of the main methods, scored nominally and under 10% drift (seed 0)."""
    main = assessed[(assessed["seed"] == 0) & assessed["key"].isin(list(METHOD_COLORS))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for key, color in METHOD_COLORS.items():
        nominal = main[(main["key"] == key) & (main["level"] == 0.0)]
        drift = main[(main["key"] == key) & (main["level"] == 0.10)]
        if nominal.empty:
            continue
        axes[0].scatter(nominal["R_f_nominal"], nominal["eta_c_nominal"], s=10, color=color, label=key)
        axes[1].scatter(drift["R_f_high"], drift["eta_c_low"], s=10, color=color, label=key)
    axes[0].set_title(f"d_p = {d_p:g} um: nominal NN prediction")
    axes[1].set_title("10% drift: 5% worst-case (mean -/+ 1.645 total std)")
    for ax in axes:
        ax.set_xlabel("R_f (lower is better)")
        ax.set_ylabel("eta_c (higher is better)")
        ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, out / "figures" / f"fronts_dp{d_p:g}.png", dpi=150)


def plot_summary(compromise: pd.DataFrame, out: Path) -> None:
    keys = [k for k in METHOD_COLORS if k in set(compromise["key"])]
    nominal = compromise[compromise["level"] == 0.0]
    drift = compromise[compromise["level"] == 0.10]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    panels = [
        (nominal, "eta_c_nominal", "eta_c, nominal"),
        (nominal, "R_f_nominal", "R_f, nominal"),
        (drift, "eta_c_low", "eta_c 5% worst case, 10% drift"),
        (drift, "eta_c_operating_std", "eta_c std from 10% drift"),
        (drift, "R_f_operating_std", "R_f std from 10% drift"),
        (drift, "R_f_high", "R_f 95% worst case, 10% drift"),
    ]
    for ax, (frame, column, title) in zip(axes.ravel(), panels):
        for key in keys:
            stats = frame[frame["key"] == key].groupby("d_p")[column].mean()
            ax.plot(stats.index, stats.to_numpy(), marker="o", ms=3, color=METHOD_COLORS[key], label=key)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("d_p (um)")
        ax.grid(True, alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, out / "figures" / "compromise_vs_size.png", dpi=150)

    fig, axes = plt.subplots(1, len(DECISION_VARIABLES), figsize=(16, 4))
    for ax, variable in zip(axes, DECISION_VARIABLES):
        for key in keys:
            stats = nominal[nominal["key"] == key].groupby("d_p")[variable].mean()
            ax.plot(stats.index, stats.to_numpy(), marker="o", ms=3, color=METHOD_COLORS[key], label=key)
        ax.set_title(variable)
        ax.set_xlabel("d_p (um)")
        ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, out / "figures" / "compromise_settings_vs_size.png", dpi=150)


def main() -> None:
    args = parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()

    df = load_true_data()
    bounds = design_bounds(df, DESIGN_COLUMNS)
    surrogates, calibration = load_or_fit(df, args)
    save_dataframe(calibration, out / "variance_models.csv")
    move_to_device(surrogates["nn"], args.device)
    nn = surrogates["nn"]
    sizes = args.sizes or sorted(df[FEATURE_PARTICLE_DIAMETER].unique())
    save_dataframe(pd.DataFrame([{"variable": k, "low": v[0], "high": v[1]} for k, v in bounds.items()]), out / "bounds.csv")
    log(f"surrogates ready; {len(sizes)} sizes, {args.seeds} seeds")

    fronts, assessed_frames = [], []
    for d_p in sizes:
        size_frames = []
        for key, method, kind, all_seeds in method_plan(args):
            for seed in range(args.seeds if all_seeds else 1):
                front = optimise(surrogates[kind], d_p, bounds, method, args.draws, args.pop_size, args.n_gen, seed)
                front = front.assign(key=key, method=method.label, surrogate=kind, lam=method.lam,
                                     opt_level=method.level, seed=seed, d_p=d_p, design_id=np.arange(len(front)))
                fronts.append(front)
                scored = assess(nn, d_p, bounds, front, ASSESS_LEVELS, args.assess_draws)
                if kind == "lgbm":  # also keep the cross-check surrogate's own nominal prediction
                    own = assess(surrogates["lgbm"], d_p, bounds, front, (0.0,), 1)
                    scored["lgbm_eta_c_nominal"] = np.tile(own["eta_c_nominal"].to_numpy(), len(ASSESS_LEVELS))
                    scored["lgbm_R_f_nominal"] = np.tile(own["R_f_nominal"].to_numpy(), len(ASSESS_LEVELS))
                size_frames.append(scored)
        size_assessed = pd.concat(size_frames, ignore_index=True)
        assessed_frames.append(size_assessed)
        plot_size(size_assessed, d_p, out)
        log(f"d_p = {d_p:g} done ({time.time() - start:.0f} s)")

    fronts = pd.concat(fronts, ignore_index=True)
    assessed = pd.concat(assessed_frames, ignore_index=True)
    save_dataframe(fronts, out / "fronts.csv")
    save_dataframe(assessed, out / "fronts_assessed.csv")

    # Compromise design of each run, picked on the run's own scores, then assessed.
    run_columns = ["d_p", "key", "seed"]
    picks = pd.DataFrame([(*keys, front_compromise(front)) for keys, front in fronts.groupby(run_columns)],
                         columns=[*run_columns, "design_id"])
    compromise = picks.merge(assessed, on=[*run_columns, "design_id"], how="left")
    save_dataframe(compromise, out / "compromise_designs.csv")

    # Hypervolume of every run's design set under every assessment scenario (worst-case scores).
    save_dataframe(hypervolume_table(assessed, run_columns), out / "hypervolume.csv")
    plot_summary(compromise[compromise["seed"] == 0], out)
    log(f"done in {time.time() - start:.0f} s -> {out}")


if __name__ == "__main__":
    main()
