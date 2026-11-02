"""Summary tables of the robust optimisation study and of its follow-up checks.

optimisation: reads outputs/robust/optimisation (from optimise.py), writes its summary/ folder.
checks:       reads outputs/robust/checks (from checks.py), writes <check>_summary.csv files.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from clustering_optimization_framework.data import save_dataframe
from clustering_optimization_framework.robust_optimization import DECISION_VARIABLES, ROBUST_DIR

MARGIN = 0.005  # relative hypervolume difference counted as a tie


def win_tie_loss(ratio: pd.Series) -> dict:
    return {"wins": int((ratio > 1 + MARGIN).sum()), "ties": int(ratio.between(1 - MARGIN, 1 + MARGIN).sum()),
            "losses": int((ratio < 1 - MARGIN).sum()), "median_ratio": float(ratio.median()),
            "min_ratio": float(ratio.min()), "max_ratio": float(ratio.max())}


MAIN = ["A", "B", "C1", "C5", "C10", "A-LGBM"]


def summarise_optimisation(folder: Path = ROBUST_DIR / "optimisation") -> None:
    hv = pd.read_csv(folder / "hypervolume.csv")
    comp = pd.read_csv(folder / "compromise_designs.csv")
    out = folder / "summary"

    # 1. Hypervolume of each method's designs under each scenario (worst-case scores), mean over seeds.
    main_hv = hv[hv["key"].isin(MAIN)]
    table = main_hv.groupby(["key", "level"])["hv_worst_case"].mean().unstack("level").reindex(MAIN)
    save_dataframe(table.reset_index(), out / "hv_by_method_and_scenario.csv")

    # 2. Per size: does each method beat A under each scenario? (seed-mean HV, 0.5% margin)
    per_size = main_hv.groupby(["d_p", "key", "level"])["hv_worst_case"].mean().unstack("key")
    rows = [{"key": key, "level": level, **win_tie_loss(frame[key] / frame["A"])}
            for key in MAIN if key != "A" for level, frame in per_size.groupby(level="level")]
    save_dataframe(pd.DataFrame(rows).rename(columns={"median_ratio": "median_hv_ratio_vs_A"}),
                   out / "win_tie_loss_vs_A.csv")

    # 3. Compromise designs: nominal vs drifted performance, mean over seeds.
    columns = ["eta_c_nominal", "R_f_nominal", "eta_c_mean", "eta_c_operating_std", "eta_c_model_std",
               "eta_c_low", "R_f_mean", "R_f_operating_std", "R_f_high", "clip_fraction"]
    c = comp[comp["key"].isin(MAIN)]
    by_size = c.groupby(["d_p", "key", "level"])[columns + DECISION_VARIABLES].mean().reset_index()
    save_dataframe(by_size, out / "compromise_by_size.csv")
    overall = c.groupby(["key", "level"])[columns].mean().reindex(MAIN, level="key")
    save_dataframe(overall.reset_index(), out / "compromise_overall.csv")

    # 4. Price and benefit of robustness for the compromise design, relative to A, at 10% drift.
    at10 = by_size[by_size["level"] == 0.10].set_index(["d_p", "key"])
    nominal = by_size[by_size["level"] == 0.0].set_index(["d_p", "key"])
    rows = []
    for d_p in sorted(by_size["d_p"].unique()):
        for key in ["B", "C5", "C10"]:
            rows.append({
                "d_p": d_p, "key": key,
                "nominal_eta_c_change": nominal.loc[(d_p, key), "eta_c_nominal"] - nominal.loc[(d_p, "A"), "eta_c_nominal"],
                "nominal_R_f_change": nominal.loc[(d_p, key), "R_f_nominal"] - nominal.loc[(d_p, "A"), "R_f_nominal"],
                "worst_eta_c_change_10pct": at10.loc[(d_p, key), "eta_c_low"] - at10.loc[(d_p, "A"), "eta_c_low"],
                "worst_R_f_change_10pct": at10.loc[(d_p, key), "R_f_high"] - at10.loc[(d_p, "A"), "R_f_high"],
                "A_clip_fraction_10pct": at10.loc[(d_p, "A"), "clip_fraction"],
            })
    save_dataframe(pd.DataFrame(rows), out / "price_of_robustness.csv")

    # 5. NN vs LightGBM deterministic optimum: distance between compromise settings (range-normalised).
    a = c[(c["level"] == 0.0) & c["key"].isin(["A", "A-LGBM"])]
    spans = {v: a[v].max() - a[v].min() or 1.0 for v in DECISION_VARIABLES}
    rows = []
    for (d_p, seed), frame in a.groupby(["d_p", "seed"]):
        if set(frame["key"]) != {"A", "A-LGBM"}:
            continue
        nn, lg = frame[frame["key"] == "A"].iloc[0], frame[frame["key"] == "A-LGBM"].iloc[0]
        rows.append({"d_p": d_p, "seed": seed,
                     **{f"diff_{v}": (lg[v] - nn[v]) / spans[v] for v in DECISION_VARIABLES},
                     "nn_eta_c_of_lgbm_design_minus_nn_design": lg["eta_c_nominal"] - nn["eta_c_nominal"],
                     "lgbm_own_eta_c": lg.get("lgbm_eta_c_nominal", np.nan)})
    save_dataframe(pd.DataFrame(rows), out / "nn_vs_lgbm_deterministic.csv")

    # 6. Lambda sensitivity (seed 0): hypervolume under 10% drift and compromise worst case.
    sweep = hv[(hv["seed"] == 0) & (hv["level"] == 0.10)]
    sweep = sweep[sweep["key"].str.contains("lam=") | sweep["key"].isin(["B", "C5"])]
    save_dataframe(sweep.groupby("key")["hv_worst_case"].mean().reset_index(), out / "lambda_sensitivity_hv10.csv")

    # 7. Seed spread of the main methods (is the method difference bigger than run-to-run noise?).
    spread = main_hv.groupby(["d_p", "key", "level"])["hv_worst_case"].std().groupby(["key", "level"]).mean()
    save_dataframe(spread.unstack("level").reindex(MAIN).reset_index(), out / "hv_seed_std.csv")

    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("HV (worst-case scores) by method x scenario\n", table.round(4))
        print("\nwin/tie/loss vs A\n", pd.read_csv(out / "win_tie_loss_vs_A.csv").round(3))
        print("\ncompromise, overall\n", overall.round(4))



def seed_mean(hv: pd.DataFrame, column: str = "hv_worst_case") -> pd.Series:
    return hv.groupby(["d_p", "key", "level"])[column].mean()


def fairness(main_hv: pd.DataFrame, comp_main: pd.DataFrame) -> pd.DataFrame:
    """C vs deterministic A in the same shrunk range, and A-shrunk vs A (cost of the range)."""
    hv = pd.concat([main_hv, pd.read_csv(ROBUST_DIR / "checks" / "fairness" / "hypervolume.csv")])
    mean = seed_mean(hv).unstack("key")
    rows = []
    for level, c_key, a_key in [(0.05, "C5", "A-s5"), (0.10, "C10", "A-s10")]:
        at = mean.xs(level, level="level")
        rows.append({"comparison": f"{c_key} vs {a_key} (same range), {level:.0%} drift", **win_tie_loss(at[c_key] / at[a_key])})
        rows.append({"comparison": f"{a_key} vs A (range cost), {level:.0%} drift", **win_tie_loss(at[a_key] / at["A"])})
        nominal = seed_mean(hv, "hv_nominal").unstack("key").xs(0.0, level="level")
        rows.append({"comparison": f"{c_key} vs {a_key}, nominal HV", **win_tie_loss(nominal[c_key] / nominal[a_key])})
    table = pd.DataFrame(rows)

    # Compromise designs at 10% drift: C10 vs A-s10, per size.
    comp_check = pd.read_csv(ROBUST_DIR / "checks" / "fairness" / "compromise_designs.csv")
    both = pd.concat([comp_main[comp_main["key"] == "C10"], comp_check[comp_check["key"] == "A-s10"]])
    cols = ["eta_c_nominal", "R_f_nominal", "eta_c_low", "R_f_high", "eta_c_operating_std", "R_f_operating_std"]
    per_size = both[both["level"] == 0.10].groupby(["d_p", "key"])[cols].mean().unstack("key")
    diff = pd.DataFrame({c: per_size[(c, "C10")] - per_size[(c, "A-s10")] for c in cols})
    save_dataframe(diff.reset_index(), ROBUST_DIR / "checks" / "fairness" / "c10_minus_a_s10_by_size.csv")
    return table


def convergence(main_hv: pd.DataFrame) -> pd.DataFrame:
    long = seed_mean(pd.read_csv(ROBUST_DIR / "checks" / "convergence" / "hypervolume.csv"))
    short = seed_mean(main_hv)
    rows = []
    for key, level in [("A", 0.0), ("B", 0.0), ("C10", 0.10)]:
        ratio = (long.xs((key, level), level=("key", "level")) / short.xs((key, level), level=("key", "level"))).dropna()
        rows.append({"method": key, "level": level, "mean_hv_gain_400_vs_150_%": 100 * float(ratio.mean() - 1),
                     "max_hv_gain_%": 100 * float(ratio.max() - 1), "sizes": len(ratio)})
    spread = pd.read_csv(ROBUST_DIR / "checks" / "convergence" / "hypervolume.csv")
    spread = spread.groupby(["d_p", "key", "level"])["hv_worst_case"].std().groupby("key").mean()
    table = pd.DataFrame(rows)
    table["seed_std_at_400"] = table["method"].map(spread)
    return table


def lambdas() -> pd.DataFrame:
    hv = pd.read_csv(ROBUST_DIR / "checks" / "lambda" / "hypervolume.csv")
    hv["method"] = hv["key"].str.split(" ").str[0]
    hv["lam"] = hv["key"].str.split("=").str[1].astype(float)
    level_of = {"B": 0.10, "C5": 0.05, "C10": 0.10}
    rows = []
    for method, frame in hv.groupby("method"):
        at = frame[frame["level"] == level_of[method]].groupby(["d_p", "lam"])[["hv_worst_case", "hv_nominal"]].mean()
        reference = at.xs(1.645, level="lam")
        for lam, sub in at.groupby(level="lam"):
            sub = sub.droplevel("lam")
            rows.append({"method": method, "assessed_at": level_of[method], "lambda": lam,
                         "worst_case_hv_vs_lam1.645_%": 100 * float((sub["hv_worst_case"] / reference["hv_worst_case"]).mean() - 1),
                         "nominal_hv_vs_lam1.645_%": 100 * float((sub["hv_nominal"] / reference["hv_nominal"]).mean() - 1)})
    comp = pd.read_csv(ROBUST_DIR / "checks" / "lambda" / "compromise_designs.csv")
    comp["method"] = comp["key"].str.split(" ").str[0]
    comp["lam"] = comp["key"].str.split("=").str[1].astype(float)
    settings = comp[comp["level"] == 0.10].groupby(["method", "lam"])[["eta_c_nominal", "R_f_nominal", "eta_c_low", "R_f_high"]].mean()
    save_dataframe(settings.reset_index(), ROBUST_DIR / "checks" / "lambda" / "compromise_by_lambda.csv")
    return pd.DataFrame(rows)


def summarise_checks() -> None:
    main_hv = pd.read_csv(ROBUST_DIR / "optimisation" / "hypervolume.csv")
    comp_main = pd.read_csv(ROBUST_DIR / "optimisation" / "compromise_designs.csv")
    out = ROBUST_DIR / "checks"
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        for name, function in [("fairness", lambda: fairness(main_hv, comp_main)),
                               ("convergence", lambda: convergence(main_hv)), ("lambda", lambdas)]:
            if not (out / name / "hypervolume.csv").exists():
                print(f"{name}: not run yet")
                continue
            table = function()
            save_dataframe(table, out / f"{name}_summary.csv")
            print(f"\n== {name}\n{table.round(4).to_string(index=False)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", nargs="?", choices=["optimisation", "checks", "all"], default="all")
    part = parser.parse_args().part
    if part in ("optimisation", "all"):
        summarise_optimisation()
    if part in ("checks", "all"):
        summarise_checks()


if __name__ == "__main__":
    main()
