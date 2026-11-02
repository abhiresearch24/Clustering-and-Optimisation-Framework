"""Synthetic particle-collection data with the same schema and couplings as the real dataset.

Not physically calibrated: it only reproduces the structure the code relies on
(N fixed by d_p, a d_p-dependent charge range, responses bounded in [0, 1]).
"""

import numpy as np
import pandas as pd

from clustering_optimization_framework.config import (
    CHARGE_TO_MASS,
    FEATURE_CHARGE,
    FEATURE_COLLECTOR_DIAMETER,
    FEATURE_FLOW_VELOCITY,
    FEATURE_PARTICLE_COUNT,
    FEATURE_PARTICLE_DIAMETER,
    FEATURE_VOLTAGE,
    TARGET_COLLECTION,
    TARGET_COLLISION,
    TARGET_REBOUND,
)

PARTICLE_DIAMETERS = np.array([0.5, 0.75, 1.0, *np.arange(1.5, 10.01, 0.5)])


def particle_count(d_p):
    return np.round(1951 * (0.5 / np.asarray(d_p)) ** 1.5)


def max_charge(d_p):
    return 3.5e-14 * (np.asarray(d_p) / 10.0) ** 2


def make_grid(
    voltages=np.arange(500, 12001, 1500),
    charge_fractions=(0.05, 0.3, 0.6, 1.0),
) -> pd.DataFrame:
    """Full-factorial candidate grid (the 'master' dataset), without responses."""
    grid = pd.MultiIndex.from_product(
        [
            [1.0, 2.0, 3.0],
            [0.0555, 0.25, 0.45, 0.6952],
            voltages,
            charge_fractions,
            PARTICLE_DIAMETERS,
        ],
        names=["D", "vf", "V", "frac", "dp"],
    ).to_frame(index=False)

    return pd.DataFrame(
        {
            FEATURE_COLLECTOR_DIAMETER: grid["D"],
            FEATURE_FLOW_VELOCITY: grid["vf"],
            FEATURE_VOLTAGE: grid["V"].astype(float),
            FEATURE_CHARGE: grid["frac"] * max_charge(grid["dp"]),
            FEATURE_PARTICLE_DIAMETER: grid["dp"],
            FEATURE_PARTICLE_COUNT: particle_count(grid["dp"]),
        }
    )


def add_responses(df: pd.DataFrame, noise: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """Smooth, bounded response functions of the inputs."""
    rng = np.random.default_rng(seed)
    d_p = df[FEATURE_PARTICLE_DIAMETER]
    v_f = df[FEATURE_FLOW_VELOCITY]
    stokes = d_p**2 * v_f / (10 * df[FEATURE_COLLECTOR_DIAMETER])
    electric = df[FEATURE_CHARGE] / max_charge(d_p) * df[FEATURE_VOLTAGE] / 12000

    collision = np.clip(stokes / (stokes + 0.4) + 0.25 * electric, 0, 1)
    rebound = 1 / (1 + np.exp(-(v_f * d_p - 2.0)))
    out = df.copy()
    out[TARGET_COLLISION] = np.clip(collision + noise * rng.standard_normal(len(df)), 0, 1)
    out[TARGET_REBOUND] = np.clip(rebound + noise * rng.standard_normal(len(df)), 0, 1)
    out[TARGET_COLLECTION] = out[TARGET_COLLISION] * (1 - out[TARGET_REBOUND])
    out[CHARGE_TO_MASS] = df[FEATURE_CHARGE] / (d_p**3)
    return out


def make_training_set(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """Random 'simulated' samples drawn from the grid, with small noise on the responses."""
    grid = make_grid()
    sample = grid.sample(n, random_state=seed).reset_index(drop=True)
    return add_responses(sample, noise=0.01, seed=seed)
