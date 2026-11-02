import pytest

from clustering_optimization_framework.modeling import (
    train_collection_model,
    train_collision_model,
    train_rebound_model,
)
from synthetic import make_grid, make_training_set


@pytest.fixture(scope="session")
def training_df():
    return make_training_set()


@pytest.fixture(scope="session")
def grid_df():
    return make_grid()


@pytest.fixture(scope="session")
def bundles(training_df):
    trained = [
        train_collision_model(training_df),
        train_rebound_model(training_df),
        train_collection_model(training_df),
    ]
    return {bundle.target_name: bundle for bundle in trained}
