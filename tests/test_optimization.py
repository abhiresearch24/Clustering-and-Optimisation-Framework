import numpy as np

from clustering_optimization_framework.optimization import _safe_min_max_scale


def test_safe_min_max_scale_handles_constant_values():
    scaled = _safe_min_max_scale(np.array([3.0, 3.0, 3.0]))

    assert np.array_equal(scaled, np.array([0.0, 0.0, 0.0]))
