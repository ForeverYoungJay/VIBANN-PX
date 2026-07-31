import numpy as np

from VIBANN.inverse_design import _nearest_distances, _unique_compositions


def test_inverse_design_density_and_novelty_use_unique_compositions():
    composition = np.array(
        [[0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]],
        dtype=np.float32,
    )
    unique, index = _unique_compositions(composition)
    assert unique.shape[0] == 3
    assert np.array_equal(index, [0, 2, 3])
    spacing = _nearest_distances(unique, unique, exclude_self=True)
    assert np.all(spacing > 0.0)
