#!/usr/bin/env python3

import numpy as np
import pandas as pd

from scripts.add_composition_descriptors import PROPERTY_STATISTICS, add_descriptors


def test_composition_descriptors_use_fraction_weighted_statistics():
    properties = set(PROPERTY_STATISTICS)
    properties.add("vec")
    descriptor = pd.DataFrame({"element": ["A", "B"]})
    for offset, name in enumerate(sorted(properties), start=1):
        descriptor[name] = [float(offset), float(offset + 4)]
    descriptor["d_valence_electrons"] = [1.0, 3.0]
    descriptor["vec"] = [2.0, 6.0]
    frame = pd.DataFrame({"A": [1.0], "B": [3.0]})

    result = add_descriptors(frame, descriptor, ("A", "B"))

    atomic_volume = descriptor["atomic_volume"].to_numpy()
    expected_mean = 0.25 * atomic_volume[0] + 0.75 * atomic_volume[1]
    expected_std = np.sqrt(
        0.25 * (atomic_volume[0] - expected_mean) ** 2
        + 0.75 * (atomic_volume[1] - expected_mean) ** 2
    )
    assert np.isclose(result.loc[0, "atomic_volume_avg"], expected_mean)
    assert np.isclose(result.loc[0, "atomic_volume_std"], expected_std)
    assert np.isclose(result.loc[0, "Mendeleev_range"], 4.0)
    assert np.isclose(result.loc[0, "d_valence_fraction"], 2.5 / 5.0)
