"""Split the clean flats into train, validation and test sets.

The split is by building, not by flat: all flats of one building land in the
same set. Flats in one building share most features (location, year, quality)
and often a price level, so a random split lets the model "recognise" the
building of a test flat from its neighbours in train. That made the test
error look about 2 points better than it is (see 01-explore).

- train:      the model learns from these
- validation: compare models and tune settings
- test:       final score, used once at the very end
"""

import numpy as np
import pandas as pd

SEED = 42
VALIDATION_SHARE = 0.15
TEST_SHARE = 0.15


def split(flats: pd.DataFrame, seed: int = SEED) -> pd.Series:
    """Return a Series with "train", "validation" or "test" for every row."""
    buildings = flats["building"].unique()
    r = pd.Series(np.random.default_rng(seed).random(len(buildings)), index=buildings)
    r = flats["building"].map(r).to_numpy()
    labels = np.where(r < TEST_SHARE, "test",
             np.where(r < TEST_SHARE + VALIDATION_SHARE, "validation", "train"))
    return pd.Series(labels, index=flats.index, name="split")
