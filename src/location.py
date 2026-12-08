"""Location features from 06-location.

The dataset already has distances to the centre, the nearest metro and the
Castellana, and we added the neighborhood. Two more:

- nearby_price_*: median price per m² of the nearest training flats. Finer than
  the neighborhood: it knows the good and bad streets inside one neighborhood.
- metro_within_500m: how many metro entrances are within 500 m (a walk of about 6 minutes).

Nearby prices use **training flats only**, and never flats from the same
building. Otherwise a test flat would get its own price, or its neighbour's in
the same building, as an input: exactly the leak the split by building avoids.
For training flats the same rule applies, so the feature means the same thing
in train and test.
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

EARTH_RADIUS_METERS = 6_371_000
NEARBY_COUNTS = (10, 50)


def _radians(df: pd.DataFrame) -> np.ndarray:
    return np.radians(df[["latitude", "longitude"]].to_numpy())


def nearby_prices(train: pd.DataFrame, flats: pd.DataFrame, counts=NEARBY_COUNTS) -> pd.DataFrame:
    """For every row of `flats`: median €/m² of its nearest `count` training flats in other buildings,
    and the distance in meters to the farthest of them (how spread out the neighbours are)."""
    tree = BallTree(_radians(train), metric="haversine")
    buildings = train["building"].to_numpy()
    unit_prices = train["unitprice"].to_numpy()

    # Ask for extra neighbours, so enough remain after dropping the flat's own building.
    largest_building = int(train["building"].value_counts().max())
    distance, index = tree.query(_radians(flats), k=max(counts) + largest_building)
    other = buildings[index] != flats["building"].to_numpy()[:, None]

    out = pd.DataFrame(index=flats.index)
    for count in counts:
        keep = other & (np.cumsum(other, axis=1) <= count)
        prices = np.where(keep, unit_prices[index], np.nan)
        out[f"nearby_price_{count}"] = np.nanmedian(prices, axis=1)
        out[f"nearby_radius_{count}"] = np.nanmax(np.where(keep, distance, np.nan), axis=1) * EARTH_RADIUS_METERS
    return out


def metro_within(flats: pd.DataFrame, metro: pd.DataFrame, meters: float = 500) -> pd.Series:
    """Number of metro entrances within `meters` of each flat."""
    tree = BallTree(_radians(metro), metric="haversine")
    counts = tree.query_radius(_radians(flats), r=meters / EARTH_RADIUS_METERS, count_only=True)
    return pd.Series(counts, index=flats.index, name=f"metro_within_{int(meters)}m")


LOCATION_NUMBERS = [f"nearby_price_{c}" for c in NEARBY_COUNTS] + [f"nearby_radius_{c}" for c in NEARBY_COUNTS] \
    + ["metro_within_500m"]


def add_location(flats: pd.DataFrame, metro: pd.DataFrame) -> pd.DataFrame:
    """`flats` with the location columns added (uses the split column to find the training flats)."""
    train = flats[flats["split"] == "train"]
    return pd.concat([flats, nearby_prices(train, flats), metro_within(flats, metro)], axis=1)


def distance_km(flats: pd.DataFrame, points: pd.DataFrame) -> np.ndarray:
    """Distance in km from each flat to the nearest of `points` (as the crow flies)."""
    tree = BallTree(_radians(points), metric="haversine")
    return tree.query(_radians(flats), k=1)[0][:, 0] * EARTH_RADIUS_METERS / 1000
