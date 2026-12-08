"""Turn the raw idealista listings into a clean table of flats for training.

Every rule is a row filter. `clean()` also returns a log of how many rows each
rule removed, so the notebook and the article can show it.

Two things about this data shape the rules (see 01-explore):

- The same flat appears several times. Once per quarter under the same id
  (the ad stayed online), and also under different ids (relisted, or offered
  by several agencies). Coordinates are blurred by the dataset authors (about
  50 to 100 m), so duplicates can't be matched on location alone. We match
  them on the building (cadastral attributes, within 250 m) plus the flat
  (area, rooms, bathrooms, floor).
- The authors already removed listings below 800 or above 10,000 euros per m²,
  so there are few extreme prices left to clean.
"""

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import BallTree

from src.load import add_neighborhood

BUILDING_COLUMNS = ["cadconstructionyear", "cadmaxbuildingfloor", "caddwellingcount", "cadastralqualityid"]
FLAT_COLUMNS = ["constructedarea", "roomnumber", "bathnumber", "floorclean"]
SAME_BUILDING_METERS = 250
MAX_ROOMS = 15
MAX_BATHS = 10
EARTH_RADIUS_METERS = 6_371_000

NUMBERS = [
    "constructedarea", "roomnumber", "bathnumber", "floorclean",
    "cadconstructionyear", "cadmaxbuildingfloor", "caddwellingcount", "cadastralqualityid",
    "distance_to_city_center", "distance_to_metro", "distance_to_castellana",
    "parking_price",
]
FLAGS = [
    "hasterrace", "haslift", "hasairconditioning", "hasparkingspace",
    "hasnorthorientation", "hassouthorientation", "haseastorientation", "haswestorientation",
    "hasboxroom", "haswardrobe", "hasswimmingpool", "hasdoorman", "hasgarden",
    "isduplex", "isstudio", "isintopfloor", "is_exterior",
]
CATEGORIES = ["condition", "amenities", "quarter", "neighborhood"]
TARGET = "log_price"


def building_ids(df: pd.DataFrame) -> np.ndarray:
    """A number per building: listings with identical cadastral building
    attributes within SAME_BUILDING_METERS of each other (chained) share it."""
    points = np.radians(df[["latitude", "longitude"]].to_numpy())
    neighbors = BallTree(points, metric="haversine").query_radius(points, r=SAME_BUILDING_METERS / EARTH_RADIUS_METERS)
    key = df[BUILDING_COLUMNS].fillna(-1).astype(int).astype(str).agg("|".join, axis=1).to_numpy()

    rows, cols = [], []
    for i, near in enumerate(neighbors):
        same = near[key[near] == key[i]]
        rows.extend([i] * len(same))
        cols.extend(same)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(df), len(df)))
    return connected_components(graph, directed=False)[1]


def clean(raw: pd.DataFrame, neighborhoods: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply all rules. Returns (flats, log), where log has one row per rule."""
    df = raw.sort_values("period").copy()
    df["neighborhood"] = add_neighborhood(df, neighborhoods)

    def last_per(column):
        return lambda d: ~d[column].duplicated(keep="last")

    def add_ids(d):
        d = d.copy()
        d["building"] = building_ids(d)
        flat_key = d[FLAT_COLUMNS].fillna(-9).astype(int).astype(str).agg("|".join, axis=1)
        d["flat"] = d.groupby(["building", flat_key]).ngroup()
        return d

    rules = [
        ("one row per ad (latest quarter)", None, last_per("asset_id")),
        ("inside a Madrid neighborhood", None, lambda d: d["neighborhood"].notna()),
        (f"at most {MAX_ROOMS} rooms and {MAX_BATHS} bathrooms", None,
         lambda d: (d["roomnumber"] <= MAX_ROOMS) & (d["bathnumber"] <= MAX_BATHS)),
        ("one row per flat (same flat in several ads)", add_ids, last_per("flat")),
    ]

    log = [{"rule": "raw data", "removed": 0, "remaining": len(df)}]
    for name, prepare, keep in rules:
        if prepare:
            df = prepare(df)
        before = len(df)
        df = df[keep(df)]
        log.append({"rule": name, "removed": before - len(df), "remaining": len(df)})

    return add_features(df), pd.DataFrame(log)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Model columns with readable names for the coded ones."""
    out = df[["asset_id", "building", "latitude", "longitude", "price", "unitprice"]
             + [c for c in NUMBERS + FLAGS if c in df.columns]].copy()
    # PARKINGSPACEPRICE is 1 when there is no parking price in the ad
    out["parking_price"] = df["parkingspaceprice"].where(df["parkingspaceprice"] > 1, 0)
    out["is_exterior"] = (df["flatlocationid"] == 1).fillna(False).astype(int)  # 1 exterior, 2 interior, missing → 0
    out["condition"] = np.select(
        [df["builttypeid_1"] == 1, df["builttypeid_2"] == 1], ["new", "to renovate"], "good")
    out["amenities"] = df["amenityid"].map({1: "none", 2: "kitchen", 3: "kitchen and furniture"})
    out["quarter"] = "Q" + (df["period"] % 100 // 3).astype(str)
    out["neighborhood"] = df["neighborhood"]
    out[TARGET] = np.log(df["price"])
    return out.reset_index(drop=True)
