"""Predict the 2018 asking price of a Madrid flat and explain the prediction.

The model and data come from the madrid-prices project (src/export_app.py):
XGBoost trained on 43,726 flats listed on idealista in 2018 (idealista18 dataset).

A new flat is placed in the middle of its neighborhood. From that point we
compute the same location inputs the model was trained with: distances to
Puerta del Sol, the nearest metro and the Castellana, the median €/m² of the
10 and 50 nearest training flats, and the metro entrances within 500 m.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.neighbors import BallTree

ASSETS = Path(__file__).resolve().parent / "assets"
EARTH_RADIUS_METERS = 6_371_000

# The 38 inputs grouped into six factors for the explanation.
GROUPS = {
    "size and layout": ["constructedarea", "roomnumber", "bathnumber", "isstudio", "isduplex"],
    "location": ["neighborhood", "distance_to_city_center", "distance_to_metro", "distance_to_castellana",
                 "nearby_price_10", "nearby_price_50", "nearby_radius_10", "nearby_radius_50", "metro_within_500m"],
    "building": ["cadconstructionyear", "cadmaxbuildingfloor", "caddwellingcount", "cadastralqualityid",
                 "haslift", "hasdoorman", "hasswimmingpool", "hasgarden"],
    "floor, light and extras": ["floorclean", "isintopfloor", "is_exterior", "hasterrace", "hasairconditioning",
                                "hasparkingspace", "parking_price", "hasboxroom", "haswardrobe",
                                "hasnorthorientation", "hassouthorientation", "haseastorientation", "haswestorientation"],
    "condition and furniture": ["condition", "amenities"],
    "time of year": ["quarter"],
}


def _radians(df: pd.DataFrame) -> np.ndarray:
    return np.radians(df[["latitude", "longitude"]].to_numpy())


class MadridModel:
    def __init__(self, assets: Path = ASSETS):
        self.booster = xgb.Booster()
        self.booster.load_model(assets / "model.ubj")
        inputs = json.loads((assets / "inputs.json").read_text())
        self.numbers, self.flags, self.categories = inputs["numbers"], inputs["flags"], inputs["categories"]
        self.trees = inputs["best_iteration"] + 1

        self.train = pd.read_parquet(assets / "train_flats.parquet")
        self.train_tree = BallTree(_radians(self.train), metric="haversine")
        points = pd.read_parquet(assets / "points.parquet")
        self.point_trees = {kind: BallTree(_radians(group), metric="haversine") for kind, group in points.groupby("kind")}
        self.neighborhoods = pd.read_parquet(assets / "neighborhoods.parquet").set_index("neighborhood")

    def neighborhood_choices(self) -> list[tuple[str, str]]:
        """(label, name) pairs sorted by district, then neighborhood."""
        hoods = self.neighborhoods.reset_index().sort_values(["district", "neighborhood"])
        return [(f"{row.neighborhood} ({row.district})", row.neighborhood) for row in hoods.itertuples()]

    def location_inputs(self, neighborhood: str) -> dict:
        """The location inputs for a flat in the middle of `neighborhood`."""
        hood = self.neighborhoods.loc[neighborhood]
        here = np.radians([[hood.latitude, hood.longitude]])
        km = {kind: tree.query(here, k=1)[0][0, 0] * EARTH_RADIUS_METERS / 1000 for kind, tree in self.point_trees.items()}
        distance, index = self.train_tree.query(here, k=50)
        prices = self.train.unitprice.to_numpy()[index[0]]
        meters = distance[0] * EARTH_RADIUS_METERS
        return {
            "distance_to_city_center": km["City_Center"],
            "distance_to_metro": km["Metro"],
            "distance_to_castellana": km["Castellana"],
            "nearby_price_10": np.median(prices[:10]), "nearby_radius_10": meters[9],
            "nearby_price_50": np.median(prices[:50]), "nearby_radius_50": meters[49],
            "metro_within_500m": int(self.point_trees["Metro"].query_radius(here, r=500 / EARTH_RADIUS_METERS, count_only=True)[0]),
        }

    def building_defaults(self, neighborhood: str) -> dict:
        """The typical building of a neighborhood (median of its listings)."""
        hood = self.neighborhoods.loc[neighborhood]
        return {c: float(hood[c]) for c in ["cadconstructionyear", "cadmaxbuildingfloor", "caddwellingcount", "cadastralqualityid"]}

    def _matrix(self, flat: dict) -> xgb.DMatrix:
        row = {column: np.nan for column in self.numbers}  # missing numbers: unknown, XGBoost handles that
        row.update({flag: 0.0 for flag in self.flags})
        row.update(flat)
        X = pd.DataFrame([row])
        for column in self.numbers + self.flags:
            X[column] = X[column].astype("float32")
        for column, values in self.categories.items():
            X[column] = pd.Categorical(X[column], categories=values)
        return xgb.DMatrix(X[self.numbers + self.flags + list(self.categories)], enable_categorical=True)

    def predict(self, flat: dict) -> tuple[float, pd.DataFrame]:
        """Predicted asking price in euros, and the breakdown by factor.

        `flat` has the flat's own inputs and the neighborhood; location inputs are added here.
        The breakdown starts from a typical flat and applies one multiplier per factor,
        biggest effect first, so the euro amounts add up to the prediction.
        """
        flat = {**flat, **self.location_inputs(flat["neighborhood"])}
        parts = self.booster.predict(self._matrix(flat), pred_contribs=True, iteration_range=(0, self.trees))[0]
        names = self.numbers + self.flags + list(self.categories) + ["start"]
        parts = pd.Series(parts, index=names)

        factors = pd.Series({group: parts[columns].sum() for group, columns in GROUPS.items()})
        factors = factors.reindex(factors.abs().sort_values(ascending=False).index)
        price = float(np.exp(parts["start"]))
        rows = [{"step": "typical flat in the data", "multiplier": None, "euros": price}]
        for group, log_effect in factors.items():
            new_price = price * float(np.exp(log_effect))
            rows.append({"step": group, "multiplier": float(np.exp(log_effect)), "euros": new_price - price})
            price = new_price
        rows.append({"step": "predicted asking price", "multiplier": None, "euros": price})
        return price, pd.DataFrame(rows)
