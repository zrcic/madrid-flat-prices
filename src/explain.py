"""Why did XGBoost predict this price? (07-compare, 7g, and the app)

XGBoost can split every prediction into one part per input (SHAP values,
`pred_contribs=True`). In log(price), the parts add up: a starting point
(the typical flat) plus one number per input gives the predicted log(price).
In euros they multiply: €279,000 × 1.52 for the size × 1.09 for the
neighborhood × … = the prediction.

38 inputs are too many to read, so they are grouped into six factors.
"""

import numpy as np
import pandas as pd
import xgboost as xgb

from src.models import xgboost_inputs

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


def contributions(model: xgb.XGBRegressor, flats: pd.DataFrame) -> pd.DataFrame:
    """One row per flat, one column per input plus "start": the parts of log(predicted price)."""
    numbers, flags, category_values = model.inputs
    X = xgboost_inputs(flats, numbers, flags, category_values)
    parts = model.get_booster().predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True,
                                        iteration_range=(0, model.best_iteration + 1))
    return pd.DataFrame(parts, index=flats.index, columns=list(X.columns) + ["start"])


def breakdown(model: xgb.XGBRegressor, flat: pd.DataFrame) -> pd.DataFrame:
    """For one flat (a one-row table): the starting price, each factor as a multiplier and in euros, the prediction.

    The euro amounts apply the factors one after another, from the biggest effect to the smallest,
    so they add up to the prediction. (In another order, the euros per factor would differ a little;
    the multipliers would not.)
    """
    parts = contributions(model, flat).iloc[0]
    factors = pd.Series({name: parts[[c for c in columns if c in parts.index]].sum() for name, columns in GROUPS.items()})
    factors = factors.reindex(factors.abs().sort_values(ascending=False).index)

    rows = [{"step": "typical flat (starting point)", "multiplier": np.nan, "euros": np.exp(parts["start"])}]
    price = np.exp(parts["start"])
    for name, log_effect in factors.items():
        new_price = price * np.exp(log_effect)
        rows.append({"step": name, "multiplier": np.exp(log_effect), "euros": new_price - price})
        price = new_price
    rows.append({"step": "predicted price", "multiplier": np.nan, "euros": price})
    return pd.DataFrame(rows).set_index("step")
