"""Export the XGBoost + location model and the data it needs for the web app (app/streamlit_app.py).

Run from the project folder:  python -m src.export_app app

Writes into <app>/assets/:
- model.ubj           the trained XGBoost model (binary, smaller than JSON) (trained on train, stopped early on validation)
- inputs.json         input columns and the category values, in the order the model saw them
- train_flats.parquet location, building and €/m² of the training flats (for the nearby prices)
- points.parquet      metro entrances, Puerta del Sol and the Castellana (for the distances)
- neighborhoods.parquet name, district, middle point and a typical building per neighborhood
"""

import json
import sys
from pathlib import Path

from src.models import train_xgboost  # before anything imports torch
import pandas as pd

from src.clean import NUMBERS, FLAGS, CATEGORIES
from src.location import LOCATION_NUMBERS
from src.load import load_neighborhoods, load_points_of_interest, district_of

ROOT = Path(__file__).resolve().parent.parent
BUILDING = ["cadconstructionyear", "cadmaxbuildingfloor", "caddwellingcount", "cadastralqualityid"]


def main(app_dir: Path) -> None:
    assets = app_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    flats = pd.read_parquet(ROOT / "data" / "processed" / "flats_location.parquet")
    train, val = flats[flats.split == "train"], flats[flats.split == "validation"]

    _, model = train_xgboost(train, val, val, NUMBERS + LOCATION_NUMBERS, FLAGS, CATEGORIES)
    model.save_model(assets / "model.ubj")
    numbers, flags, category_values = model.inputs
    (assets / "inputs.json").write_text(json.dumps(
        {"numbers": numbers, "flags": flags, "categories": category_values,
         "best_iteration": int(model.best_iteration)}, indent=1, ensure_ascii=False))

    train[["latitude", "longitude", "building", "unitprice"]].reset_index(drop=True).to_parquet(assets / "train_flats.parquet")

    points = load_points_of_interest()
    pd.concat([df.assign(kind=kind) for kind, df in points.items()], ignore_index=True).to_parquet(assets / "points.parquet")

    hoods = (flats.groupby("neighborhood")
             .agg(flats=("price", "size"), latitude=("latitude", "median"), longitude=("longitude", "median"),
                  **{c: (c, "median") for c in BUILDING})
             .reset_index())
    hoods["district"] = hoods.neighborhood.map(district_of(load_neighborhoods()))
    hoods.to_parquet(assets / "neighborhoods.parquet")
    print(f"model: {model.best_iteration + 1} trees; {len(train):,} training flats; {len(hoods)} neighborhoods -> {assets}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
