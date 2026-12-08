"""Download the idealista18 data for Madrid and turn it into plain tables.

The data ships as R files (.rda) inside the idealista18 R package:
https://github.com/paezha/idealista18 (license: ODbL 1.0).
The `rdata` package reads them without needing R.

- listings:      every flat for sale on idealista in Madrid in 2018, one row per listing and quarter
- neighborhoods: the 135 neighborhood outlines, used for the baseline and the maps
"""

import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import rdata
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
BASE_URL = "https://raw.githubusercontent.com/paezha/idealista18/master/data/"
FILES = ["Madrid_Sale.rda", "Madrid_Polygons.rda", "Madrid_POIS.rda"]


def download(force: bool = False) -> None:
    """Fetch the .rda files into data/raw/ (skips files already there)."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = RAW_DIR / name
        if force or not target.exists():
            urllib.request.urlretrieve(BASE_URL + name, target)


def _read_rda(name: str):
    with warnings.catch_warnings():
        # rdata warns about R classes from the sf package (geometry) it has no converter for
        warnings.simplefilter("ignore")
        parsed = rdata.parser.parse_file(RAW_DIR / name)
        return rdata.conversion.SimpleConverter(default_encoding="utf8").convert(parsed)


def load_listings() -> pd.DataFrame:
    """All listings, one row per listing and quarter. Column names lower case."""
    download()
    df = _read_rda("Madrid_Sale.rda")["Madrid_Sale"].drop(columns=["geometry"])
    df.columns = df.columns.str.lower()
    df["asset_id"] = df.pop("assetid").astype(str)
    return df.reset_index(drop=True)


def _rings(geometry) -> list[np.ndarray]:
    """All rings of an sf POLYGON or MULTIPOLYGON (nested lists of arrays) as (n, 2) lon/lat arrays."""
    if isinstance(geometry, np.ndarray):
        return [geometry.astype(float)]
    return [ring for part in geometry for ring in _rings(part)]


def load_neighborhoods() -> pd.DataFrame:
    """Neighborhood id, name and outline (a list of (n, 2) lon/lat arrays)."""
    download()
    df = _read_rda("Madrid_Polygons.rda")["Madrid_Polygons"]
    out = pd.DataFrame({
        "neighborhood_id": df["LOCATIONID"].astype(str).to_numpy(),
        "neighborhood": df["LOCATIONNAME"].astype(str).to_numpy(),
    })
    out["rings"] = [_rings(g) for g in df["geometry"]]
    return out


def add_neighborhood(listings: pd.DataFrame, neighborhoods: pd.DataFrame) -> pd.Series:
    """Name of the neighborhood each listing lies in (NaN if outside all of them).

    A point is inside a neighborhood if it is inside an odd number of its rings,
    so holes in a polygon are handled.
    """
    points = listings[["longitude", "latitude"]].to_numpy()
    result = pd.Series(np.nan, index=listings.index, dtype=object)
    for _, row in neighborhoods.iterrows():
        inside = np.zeros(len(points), dtype=int)
        for ring in row["rings"]:
            inside += MplPath(ring).contains_points(points)
        result[(inside % 2 == 1) & result.isna().to_numpy()] = row["neighborhood"]
    return result


def load_metro_entrances() -> pd.DataFrame:
    """Longitude and latitude of the 240 metro entrances the dataset authors used for distance_to_metro."""
    download()
    metro = _read_rda("Madrid_POIS.rda")["Madrid_POIS"]["Metro"]
    return pd.DataFrame({"longitude": metro["Lon"].to_numpy(), "latitude": metro["Lat"].to_numpy()})


# Madrid's 21 districts. The neighborhood id ends in <district>-<neighborhood>,
# e.g. 0-EU-ES-28-07-001-079-04-002 is neighborhood 2 of district 04 (Salamanca).
DISTRICTS = {
    "01": "Centro", "02": "Arganzuela", "03": "Retiro", "04": "Salamanca", "05": "Chamartín", "06": "Tetuán",
    "07": "Chamberí", "08": "Fuencarral-El Pardo", "09": "Moncloa-Aravaca", "10": "Latina", "11": "Carabanchel",
    "12": "Usera", "13": "Puente de Vallecas", "14": "Moratalaz", "15": "Ciudad Lineal", "16": "Hortaleza",
    "17": "Villaverde", "18": "Villa de Vallecas", "19": "Vicálvaro", "20": "San Blas-Canillejas", "21": "Barajas",
}


def district_of(neighborhoods: pd.DataFrame) -> pd.Series:
    """District name for every neighborhood name."""
    codes = neighborhoods["neighborhood_id"].str.split("-").str[-2]
    return pd.Series(codes.map(DISTRICTS).to_numpy(), index=neighborhoods["neighborhood"].to_numpy())


def load_points_of_interest() -> dict[str, pd.DataFrame]:
    """The reference points behind the dataset's distance columns: City_Center (Puerta del Sol),
    Metro (240 entrances) and Castellana (155 points along the avenue). Columns longitude, latitude."""
    download()
    pois = _read_rda("Madrid_POIS.rda")["Madrid_POIS"]
    return {str(name): pd.DataFrame({"longitude": df["Lon"].to_numpy(), "latitude": df["Lat"].to_numpy()})
            for name, df in pois.items()}
