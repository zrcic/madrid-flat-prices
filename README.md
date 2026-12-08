# Predicting Madrid flat prices

Predicting the asking price of flats in Madrid with a PyTorch neural network and with XGBoost.

**Try the final model:** [madrid-flat-prices-2018.streamlit.app](https://madrid-flat-prices-2018.streamlit.app) (2018 asking prices, with a breakdown of each prediction).

Data: every flat for sale on idealista in the city of Madrid in 2018, from the
[idealista18](https://github.com/paezha/idealista18) dataset. After cleaning, 62,334 flats with about 40 features each:
size, rooms, bathrooms, floor, lift, terrace, condition, land registry data on the building, and location.

## Results

Median error on the test flats (9,212 flats in 4,645 buildings no model learned from or was tuned on):

| Model | Median % error | Within 10% | Within 20% |
|---|---|---|---|
| Baseline: neighborhood median price | 29.2% | 19% | 36% |
| Baseline: neighborhood median €/m² × size | 15.8% | 33% | 60% |
| Neural network | 11.2% | 46% | 76% |
| Neural network + location | 11.0% | 46% | 77% |
| XGBoost | 10.4% | 48% | 78% |
| **XGBoost + location** | **10.2%** | **49%** | **79%** |

XGBoost beats the network by 0.8 points (bootstrap over test buildings: 95% range 0.5 to 1.0, XGBoost better in all 1,000 samples), and beats the estate agent's rule of thumb by 5.6 points. The network has the lower RMSE: smaller misses in euros on the most expensive flats.

![Flats for sale in Madrid, colored by asking price per m²](charts/location-map.png)

## Two things to know about the data

- **Asking prices, not sale prices.** Flats in Spain usually sell a few percent below the asking price.
- **The same flat appears many times**, under the same ad id across quarters and under new ids when relisted or offered by several agencies. We keep one row per flat and split train, validation and test **by building**. A random split of all ads scores 8.5% instead of 10.4%, but only because the model has seen the same flat (about 1.4 points) or the same building (about 0.5) before; see `07-compare`, section 7f.

## Notebooks

| Notebook | What it does |
|---|---|
| `01-explore` | the raw data: columns, missing values, duplicate ads, map |
| `02-clean` | applies the cleaning rules from `src/clean.py`, splits by building |
| `03-baseline` | neighborhood median and €/m² × size baselines |
| `04-neural-network` | PyTorch network: 176 inputs → 256 → 128 → 1, early stopping, a few shapes compared |
| `05-xgboost` | XGBoost with early stopping, feature importance |
| `06-location` | prices of nearby flats and metro density; both models retrained |
| `07-compare` | final scores on the test flats: MAE/RMSE/R², bootstrap, what a careless split would have shown, predicted vs real, by price and district, error map, biggest misses, why the model predicted a price (per-flat breakdown) |
| `08-location-value` | one typical flat placed in every neighborhood: what is location worth? |

Reusable code is in `src/`: loading, cleaning, the split, metrics, location features, both models and the per-flat explanation (`explain.py`).

`app/` is a small web app (Streamlit) that predicts and explains the price of a flat you describe. `python -m src.export_app app` exports the final model and the data it needs into `app/assets/`; see `app/README.md`.

Import `src.models` before anything that imports torch: XGBoost crashes on macOS if torch is loaded first.

## Data

`src/load.py` downloads the files into `data/raw/` on first use, from
`https://raw.githubusercontent.com/paezha/idealista18/master/data/` (`Madrid_Sale.rda`, `Madrid_Polygons.rda`, `Madrid_POIS.rda`).
They are R files; the `rdata` package reads them without R.

Source: Rey-Blanco, D., Arbués, P., López, F. A. and Páez, A. (2024). A geo-referenced micro-data set of real estate listings
for Spain's three largest cities. *Environment and Planning B*, 51(6), 1369–1379. License: ODbL 1.0.

## Setup

Python 3.12 (pinned in `mise.toml`):

```
mise install
pip install -r requirements.txt
jupyter notebook
```
