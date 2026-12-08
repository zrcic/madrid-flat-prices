---
title: Madrid Flat Prices 2018
emoji: 🏠
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: odbl
short_description: Predict and explain 2018 asking prices of Madrid flats
---

# Madrid flat prices 2018

Pick a neighborhood, describe a flat, and get the asking price an XGBoost model predicts for it in late 2018, with a breakdown of why: from a typical flat, one multiplier each for size, location, building, extras, condition and time of year.

- **Model:** XGBoost trained on 43,726 flats listed for sale on idealista in Madrid in 2018. On flats in buildings it never saw, the median error is 10.2% and four in five predictions are within 20% of the asking price.
- **Explanation:** XGBoost's built-in per-prediction contributions (SHAP values, `pred_contribs=True`), grouped into six factors.
- **Location:** the flat is placed in the middle of the chosen neighborhood. The app computes the distances to Puerta del Sol, the nearest metro and the Castellana, the median €/m² of the nearest training flats and the metro entrances within 500 m, as during training.
- **Limits:** asking prices, not sale prices, and from 2018.

## Files

| File | What it is |
|---|---|
| `app.py` | the Gradio web app |
| `madrid_model.py` | loads the model, builds the inputs for a new flat, predicts and explains |
| `assets/` | the trained model and the data it needs, made by `python -m src.export_app app` (not in git; uploaded to the Space) |

## Run locally

From the project folder (the main `.venv` plus Gradio):

```
pip install gradio==6.33.0
python -m src.export_app app
python app/app.py
```

Deploy to Hugging Face: `hf upload filipck92/madrid-flat-prices app . --repo-type space`

Then open http://127.0.0.1:7860.

## Data

[idealista18](https://github.com/paezha/idealista18): Rey-Blanco, D., Arbués, P., López, F. A. and Páez, A. (2024). A geo-referenced micro-data set of real estate listings for Spain's three largest cities. *Environment and Planning B*, 51(6), 1369–1379. License: ODbL 1.0. The files in `assets/` are derived from it and shared under the same license.
