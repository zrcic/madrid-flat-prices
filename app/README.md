# Madrid flat prices 2018: the web app

Pick a neighborhood, describe a flat, and get the asking price the XGBoost model predicts for it in late 2018, with a breakdown of why: from a typical flat, one multiplier each for size, location, building, extras, condition and time of year.

- **Model:** XGBoost trained on 43,726 flats listed for sale on idealista in Madrid in 2018. On flats in buildings it never saw, the median error is 10.2% and four in five predictions are within 20% of the asking price.
- **Explanation:** XGBoost's built-in per-prediction contributions (SHAP values, `pred_contribs=True`), grouped into six factors.
- **Location:** the flat is placed in the middle of the chosen neighborhood. The app computes the distances to Puerta del Sol, the nearest metro and the Castellana, the median €/m² of the nearest training flats and the metro entrances within 500 m, as during training.
- **Limits:** asking prices, not sale prices, and from 2018.

## Files

| File | What it is |
|---|---|
| `streamlit_app.py` | the Streamlit web app |
| `madrid_model.py` | loads the model, builds the inputs for a new flat, predicts and explains |
| `assets/` | the trained model and the data it needs, made by `python -m src.export_app app` |
| `requirements.txt` | what the app needs (no torch, no Jupyter); Streamlit Cloud reads this file |

## Run locally

From the project folder, with the main `.venv`:

```
python -m src.export_app app   # only after retraining
streamlit run app/streamlit_app.py
```

## Hosting

Live at **https://madrid-flat-prices-2018.streamlit.app**: Streamlit Community Cloud, deployed from this repo (main file `app/streamlit_app.py`, Python 3.12). Every push to `main` redeploys it.

## Data

The files in `assets/` are derived from [idealista18](https://github.com/paezha/idealista18) (Rey-Blanco, Arbués, López and Páez, 2024) and shared under the same license, ODbL 1.0.
