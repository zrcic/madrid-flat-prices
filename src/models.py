"""The two models from 04-neural-network and 05-xgboost as functions,
so they can be trained again with different inputs (e.g. with location).

Both learn log(price) from `train`, stop early when the error on `stop_on`
(the validation flats) stops improving, and return predicted prices in euros
for `predict`.
"""

import numpy as np
import pandas as pd
import xgboost as xgb  # noqa: I001 -- must be imported before torch, see below
import torch
from torch import nn

# torch and xgboost each bring their own OpenMP library (libomp). On macOS,
# XGBoost crashes (segmentation fault) when torch was imported first. Importing
# xgboost first avoids it, so notebooks should import from src.models before
# importing torch themselves. Torch gets one thread; the network is small.
torch.set_num_threads(1)

# Numbers with a long right tail (a few huge values) go in as log, so a 1,000 m²
# flat doesn't dominate the scale. log1p handles zeros (no parking: 0).
LOG_NUMBERS = ["constructedarea", "caddwellingcount", "distance_to_city_center", "distance_to_metro",
               "distance_to_castellana", "parking_price"]


def network_inputs(flats: pd.DataFrame, numbers: list, flags: list, categories: list,
                   fit_on: pd.Series) -> pd.DataFrame:
    """One table of numbers the network can read.

    - numbers: log where the tail is long, missing values filled with the median
      plus a 0/1 column saying it was missing, then scaled to mean 0, std 1
    - flags: 0/1 as they are
    - categories: one 0/1 column per value (one-hot)

    `fit_on` marks the rows (train) whose mean, std and medians are used.
    """
    num = flats[numbers].astype("float64")
    for column in numbers:
        if column in LOG_NUMBERS:
            num[column] = np.log1p(num[column])
        if num[column].isna().any():
            num[column + "_missing"] = num[column].isna().astype(float)
            num[column] = num[column].fillna(num.loc[fit_on, column].median())
    scaled = [c for c in num.columns if not c.endswith("_missing")]
    num[scaled] = (num[scaled] - num.loc[fit_on, scaled].mean()) / num.loc[fit_on, scaled].std()
    return pd.concat([num, flats[flags].astype(float), pd.get_dummies(flats[categories], dtype=float)], axis=1)


def train_network(train: pd.DataFrame, predict: pd.DataFrame, stop_on: pd.DataFrame,
                  numbers: list, flags: list, categories: list,
                  hidden: tuple = (256, 128), epochs: int = 150, patience: int = 15,
                  lr: float = 3e-4, dropout: float = 0.2, weight_decay: float = 0.0,
                  seed: int = 0) -> tuple[pd.Series, pd.DataFrame]:
    """Neural network: inputs → 256 → 128 → 1, ReLU, dropout 0.2, Adam (lr 0.0003), batches of 256, MSE on scaled log(price).

    Keeps the weights from the epoch with the lowest validation error.
    Returns (predicted prices for `predict`, loss per epoch).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    both = pd.concat([train, stop_on, predict], keys=["train", "stop_on", "predict"])
    X_df = network_inputs(both, numbers, flags, categories, fit_on=both.index.get_level_values(0) == "train")
    X = {part: torch.tensor(X_df.loc[part].to_numpy(), dtype=torch.float32) for part in ["train", "stop_on", "predict"]}

    y_mean, y_std = train["log_price"].mean(), train["log_price"].std()
    y = {part: torch.tensor(((df["log_price"] - y_mean) / y_std).to_numpy(), dtype=torch.float32).reshape(-1, 1)
         for part, df in [("train", train), ("stop_on", stop_on)]}

    layers, width = [], X["train"].shape[1]
    for size in hidden:
        layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(dropout)]
        width = size
    model = nn.Sequential(*layers, nn.Linear(width, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    history, best, best_state, waited = [], np.inf, None, 0
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(X["train"]))
        for start in range(0, len(order), 256):
            batch = order[start:start + 256]
            optimizer.zero_grad()
            loss = loss_fn(model(X["train"][batch]), y["train"][batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_loss = loss_fn(model(X["train"]), y["train"]).item()
            val_loss = loss_fn(model(X["stop_on"]), y["stop_on"]).item()
        history.append({"epoch": epoch + 1, "train": train_loss, "validation": val_loss})
        if val_loss < best:
            best, best_state, waited = val_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            waited += 1
            if waited >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        predicted_log = model(X["predict"]).squeeze(1).numpy() * y_std + y_mean
    return pd.Series(np.exp(predicted_log), index=predict.index), pd.DataFrame(history)


def xgboost_inputs(df: pd.DataFrame, numbers: list, flags: list, category_values: dict) -> pd.DataFrame:
    """The table XGBoost reads: numbers and flags as float32, categories with a fixed list of values."""
    X = df[numbers + flags + list(category_values)].copy()
    for column in numbers + flags:
        X[column] = X[column].astype("float32")
    for column, values in category_values.items():
        X[column] = pd.Categorical(X[column], categories=values)
    return X


def train_xgboost(train: pd.DataFrame, predict: pd.DataFrame, stop_on: pd.DataFrame,
                  numbers: list, flags: list, categories: list,
                  seed: int = 0) -> tuple[pd.Series, xgb.XGBRegressor]:
    """XGBoost: trees of depth 8, learning rate 0.03, early stopping after 200 trees without improvement.

    Missing values and categories are handled by XGBoost itself.
    """
    all_flats = pd.concat([train, predict, stop_on])
    category_values = {column: sorted(all_flats[column].unique()) for column in categories}

    def inputs(df):
        return xgboost_inputs(df, numbers, flags, category_values)

    model = xgb.XGBRegressor(max_depth=8, learning_rate=0.03, n_estimators=5000, early_stopping_rounds=200,
                             subsample=0.8, colsample_bytree=0.7, min_child_weight=3,
                             enable_categorical=True, max_cat_to_onehot=1, tree_method="hist",
                             eval_metric="rmse", random_state=seed)
    model.fit(inputs(train), train["log_price"], eval_set=[(inputs(stop_on), stop_on["log_price"])], verbose=False)
    model.inputs = (numbers, flags, category_values)  # so the same table can be built again (src/explain.py, the app)
    return pd.Series(np.exp(model.predict(inputs(predict))), index=predict.index), model
