"""Shared setup for Challenge 3 (recommender system). Everyone imports this file.

Same data loading, same 5 folds, same RMSE for every model, so results are comparable.
If you think this file needs a change, tell the team first: changing it changes everyone's results.

Model interface (every model in this project follows it):

    class MyModel:
        def fit(self, ratings):        # ratings: DataFrame with user_id, item_id, rating
            ...                        # learn ONLY from these ratings
            return self
        def predict(self, pairs):      # pairs: DataFrame with user_id, item_id
            ...                        # return one predicted rating per row (array-like)

`evaluate()` gives each fold a fresh copy of the model, fits it on that fold's training
ratings only, and scores it on the held-out ratings. Predictions are clipped to [1, 5].
If a model returns NaN (it couldn't make a prediction), the training-fold mean rating
is used instead and the count is reported in the "Fallbacks" column.
"""
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

DATA_DIR = Path(__file__).resolve().parent / "data"
RANDOM_STATE = 42
RATING_MIN, RATING_MAX = 1.0, 5.0

# Validation strategy: 5-fold cross-validation over the 7,500 training ratings.
CV = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


# ---------------------------------------------------------------- data (Step 1)
def load_data():
    """Training ratings: user_id, item_id, rating (float). ID is dropped (never a predictor)."""
    df = pd.read_csv(DATA_DIR / "challenge3_train.csv")
    return df[["user_id", "item_id", "rating"]].astype({"rating": float})


def load_test():
    """Step 6 only. Returns (pairs, ids): the user/item pairs to predict and their IDs."""
    df = pd.read_csv(DATA_DIR / "challenge3_test.csv")
    return df[["user_id", "item_id"]], df["ID"]


def build_matrix(ratings):
    """User x item table from the given ratings. Unrated boxes stay NaN (missing), never 0."""
    return ratings.pivot(index="user_id", columns="item_id", values="rating")


# ---------------------------------------------------------------- scoring (Step 2)
def rmse(y_true, y_pred):
    """Root mean squared error: the typical size of a prediction's miss, in stars."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def check_no_leakage(train, val):
    """Fail loudly if any validation rating could have reached the training matrix."""
    train_pairs = set(zip(train["user_id"], train["item_id"]))
    shared = sum((u, i) in train_pairs for u, i in zip(val["user_id"], val["item_id"]))
    assert shared == 0, f"{shared} validation (user, item) pairs also appear in training"

    matrix = build_matrix(train)
    filled = sum(
        pd.notna(matrix.at[u, i])
        for u, i in zip(val["user_id"], val["item_id"])
        if u in matrix.index and i in matrix.columns
    )
    assert filled == 0, f"{filled} validation boxes are filled in the training matrix"


def _predict(model, pairs, fallback):
    pred = np.asarray(model.predict(pairs[["user_id", "item_id"]]), dtype=float)
    assert pred.shape == (len(pairs),), f"predict() returned {pred.shape}, expected ({len(pairs)},)"
    missing = int(np.isnan(pred).sum())
    pred = np.where(np.isnan(pred), fallback, pred)
    return np.clip(pred, RATING_MIN, RATING_MAX), missing


def evaluate(name, model, ratings=None, cv=CV):
    """5-fold CV. Returns one results row: train RMSE, validation RMSE (mean ± std), time."""
    ratings = load_data() if ratings is None else ratings
    train_scores, val_scores, fallbacks = [], [], 0
    start = time.perf_counter()
    for train_idx, val_idx in cv.split(ratings):
        train, val = ratings.iloc[train_idx], ratings.iloc[val_idx]
        check_no_leakage(train, val)
        fold_model = copy.deepcopy(model).fit(train)      # fresh model, training fold only
        mean = train["rating"].mean()
        pred_train, _ = _predict(fold_model, train, mean)
        pred_val, missing = _predict(fold_model, val, mean)
        train_scores.append(rmse(train["rating"], pred_train))
        val_scores.append(rmse(val["rating"], pred_val))
        fallbacks += missing
    return {
        "Model": name,
        "Train RMSE": np.mean(train_scores),
        "CV RMSE": np.mean(val_scores),
        "CV std": np.std(val_scores),
        "Fallbacks": fallbacks,
        "Time (s)": time.perf_counter() - start,
    }


def results_table(rows):
    """Results rows as a table, best (lowest) CV RMSE first."""
    table = pd.DataFrame(rows).sort_values("CV RMSE").reset_index(drop=True)
    table["Gap"] = table["CV RMSE"] - table["Train RMSE"]   # big gap = overfitting
    return table.round({"Train RMSE": 4, "CV RMSE": 4, "CV std": 4, "Gap": 4, "Time (s)": 2})


# ---------------------------------------------------------------- reference model
class MeanBaseline:
    """Required model 1: predict the training mean rating for every pair."""

    def fit(self, ratings):
        self.mean_ = ratings["rating"].mean()
        return self

    def predict(self, pairs):
        return np.full(len(pairs), self.mean_)
