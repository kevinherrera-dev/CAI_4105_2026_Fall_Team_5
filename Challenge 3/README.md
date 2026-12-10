# Challenge 3: Recommender System (Item Rating Prediction)

> **Work in progress.** Sections marked _TBD_ are filled in as each step is finished.
> Every number here must match what the final notebook prints.

Predict the rating (1-5) a user would give an item, using 7,500 past ratings from 200 users on 200 items.
Final predictions are scored with RMSE (lower is better).

## How to run
_TBD_ (final notebook name, environment setup from `requirements.txt`, expected run time).

## Approach

### 1. Data preparation
Exploration is in `step1_explore.ipynb`:
- 7,500 ratings, no missing values, no duplicate (user, item) pairs, ratings 1-5.
- Ratings lean positive: 4 stars is most common (39.2%), then 5 (32.0%); mean rating 3.92.
- Each user gave 13-80 ratings (median 34); each item received 23-67 ratings (median 35).
- User average ratings range from 2.38 to 4.88, so users differ in how harshly they rate.
- The 200 x 200 user-item matrix has 7,500 of 40,000 entries filled: **81.2% sparse**.
- Every user and item in the test file also appears in training (no cold-start cases).

Preprocessing (`helpers.py`, walkthrough in `step2_validation.ipynb`):
- `ID` is dropped; `user_id` and `item_id` are treated as labels (never scaled or one-hot encoded); ratings are floats.
- Models build the user x item matrix from their training ratings, leaving unrated boxes as missing (NaN), never 0.
- Any per-user or per-item centering is computed inside each model from training ratings only.

### 2. Validation strategy
5-fold cross-validation over the 7,500 training ratings (`KFold`, shuffled, `random_state=42`): each fold trains on 6,000 ratings and is scored on the 1,500 held-out ratings, and every model uses the same folds. Ratings (not users) are split, matching the test set, where every user and item already appears in training; no validation fold contains an unseen user or item.

Metric: RMSE, reported as train RMSE and validation RMSE (mean ± std over the 5 folds). Predictions are clipped to [1, 5].

No leakage: each fold's model is fit only on that fold's training ratings, and a check on every fold confirms no validation rating appears in the training user-item matrix.

### 3. Models evaluated
| Model | Train RMSE | Validation RMSE (5-fold mean ± std) | Notes |
|---|---|---|---|
| Mean-based baseline | 0.9987 | 0.9985 ± 0.0311 | Predicts the training mean rating |
| User-based CF (KNN) | | | |
| Item-based CF (KNN) | | | |
| Matrix Factorization | | | |

### 4. Improvements (hyperparameter tuning)
_TBD_.

### 5. Final model
_TBD_: which model, why (validation performance, over/underfitting, complexity, compute, interpretability), and its final validation RMSE.

### 6. Predictions
Prediction generation is implemented in `step6_predictions.ipynb`.

The current candidate, tuned item-based KNN, was retrained
on all 7,500 training ratings to generate predictions for
the 2,500 test observations.

Submission validation results:

| Check | Result |
|---|---|
| Number of predictions | 2,500 |
| Columns | ID, rating |
| Unique IDs | 2,500 |
| Missing values | 0 |
| Original ID order | Preserved |
| Minimum predicted rating | 2.2448 |
| Maximum predicted rating | 5.0000 |

Predictions are clipped to [1, 5] without rounding.

The prediction workflow has been tested successfully.
The final predictions will be regenerated if the selected
model changes after matrix factorization is evaluated.

## Use of AI
AI tools were used and are documented in [`AI_USE_LOG.md`](AI_USE_LOG.md).
