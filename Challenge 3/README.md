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
| Bias baseline (extra) | 0.8562 | 0.8982 ± 0.0233 | Global mean + user bias + item bias |
| User-based CF (KNN) | 0.8662 | 0.9488 ± 0.0283 | Cosine similarity, k=20, weighted average of neighbors' ratings |
| Item-based CF (KNN) | 0.8508 | 0.9601 ± 0.0224 | Cosine similarity, k=20, weighted average of neighbors' ratings |
| Matrix Factorization | | | |

KNN models are in `knn.py` (pandas/NumPy, no recommender library), explained and evaluated in `step3_knn.ipynb`.

### 4. Improvements (hyperparameter tuning)
**KNN** (`step3_knn.ipynb`), tuned one setting at a time with the shared 5-fold CV:
- **Centering** (none / user mean / user+item baseline): the biggest gain. Neighbors adjust the user's baseline instead of averaging raw stars, which removes harsh vs generous raters. Item KNN at k=20: 0.9601 → 0.9032.
- **Similarity** (cosine, Pearson, MSD) **and k** (10-80): MSD with k=40 is best for both kinds. Small k and Pearson overfit (train/CV gap of 0.21-0.38 at k=10); results flatten after k=40 because each item has only 23-67 raters.
- **Shrinkage** (down-weights similarities based on few shared ratings): small extra gain for item KNN (0.8967 → 0.8939).

| Tuned model | Train RMSE | Validation RMSE | Settings |
|---|---|---|---|
| User-based CF (KNN), tuned | 0.8008 | 0.8981 ± 0.0229 | MSD, k=40, baseline centering, shrinkage=10 |
| Item-based CF (KNN), tuned | 0.7831 | 0.8939 ± 0.0193 | MSD, k=40, baseline centering, shrinkage=25 |

Most of the improvement comes from user and item biases: the bias baseline alone scores 0.8982, and the neighbors add about 0.004 for item KNN (less than the fold-to-fold std).

Matrix factorization tuning: _TBD_.

### 5. Final model
Comparison in `step5_select.ipynb` (train vs CV RMSE, per-fold comparison, compute, interpretability). **Provisional: matrix factorization is not added yet.**

Rule: lowest mean CV RMSE, checked fold by fold against the bias baseline (the simpler model is kept if the winner loses on 3+ of 5 folds).

| Candidate | Train RMSE | Validation RMSE | Gap | Folds better than bias baseline |
|---|---|---|---|---|
| **Item-based CF (KNN), tuned** | 0.7831 | **0.8939 ± 0.0193** | 0.1108 | 3/5 |
| User-based CF (KNN), tuned | 0.8008 | 0.8981 ± 0.0229 | 0.0973 | 4/5 |
| Bias baseline | 0.8562 | 0.8982 ± 0.0233 | 0.0419 | n/a |
| Mean baseline | 0.9987 | 0.9985 ± 0.0311 | -0.0003 | 0/5 |

Current choice: **tuned item-based KNN** (MSD similarity, k=40, baseline centering, shrinkage=25).
- Validation: lowest CV RMSE, 0.0043 better than the bias baseline on average (wins folds 1, 2 and 5, loses fold 3 by 0.0035, ties fold 4). A small edge, smaller than the fold std.
- Over/underfitting: moderate gap (0.11); smaller k and Pearson similarity overfit more (Step 4). The mean baseline underfits.
- Complexity and compute: user/item biases plus a 200 x 200 item similarity matrix, no training loop; fit + predict on all 7,500 ratings takes under 0.2 s.
- Interpretability: high; each prediction is the user's expected rating adjusted by how they rated the 40 most similar items.

### 6. Predictions
Prediction generation is implemented in `step6_predictions.ipynb`.

The selected model, tuned item-based KNN, was retrained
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

All submission checks passed, and the predictions
were saved in `predictions.csv`.

## Use of AI
AI tools were used and are documented in [`AI_USE_LOG.md`](AI_USE_LOG.md).
