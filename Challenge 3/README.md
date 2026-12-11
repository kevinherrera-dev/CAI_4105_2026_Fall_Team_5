# Challenge 3: Recommender System (Item Rating Prediction)

> Every number here is printed by the final notebook, `challenge3.ipynb`.

Predict the rating (1-5) a user would give an item, using 7,500 past ratings from 200 users on 200 items.
Final predictions are scored with RMSE (lower is better).

## How to run
The final notebook is **`challenge3.ipynb`**: the complete workflow, from loading the data to writing `predictions.csv`.

```bash
cd "Challenge 3"
pip install -r requirements.txt        # pinned versions (Python 3.10+)
jupyter notebook challenge3.ipynb      # then Kernel → Restart & Run All
```

- Run time: about 6 minutes on a laptop, almost all of it the matrix factorization tuning grid (Step 4).
- Reproducible: everything uses `random_state=42`, so every run prints the same numbers and writes the same `predictions.csv`.
- The notebook imports `helpers.py` (data loading, 5-fold CV, RMSE, leakage check, mean baseline), `knn.py` (KNN models and bias baseline) and `mf.py` (matrix factorization), and reads `data/challenge3_train.csv`. The test file is only used in Step 6.
- The step notebooks (`step1_explore`, `step2_validation`, `step3_knn`, `step3_mf`, `step5_select`, `step6_predictions`) hold each step in more detail.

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
| Matrix Factorization | 0.7516 | 0.9003 ± 0.0200 | Biased MF (SVD-style) trained by SGD: 20 factors, 20 epochs, lr=0.01, reg=0.05 |

KNN models are in `knn.py` (pandas/NumPy, no recommender library), explained and evaluated in `step3_knn.ipynb`.
Matrix factorization is in `mf.py` (NumPy, `random_state=42`), explained and evaluated in `step3_mf.ipynb`. Without the user/item bias terms the same MF scores 0.9905, so the biases carry most of the signal.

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

**Matrix factorization** (`step3_mf.ipynb`):
- **Factors and regularization** (grid: 5/20/50/100 factors × reg 0.05/0.1/0.2/0.3, 60 epochs, lr=0.01): reg=0.2 is best for every factor count. Weaker reg overfits, reg=0.3 underfits. Once regularized, more factors help a little (5 factors: 0.8952, 100 factors: 0.8910).
- **Epochs and learning rate** (30/60/120 × lr 0.005/0.01): lr=0.01 with 60 epochs is best (0.8910); 120 epochs lowers train RMSE but not CV RMSE.
- **200 factors** (0.8903) and a **50/50 blend with item KNN** (0.8903) gain less than 0.001 and were not adopted.

| Tuned model | Train RMSE | Validation RMSE | Settings |
|---|---|---|---|
| Matrix Factorization, tuned | 0.6991 | 0.8910 ± 0.0209 | 100 factors, 60 epochs, lr=0.01, reg=0.2 |

### 5. Final model
Comparison in `step5_select.ipynb` (train vs CV RMSE, per-fold comparison, compute, interpretability).

Rule: lowest mean CV RMSE, checked fold by fold against the bias baseline (the simpler model is kept if the winner loses on 3+ of 5 folds).

| Candidate | Train RMSE | Validation RMSE | Gap | Folds better than bias baseline |
|---|---|---|---|---|
| **Matrix Factorization, tuned** | 0.6991 | **0.8910 ± 0.0209** | 0.1919 | 5/5 |
| Item-based CF (KNN), tuned | 0.7831 | 0.8939 ± 0.0193 | 0.1108 | 3/5 |
| User-based CF (KNN), tuned | 0.8008 | 0.8981 ± 0.0229 | 0.0973 | 4/5 |
| Bias baseline | 0.8562 | 0.8982 ± 0.0233 | 0.0419 | n/a |
| Mean baseline | 0.9987 | 0.9985 ± 0.0311 | -0.0003 | 0/5 |

Final model: **tuned matrix factorization** (100 factors, 60 epochs, lr=0.01, reg=0.2, with user and item biases). **Final validation RMSE: 0.8910 ± 0.0209.**
- Validation: lowest CV RMSE. It beats the bias baseline on all 5 folds (by 0.0072 on average) and tuned item KNN on 4 of 5, so the small gain is consistent.
- Over/underfitting: largest train/CV gap (0.19), because 100 factors fit the training ratings closely; regularization (reg=0.2) keeps validation RMSE the best of all candidates, while weaker reg overfits and stronger reg underfits.
- Complexity and compute: the most complex candidate (biases + a 100-number vector per user and item, trained by SGD); fitting on all 7,500 ratings takes about 4 s, still negligible.
- Interpretability: lowest of the candidates (latent factors have no fixed meaning; the biases are readable). Tuned item KNN is the more interpretable runner-up; we chose MF because the competition is scored on RMSE.

### 6. Predictions
Prediction generation is in Step 6 of `challenge3.ipynb` (also in `step6_predictions.ipynb`).

The selected model, tuned matrix factorization, was retrained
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
| Minimum predicted rating | 2.4544 |
| Maximum predicted rating | 5.0000 |

Predictions are clipped to [1, 5] without rounding.

All submission checks passed, and the predictions
were saved in `predictions.csv`.

## Use of AI
AI tools were used and are documented in [`AI_USE_LOG.md`](AI_USE_LOG.md).
