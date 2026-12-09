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

Preprocessing: _TBD_.

### 2. Validation strategy
_TBD_. Primary metric: RMSE. Validation ratings are never used to build the training user-item matrix.

### 3. Models evaluated
| Model | Train RMSE | Validation RMSE | Notes |
|---|---|---|---|
| Mean-based baseline | | | |
| User-based CF (KNN) | | | |
| Item-based CF (KNN) | | | |
| Matrix Factorization | | | |

### 4. Improvements (hyperparameter tuning)
_TBD_.

### 5. Final model
_TBD_: which model, why (validation performance, over/underfitting, complexity, compute, interpretability), and its final validation RMSE.

### 6. Predictions
_TBD_: `predictions.csv`, 2,500 rows, columns `ID,rating`, ratings between 1 and 5 (not rounded).

## Use of AI
AI tools were used and are documented in [`AI_USE_LOG.md`](AI_USE_LOG.md).
