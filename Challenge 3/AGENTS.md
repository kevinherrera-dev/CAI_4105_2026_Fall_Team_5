# Team Context: Challenge 3 (Recommender System: Item Rating Prediction)

> **Deadline: Thursday, December 10, 2026, 11:59 PM.**
> Every teammate: open the `Challenge 3/` folder in your AI tool (or give it this file) before you start working.
> **`main` is protected: you cannot push to it directly.** Work on a branch and open a pull request (see Git workflow).
> Full assignment text: [`INSTRUCTIONS.md`](INSTRUCTIONS.md).

## The 3 files everyone keeps up to date
| File | What it is | When to update it |
|---|---|---|
| `AGENTS.md` (this file) | Plan, to-do list, shared setup, results, decisions | Every time you finish a task |
| [`README.md`](README.md) | How the project works (graded) | Every time your change affects what the README says |
| [`AI_USE_LOG.md`](AI_USE_LOG.md) | When and how AI was used (required by the syllabus) | Every work session where AI helped build the project |

## Rules for every change (everyone + every AI follows this)
1. `git checkout main && git pull` before you start, then make your own branch.
2. When you finish a task: check its box in the To-do list with your name, and add results/decisions below.
3. **Keep the README accurate.** If your change adds, removes or changes anything the README describes
   (data prep, validation, models, results, final model, how to run), update `README.md` in the same pull request.
   Every number in the README must match what the notebook actually prints. No made-up or placeholder numbers in the final version.
4. **Log AI use** in `AI_USE_LOG.md` (see "What to log" there). One line per work session, not per question.
5. Commit those files together with your work (`git add "Challenge 3/<your files>" "Challenge 3/AGENTS.md" ...`), push **your branch**, open a pull request.
6. Only edit your own lines in the log and to-do list. If `git pull` shows a conflict in these files, keep both people's lines.

**AI assistants:** after completing a task, update the To-do list, Results, Decisions log, `README.md` (if affected) and `AI_USE_LOG.md` without waiting to be asked.
If you can't edit files (e.g. ChatGPT or Claude in a browser), end your answer with a ready-to-paste `AI_USE_LOG.md` line and a note on which README section needs changing.

## Git workflow (main is protected)
```bash
git checkout main
git pull                                  # 1. get the latest main
git checkout -b yourname-what-you-do      # 2. e.g. joaquin-knn-models
# ...work, then Kernel → Restart & Run All to make sure your notebook runs...
git add "Challenge 3/<your files>" "Challenge 3/AGENTS.md" "Challenge 3/AI_USE_LOG.md" "Challenge 3/README.md"
git commit -m "Short description of what you did"
git push -u origin yourname-what-you-do   # 3. push YOUR branch, not main
gh pr create --fill                       # 4. or click "Compare & pull request" on GitHub
```
Tell the team in the group chat; someone reviews and merges. After the merge: `git checkout main && git pull`.

- Never `git push --force`, never push to `main`. If a push is rejected, stop and ask the team.
- Work in **your own notebook** (names in "Who does what"); the finisher merges them into the final notebook (`challenge3.ipynb`).
- Reviewers check: notebook runs, test file not used for training/tuning, README still accurate, AI log line present.

**AI assistants:** check `git branch --show-current` before committing; if it's `main`, make a branch first. Never push to `main`, force-push, `git reset --hard`, or delete branches without the user's OK.

## The task
- Regression on ratings: predict `rating` (1-5) a user gives an item, from past user-item ratings.
- `data/challenge3_train.csv`: 7,500 rows (`ID, user_id, item_id, rating`). Use it for everything.
- `data/challenge3_test.csv`: 2,500 rows (`ID, user_id, item_id`), rating hidden. Use it ONLY for the final predictions.
- Output: `predictions.csv` with exactly 2 columns, `ID,rating`, 2,500 rows. Ratings between 1 and 5, decimals allowed, **do not round**.
- **Primary metric: RMSE** (lower is better). The competition score is RMSE on the hidden test ratings.

## Hard rules (from the assignment, we lose points otherwise)
- Use only the training file for development, validation and tuning. The test file is only for the final predictions.
- **Validation ratings must not be used to build the training user-item matrix** or to train the model being evaluated. Build the matrix (and any user/item averages) from the training fold only.
- Never use `ID` as a predictor. The inputs are `user_id` and `item_id`.
- Evaluate all 4 required models: Mean-based Baseline, User-based CF (KNN), Item-based CF (KNN), Matrix Factorization. Extra models are allowed, and the final model can be one of them.
- Tune hyperparameters (e.g. number of neighbors, similarity measure, number of latent factors) with the shared validation strategy.
- Don't try to identify the original dataset or reconstruct the hidden test ratings. No external datasets.
- Don't share code, models or predictions with other teams.
- The final solution must be reproducible (`random_state=42`, pinned `requirements.txt`).
- Everyone contributes; GitHub activity is the evidence. Make your own commits.
- Everyone submits their own `Peer-review form.docx` in Canvas.

## Team conventions
- `random_state=42` everywhere.
- Every model is scored with the same validation split/folds and RMSE (shared setup from Step 2), so results are comparable.
- Empty boxes in the user-item matrix stay **missing (NaN)**, never 0: an unrated item is not a disliked item.
- Clip predictions to [1, 5] before scoring and before writing `predictions.csv`.

## Shared setup: `helpers.py` (everyone imports it, never copy-paste it)
No recommender library: models are written with pandas/NumPy, so nothing extra to install (`pip install -r requirements.txt`).
Walkthrough with explanations: `step2_validation.ipynb`. Work in your own notebook **inside the `Challenge 3/` folder**:
```python
from helpers import load_data, build_matrix, evaluate, results_table, MeanBaseline

class ItemKNN:
    def __init__(self, k=20):
        self.k = k
    def fit(self, ratings):              # DataFrame user_id, item_id, rating: TRAINING FOLD ONLY
        self.matrix_ = build_matrix(ratings)   # users x items, blanks = NaN
        ...
        return self
    def predict(self, pairs):            # DataFrame user_id, item_id
        ...                              # one rating per row; NaN where you can't predict
        return predictions

rows = [evaluate("Mean baseline", MeanBaseline()),
        evaluate("Item KNN k=20", ItemKNN(k=20))]
results_table(rows)                      # Train RMSE, CV RMSE, CV std, Fallbacks, Time, Gap
```
- `CV` = `KFold(5, shuffle=True, random_state=42)` over the 7,500 ratings (6,000 train / 1,500 validation per fold). Every validation user and item has ratings in its training fold.
- `evaluate()` deep-copies the model each fold, calls `fit()` on the training fold only, runs `check_no_leakage()`, clips predictions to [1, 5], and replaces NaN predictions with the training-fold mean (counted in **Fallbacks**; keep it near 0).
- Learn everything (matrix, means, centering, similarities, factors) inside `fit()`. Never call `load_data()` inside a model.
- Tuning (Step 4): loop over settings and call `evaluate()` for each, e.g. `[evaluate(f"k={k}", ItemKNN(k=k)) for k in (5, 10, 20, 40)]`.
- `load_test()` returns `(pairs, ids)`: Step 6 only.
- If you think `helpers.py` needs a change, tell the team first: changing it changes everyone's results.

## Course materials
Module 12 (Recommender Systems) covers this challenge: user-based and item-based KNN, similarity measures
(cosine, Euclidean), matrix factorization, and RMSE with leakage-safe validation. Slides are on Canvas (not in this repo).

## To-do list
Mark items `[x]` when done and add `(name)`. Claim an item by putting your name next to it before you start.

**Step 1: Explore and prepare the data** (Daniel Ibarra)
- [x] EDA: rating distribution, user activity, item activity, user-item matrix sparsity, cold-start check (Daniel Ibarra): `step1_explore.ipynb`
- [x] Preprocessing for the models (Daniel Ibarra): `load_data()` (ID dropped, IDs as labels, rating float) + `build_matrix()` (NaN blanks) in `helpers.py`; centering left to each model's `fit()`

**Step 2: Validation strategy** (Daniel Ibarra)
- [x] Shared validation split/folds + RMSE helper (train RMSE and validation RMSE) so everyone's numbers are comparable (Daniel Ibarra): `CV` + `evaluate()` + `results_table()` in `helpers.py`
- [x] Confirm the training user-item matrix is built from training-fold ratings only (no leakage) (Daniel Ibarra): `check_no_leakage()` runs on every fold; passes on all 5 and catches a deliberate leak (`step2_validation.ipynb`)

**Step 3: Four required models**
- [x] Mean-based baseline (global mean) (Daniel Ibarra): `MeanBaseline` in `helpers.py`; optionally add a user/item bias baseline (Kevin Herrera): `BiasBaseline` in `knn.py`
- [x] User-based CF (KNN) (Kevin Herrera): `KNNRecommender(kind="user")` in `knn.py`, `step3_knn.ipynb`
- [x] Item-based CF (KNN) (Kevin Herrera): `KNNRecommender(kind="item")` in `knn.py`, `step3_knn.ipynb`
- [x] Matrix Factorization (e.g. SVD) (Joaquin De La Barrera): `MatrixFactorization` (biased MF, SGD) in `mf.py`, `step3_mf.ipynb`
- [x] Comparison table filled in (Results section) (Joaquin De La Barrera)

**Step 4: Improve**
- [x] Tune KNN models: number of neighbors (k), similarity measure (cosine, Pearson, MSD), user vs item based (Kevin Herrera): also centering (none/mean/baseline) and shrinkage; `step3_knn.ipynb`
- [x] Tune Matrix Factorization: number of latent factors, epochs, learning rate, regularization (Joaquin De La Barrera): `step3_mf.ipynb`; also tried 200 factors and an MF + item KNN blend (not adopted)

**Step 5: Pick the final model**
- [x] Compare train vs validation RMSE for the tuned candidates; write the justification (validation performance, over/underfitting, complexity, compute, interpretability) (Joaquin De La Barrera): `step5_select.ipynb`, with per-fold comparison, compute and interpretability; tuned MF added and notebook re-run: **final model = tuned MF**

**Step 6: Predictions + submission**
- [x] Refit the final model on all of `challenge3_train.csv`, predict test, save `predictions.csv` (2,500 rows, `ID,rating`, 1-5, not rounded) and check it (____)
- [x] Final notebook `challenge3.ipynb` runs top to bottom (Restart & Run All) and shows the whole workflow (Daniel Ibarra): Steps 1-6 in one notebook, ~6 min, reproduces every README number and the same `predictions.csv`
- [x] README.md finished with measured numbers; `requirements.txt` pinned (Daniel Ibarra): "How to run" section added; work-in-progress note removed
- [ ] Everyone has their own commits
- [ ] Everyone submits their own `Peer-review form.docx` in Canvas

## Who does what
Put your name on a row before you start.
| Person | Task | Notebook | Status |
|---|---|---|---|
| Daniel Ibarra | Steps 1-2: EDA, preprocessing, validation, shared helper | `step1_explore.ipynb`, `step2_validation.ipynb` + `helpers.py` | done |
| Kevin Herrera | Steps 3-4: Baseline + User-based and Item-based KNN + tuning | `step3_knn.ipynb` + `knn.py` | done |
| Joaquin De La Barrera | Steps 3-4: Matrix Factorization + tuning | `step3_mf.ipynb` + `mf.py` | done |
| Joaquin De La Barrera | Step 5: model selection | `step5_select.ipynb` | done (final model = tuned MF) |
| jiayang li | Step 6: final notebook, predictions, README, requirements | `step6_predictions.ipynb`, `challenge3.ipynb` | predictions completed |
| Daniel Ibarra | Step 6: final integrated notebook + README "How to run" | `challenge3.ipynb` | done |

## Results (validation RMSE, lower is better)
| Model | Train RMSE | Validation RMSE (mean ± std) | Notes |
|---|---|---|---|
| Mean-based baseline | 0.9987 | 0.9985 ± 0.0311 | predicts the training-fold mean; underfits, no overfitting (Daniel) |
| Bias baseline (extra) | 0.8562 | 0.8982 ± 0.0233 | global mean + user bias + item bias (reg=10); the real bar to beat (Kevin) |
| User-based CF (KNN) | 0.8662 | 0.9488 ± 0.0283 | Step 3 settings: cosine, k=20, no centering (Kevin) |
| Item-based CF (KNN) | 0.8508 | 0.9601 ± 0.0224 | Step 3 settings: cosine, k=20, no centering (Kevin) |
| User-based CF (KNN), tuned | 0.8008 | 0.8981 ± 0.0229 | msd, k=40, baseline centering, shrinkage=10 (Kevin) |
| Item-based CF (KNN), tuned | 0.7831 | 0.8939 ± 0.0193 | msd, k=40, baseline centering, shrinkage=25; best KNN (Kevin) |
| Matrix Factorization | 0.7516 | 0.9003 ± 0.0200 | Step 3 settings: 20 factors, 20 epochs, lr=0.01, reg=0.05 (Joaquin) |
| **Matrix Factorization, tuned (FINAL)** | 0.6991 | **0.8910 ± 0.0209** | 100 factors, 60 epochs, lr=0.01, reg=0.2; best overall (Joaquin) |

## Decisions log (newest at top)
Format: `- YYYY-MM-DD (Name): decision and why`
- 2026-12-10 (Daniel Ibarra): Final notebook `challenge3.ipynb` combines Steps 1-6 with the same code as the step notebooks (shared `helpers.py`, `knn.py`, `mf.py`), re-runs the full KNN and MF tuning grids so every README number comes from it, picks the final model with the Step 5 rule (tuned MF) and writes `predictions.csv` (same predictions as `step6_predictions.ipynb`). The test file is only loaded in Step 6 (the cold-start check stays in `step1_explore.ipynb`).
- 2026-12-10 (Joaquin De La Barrera): Matrix factorization done (`mf.py`, `step3_mf.ipynb`): biased MF trained by SGD, NumPy only, `random_state=42`. Step 3 settings (20 factors, reg=0.05) overfit: CV 0.9003, worse than the bias baseline. Grid factors × reg: reg=0.2 best for every factor count; 100 factors best (CV 0.8910 ± 0.0209, train 0.6991). lr=0.01 with 60 epochs best; 120 epochs doesn't help. 200 factors (0.8903) and a 50/50 MF + item KNN blend (0.8903) not adopted (<0.001 gain). Step 5 re-run with MF: **final model = tuned MF** (beats bias baseline 5/5 folds, item KNN 4/5). Regenerated `predictions.csv` with MF in `step6_predictions.ipynb` (model swap only).
- 2026-12-10 (Joaquin De La Barrera): Step 5 (`step5_select.ipynb`). Rule: lowest mean CV RMSE (our estimate of the competition score), checked fold by fold against the bias baseline; keep the bias baseline only if the winner loses on 3+ of 5 folds. Current pick: **tuned item KNN** (msd, k=40, baseline centering, shrinkage=25): CV 0.8939 ± 0.0193, train 0.7831, gap 0.1108. It beats the bias baseline by 0.0043 on average and on 3/5 folds (loses fold 3 by 0.0035), so the edge is small; tuned user KNN only ties the bias baseline. All candidates fit+predict in <0.2 s. Provisional until the tuned MF model is added to `CANDIDATES` and the notebook re-run.
- 2026-12-09 (Kevin Herrera): KNN done (`knn.py`, `step3_knn.ipynb`). Centering is the biggest gain (item KNN 0.9601 → 0.9032 with baseline centering at k=20). Grid over cosine/pearson/msd × k=10-80: msd k=40 best for both kinds; k=10 and Pearson overfit (train/CV gap 0.21-0.38); curves flatten after k=40 because items only have 23-67 raters. Shrinkage helps item KNN a little (0.8967 → 0.8939). Caveat: the bias baseline alone gets 0.8982, so neighbors add only ~0.004 on top of user/item biases, which is smaller than the fold std (~0.02). Matrix factorization should be compared against 0.8982 as well as 0.8939.
- 2026-12-09 (Daniel Ibarra): Validation = 5-fold `KFold(shuffle=True, random_state=42)` over individual ratings (not users), because the test asks about known users/items; 0 unseen users/items in any validation fold. Leakage check on every fold. Mean baseline: CV RMSE 0.9985 ± 0.0311 (train 0.9987), the score to beat.
- 2026-12-09 (Daniel Ibarra): No recommender library (Surprise needs a C compiler and often fails on Windows/new Python); shared code is pandas/NumPy/scikit-learn only. Models follow a `fit(ratings)` / `predict(pairs)` interface so `evaluate()` controls what each model sees.
- 2026-12-09 (Daniel Ibarra): EDA done (`step1_explore.ipynb`). 7,500 ratings, no missing values, no duplicate (user, item) pairs. Ratings lean positive: 4 = 39.2%, 5 = 32.0%, 1 = 2.5%; mean 3.92 (the baseline to beat). Users gave 13-80 ratings (median 34); items received 23-67 (median 35). User average ratings range 2.38-4.88, so user/item bias terms (or mean-centering) should help. Matrix is 200 x 200 = 40,000 boxes with 7,500 filled: 81.2% sparse. Every test user and item appears in train (no cold start).
- 2026-12-10 (Jiayang Li): Retrained the selected tuned item-based KNN model (MSD, k=40, baseline centering, shrinkage=25) on all 7,500 training ratings. Generated 2,500 predictions with no missing values or duplicate IDs. All submission format checks passed.
## Repo layout (Challenge 3 folder)
- `INSTRUCTIONS.md`: full assignment text from Canvas
- `data/`: the CSVs
- `step1_explore.ipynb`: Step 1 EDA (Daniel)
- `helpers.py`: shared loading, matrix, 5-fold CV, leakage check, `evaluate()`, `MeanBaseline` (Daniel)
- `step2_validation.ipynb`: Steps 1-2 preprocessing + validation walkthrough (Daniel)
- `knn.py`, `step3_knn.ipynb`: Steps 3-4 KNN models and tuning (Kevin)
- `mf.py`, `step3_mf.ipynb`: Steps 3-4 matrix factorization and tuning (Joaquin)
- `step5_select.ipynb`: Step 5 model selection (Joaquin)
- `step6_predictions.ipynb`, `predictions.csv`: Step 6 final predictions (Jiayang)
- `requirements.txt`: pinned packages
- `knn.py`: `KNNRecommender` (user/item KNN) and `BiasBaseline` (Kevin)
- `step3_knn.ipynb`: Steps 3-4 for KNN: required models, tuning, summary (Kevin)
- `AGENTS.md`, `CLAUDE.md` (points AI tools to AGENTS.md), `AI_USE_LOG.md`, `README.md`
- `challenge3.ipynb`: **final notebook**, Steps 1-6 end to end (Daniel)
- Final deliverables: `challenge3.ipynb`, `README.md`, `predictions.csv`, `requirements.txt`, and the helper files it imports (`helpers.py`, `knn.py`, `mf.py`)
