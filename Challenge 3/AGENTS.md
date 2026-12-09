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

## Shared setup
_TBD in Step 2 (Daniel Ibarra)._ This section will say which library and validation split everyone uses
(e.g. 5-fold CV on the training ratings) and how to call the shared evaluate helper. Don't start Step 3 numbers
until this is merged, or your results won't be comparable.

## Course materials
Module 12 (Recommender Systems) covers this challenge: user-based and item-based KNN, similarity measures
(cosine, Euclidean), matrix factorization, and RMSE with leakage-safe validation. Slides are on Canvas (not in this repo).

## To-do list
Mark items `[x]` when done and add `(name)`. Claim an item by putting your name next to it before you start.

**Step 1: Explore and prepare the data** (Daniel Ibarra)
- [x] EDA: rating distribution, user activity, item activity, user-item matrix sparsity, cold-start check (Daniel Ibarra): `step1_explore.ipynb`
- [ ] Preprocessing for the models (load ratings into the format the chosen library needs, ratings scale 1-5)

**Step 2: Validation strategy** (Daniel Ibarra)
- [ ] Shared validation split/folds + RMSE helper (train RMSE and validation RMSE) so everyone's numbers are comparable
- [ ] Confirm the training user-item matrix is built from training-fold ratings only (no leakage)

**Step 3: Four required models**
- [ ] Mean-based baseline (global mean; optionally user/item bias baseline) (____)
- [ ] User-based CF (KNN) (____)
- [ ] Item-based CF (KNN) (____)
- [ ] Matrix Factorization (e.g. SVD) (____)
- [ ] Comparison table filled in (Results section)

**Step 4: Improve**
- [ ] Tune KNN models: number of neighbors (k), similarity measure (cosine, Pearson, MSD), user vs item based (____)
- [ ] Tune Matrix Factorization: number of latent factors, epochs, learning rate, regularization (____)

**Step 5: Pick the final model**
- [ ] Compare train vs validation RMSE for the tuned candidates; write the justification (validation performance, over/underfitting, complexity, compute, interpretability) (____)

**Step 6: Predictions + submission**
- [ ] Refit the final model on all of `challenge3_train.csv`, predict test, save `predictions.csv` (2,500 rows, `ID,rating`, 1-5, not rounded) and check it (____)
- [ ] Final notebook `challenge3.ipynb` runs top to bottom (Restart & Run All) and shows the whole workflow (____)
- [ ] README.md finished with measured numbers; `requirements.txt` pinned (____)
- [ ] Everyone has their own commits
- [ ] Everyone submits their own `Peer-review form.docx` in Canvas

## Who does what
Put your name on a row before you start.
| Person | Task | Notebook | Status |
|---|---|---|---|
| Daniel Ibarra | Steps 1-2: EDA, preprocessing, validation, shared helper | `step1_explore.ipynb` (+ shared helper) | EDA done; preprocessing + validation next |
| ____ | Steps 3-4: Baseline + User-based and Item-based KNN + tuning | `step3_knn.ipynb` | |
| ____ | Steps 3-4: Matrix Factorization + tuning | `step3_mf.ipynb` | |
| ____ | Steps 5-6: model selection, final notebook, predictions, README, requirements | `challenge3.ipynb` | |

## Results (validation RMSE, lower is better)
| Model | Train RMSE | Validation RMSE (mean ± std) | Notes |
|---|---|---|---|
| Mean-based baseline | | | |
| User-based CF (KNN) | | | |
| Item-based CF (KNN) | | | |
| Matrix Factorization | | | |

## Decisions log (newest at top)
Format: `- YYYY-MM-DD (Name): decision and why`
- 2026-12-09 (Daniel Ibarra): EDA done (`step1_explore.ipynb`). 7,500 ratings, no missing values, no duplicate (user, item) pairs. Ratings lean positive: 4 = 39.2%, 5 = 32.0%, 1 = 2.5%; mean 3.92 (the baseline to beat). Users gave 13-80 ratings (median 34); items received 23-67 (median 35). User average ratings range 2.38-4.88, so user/item bias terms (or mean-centering) should help. Matrix is 200 x 200 = 40,000 boxes with 7,500 filled: 81.2% sparse. Every test user and item appears in train (no cold start).

## Repo layout (Challenge 3 folder)
- `INSTRUCTIONS.md`: full assignment text from Canvas
- `data/`: the CSVs
- `step1_explore.ipynb`: Step 1 EDA (Daniel)
- `AGENTS.md`, `CLAUDE.md` (points AI tools to AGENTS.md), `AI_USE_LOG.md`, `README.md`
- Final deliverables (to come): `challenge3.ipynb`, `predictions.csv`, `requirements.txt`, any helper `.py` the notebook imports
