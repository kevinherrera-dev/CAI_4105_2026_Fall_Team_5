# AI Use Log: Challenge 3

The course syllabus allows AI with three principles:
1. AI cannot pass this course.
2. AI contributions must be attributed and true.
3. The use of AI tools should be open and documented.

This file is how our team documents it.

## What to log
**Log it** when AI did real work on the project in a session, for example:
- wrote or changed notebook code, the README, or other project files
- chose or suggested an approach we used (validation, models, hyperparameters, final model)
- ran, checked or debugged the notebook

**No need to log** quick questions that didn't produce project work (e.g. "what does RMSE mean?", "how do I rename a folder?").

**Also log manual work** when you did a meaningful part yourself (ran and checked results, reviewed a PR, wrote a section), so it's clear who did what.

## Rules
- One line per work session per person, newest at the bottom.
- Be honest and specific: name the tool, say what it produced, say what you checked yourself. Never mark AI-written code as manual.
- Only edit your own lines.

## Format
`- YYYY-MM-DD | Name | Tool (or "manual") | What AI did / what you did yourself`

## Log
- 2026-12-09 | Daniel Ibarra | Claude Code | Explained the Step 1 task (rating distribution, user/item activity, sparsity, recommender preprocessing); wrote and ran `step1_explore.ipynb` (data checks, rating distribution, user and item activity, user average ratings, user-item matrix sparsity, cold-start check, summary).
- 2026-12-09 | Daniel Ibarra | Claude Code | Set up the Challenge 3 team files: CLAUDE.md, AGENTS.md, AI_USE_LOG.md, INSTRUCTIONS.md (assignment text) and the README skeleton.
- 2026-12-09 | Daniel Ibarra | Claude Code | Wrote `helpers.py` (data loading, user-item matrix, 5-fold CV, leakage check, `evaluate()` with train/CV RMSE, results table, mean baseline), `step2_validation.ipynb` (Steps 1-2 walkthrough) and `requirements.txt`; ran the notebook; explained preprocessing, cross-validation, leakage and RMSE; updated AGENTS.md and README.md.
- 2026-12-09 | Jiayang Li | Claude Code | Generated the model comparison and prediction code. I configured Colab, ran the baseline evaluation, and verified the results.
- 2026-12-10 | Jiayang Li | Claude Code | Assisted with writing and debugging the Step 6 notebook, prediction generation, submission checks, and documentation. I ran the notebook, verified all 2,500 predictions, and uploaded the notebook to GitHub.
- 2026-12-09 | Kevin Herrera | Claude Code | Reviewed PR #14 (checked the notebook outputs, that the numbers match the README, and that the test file isn't used) and approved/merged it. Claude wrote `knn.py` (user/item KNN with cosine/Pearson/MSD similarity, mean/baseline centering, shrinkage; bias baseline) and `step3_knn.ipynb` (Step 3 KNN models, Step 4 tuning of centering, similarity, k and shrinkage, summary), ran it top to bottom, and updated AGENTS.md and README.md. I chose to take the KNN part and reviewed the results.
- 2026-12-10 | Joaquin De La Barrera | Claude | Claude re-ran Kevin's `step3_knn.ipynb` to review PR #15 (all RMSEs matched); I approved and merged it. Claude wrote and ran `step5_select.ipynb` (candidate comparison, per-fold check vs the bias baseline, compute timing, complexity/interpretability table, selection rule) and updated AGENTS.md and README.md; Claude's first rule picked the bias baseline, and it was changed to lowest CV RMSE with a fold-by-fold check because the competition is scored on RMSE.
- 2026-12-10 | Joaquin De La Barrera | Claude | Claude wrote `mf.py` (biased matrix factorization trained by SGD) and `step3_mf.ipynb` (Step 3 MF, Step 4 tuning of factors, regularization, epochs and learning rate, 200-factor and blend checks), added tuned MF to `step5_select.ipynb` and re-ran it (MF selected), switched the model in `step6_predictions.ipynb` to MF and regenerated `predictions.csv`, and updated AGENTS.md and README.md. Claude caught and fixed a bug in its no-bias MF variant and a wrong claim about overfitting before committing. I asked for the MF steps and reviewed the results.
- 2026-12-10 | Daniel Ibarra | Claude | Claude checked PR #18 (merges cleanly, valid predictions, test file only used in Step 6) and approved and merged it at my go-ahead. Claude wrote `challenge3.ipynb` (Steps 1-6 end to end, reusing `helpers.py`, `knn.py`, `mf.py`), ran it top to bottom and checked every README number and `predictions.csv` against it, wrote the README "How to run" section, and updated AGENTS.md. I asked for these and review the pull request before it merges.
