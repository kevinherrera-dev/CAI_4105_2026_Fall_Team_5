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
- 2026-12-09 | Jiayang Li | ChatGPT | Generated the model comparison and prediction code. I configured Colab, ran the baseline evaluation, and verified the results.
- 2026-12-10 | Jiayang Li | ChatGPT | Assisted with writing and debugging the Step 6 notebook, prediction generation, submission checks, and documentation. I ran the notebook, verified all 2,500 predictions, and uploaded the notebook to GitHub.
- 
