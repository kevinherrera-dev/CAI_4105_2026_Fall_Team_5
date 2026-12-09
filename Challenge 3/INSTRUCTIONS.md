# Challenge 3 - Recommender System: Item Rating Prediction

Due Thursday, December 10, 2026, 11:59 PM. 20 points. (Copied from Canvas.)

## Goal

Develop a machine learning solution to predict the rating a user would assign to an item based on historical user-item interactions.

Your team will prepare the data, develop and compare recommender systems, improve their performance, and use the final model to generate predictions.

The challenge focuses on model development, validation, comparison, and improvement, with particular attention to collaborative filtering and matrix factorization.

## Data

You will receive two datasets containing 10,000 ratings from 200 users for 200 items. The data have already undergone basic cleaning.

1. Training dataset (`challenge3_train.csv`):
   - 7,500 observations, including the target variable.
   - Use this dataset to develop and validate your models.
   - The target is `rating`.
2. Test dataset (`challenge3_test.csv`):
   - 2,500 observations without the target variable.
   - Use this dataset only to generate your final predictions.

The `user_id` and `item_id` variables identify users and items, respectively. Ratings range from 1 to 5.

The `ID` variable uniquely identifies each observation. Do not use `ID` as a predictor.

## Tasks

### 1. Prepare the Data
Explore the data sufficiently to understand the prediction problem, including the distribution of ratings, user and item activity, and the sparsity of the user-item matrix.

Apply appropriate preprocessing for the models.

### 2. Establish a Validation Strategy
Select an appropriate validation strategy and use it consistently to compare models, identify overfitting or underfitting, tune hyperparameters, and select your final model.

Use RMSE as the primary evaluation metric.

Ensure that validation ratings are not used to construct the training user-item matrix or train the models being evaluated.

### 3. Develop and Compare Models
At minimum, develop and evaluate:
- Mean-based Baseline
- User-based Collaborative Filtering (KNN)
- Item-based Collaborative Filtering (KNN)
- Matrix Factorization

You may use additional recommendation models.

Compare the models using your validation results and summarize their performance in a table.

### 4. Improve Your Models
Explore different hyperparameter configurations to improve the performance of selected models.

Consider parameters such as the number of neighbors, similarity measures, and the number of latent factors, depending on the recommendation algorithm.

Use your validation strategy to evaluate and compare the performance of the different configurations.

### 5. Select the Final Model
Select the model your team expects to generalize best to unseen user-item interactions.

Briefly justify your selection based on factors such as:
- validation performance,
- overfitting or underfitting,
- model complexity,
- computational requirements,
- interpretability.

Your final model may be one of the required models or an additional recommendation model investigated by your team.

### 6. Generate Predictions
Train your final model using the complete training dataset and generate predictions for `challenge3_test.csv`.

Submit a `predictions.csv` file containing the ID and predicted rating for every observation in the test dataset.

The file must contain exactly 2,500 observations and two columns: `ID` and `rating`. Preserve the original IDs from the test dataset and provide a valid prediction for every observation. Predicted ratings must be between 1 and 5. Decimal values are allowed, and predictions should not be rounded to integers.

## Competition
Final predictions will be evaluated against the hidden test ratings using Root Mean Squared Error (RMSE). Lower RMSE is better.

Competition performance will contribute to the challenge grade, but the grade will also consider the quality of your modeling methodology and implementation.

## GitHub Submission
Maintain your team's work in your GitHub repository. Create a separate folder for Challenge 3.

Your final submission must include:
- final Jupyter notebook,
- README.md,
- predictions.csv,
- any additional code required to run the notebook,
- information necessary to reproduce your environment.

The notebook should clearly show the complete workflow from loading the data to generating the final predictions.

The README.md should briefly summarize the approach, validation strategy, models evaluated, final model, and final validation performance.

All team members are expected to contribute meaningfully. GitHub activity will be used as evidence of participation.

Each team member must submit a Peer-review form.docx

## Rules
- Evaluate all four required recommendation models.
- You may include additional recommendation models and modeling strategies.
- Use only the training data for model development, validation, and hyperparameter tuning.
- Use the test data only to generate final predictions.
- Do not attempt to identify the original dataset or obtain or reconstruct the hidden test ratings.
- Do not use external datasets unless authorized.
- Do not share challenge-specific code, models, or predictions between teams.
- Your final solution must be reproducible.
- The objective is to develop the best predictive model your team can produce while following sound machine learning practices.
