# House Price Prediction with Ensemble Learning

Predicting residential property sale prices for Kaggle's **House Prices – Advanced Regression Techniques** competition. This project starts with reproducible linear-model baselines and aims to combine complementary regression models into an ensemble that improves validation performance.

> **Project status:** Baseline modeling is implemented. **The ensemble is a planned next step**, not an implemented or evaluated result in the current notebook.

- **Competition:** https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques
- **Kaggle notebook:** https://www.kaggle.com/code/apoorvapasbola/ensemble-model-prediction

## Objective

Predict `SalePrice` from housing features such as quality, size, neighborhood, basement, and garage characteristics. Compare individual regressors using a consistent preprocessing and validation workflow, then blend or stack the best complementary models to reduce prediction error.

The competition scores submissions using **root mean squared logarithmic error (RMSLE)**. For a target `y` and prediction `ŷ`, RMSLE is `sqrt(mean((log1p(ŷ) - log1p(y))²))` for nonnegative predictions. **Lower is better.**

## Current implementation

The attached notebook currently contains:

1. **Data preparation:** Reads the Kaggle `train.csv` and `test.csv`, using the custom `plotting_and_helper_scripts_from_ap` module to create working data and a training/validation split. The recorded split has 1,152 training rows and 292 validation rows, with 79 predictor columns. The exact split implementation lives in the external helper.
2. **Outlier filtering:** Supplies maximum-value constraints for selected area and size features, including `GrLivArea` (4,000), `LotArea` (100,000), `GarageArea` (1,300), and `MasVnrArea` (1,200). Filtering behavior is handled by the helper module.
3. **Missing-data handling:** Uses zero imputation for selected structural numeric fields, `NA` for selected categorical fields, `Mix` for `Electrical`, and mean imputation for `LotFrontage`.
4. **Feature encoding and scaling:** Applies ordered encoding to ordinal housing-quality categories, one-hot encoding to nominal categories, and optional `StandardScaler` to designated numerical features. These transformations are composed in scikit-learn pipelines.
5. **Baseline models:** Fits `LinearRegression` to original sale prices and `Ridge(alpha=36)` to `log1p(SalePrice)`.
6. **Submission:** Uses the trained Ridge pipeline to predict the competition test set, applies `expm1` to return to the original price scale, and writes `/kaggle/working/submission.csv` with columns `Id` and `SalePrice`.

### Recorded validation results

| Model | Target used for fitting | Notebook-reported RMSLE |
| --- | --- | ---: |
| Linear Regression | `SalePrice` | 0.18614 |
| Ridge Regression (`alpha=36`) | `log1p(SalePrice)` | **0.12943** |

These values are **not Kaggle leaderboard scores**. They are the notebook's recorded validation metric outputs, displayed as `Kaggle RMSLE Score` by the custom metrics helper. The Ridge result is the strongest *recorded* baseline; no ensemble score is available yet.

## Intended ensemble approach

The goal is to improve on the Ridge baseline by introducing models that capture different patterns in the data.

| Candidate | Why consider it | Status |
| --- | --- | --- |
| Ridge Regression | Regularized linear baseline, especially useful with one-hot features | Implemented |
| Linear Regression | Simple comparison baseline | Implemented |
| Lasso / Elastic Net | Sparse or mixed-regularization linear alternatives | Planned |
| Random Forest / Extra Trees | Nonlinear interactions with limited feature engineering | Planned |
| Gradient boosting (e.g., HistGradientBoosting, XGBoost, LightGBM, CatBoost) | Often effective on tabular regression | Planned |
| Weighted blending / stacking | Combine models with complementary errors | Planned |

**Suggested evaluation sequence:**

1. Establish one fixed training/validation protocol and a leakage-safe feature preprocessing pipeline for every candidate.
2. Use cross-validation, ideally 5 folds, and report mean RMSLE and fold-to-fold variation. Tune hyperparameters only within the training folds.
3. Prefer training on `log1p(SalePrice)` and invert with `expm1` when making price-scale predictions. Clip final price predictions at zero before evaluating/submitting.
4. Experiment with weighted prediction blending: `prediction = w1 × model1 + w2 × model2 + ...`, where weights are nonnegative and sum to one. For log-target models, blend consistently in log space *or* convert all models to price space before blending.
5. Compare blends against the **best single model**, not just the weakest baseline. Keep the blend only if held-out or out-of-fold RMSLE improves.
6. Optionally train a stacking meta-model on **out-of-fold predictions** to prevent the meta-model from learning on in-sample base-model predictions.
7. Refit the selected models on the full labeled training data, generate predictions for Kaggle's unlabeled test set, and export the final submission.

> **Important:** Blending multiple regressors does not automatically improve accuracy. Diversity in errors, leakage-free validation, and consistent target transformations matter more than model count.

## Workflow

1. Load the competition dataset.
2. Apply preparation and outlier rules through the helper module.
3. Preprocess numeric, ordinal, and nominal columns in pipelines fitted only on training data.
4. Train and evaluate baseline models.
5. **Next:** Add nonlinear models and generate cross-validated out-of-fold predictions.
6. **Next:** Compare weighted averaging and stacking with the best individual model.
7. Refit the selected solution and create `submission.csv`.

## Running the notebook

**On Kaggle**

1. Open the [notebook](https://www.kaggle.com/code/apoorvapasbola/ensemble-model-prediction) and attach the [competition dataset](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).
2. Make sure the custom module `plotting_and_helper_scripts_from_ap` is available to the Kaggle runtime. It is imported by the notebook but is **not included** in the attached `.ipynb` file.
3. Run the cells in order. The notebook expects input files at `/kaggle/input/competitions/house-prices-advanced-regression-techniques/` and writes output to `/kaggle/working/`.
4. Download `submission.csv` and submit it to the competition.

**Dependencies used in the notebook:** Python, NumPy, pandas, scikit-learn, and the custom helper module. The code uses `OneHotEncoder(sparse_output=False)`, which requires a compatible scikit-learn version (1.2 or newer).

For local execution, update the Kaggle-specific file paths and provide the helper module and competition CSV files.

## Next milestones

- [x] Prepare features and create reusable preprocessing pipelines
- [x] Train Linear Regression and Ridge baselines
- [x] Record validation RMSLE for both baselines
- [x] Generate a Ridge-based Kaggle submission CSV
- [ ] Add tree-based and boosting regressors
- [ ] Establish consistent K-fold model comparison
- [ ] Tune promising models' hyperparameters
- [ ] Evaluate weighted blending with out-of-fold predictions
- [ ] Evaluate stacking without data leakage
- [ ] Compare ensemble against the best single model
- [ ] Generate and record an ensemble submission and leaderboard result

## Notes and limitations

- The notebook's metric display calls the result a **Kaggle RMSLE Score**, but the result shown is from a local validation calculation, not a verified public/private leaderboard result.
- The data split, outlier behavior, and exact metric implementation depend on `plotting_and_helper_scripts_from_ap`, which is external to the notebook.
- Current submission generation uses **Ridge alone**, not an ensemble.
- Suggested ensemble models and validation improvements above describe the **roadmap**, not results already achieved.

## Author

**Apoorva Pasbola** · [Kaggle notebook](https://www.kaggle.com/code/apoorvapasbola/ensemble-model-prediction)
