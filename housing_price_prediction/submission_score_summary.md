# Ames Housing Price Prediction — Submission and Workflow Summary

## Result at a glance

- **Reported submission score: 0.12422 RMSLE.** This is the score supplied for this write-up; its exact public/private leaderboard designation was not independently verified here.
- **Internal validation for the selected model:** mean five-fold RMSE of **0.122945** with a fold standard deviation of **0.018592**, evaluated on the `log1p(SalePrice)` scale.
- **Selected model:** unpruned CatBoost baseline (`catboost_baseline_unpruned`).

The leaderboard score and cross-validation result are different measurements: the former is the reported score for the Kaggle submission, while the latter is calculated from the notebook's shuffled training folds. They should not be treated as interchangeable or as proof of one another.

## Project and data

The reproducible workflow is in [house_prices_pipeline.ipynb](house_prices_pipeline.ipynb). It reads the competition files [train.csv](train.csv), [test.csv](test.csv), [sample_submission.csv](sample_submission.csv), and [data_description.txt](data_description.txt).

- Training data: **1,460 rows × 81 columns**, including `Id` and `SalePrice` (79 predictors).
- Test data: **1,459 rows × 80 columns**, including `Id` (79 predictors).
- Sample submission: **1,459 rows × 2 columns**.
- The feature dictionary parser found descriptions for all 79 non-ID predictors.

The notebook checks that train and test feature schemas agree, IDs are unique and ordered, sample-submission IDs match the test rows, target values are present and nonnegative, and selected numeric fields fall within expected domains. The modeling target is transformed as $z = \log(1 + \text{SalePrice})$ to align training and validation with the competition's logarithmic error metric.

## Data preparation and cleaning

### Missing values

Missingness was summarized in both train and test data and interpreted using the competition's field definitions. For fields where a null means that a feature is absent, the pipeline uses explicit categories rather than treating absence as an ordinary unknown—for example, no basement, garage, fireplace, pool, fence, alley, or masonry veneer. Other categorical nulls are represented as `Missing`.

Numeric imputation values are learned from the training portion of each fold. The downstream preprocessing step also uses fold-fitted numeric median and categorical most-frequent imputers, followed by encoders configured to tolerate categories not seen during fitting.

### Outliers

Extreme prices and living-area observations were inspected, including homes with `GrLivArea > 4000`. The primary workflow retains all training records; it does not automatically remove or cap them. A fold-local Ridge diagnostic found that dropping the large-area training records worsened mean RMSE, while capping training targets at $500,000 slightly lowered the mean but did not improve every fold. Neither policy passed the selection rule, so neither was adopted for the final CatBoost model.

## Exploratory data analysis and diagnostics

The notebook's exploratory analysis includes:

- Raw and log-transformed target distributions and a Q–Q plot.
- Missingness rates, data types, categorical cardinality, and train/test category audits.
- Sale-price relationships with living area and overall quality, and price distributions by neighborhood.
- Median price and price-per-living-square-foot summaries across sale years and months.
- Numeric target correlations, strongly correlated feature pairs, and variance-inflation diagnostics.
- Visual inspection of high-price and large-area records.

Adversarial validation used a fold-fitted classifier to distinguish training rows from test rows, excluding `Id`. Its mean ROC-AUC was approximately **0.50159**, close to chance for this diagnostic. This suggests little train/test separability detected by that particular setup; it does not establish that every feature distribution is identical. EDA and adversarial validation were diagnostic only and were not used to fit preprocessing statistics from the test set.

## Data processing and leakage controls

The primary comparison uses one fixed set of **five shuffled `KFold` splits** with `random_state=42`. The score is RMSE on the log-price scale; the reported mean is the average of the five fold scores and the standard deviation describes their variation.

Each fold independently fits the complete model pipeline using only its training rows. This includes numeric medians, skew handling, feature transformations, optional collinearity pruning, imputation, one-hot encoding, and the estimator. The test set is not used to learn these transformations. The notebook also runs a shuffled-target smoke test as a basic check that predictive signal disappears when labels are permuted.

Neighborhood-based `GroupKFold` is reported separately as a harder extrapolation stress test. Since its validation neighborhoods are absent from the corresponding training fold, its scores are not directly ranked against the shuffled-fold results.

## Feature engineering

The fold-fitted `AmesFeatureEngineer` adds or derives features including:

- `TotalSF`: basement area plus above-ground living area.
- `TotalBathrooms`: full and half bathrooms combined with half-bath weights.
- `HouseAge`, `RemodAge`, and `IsRemodeled`.
- `HasGarage` and `HasPool` indicators.
- `TotalPorchSF` across porch/deck area fields.
- `QualityArea` and `QualityLivingArea` interactions.
- Log transforms for nonnegative numeric columns whose training-fold skew exceeds the configured threshold, excluding ID, ordinal-like, and year/month fields.

The notebook also tested deterministic area and age ratios, including basement share, lot area per living square foot, and garage area per car. Those additions did not improve the selected CatBoost result and were not used in the final model.

A fold-local correlation/VIF pruner was evaluated with correlation and VIF thresholds, preserving selected domain composites where possible. The selected CatBoost configuration is **unpruned**: pruning and tuning did not improve its validation result.

## Model approaches and selection

The notebook compares linear and tree-based approaches, including Ridge, Random Forest, LightGBM, CatBoost, AdaBoost, and additional optional or robust-loss variants. Hyperparameter searches use the shared folds and log-price RMSE. Nested cross-fitting is used for the evaluated convex blend and Ridge stack, so their meta-models are trained on inner out-of-fold predictions rather than in-fold predictions.

| Candidate | Mean CV RMSE | Fold SD | Outcome |
|---|---:|---:|---|
| **CatBoost baseline, unpruned** | **0.122945** | **0.018592** | Selected; best tested single model. |
| Cross-fitted convex blend (LightGBM/AdaBoost/CatBoost) | 0.122948 | 0.018650 | Essentially tied, but no meaningful improvement. |
| Cross-fitted Ridge stack | 0.123099 | 0.020029 | Slightly worse. |
| CatBoost with ratio/area/age features | 0.124017 | 0.019662 | Added features did not help. |
| Tuned/pruned CatBoost | 0.125003 | 0.021095 | Worse than the baseline. |
| Tuned/pruned LightGBM | 0.131973 | 0.017634 | Best tested LightGBM configuration. |
| LightGBM with Huber loss | 0.132147 | 0.019102 | No gain over the tested LightGBM alternative. |
| AdaBoost, pruned | 0.173908 | 0.015177 | Not competitive in these experiments. |
| CatBoost with `Huber:delta=0.1` | 0.782187 | 0.099527 | Poor result for this tested loss configuration. |

The convex blend assigned zero weight to AdaBoost and between 0.822 and 0.981 weight to CatBoost across outer folds. Its near-tie therefore mostly reproduced CatBoost rather than demonstrating a reliable ensemble gain. The baseline was retained because it gave the lowest shared-fold RMSE without extra complexity from pruning or blending.

For the separate Neighborhood-grouped stress test, the CatBoost baseline had pooled group-OOF RMSE **0.140263**. The higher score is consistent with the more difficult task of predicting neighborhoods not represented in training; it is not directly comparable to the shuffled-fold CV result.

## Final inference and submission checks

The saved submission averages fold-model predictions on the log scale, then converts them back to dollars using $\hat{y} = \max(\exp(\hat{z}) - 1, 0)$. Before writing, the notebook checks that prediction values are finite and nonnegative, that the row count matches the test data and sample submission, and that IDs and row order align.

The generated artifacts are [submission_best_v1.csv](submission_best_v1.csv) and its lineage record, [submission_best_v1.meta.json](submission_best_v1.meta.json). The manifest records the selected model, target transform, CV summary and fold scores, seed, model parameters, and submission filename.

## Main inferences and limitations

1. The unpruned CatBoost baseline was the most reliable choice among the tested candidates under the shared shuffled-fold protocol.
2. The tested blend, stack, pruning, robust losses, and additional area/age ratios did not provide a convincing improvement over that baseline.
3. The Neighborhood-grouped result indicates that generalization to entirely unseen neighborhoods is harder than interpolation across shuffled rows.
4. The fold-to-fold standard deviation is material, so the mean CV score should be read together with its variability rather than as a precise guarantee of leaderboard performance.
5. The test set has no available ground-truth `SalePrice` in these project files. Consequently, the reported **0.12422** cannot be independently recomputed from the prediction CSV; it is recorded here as the score supplied for this write-up, not as a verified public/private leaderboard result.
