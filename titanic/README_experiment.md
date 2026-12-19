# Titanic Family-Aware Survival Experiment

An annotated, reproducible Titanic survival experiment that compares a deterministic family rule with CatBoost models and a fixed blend. The experiment builds passenger features, computes companion-survival rates without using a passenger's own training label, evaluates candidate methods with nested stratified cross-validation, and writes a Kaggle-format submission.

## Files

- [Annotated experiment notebook](titanic_experiment_commented.ipynb) — documented version with detailed docstrings for every function.
- [Original experiment notebook](titanic_experiment.ipynb) — initial source notebook that writes [submission_family_experiment.csv](submission_family_experiment.csv).
- [Current experiment submission](submission_family_experiment.csv) — existing output artifact; regenerate it by running the final cell after executing the notebook from top to bottom.

The original notebook's final section selects a candidate, calls `predict_candidates` using all training rows, builds the `PassengerId,Survived` columns, validates basic output constraints, and saves [submission_family_experiment.csv](submission_family_experiment.csv) in the current working directory. The annotated copy follows the same process.

## Reproducing the experiment

1. Download the Titanic competition's [train.csv](train.csv) and [test.csv](test.csv) from Kaggle and place them in the directory configured by `DATA_DIR` in the notebook. The notebook checks the standard Kaggle input path and the expected local Downloads folder; update `DATA_DIR` if your files are elsewhere.
2. Use a Python notebook kernel with `pandas`, `numpy`, `scikit-learn`, and `catboost` installed.
3. Run all cells in [the annotated notebook](titanic_experiment_commented.ipynb) from top to bottom. The nested validation and repeated CV are compute-intensive because they fit many CatBoost models.
4. Check the printed selected candidate and saved path. The output is a local CSV; the notebook does not upload it to Kaggle.

The notebook uses a fixed random seed for repeatability. Results can still vary with library versions or execution environment.

## Method outline

### Features

The compact set uses passenger class, sex, age, siblings/spouses aboard, parents/children aboard, fare, and embarkation point, plus title, family size, alone status, and cabin deck. The enriched version additionally groups family size and age, creates a sex/class interaction, extracts ticket prefixes, and calculates fare per family member. `Survived` is never included as a direct predictor.

### Companion survival feature

The reference pool is limited to training rows in the current fitting partition. Rates are calculated for female passengers and passengers with title `Master`, using matching keys in order from more specific to broader: surname plus ticket; a surname/class/ticket/embarkation key; then ticket. For model-fitting rows, three-fold cross-fitting means each row's rate is calculated from other folds, excluding that row's own label. Validation and test rates use only outcomes from the corresponding fit partition. This prevents direct target leakage, but it does not guarantee family-disjoint validation: related passengers can occur in different random folds.

### Candidates and validation

The candidates are the deterministic family rules, compact CatBoost, enriched CatBoost, enriched CatBoost with companion rate, and a pre-specified equal blend of the family rule and companion CatBoost. A three-fold nested procedure selects a candidate inside each outer training split and evaluates it on the untouched outer split. Then two five-fold CV runs (seeds 42 and 123) select the final candidate for the test predictions. The repeated-CV winner is a selection statistic; the nested pooled score is the more appropriate estimate of the selection procedure, though both are noisy on this small dataset.

## Function guide

All functions are documented in the notebook itself with arguments, return values, algorithm notes, and relevant leakage considerations.

| Function | Role |
| --- | --- |
| `make_features(df, enriched=False)` | Builds compact or enriched passenger-only predictors, without labels. |
| `group_keys(df)` | Produces the ordered family/ticket matching keys used for companion lookup. |
| `companion_rate(source, labels, query)` | Maps query rows to eligible companion survival rates aggregated from a supplied source partition; uses `-1.0` when no match exists. |
| `family_rule(frame, rate)` | Applies sex, title, companion-rate, and passenger-class rules to produce binary predictions. |
| `cross_fitted_rates(fit_idx)` | Produces training features using out-of-fold companion aggregates so each fit row is excluded from its own target-derived rate. |
| `fit_catboost(features, fit_idx, val_idx, with_companion=False)` | Fits one fixed-parameter CatBoost model and returns positive-class probabilities for validation or test rows. |
| `predict_candidates(fit_idx, val_idx=None)` | Generates predictions for all candidates, including the fixed rule/model blend, on a single split. |
| `compare(indices, n_splits, seed)` | Runs stratified CV for all candidates and returns mean, standard deviation, and per-fold accuracy. |

## Results and limitations

The documented run selected **Family rules + companion blend**. Its repeated five-fold CV mean was **0.85520** (standard deviation across the two split-seed means: **0.00635**); the nested pooled accuracy was **0.84848**. Candidate repeated-CV means were: companion CatBoost **0.84847**, family rules **0.84791**, enriched CatBoost **0.83446**, and compact CatBoost **0.83444**. These are local cross-validation results, not Kaggle leaderboard results.

The Kaggle notebook that inspired the family-rule approach reports a public leaderboard score of **0.80143**. That is the score of the referenced Kaggle notebook, not a verified score for [submission_family_experiment.csv](submission_family_experiment.csv) or for every candidate in this experiment. Kaggle leaderboard results are based on a hidden test subset and should not be treated as a substitute for honest local validation. There is no guarantee that this experiment will reach a particular score or outperform another submission.

## Attribution

The family-rule idea was informed by S.C.H.'s Kaggle notebook, [Titanic: Families Live or Die Together 0.766→0.801](https://www.kaggle.com/code/sch0118/titanic-families-live-or-die-together-0-766-0-801). The Kaggle page identifies its notebook license as Apache 2.0. This project documents and extends the family-aware approach with passenger features, cross-fitted companion rates, CatBoost comparisons, and nested validation. Consult the original notebook and its license terms when redistributing adapted material.
