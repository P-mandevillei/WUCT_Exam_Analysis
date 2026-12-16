# WUCT feature selection · Executive plan

**Decision.** Does selecting predictors by educational construct or by nonlinear predictive value improve estimates of pooled question scores on unseen families? Compare each selector with Suite LASSO using the same Ridge and neural network (NN) training procedures. Favor a smaller coding burden when predictive errors are similar.

**Primary comparison.** Use the NN with 43 Suite LASSO inputs as the reference (test RMSE 0.1836, R² 0.1957). Compare Ridge against its own 43-input reference (R² 0.1551). Keep the 132-input models as controls. These are [recorded results](model.md) for a previously examined split. Treat the comparison as exploratory.

## 1. Freeze the existing suite

Reuse [train.csv](data/train.csv) (556 questions, 80 families) and [test.csv](data/test.csv) (116 questions, 15 families, 17.26%). The target is `normalized_average_score`. Exclude `qid` and the target from the 132 predictors. Weight questions equally.

The [original draw](suite_experiment.py) used NumPy seed 42. For each year from 2024 through 2026 it selected one whole family from each of Individual, Team, Topic 1, Topic 2 and Topic 3. A typical exam has six families. Keep every question in each selected family even when the total exceeds 15%.

Use [splits.csv](data/splits.csv) to recover the existing five shuffled family folds (seed 44). A family shares year, original exam type and `name_level_1`. Within each fold, use only its fitting families for selection, including any inner validation. Create five inner family folds with seed 44 + fold number (1–5). For final selection on all training rows, use the saved five folds. Refit imputation and scaling on each fitting partition. Keep the test set out of every choice.

## 2. Compare two selection strategies

### A. Sparse Group LASSO

Test whether selecting whole constructs and individual predictors together improves prediction. Freeze the 14 proposed, nonoverlapping predictor groups in [predictors.csv](data/predictors.csv) before fitting. For example, group retention distance, load and score together. These groups describe columns. Question families govern row splits.

- Fit an unpenalized intercept with squared error divided by twice the sample size. Combine an L1 penalty of weight ρ with a sum of group L2 norms of weight 1 − ρ. Weight each group by the square root of its column count.
- Try ρ ∈ {0.10, 0.25, 0.50, 0.75, 0.90}. For each, test 41 log-spaced penalty fractions from 1 to 0.001 of the smallest penalty giving all-zero slopes, computed on each fitting partition. Select by pooled inner validation MSE. Break ties by fewer retained columns.
- Refit and retain slopes with absolute value above 10⁻⁷. Flag failed convergence or an empty selection. Report signed standardized coefficients, selected groups and the direct regression score. [Method](https://web.stanford.edu/~hastie/Papers/SGLpaper.pdf)

### B. Tree-based permutation selection

Test whether a nonlinear model identifies useful predictors missed by linear screening. Produce separate rankings for two fixed regressors.

| Regressor | Prespecified settings |
|---|---|
| Random forest | 500 trees, half the columns per split, minimum 5 observations per leaf |
| Gradient boosting | 200 trees, depth 2, learning rate 0.03, minimum 5 observations per leaf, squared error |

1. Fit on each inner training fold with seeds 42, 52 and 62. Measure the increase in inner validation MSE after each of 20 shuffles. Generate shared permutations for both regressors with NumPy `default_rng([seed, outer_fold, inner_fold])`, using outer fold 0 for final selection.
2. Shuffle each of the 113 bundles separately. Apply the same row permutation to all columns sharing a `permutation_bundle` to preserve one-hot encodings, paired flags and metric applicability. Average across shuffles and seeds, then weight folds by validation size. Record negative importances too. [Method and correlated-feature caveat](https://scikit-learn.org/stable/modules/permutation_importance.html)
3. Rank bundles with positive mean importance from highest to lowest, breaking ties by name. Compute one ranking per tree model per fitting partition and reuse it across all feature counts.

#### How many tree-selected predictors help?

Evaluate **10, 20, 30, 40, 43, 60 and 80 encoded columns** as upper limits for each tree model. The 43-column limit matches the Suite LASSO budget. Keep the full 132-column models as controls.

- **Construct nested sets.** Starting at the top of each ranking, stop before the next whole bundle would exceed the limit or when positive importances run out. Record requested and actual counts. Reuse predictions for identical sets and flag empty sets.
- **Compare counts.** For each of the five saved folds, fit the selecting tree, Ridge and the NN on the other four folds at every limit using the same selected columns. Tune Ridge and the NN as in the original experiment. Plot validation RMSE against mean actual column count for each selector and model. Report fold variation, original field counts and the two full-tree scores.
- **Choose the count on training data.** For each selector, choose the limit with the lowest mean across NN seeds of pooled five-fold validation RMSE. Break ties in favor of the smaller limit. Use this limit for all three models so their inputs stay identical. Report the Ridge and tree curves to show whether their preferred counts differ.
- **Check the fixed reference.** Recompute each ranking on all 556 training questions. Refit at the chosen limit and at 43 columns when the resulting sets differ. Score both on the original suite as prespecified comparisons. Use the chosen limit for the primary result and the 43-column limit for the matched-budget comparison.

## 3. Evaluate and report

For every fold and final refit, pass identical selected columns to Ridge and the NN. Reuse the [existing Ridge grid, five NN designs, seeds and stopping rules](model.md#model-fits). Lock all choices before scoring the same 116 test IDs. Save predictions by `qid` and report RMSE, MAE, R², paired differences from each matching baseline, selection counts across five folds and the number of original fields needed. Inspect errors by held-out family to identify gains concentrated in one exam.

**Data checks.** The CSVs preserve notebook row order, encoded values and missing entries. The preprocessing statistics and LASSO results in `predictors.csv` describe the full training fit only. Only `proposed_group` and `permutation_bundle` define the new selectors. Verify zero family overlap and the SHA-256 of sorted test IDs joined by LF, UTF-8 without a trailing newline, before scoring.

`a2a2f26b438df2fb21769ffec7268534ebedec4674dd06e21dd74ca584fe11da`
