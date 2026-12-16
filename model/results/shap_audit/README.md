# Are the seed-42 networks representative for SHAP?

**Keep the original analysis models for held-out explanations.** The leading fields recur across refits, even among suites with higher R². For claims about the deployment networks, use their own attributions. For claims about the modeling procedure, emphasize the range across refits. A split chosen for its observed R² would introduce another selection step.

## Performance and rank agreement

| Model | Seed-42 R² | Median of 999 | Percentile of seed 42 | Median rank correlation across 50 refits | Median shared leaders |
|---|---:|---:|---:|---:|---:|
| Suite NN | 0.1957 | 0.2727 | 24.6 | 0.816 | 4 of 5 |
| RF10 NN | 0.1995 | 0.2389 | 36.3 | 0.952 | 3 of 3 |

The percentile is the share of [999 R² scores](../repeated_suites/r2.csv) strictly below the [original score](../final_nn/metrics.csv). Rank agreement compares the original analysis model on its 116 held-out questions with each refit on its own held-out questions, using Spearman correlation of mean absolute grouped SHAP values. The middle half of correlations spanned 0.756–0.849 for Suite NN and 0.905–0.976 for RF10 NN. All five Suite NN leaders recurred together in 10 of 50 refits, and all three RF10 NN leaders in 34 of 50.

Among sampled refits reaching at least the corresponding 999-draw median R², median rank agreement was 0.830 for Suite NN (17 refits) and 0.929 for RF10 NN (21 refits). The median overlap remained four of five and three of three. These are descriptive comparisons on overlapping questions.

## What changed?

| Model | Field | Analysis on 116 | Deployment on 672 | Median across 50 refits | Times in top 5 (Suite) or 3 (RF10) |
|---|---|---:|---:|---:|---:|
| Suite NN | extraneousData | 0.0272 | 0.0256 | 0.0262 | 49/50 |
| Suite NN | phenomenonUse | 0.0267 | 0.0273 | 0.0253 | 48/50 |
| Suite NN | nWords | 0.0249 | 0.0256 | 0.0257 | 50/50 |
| Suite NN | scoredItemPosition | 0.0202 | 0.0213 | 0.0213 | 40/50 |
| Suite NN | farthestRetentionScore | 0.0192 | 0.0158 | 0.0165 | 16/50 |
| Suite NN | numEquations | 0.0168 | 0.0182 | 0.0189 | 30/50 |
| RF10 NN | responseFormat | 0.0384 | 0.0386 | 0.0370 | 48/50 |
| RF10 NN | phenomenonUse | 0.0362 | 0.0414 | 0.0397 | 50/50 |
| RF10 NN | numEquations | 0.0305 | 0.0308 | 0.0317 | 36/50 |
| RF10 NN | nWords | 0.0279 | 0.0273 | 0.0281 | 16/50 |

Importance is mean absolute SHAP on the normalized score scale. For example, 0.0272 represents a mean absolute contribution of 2.72 percentage points relative to the model’s background prediction. It gives neither the direction of the relationship nor a causal effect.

**Question mix.** Keeping the analysis weights fixed and expanding the explanation sample from 116 to 672 questions gave rank correlations of 0.986 for Suite NN and 0.976 for RF10 NN. Six Suite NN inputs were always zero on the 116 questions — resDemandNonContent, massSpectra, matterWavesAndUncertainty, schrodingerAndParticleInABox, heatAndWork and numericOrderTrue. The test set cannot show what happens when these indicators are present. Their absence can still contribute to a prediction relative to the reference distribution.

**Fitted model.** Comparing analysis and deployment on the same 116 questions gave correlations of 0.910 and 0.976, respectively. Comparing analysis on 116 with deployment on all 672 gave 0.885 and 0.976. Deployment explanations include training questions. They describe the frozen model's behavior and cannot establish out-of-sample accuracy.

## Method and files

Run `uv run --frozen python model/shap_audit.py` from the repository root. The [script](../../shap_audit.py) implements [forward and reverse permutation SHAP](https://shap.readthedocs.io/en/latest/generated/shap.PermutationExplainer.html) directly in NumPy and PyTorch. It replaces columns belonging to the same [permutation bundle](../../data/predictors.csv) jointly, giving 42 fields for Suite NN and 8 for RF10 NN. For each explained question and reference row, it samples a random order and its reverse, attributes each change in predicted score to the entering field and averages over paths. All frozen models share the 556 original training questions as background. Their per-question contributions plus their respective baseline predictions matched saved outputs within 10⁻⁶.

The script samples 50 distinct [suite draws](../repeated_suites/test_families.csv) uniformly without replacement using seed 20261216, independently of performance. It refits both networks using the frozen input sets and training settings. It verifies held-out predictions against the earlier run and explains only that refit's test questions using 128 randomly sampled fitting rows as background. Differences therefore reflect training and test composition, the background and Monte Carlo approximation. Fixed feature selection is common to all refits. Correlated fields can share predictive information, and interventional replacements can create unusual combinations. Treat small rank differences cautiously.

- [Field importance and stability](importance.csv) · [Rank agreement](agreement.csv) · [Individual refits](refits.csv)
- Signed per-question contributions for [Suite analysis](suite_nn_analysis.csv), [Suite deployment](suite_nn_deployment.csv), [RF10 analysis](rf10_nn_analysis.csv) and [RF10 deployment](rf10_nn_deployment.csv). Filter on `held_out_seed42` for the original test rows. Only the analysis models excluded those questions during fitting.
