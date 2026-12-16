# Held-out SHAP · 2026-12-16

**Finding.** Suite NN’s three leading fields were nearly tied across 999 refits. For RF10 NN, response format led on seed 42, but phenomenon use ranked first on 557 of 999 random suites.

## Seed 42 · 116 test questions

Mean predictions on the training background were 45.48% of available credit for Suite NN and 45.23% for RF10 NN. Each dot shows one field’s contribution relative to that baseline, in percentage points.

- **Extraneous numerical data** contributed −3.28 points on average when present (54 questions) and +2.23 when absent. Only Suite NN uses this field.
- **Phenomenon use** contributed −5.98 points for Suite NN and −7.88 for RF10 NN on the 21 questions requiring students to connect chemical principles to a phenomenon.
- **Selected responses** received average format contributions of +7.86 and +17.92 points, respectively (11 questions). Suite NN uses only the selected-response indicator. RF10 NN distinguishes all three formats.

**Reading the beeswarms.** Horizontal distance from zero shows SHAP magnitude. Left lowers the prediction and right raises it. Color shows the observed feature value. Blue means low or absent and red means high or present, with numeric values scaled separately within each row. Only the `responseFormat` row uses category colors (blue for constructed, gold for mixed, red for selected).

**Exam type.** `exam_type` identifies the exam containing the question. The [input data](data/predictors.csv) use three one-hot indicators in the order Individual, Team, Topic. Before scaling, Individual is (1, 0, 0), Team is (0, 1, 0) and Topics 1–3 all use (0, 0, 1). [Suite NN](final_models/manifest.json) retained only `exam_type_Individual_Exam`, so red marks Individual (1) and blue marks Team or Topic (0). RF10 NN uses no exam-type indicator.

![Seed-42 beeswarms ordered by test mean absolute SHAP for the top 10 Suite NN fields and all eight RF10 NN fields](results/test_shap/beeswarm.png)

## 999 paired suites

Mean absolute SHAP in percentage points for each model’s three leading fields. Seed 42 is separate. The range spans the 2.5th to 97.5th percentiles across refits.

| Model | Field | Seed 42 | Draw mean | Middle 95% | Ranked first |
|---|---|---:|---:|---:|---:|
| Suite NN | Extraneous numerical data | 2.72 | 2.62 | 1.88–3.33 | 317 |
| Suite NN | Phenomenon use | 2.68 | 2.60 | 1.82–3.41 | 315 |
| Suite NN | Stem word count | 2.49 | 2.60 | 1.89–3.53 | 271 |
| RF10 NN | Phenomenon use | 3.63 | 4.04 | 3.09–5.09 | 557 |
| RF10 NN | Response format | 3.84 | 3.79 | 2.46–5.10 | 406 |
| RF10 NN | Required chemical relations | 3.05 | 3.17 | 2.43–4.00 | 31 |

**Largest paired difference.** RF10 NN assigned greater importance to response format in all 999 draws, by 2.19 points on average. Stem word count differed by just 0.15 points on average, with RF10 NN higher in 752 draws.

![Top 10 Suite NN fields and all eight RF10 NN fields ranked independently by mean absolute SHAP across 999 draws](results/test_shap/distributions.png)

<details>
<summary>All feature rankings and distributions · 42 Suite NN fields and 8 RF10 NN fields</summary>

Each model is sorted by its average test mean absolute SHAP across 999 draws. Seed-42 ranks use the 116 focal test questions. Both rankings use unrounded values, with 1 indicating the largest contribution. Values are in percentage points.

![All 50 field distributions ranked within each model, with seed 42 marked in gold](results/test_shap/all_fields.png)

### Suite NN

| Rank by draw mean | Feature | Draw mean | Middle 95% | Seed-42 rank | Seed-42 value |
|---:|---|---:|---:|---:|---:|
| 1 | `extraneousData` | 2.621 | 1.883–3.332 | 1 | 2.722 |
| 2 | `phenomenonUse` | 2.597 | 1.823–3.411 | 2 | 2.677 |
| 3 | `nWords` | 2.596 | 1.891–3.530 | 3 | 2.494 |
| 4 | `scoredItemPosition` | 2.113 | 1.354–3.071 | 4 | 2.016 |
| 5 | `numEquations` | 1.861 | 1.359–2.452 | 6 | 1.678 |
| 6 | `farthestRetentionScore` | 1.674 | 1.206–2.437 | 5 | 1.920 |
| 7 | `responseFormat` | 1.600 | 0.930–2.420 | 7 | 1.600 |
| 8 | `resDemandEquationSetupOnly` | 1.208 | 0.595–1.867 | 8 | 1.375 |
| 9 | `unitConversion` | 1.092 | 0.626–1.596 | 10 | 1.267 |
| 10 | `exam_type_individual` | 0.910 | 0.461–1.352 | 9 | 1.320 |
| 11 | `resDemandClassifying` | 0.860 | 0.494–1.326 | 14 | 0.941 |
| 12 | `cognitiveProcessType` | 0.856 | 0.370–1.628 | 15 | 0.816 |
| 13 | `standaloneStem` | 0.842 | 0.418–1.342 | 16 | 0.774 |
| 14 | `infoLoadEquations` | 0.819 | 0.189–1.336 | 17 | 0.731 |
| 15 | `representationGraph` | 0.776 | 0.276–1.729 | 27 | 0.493 |
| 16 | `molecularOrbitalTheory` | 0.701 | 0.129–2.020 | 23 | 0.541 |
| 17 | `solutionsAndMixtures` | 0.688 | 0.325–1.187 | 12 | 0.999 |
| 18 | `representationTable` | 0.645 | 0.198–1.203 | 18 | 0.723 |
| 19 | `solubilityRulesAndEquilibria` | 0.631 | 0.211–1.411 | 13 | 0.963 |
| 20 | `eqpPhysicalProperties` | 0.621 | 0.118–1.341 | 24 | 0.532 |
| 21 | `hybridization` | 0.593 | 0.150–1.361 | 20 | 0.625 |
| 22 | `infoLoadNonWords` | 0.586 | 0.237–1.022 | 11 | 1.088 |
| 23 | `interconnectedness` | 0.580 | 0.086–1.194 | 39 | 0.081 |
| 24 | `eqpParticle` | 0.572 | 0.086–1.488 | 26 | 0.510 |
| 25 | `resDemandInterpretingData` | 0.559 | 0.227–1.020 | 22 | 0.557 |
| 26 | `farthestRetentionLoad` | 0.404 | 0.188–0.744 | 21 | 0.622 |
| 27 | `logicTwist` | 0.382 | 0.091–1.209 | 29 | 0.342 |
| 28 | `resDemandCounting` | 0.377 | 0.087–0.744 | 28 | 0.365 |
| 29 | `eqpInteraction` | 0.374 | 0.055–1.083 | 25 | 0.528 |
| 30 | `schrodingerAndParticleInABox` | 0.340 | 0.070–0.921 | 30 | 0.279 |
| 31 | `ktBConceptual` | 0.292 | 0.053–0.786 | 31 | 0.251 |
| 32 | `bondingAndPotentialEnergy` | 0.289 | 0.046–0.674 | 33 | 0.194 |
| 33 | `matterWavesAndUncertainty` | 0.270 | 0.000–0.673 | 34 | 0.163 |
| 34 | `infoLoadWords` | 0.261 | 0.047–0.624 | 36 | 0.104 |
| 35 | `equationCt` | 0.247 | 0.040–0.709 | 40 | 0.070 |
| 36 | `allNoneAbove` | 0.197 | 0.049–0.560 | 19 | 0.633 |
| 37 | `massSpectra` | 0.148 | 0.000–0.431 | 38 | 0.087 |
| 38 | `resDemandDescribing` | 0.147 | 0.029–0.438 | 32 | 0.212 |
| 39 | `redoxReactions` | 0.126 | 0.032–0.380 | 37 | 0.098 |
| 40 | `heatAndWork` | 0.125 | 0.000–0.353 | 35 | 0.158 |
| 41 | `resDemandNonContent` | 0.064 | 0.000–0.230 | 41 | 0.038 |
| 42 | `numericOrder` | 0.023 | 0.000–0.116 | 42 | 0.015 |

### RF10 NN

| Rank by draw mean | Feature | Draw mean | Middle 95% | Seed-42 rank | Seed-42 value |
|---:|---|---:|---:|---:|---:|
| 1 | `phenomenonUse` | 4.042 | 3.090–5.095 | 2 | 3.625 |
| 2 | `responseFormat` | 3.794 | 2.460–5.102 | 1 | 3.840 |
| 3 | `numEquations` | 3.173 | 2.428–4.005 | 3 | 3.050 |
| 4 | `nWords` | 2.742 | 2.095–3.523 | 4 | 2.793 |
| 5 | `farthestRetentionLoad` | 2.226 | 1.812–3.025 | 5 | 2.788 |
| 6 | `farthestRetentionScore` | 2.141 | 1.654–2.777 | 6 | 2.307 |
| 7 | `equationCt` | 1.325 | 0.917–1.852 | 7 | 1.211 |
| 8 | `infoLoadEquations` | 1.030 | 0.638–1.508 | 8 | 0.729 |

</details>

## Run record

- **Sample.** From 672 scored questions, held out one complete family per exam and year (15 of 95 families). Both models shared every test set. Used the [analysis checkpoints](model.md#final-neural-networks) trained on 556 questions for seed 42. [Seeds 43–1041](results/repeated_suites/test_families.csv) held out 85–130 questions each, totaling 105,634 test appearances.
- **Refits.** Relearned mean imputation, scaling and network weights on each training complement. Kept input order and settings fixed. Suite NN used 43 inputs and 28 epochs, RF10 NN 10 inputs and 18 epochs. Both used seed 42, 32 → 16 tanh units, 0.1 dropout, sigmoid output, full-batch MSE and AdamW (learning rate 0.003, weight decay 0.01).
- **Attribution.** Used [grouped permutation SHAP](shap_audit.py) with forward and reverse orders per question and reference row. Moved indicators together by [source field](data/predictors.csv) (42 for Suite NN, 8 for RF10 NN). Used all 556 training rows as the focal background and 128 shared training rows sampled without replacement per random draw. Averaged absolute values over test questions first, then weighted draws equally.
- **Checks.** All refit predictions matched the saved test predictions exactly. Baseline plus signed contributions reproduced every prediction within 10⁻⁶. The 50 draws in the [earlier audit](results/shap_audit/README.md) gave identical field means.

**Scope.** SHAP describes model predictions. It cannot establish the effect of editing a question. Suites overlap, and some test questions informed the original feature selection. The ranges reflect split, background and permutation variability within this bank. CSV values use fractions of available credit.

[Executed notebook](analysis.ipynb) · [Suite NN signed values](results/test_shap/suite_nn_seed42.csv) · [RF10 NN signed values](results/test_shap/rf10_nn_seed42.csv) · [Draws](results/test_shap/draws.csv.gz) · [All fields](results/test_shap/summary.csv) · [Paired differences](results/test_shap/paired.csv)

