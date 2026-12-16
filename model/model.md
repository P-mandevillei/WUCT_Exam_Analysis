# 2026-12-15 · WUCT question difficulty

**Score categories · 2026-12-16.** [Suite NN led on all five average measures](#three-score-categories) across both tests. Its mean accuracy was 56.69% on random suites and 55.23% on complete years.

**Final models · 2026-12-16.** [Suite NN and RF10 NN](#final-neural-networks) are frozen as release 1. Use the 556-question fits for seed-42 analysis and the 672-question fits to score new questions.

**Complete-year holdouts · 2026-12-16.** [Suite NN led in two of three years](#complete-year-holdouts) and had the highest mean annual R² (0.2531). RF10 NN ranked second (0.2396) using eight original fields.

**Repeated suites · 2026-12-16.** [Across 999 paired draws](#further-evaluation-of-select-models), Suite NN had the highest mean R² (0.2683). GB10 XGB used seven fields and had the smallest R² spread.

**XGBoost follow-up · 2026-12-16.** [Suite LASSO with XGBoost](#xgboost-across-feature-sets) reached test R² 0.2346, narrowly ahead of full gradient boosting (0.2292). The follow-up covers all 19 suite labels.

**Earlier experiments.** [Construct and permutation selection](#construct-and-permutation-selection) compares the original Suite LASSO fits with Sparse Group LASSO, random forest and gradient boosting.

**Question.** Does restricting the inputs to consistently selected predictors improve prediction on unseen question families?

**Data.** Joined [features](../features/features_organized/features.csv) to [pooled scores](../data/score_averages/Pooled.csv) by `qid`. Target = mean points earned / points available (`normalized_average_score`). Equal weight per question. Excluded `2026-Team_Exam-5b(i)` for lack of a matching score. Kept 672 questions.

**Exam structure.** Assume a typical exam has six question families. A family comprises all questions sharing (`year`, original `exam_type`, `name_level_1`) in [ordered questions](../features/exams_df_ordered.csv). Of 15 exams, 10 had six families and five had seven. A full suite holds out roughly one-sixth of each exam's families. The fraction of questions varies with family size.

**Full suite draw.** Drew one family uniformly per exam per year from sorted labels with NumPy `default_rng(42)`. Held out 15 of 95 families. All models in the suite comparison shared the same 556 training and 116 test questions (17.26%). The five exam columns give family IDs (`name_level_1`). The last column counts held-out questions over all scored questions that year.

| Year | Individual | Team | Topic 1 | Topic 2 | Topic 3 | Test questions |
|---|---:|---:|---:|---:|---:|---:|
| 2024 | 1 | 6 | 5 | 3 | 4 | 44/257 |
| 2025 | 7 | 1 | 5 | 2 | 1 | 37/214 |
| 2026 | 4 | 6 | 5 | 5 | 5 | 35/201 |

## Training log

- One-hot encoded categorical and ordinal fields before splitting. Combined topic exams into one predictor category. Kept all 132 columns, including applicability flags. Masked inapplicable `optionLengthCv`, `stemOptionOverlapMean`, `stemOptionOverlapCV` and `optionHomogeneity`. Each fit learned mean imputation and z-scaling from its own training rows.
- Used shuffled five-fold `GroupKFold` by family (seed 44). Rebuilt all feature sets inside each training fold, then on all 556 training questions for final fits. Ridge, OLS and NN shared the same standardized inputs within each set.
- **LASSO tuning.** Minimized mean fold MSE over 81 log-spaced α values from 10⁻⁵ to 1. Centered the target within each fold for `lasso_path`. Refit with intercept, maximum 100,000 iterations.

### How predictors were retained

All three rules started from the same 132 predictors. Only the 556 training questions entered final feature selection. The 116 suite test questions stayed fixed. A predictor counted as selected whenever its fitted LASSO coefficient was nonzero.

| Rule | LASSO fits | Penalty α | Selection requirement | Kept |
|---|---|---|---|---:|
| Suite LASSO | 1 fit on all 556 questions | Tuned by family CV (0.0074989) | Selected in that fit | 43 |
| Intersection | 3 additional fits, one per sampling scheme | Retuned for each fit | 3 of 3 | 26 |
| Stability | 100 whole-family resamples | Fixed at 0.0074989 | ≥80 of 100 | 25 |

**Intersection** checked agreement across sampling schemes. Separately omitted 15% of individual questions, random whole families covering ≥15% of questions, or one fresh suite per year. Family CV on each remainder selected α = 0.0064938, 0.0115478 and 0.0086596, respectively.

**Stability** checked repeatability under the whole-family scheme alone. Each draw omitted families until ≥15% of questions were out. Holding α fixed isolated the effect of changing which families were included.

The two rules shared 21 predictors. Suite LASSO kept both `redoxReactions` and `resDemandClassifying`. The former passed Intersection but appeared in only 62/100 stability fits. The latter missed Intersection despite appearing in 99/100. See `feature_report` in [model.ipynb](model.ipynb).

### Model fits

- **Linear fits.** OLS with intercept. Ridge minimized pooled validation squared error over 41 log-spaced α values from 10⁻³ to 10⁵.
- **NN.** Tried single-layer ReLU (16 or 32 units) and two-layer 32→16 (ReLU or tanh, dropout 0.1 after each hidden layer). Sigmoid output throughout, plus a fifth 32→16 ReLU design with linear output. Full-batch MSE, AdamW, learning rate 0.003, weight decay 0.01. Stopped after 100 epochs without validation MSE improving by >10⁻⁷, capped at 1,500 epochs.
- Ranked designs by mean across seeds 42, 52 and 62 of pooled five-fold RMSE at each fold's best epoch. Refit with seed 42 for the winning design's median best epoch across 15 runs.
- **XGB.** The [XGBoost follow-up](#xgboost-across-feature-sets) used the same suite and five training folds. XGB in the comparison tables denotes the tuned fit.

## Suite test results

| Inputs | Count | Ridge α | NN hidden layers | Refit epochs | Ridge R² | OLS R² | NN R² | XGB R² |
|---|---:|---:|---|---:|---:|---:|---:| ---: |
| All | 132 | 630.957 | 32→16 tanh | 6 | 0.1367 | −0.0307 | 0.0869 | 0.2020 |
| Suite LASSO | 43 | 251.189 | 32→16 tanh | 28 | 0.1551 | 0.1736 | 0.1957 | **0.2346** |
| Intersection | 26 | 251.189 | 32→16 tanh | 33 | 0.1571 | 0.1181 | 0.1809 | 0.1717 |
| Stability | 25 | 251.189 | 16 ReLU | 32 | 0.1554 | 0.1077 | 0.1051 | 0.1838 |

Training-mean R² = −0.0145. LASSO R² = 0.1500. Among the original Ridge, OLS and NN fits, the 43-input NN had the lowest test RMSE (0.1836) and MAE (0.1449). Neither stricter screen improved NN performance. Ridge varied by only 0.0020 R² across the reduced sets. Exploratory comparison on one previously inspected suite draw.

**Run record.** [Fitting code](suite_experiment.py) · NumPy 2.4.6 · scikit-learn 1.9.1 · PyTorch 2.15.0 CPU, deterministic, one thread. Draw seeds 2026–2029 in question, family, suite and stability order. For fold k = 1…5, added 100k to draw seeds and k to the base CV seed. Repeated stability draws and final NN predictions matched exactly.

## Retained predictors and coefficients

Each coefficient gives the fitted change in `normalized_average_score` per one training standard deviation of that predictor, holding the other inputs fixed. Scaling includes binary indicators. The intercept is the prediction at the training means. A dash marks a zero LASSO coefficient or an input excluded from a refit. Counts exclude intercepts. The NN uses the same retained inputs but has no single slope per predictor.

### LASSO by test split

The earlier question and family runs and the current full suite run each used split seed 42. These fits used different test questions. Only the full suite split supplied the results above.

| Holdout | Train / test | Five-fold CV | α | Retained | Test R² |
|---|---:|---|---:|---:|---:|
| Random questions (15%) | 571 / 101 | Question, seed 42 | 0.0086596 | 42 | 0.3155 |
| Random families until ≥15% | 570 / 102 | Family, seed 44 | 0.0100000 | 35 | 0.2967 |
| Full suite | 556 / 116 | Family, seed 44 | 0.0074989 | 43 | 0.1500 |

<details>
<summary>Nonzero LASSO coefficients by test split</summary>

| Predictor | Question | Family | Suite |
|---|---:|---:|---:|
| **Intercept** | 0.444818 | 0.453788 | 0.456226 |
| `acidBaseEquilibria` | — | -0.003870 | — |
| `allNoneAboveFalse` | — | — | 0.004467 |
| `bondingAndPotentialEnergy` | -0.003129 | -0.004420 | -0.006819 |
| `chemicalEquilibrium` | -0.000676 | — | — |
| `cognitiveProcessType_cp1Remember` | 0.005378 | 0.007598 | 0.000003 |
| `cognitiveProcessType_cp4Analyze` | -0.009839 | -0.013953 | -0.012328 |
| `eqpInteraction` | -0.000057 | — | -0.005837 |
| `eqpParticle` | -0.002595 | -0.007465 | -0.001668 |
| `eqpPhysicalProperties` | — | 0.003183 | 0.008591 |
| `equationCt` | -0.005424 | — | -0.003836 |
| `exam_type_Individual_Exam` | — | — | -0.002171 |
| `extraneousData` | -0.015049 | -0.011742 | -0.015423 |
| `farthestRetentionLoad` | — | — | -0.009973 |
| `farthestRetentionScore` | -0.010050 | -0.016394 | -0.012379 |
| `heatAndWork` | -0.004517 | -0.003055 | -0.007549 |
| `hybridization` | -0.009549 | -0.006732 | -0.010864 |
| `infoLoadEquations` | -0.015284 | -0.015075 | -0.024447 |
| `infoLoadNonWords` | -0.008027 | -0.003584 | -0.013144 |
| `infoLoadWords` | -0.008582 | -0.011597 | -0.000991 |
| `interconnectedness_0` | 0.009128 | — | 0.001961 |
| `interconnectedness_2` | -0.001183 | — | — |
| `ktAFactual` | 0.008670 | 0.000278 | — |
| `ktBConceptual` | -0.004056 | — | -0.003673 |
| `logicTwist` | -0.003799 | — | -0.007020 |
| `massSpectra` | — | 0.001135 | 0.002004 |
| `matterWavesAndUncertainty` | -0.003975 | -0.006277 | -0.009007 |
| `molecularOrbitalTheory` | -0.007925 | -0.009676 | -0.010909 |
| `numEquations` | -0.032320 | -0.032605 | -0.029598 |
| `numericOrderTrue` | — | — | 0.000540 |
| `nWords` | -0.031163 | -0.026190 | -0.020815 |
| `optionHomogeneity` | — | -0.000537 | — |
| `phenomenonUse` | -0.020412 | -0.016016 | -0.025684 |
| `photoelectricEffectAndPES` | -0.005473 | -0.001160 | — |
| `redoxReactions` | — | — | 0.001171 |
| `representationGraph` | -0.013568 | -0.005415 | -0.004785 |
| `representationTable` | 0.002832 | 0.003469 | 0.006832 |
| `resDemandClassifying` | 0.005854 | 0.011677 | 0.008904 |
| `resDemandCounting` | -0.010389 | -0.009848 | -0.011868 |
| `resDemandDescribing` | — | — | -0.000622 |
| `resDemandEquationSetupOnly` | -0.006859 | -0.006391 | -0.010403 |
| `resDemandInterpretingData` | 0.004888 | 0.004204 | 0.002279 |
| `resDemandJustifying` | -0.003705 | -0.002338 | — |
| `resDemandNonContent` | 0.001271 | 0.001076 | 0.002115 |
| `resDemandPredicting` | -0.001152 | -0.000820 | — |
| `responseFormat_selected` | 0.035197 | 0.033592 | 0.038241 |
| `schrodingerAndParticleInABox` | -0.000780 | — | -0.004887 |
| `scoredItemPosition` | -0.015074 | -0.018675 | -0.016502 |
| `solubilityRulesAndEquilibria` | -0.003031 | — | -0.009509 |
| `solutionsAndMixtures` | -0.001917 | — | -0.007564 |
| `standaloneStemFalse` | -0.000880 | — | — |
| `standaloneStemTrue` | — | 0.006224 | 0.004090 |
| `typeKFormatFalse` | 0.008526 | — | — |
| `unitConversion` | -0.002804 | -0.004736 | -0.011820 |

</details>

### Feature selection within the full suite training set

Intersection and Stability select inputs. Each has separate Ridge and OLS coefficients after refitting on all 556 training questions. The last column counts the whole-family resamples in which LASSO retained each predictor. Stability required at least 80.

<details>
<summary>Ridge and OLS coefficients by retained input set</summary>

| Predictor | Suite Ridge | Suite OLS | Intersection Ridge | Intersection OLS | Stability Ridge | Stability OLS | Selected / 100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Intercept** | 0.456226 | 0.456226 | 0.456226 | 0.456226 | 0.456226 | 0.456226 | — |
| `allNoneAboveFalse` | 0.010172 | 0.008599 | — | — | — | — | 67 |
| `bondingAndPotentialEnergy` | -0.007287 | -0.011375 | -0.009270 | -0.014221 | -0.013290 | -0.020191 | 91 |
| `cognitiveProcessType_cp1Remember` | 0.004644 | 0.002191 | — | — | — | — | 48 |
| `cognitiveProcessType_cp4Analyze` | -0.013925 | -0.018763 | -0.014164 | -0.018009 | -0.013972 | -0.016550 | 99 |
| `eqpInteraction` | -0.007330 | -0.005518 | -0.009629 | -0.009186 | — | — | 79 |
| `eqpParticle` | -0.005670 | -0.006108 | — | — | — | — | 44 |
| `eqpPhysicalProperties` | 0.009637 | 0.009337 | 0.013062 | 0.015495 | 0.013828 | 0.018373 | 99 |
| `equationCt` | -0.007524 | -0.005978 | -0.009326 | -0.009375 | -0.008583 | -0.007735 | 89 |
| `exam_type_Individual_Exam` | -0.007185 | -0.015508 | — | — | — | — | 57 |
| `extraneousData` | -0.015698 | -0.026446 | -0.016553 | -0.026115 | -0.013987 | -0.019896 | 100 |
| `farthestRetentionLoad` | -0.009004 | 0.007430 | — | — | — | — | 75 |
| `farthestRetentionScore` | -0.012466 | -0.023203 | -0.020034 | -0.025858 | -0.020445 | -0.026548 | 100 |
| `heatAndWork` | -0.010420 | -0.014193 | -0.010448 | -0.012573 | — | — | 78 |
| `hybridization` | -0.012785 | -0.021851 | -0.009791 | -0.014971 | -0.014451 | -0.024016 | 96 |
| `infoLoadEquations` | -0.020146 | -0.032463 | -0.024388 | -0.030423 | -0.026548 | -0.035799 | 100 |
| `infoLoadNonWords` | -0.011017 | -0.016494 | -0.016654 | -0.021807 | -0.016579 | -0.020449 | 100 |
| `infoLoadWords` | -0.006141 | -0.006643 | — | — | — | — | 43 |
| `interconnectedness_0` | 0.004792 | 0.007171 | — | — | — | — | 58 |
| `ktBConceptual` | -0.006505 | -0.006780 | -0.007526 | -0.008904 | -0.008186 | -0.009706 | 81 |
| `logicTwist` | -0.010392 | -0.013986 | — | — | -0.008700 | -0.012040 | 97 |
| `massSpectra` | 0.006237 | 0.007961 | — | — | 0.007891 | 0.011419 | 84 |
| `matterWavesAndUncertainty` | -0.011332 | -0.017083 | -0.010849 | -0.016011 | -0.010900 | -0.016003 | 99 |
| `molecularOrbitalTheory` | -0.012655 | -0.018336 | -0.011334 | -0.017066 | -0.012633 | -0.019241 | 98 |
| `numEquations` | -0.022252 | -0.025278 | -0.025912 | -0.030584 | -0.022765 | -0.025247 | 100 |
| `numericOrderTrue` | 0.006162 | 0.011473 | — | — | — | — | 63 |
| `nWords` | -0.019821 | -0.027590 | -0.016526 | -0.022238 | -0.017551 | -0.024696 | 100 |
| `phenomenonUse` | -0.022507 | -0.030315 | -0.023929 | -0.030770 | -0.022713 | -0.028238 | 100 |
| `redoxReactions` | 0.005136 | 0.005401 | 0.006976 | 0.007999 | — | — | 62 |
| `representationGraph` | -0.009780 | -0.014907 | -0.009247 | -0.011495 | — | — | 72 |
| `representationTable` | 0.007959 | 0.013028 | 0.012560 | 0.021463 | — | — | 77 |
| `resDemandClassifying` | 0.011565 | 0.016435 | — | — | 0.015178 | 0.020151 | 99 |
| `resDemandCounting` | -0.013260 | -0.018480 | -0.012572 | -0.017853 | -0.013243 | -0.018657 | 96 |
| `resDemandDescribing` | -0.005774 | -0.007426 | — | — | — | — | 55 |
| `resDemandEquationSetupOnly` | -0.013127 | -0.017310 | -0.013255 | -0.015597 | -0.015752 | -0.021476 | 98 |
| `resDemandInterpretingData` | 0.004815 | 0.008194 | — | — | — | — | 67 |
| `resDemandNonContent` | 0.005153 | 0.006006 | — | — | — | — | 73 |
| `responseFormat_selected` | 0.025856 | 0.036488 | 0.037057 | 0.051684 | 0.034455 | 0.046235 | 100 |
| `schrodingerAndParticleInABox` | -0.007489 | -0.009658 | — | — | — | — | 79 |
| `scoredItemPosition` | -0.017479 | -0.026539 | -0.015166 | -0.022042 | -0.015220 | -0.022193 | 99 |
| `solubilityRulesAndEquilibria` | -0.013704 | -0.016925 | -0.014480 | -0.018522 | -0.012504 | -0.014933 | 98 |
| `solutionsAndMixtures` | -0.011787 | -0.013168 | — | — | -0.011969 | -0.015351 | 99 |
| `standaloneStemTrue` | 0.010048 | 0.007412 | — | — | — | — | 66 |
| `unitConversion` | -0.014998 | -0.021027 | -0.015489 | -0.019271 | -0.012902 | -0.014610 | 100 |

</details>

<details>
<summary>Three training-only LASSO fits used for Intersection</summary>

The question, family and suite draws left 472, 467 and 444 training questions, respectively. They retained 49, 33 and 43 predictors. The 26 rows with a nonzero coefficient in all three columns formed Intersection. None of these fits used the 116 held-out suite questions.

| Predictor | Question | Family | Suite |
|---|---:|---:|---:|
| **Intercept** | 0.453808 | 0.448586 | 0.451851 |
| `absorbanceAndUVVis` | 0.001203 | — | — |
| `activationEnergyAndCatalysis` | — | — | 0.001215 |
| `allNoneAboveFalse` | 0.006117 | — | 0.005801 |
| `atomicModelsAndExperiments` | — | — | 0.000730 |
| `atomicStructureAndIsotopes` | -0.003025 | — | -0.004281 |
| `bondingAndPotentialEnergy` | -0.008895 | -0.003139 | -0.008717 |
| `cognitiveProcessType_cp1Remember` | — | 0.004458 | 0.000853 |
| `cognitiveProcessType_cp4Analyze` | -0.013703 | -0.015074 | -0.012959 |
| `cognitiveProcessType_cp5Evaluate` | -0.000580 | — | -0.000264 |
| `crossRepresentation` | -0.000378 | — | — |
| `electrochemicalCells` | — | 0.000012 | — |
| `eqpInteraction` | -0.010160 | -0.004121 | -0.007105 |
| `eqpParticle` | -0.004061 | — | — |
| `eqpPhysicalProperties` | 0.008373 | 0.004250 | 0.005142 |
| `equationCt` | -0.004141 | -0.002904 | -0.004340 |
| `exam_type_Individual_Exam` | -0.000898 | — | -0.000960 |
| `extraneousData` | -0.019790 | -0.012562 | -0.018267 |
| `farthestRetentionLoad` | -0.002099 | -0.021199 | — |
| `farthestRetentionScore` | -0.016791 | -0.000984 | -0.019018 |
| `gasBehavior` | — | — | -0.006626 |
| `heatAndWork` | -0.008076 | -0.005190 | -0.002137 |
| `hybridization` | -0.018915 | -0.009842 | -0.013818 |
| `infoLoadEquations` | -0.032464 | -0.019001 | -0.019433 |
| `infoLoadNonWords` | -0.017535 | -0.011735 | -0.013496 |
| `interconnectedness_0` | 0.001726 | — | — |
| `ktAFactual` | — | — | 0.002482 |
| `ktBConceptual` | -0.005496 | -0.002358 | -0.000092 |
| `logicTwist` | -0.006963 | — | -0.007023 |
| `matterWavesAndUncertainty` | -0.002503 | -0.005860 | -0.006011 |
| `molecularGeometryAndPolarity` | 0.002218 | — | — |
| `molecularOrbitalTheory` | -0.015098 | -0.008176 | -0.010697 |
| `numEquations` | -0.031301 | -0.034093 | -0.039183 |
| `numericOrderTrue` | 0.004084 | — | — |
| `nWords` | -0.017874 | -0.016390 | -0.011729 |
| `phaseEquilibria` | -0.001259 | — | — |
| `phenomenonUse` | -0.025278 | -0.024328 | -0.020089 |
| `redoxReactions` | 0.006256 | 0.002689 | 0.005067 |
| `representationGraph` | -0.005848 | -0.002154 | -0.009873 |
| `representationMacroscopic` | 0.001536 | — | — |
| `representationTable` | 0.013678 | 0.009547 | 0.009848 |
| `resDemandClassifying` | 0.006476 | — | 0.007600 |
| `resDemandCounting` | -0.013162 | -0.007851 | -0.010471 |
| `resDemandDescribing` | — | -0.001867 | -0.003074 |
| `resDemandEquationSetupOnly` | -0.019453 | -0.006182 | -0.014997 |
| `resDemandFactRecall` | -0.000738 | — | — |
| `resDemandInterpretingData` | 0.000079 | — | 0.006960 |
| `resDemandJustifying` | — | — | -0.005583 |
| `resDemandNonContent` | 0.002374 | — | 0.003026 |
| `resDemandPredicting` | -0.008677 | — | — |
| `resDemandRanking` | 0.000314 | — | 0.000470 |
| `responseFormat_selected` | 0.037380 | 0.025597 | 0.038044 |
| `schrodingerAndParticleInABox` | -0.007964 | -0.003136 | — |
| `scoredItemPosition` | -0.017120 | -0.012975 | -0.018272 |
| `solubilityRulesAndEquilibria` | -0.009577 | -0.006138 | -0.009055 |
| `solutionsAndMixtures` | -0.008342 | — | -0.008215 |
| `standaloneStemTrue` | 0.004881 | 0.010650 | — |
| `typeKFormatFalse` | — | 0.004012 | — |
| `unitConversion` | -0.012537 | -0.012527 | -0.007307 |

</details>

## Construct and permutation selection

**The random-forest-selected NN preserved similar RMSE with substantially less coding.** It used 8 fields instead of 42 and achieved test R² 0.1995 versus 0.1957 for the Suite LASSO NN. RMSE fell by 0.0004, while MAE rose by 0.0074. The small RMSE advantage is sensitive to individual families. Treat RF10 as a lower-burden candidate for a fresh suite, without claiming a dependable gain in accuracy.

**Full gradient boosting led the original comparison** with R² 0.2292, RMSE 0.1798 and MAE 0.1444. It required all 113 fields. Neither tree selector at the fixed 43-column limit beat the Suite NN. None of the new sets improved Ridge. Direct Sparse Group LASSO scored about the same as LASSO while using 95 fields. These comparisons are exploratory because this suite was previously examined.

### Paired suite results

Each row uses the same 116 questions. RF and GB mean random forest and gradient boosting. The number after the selector is the requested column limit. Fields count distinct source bundles, treating each one-hot set, flag pair or metric with its applicability flag as one field. This approximates coding effort.

Deltas subtract the corresponding reference. NN and Ridge use their respective Suite LASSO fits. Direct Sparse Group LASSO (SGL) uses direct LASSO. RF and GB use their respective full fits. XGB uses full GB as the reference. The table includes XGB on the original suite sets, SGL, the two NN-selected limits and the matched 43-column limits. [All XGB limits](#xgboost-across-feature-sets) appear below. Lower RMSE and MAE and higher R² are better.

| Fit | Columns | Fields | RMSE | MAE | R² | ΔRMSE | ΔMAE | ΔR² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All NN | 132 | 113 | 0.1957 | 0.1581 | 0.0869 | +0.0120 | +0.0132 | -0.1089 |
| Suite NN | 43 | 42 | 0.1836 | 0.1449 | 0.1957 | — | — | — |
| SGL NN | 105 | 95 | 0.1936 | 0.1532 | 0.1058 | +0.0100 | +0.0082 | -0.0899 |
| RF10 NN | 10 | 8 | 0.1832 | 0.1523 | 0.1995 | -0.0004 | +0.0074 | +0.0038 |
| RF43 NN | 43 | 30 | 0.1916 | 0.1515 | 0.1242 | +0.0080 | +0.0066 | -0.0715 |
| GB10 NN | 9 | 7 | 0.1849 | 0.1542 | 0.1847 | +0.0012 | +0.0093 | -0.0110 |
| GB43 NN | 43 | 34 | 0.1892 | 0.1502 | 0.1459 | +0.0056 | +0.0053 | -0.0498 |
| All Ridge | 132 | 113 | 0.1902 | 0.1545 | 0.1367 | +0.0020 | +0.0033 | -0.0184 |
| Suite Ridge | 43 | 42 | 0.1882 | 0.1512 | 0.1551 | — | — | — |
| SGL Ridge | 105 | 95 | 0.1903 | 0.1540 | 0.1364 | +0.0021 | +0.0029 | -0.0187 |
| RF10 Ridge | 10 | 8 | 0.2069 | 0.1645 | -0.0212 | +0.0187 | +0.0133 | -0.1763 |
| RF43 Ridge | 43 | 30 | 0.1934 | 0.1575 | 0.1079 | +0.0052 | +0.0063 | -0.0472 |
| GB10 Ridge | 9 | 7 | 0.2176 | 0.1667 | -0.1291 | +0.0294 | +0.0155 | -0.2842 |
| GB43 Ridge | 43 | 34 | 0.1906 | 0.1556 | 0.1333 | +0.0024 | +0.0044 | -0.0218 |
| Suite LASSO | 43 | 42 | 0.1888 | 0.1518 | 0.1500 | — | — | — |
| SGL direct | 105 | 95 | 0.1888 | 0.1545 | 0.1494 | +0.0001 | +0.0027 | -0.0006 |
| All RF | 132 | 113 | 0.1819 | 0.1450 | 0.2105 | — | — | — |
| RF10 RF | 10 | 8 | 0.1859 | 0.1520 | 0.1753 | +0.0040 | +0.0071 | -0.0352 |
| RF43 RF | 43 | 30 | 0.1864 | 0.1482 | 0.1715 | +0.0044 | +0.0032 | -0.0390 |
| All GB | 132 | 113 | 0.1798 | 0.1444 | 0.2292 | — | — | — |
| GB10 GB | 9 | 7 | 0.1858 | 0.1520 | 0.1762 | +0.0061 | +0.0075 | -0.0530 |
| GB43 GB | 43 | 34 | 0.1829 | 0.1480 | 0.2025 | +0.0031 | +0.0036 | -0.0267 |
| All XGB | 132 | 113 | 0.1829 | 0.1462 | 0.2020 | +0.0031 | +0.0017 | -0.0272 |
| Suite XGB | 43 | 42 | 0.1791 | 0.1428 | 0.2346 | -0.0006 | -0.0016 | +0.0054 |
| Intersection XGB | 26 | 26 | 0.1863 | 0.1501 | 0.1717 | +0.0066 | +0.0057 | -0.0575 |
| Stability XGB | 25 | 25 | 0.1850 | 0.1484 | 0.1838 | +0.0052 | +0.0040 | -0.0454 |
| SGL XGB | 105 | 95 | 0.1835 | 0.1449 | 0.1973 | +0.0037 | +0.0005 | -0.0319 |
| RF10 XGB | 10 | 8 | 0.1866 | 0.1526 | 0.1698 | +0.0068 | +0.0082 | -0.0594 |
| RF43 XGB | 43 | 30 | 0.1888 | 0.1525 | 0.1495 | +0.0091 | +0.0081 | -0.0797 |
| GB10 XGB | 9 | 7 | 0.1822 | 0.1494 | 0.2081 | +0.0024 | +0.0049 | -0.0211 |
| GB43 XGB | 43 | 34 | 0.1864 | 0.1507 | 0.1714 | +0.0066 | +0.0063 | -0.0578 |

**Sensitivity to individual exams.** RF10 NN reduced squared error in 8 of 15 families. Its largest reductions were in 2025 Topic 1 family 5 (−0.0660 summed squared error) and 2026 Team family 6 (−0.0585). Each exceeded the net reduction across all 116 questions (−0.0185). Dropping either family would reverse the RMSE comparison. The largest loss was in 2024 Individual family 1 (+0.0947). GB10 NN improved 7 families and SGL NN improved 4. For Ridge, 2026 Topic 2 family 5 alone accounted for 72% of RF10’s excess squared error and 87% of GB10’s.

<details>
<summary>RMSE by held-out family for the reference and primary NNs</summary>

| Year / exam / family | n | Suite | SGL | RF10 | GB10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2024 / Individual_Exam / 1 | 7 | 0.1619 | 0.1904 | 0.1994 | 0.1963 |
| 2024 / Team_Exam / 6 | 9 | 0.2231 | 0.2632 | 0.2189 | 0.2264 |
| 2024 / Topic_1 / 5 | 12 | 0.1662 | 0.1849 | 0.1559 | 0.1579 |
| 2024 / Topic_2 / 3 | 7 | 0.1600 | 0.1610 | 0.1691 | 0.1631 |
| 2024 / Topic_3 / 4 | 9 | 0.2330 | 0.2376 | 0.2306 | 0.2011 |
| 2025 / Individual_Exam / 7 | 5 | 0.0487 | 0.0686 | 0.1143 | 0.0891 |
| 2025 / Team_Exam / 1 | 8 | 0.1847 | 0.1801 | 0.1859 | 0.1623 |
| 2025 / Topic_1 / 5 | 7 | 0.2056 | 0.1929 | 0.1812 | 0.1857 |
| 2025 / Topic_2 / 2 | 11 | 0.1182 | 0.1195 | 0.1440 | 0.1454 |
| 2025 / Topic_3 / 1 | 6 | 0.1809 | 0.1929 | 0.1579 | 0.1642 |
| 2026 / Individual_Exam / 4 | 6 | 0.1879 | 0.1726 | 0.1606 | 0.1702 |
| 2026 / Team_Exam / 6 | 8 | 0.2383 | 0.2869 | 0.2224 | 0.2482 |
| 2026 / Topic_1 / 5 | 9 | 0.2064 | 0.1574 | 0.2169 | 0.2050 |
| 2026 / Topic_2 / 5 | 8 | 0.1667 | 0.1839 | 0.1556 | 0.2122 |
| 2026 / Topic_3 / 5 | 4 | 0.1396 | 0.1712 | 0.1557 | 0.1530 |

</details>

### Training design and validation

Followed the [feature selection plan](feature_selection_plan.md) using the [frozen files](data/) and [original Ridge and NN settings](#model-fits). The saved folds reproduced the seed-44 split. No family crossed a fitting and validation boundary or the train/test boundary. Inner family folds used seeds 45–49. Final selection used the saved five folds on all 556 training questions. Every fit learned its own imputation and scaling. Only the group and bundle labels came from the predictor metadata. The sorted test-ID SHA-256 matched the plan before scoring.

**Sparse Group LASSO.** Minimized squared error divided by 2n plus λ times the sum of ρ times the L1 norm and (1 − ρ) times the group L2 norms weighted by square root of group size. The intercept was unpenalized. For each ρ in {0.10, 0.25, 0.50, 0.75, 0.90}, bisection located the zero-slope threshold on each fitting partition. Accelerated proximal gradient followed 41 log-spaced fractions from 1 to 0.001. Pooled inner MSE selected the pair, with fewer retained columns across inner fits breaking ties. Absolute slopes above 10⁻⁷ entered refits. All paths converged and every selected set was nonempty.

| Partition | ρ | Fraction | λ | Inner MSE | Columns | Groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Final | 0.10 | 0.149624 | 0.0073022 | 0.032020 | 105 | 13 |
| 1 | 0.90 | 0.125893 | 0.0083559 | 0.028577 | 50 | 14 |
| 2 | 0.90 | 0.177828 | 0.0113680 | 0.032958 | 41 | 12 |
| 3 | 0.10 | 0.177828 | 0.0086931 | 0.031627 | 49 | 10 |
| 4 | 0.25 | 0.177828 | 0.0082652 | 0.032117 | 86 | 11 |
| 5 | 0.10 | 0.177828 | 0.0087524 | 0.031707 | 103 | 13 |

**Tree rankings.** RF used 500 trees and half the columns at each split. GB used 200 depth-2 trees, squared error and learning rate 0.03. Both required five observations per leaf. For seeds 42, 52 and 62, each inner validation set supplied 20 joint row shuffles per bundle in first-appearance order. Both models used the same permutations from NumPy `default_rng([seed, outer, inner])`, with outer 0 for final ranking and inner 1–5. Averaged paired changes in squared error over shuffles and seeds and weighted folds by question count. Correlated fields can share predictive information, so low importance can reflect redundancy.

Ranked positive values by decreasing importance, then name. Each prefix ended before the first bundle that would exceed its limit. Reused identical fold inputs and preserved CSV column order for the new selectors. Suite LASSO kept its original absolute-coefficient order. Tree evaluation fits used seed 42. Ridge, NN and the corresponding tree shared each selected set. The lowest mean across seeds of pooled NN validation RMSE determined the limit for all three fits, with smaller limits winning ties. The 43-column comparison was fixed in advance.

**Both NNs chose the 10-column limit.** Among the seven limits, Ridge preferred 43 for RF and 60 for GB (tied with 80). The selecting trees preferred 60 for RF and 30 for GB. Both trees had lower validation RMSE with all 132 columns than at any restricted limit. Only 56 RF and 35 GB bundles had positive full-training importance. GB exhausted them at 44 columns, so its 60 and 80 runs coincide.

![Pooled family validation RMSE against mean actual columns for both selectors](results/validation.png)

Error entries give pooled validation RMSE ± the sample SD of five fold RMSEs. NN errors average across seeds. These are tuning scores. The SD measures variation across folds. The final counts use all training rows. The Intersection and Stability rows show the new XGB runs only. Dashes indicate metrics outside the original validation export.

| Run | Mean columns (range) | Mean fields | Final cols / fields | NN | Ridge | RF | GB | XGB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 132.0 (132–132) | 113.0 | 132 / 113 | 0.18175 ± 0.0093 | 0.18009 ± 0.0125 | 0.18185 ± 0.0156 | 0.18426 ± 0.0138 | 0.18201 ± 0.0114 |
| Suite | 36.6 (27–45) | 36.2 | 43 / 42 | 0.18037 ± 0.0109 | 0.17981 ± 0.0112 | — | — | 0.17982 ± 0.0115 |
| SGL | 65.8 (41–103) | 59.4 | 105 / 95 | 0.18554 ± 0.0067 | 0.18151 ± 0.0106 | — | — | 0.18148 ± 0.0115 |
| RF10 | 9.4 (8–10) | 7.4 | 10 / 8 | 0.18007 ± 0.0146 | 0.18285 ± 0.0132 | 0.18553 ± 0.0176 | — | 0.18259 ± 0.0140 |
| RF20 | 19.6 (19–20) | 14.0 | 20 / 13 | 0.18430 ± 0.0095 | 0.18516 ± 0.0117 | 0.18574 ± 0.0178 | — | 0.18424 ± 0.0124 |
| RF30 | 30.0 (30–30) | 21.6 | 29 / 20 | 0.18073 ± 0.0097 | 0.18365 ± 0.0118 | 0.18488 ± 0.0164 | — | 0.18321 ± 0.0129 |
| RF40 | 40.0 (40–40) | 28.8 | 40 / 27 | 0.18055 ± 0.0109 | 0.18319 ± 0.0129 | 0.18439 ± 0.0161 | — | 0.18323 ± 0.0121 |
| RF43 | 42.6 (42–43) | 30.6 | 43 / 30 | 0.18057 ± 0.0127 | 0.18254 ± 0.0127 | 0.18415 ± 0.0165 | — | 0.18250 ± 0.0123 |
| RF60 | 60.0 (60–60) | 46.2 | 60 / 46 | 0.18324 ± 0.0147 | 0.18299 ± 0.0140 | 0.18373 ± 0.0161 | — | 0.18312 ± 0.0135 |
| RF80 | 71.4 (67–76) | 57.6 | 70 / 56 | 0.18458 ± 0.0132 | 0.18324 ± 0.0128 | 0.18404 ± 0.0159 | — | 0.18404 ± 0.0121 |
| GB10 | 9.6 (8–10) | 7.6 | 9 / 7 | 0.17986 ± 0.0147 | 0.18235 ± 0.0133 | — | 0.18740 ± 0.0170 | 0.18378 ± 0.0158 |
| GB20 | 19.2 (16–20) | 14.6 | 20 / 14 | 0.18528 ± 0.0101 | 0.18419 ± 0.0094 | — | 0.18725 ± 0.0140 | 0.18376 ± 0.0122 |
| GB30 | 29.8 (29–30) | 22.8 | 30 / 24 | 0.18214 ± 0.0094 | 0.18287 ± 0.0105 | — | 0.18553 ± 0.0122 | 0.18283 ± 0.0135 |
| GB40 | 39.0 (37–40) | 30.0 | 40 / 31 | 0.18206 ± 0.0124 | 0.18186 ± 0.0123 | — | 0.18570 ± 0.0133 | 0.18308 ± 0.0134 |
| GB43 | 41.6 (37–43) | 31.8 | 43 / 34 | 0.18241 ± 0.0151 | 0.18152 ± 0.0126 | — | 0.18575 ± 0.0132 | 0.18310 ± 0.0135 |
| GB60 | 45.4 (37–51) | 35.2 | 44 / 35 | 0.18171 ± 0.0118 | 0.18143 ± 0.0129 | — | 0.18559 ± 0.0133 | 0.18286 ± 0.0137 |
| GB80 | 45.4 (37–51) | 35.2 | 44 / 35 | 0.18171 ± 0.0118 | 0.18143 ± 0.0129 | — | 0.18559 ± 0.0133 | 0.18286 ± 0.0137 |
| Intersection | 19.2 (14–27) | 19.2 | 26 / 26 | — | — | — | — | 0.18297 ± 0.0130 |
| Stability | 23.2 (17–33) | 23.2 | 25 / 25 | — | — | — | — | 0.18148 ± 0.0144 |

<details>
<summary>Ridge penalties and NN refit settings by run</summary>

| Run | Ridge α | NN design | Epochs |
| --- | ---: | ---: | ---: |
| All | 630.957 | 32-16 Tanh + dropout | 6 |
| Suite | 251.189 | 32-16 Tanh + dropout | 28 |
| SGL | 398.107 | 32-16 Tanh + dropout | 21 |
| RF10 | 100.000 | 32-16 Tanh + dropout | 18 |
| RF20 | 251.189 | 32-16 Tanh + dropout | 30 |
| RF30 | 398.107 | 32-16 ReLU + dropout | 35 |
| RF40 | 398.107 | 32-16 Tanh + dropout | 52 |
| RF43 | 398.107 | 32-16 ReLU + dropout | 24 |
| RF60 | 398.107 | 32-16 ReLU + dropout | 17 |
| RF80 | 630.957 | 32-16 ReLU + dropout | 18 |
| GB10 | 100.000 | 32-16 ReLU + dropout | 40 |
| GB20 | 251.189 | 32-16 ReLU + dropout | 25 |
| GB30 | 398.107 | 32-16 ReLU + dropout | 31 |
| GB40 | 398.107 | 32-16 ReLU + dropout | 33 |
| GB43 | 398.107 | 32-16 ReLU + dropout | 28 |
| GB60 | 398.107 | 32-16 Tanh + dropout | 13 |
| GB80 | 398.107 | 32-16 Tanh + dropout | 13 |

</details>

### Which features were retained?

**Both compact NNs used** `responseFormat` (three indicators), `nWords`, `numEquations`, `farthestRetentionLoad`, `farthestRetentionScore`, `phenomenonUse` and `equationCt`. RF10 also used `infoLoadEquations`. GB10 stopped at nine columns because the next bundle contained five cognitive-process indicators. Both selectors ranked response format first. Jointly shuffling it raised validation MSE by 0.003674 for RF and 0.004799 for GB.

**SGL retained 105 of 132 columns** in 13 of 14 groups. Only Item construction dropped out entirely. Its largest absolute standardized slopes were `responseFormat_selected` (+0.02904), `phenomenonUse` (−0.02713) and `numEquations` (−0.02692). The intercept was 0.456226. Retention varied from 41 to 103 columns across the five outer fits.

The tables give full-training selections and the number of outer fitting partitions that retained each feature. Importance is the increase in held-out inner MSE for a whole bundle. Coefficients are signed changes per training standard deviation. Neither measure establishes causality.

<details>
<summary>Random forest · retained columns at limits 10 and 43, bundle importance and selection counts</summary>

| Rank | Encoded columns shuffled together | ΔMSE | In 10 | Folds / 5 at 10 | Folds / 5 at 43 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | `responseFormat_constructed`, `responseFormat_mixed`, `responseFormat_selected` | 0.00367372 | yes | 5 | 5 |
| 2 | `nWords` | 0.00208942 | yes | 5 | 5 |
| 3 | `farthestRetentionLoad` | 0.00159526 | yes | 5 | 5 |
| 4 | `numEquations` | 0.00098127 | yes | 5 | 5 |
| 5 | `phenomenonUse` | 0.00048582 | yes | 3 | 5 |
| 6 | `equationCt` | 0.00038286 | yes | 4 | 5 |
| 7 | `farthestRetentionScore` | 0.00036175 | yes | 2 | 5 |
| 8 | `infoLoadEquations` | 0.00035851 | yes | 3 | 4 |
| 9 | `resDemandJustifying` | 0.00023082 | — | 1 | 5 |
| 10 | `cognitiveProcessType_cp1Remember`, `cognitiveProcessType_cp2Understand`, `cognitiveProcessType_cp3Apply`, `cognitiveProcessType_cp4Analyze`, `cognitiveProcessType_cp5Evaluate` | 0.00022491 | — | 0 | 4 |
| 11 | `infoLoadNonWords` | 0.00011714 | — | 0 | 5 |
| 12 | `resDemandEquationSetupOnly` | 0.00011122 | — | 0 | 3 |
| 13 | `optionHomogeneity`, `optionHomogeneityApplicable` | 0.00009949 | — | 0 | 4 |
| 14 | `scoredNQuestions` | 0.00009400 | — | 2 | 4 |
| 15 | `resDemandWritingReaction` | 0.00008523 | — | 0 | 5 |
| 16 | `representationSymbolic` | 0.00007959 | — | 0 | 5 |
| 17 | `acidBaseEquilibria` | 0.00006737 | — | 0 | 0 |
| 18 | `allNoneAboveTrue`, `allNoneAboveFalse` | 0.00005885 | — | 0 | 5 |
| 19 | `eqpInteraction` | 0.00005752 | — | 0 | 4 |
| 20 | `standaloneStemTrue`, `standaloneStemFalse` | 0.00003622 | — | 0 | 4 |
| 21 | `interconnectedness_0`, `interconnectedness_1`, `interconnectedness_2` | 0.00003153 | — | 0 | 2 |
| 22 | `typeKFormatTrue`, `typeKFormatFalse` | 0.00002894 | — | 0 | 3 |
| 23 | `solutionsAndMixtures` | 0.00002694 | — | 0 | 3 |
| 24 | `eqpPhysicalProperties` | 0.00002384 | — | 0 | 0 |
| 25 | `stemOptionOverlapCV`, `stemOptionOverlapCVApplicable` | 0.00002110 | — | 0 | 3 |
| 26 | `bondingAndPotentialEnergy` | 0.00001876 | — | 0 | 2 |
| 27 | `crossRepresentation` | 0.00001601 | — | 0 | 1 |
| 28 | `solubilityRulesAndEquilibria` | 0.00001421 | — | 0 | 3 |
| 29 | `molecularOrbitalTheory` | 0.00001187 | — | 0 | 1 |
| 30 | `reactionRatesAndRateLaws` | 0.00001067 | — | 0 | 0 |

</details>

<details>
<summary>Gradient boosting · retained columns at limits 10 and 43, bundle importance and selection counts</summary>

| Rank | Encoded columns shuffled together | ΔMSE | In 10 | Folds / 5 at 10 | Folds / 5 at 43 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | `responseFormat_constructed`, `responseFormat_mixed`, `responseFormat_selected` | 0.00479895 | yes | 5 | 5 |
| 2 | `numEquations` | 0.00163467 | yes | 5 | 5 |
| 3 | `farthestRetentionLoad` | 0.00127943 | yes | 5 | 5 |
| 4 | `nWords` | 0.00117646 | yes | 4 | 5 |
| 5 | `phenomenonUse` | 0.00090700 | yes | 4 | 5 |
| 6 | `equationCt` | 0.00063964 | yes | 4 | 5 |
| 7 | `farthestRetentionScore` | 0.00054975 | yes | 1 | 5 |
| 8 | `cognitiveProcessType_cp1Remember`, `cognitiveProcessType_cp2Understand`, `cognitiveProcessType_cp3Apply`, `cognitiveProcessType_cp4Analyze`, `cognitiveProcessType_cp5Evaluate` | 0.00036750 | — | 0 | 4 |
| 9 | `infoLoadEquations` | 0.00031501 | — | 3 | 5 |
| 10 | `infoLoadNonWords` | 0.00028578 | — | 0 | 4 |
| 11 | `molecularOrbitalTheory` | 0.00019012 | — | 0 | 5 |
| 12 | `bondingAndPotentialEnergy` | 0.00017292 | — | 0 | 4 |
| 13 | `resDemandJustifying` | 0.00014369 | — | 1 | 3 |
| 14 | `resDemandClassifying` | 0.00008075 | — | 0 | 5 |
| 15 | `solutionsAndMixtures` | 0.00007395 | — | 0 | 2 |
| 16 | `acidBaseEquilibria` | 0.00007282 | — | 0 | 2 |
| 17 | `solubilityRulesAndEquilibria` | 0.00006409 | — | 0 | 3 |
| 18 | `resDemandEquationSetupOnly` | 0.00005596 | — | 0 | 4 |
| 19 | `resDemandCounting` | 0.00005238 | — | 0 | 4 |
| 20 | `unitConversion` | 0.00005089 | — | 0 | 4 |
| 21 | `representationSymbolic` | 0.00004163 | — | 0 | 1 |
| 22 | `representationGraph` | 0.00002694 | — | 0 | 1 |
| 23 | `eqpPhysicalProperties` | 0.00002546 | — | 0 | 2 |
| 24 | `schrodingerAndParticleInABox` | 0.00001500 | — | 0 | 0 |
| 25 | `matterWavesAndUncertainty` | 0.00001280 | — | 0 | 2 |
| 26 | `infoLoadWords` | 0.00001027 | — | 1 | 4 |
| 27 | `interconnectedness_0`, `interconnectedness_1`, `interconnectedness_2` | 0.00000785 | — | 0 | 3 |
| 28 | `allNoneAboveTrue`, `allNoneAboveFalse` | 0.00000732 | — | 0 | 2 |
| 29 | `resDemandJudgingClaim` | 0.00000680 | — | 0 | 1 |
| 30 | `ktAFactual` | 0.00000550 | — | 0 | 2 |
| 31 | `ktCProcedural` | 0.00000237 | — | 0 | 0 |
| 32 | `leChateliersPrinciple` | 0.00000188 | — | 0 | 0 |
| 33 | `eqpComposition` | 0.00000158 | — | 0 | 0 |
| 34 | `eqpThermodynamics` | 0.00000116 | — | 0 | 0 |

</details>

<details>
<summary>Sparse Group LASSO · retained groups, standardized slopes and selection counts</summary>

| Group | Predictor | Direct SGL | Ridge refit | Folds / 5 |
| --- | --- | ---: | ---: | ---: |
| Chemistry content | `molecularOrbitalTheory` | -0.0014714 | -0.0096817 | 4 |
| Chemistry content | `matterWavesAndUncertainty` | -0.0013206 | -0.0099849 | 4 |
| Chemistry content | `solubilityRulesAndEquilibria` | -0.0012499 | -0.0115492 | 4 |
| Chemistry content | `heatAndWork` | -0.0012437 | -0.0092776 | 4 |
| Chemistry content | `hybridization` | -0.0011887 | -0.0099589 | 4 |
| Chemistry content | `schrodingerAndParticleInABox` | -0.0010127 | -0.0079208 | 4 |
| Chemistry content | `bondingAndPotentialEnergy` | -0.0009540 | -0.0070169 | 4 |
| Chemistry content | `solutionsAndMixtures` | -0.0009017 | -0.0092921 | 3 |
| Chemistry content | `redoxReactions` | 0.0008865 | 0.0040398 | 4 |
| Chemistry content | `massSpectra` | 0.0006166 | 0.0052703 | 3 |
| Chemistry content | `electrochemicalCells` | 0.0006094 | 0.0033593 | 3 |
| Chemistry content | `atomicOrbitals` | -0.0005343 | -0.0028587 | 2 |
| Chemistry content | `periodicTrends` | -0.0005329 | -0.0047119 | 2 |
| Chemistry content | `calorimetryAndPhaseChangeEnergy` | 0.0005010 | 0.0032775 | 2 |
| Chemistry content | `lewisStructures` | -0.0004633 | -0.0036056 | 2 |
| Chemistry content | `gasBehavior` | -0.0004570 | -0.0028056 | 2 |
| Chemistry content | `colligativeProperties` | -0.0004272 | -0.0024435 | 2 |
| Chemistry content | `leChateliersPrinciple` | 0.0004241 | 0.0065533 | 2 |
| Chemistry content | `titrations` | -0.0004217 | -0.0034313 | 2 |
| Chemistry content | `chemicalEquilibrium` | -0.0003674 | -0.0035286 | 3 |
| Chemistry content | `phaseEquilibria` | -0.0003570 | -0.0041514 | 2 |
| Chemistry content | `atomicStructureAndIsotopes` | -0.0003290 | -0.0044962 | 3 |
| Chemistry content | `intermolecularForces` | 0.0003274 | 0.0023143 | 3 |
| Chemistry content | `photoelectricEffectAndPES` | -0.0003096 | -0.0036180 | 2 |
| Chemistry content | `atomicSpectraAndBohrModel` | 0.0003018 | 0.0009379 | 2 |
| Chemistry content | `acidBaseEquilibria` | -0.0002090 | -0.0023642 | 2 |
| Chemistry content | `electronConfiguration` | 0.0002008 | 0.0015262 | 3 |
| Chemistry content | `molesAndComposition` | -0.0001652 | -0.0034363 | 2 |
| Chemistry content | `reactionMechanisms` | 0.0001555 | 0.0009368 | 2 |
| Chemistry content | `atomicModelsAndExperiments` | 0.0001455 | 0.0017498 | 2 |
| Chemistry content | `electrolysisAndFaradaysLaws` | 0.0001413 | 0.0012999 | 1 |
| Chemistry content | `activationEnergyAndCatalysis` | 0.0000918 | 0.0017293 | 1 |
| Chemistry content | `reactionTypesAndRepresentations` | -0.0000914 | -0.0019758 | 1 |
| Chemistry content | `gibbsFreeEnergy` | 0.0000835 | 0.0010467 | 1 |
| Chemistry content | `reactionEnthalpyAndHessLaw` | 0.0000730 | 0.0015964 | 1 |
| Chemistry content | `absorbanceAndUVVis` | 0.0000627 | -0.0006872 | 2 |
| Chemistry content | `reactionRatesAndRateLaws` | -0.0000488 | -0.0017246 | 1 |
| Chemistry content | `stoichiometry` | -0.0000445 | -0.0013157 | 1 |
| Chemistry content | `molecularGeometryAndPolarity` | 0.0000133 | 0.0009191 | 1 |
| Cognitive process | `cognitiveProcessType_cp4Analyze` | -0.0062775 | -0.0096859 | 5 |
| Cognitive process | `cognitiveProcessType_cp1Remember` | 0.0029004 | 0.0047094 | 4 |
| Cognitive process | `cognitiveProcessType_cp2Understand` | 0.0026091 | 0.0048699 | 4 |
| Cognitive process | `cognitiveProcessType_cp5Evaluate` | -0.0018351 | -0.0037902 | 4 |
| Cognitive process | `cognitiveProcessType_cp3Apply` | 0.0002338 | 0.0006243 | 2 |
| Computation | `numEquations` | -0.0269172 | -0.0171032 | 5 |
| Computation | `unitConversion` | -0.0127502 | -0.0103110 | 4 |
| Computation | `moleRatio` | -0.0033908 | -0.0027205 | 3 |
| Computation | `calculation` | -0.0012817 | -0.0038740 | 2 |
| EQP | `eqpPhysicalProperties` | 0.0061308 | 0.0097239 | 5 |
| EQP | `eqpInteraction` | -0.0060266 | -0.0082412 | 4 |
| EQP | `eqpThermodynamics` | -0.0037656 | -0.0060939 | 4 |
| EQP | `eqpStructure` | -0.0036144 | -0.0036672 | 3 |
| EQP | `eqpParticle` | -0.0031258 | -0.0051216 | 3 |
| EQP | `eqpComposition` | 0.0026578 | 0.0042897 | 3 |
| EQP | `eqpKinetics` | -0.0019573 | -0.0057531 | 4 |
| EQP | `eqpReactionProperties` | 0.0006488 | 0.0013516 | 2 |
| Exam structure | `scoredItemPosition` | -0.0041678 | -0.0061613 | 5 |
| Exam structure | `itemPosition` | -0.0039502 | -0.0055234 | 5 |
| Exam structure | `infoPosition` | -0.0035434 | -0.0058363 | 5 |
| Exam structure | `exam_type_Topic_Exam` | 0.0030980 | 0.0020709 | 4 |
| Exam structure | `exam_type_Individual_Exam` | -0.0022302 | -0.0040449 | 4 |
| Exam structure | `exam_type_Team_Exam` | -0.0013092 | 0.0017247 | 3 |
| Exam structure | `nQuestions` | -0.0005699 | -0.0018994 | 3 |
| Exam structure | `scoredNQuestions` | 0.0004043 | 0.0029160 | 2 |
| Information load | `infoLoadEquations` | -0.0167554 | -0.0156515 | 5 |
| Information load | `extraneousData` | -0.0130715 | -0.0123561 | 5 |
| Information load | `infoLoadNonWords` | -0.0109598 | -0.0098928 | 5 |
| Information load | `infoLoadWords` | -0.0079198 | -0.0055091 | 4 |
| Information load | `interconnectedness_0` | 0.0050448 | 0.0031312 | 4 |
| Information load | `interconnectedness_1` | -0.0029435 | -0.0022024 | 2 |
| Information load | `interconnectedness_2` | -0.0020152 | -0.0013659 | 3 |
| Knowledge type | `ktBConceptual` | -0.0000321 | -0.0057019 | 2 |
| Knowledge type | `ktAFactual` | 0.0000197 | 0.0046178 | 1 |
| Knowledge type | `ktCProcedural` | -0.0000094 | -0.0030459 | 1 |
| Phenomenon use | `phenomenonUse` | -0.0271349 | -0.0161308 | 5 |
| Representation | `representationTable` | 0.0022136 | 0.0072413 | 3 |
| Representation | `representationGraph` | -0.0021514 | -0.0071901 | 4 |
| Representation | `representationMacroscopic` | 0.0016653 | 0.0036496 | 3 |
| Representation | `crossRepresentation` | -0.0010849 | -0.0056426 | 3 |
| Representation | `representationSymbolic` | -0.0005593 | -0.0004448 | 1 |
| Representation | `representationParticulate` | 0.0004326 | 0.0025755 | 2 |
| Representation | `representationOtherDiagram` | -0.0003317 | -0.0000133 | 1 |
| Response demands | `resDemandCounting` | -0.0047510 | -0.0108090 | 4 |
| Response demands | `resDemandEquationSetupOnly` | -0.0040839 | -0.0102720 | 4 |
| Response demands | `resDemandClassifying` | 0.0031113 | 0.0099548 | 4 |
| Response demands | `resDemandNonContent` | 0.0024558 | 0.0051527 | 4 |
| Response demands | `resDemandInterpretingData` | 0.0023952 | 0.0046882 | 4 |
| Response demands | `resDemandJustifying` | -0.0022534 | -0.0098286 | 4 |
| Response demands | `resDemandDescribing` | -0.0022411 | -0.0054661 | 3 |
| Response demands | `resDemandNaming` | 0.0017967 | 0.0041366 | 2 |
| Response demands | `resDemandRanking` | 0.0012414 | 0.0037080 | 4 |
| Response demands | `resDemandJudgingClaim` | -0.0011007 | -0.0021436 | 2 |
| Response demands | `resDemandPredicting` | -0.0006541 | -0.0006142 | 2 |
| Response demands | `resDemandDrawingLabeling` | 0.0005541 | 0.0028965 | 2 |
| Response demands | `resDemandDefining` | 0.0004275 | 0.0024252 | 2 |
| Response demands | `resDemandWritingReaction` | -0.0003862 | -0.0038481 | 2 |
| Response demands | `resDemandFactRecall` | -0.0003689 | -0.0041243 | 1 |
| Response format | `responseFormat_selected` | 0.0290401 | 0.0203811 | 5 |
| Response format | `responseFormat_constructed` | -0.0183287 | -0.0135180 | 3 |
| Response format | `responseFormat_mixed` | -0.0060782 | -0.0052372 | 3 |
| Retention | `farthestRetentionScore` | -0.0072901 | -0.0096616 | 5 |
| Retention | `farthestRetentionLoad` | -0.0070943 | -0.0082260 | 5 |
| Retention | `farthestRetentionDistance` | -0.0032042 | -0.0039659 | 3 |
| Text length | `nWords` | -0.0198224 | -0.0155934 | 5 |
| Text length | `equationCt` | -0.0097935 | -0.0070479 | 4 |

</details>

**Reproduction.** Run the construct and permutation selection section of [model.ipynb](model.ipynb) from the model directory. It calls [feature_selection.py](feature_selection.py) and writes the following files.

- [Predictions by qid](results/predictions.csv), [paired metrics](results/metrics.csv) and [held-out family errors](results/families.csv)
- [Validation and refit settings](results/validation.csv), [fold errors and counts](results/folds.csv) and [predictor membership by run and fold](results/membership.csv)
- [Standardized regression slopes](results/coefficients.csv), [SGL tuning](results/sparse_tuning.csv), [SGL slopes by partition](results/sparse_coefficients.csv) and [all bundle importances, including zero and negative values](results/importance.csv)

## XGBoost across feature sets

**The 43 Suite LASSO columns gave XGBoost its best validation and test results.** Family validation selected depth 3, L2 penalty 10 and 287 rounds, with pooled RMSE 0.17982. On the 116 test questions this fit reached **R² 0.2346**, RMSE 0.1791 and MAE 0.1428. Compared with full gradient boosting, R² rose by 0.0054, RMSE fell by 0.0006 and MAE fell by 0.0016. The inputs required 42 original fields versus 113 for full GB.

**Tuning did not consistently improve held-out performance.** On all 132 columns the fixed XGBoost model scored R² 0.2279 and the tuned model scored 0.2020, both below full GB at 0.2292. Tuning improved test R² on only 3 of the 18 distinct final sets (Suite, RF10 and GB10), despite lowering validation error throughout. The same folds were used for tuning and reporting validation scores.

**Compact alternatives.** On the exact RF10 inputs the NN retained the advantage over tuned XGBoost (R² 0.1995 versus 0.1698). RF10 selected the 400-round search limit. The nine-column GB10 XGBoost fit used seven fields and reached R² 0.2081 versus 0.1847 for its matching NN. Its validation RMSE was higher than the RF10 NN’s (0.18378 versus 0.18007), so the compact models’ ranking depends on the evaluation split.

### Experimental design

The XGBoost section of [model.ipynb](model.ipynb) can run independently. It uses the same 556 training questions, five saved family folds and 116 test IDs. The 17 saved input sets come from [membership.csv](results/membership.csv). Intersection and Stability use the original final masks from [predictors.csv](data/predictors.csv). Their fold masks were reconstructed from the fitting families with the original LASSO selection seeds and saved [separately](results/xgboost/strict_membership.csv). No prior benchmark was refit. The earlier random-question and random-family LASSO splits used different test questions, so their masks could leak suite test outcomes.

Both XGBoost 3.2.0 variants used squared error, CPU histogram splits, seed 42, learning rate 0.03, minimum child weight 5 and full row and column sampling. Each fold fit mean imputation and scaling on its own training data. Predictors followed frozen CSV order. Duplicate inputs shared fits.

- **Fixed** used depth 2, L2 penalty 1 and 200 rounds to match the earlier GB depth, learning rate and tree count.
- **Tuned** evaluated depths 1, 2 and 3, L2 penalties 1 and 10, and rounds 1–400. Each feature set took the combination with the lowest pooled validation RMSE. Ties favored smaller depth, stronger regularization and fewer rounds. All settings were locked before checking the test ID digest and scoring the suite.

### XGBoost performance by input set

Suite denotes Suite LASSO. RF and GB label the original selectors, with the requested column limit after each name. The CV columns show pooled family validation RMSE. Test errors and the depth, L2 and rounds columns refer to the tuned model. The fixed and tuned R² columns both use the same held-out suite. GB60 and GB80 exhaust the positive ranking and share all inputs, so there are 18 distinct final sets.

| Inputs | Columns | Fields | Fixed CV | Tuned CV | Depth | L2 | Rounds | Test RMSE | Test MAE | Fixed R² | Tuned R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 132 | 113 | 0.18460 | 0.18201 | 3 | 10 | 171 | 0.1829 | 0.1462 | 0.2279 | 0.2020 |
| Suite | 43 | 42 | 0.18272 | 0.17982 | 3 | 10 | 287 | 0.1791 | 0.1428 | 0.2297 | 0.2346 |
| Intersection | 26 | 26 | 0.18632 | 0.18297 | 3 | 1 | 103 | 0.1863 | 0.1501 | 0.1980 | 0.1717 |
| Stability | 25 | 25 | 0.18468 | 0.18148 | 3 | 1 | 134 | 0.1850 | 0.1484 | 0.2013 | 0.1838 |
| SGL | 105 | 95 | 0.18426 | 0.18148 | 3 | 10 | 249 | 0.1835 | 0.1449 | 0.2239 | 0.1973 |
| RF10 | 10 | 8 | 0.18513 | 0.18259 | 1 | 10 | 400 | 0.1866 | 0.1526 | 0.1695 | 0.1698 |
| RF20 | 20 | 13 | 0.18639 | 0.18424 | 1 | 10 | 250 | 0.1866 | 0.1519 | 0.2004 | 0.1693 |
| RF30 | 29 | 20 | 0.18567 | 0.18321 | 3 | 1 | 110 | 0.1863 | 0.1508 | 0.1795 | 0.1720 |
| RF40 | 40 | 27 | 0.18457 | 0.18323 | 3 | 1 | 127 | 0.1890 | 0.1519 | 0.1730 | 0.1480 |
| RF43 | 43 | 30 | 0.18434 | 0.18250 | 3 | 1 | 122 | 0.1888 | 0.1525 | 0.1828 | 0.1495 |
| RF60 | 60 | 46 | 0.18637 | 0.18312 | 3 | 1 | 114 | 0.1873 | 0.1514 | 0.1888 | 0.1635 |
| RF80 | 70 | 56 | 0.18598 | 0.18404 | 3 | 1 | 163 | 0.1876 | 0.1510 | 0.1952 | 0.1609 |
| GB10 | 9 | 7 | 0.18714 | 0.18378 | 3 | 10 | 102 | 0.1822 | 0.1494 | 0.1770 | 0.2081 |
| GB20 | 20 | 14 | 0.18731 | 0.18376 | 1 | 10 | 279 | 0.1863 | 0.1518 | 0.1999 | 0.1722 |
| GB30 | 30 | 24 | 0.18544 | 0.18283 | 3 | 1 | 70 | 0.1864 | 0.1507 | 0.1957 | 0.1713 |
| GB40 | 40 | 31 | 0.18570 | 0.18308 | 3 | 1 | 70 | 0.1867 | 0.1510 | 0.2039 | 0.1683 |
| GB43 | 43 | 34 | 0.18563 | 0.18310 | 3 | 1 | 72 | 0.1864 | 0.1507 | 0.2039 | 0.1714 |
| GB60 | 44 | 35 | 0.18552 | 0.18286 | 3 | 1 | 72 | 0.1864 | 0.1507 | 0.2039 | 0.1714 |
| GB80 | 44 | 35 | 0.18552 | 0.18286 | 3 | 1 | 72 | 0.1864 | 0.1507 | 0.2039 | 0.1714 |

**Sensitivity to the held-out families.** Suite XGBoost reduced squared error relative to full GB in 8 of 15 families. The reduction in 2025 Topic 2 family 2 alone (0.0618 summed squared error) exceeded the overall reduction (0.0262). Omitting that family reverses the RMSE advantage. This suite was already examined, so the result warrants confirmation on new families.

[Validation choices](results/xgboost/validation.csv) · [Fold errors](results/xgboost/folds.csv) · [Test metrics and differences from full GB](results/xgboost/metrics.csv) · [Predictions by qid](results/xgboost/predictions.csv) · [Errors by family](results/xgboost/families.csv)

## Further Evaluation of Select Models

### 999 paired suite draws · 2026-12-16

**Suite NN led on average.** Across the same 999 test suites it had the highest mean R² (0.2683), the lowest mean RMSE (0.1739) and MAE (0.1400), and 461 first-place finishes. Suite XGB led on the original split and ranked second by mean R² (0.2565). The reversal illustrates why a single suite can give a different ranking.

**The feature lists and tuning choices were frozen.** Only the preprocessing and model parameters were fitted anew. These comparisons measure sensitivity to family composition within this question bank. They can overstate performance on unseen exams because many test questions previously informed feature selection or tuning.

**How to interpret the spread.** The intervals below are the 2.5th and 97.5th percentiles of the 999 test R² values. They describe how scores change when different families are held out. The same 95 families recur across draws, so these are not independent exams or confidence intervals for future performance.

![Test R² distributions and pairwise win rates for all six models](results/repeated_suites/distributions.png)

| Model | Mean R² | SD | Median | 2.5% | 97.5% | R² < 0 | First of six | Original R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Suite NN | 0.2683 | 0.1002 | 0.2727 | 0.0659 | 0.4510 | 5 | 461 | 0.1957 |
| Suite XGB | 0.2565 | 0.0925 | 0.2640 | 0.0601 | 0.4175 | 6 | 206 | 0.2346 |
| GB43 GB | 0.2470 | 0.0844 | 0.2535 | 0.0469 | 0.3913 | 10 | 108 | 0.2025 |
| GB10 XGB | 0.2374 | 0.0797 | 0.2449 | 0.0541 | 0.3798 | 8 | 72 | 0.2081 |
| RF10 NN | 0.2303 | 0.1072 | 0.2389 | 0.0013 | 0.4200 | 25 | 140 | 0.1995 |
| All GB | 0.2222 | 0.0816 | 0.2261 | 0.0567 | 0.3693 | 13 | 12 | 0.2292 |

The prefix names the input set. Suite uses Suite LASSO, GB10 and GB43 use gradient boosting rankings, and RF10 uses the random forest ranking. The suffix names the fitted model. Each draw contributes one score per model. Negative R² means greater squared error than predicting that test set’s mean. The original seed-42 result is shown separately and is excluded from the distributions.

### Paired performance

**Holding inputs fixed.** On the same 43 Suite LASSO columns, Suite NN beat Suite XGB on 590 of 999 suites (59.1%). The average R² advantage was 0.0117, with the middle 95% of differences spanning −0.1253 to +0.1428. Suite NN is the first candidate to validate for accuracy, but the two models frequently traded places.

**Holding the model fixed.** With the same gradient boosting settings, GB43 GB outscored All GB in 800 draws (80.1%) and improved mean R² by 0.0247. All GB finished first in only 12 draws. The selected inputs had already been screened on the original training set, so the comparison does not isolate the benefit of running feature selection on new data.

| Model | Columns | Fields | Mean RMSE | Mean MAE | Mean rank | First place |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Suite NN | 43 | 42 | 0.1739 | 0.1400 | 2.58 | 46.1% |
| Suite XGB | 43 | 42 | 0.1754 | 0.1414 | 2.77 | 20.6% |
| GB43 GB | 43 | 34 | 0.1766 | 0.1426 | 3.20 | 10.8% |
| GB10 XGB | 9 | 7 | 0.1778 | 0.1434 | 3.83 | 7.2% |
| RF10 NN | 10 | 8 | 0.1783 | 0.1443 | 3.95 | 14.0% |
| All GB | 132 | 113 | 0.1796 | 0.1450 | 4.67 | 1.2% |

RMSE and MAE use the normalized score scale. First place means highest R² on that draw. All six models use identical questions on every draw, so ranking by lowest RMSE gives the same order.

**Lower coding burden.** GB10 XGB used seven original fields and had the smallest R² SD (0.0797). Its mean RMSE was 0.0039 above Suite NN, about 0.39 percentage points of normalized score, while requiring 35 fewer fields. GB10 XGB beat RF10 NN in 522 draws (52.3%). RF10 NN finished first more often (140 versus 72) but had the largest R² SD (0.1072) and more negative scores (25 versus 8). For a compact model, GB10 XGB offers the more consistent performance across these suites.

<details>
<summary>All 15 paired R² comparisons</summary>

For each shared suite, ΔR² is A minus B. A win means a strictly higher R² for A.

| Model A | Model B | Mean ΔR² | Median ΔR² | 2.5% | 97.5% | A wins | A win rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Suite NN | Suite XGB | +0.0117 | +0.0148 | -0.1253 | +0.1428 | 590 | 59.1% |
| Suite NN | GB43 GB | +0.0213 | +0.0258 | -0.1367 | +0.1400 | 649 | 65.0% |
| Suite NN | GB10 XGB | +0.0309 | +0.0379 | -0.1329 | +0.1560 | 690 | 69.1% |
| Suite NN | RF10 NN | +0.0380 | +0.0403 | -0.1224 | +0.1850 | 710 | 71.1% |
| Suite NN | All GB | +0.0460 | +0.0497 | -0.0907 | +0.1609 | 776 | 77.7% |
| Suite XGB | GB43 GB | +0.0096 | +0.0125 | -0.0766 | +0.0813 | 613 | 61.4% |
| Suite XGB | GB10 XGB | +0.0192 | +0.0208 | -0.0719 | +0.0939 | 677 | 67.8% |
| Suite XGB | RF10 NN | +0.0263 | +0.0270 | -0.0996 | +0.1536 | 669 | 67.0% |
| Suite XGB | All GB | +0.0343 | +0.0367 | -0.0301 | +0.0948 | 860 | 86.1% |
| GB43 GB | GB10 XGB | +0.0096 | +0.0123 | -0.0580 | +0.0649 | 654 | 65.5% |
| GB43 GB | RF10 NN | +0.0167 | +0.0155 | -0.1037 | +0.1326 | 606 | 60.7% |
| GB43 GB | All GB | +0.0247 | +0.0229 | -0.0343 | +0.0894 | 800 | 80.1% |
| GB10 XGB | RF10 NN | +0.0071 | +0.0035 | -0.0887 | +0.1216 | 522 | 52.3% |
| GB10 XGB | All GB | +0.0151 | +0.0124 | -0.0514 | +0.0889 | 671 | 67.2% |
| RF10 NN | All GB | +0.0080 | +0.0089 | -0.1115 | +0.1246 | 559 | 56.0% |

</details>

### Sampling and frozen settings

**Sampling came first.** Reassembled all 672 scored questions in the saved row order. For each NumPy seed from 43 through 1041, drew one family uniformly from each of Individual, Team and Topics 1–3 in each year from 2024 through 2026. Wrote all 999 family assignments and expanded test IDs before fitting, then read them back and verified complete families, one per year and exam, and no training overlap. All draws were distinct. Each held out 15 families and trained on 80. Test sizes ranged from 85 to 130 questions (median 106), giving 105,634 held-out question appearances. The 95 individual families appeared in 120 to 192 test sets each.

**Fixed choices.** Used the final feature lists in [membership.csv](results/membership.csv) and the previous [XGBoost](results/xgboost/validation.csv) and [NN](results/validation.csv) settings. The model seed stayed at 42. Each draw fitted a fresh mean imputer and standard scaler on the training complement, then fitted all six models from scratch. The repeated fits did not rerun feature selection, tune hyperparameters or use early stopping. All questions have equal weight within a draw. R² uses that draw’s test mean and total sum of squares.

| Model | Frozen specification |
| --- | --- |
| Suite XGB | Suite LASSO inputs. Depth 3, L2 penalty 10, 287 rounds. |
| GB10 XGB | GB ranking at limit 10. Depth 3, L2 penalty 10, 102 rounds. |
| All GB | All inputs. 200 depth-2 trees with a minimum of 5 questions per leaf. |
| GB43 GB | GB ranking at limit 43. Same settings as All GB. |
| RF10 NN | RF ranking at limit 10. 32→16 tanh, dropout 0.1, sigmoid output, 18 epochs. |
| Suite NN | Suite LASSO inputs in original absolute-slope order. Same NN design, 28 epochs. |

All four boosted models used squared error and learning rate 0.03. XGBoost used CPU histogram splits, minimum child weight 5 and full row and column sampling. The networks used full-batch AdamW with learning rate 0.003 and weight decay 0.01. A separate refit on the original seed 42 reproduced all six saved prediction vectors within 3 × 10⁻⁸ per question.

**Scope.** This evaluates fixed feature and model choices on the same question bank. On average, 82.95% of a draw’s test questions were in the original training data used for selection and tuning. That prior use can favor the selected models, even though no family crossed the train/test boundary during refitting. Estimating the full selection procedure’s performance on unseen data would require selection and tuning inside each training split or evaluation on a new exam.

**Reproduction.** The [notebook](model.ipynb) reads the saved predictions by default. Set `REBUILD = True` in the repeated-suite section to regenerate the manifests and rerun the six models with [repeated_suites.py](repeated_suites.py).

- [Family selections](results/repeated_suites/test_families.csv), [test question IDs by seed (gzip CSV)](results/repeated_suites/test_ids.csv.gz), [question-level predictions (Parquet)](results/repeated_suites/predictions.parquet)
- [R² matrix](results/repeated_suites/r2.csv), [all 5,994 fit metrics](results/repeated_suites/metrics.csv), [distribution summaries](results/repeated_suites/summary.csv), [paired differences and wins](results/repeated_suites/paired.csv), [distribution chart](results/repeated_suites/distributions.png)

## Complete-year holdouts

**Suite NN had the highest mean annual R² (0.2531) and the lowest pooled RMSE (0.1762).** It led in 2024 and 2026, with annual R² ranging from 0.2445 to 0.2620. Suite XGB led in 2025 at 0.3070 but fell to 0.1587 in 2026. The two models used the same 43 Suite LASSO columns.

### Held-out performance

Each year column reports R² against that year’s own test mean. Mean R² gives each of the three years equal weight. Pooled R² compares all 672 held-out predictions with the overall mean, so it also reflects differences between years. Pooled RMSE and MAE weight each question equally. Bold marks the best value in each column.

| Model | 2024 R² | 2025 R² | 2026 R² | Mean R² | Pooled R² | Pooled RMSE | Pooled MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Suite NN | **0.2620** | 0.2445 | **0.2527** | **0.2531** | **0.2732** | **0.1762** | **0.1427** |
| RF10 NN | 0.2256 | 0.2636 | 0.2297 | 0.2396 | 0.2563 | 0.1782 | 0.1436 |
| GB43 GB | 0.2580 | 0.2714 | 0.1856 | 0.2383 | 0.2545 | 0.1784 | 0.1441 |
| Suite XGB | 0.2026 | **0.3070** | 0.1587 | 0.2228 | 0.2334 | 0.1809 | 0.1460 |
| GB10 XGB | 0.2601 | 0.2403 | 0.1536 | 0.2180 | 0.2362 | 0.1806 | 0.1452 |
| All GB | 0.2162 | 0.2957 | 0.1221 | 0.2113 | 0.2226 | 0.1822 | 0.1471 |

**The 2026 holdout is the closest to predicting a future competition.** Only this split trained exclusively on earlier years. The observed mean normalized score fell to 0.4031, and all six models overpredicted it. Suite NN had the highest R² (0.2527) and lowest RMSE (0.1949) that year. RF10 NN had the smallest average signed error (+0.0015), compared with +0.0220 for Suite NN and +0.0522 for All GB.

**For a smaller coding workload, RF10 NN ranked second by mean annual R².** It needed 8 original fields versus 42 for Suite NN, with a pooled RMSE increase of 0.0020, about 0.20 percentage points of normalized score. GB10 XGB had a higher mean R² than RF10 NN in the [999 random suites](#further-evaluation-of-select-models). RF10 NN performed better on the 2025 and 2026 complete-year tests. The random suites retained training examples from every year and the year holdouts used fewer training questions, so the two designs answer different questions.

### Year splits and interpretation

| Held out | Training years | Train questions | Test questions | Test families | Test mean |
|---|---|---:|---:|---:|---:|
| 2024 | 2025 and 2026 | 415 | 257 | 34 | 0.4821 |
| 2025 | 2024 and 2026 | 458 | 214 | 31 | 0.4618 |
| 2026 | 2024 and 2025 | 471 | 201 | 30 | 0.4031 |

For each split, held out all five exams and refit the imputer, scaler and six models on the other two years. Used the [same frozen feature lists, hyperparameters and model seed](#sampling-and-frozen-settings) as in the repeated suites. Each scored question received one test prediction per model. No family appeared in both the training and test data for a fit.

**Limitation.** The original feature selection and tuning used questions from all three years, including 2026. These tests measure how the six fixed specifications transfer across years. An estimate for a genuinely unseen competition would require repeating selection and tuning within each training fold or evaluating on a new year. Three holdouts offer limited evidence about year-to-year stability.

Run the complete-year holdouts section of [model.ipynb](model.ipynb) independently to reproduce the 18 fits. [Split counts](results/year_holdouts/folds.csv) · [Annual scores and signed errors](results/year_holdouts/metrics.csv) · [Model summaries](results/year_holdouts/summary.csv) · [Question-level predictions](results/year_holdouts/predictions.csv)

## Three score categories

**Suite NN led RF10 NN on all five averages in both experiments.** Its accuracy advantage was 3.63 percentage points across random suites and 2.20 points across years. Both models favored medium. On random suites, 51.0% of observed scores were medium on average, compared with 74.8% of Suite NN predictions and 77.2% of RF10 NN predictions.

| Test sets | Model | Accuracy | Macro precision | Macro recall | Macro F1 | Ordinal ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| 999 random suites | Suite NN | **56.69%** | **0.5795** | **0.4738** | **0.4775** | **0.7647** |
| 999 random suites | RF10 NN | 53.06% | 0.5402 | 0.4336 | 0.4310 | 0.7409 |
| 3 complete years | Suite NN | **55.23%** | **0.5589** | **0.4743** | **0.4704** | **0.7563** |
| 3 complete years | RF10 NN | 53.02% | 0.5112 | 0.4148 | 0.4012 | 0.7341 |

**Labels.** The score is the average fraction of available points earned. Applied the same cutoffs to each observed `normalized_average_score` and each unrounded prediction. **Hard** = [0, 0.30], **medium** = (0.30, 0.60], **easy** = (0.60, 1].

**Procedure.** Used the saved [random-suite predictions](results/repeated_suites/predictions.parquet) and [complete-year predictions](results/year_holdouts/predictions.csv) from the two networks fitted with [frozen settings](#sampling-and-frozen-settings). Both models shared every test set. Scored each of the 999 suites separately (seeds 43–1041, 105,634 question appearances) and each year separately (2024–2026, 672 questions). Averaged metrics with equal weight per suite or per year. Seed 42 was excluded as a test draw.

- **Accuracy** is the fraction of questions assigned the correct category. Calculated precision, recall and F1 for each category, then averaged each metric equally over the three categories. RF10 NN predicted no easy questions on four suites. Easy precision and F1 counted as zero on those draws.
- **Ordinal ROC-AUC** averages two equally weighted ROC-AUCs within each test set. Used the continuous predicted score to rank questions by whether the observed score exceeded 0.30 and whether it exceeded 0.60. This respects the order of the categories and gives half credit for tied predictions.

<details>
<summary>Results by held-out year</summary>

| Year | Model | Accuracy | Macro precision | Macro recall | Macro F1 | Ordinal ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| 2024 | Suite NN | 54.86% | 0.5417 | 0.4759 | 0.4878 | 0.7561 |
| 2024 | RF10 NN | 53.31% | 0.4978 | 0.4378 | 0.4389 | 0.7265 |
| 2025 | Suite NN | 63.55% | 0.5850 | 0.5578 | 0.5691 | 0.7586 |
| 2025 | RF10 NN | 57.01% | 0.4891 | 0.4189 | 0.4282 | 0.7293 |
| 2026 | Suite NN | 47.26% | 0.5500 | 0.3891 | 0.3542 | 0.7543 |
| 2026 | RF10 NN | 48.76% | 0.5466 | 0.3876 | 0.3363 | 0.7464 |

RF10 NN led on accuracy in 2026. Suite NN had higher macro F1 in every year. In 2026, only 89 of 201 questions were medium, yet Suite NN assigned 172 questions to medium and RF10 NN assigned 174.

</details>

[Scoring code](score_categories.py) · [Averages and both cutoff AUCs](results/score_categories/summary.csv) · [Suite metrics](results/score_categories/suites_metrics.csv) · [Year metrics](results/score_categories/years_metrics.csv) · [Suite labels by question](results/score_categories/suites_labels.csv.gz) · [Year labels by question](results/score_categories/years_labels.csv)

### Using Suite NN to review draft questions

**Use the predicted scores to decide which drafts deserve a second look.** Across complete years, Suite NN averaged 55.23% accuracy. Calling every question medium would have achieved 50.99%. An average ROC-AUC of 0.7563 suggests the scores are more useful for comparing relative difficulty than for assigning an exact category.

**A medium prediction leaves substantial uncertainty.** Across the [672 held-out questions](results/score_categories/years_labels.csv), Suite NN called 485 medium. Of those, 114 were hard, 268 were medium and 103 were easy. It correctly identified only 41 of 160 hard questions. Relying on the labels to balance an exam could leave students with more difficult questions than the committee intended.

1. **Record the intended difficulty first.** Sort drafts by predicted fraction of points earned. Review the largest disagreements, especially intended warm-ups that score near the bottom. Treat scores of 0.29 and 0.31 as similar even though they fall on opposite sides of a cutoff.
2. **Check what makes the question demanding.** Have another writer solve it. Look for [unneeded numbers, dense wording or information buried in earlier parts](shap_report.md). Keep the chemistry challenge the question is meant to test. A higher prediction after an edit does not establish that students will find it easier.
3. **Check the final mix independently.** Ask reviewers or pilot solvers to assess a sample from across the score range, including questions labeled medium. Compare their judgments and the model’s predictions with actual scores after the next competition.

## Final neural networks

**Release 1 · 2026-12-16.** Suite NN is the 43-input model with the highest mean R² in the repeated suites and complete-year holdouts. RF10 NN is the compact model, requiring eight source fields. Both estimate the mean fraction of available points earned. The [manifest](final_models/manifest.json) records the exact feature order, architecture, training settings, training-ID hashes, library versions and SHA-256 checksum of each checkpoint.

| Model | Source fields | Encoded inputs | Epochs | Analysis checkpoint | Deployment checkpoint |
|---|---:|---:|---:|---|---|
| Suite NN | 42 | 43 | 28 | [556 questions](final_models/analysis/suite_nn.pt) | [672 questions](final_models/deployment/suite_nn.pt) |
| RF10 NN | 8 | 10 | 18 | [556 questions](final_models/analysis/rf10_nn.pt) | [672 questions](final_models/deployment/rf10_nn.pt) |

The [refit script](freeze_nn.py) retained the original selected columns and durations, including Suite NN’s absolute LASSO coefficient order. Each fit learned its own mean imputation and standardization on its fitting rows. The two hidden layers have 32 and 16 tanh units with 0.1 dropout, followed by a sigmoid output. Training used seed 42, full-batch MSE and AdamW with learning rate 0.003 and weight decay 0.01. The checkpoints include fitted preprocessing statistics and network weights. The loader verifies each checksum, disables gradients and runs in evaluation mode.

### Analysis and deployment scores

The analysis fits used the original seed-42 draw of one whole question family per year and exam. All 116 held-out IDs matched the original suite. The 556 training questions and 116 test questions shared no family. Both analysis models reproduced their original test predictions within 10⁻⁷ per question.

| Model | Analysis train R² | Analysis test R² | Test RMSE | Test MAE | Deployment in-sample R² |
|---|---:|---:|---:|---:|---:|
| Suite NN | 0.4536 | 0.1957 | 0.1836 | 0.1449 | 0.4180 |
| RF10 NN | 0.2910 | 0.1995 | 0.1832 | 0.1523 | 0.2735 |

The deployment models were trained independently from scratch on all 672 scored questions, including the 116 analysis test questions. Their in-sample scores describe fit to those rows. Use the analysis checkpoints for held-out error analysis. The previously excluded question without a pooled target remains outside both training datasets.

[All fit metrics](results/final_nn/metrics.csv) · [Predictions and split labels by qid](results/final_nn/predictions.csv) · [Notebook loading and verification](model.ipynb)

### Scoring new questions

Run the [CSV scorer](final_models/predict.py) from the project root using Git Bash. The default role is `deployment`. Choose a new output filename for each run.

```bash
uv run --frozen python model/final_models/predict.py questions.csv suite_scores.csv --model suite_nn
uv run --frozen python model/final_models/predict.py questions.csv rf10_scores.csv --model rf10_nn
```

Supply one row per question, using the [organized feature format](../features/features_organized/features.csv) or the corresponding unscaled encoded columns in [train.csv](data/train.csv). No target is required. Include `qid` to carry IDs into the output. For Suite NN, provide `exam_type` or a standard ID such as `2026-Topic_1-5a` when supplying organized fields. The scorer derives the required category indicators, orders columns, applies the saved preprocessing and returns `predicted_normalized_average_score`.

RF10 NN needs only `responseFormat` (constructed, mixed or selected), `nWords`, `equationCt`, `infoLoadEquations`, `farthestRetentionLoad`, `farthestRetentionScore`, `numEquations` and `phenomenonUse`. For Suite NN, see the full ordered list in the manifest. Missing required columns raise an error. Missing numeric entries use the saved training means.

For the original holdout, add `--role analysis`. For Python use, import `load_model` from `model.final_models.predict` at the project root and call `load_model("suite_nn").predict(frame)`. Keep the [final_models directory](final_models/) together. The release script refuses to overwrite existing checkpoints or results.
