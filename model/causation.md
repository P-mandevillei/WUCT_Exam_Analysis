# WUCT causal analysis plan

**Question.** Would removing unnecessary numerical information improve students’ scores while preserving the chemical reasoning required for full credit?

Start with `extraneousData`. It ranked among Suite NN’s five most important fields in 49 of 50 [SHAP refits](results/shap_audit/README.md) and varied within 50 of 95 question families. SHAP identifies which features influence predictions. It cannot establish how students would respond to an edit.

## 1. Define the edit and outcome

Use the [data dictionary](../features/DataDictionary.csv) and reference solutions to identify numbers unused in every full-credit solution. Remove only those numbers and any wording needed to keep the question grammatical. Preserve the task, answer and rubric. Review shared stems for effects on other subquestions.

Estimate the average change in `normalized_average_score` in percentage points, edited minus original. Draw a causal diagram before choosing controls. Account for intended difficulty and reasoning demands. Allow word count to change, since reduced reading load could explain part of the total effect.

## 2. Compare historical questions

- **Within families.** Compare subquestions with and without extraneous data using family fixed effects. Report the adjusted score difference and a 95% confidence interval with uncertainty clustered by family.
- **Matching.** Match within family on response format, cognitive process and required equation count. The initial overlap check found 100 questions in 30 families. Check balance and report exclusions.
- **Robustness.** Repeat by exam type, omit one year at a time and check whether individual families drive the result. Assess how strong unmeasured confounding would need to be to explain the association.

## 3. Test edits with the frozen models

Have independent chemistry reviewers verify that each revised question preserves the intended reasoning. Recompute all affected features and compare original and edited predictions from [Suite NN and RF10 NN](model.md#final-neural-networks). RF10 NN lacks an explicit `extraneousData` input, so its prediction can change only through other affected features.

Report model-predicted changes separately from historical associations. Agreement supports prioritizing an edit for testing.

## 4. Optional validation outside competition

Randomly assign volunteers to original or edited versions of retired practice questions. Each participant sees only one version of each item. Compare normalized scores as the primary outcome and completion time and omissions as secondary outcomes. Limit causal conclusions to the practice population and conditions tested.

**Next priorities.** Apply the same framework to shorter wording and repeating distant information near the question. Treat changes to phenomenon use, response format or equation requirements cautiously because they may alter the skill being assessed.
