# What makes a WUCT question harder?

Both models point to the same pattern. Questions tend to be harder when students must explain an observation, work through a longer question or use several chemical relationships. Choosing an answer tends to be easier than supplying one.

**How to read the tables.** Mean absolute SHAP measures how much a feature shifts the predicted score on average, up or down, in percentage points. The rankings average [999 test sets](results/test_shap/summary.csv). The last column describes the [116 questions in the seed-42 plots](results/test_shap/beeswarm.png). Easier means a higher predicted share of the available points.

## Suite NN · Top 10 features

| Rank | Feature | Mean absolute SHAP | What it measures | What the seed-42 questions suggest |
|---:|---|---:|---|---|
| 1 | [Unneeded numbers](../features/DataDictionary.csv#L37 "extraneousData") | 2.621 | Whether the question gives a number that no full-credit solution needs. | A question with unnecessary numbers tends to be harder. |
| 2 | [Explaining observations](../features/DataDictionary.csv#L71 "phenomenonUse") | 2.597 | Whether students must use chemistry to explain what happens or justify a prediction. | A question that asks students to explain an observation or justify a prediction tends to be harder. |
| 3 | [Question length](../features/DataDictionary.csv#L7 "nWords") | 2.596 | Words in the question, excluding answer choices, labels and equations. | A question with more words tends to be harder. |
| 4 | [Position in the exam](../features/DataDictionary.csv#L6 "scoredItemPosition") | 2.113 | A scored part’s place in the exam divided by the total number of scored parts. | A question that appears later in the exam tends to be harder. |
| 5 | [Chemical relationships](../features/DataDictionary.csv#L33 "numEquations") | 1.861 | How many different chemical relationships a full solution requires. Repeated uses count once. | A question that requires more chemical relationships tends to be harder. |
| 6 | [Points since earlier information](../features/DataDictionary.csv#L32 "farthestRetentionScore") | 1.674 | Total points from the first part with needed information up to, but excluding, the current part. | A question that asks students to look back across more points’ worth of work tends to be harder. |
| 7 | [Answer format](../features/DataDictionary.csv#L10-L12 "responseFormat") | 1.600 | Whether students can answer entirely by choosing from options. | A question that requires students to supply at least part of the answer themselves tends to be harder. |
| 8 | [Setting up a calculation](../features/DataDictionary.csv#L63 "resDemandEquationSetupOnly") | 1.208 | Whether students earn credit for writing or choosing an equation without calculating the result. | A question that asks students to set up a calculation without solving it tends to be harder. |
| 9 | [Unit conversion](../features/DataDictionary.csv#L35 "unitConversion") | 1.092 | Whether students must convert units, such as milliliters to liters or grams to moles. | A question that requires a unit conversion tends to be harder. |
| 10 | [Individual exam](final_models/manifest.json#L51 "exam_type") | 0.910 | Whether the question comes from the Individual exam. The model groups Team and Topic exams together. | A question on the Individual exam tends to be harder. |

## RF10 NN · All 8 features

| Rank | Feature | Mean absolute SHAP | What it measures | What the seed-42 questions suggest |
|---:|---|---:|---|---|
| 1 | [Explaining observations](../features/DataDictionary.csv#L71 "phenomenonUse") | 4.042 | Whether students must use chemistry to explain what happens or justify a prediction. | A question that asks students to explain an observation or justify a prediction tends to be harder. |
| 2 | [Answer format](../features/DataDictionary.csv#L10-L12 "responseFormat") | 3.794 | Whether students choose an answer, supply their own or do both. | A question without answer choices tends to be harder. |
| 3 | [Chemical relationships](../features/DataDictionary.csv#L33 "numEquations") | 3.173 | How many different chemical relationships a full solution requires. Repeated uses count once. | A question that requires more chemical relationships tends to be harder. |
| 4 | [Question length](../features/DataDictionary.csv#L7 "nWords") | 2.742 | Words in the question, excluding answer choices, labels and equations. | A question with more words tends to be harder. |
| 5 | [Text since earlier information](../features/DataDictionary.csv#L31 "farthestRetentionLoad") | 2.226 | Characters of text from the earliest material students need through the end of the previous part, excluding images. | A question that requires students to look back through more text tends to be harder. |
| 6 | [Points since earlier information](../features/DataDictionary.csv#L32 "farthestRetentionScore") | 2.141 | Total points from the first part with needed information up to, but excluding, the current part. | A question that asks students to look back across more points’ worth of work tends to be harder. |
| 7 | [Equation length in the question](../features/DataDictionary.csv#L9 "equationCt") | 1.325 | Total number of characters in the equations printed in the question. | A question with more equation text tends to be harder. |
| 8 | [Equation length in earlier material](../features/DataDictionary.csv#L29 "infoLoadEquations") | 1.030 | Total number of characters in equations in earlier passages or questions that supply needed information. | A question that draws on earlier material with more equation text tends to be harder. |

## Relative influence

![Two bar charts on the same scale. Unneeded numbers, explaining observations and question length are nearly tied for Suite NN. Explaining observations and answer format lead for RF10 NN.](results/test_shap/committee_bars.png)

