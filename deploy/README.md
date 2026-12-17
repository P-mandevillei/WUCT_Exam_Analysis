# WUCT question difficulty

Run these commands from the repository root. Starting in `deploy` loads the app's theme. uv locates the parent project's lockfile.

```powershell
cd deploy
uv run --locked streamlit run app.py
```

Open the local URL printed by Streamlit. The study and worked examples run offline after installation. Keep this folder alongside `data`, `features`, `model` and `prompts`. The app reads the original assets in place.

## Reviewing an exam

1. Choose Suite NN for 42 source fields or RF10 NN for eight. Use **Worked example** to explore the 2024 Individual Exam with its recorded features.
2. Choose **Your exam** and connect a direct API key for OpenAI, Claude, Gemini, DeepSeek, Meta or Z.ai. You can edit the suggested model ID. Choose a model with enough output capacity for the full exam. Checking access uses a model lookup except on Z.ai, where a small test prompt with an eight-token output limit may incur a charge.
3. Upload one complete WUCT-style PDF of up to 14 MB. Select the exam type. A year is optional and defaults to the question ID prefix `draft`. **Extract questions** sends the PDF directly to OpenAI, Claude, Gemini or Meta ([Muse Ember](https://dev.meta.ai/docs/muse-ember)). For [DeepSeek Flash](https://api-docs.deepseek.com/guides/vision/) and [Z.ai GLM](https://docs.z.ai/guides/vlm/glm-5.3-flash), the app renders pages locally in memory and sends ordered color images to the selected provider. Use a vision model for these two providers. The app expects numbered problems with at most two levels of subparts. A very long exam can exceed provider limits.
4. Review the stems, keys, rubric and point totals. Save corrections before scoring. Supply any missing points. When the PDF lacks solutions, the provider estimates solution-dependent fields from the task. Those estimates have less evidence than the original study annotations.
5. **Score features and predict** sends relevant text and scoring instructions to the provider. Switching model pages reuses the reviewed transcription and shared fields. After Suite NN, RF10 NN needs no further API calls. After RF10 NN, only Suite-specific annotations are requested. Successful batches are retained in session if a later batch fails. Question selection, sorting and CSV downloads run locally.
6. **Clear exam** removes that exam and its results from the active session. **Disconnect** removes the API client. No exam or credential is written to an app database or shared Streamlit cache. Provider retention and charges depend on the account. Use a trusted server and upload only materials you have permission to share.

## Reusing CSVs and saving a report

Choose **Import CSV** on either model page. The worked example provides sample files under **Save results**. The app accepts UTF-8 CSVs and matches rows by `qid`, regardless of order.

- **Questions CSV** skips PDF transcription. Include shared passages and scored parts for one exam, with `qid`, `stem` and `total_point`. Use IDs such as `draft-Team_Exam-1`, `draft-Team_Exam-1a` and `draft-Team_Exam-1a(i)`. Solutions and rubrics use `key_complete` and `key_breakdown`. Feature scoring still requires a provider unless you also supply features.
- **Features CSV** skips all provider calls. Include a unique `qid` and the organized model fields shown under **CSV format**. A Suite NN file also works with RF10 NN. The app recomputes scores and labels from the features and current cutoffs. New exports include the question text and available points. For legacy files without points, the app shows the unweighted mean of question scores.
- **Both CSVs** restore shared passages, solutions and point values alongside the features. The feature IDs must match exactly the scored parts of the questions file.

Choose **Download HTML report** under **Save results** to save the current model, question order, difficulty boundaries, selected question and explanations for all scored parts. Open the file in a browser with JavaScript enabled. Plotly is bundled for offline viewing. The report contains available question text and shared passages. It excludes solution fields, grading rubrics and API credentials. Check the question text before sharing.

## Difficulty boundaries

The two slider handles set the maximum hard and medium scores. The defaults are 30% and 60%. The chosen boundaries follow you between pages and appear as fractions in the features CSV. Moving either handle changes the predicted labels without making new API calls. The published study metrics always use their original boundaries.

To find questions where students earned at most 30%, the study page compares review lists against the 672 complete-year holdout predictions. The suggested screening thresholds maximize sensitivity minus false-positive rate on those pooled predictions, rounded to the nearest percentage point. They are exploratory and still need independent validation.

## Reproduction

The study page reads the result tables behind `model/model.md` and the interpretations in `model/shap_report.md`. The prediction pages use the checksum-verified deployment networks in `model/final_models`. Question categories use unrounded predictions. The exam summary weights predictions by each scored part's points. Shared passages contribute context only.

The app combines relevant sections of the original prompts with dictionary definitions and requests compact JSON. Its tokenizer follows the executed notebook, including punctuation and choices embedded in the stem. This differs from the dictionary's wording about excluding choices. The blank English spaCy tokenizer reproduced the historical token counts without the separate language model. Grouped SHAP uses the project's paired permutations and 556 reference questions. The study's global importance results summarize separate held-out refits.

Run the offline checks from the repository root.

```powershell
uv run --locked python -m unittest discover -s deploy -v
```

Tests replay saved annotations across all exams, compare frozen predictions and SHAP contributions to the saved results, check provider request formats with mock responses and exercise Streamlit navigation and uploads. They do not test provider availability or the accuracy of new AI transcriptions.
