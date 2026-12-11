# Question score averages

Regenerate from the repository root with:

```powershell
py -3 data/calculate_question_averages.py
```

The script requires only the Python standard library and finds input files relative to its own location. Run its checks with:

```powershell
py -3 -m unittest discover -s data -p test_calculate_question_averages.py
```

`Higher.csv` and `Lower.csv` contain within-division question means for 2025 and 2026. `Pooled.csv` contains question means for all three years; the 2024 source files have no division labels. Each file includes all five exam types, with one row per canonical `qid`.

- `average_score`: mean of nonmissing question scores on submissions marked `Graded`. Graded zeros are included. Rows marked `Missing` are excluded; blank question scores are excluded from that question's denominator.
- `normalized_average_score`: `average_score / total_points`, expressed as a fraction rather than a percentage.
- `total_points`: question maximum parsed from the score header and checked against `features/exams_df.csv` (`total_point`).
- `n_scores`: number of observed scores used in that question's mean.
- `n_graded_submissions`: number of source rows marked `Graded`.
- `n_missing_scores`: graded submissions without a numeric score for that question.
- `n_excluded_submissions`: source rows marked `Missing`, including opposite-division placeholders. These are source-row counts, not distinct absent participants across files.
- `source_files`: contributing input filenames, separated by semicolons.

Pooled means combine actual scores across divisions. Equivalently, each division mean is weighted by its question-specific `n_scores`. Higher and Lower means never receive equal weights unless their score counts happen to match. Scores are not pooled across years or exam types. Empty score sets produce blank means, not zero.

Scratch pages are excluded. The output identifiers are a subset of `exams_df.csv`; unobserved questions and parent totals are not fabricated. Two 2025 Topic 2 labels are mapped explicitly: `1f(i)` to `1f(1)` and `1f(ii)` to `1f(2)`. The combined 2025 Individual Exam score labelled `2d(i), (ii), and (iii)` maps to the single canonical scored question `2d`. All other labels must match directly after removing label prefixes and whitespace. Unknown identifiers, mismatched point maxima, unexpected statuses, and differing division question sets stop the script before CSVs are replaced.
