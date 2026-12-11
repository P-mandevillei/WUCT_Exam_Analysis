# Score question-label mismatches

`calculate_question_averages.py` matches score CSV question labels to canonical `qid` values in [`features/exams_df.csv`](../features/exams_df.csv). The following mappings apply to **both Higher and Lower** score files:

| Score files | Question label in score header | Canonical `qid` |
| --- | --- | --- |
| `2025/scores/2025_Topic_2_{Higher,Lower}.csv` | `Question 1f(i)` | `2025-Topic_2-1f(1)` |
| `2025/scores/2025_Topic_2_{Higher,Lower}.csv` | `Question 1f(ii)` | `2025-Topic_2-1f(2)` |
| `2025/scores/2025_Individual_Exam_{Higher,Lower}.csv` | `Question 2d(i), (ii), and (iii)` | `2025-Individual_Exam-2d` |

The Topic 2 mismatches use Roman numerals in score headers and Arabic numerals in canonical qids. The Individual Exam header describes three tasks scored together as one 4-point question; its score remains assigned to `2d` and is not split among subparts.

Routine header differences are also normalized: export numbering before `:`, the optional `Question` prefix, point annotations, and whitespace are removed. For example, the 2026 Team Exam header `Question 1.5: 1e(i) (3.0 pts)` maps to `2026-Team_Exam-1e(i)`; `1.5` is an export index, not the question label.

After these mappings and normalization, all scored question labels in the 2024–2026 files match canonical qids, and all point maxima agree. Zero-point scratch pages are excluded. See [`score_averages/README.md`](score_averages/README.md) for calculation and output details.
