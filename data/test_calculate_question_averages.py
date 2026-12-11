"""Run with: python -m unittest discover -s data -p test_calculate_question_averages.py"""

import csv
import math
import statistics
import tempfile
import unittest
from pathlib import Path

from calculate_question_averages import (
    DATA_DIR,
    QuestionColumn,
    QuestionScores,
    load_question_points,
    parse_question_column,
    read_score_file,
    summarize,
)


class QuestionAverageTests(unittest.TestCase):
    def test_pooling_uses_question_score_counts_and_preserves_zero(self):
        question = QuestionColumn("Question", "2025-Team_Exam-1a", 4)
        higher = QuestionScores(2025, "Team_Exam", "Higher", question,
                                [0, 4], 3, 10, "Higher.csv")
        lower = QuestionScores(2025, "Team_Exam", "Lower", question,
                               [4], 1, 20, "Lower.csv")
        row, = summarize([higher, lower], "Pooled")
        self.assertAlmostEqual(row["average_score"], 8 / 3)
        self.assertAlmostEqual(row["normalized_average_score"], 2 / 3)
        self.assertEqual(row["n_scores"], 3)
        self.assertEqual(row["n_missing_scores"], 1)
        self.assertEqual(row["n_excluded_submissions"], 30)
        self.assertNotEqual(row["average_score"], (2 + 4) / 2)

    def test_missing_submissions_and_blank_scores_are_not_zero_imputed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "2024_Team_Exam.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerows([
                    ["Status", "1: Question 1a (4.0 pts)", "2: Scratch Paper (0.0 pts)"],
                    ["Graded", "0", "0"],
                    ["Graded", "4", "0"],
                    ["Graded", "", "0"],
                    ["Missing", "4", "0"],
                ])
            records = read_score_file(path, {"2024-Team_Exam-1a": 4})
        row, = summarize(records, "Pooled")
        self.assertEqual(row["average_score"], 2)
        self.assertEqual(row["normalized_average_score"], 0.5)
        self.assertEqual(row["n_scores"], 2)
        self.assertEqual(row["n_graded_submissions"], 3)
        self.assertEqual(row["n_missing_scores"], 1)
        self.assertEqual(row["n_excluded_submissions"], 1)

    def test_known_label_variants_match_canonical_qids(self):
        cases = [
            ("6: Question 1f(i) (2.0 pts)", 2025, "Topic_2", "2025-Topic_2-1f(1)", 2),
            ("7: Question 1f(ii) (2.0 pts)", 2025, "Topic_2", "2025-Topic_2-1f(2)", 2),
            ("11: Question 2d(i), (ii), and (iii) (4.0 pts)", 2025,
             "Individual_Exam", "2025-Individual_Exam-2d", 4),
            ("Question 1.5: 1e(i) (3.0 pts)", 2026, "Team_Exam", "2026-Team_Exam-1e(i)", 3),
        ]
        for header, year, exam, qid, points in cases:
            with self.subTest(header=header):
                question = parse_question_column(header, year, exam, {qid: points})
                self.assertEqual(question.qid, qid)

    def test_unknown_ids_and_mismatched_maxima_fail(self):
        with self.assertRaisesRegex(ValueError, "no canonical qid"):
            parse_question_column("1: Question 1a (2.0 pts)", 2024, "Topic_1", {})
        with self.assertRaisesRegex(ValueError, "maximum mismatch"):
            parse_question_column("1: Question 1a (2.0 pts)", 2024, "Topic_1",
                                  {"2024-Topic_1-1a": 3})

    def test_all_missing_scores_produce_blank_means(self):
        question = QuestionColumn("Question", "2024-Team_Exam-1a", 4)
        record = QuestionScores(2024, "Team_Exam", "Undivided", question, [], 0, 1, "file.csv")
        row, = summarize([record], "Pooled")
        self.assertIsNone(row["average_score"])
        self.assertIsNone(row["normalized_average_score"])

    def test_saved_outputs_against_every_raw_score_column(self):
        """Independently recompute means from source rows and inspect saved CSVs."""
        canonical = load_question_points(DATA_DIR.parent / "features" / "exams_df.csv")
        expected = {division: {} for division in ("Higher", "Lower", "Pooled")}
        for year in (2024, 2025, 2026):
            for path in (DATA_DIR / str(year) / "scores").glob("*.csv"):
                stem = path.stem[len(str(year)) + 1:]
                division = next((d for d in ("Higher", "Lower") if stem.endswith("_" + d)), None)
                exam = stem[:-(len(division) + 1)] if division else stem
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    reader = csv.DictReader(stream)
                    headers = reader.fieldnames
                    rows = [row for row in reader if row["Status"] == "Graded"]
                for header in headers:
                    if " pts)" not in header or "scratch" in header.lower():
                        continue
                    label = header.split(":", 1)[1].strip().removeprefix("Question ")
                    label = "".join(label.rsplit(" (", 1)[0].split())
                    if "," in label:
                        label = "2d"
                    if year == 2025 and exam == "Topic_2":
                        label = {"1f(i)": "1f(1)", "1f(ii)": "1f(2)"}.get(label, label)
                    qid = f"{year}-{exam}-{label}"
                    values = [float(row[header]) for row in rows if row[header]]
                    expected["Pooled"].setdefault(qid, []).extend(values)
                    if division:
                        expected[division].setdefault(qid, []).extend(values)
        for division, questions in expected.items():
            with (DATA_DIR / "score_averages" / f"{division}.csv").open(newline="", encoding="utf-8") as stream:
                actual_rows = list(csv.DictReader(stream))
            actual = {row["qid"]: row for row in actual_rows}
            self.assertEqual(len(actual_rows), len(actual))
            self.assertEqual(set(actual), set(questions))
            self.assertTrue(set(actual).issubset(canonical))
            for qid, scores in questions.items():
                row = actual[qid]
                self.assertEqual(int(row["n_scores"]), len(scores))
                average = statistics.fmean(scores)
                self.assertTrue(math.isclose(float(row["average_score"]), average))
                self.assertTrue(math.isclose(float(row["normalized_average_score"]),
                                            average / canonical[qid]))


if __name__ == "__main__":
    unittest.main()
