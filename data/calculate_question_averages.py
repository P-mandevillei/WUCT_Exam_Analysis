#!/usr/bin/env python3
"""Calculate question-level score means for the 2024--2026 WUCT exams.

Run from any directory:
    python data/calculate_question_averages.py

Defaults are relative to this script, not the working directory. Output files
are score_averages/Higher.csv, Lower.csv, and Pooled.csv under data/.

Each row represents one canonical qid. average_score is the arithmetic mean of
the nonmissing question scores on Graded submissions; normalized_average_score
is that mean divided by total_points (a fraction, not a percentage). Graded
zeros count; absent submissions and blank question scores do not become zeros.
Pooled means use all scored submissions, so division means are weighted by each
question's n_scores, never equally weighted. Undivided exams enter Pooled only.

Scratch pages are excluded. Score-header maxima must match exams_df.total_point.
Known source-label differences are mapped explicitly below; all other labels
must match canonical qids exactly. No parent totals or subpart scores are inferred.
Only the Python standard library is required.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent
EXAM_TYPES = ("Individual_Exam", "Team_Exam", "Topic_1", "Topic_2", "Topic_3")
FILE_PATTERN = re.compile(
    r"(?P<year>\d{4})_(?P<exam_type>Individual_Exam|Team_Exam|Topic_[123])"
    r"(?:_(?P<division>Higher|Lower))?\.csv"
)
HEADER_PATTERN = re.compile(
    r"[^:]+:\s*(?:Question\s+)?(?P<label>.*?)\s*"
    r"\((?P<points>\d+(?:\.\d+)?)\s+pts?\)\s*", re.IGNORECASE
)
# The score export uses Roman labels for these two Arabic-labelled JSON subparts.
QID_ALIASES = {
    "2025-Topic_2-1f(i)": "2025-Topic_2-1f(1)",
    "2025-Topic_2-1f(ii)": "2025-Topic_2-1f(2)",
}
# This is one jointly scored question in exams_df, not three separate scores.
COMBINED_LABELS = {"2d(i),(ii),and(iii)": "2d"}
METADATA_COLUMNS = {
    "Total Score", "Max Points", "Status", "Submission Time", "Lateness (H:M:S)",
    "View Count", "Submission Count",
}
MISSING_SCORES = {"", "na", "n/a", "nan", "null", "none"}
OUTPUT_COLUMNS = [
    "qid", "year", "exam_type", "question_number", "division", "total_points",
    "n_scores", "n_graded_submissions", "n_missing_scores",
    "n_excluded_submissions", "average_score", "normalized_average_score",
    "source_files",
]


@dataclass(frozen=True)
class QuestionColumn:
    header: str
    qid: str
    total_points: float


@dataclass
class QuestionScores:
    year: int
    exam_type: str
    division: str
    question: QuestionColumn
    scores: list[float]
    n_graded: int
    n_excluded: int
    source_file: str


def load_question_points(path: Path) -> dict[str, float]:
    """Read the canonical question universe, rejecting ambiguous identifiers."""
    points = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"qid", "total_point"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: expected qid and total_point columns")
        for row in reader:
            qid = row["qid"].strip()
            if not qid or qid in points:
                raise ValueError(f"{path}: empty or duplicate qid {qid!r}")
            maximum = float(row["total_point"])
            if not math.isfinite(maximum) or maximum < 0:
                raise ValueError(f"{path}: invalid total_point for {qid}")
            points[qid] = maximum
    return points


def parse_question_column(
    header: str, year: int, exam_type: str, canonical_points: dict[str, float]
) -> QuestionColumn | None:
    match = HEADER_PATTERN.fullmatch(header)
    if not match:
        raise ValueError(f"Unrecognized score column: {header!r}")
    label = re.sub(r"\s+", "", match["label"])
    maximum = float(match["points"])
    if label.lower().startswith("scratch") and maximum == 0:
        return None
    label = COMBINED_LABELS.get(label, label)
    qid = f"{year}-{exam_type}-{label}"
    qid = QID_ALIASES.get(qid, qid)
    if qid not in canonical_points:
        raise ValueError(f"Score column {header!r} has no canonical qid: {qid}")
    if maximum <= 0 or not math.isclose(
        maximum, canonical_points[qid], rel_tol=0, abs_tol=1e-9
    ):
        raise ValueError(
            f"Point maximum mismatch for {qid}: score header={maximum}, "
            f"exams_df={canonical_points[qid]}"
        )
    return QuestionColumn(header, qid, maximum)


def read_score_file(path: Path, canonical_points: dict[str, float]) -> list[QuestionScores]:
    match = FILE_PATTERN.fullmatch(path.name)
    if not match:
        raise ValueError(f"Unrecognized score filename: {path.name}")
    year, exam_type = int(match["year"]), match["exam_type"]
    division = match["division"] or "Undivided"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if "Status" not in fields or len(fields) != len(set(fields)):
            raise ValueError(f"{path}: missing Status or duplicate column names")
        questions = []
        for header in fields:
            if header not in METADATA_COLUMNS:
                question = parse_question_column(header, year, exam_type, canonical_points)
                if question is not None:
                    questions.append(question)
        if not questions or len({q.qid for q in questions}) != len(questions):
            raise ValueError(f"{path}: no question columns or duplicate canonical qids")
        scores: dict[str, list[float]] = {q.qid: [] for q in questions}
        n_graded = n_excluded = 0
        for line_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"{path}:{line_number}: too many CSV fields")
            status = (row["Status"] or "").strip().lower()
            if status == "missing":
                n_excluded += 1
                continue
            if status != "graded":
                raise ValueError(f"{path}:{line_number}: unexpected Status {status!r}")
            n_graded += 1
            for question in questions:
                value = (row[question.header] or "").strip()
                if value.lower() in MISSING_SCORES:
                    continue
                try:
                    score = float(value)
                except ValueError as error:
                    raise ValueError(
                        f"{path}:{line_number}: invalid score {value!r} for {question.qid}"
                    ) from error
                if not math.isfinite(score):
                    raise ValueError(f"{path}:{line_number}: nonfinite score for {question.qid}")
                scores[question.qid].append(score)
    return [
        QuestionScores(year, exam_type, division, q, scores[q.qid], n_graded,
                       n_excluded, path.name)
        for q in questions
    ]


def summarize(records: list[QuestionScores], division: str) -> list[dict]:
    """Pool actual observed scores, preserving exams_df-compatible identifiers."""
    groups = defaultdict(list)
    for record in records:
        groups[record.question.qid].append(record)
    output = []
    for qid, items in groups.items():
        first = items[0]
        maxima = {item.question.total_points for item in items}
        if len(maxima) != 1:
            raise ValueError(f"Inconsistent division point maxima for {qid}")
        scores = [score for item in items for score in item.scores]
        n_graded = sum(item.n_graded for item in items)
        average = math.fsum(scores) / len(scores) if scores else None
        output.append({
            "qid": qid,
            "year": first.year,
            "exam_type": first.exam_type,
            "question_number": qid.split("-", 2)[2],
            "division": division,
            "total_points": first.question.total_points,
            "n_scores": len(scores),
            "n_graded_submissions": n_graded,
            "n_missing_scores": n_graded - len(scores),
            "n_excluded_submissions": sum(item.n_excluded for item in items),
            "average_score": average,
            "normalized_average_score": (
                average / first.question.total_points if average is not None else None
            ),
            "source_files": ";".join(sorted(item.source_file for item in items)),
        })
    return output


def calculate_averages(
    data_dir: Path, exams_csv: Path, output_dir: Path, years: list[int]
) -> dict[str, list[dict]]:
    canonical_points = load_question_points(exams_csv)
    records = []
    for year in years:
        folder = data_dir / str(year) / "scores"
        paths = sorted(folder.glob("*.csv"))
        if not paths:
            raise ValueError(f"No score CSV files found in {folder}")
        exam_files = defaultdict(dict)
        for path in paths:
            match = FILE_PATTERN.fullmatch(path.name)
            if not match or int(match["year"]) != year:
                raise ValueError(f"Unexpected score file: {path}")
            division = match["division"] or "Undivided"
            exam_files[match["exam_type"]][division] = path
        if set(exam_files) != set(EXAM_TYPES):
            raise ValueError(f"{folder}: expected all five exam types; got {sorted(exam_files)}")
        for exam_type in EXAM_TYPES:
            division_files = exam_files[exam_type]
            if set(division_files) not in ({"Undivided"}, {"Higher", "Lower"}):
                raise ValueError(f"{year} {exam_type}: expected undivided or Higher AND Lower files")
            exam_records = []
            question_sets = []
            for path in division_files.values():
                file_records = read_score_file(path, canonical_points)
                exam_records.extend(file_records)
                question_sets.append({record.question.qid for record in file_records})
            if any(qids != question_sets[0] for qids in question_sets[1:]):
                raise ValueError(f"{year} {exam_type}: division question sets differ")
            records.extend(exam_records)
    results = {
        division: summarize(
            records if division == "Pooled" else [r for r in records if r.division == division],
            division,
        )
        for division in ("Higher", "Lower", "Pooled")
    }
    # All validation/calculation finishes before replacing any output CSV.
    output_dir.mkdir(parents=True, exist_ok=True)
    for division, rows in results.items():
        path = output_dir / f"{division}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} question averages to {path}")
    for (year, exam), count in sorted(Counter((r["year"], r["exam_type"]) for r in results["Pooled"]).items()):
        print(f"  {year} {exam}: {count} matched canonical qids")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--exams-csv", type=Path, default=DATA_DIR.parent / "features" / "exams_df.csv")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "score_averages")
    parser.add_argument("--years", type=int, nargs="+", default=[2024, 2025, 2026])
    args = parser.parse_args()
    if len(args.years) != len(set(args.years)):
        parser.error("--years cannot contain duplicates")
    try:
        calculate_averages(args.data_dir, args.exams_csv, args.output_dir, args.years)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
