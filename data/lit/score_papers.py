#!/usr/bin/env python3
"""Assign review-screening confidence scores to extracted JCE papers.

The score estimates whether a paper is likely to describe pre-administration
item features useful for explaining or predicting item difficulty or
discrimination. It is a relevance-confidence score, not a study-quality score.

Rubric
------
5: Explicitly evaluates item/question features against performance, difficulty,
   discrimination, or another closely related item outcome.
4: Directly develops, classifies, or operationalizes assessment-item features.
3: Closely related assessment-task, cognitive-demand, representation, or
   response-process study; useful feature descriptions are plausible.
2: Assessment or learning study, but item-level feature descriptions are
   unlikely to be a central contribution.
1: No meaningful indication of relevant item-feature content.

The ACS search pages saved no dynamically loaded abstract text. Consequently,
scores are based on each title and search-result snippet, and the output says so
explicitly. Curated title rules capture records that required substantive
judgment; conservative fallback rules classify the remainder.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable


LABELS = {
    1: "very unlikely",
    2: "unlikely",
    3: "plausible",
    4: "likely",
    5: "very likely",
}

RATIONALES = {
    1: (
        "The title and saved snippet do not indicate item-level assessment "
        "design, feature coding, or psychometric analysis."
    ),
    2: (
        "The paper concerns chemistry learning or assessment, but relevant "
        "item-feature descriptions are unlikely to be a central contribution."
    ),
    3: (
        "The paper studies assessment tasks, representations, cognitive demand, "
        "or response processes, so useful item-feature descriptions are plausible."
    ),
    4: (
        "The paper directly develops, classifies, or operationalizes assessment "
        "items or a feature framework and is likely to define candidate features."
    ),
    5: (
        "The title or snippet explicitly connects specified item/question features "
        "with performance, difficulty, discrimination, or a closely related outcome."
    ),
}


# Curated after reviewing every extracted title and its saved ACS search snippet.
# Substrings are intentionally specific so that the program remains transparent
# and deterministic if the metadata are re-extracted.
VERY_LIKELY = (
    "item position impact on student performance",
    "insights into question design from regression analysis",
    "item writing flaws evaluation instrument",
    "item environment effects on organic chemistry multiple-choice exams",
    "comparing difficulty and problem-solving skills between two cohorts",
    "using classical test theory and rasch modeling to improve general chemistry exams",
    "assessment of process skills in analytical chemistry student responses",
    "assessing conceptual and algorithmic knowledge in general chemistry with acs exams",
    "does the answer order matter on multiple-choice exams",
)

LIKELY = (
    "analysis of end-of-chapter questions",
    "designing biochemical visual literacy assessments",
    "perspectives on types of questions and their classroom application",
    "assessing spectral puzzle solving: developing exams",
    "online assessments with mixed question types",
    "student difficulties with different representation forms",
    "artificial intelligence chatbot with general chemistry exam questions",
    "teaching and assessing systems thinking",
    "anchoring concepts content map v: analytical chemistry",
    "you are what you assess",
    "development of the nmr lexical representational competence",
    "development of the investigation design, explanation, and argument assessment",
    "from ideas to items",
    "how assessment design guides high school chemistry teachers",
    "analyzing the role of science practices in acs exam items",
    "development of the quantization and probability representations inventory",
    "practicing what we preach: assessing",
    "concept inventories: predicting the wrong answer",
    "factors that induce load in chemistry students constructing lewis structures",
    "assessing student knowledge of chemistry and climate science concepts",
    "a psychometric analysis of the chemical concepts inventory",
    "a rubric for assessing students' experimental problem-solving ability",
    "a rubric for assessing students’ experimental problem-solving ability",
    "exploring novel tools for assessing high school students",
    "classifying end-of-chapter questions and problems",
    "conceptual understanding of balanced equations and stoichiometric ratios using a particulate drawing",
)

PLAUSIBLE = (
    "mapping high school students’ thinking patterns",
    "mapping high school students' thinking patterns",
    "interpretations of assessment instrument data",
    "challenges in chemistry calculations at university entry",
    "difficulties in reading and drawing chemical structures",
    "examining student learning of infrared spectroscopy",
    "students’ ability to work with the periodic table",
    "students' ability to work with the periodic table",
    "conjugation amplifies complexity",
    "narrative-based concept representations",
    "automated text analysis formative assessment tool",
    "clicker and confidence questions",
    "students’ strategies, struggles, and successes with mechanism problem solving",
    "students' strategies, struggles, and successes with mechanism problem solving",
    "impact of assessment emphasis",
    "reasoning chain construction tasks",
    "cognitively demanding general chemistry concepts",
    "students’ construction of graphical models",
    "students' construction of graphical models",
    "problem-solving behaviors of different achievement groups on multiple-choice questions",
    "arrows on the page are not a good gauge",
    "graphical tools for conceptualizing systems thinking",
    "gaze and pupillometric data to probe how cognitive load changes with mental tasks",
    "external and consequential validity of the first term general chemistry exam",
    "thinking like a chemist: development of a chemistry card-sorting task",
    "encouraging higher-order thinking in general chemistry",
    "types of nomenclature questions",
    "performance and reducing cognitive load",
    "assessing advanced high school and undergraduate students’ thinking skills",
    "assessing advanced high school and undergraduate students' thinking skills",
    "developing problem-solving skills through retrosynthetic analysis",
    "evaluation of student learning in organic chemistry using the solo taxonomy",
)

UNLIKELY = (
    "challenges in chemistry calculations at university entry",
    "difficulties in reading and drawing chemical structures",
    "examining student learning of infrared spectroscopy",
    "impact of modality choice on final exam success",
    "impact of time spent on practice questions",
    "metacognition and active learning combination",
    "graphical tools for conceptualizing systems thinking",
    "concept inventories: predicting the wrong answer",
    "performance and reducing cognitive load through an instructional strategy",
    "developing problem-solving skills through retrosynthetic analysis",
    "using guiding questions to promote scientific practices",
)

VERY_UNLIKELY = (
    "student-generated exam crib sheets",
)


def normalized(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "").casefold()).strip()


def contains_any(text: str, needles: tuple[str, ...]) -> bool:
    return any(normalized(needle) in text for needle in needles)


def score_record(record: dict[str, object]) -> tuple[int, str]:
    title = normalized(record.get("title"))

    if contains_any(title, VERY_UNLIKELY):
        return 1, "curated_not_about_assessment_items"
    if contains_any(title, UNLIKELY):
        return 2, "curated_assessment_adjacent_not_item_features"
    if contains_any(title, VERY_LIKELY):
        return 5, "curated_direct_feature_outcome"
    if contains_any(title, LIKELY):
        return 4, "curated_feature_framework_or_item_development"
    if contains_any(title, PLAUSIBLE):
        return 3, "curated_adjacent_task_or_response_process"

    # Conservative title-based fallbacks. Search snippets were produced by the
    # broad query itself, so generic occurrences of "exam" and "feature" in a
    # snippet are not sufficient to raise a score.
    item_terms = re.search(r"\b(item|items|question|questions|exam|exams)\b", title)
    feature_terms = re.search(
        r"\b(feature|characteristic|design|format|type|classification|taxonomy|"
        r"complexity|cognitive|representation|distractor|rubric|blueprint)\w*\b",
        title,
    )
    outcome_terms = re.search(
        r"\b(difficulty|discrimination|performance|success|psychometric|rasch|"
        r"test theory|validity|reliability)\w*\b",
        title,
    )
    assessment_terms = re.search(
        r"\b(assessment|assessing|test|testing|instrument|inventory|rubric|"
        r"problem-solving|thinking skills|cognitive load|representation)\w*\b",
        title,
    )

    if item_terms and feature_terms and outcome_terms:
        return 4, "fallback_title_item_feature_outcome"
    if item_terms and (feature_terms or outcome_terms):
        return 3, "fallback_title_item_plus_feature_or_outcome"
    if assessment_terms:
        return 2, "fallback_assessment_adjacent"
    return 1, "fallback_no_item_feature_signal"


def read_jsonl(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on {path}:{line_number}: {error}") from error
    return records


def write_jsonl(path: Path, records: Iterable[dict[str, object]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=script_dir / "papers.jsonl",
        help="Extracted-paper JSONL (default: papers.jsonl beside this script)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=script_dir / "papers_scored.jsonl",
        help="Scored output JSONL (default: papers_scored.jsonl beside this script)",
    )
    args = parser.parse_args()

    records = read_jsonl(args.input)
    scored: list[dict[str, object]] = []
    distribution = {score: 0 for score in range(1, 6)}
    for record in records:
        score, rule = score_record(record)
        distribution[score] += 1
        scored.append(
            {
                **record,
                "confidence_score": score,
                "confidence_label": LABELS[score],
                "confidence_rationale": RATIONALES[score],
                "scoring_rule": rule,
                "scoring_basis": (
                    "title_and_saved_abstract"
                    if record.get("abstract_available")
                    else "title_and_search_snippet_no_saved_abstract"
                ),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = write_jsonl(args.output, scored)
    print(f"Records scored: {count}")
    print("Score distribution: " + ", ".join(f"{k}={v}" for k, v in distribution.items()))
    print(f"Output: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
