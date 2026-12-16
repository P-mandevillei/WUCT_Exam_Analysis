"""WUCT exam ordering and the model inputs derived in the feature notebooks."""

import math
import re
from functools import lru_cache

import pandas as pd
import roman

from rubric import FLAGS


EQUATION = re.compile(r"(\$.+?\$)")
IMAGE = re.compile(r"(<img alt='.+?'>)")


def _name(parts):
    if len(parts) > 3 or not parts[0].isdigit():
        raise ValueError("Expected a numbered problem with up to two levels of subparts.")
    first, second, third = (*parts, "", "")[:3]
    name = first + second
    if third:
        name += f"({third})"
        try:
            level = int(third) if third.isdigit() else roman.fromRoman(third)
        except roman.InvalidRomanNumeralError as exc:
            raise ValueError("Number subparts with integers or Roman numerals.") from exc
    else:
        level = 0
    return name, (int(first), second, level)


def flatten(exam, year, exam_type):
    """Convert one PDF prompt tree into the study's ordered rows, including shared stems."""
    if not isinstance(exam, list) or not exam:
        raise ValueError("No problems found. Expected a nonempty exam array.")
    rows = []

    def visit(node, parents):
        if not isinstance(node, dict) or not isinstance(node.get("stem"), str):
            raise ValueError("Every part must include a text stem.")
        part = node.get("part")
        if not isinstance(part, (str, int)) or not re.fullmatch(r"[A-Za-z0-9]+", str(part)):
            raise ValueError("Part labels must be letters or numbers without punctuation.")
        parts = (*parents, str(part))
        name, order = _name(parts)
        children = node.get("children", [])
        if not isinstance(children, list):
            raise ValueError(f"Part {name} needs an array of children.")
        key = node.get("key_complete", "")
        rubric = node.get("key_breakdown", [])
        if not isinstance(key, str) or not isinstance(rubric, list):
            raise ValueError(f"Invalid answer or rubric for part {name}.")
        if children and (key or rubric):
            raise ValueError(f"Only scored leaves can have an answer or rubric. Check {name}.")
        if not children and not node["stem"].strip() and not parents:
            raise ValueError(f"Question {name} has an empty stem.")
        subtotal = sum(visit(child, parts) for child in children)
        points = node.get("total_point", subtotal if children else None)
        if type(points) not in (int, float) or not math.isfinite(points) or points < 0:
            raise ValueError(f"Check the point value of part {name}. Use an exam with point values.")
        # The study keys identify scored leaves by answer/rubric. For a student
        # copy, preserve the same leaf structure even when the answer is absent.
        rows.append(dict(
            qid=f"{year}-{exam_type}-{name}", year=year, exam_type=exam_type,
            part_name=str(part), parent_part=parents[-1] if parents else "",
            canonical_name=name, stem=node["stem"], total_point=points,
            is_scored=not children, key_complete=key, key_breakdown=rubric,
            name_level_1=order[0], name_level_2=order[1], name_level_3=order[2],
        ))
        return points

    for problem in exam:
        visit(problem, ())
    if len({r["qid"] for r in rows}) != len(rows):
        raise ValueError("Duplicate question labels. Check the extracted part numbers.")
    rows.sort(key=lambda r: (r["name_level_1"], r["name_level_2"], r["name_level_3"]))
    for i, row in enumerate(rows, start=1):
        row["order_in_exam"] = i
    return rows


@lru_cache(maxsize=1)
def _english():
    # Only token boundaries are used. Verified on all 869 historical stems
    # against the notebook's en_core_web_sm counts with spaCy 3.8.18.
    import spacy
    return spacy.blank("en")


def _counts(stem):
    # Match token_count literally, including the dollar signs, punctuation,
    # space tokens and any choices already transcribed into the stem.
    words = len(_english().make_doc(IMAGE.sub(" ", EQUATION.sub(" ", stem))))
    return words, len(IMAGE.findall(stem)), sum(map(len, EQUATION.findall(stem)))


def score(questions, annotations, model):
    """Combine validated AI annotations with local counts for one ordered exam."""
    if model not in ("suite_nn", "rf10_nn"):
        raise ValueError("Unknown prediction model.")
    coded = {item["qid"]: item for item in annotations}
    targets = {q["qid"] for q in questions if q["is_scored"]}
    if not targets or set(coded) != targets or len(annotations) != len(targets):
        raise ValueError("Each scored question must have exactly one set of annotations.")
    # Direct information load uses only the referenced stems. Retention spans
    # every intervening row, including unreferenced questions and shared stems.
    counts = {}
    positions = {}
    characters = [0]
    points = [0]
    result = []
    for i, question in enumerate(questions):
        qid = question["qid"]
        stem = question["stem"]
        counts[qid] = _counts(stem)
        characters.append(characters[-1] + len(IMAGE.sub("", stem)))
        points.append(points[-1] + (question["total_point"] if question["is_scored"] else 0))
        positions[qid] = i
        if not question["is_scored"]:
            continue
        a = coded[qid]
        refs = a["relevantQuestions"]
        if any(ref not in positions or ref == qid for ref in refs):
            raise ValueError(f"{qid} refers to material outside the preceding exam text.")
        earliest = min((positions[ref] for ref in refs), default=i)
        response = "constructed"
        if a["selectionCount"]:
            response = "mixed" if a["requiresConstruction"] else "selected"
        fields = dict(
            qid=qid, responseFormat=response,
            nWords=counts[qid][0], equationCt=counts[qid][2],
            infoLoadEquations=sum(counts[ref][2] for ref in refs),
            farthestRetentionLoad=characters[i] - characters[earliest],
            farthestRetentionScore=points[i] - points[earliest],
            numEquations=a["numEquations"], phenomenonUse=a["phenomenonUse"],
        )
        if model == "suite_nn":
            numbers = a["numericAlternatives"]["values"]
            # As in feature_organization, a non-applicable value activates
            # neither the True nor the False indicator.
            fields.update(
                exam_type=question["exam_type"], scoredItemPosition=(len(result) + 1) / len(targets),
                infoLoadWords=sum(counts[ref][0] for ref in refs),
                infoLoadNonWords=sum(counts[ref][1] for ref in refs),
                standaloneStemTrue=a["standaloneStem"] is True,
                allNoneAboveFalse=a["allNoneAbove"] is False,
                numericOrderTrue=bool(numbers) and sorted(numbers) in (numbers, numbers[::-1]),
                interconnectedness=a["interconnectedness"],
                cognitiveProcessType=a["cognitiveProcessType"],
            )
            fields.update({flag: a[flag] for flag in FLAGS})
        result.append(fields)
    return pd.DataFrame(result)
