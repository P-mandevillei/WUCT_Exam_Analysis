"""Transcribe one exam, review it, then annotate only predictors for one network."""
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def extraction_prompt():
    source = (ROOT / "prompts/pdf_to_json.md").read_text(encoding="utf-8")
    rules = source[source.index("### Schema"):source.index("## Source Point")].strip().rstrip("-")
    return (
        'Transcribe the single attached exam PDF. Return {"exam": [...]} with the exam array '
        'specified below. Read every page visually, including scans, equations and diagrams. '
        'Do not access files or return a separate report.\n' + rules +
        '\nFor a student copy with no answer key, retain every scored leaf, omit missing answer '
        'and rubric fields and never invent solutions. If points are missing on a scored part, '
        'use null for total_point so a teacher can supply them. Use plain part labels, e.g. '
        '1, a, ii as strings. Return compact JSON.'
    )


def check_exam(exam):
    """Keep source inconsistencies visible, as in the original transcription protocol."""
    warnings = []

    def points(x):
        return type(x) in (int, float) and math.isfinite(x) and x >= 0

    def visit(nodes, prefix="", depth=1):
        if not isinstance(nodes, list) or not nodes or depth > 3:
            raise ValueError("Expected a nonempty list of problems, parts or subparts, up to three levels.")
        names = set()
        total = 0
        for node in nodes:
            if not isinstance(node, dict) or not isinstance(node.get("part"), str):
                raise ValueError("Each part needs a text label.")
            part = node["part"]
            label = f"{prefix}({part})" if depth == 3 else prefix + part
            if part in names or not part.strip() or not isinstance(node.get("stem"), str):
                raise ValueError(f"Check for repeated labels or missing text near {label}.")
            names.add(part)
            value = node.get("total_point")
            if node.get("children"):
                if node.get("key_complete") or node.get("key_breakdown"):
                    raise ValueError(f"Move answers on {label} to their scored parts.")
                subtotal = visit(node["children"], label, depth + 1)
                if value is None:
                    node["total_point"] = value = subtotal
            else:
                if not node["stem"].strip() or not isinstance(node.get("key_complete", ""), str):
                    raise ValueError(f"Check question and answer text on {label}.")
                groups = node.get("key_breakdown", [])
                if not isinstance(groups, list) or any(
                    not isinstance(g, list) or not g or any(
                        not isinstance(a, dict) or not isinstance(a.get("key"), str)
                        or not points(a.get("point")) for a in g) for g in groups
                ):
                    raise ValueError(f"Check the scoring rubric on {label}.")
                subtotal = sum(max(a["point"] for a in g) for g in groups) if groups else value
            if not points(value) or not value:
                raise ValueError(f"Enter the available points for {label} in the Points column.")
            if not math.isclose(subtotal, value, abs_tol=1e-6):
                warnings.append(f"{label} lists {value:g} points but its parts or rubric add to {subtotal:g}.")
            total += value
        return total
    visit(exam)
    return warnings


def annotate(client, rows, model, completed, progress, known=None):
    import rubric
    targets = [r["qid"] for r in rows if r["is_scored"]]
    # Full prior context preserves cross-problem references. Only send the PDF once.
    batch = 20 if model == "suite_nn" else 50
    for i in range(0, len(targets), batch):
        ids = targets[i:i + batch]
        if tuple(ids) in completed:
            continue
        progress(i, len(targets))
        end = next(j for j, r in enumerate(rows) if r["qid"] == ids[-1])
        context = rows[:end + 1]
        data = client.generate(rubric.prompt(context, ids, model, known))
        if known and isinstance(data.get("scores"), list):
            for item in data["scores"]:
                if isinstance(item, dict) and item.get("qid") in ids:
                    item.update({k: known[item["qid"]][k] for k in rubric.SHARED})
        completed[tuple(ids)] = rubric.validate(data, context, ids, model)
    return [item for group in completed.values() for item in group]


def csv_bytes(records):
    frame = pd.DataFrame(records).copy()
    def safe(value):
        if isinstance(value, (list, dict)):
            return json.dumps(value, ensure_ascii=False)
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value
    return frame.map(safe).to_csv(index=False).encode("utf-8-sig")
