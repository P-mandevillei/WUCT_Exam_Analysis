"""Read app exports as untrusted text and rebuild only the selected model's inputs."""
import csv
import io
import json

import numpy as np
import pandas as pd

from pipeline import check_exam
from scoring import flatten
from rubric import FLAGS


def read_csv(data):
    try:
        text = data.decode("utf-8-sig")
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        headers = [c.strip() for c in next(reader)]
        if not all(headers) or len(set(headers)) != len(headers):
            raise ValueError("Use distinct, nonempty CSV headers.")
        rows = []
        for values in reader:
            if not values:
                continue
            if len(values) != len(headers):
                raise ValueError(f"Wrong number of columns near CSV line {reader.line_num}.")
            # Undo the spreadsheet formula guard added by pipeline.csv_bytes.
            rows.append([s[1:] if s.startswith("'") and s[1:].lstrip().startswith(("=", "+", "-", "@"))
                         else s for s in values])
    except (UnicodeDecodeError, StopIteration, csv.Error) as exc:
        raise ValueError("Choose a valid UTF-8 CSV with a header row.") from exc
    if not rows:
        raise ValueError("The CSV has no data rows.")
    frame = pd.DataFrame(rows, columns=headers)
    if "qid" in frame:
        frame["qid"] = frame.qid.str.strip()
        if frame.qid.eq("").any() or not frame.qid.is_unique:
            raise ValueError("Each row needs a distinct, nonempty qid.")
    return frame


def question_document(data, filename):
    frame = read_csv(data)
    missing = {"qid", "stem", "total_point"} - set(frame)
    if missing:
        raise ValueError("Missing question columns: " + ", ".join(sorted(missing)))
    ids = frame.qid.str.extract(
        r"^(\d{4}|draft)-(Individual_Exam|Team_Exam|Topic_[123]|Topic_Exam)-(\d+)([A-Za-z]*)(?:\(([A-Za-z0-9]+)\))?$")
    if ids[0].isna().any() or len(ids[[0, 1]].drop_duplicates()) != 1:
        raise ValueError("Supply one exam with IDs like draft-Team_Exam-1, draft-Team_Exam-1a and draft-Team_Exam-1a(i).")
    year, kind = ids.iloc[0, :2]
    nodes = {}
    for row, parts in zip(frame.to_dict("records"), ids.iloc[:, 2:].fillna("").values):
        path = tuple(p for p in parts if p)
        try:
            node = dict(part=path[-1], stem=row["stem"], total_point=float(row["total_point"]),
                        key_complete=row.get("key_complete", ""),
                        key_breakdown=json.loads(row.get("key_breakdown") or "[]"))
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"Check the points and rubric JSON for {row['qid']}.") from exc
        nodes[path] = node
    exam = []
    for path, node in nodes.items():
        if len(path) == 1:
            exam.append(node)
        elif path[:-1] in nodes:
            nodes[path[:-1]].setdefault("children", []).append(node)
        else:
            raise ValueError(f"Include the shared parent row for part {''.join(path)}.")
    check_exam(exam)
    rows = flatten(exam, year, kind)
    if set(frame.qid) != {r["qid"] for r in rows}:
        raise ValueError("Check the part labels in the question IDs.")
    if "is_scored" in frame:
        flags = frame.set_index("qid").is_scored.str.lower()
        for row in rows:
            if flags[row["qid"]] not in (str(row["is_scored"]).lower(), str(int(row["is_scored"]))):
                raise ValueError(f"Missing or inconsistent subparts for {row['qid']}.")
    return dict(file=filename, year=year, kind=kind, exam=exam, runs={}, version=0)


def feature_columns(name):
    from inference import reference
    _, groups = reference(name)
    return list(dict.fromkeys(col if col.endswith(("True", "False")) else field
                              for col, field in groups.items()))


def feature_input(frame, name, doc=None):
    """Validate organized features and align optional question metadata by ID."""
    from inference import network
    frame = frame.copy()
    if "qid" not in frame:
        raise ValueError("The features CSV needs a qid column.")
    columns = feature_columns(name)
    if name == "suite_nn" and "exam_type" not in frame:
        frame["exam_type"] = frame.qid.str.extract(r"^(?:\d{4}|draft)-([^-]+)-", expand=False)
    missing = set(columns) - set(frame)
    if missing:
        raise ValueError("Missing model fields: " + ", ".join(sorted(missing)))
    features = frame[["qid", *columns]].copy()
    binary = {*FLAGS, "phenomenonUse", "numericOrderTrue", "allNoneAboveFalse", "standaloneStemTrue"}
    for col in columns:
        values = features[col].str.strip()
        if col in binary:
            values = values.str.lower().map({"true": True, "false": False, "1": True, "0": False,
                                            "1.0": True, "0.0": False})
            if values.isna().any():
                raise ValueError(f"Use True, False, 1 or 0 for {col}.")
        elif col not in {"responseFormat", "exam_type", "cognitiveProcessType", "interconnectedness"}:
            values = pd.to_numeric(values, errors="coerce")
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"Enter a nonnegative number for every {col} value.")
            if col == "scoredItemPosition" and not values.between(0, 1, inclusive="right").all():
                raise ValueError("scoredItemPosition must be above 0 and at most 1.")
            if col not in ("scoredItemPosition", "farthestRetentionScore") and (values % 1 != 0).any():
                raise ValueError(f"Use whole numbers for {col}.")
        features[col] = values
    network(name).transform(features)  # Use the release encoder to validate categorical levels.
    if doc:
        rows = flatten(doc["exam"], doc["year"], doc["kind"])
        ids = [r["qid"] for r in rows if r["is_scored"]]
        if set(ids) != set(frame.qid):
            raise ValueError("The feature IDs must match the scored parts in the questions CSV exactly.")
        features = features.set_index("qid").loc[ids].reset_index()
    else:
        points = pd.Series(np.nan, index=frame.index)
        if "total_point" in frame and frame.total_point.str.strip().ne("").any():
            points = pd.to_numeric(frame.total_point, errors="coerce")
            if not np.isfinite(points).all() or (points <= 0).any():
                raise ValueError("Provide positive total_point values for all parts or omit the column.")
        labels = frame.get("canonical_name", frame.qid.str.replace(r"^(?:\d{4}|draft)-[^-]+-", "", regex=True))
        if not labels.is_unique or labels.str.strip().eq("").any():
            labels = frame.qid
        rows = [dict(qid=row.qid, canonical_name=labels[i], stem=getattr(row, "stem", ""),
                     total_point=points[i], name_level_1=row.qid, is_scored=True, key_complete="")
                for i, row in enumerate(frame.itertuples())]
    return rows, features
