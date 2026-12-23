"""Build a self-contained report on download, outside the Streamlit rerun loop."""
import json
from pathlib import Path

from plotly.offline import get_plotlyjs

from design import BANDS, asset_url, brand_css
from inference import explain
from results import feature_table


def html_report(rows, features, chart, name, limits, chosen):
    questions = []
    definitions = {}
    context = {}
    shared = {}
    for row in rows:
        group = row["name_level_1"]
        if not row["is_scored"] and row["stem"]:
            shared.setdefault(group, []).append(f"{row['canonical_name']}  {row['stem']}")
        context[row["qid"]] = "\n\n".join(shared.get(group, []))
    weighted = chart.total_point.notna().all()
    indexed = features.set_index("qid", drop=False)
    for part in chart.itertuples():
        selected = indexed.loc[[part.qid]]
        effects, base = explain(selected, name)
        table = feature_table(selected.iloc[0], effects, name)
        definitions.update(zip(table.Feature, table.Definition))
        questions.append(dict(label=part.canonical_name, text=part.stem, context=context[part.qid],
                              score=part.Average, category=part.Category, base=base,
                              points=part.total_point if weighted else None,
                              shifts=table[["Feature", "Value", "Shift"]].values.tolist()))
    payload = dict(model="Suite NN" if name == "suite_nn" else "RF10 NN",
                   limits=limits, selected=chart.qid.tolist().index(chosen),
                   colors=BANDS, questions=questions, definitions=definitions)
    # Never interpolate exam text into markup or executable code.
    data = json.dumps(payload, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    template = template.replace("/* BRAND */", brand_css()).replace("wuct.png", asset_url("wuct.png"))
    return template.replace("/* PLOTLY */", get_plotlyjs()).replace("/* DATA */", data).encode("utf-8")
