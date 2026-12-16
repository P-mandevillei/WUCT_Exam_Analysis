"""Interactive exam summary and signed, grouped explanations."""
import re
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from design import BANDS, TEAL, RUST, difficulty_slider, interpretations, plot
from pipeline import ROOT, csv_bytes

LABELS = {
    "allNoneAbove": "No all/none option (flag)", "numericOrder": "Ordered numbers (flag)",
    "standaloneStem": "Self-contained stem (flag)", "cognitiveProcessType": "Thinking required",
    "infoLoadWords": "Earlier text tokens", "infoLoadNonWords": "Earlier images",
    "eqpPhysicalProperties": "Physical properties", "eqpInteraction": "Particle interactions",
    "eqpParticle": "Particles", "ktBConceptual": "Conceptual knowledge",
    "logicTwist": "Contradiction or missing data", "interconnectedness": "Dependence on earlier parts",
    "schrodingerAndParticleInABox": "Schrödinger and particle in a box",
}
FLAGS = {"allNoneAbove": "allNoneAboveFalse", "numericOrder": "numericOrderTrue",
         "standaloneStem": "standaloneStemTrue"}


def display_value(value):
    if pd.isna(value):
        return "Missing"
    if str(value) in ("True", "False"):
        return "Yes" if value else "No"
    if isinstance(value, str):
        return re.sub(r"^cp\d", "", value).replace("_", " ")
    return f"{value:.4g}"


def feature_table(features, effects, name):
    title = "Suite NN" if name == "suite_nn" else "RF10 NN"
    names = {field: label for label, field, *_ in interpretations(title)}
    names.update(LABELS)
    dictionary = pd.read_csv(ROOT / "features/DataDictionary.csv")
    definitions = dictionary.groupby("VariableName").Definition.apply(" ".join).to_dict()
    definitions.update({
        "exam_type": "The individual exam is distinguished from team and topic exams.",
        "nWords": "spaCy token count for the transcribed stem after removing images and equations. "
                  "Includes punctuation and any choices embedded in the stem.",
        "numericOrder": "Yes when comparable numeric choices are in ascending or descending order.",
        "standaloneStem": "Yes when a selection task can be understood without reading the options.",
        "allNoneAbove": "Yes when choices are present and none means ‘all’ or ‘none of the above’.",
    })
    rows = []
    for field, effect in effects.items():
        label = names.get(field) or re.sub(r"([A-Z])", r" \1", field.removeprefix("resDemand")).strip().capitalize()
        value = features[FLAGS.get(field, field)]
        rows.append({"Feature": label, "Value": display_value(value), "Shift": 100 * effect,
                     "Definition": definitions.get(field, field)})
    return pd.DataFrame(rows).sort_values("Shift", key=abs, ascending=False)


def render(rows, features, name):
    from inference import predict, explain
    with st.container(border=True):
        st.subheader("Difficulty labels")
        limits = difficulty_slider(name)
        tip = 43 if name == "suite_nn" else 44
        st.caption(f"To screen for hard questions, try {tip}% as the lower boundary. "
                   "Changing labels leaves predicted scores unchanged.")
    scores = predict(features, name, limits)
    parts = pd.DataFrame(rows).set_index("qid").loc[scores.qid].reset_index()
    parts["Average"] = scores.average.to_numpy()
    parts["Category"] = scores.category.to_numpy()
    parts["Points"] = parts.Average * parts.total_point
    average = parts.Points.sum() / parts.total_point.sum()
    with st.container(border=True):
        st.header("Predicted scores")
        a, b, c = st.columns(3)
        a.metric("Exam average", f"{average:.1%}")
        b.metric("Expected points", f"{parts.Points.sum():.1f} / {parts.total_point.sum():g}")
        c.metric("Scored parts", len(parts))
        st.caption("The exam average weights each part by its available points. Categories apply "
                   "to individual parts using unrounded scores.")
        ordered = st.toggle("Show hardest first")
        chart = parts.sort_values("Average") if ordered else parts
        fig = go.Figure()
        for band, color in BANDS.items():
            subset = chart[chart.Category == band]
            fig.add_bar(x=subset.canonical_name, y=subset.Average, name=band, marker_color=color,
                        hovertemplate="Part %{x} · %{y:.2%}<extra>%{fullData.name}</extra>")
        fig.update_layout(barmode="stack", bargap=.22)
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=chart.canonical_name.tolist(),
                         showgrid=False, title="Question part")
        fig.update_yaxes(tickformat=".0%", range=[0, 1], title="Average score")
        for boundary in limits:
            fig.add_hline(y=boundary, line_dash="dot", line_color="#8C9AA5")
        plot(fig)
        with st.expander("All question scores"):
            st.dataframe(chart[["canonical_name", "Average", "Category", "Points", "total_point", "stem"]]
                         .rename(columns={"canonical_name": "Part", "total_point": "Available", "stem": "Question"})
                         .style.format({"Average": "{:.2%}", "Points": "{:.2f}"}), hide_index=True)
        left, right = st.columns(2)
        left.download_button("Questions CSV", csv_bytes(rows), "questions.csv", "text/csv",
                             icon=":material/download:", on_click="ignore")
        export = features.merge(scores, on="qid").assign(hard_max=limits[0], medium_max=limits[1])
        right.download_button("Features and predictions CSV", csv_bytes(export),
                              f"{name}_features.csv", "text/csv", icon=":material/download:", on_click="ignore")

    with st.container(border=True):
        st.header("Why this prediction?")
        options = {r.qid: f"Part {r.canonical_name}   ·   {r.Average:.2%}   ·   {r.Category}"
                   for r in chart.itertuples()}
        chosen = st.selectbox("Question", list(options), format_func=options.get)
        row = parts[parts.qid == chosen].iloc[0]
        st.text(row.stem)
        with st.expander("Shared context and answer key"):
            for q in rows:
                if q["qid"] == chosen:
                    break
                if q["name_level_1"] == row.name_level_1:
                    st.text(f"{q['canonical_name']}   {q['stem']}")
            st.text(row.key_complete or "No solution supplied.")
        selected = features[features.qid == chosen]
        effects, base = explain(selected, name)
        table = feature_table(selected.iloc[0], effects, name)
        st.write(f"The model starts at **{base:.1%}**, its mean prediction on the 556 reference questions. "
                 f"Together, the features shift that score by **{100*(row.Average-base):+.2f} percentage "
                 f"points** to **{row.Average:.2%}**.")
        st.caption("Teal raises the estimate. Orange lowers it. These approximate SHAP contributions "
                   "describe the model’s reasoning and cannot establish cause and effect.")
        sample = table.head(10)
        fig = go.Figure(go.Bar(x=sample.Shift, y=sample.Feature, orientation="h",
            marker_color=[TEAL if v > 0 else RUST for v in sample.Shift],
            text=[f"{v:+.2f}" for v in sample.Shift], textposition="outside",
            customdata=sample.Value,
            hovertemplate="%{y} · %{customdata}<br>%{x:+.3f} percentage points<extra></extra>"))
        width = max(abs(sample.Shift).max() * 1.35, .1)
        fig.update_xaxes(range=[-width, width], title="Change in average score (percentage points)",
                         zeroline=True, zerolinecolor="#8293A1")
        fig.update_yaxes(autorange="reversed", showgrid=False)
        plot(fig, 80 + 34 * len(sample))
        st.subheader(f"All {len(table)} feature values")
        st.dataframe(table.style.format({"Shift": "{:+.3f}"}), hide_index=True,
                     column_config={"Definition": st.column_config.TextColumn(width="large"),
                                    "Shift": "Shift (pp)"})
        if name == "suite_nn":
            st.caption("Choice flags read No when the condition is false or no choices apply.")
