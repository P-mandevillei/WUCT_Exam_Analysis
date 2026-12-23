"""Reader-facing comparison of the two neural networks."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from design import COLORS, THRESHOLDS, difficulty_slider, hero, interpretations, plot
from pipeline import ROOT

RESULTS = ROOT / "model/results"
models = list(COLORS)
years = pd.read_csv(RESULTS / "year_holdouts/summary.csv", index_col="model").loc[models]
draws = pd.read_csv(RESULTS / "repeated_suites/summary.csv", index_col="model").loc[models]
original = pd.read_csv(RESULTS / "final_nn/metrics.csv").query("role == 'analysis' and split == 'test'")
original = original.set_index("model").loc[["suite_nn", "rf10_nn"], "R2"]
original.index = models

hero("CHEMISTRY EDUCATION   /   2024–2026", "How hard is a chemistry question?",
     "We studied 672 scored questions from 15 chemistry tournament exams. Two models estimate "
     "the share of points students will earn on each question, including partial credit.")

with st.container():
    st.header("How well did the models predict scores?")
    st.write("Suite NN used 42 features and performed best on average. RF10 NN used just eight "
             "and came close. Both missed the actual class average by about **14 percentage points** "
             "per question when tested on whole years.")
    left, right = st.columns([2, 1], gap="large")
    with left:
        view = st.segmented_control("Compare R² by test", ["Overview", "By year", "All 999 draws"],
                                    default="Overview", selection_mode="single")
        fig = go.Figure()
        for name, color in COLORS.items():
            if view == "All 999 draws":
                values = pd.read_csv(RESULTS / "repeated_suites/r2.csv", usecols=[name])[name]
                fig.add_histogram(x=values, name=name, marker_color=color, opacity=.72,
                                  xbins=dict(start=-.4, end=.7, size=.04),
                                  hovertemplate="R² %{x}<br>%{y} draws<extra>%{fullData.name}</extra>")
                fig.update_layout(barmode="overlay")
                fig.update_xaxes(title="R² on each test set")
                fig.update_yaxes(title="Draws")
            else:
                if view == "By year":
                    labels = ["2024", "2025", "2026"]
                    values = years.loc[name, labels]
                else:
                    labels = ["999 random<br>draws", "3 whole<br>years"]
                    values = [draws.loc[name, "mean"], years.loc[name, "mean_R2"]]
                fig.add_bar(x=labels, y=values, name=name, marker_color=color,
                            texttemplate="%{y:.4f}", textposition="outside", cliponaxis=False,
                            hovertemplate="%{x}<br>R² %{y:.4f}<extra>%{fullData.name}</extra>")
                fig.update_yaxes(title="R²", range=[0, .32])
                fig.update_xaxes(type="category", showgrid=False)
                fig.update_layout(bargap=.28, bargroupgap=.08)
        plot(fig, 310)
    with right:
        st.subheader("Reading the chart")
        st.write("Higher R² means the model explains more of the differences in scores. "
                 "An R² of 0.25 means about a quarter of the variation was explained.")
        if view == "By year":
            st.write("Each test withheld all five exams from one year. Only the 2026 test used "
                     "exclusively earlier years for training.")
        elif view == "All 999 draws":
            st.write("Each draw held out whole problems with their subparts. Negative R² means "
                     "the model did worse than guessing that test set’s mean.")
        else:
            st.write("The first group averages 999 tests with different problems held out. "
                     "The second averages three tests, each holding out a whole year.")
    with st.expander("Test design and detailed R² results"):
        st.write("For each random draw, one problem family from every exam was held out. "
                 "The same 95 families recur across draws. The middle 95% describes variation "
                 "between draws. It cannot tell us the range to expect on a new exam.")
        summary = pd.DataFrame({
            "Random mean": draws["mean"], "Median": draws["50%"], "SD": draws["std"],
            "2.5%": draws["2.5%"], "97.5%": draws["97.5%"], "Original": original})
        st.table(summary.style.format("{:.4f}"))
        st.write("The annual mean weights each year equally. Pooled R² compares all 672 held-out "
                 "predictions against one overall mean.")
        st.table(years[["2024", "2025", "2026", "mean_R2", "pooled_R2"]].rename(
            columns={"mean_R2": "Annual mean", "pooled_R2": "Pooled"}).style.format("{:.4f}"))
        st.caption("Feature selection and tuning had already used material from all three years. "
                   "These tests may overstate performance on a new competition.")

st.divider()
with st.container():
    st.header("Can we trust a difficulty label?")
    st.write("Both models lean toward **medium**. On whole years, Suite NN labeled 485 of 672 "
             "questions medium. Of those, 114 were actually hard and 103 were easy.")
    st.caption("Published study cutoffs · " + THRESHOLDS)
    stats = pd.read_csv(RESULTS / "score_categories/summary.csv")
    annual = pd.read_csv(RESULTS / "score_categories/years_metrics.csv")
    choices = {"999 random draws": "suites", "3 whole years": "years"}
    test = st.selectbox("Test set", [*choices, "2024", "2025", "2026"], index=1)
    subset = stats[stats.dataset == choices[test]] if test in choices else annual[annual.test_year == int(test)]
    table = subset.set_index("model").loc[models, ["accuracy", "macro_precision", "macro_recall",
                                                 "macro_f1", "ordinal_auc"]]
    table.columns = ["Accuracy", "Macro precision", "Macro recall", "Macro F1", "Ordinal ROC-AUC"]
    table.index.name = None
    st.table(table.style.format("{:.4f}").format("{:.2%}", subset=["Accuracy"]))
    with st.expander("What do these statistics mean?"):
        st.write("**Accuracy** counts correct labels. Always guessing medium would average 50.99% "
                 "across years. **Precision** asks how often a label is correct when predicted. "
                 "**Recall** asks how many of the actual questions in that category the model finds.")
        st.write("**F1** combines precision and recall. Macro scores give each category equal weight. "
                 "**Ordinal ROC-AUC** measures ranking across the two cutoffs. A value of 0.5 means "
                 "chance ranking and 1 means perfect ranking.")

st.divider()
with st.container():
    st.header("Which questions should I review?")
    st.write("Try **43% for Suite NN** or **44% for RF10 NN** as the lower boundary. "
             "Moving it up catches more difficult questions and adds more to the review list.")
    low, high = difficulty_slider("study")
    held = pd.read_csv(RESULTS / "year_holdouts/predictions.csv")
    hard = held.observed <= .30
    st.write(f"Across the three held-out years, **{hard.sum()} of {len(held)} questions** "
             "were hard by the study definition. Students earned 30% or less on those questions.")
    comparison = []
    for model in models:
        flagged = held[model] <= low
        easy = held[model] > high
        hits = (flagged & hard).sum()
        comparison.append({"Model": model, "Hard": flagged.sum(), "Medium": (~flagged & ~easy).sum(),
                           "Easy": easy.sum(), "Hard questions found": f"{hits} of {hard.sum()} ({hits / hard.sum():.1%})",
                           "False alarms": (flagged & ~hard).sum()})
    st.dataframe(pd.DataFrame(comparison), hide_index=True)
    st.caption("The slider changes predicted labels on all pages. The observed scores and published "
               "study results above stay fixed. Only the lower boundary affects the review list.")
    with st.expander("How were the suggested cutoffs chosen?"):
        st.write("For spotting hard questions, mean annual ROC-AUC was 0.713 for Suite NN and "
                 "0.698 for RF10 NN. This measures how well scores rank questions by difficulty. "
                 "Choosing a review threshold also requires deciding how many false alarms to accept.")
        st.write("We pooled the 672 whole-year predictions and looked for the largest gap between "
                 "the percentage of hard questions flagged and the percentage of other questions "
                 "flagged (Youden’s J). The peaks were near 42.74% and 44.02%. These exploratory "
                 "cutoffs still need testing on a new exam.")

st.divider()
with st.container():
    st.header("Which features mattered most?")
    st.write("Both models tended to predict lower scores when students had to explain an observation, "
             "read a longer question or use several chemical relationships.")
    selected = st.radio("Study model", models, horizontal=True)
    info = interpretations(selected)
    labels, fields, shifts, meanings, notes = zip(*info)
    fig = go.Figure(go.Bar(x=list(map(float, shifts)), y=labels, orientation="h",
        marker_color=COLORS[selected], text=shifts, textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>%{x:.3f} percentage points<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(range=[0, 4.8], title="Average size of score change (percentage points)")
    plot(fig, height=90 + 35 * len(labels))
    feature = st.selectbox("Explore a feature", labels)
    index = labels.index(feature)
    st.write(meanings[index])
    st.write(notes[index])
    st.caption("Bars show mean absolute SHAP across 999 test sets, counting shifts in either direction. "
               "The interpretation comes from the original 116 questions. These associations cannot "
               "show that editing a feature will cause scores to change.")

st.divider()
st.subheader("Review a draft exam")
st.write("Use the scores to prioritize questions for a second reader. Check the chemistry and "
         "pilot the questions before using the labels to balance an exam.")
a, b = st.columns(2)
a.page_link("suite.py", label="Suite NN · 42 features", icon=":material/science:")
b.page_link("rf10.py", label="RF10 NN · 8 features", icon=":material/bolt:")
