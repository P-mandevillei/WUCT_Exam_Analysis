"""Shared Streamlit workflow for Suite NN and RF10 NN."""
from copy import deepcopy
import json

import pandas as pd
import streamlit as st

from design import hero
from pipeline import annotate, check_exam, csv_bytes, extraction_prompt
from providers import Client, DEFAULTS, PAGE_IMAGES, ProviderError
from results import render

TYPES = {"Individual": "Individual_Exam", "Team": "Team_Exam", "Topic 1": "Topic_1",
         "Topic 2": "Topic_2", "Topic 3": "Topic_3"}
state = st.session_state


@st.dialog("Connect an AI provider")
def connect():
    st.write("Use your provider’s own API key. The key stays in this Streamlit session. "
             "The access check sends no exam content.")
    provider = st.selectbox("Provider", list(DEFAULTS))
    if provider in PAGE_IMAGES:
        st.caption("The app renders PDF pages locally and sends them as images. "
                   "Use a model that supports multiple images.")
    else:
        st.caption("Choose a model that accepts PDFs directly.")
    if provider == "Z.ai":
        st.info("Checking access sends a short test prompt to Z.ai with an eight-token "
                "output limit. A small API charge may apply.")
    model = st.text_input("API model ID", value=DEFAULTS[provider], key=f"model_{provider}")
    key = st.text_input("API key", type="password", key=f"secret_{provider}", autocomplete="off")
    if st.button("Check access and connect", type="primary"):
        try:
            client = Client(provider, model.strip(), key.strip())
            client.verify()
            state.client = client
            st.rerun()
        except ProviderError as exc:
            st.error(str(exc))


def connection():
    client = state.get("client")
    with st.container(border=True):
        a, b = st.columns([3, 1], vertical_alignment="center")
        if client:
            a.write(f"**{client.provider}** · {client.model}")
            if b.button("Disconnect", width="stretch"):
                del state.client
                st.rerun()
        else:
            a.subheader("API access")
            a.write("Choose OpenAI (ChatGPT), Claude, Gemini, DeepSeek, Meta or Z.ai.")
            if b.button("Connect API", icon=":material/key:", width="stretch"):
                connect()
        document = "images of each PDF page" if client and client.provider in PAGE_IMAGES else "the PDF"
        st.caption(f"Your chosen provider receives {document} when you extract questions and exam text "
                   "when you score features. API charges may apply. Remove student information first.")
    return client


def upload(client):
    with st.container(border=True):
        st.header("Upload one exam")
        st.write("Use a complete exam with point values. An answer key with a scoring rubric "
                 "gives the model more evidence about what earns credit.")
        file = st.file_uploader("Exam PDF", type=["pdf"], max_upload_size=14)
        left, right = st.columns(2)
        kind = left.selectbox("Exam type", list(TYPES), index=None, placeholder="Select exam type")
        year = right.number_input("Year for question IDs", min_value=1900, max_value=2200,
                                  value=None, placeholder="Optional for drafts")
        if st.button("Extract questions", type="primary", disabled=not (client and file and kind)):
            pdf = file.getvalue()
            if b"%PDF-" not in pdf[:1024]:
                st.error("Upload a valid PDF.")
                return
            try:
                with st.spinner("Reading the PDF and separating scored parts…"):
                    payload = client.generate(extraction_prompt(), pdf)
                if not isinstance(payload.get("exam"), list) or not payload["exam"]:
                    raise ProviderError("No exam array was returned. Check the PDF and try again.")
                state.document = dict(file=file.name, year=year or "draft", kind=TYPES[kind],
                                      exam=payload["exam"], runs={}, version=0)
                st.rerun()
            except ProviderError as exc:
                st.error(str(exc))


def edit_parts(doc):
    """Edit the transcription in place without exposing JSON for ordinary corrections."""
    from scoring import flatten
    exam = deepcopy(doc["exam"])
    nodes, records = [], []

    def visit(items, path=()):
        for item in items:
            address = (*path, str(item["part"]))
            nodes.append(item)
            records.append({"Part": " · ".join(address), "Scored": not item.get("children"),
                            "Points": item.get("total_point"), "Question or passage": item["stem"],
                            "Solution": item.get("key_complete", "")})
            visit(item.get("children", []), address)

    try:
        visit(exam)
        data = pd.DataFrame(records)
        data["Points"] = pd.to_numeric(data["Points"], errors="coerce").astype(float)
    except (KeyError, AttributeError, TypeError, ValueError, RecursionError):
        return
    with st.form(f"parts_{doc['version']}"):
        st.caption("Double-click a cell to correct a question, solution or point value. "
                   "Save edits before scoring. Saving clears previous results for this exam.")
        edited = st.data_editor(data, hide_index=True, disabled=["Part", "Scored"],
                                column_config={"Points": st.column_config.NumberColumn(min_value=0.0),
                                               "Question or passage": st.column_config.TextColumn(width="large")},
                                height=min(330, 44 + len(records) * 36))
        if st.form_submit_button("Save edits"):
            for node, record in zip(nodes, edited.to_dict("records")):
                value = record["Points"]
                node["total_point"] = None if pd.isna(value) else value
                node["stem"] = record["Question or passage"] or ""
                if record["Scored"]:
                    node["key_complete"] = record["Solution"] or ""
            try:
                check_exam(exam)
                flatten(exam, doc["year"], doc["kind"])
                doc.update(exam=exam, runs={}, version=doc["version"] + 1)
                st.rerun()
            except (ValueError, TypeError, OverflowError) as exc:
                st.error(str(exc))


def review(doc, storage="document"):
    from scoring import flatten
    with st.container(border=True):
        left, right = st.columns([3, 1], vertical_alignment="center")
        left.subheader("Review extracted questions")
        left.text(f"{doc['file']}  ·  {doc['year']}  ·  {doc['kind'].replace('_', ' ')}")
        if right.button("Clear exam", width="stretch"):
            del state[storage]
            st.rerun()
        rows = None
        try:
            warnings = check_exam(doc["exam"])
            rows = flatten(doc["exam"], doc["year"], doc["kind"])
        except (ValueError, TypeError, OverflowError) as exc:
            st.error(str(exc))
        if rows:
            for message in warnings:
                st.warning(message + " The listed points are retained.")
            scored = [r for r in rows if r["is_scored"]]
            if any(not (r["key_complete"] or r["key_breakdown"]) for r in scored):
                st.warning("Some parts have no key. The AI will estimate solution-dependent features "
                           "from the question alone. Review those estimates carefully.")
            st.write(f"**{len(scored)} scored parts** · {sum(r['total_point'] for r in scored):g} points. "
                     "Check shared passages, equations, answer choices and points before continuing.")
        edit_parts(doc)
        with st.expander("Advanced edits to question structure and rubrics"):
            st.caption("Edit the exam tree below. Replace missing total_point values with the available "
                       "points. Saving changes clears previous feature scores for this exam.")
            with st.form(f"corrections_{doc['version']}"):
                text = st.text_area("Exam JSON", value=json.dumps(doc["exam"], ensure_ascii=False, indent=2),
                                    height=300)
                if st.form_submit_button("Save corrections"):
                    try:
                        exam = json.loads(text)
                        check_exam(exam)
                        flatten(exam, doc["year"], doc["kind"])
                        doc.update(exam=exam, runs={}, version=doc["version"] + 1)
                        st.rerun()
                    except (ValueError, TypeError, OverflowError) as exc:
                        st.error(str(exc))
    return rows


def analyze(client, doc, rows, name):
    from scoring import score
    run = doc["runs"].setdefault(name, {"batches": {}})
    other = doc["runs"].get("rf10_nn" if name == "suite_nn" else "suite_nn", {})
    known = None
    if "features" not in run and "features" in other:
        known = {a["qid"]: a for group in other["batches"].values() for a in group}
        if name == "rf10_nn":
            run["features"] = score(rows, list(known.values()), name)
            run["provider"] = other["provider"] + " (reused from Suite NN without another request)"
        else:
            st.info("The eight RF10 fields are ready. Only the remaining Suite features need scoring.")
    if "features" not in run:
        a, b = st.columns(2)
        a.download_button("Download questions CSV", csv_bytes(rows), "questions.csv", "text/csv",
                          icon=":material/download:", on_click="ignore")
        label = "Resume scoring" if run["batches"] else "Score features and predict"
        if b.button(label, type="primary", disabled=not client):
            status = st.empty()

            def progress(i, total):
                status.info(f"Scoring features with {client.provider} · {i} of {total} parts complete")

            try:
                checked = annotate(client, rows, name, run["batches"], progress, known)
                status.info("Computing text counts, earlier references and model inputs…")
                run["features"] = score(rows, checked, name)
                run["provider"] = f"{client.provider} · {client.model}"
                if known:
                    run["provider"] += f" and RF10 inputs from {other['provider']}"
                st.rerun()
            except (ValueError, ProviderError) as exc:
                status.empty()
                st.error(str(exc))
                st.caption("Your transcription and completed batches are saved in this session. "
                           "Retry the remaining questions or correct the exam above.")
        return
    st.caption(f"Feature scoring used {run['provider']}. Exploring results makes no additional API calls.")
    render(rows, run["features"], name)


def csv_page(name):
    from csv_import import feature_columns, feature_input, question_document, read_csv
    if "csv_exam" not in state:
        with st.container(border=True):
            st.header("Resume from CSV")
            st.write("A **features CSV** runs predictions locally with no API key. Add a matching "
                     "**questions CSV** for shared passages and points, or upload questions alone "
                     "to skip PDF transcription and use AI only for feature scoring.")
            with st.expander("CSV format"):
                st.write("Use the app’s downloads or prepare a UTF-8 CSV for one exam. "
                         "Question rows need qid, stem and total_point. Include shared parent rows. "
                         "For example, use draft-Team_Exam-1 and draft-Team_Exam-1a. "
                         "Solutions and rubric JSON can go in key_complete and key_breakdown.")
                st.write("Required features in addition to qid, one row per scored part")
                st.code(", ".join(feature_columns(name)), language=None, wrap_lines=True)
                st.caption("A Suite NN export also works for RF10 NN. Predictions are recomputed "
                           "using the current slider boundaries.")
            questions = st.file_uploader("Questions CSV", type="csv", max_upload_size=14)
            features = st.file_uploader("Features CSV", type="csv", max_upload_size=14)
            if st.button("Load CSV", type="primary", disabled=not (questions or features)):
                try:
                    doc = question_document(questions.getvalue(), questions.name) if questions else None
                    if features:
                        frame = read_csv(features.getvalue())
                        feature_input(frame, name, doc)
                        state.csv_exam = {"frame": frame, "doc": doc, "file": features.name}
                    else:
                        state.csv_exam = doc
                    st.rerun()
                except (ValueError, OverflowError) as exc:
                    st.error(str(exc))
        return
    saved = state.csv_exam
    if "frame" in saved:
        left, right = st.columns([3, 1])
        left.text(f"Local predictions  ·  {saved['file']}")
        if right.button("Clear CSV", width="stretch"):
            del state.csv_exam
            st.rerun()
        try:
            rows, features = feature_input(saved["frame"], name, saved["doc"])
        except ValueError as exc:
            st.error(str(exc))
            return
        render(rows, features, name, has_questions=saved["doc"] is not None)
    else:
        rows = review(saved, "csv_exam")
        if rows:
            analyze(connection(), saved, rows, name)


def page(name):
    suite = name == "suite_nn"
    hero("EXAM REVIEW   /   " + ("42 FEATURES" if suite else "8 FEATURES"),
         "Suite NN" if suite else "RF10 NN",
         "Review each question’s chemistry, wording and use of earlier information with the full model."
         if suite else "Estimate difficulty with fewer features and a shorter AI scoring prompt.")
    mode = st.radio("Exam source", ["Your exam", "Import CSV", "Worked example"], horizontal=True,
                    label_visibility="collapsed")
    if mode == "Import CSV":
        csv_page(name)
        return
    if mode == "Worked example":
        st.info("2024 Individual Exam · Saved study features. These questions were in the deployment "
                "training data. This example illustrates the workflow and uses no API credits.")
        from inference import example
        render(*example(name), name)
        return
    client = connection()
    if "document" not in state:
        upload(client)
        return
    doc = state.document
    rows = review(doc)
    if rows:
        analyze(client, doc, rows, name)
