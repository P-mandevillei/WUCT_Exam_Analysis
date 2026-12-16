"""Offline parity and UI checks. Run uv run python -m unittest discover -s deploy."""
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from inference import category, predict, explain
from pipeline import ROOT, annotate, check_exam, csv_bytes, extraction_prompt
from providers import Client, DEFAULTS, ProviderError
from rubric import FLAGS, prompt
from scoring import flatten, score

MODELS = ("suite_nn", "rf10_nn")
DATA = ROOT / "features/features_save"
EXAM = [{"part": "1", "stem": "What is the molar mass of $H_2O$?", "total_point": 2}]
ANSWER = dict(qid="draft-Team_Exam-1", selectionCount=0, requiresConstruction=True,
              numEquations=1, relevantQuestions=[], phenomenonUse=False)


def historic_annotations():
    files = ("selectionCount", "numEquations", "relevantQuestions", "phenomenonUse",
             "interconnectedness", "questionDemands", "solutionOperations", "topics", "representation",
             "logicTwist", "allNoneAbove", "standaloneStem", "alternatives")
    return pd.concat([pd.read_csv(DATA / (file + ".csv"), index_col="qid") for file in files], axis=1)


def response(saved, qid, name):
    a = saved.loc[qid]
    item = dict(qid=qid, selectionCount=int(a.selectionCount), requiresConstruction=bool(a.requiresConstruction),
                numEquations=int(a.numEquations), relevantQuestions=json.loads(a.relevantQuestions),
                phenomenonUse=bool(a.phenomenonUse))
    if name == "suite_nn":
        item.update(interconnectedness=int(a.interconnectedness), cognitiveProcessType=a.cognitiveProcessType,
                    trueFlags=[key for key in FLAGS if a[key]])
        if item["selectionCount"]:
            item.update(numericAlternatives=json.loads(a.numericAlternatives),
                        standaloneStem=bool(a.standaloneStem), allNoneAbove=bool(a.allNoneAbove))
    return item


class Parity(unittest.TestCase):
    def test_historical_pipeline(self):
        saved = historic_annotations()
        expected = pd.read_csv(ROOT / "features/features_organized/features.csv", index_col="qid")
        gold = pd.read_csv(ROOT / "model/results/final_nn/predictions.csv", index_col="qid")
        for name in MODELS:
            tables = []
            for path in sorted((ROOT / "data").glob("20*/json/*.json")):
                exam = json.loads(path.read_text(encoding="utf-8-sig"))
                check_exam(exam)
                rows = flatten(exam, path.stem[:4], path.stem[5:-4])

                def replay(text):
                    ids = json.loads(text.split("\nInput data:\n")[1])["targets"]
                    return {"scores": [response(saved, q, name) for q in ids]}

                client = Mock(generate=replay)
                annotations = annotate(client, rows, name, {}, lambda *_: None)
                tables.append(score(rows, annotations, name))
            table = pd.concat(tables, ignore_index=True).set_index("qid")
            self.assertEqual(table.shape, (673, 42 if name == "suite_nn" else 8))
            for column in table.columns.drop("exam_type", errors="ignore"):
                pd.testing.assert_series_equal(table[column], expected.loc[table.index, column],
                                               check_dtype=False, atol=1e-14, rtol=0)
            inputs = table.loc[gold.index].reset_index()
            actual = predict(inputs, name)
            np.testing.assert_allclose(actual.average, gold["deployment_" + name], rtol=0, atol=1e-7)
            shifts, base = explain(inputs.head(1), name)
            self.assertAlmostEqual(base + shifts.sum(), actual.average.iloc[0], places=6)
            ref = pd.read_csv(ROOT / f"model/results/shap_audit/{name}_deployment.csv", index_col="qid")
            np.testing.assert_allclose(shifts, ref.loc[inputs.qid.iloc[0], shifts.index].astype(float), atol=1e-6)

    def test_validation(self):
        self.assertEqual([category(x, (.43, .67)) for x in [.43, .43001, .67, .67001]],
                         ["Hard", "Medium", "Medium", "Easy"])
        self.assertEqual([category(x) for x in [.3, .30001, .6, .60001]], ["Hard", "Medium", "Medium", "Easy"])
        rows = flatten(EXAM, "draft", "Team_Exam")
        small = prompt(rows, [ANSWER["qid"]], "rf10_nn")
        self.assertFalse(any(flag in small for flag in FLAGS))
        client = Mock()
        client.generate.return_value = {"scores": [dict(ANSWER, relevantQuestions=[ANSWER["qid"]])]}
        with self.assertRaises(ValueError):
            annotate(client, rows, "rf10_nn", {}, lambda *_: None)
        self.assertIn(b"'=1", csv_bytes([{"stem": "=1"}]))

    @patch("providers.requests.request")
    def test_pdf_requests(self, mock):
        payload = json.dumps({"exam": EXAM})
        replies = [
            {"status": "completed", "output": [{"content": [{"type": "output_text", "text": payload}]}]},
            {"stop_reason": "end_turn", "content": [{"type": "text", "text": payload}]},
            {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": payload}]}}]},
        ]
        for (provider, model), reply in zip(DEFAULTS.items(), replies):
            client = Client(provider, model, "private-token")
            mock.return_value = Mock(status_code=200, json=lambda: reply)
            client.verify()
            self.assertEqual(client.generate(extraction_prompt(), b"%PDF-")["exam"], EXAM)
            self.assertNotIn("private-token", str(mock.call_args.kwargs["json"]))
            self.assertIn("JVBERi0=", str(mock.call_args.kwargs["json"]))
            mock.return_value.status_code = 401
            with self.assertRaises(ProviderError):
                client.verify()

    def test_pages(self):
        app = AppTest.from_file(str(ROOT / "deploy/app.py"), default_timeout=120).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("plotly_chart")), 2)
        self.assertNotIn("Original", app.get("plotly_chart")[0].proto.spec)
        app.slider[0].set_range(43, 65).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.dataframe[0].value.iloc[0]["False alarms"], 204)
        self.assertEqual(app.dataframe[0].value.iloc[0]["Hard"], 321)
        for page in ("suite.py", "rf10.py"):
            app.switch_page(page).run()
            self.assertFalse(app.exception)
            app.radio[0].set_value("Worked example").run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.get("plotly_chart")), 2)
            self.assertEqual(len(app.get("download_button")), 2)
            self.assertEqual(tuple(app.slider[0].value), (43, 65))
            self.assertEqual([line["y0"] for line in json.loads(app.get("plotly_chart")[0].proto.spec)
                              ["layout"]["shapes"]], [.43, .65])
        app.slider[0].set_range(45, 45).run()
        self.assertLess(*app.slider[0].value)
        next(b for b in app.button if b.label.startswith("Reset to")).click().run()
        self.assertEqual(tuple(app.slider[0].value), (30, 60))

    @patch("providers.Client.verify")
    @patch("providers.Client.generate")
    def test_upload_to_results(self, generate, verify):
        app = AppTest.from_file(str(ROOT / "deploy/app.py"), default_timeout=120).run()
        extra = dict(qid=ANSWER["qid"], interconnectedness=0, cognitiveProcessType="cp3Apply",
                     trueFlags=[])
        generate.side_effect = [{"exam": EXAM}, {"scores": [ANSWER]}, {"scores": [extra]}]
        app.switch_page("rf10.py").run()
        next(b for b in app.button if b.label == "Connect API").click().run()
        next(t for t in app.text_input if t.label == "API key").input("fake-key")
        next(b for b in app.button if b.label == "Check access and connect").click().run()
        verify.assert_called_once()
        app.file_uploader[0].upload("draft.pdf", b"%PDF-1.7", "application/pdf")
        next(s for s in app.selectbox if s.label == "Exam type").select("Team").run()
        next(b for b in app.button if b.label == "Extract questions").click().run()
        self.assertFalse(app.exception)
        next(b for b in app.button if b.label == "Score features and predict").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 3)
        app.run()
        self.assertEqual(generate.call_count, 2)
        app.switch_page("suite.py").run()
        next(b for b in app.button if b.label == "Score features and predict").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 3)
        self.assertNotIn("numEquations:", generate.call_args.args[0])
        # Simulate opening RF10 after a completed Suite run without a connected client.
        del app.session_state["document"]["runs"]["rf10_nn"]
        del app.session_state["client"]
        app.switch_page("rf10.py").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 3)
        self.assertEqual(generate.call_count, 3)
