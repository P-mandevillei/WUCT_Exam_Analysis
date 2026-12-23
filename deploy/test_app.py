"""Offline parity and UI checks. Run uv run python -m unittest discover -s deploy."""
import io
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from PIL import Image
from streamlit.testing.v1 import AppTest

from inference import category, predict, explain, example
from csv_import import feature_input, question_document, read_csv
from report import html_report
from results import export_features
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
        for provider, reply in zip(("OpenAI (ChatGPT)", "Claude", "Gemini"), replies, strict=True):
            model = DEFAULTS[provider]
            client = Client(provider, model, "private-token")
            mock.return_value = Mock(status_code=200, json=lambda: reply)
            client.verify()
            self.assertEqual(client.generate(extraction_prompt(), b"%PDF-")["exam"], EXAM)
            self.assertNotIn("private-token", str(mock.call_args.kwargs["json"]))
            self.assertIn("JVBERi0=", str(mock.call_args.kwargs["json"]))
            mock.return_value.status_code = 401
            with self.assertRaises(ProviderError):
                client.verify()

    @patch("providers.requests.request")
    def test_chat_providers(self, mock):
        pdf = io.BytesIO()
        pages = [Image.new("RGB", (100, 100), color) for color in ("red", "blue")]
        pages[0].save(pdf, "PDF", save_all=True, append_images=pages[1:])
        for provider, base in [("DeepSeek", "https://api.deepseek.com"),
                               ("Meta", "https://api.meta.ai/v1"),
                               ("Z.ai", "https://api.z.ai/api/paas/v4")]:
            client = Client(provider, DEFAULTS[provider], "private-token")
            reply = Mock(status_code=200)
            mock.return_value = reply
            reply.json.return_value = {"data": [{"id": client.model}]}
            client.verify()
            self.assertEqual(mock.call_args.args[0], "POST" if provider == "Z.ai" else "GET")
            self.assertNotIn("exam", str(mock.call_args.kwargs["json"]))
            choice = {"finish_reason": "stop", "message": {"content": json.dumps({"exam": EXAM})}}
            reply.json.return_value = {"choices": [choice]}
            self.assertEqual(client.generate(extraction_prompt(), pdf.getvalue()), {"exam": EXAM})
            self.assertEqual(mock.call_args.args, ("POST", base + "/chat/completions"))
            self.assertEqual(mock.call_args.kwargs["headers"]["Authorization"], "Bearer private-token")
            body = mock.call_args.kwargs["json"]
            self.assertEqual(body["model"], client.model)
            self.assertNotIn("private-token", str(body))
            parts = body["messages"][-1]["content"]
            if provider == "Meta":
                self.assertTrue(parts[0]["file"]["file_data"].startswith("data:application/pdf;base64,JVBER"))
            else:
                self.assertEqual([part["type"] for part in parts], ["image_url", "image_url", "text"])
                self.assertTrue(parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
                self.assertNotEqual(parts[0], parts[1])
            choice["message"]["content"] = json.dumps({"scores": [ANSWER]})
            self.assertEqual(client.generate("Score features"), {"scores": [ANSWER]})
            self.assertEqual(mock.call_args.kwargs["json"]["messages"][-1]["content"], "Score features")
            choice["finish_reason"] = "length"
            with self.assertRaises(ProviderError):
                client.generate("Score features")
        mock.reset_mock()
        with self.assertRaises(ProviderError):
            client.generate("Transcribe", b"%PDF-broken")
        mock.assert_not_called()
        mock.return_value.json.return_value = {"data": []}
        with self.assertRaises(ProviderError):
            Client("DeepSeek", "missing", "test-key").verify()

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
            self.assertEqual(len(app.get("download_button")), 3)
            self.assertEqual(tuple(app.slider[0].value), (43, 65))
            self.assertEqual([line["y0"] for line in json.loads(app.get("plotly_chart")[0].proto.spec)
                              ["layout"]["shapes"]], [.43, .65])
        app.slider[0].set_range(45, 45).run()
        self.assertLess(*app.slider[0].value)
        next(b for b in app.button if b.label.startswith("Reset to")).click().run()
        self.assertEqual(tuple(app.slider[0].value), (30, 60))

    def test_csv_and_html(self):
        for name in MODELS:
            rows, features = example(name)
            doc = question_document(csv_bytes(rows), "questions.csv")
            self.assertEqual([r["qid"] for r in flatten(doc["exam"], doc["year"], doc["kind"])],
                             [r["qid"] for r in rows])
            limits = (.43, .65)
            scores = predict(features, name, limits)
            parts = pd.DataFrame(rows).set_index("qid").loc[scores.qid].reset_index()
            parts["Average"], parts["Category"] = scores.average, scores.category
            exported = export_features(features, scores, parts, limits)
            exported["average"] = 0
            exported["category"] = "bogus"
            raw = read_csv(csv_bytes(exported.iloc[::-1]))
            restored, inputs = feature_input(raw, name, doc)
            pd.testing.assert_frame_equal(predict(inputs, name, limits), scores)
            legacy, _ = feature_input(read_csv(csv_bytes(features)), name)
            self.assertTrue(pd.isna(legacy[0]["total_point"]))
            with self.assertRaises(ValueError):
                feature_input(raw.iloc[:-1], name, doc)
            with self.assertRaises(ValueError):
                feature_input(raw.drop(columns="nWords"), name)
            parts.loc[0, "stem"] = "</script><script>evil()</script>"
            restored[1]["key_complete"] = "PRIVATE SOLUTION"
            report = html_report(restored, inputs.iloc[:2], parts.iloc[:2], name, limits,
                                 scores.qid.iloc[1]).decode()
            self.assertNotIn("PRIVATE SOLUTION", report)
            self.assertIn("data:image/png;base64,", report)
            self.assertIn("data:font/woff2;base64,", report)
            self.assertIn("--wuct:#255d38", report)
            self.assertNotIn("data:image/jpeg;base64,", report.split("<script>")[0])
            self.assertNotIn("<script>evil()", report)
            data = json.loads(report.split('id="data">')[1].split("</script>")[0])
            self.assertEqual(data["limits"], list(limits))
            self.assertEqual(data["selected"], 1)
            self.assertEqual(len(data["questions"]), 2)
            for question in data["questions"]:
                self.assertAlmostEqual(question["base"] + sum(r[2] for r in question["shifts"])/100,
                                       question["score"], places=6)

    @patch("providers.requests.request", side_effect=AssertionError("Unexpected API call"))
    def test_csv_ui(self, request):
        rows, features = example("rf10_nn")
        app = AppTest.from_file(str(ROOT / "deploy/app.py"), default_timeout=120).run()
        app.switch_page("rf10.py").run()
        app.radio[0].set_value("Import CSV").run()
        app.file_uploader[0].upload("questions.csv", csv_bytes(rows), "text/csv").run()
        next(b for b in app.button if b.label == "Load CSV").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(next(b for b in app.button if b.label == "Score features and predict").disabled)
        next(b for b in app.button if b.label == "Clear exam").click().run()
        app.file_uploader[1].upload("features.csv", csv_bytes(features), "text/csv").run()
        next(b for b in app.button if b.label == "Load CSV").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[1].value, "Unavailable")
        self.assertEqual(len(app.get("download_button")), 2)
        request.assert_not_called()

    @patch("providers.Client.verify")
    @patch("providers.Client.generate")
    def test_upload_to_results(self, generate, verify):
        app = AppTest.from_file(str(ROOT / "deploy/app.py"), default_timeout=120).run()
        extra = dict(qid=ANSWER["qid"], interconnectedness=0, cognitiveProcessType="cp3Apply",
                     trueFlags=[])
        generate.side_effect = [{"exam": EXAM}, {"scores": [ANSWER]}, {"scores": [extra]}]
        app.switch_page("rf10.py").run()
        next(b for b in app.button if b.label == "Connect API").click().run()
        self.assertEqual(next(s for s in app.selectbox if s.label == "Provider").options, list(DEFAULTS))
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
