"""Use release checkpoints and the study's paired-permutation SHAP implementation."""
import sys
from functools import lru_cache

import pandas as pd

from pipeline import ROOT

MODEL = ROOT / "model"
# Study scripts use imports relative to the model directory.
if str(MODEL) not in sys.path:
    sys.path.insert(0, str(MODEL))
from final_models.predict import load_model

network = lru_cache(maxsize=2)(load_model)


def category(score, limits=(.30, .60)):
    low, high = limits
    return "Hard" if score <= low else "Medium" if score <= high else "Easy"


def predict(features, name, limits=(.30, .60)):
    result = features[["qid"]].copy()
    result["average"] = network(name).predict(features)
    result["category"] = result.average.map(lambda value: category(value, limits))
    return result


@lru_cache(maxsize=2)
def reference(name):
    model = network(name)
    train = pd.read_csv(MODEL / "data/train.csv", float_precision="round_trip")
    groups = pd.read_csv(MODEL / "data/predictors.csv", index_col="predictor").permutation_bundle
    return model.transform(train), groups.loc[model.features]


def explain(row, name):
    from shap_audit import grouped_shap, SEED
    model = network(name)
    background, groups = reference(name)
    shifts, baseline = grouped_shap(model.network, model.transform(row), background, groups, SEED)
    return shifts.iloc[0], baseline


def example(name):
    """A real historical exam, using saved annotations instead of another AI call."""
    from scoring import flatten
    import json
    path = ROOT / "data/2024/json/2024_Individual_Exam_Key.json"
    rows = flatten(json.loads(path.read_text(encoding="utf-8-sig")), 2024, "Individual_Exam")
    features = pd.read_csv(ROOT / "features/features_organized/features.csv", index_col="qid",
                           float_precision="round_trip")
    features = features.loc[[r["qid"] for r in rows if r["is_scored"]]].reset_index()
    features["exam_type"] = "Individual_Exam"
    _, groups = reference(name)
    cols = list(dict.fromkeys(c if c in features else group for c, group in groups.items()))
    return rows, features[["qid", *cols]]
