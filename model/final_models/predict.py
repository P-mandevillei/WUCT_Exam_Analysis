"""Load frozen WUCT networks without importing the training code or data."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
MODELS = ('suite_nn', 'rf10_nn')
ROLES = ('deployment', 'analysis')

# Only these source categories contribute one-hot columns to the two frozen networks.
CATEGORIES = {
    'responseFormat': ('constructed', 'mixed', 'selected'),
    'interconnectedness': ('0', '1', '2'),
    'cognitiveProcessType': ('cp1Remember', 'cp2Understand', 'cp3Apply', 'cp4Analyze', 'cp5Evaluate'),
    'exam_type': ('Individual_Exam', 'Team_Exam', 'Topic_Exam'),
}


def encode(frame, features):
    """Accept organized WUCT fields or already encoded, unscaled numeric columns."""
    if not frame.columns.is_unique:
        raise ValueError('Input columns must be unique')
    data = frame.copy()
    for field, levels in CATEGORIES.items():
        required = [level for level in levels if f'{field}_{level}' in features]
        if not required or all(f'{field}_{level}' in data for level in required):
            continue
        if field == 'exam_type' and field not in data and 'qid' in data:
            data[field] = data.qid.astype('string').str.extract(r'^\d{4}-([^-]+)-', expand=False)
        if field not in data:
            raise ValueError(f'Missing {field} or its required indicator columns')
        values = data[field].astype('string')
        if field == 'exam_type':
            values = values.replace({'Topic_1': 'Topic_Exam', 'Topic_2': 'Topic_Exam', 'Topic_3': 'Topic_Exam'})
        if field == 'interconnectedness':
            values = values.str.replace(r'\.0$', '', regex=True)
        if not values.isin(levels).all():
            raise ValueError(f'Unknown or missing {field}. Expected one of {levels}')
        for level in required:
            data[f'{field}_{level}'] = values.eq(level).astype(float)
    missing = sorted(set(features) - set(data))
    if missing:
        raise ValueError(f'Missing predictors: {missing}')
    x = data[features].to_numpy(dtype=np.float64, na_value=np.nan)
    if np.isinf(x).any():
        raise ValueError('Infinite predictor value')
    return x


class FrozenNN:
    """The network consumes standardized tensors. predict() handles the whole transform."""

    def __init__(self, checkpoint):
        self.config = checkpoint['config']
        self.features = self.config['features']
        self.impute = checkpoint['impute'].numpy()
        self.center = checkpoint['center'].numpy()
        self.scale = checkpoint['scale'].numpy()
        # Building the layers should not perturb the caller's random state.
        with torch.random.fork_rng(devices=[]):
            self.network = nn.Sequential(
                nn.Linear(len(self.features), 32), nn.Tanh(), nn.Dropout(.1),
                nn.Linear(32, 16), nn.Tanh(), nn.Dropout(.1), nn.Linear(16, 1), nn.Sigmoid(),
            ).float()
        self.network.load_state_dict(checkpoint['state_dict'], strict=True)
        self.network.eval().requires_grad_(False)

    def transform(self, frame):
        x = encode(frame, self.features)
        z = (np.where(np.isnan(x), self.impute, x) - self.center) / self.scale
        return torch.tensor(z, dtype=torch.float32)

    @torch.inference_mode()
    def predict(self, frame):
        values = self.network(self.transform(frame)).flatten().numpy()
        return pd.Series(values, index=frame.index, name='predicted_normalized_average_score')


def load_model(name, role='deployment', root=ROOT):
    """Verify the published artifact and load on CPU. Analysis requires an explicit role."""
    if name not in MODELS or role not in ROLES:
        raise ValueError(f'Unknown model or role: {name}, {role}')
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf8'))
    key = f'{role}/{name}.pt'
    payload = (root / key).read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest['artifacts'][key]['sha256']:
        raise ValueError(f'Checksum mismatch for {key}')
    ckpt = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
    config = ckpt['config']
    if (config['name'], config['role'], config['version']) != (name, role, 1):
        raise ValueError(f'Unexpected checkpoint metadata in {key}')
    return FrozenNN(ckpt)


def main():
    parser = argparse.ArgumentParser(description='Score a WUCT feature CSV using a frozen network.')
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--role', choices=ROLES, default='deployment')
    args = parser.parse_args()
    frame = pd.read_csv(args.input, float_precision='round_trip')
    predictions = load_model(args.model, args.role).predict(frame).to_frame()
    if 'qid' in frame:
        predictions.insert(0, 'qid', frame.qid)
    predictions.to_csv(args.output, index=False, mode='x')


if __name__ == '__main__':
    main()
