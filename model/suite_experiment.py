"""Training helpers for the yearly-suite experiment in model.ipynb."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge, lasso_path
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn


EXAMS = ('Individual_Exam', 'Team_Exam', 'Topic_1', 'Topic_2', 'Topic_3')
OPTION_COLS = ['optionLengthCv', 'stemOptionOverlapMean', 'stemOptionOverlapCV', 'optionHomogeneity']
LASSO_GRID = np.logspace(-5, 0, 81)[::-1]
RIDGE_GRID = np.logspace(-3, 5, 41)


def draw_suite(groups, seed):
    """Draw one family uniformly from every year and exam, using sorted candidates."""
    rng = np.random.default_rng(seed)
    families = sorted(groups.unique())
    selected = []
    for year in sorted({g.split('|')[0] for g in families}):
        for exam in EXAMS:
            candidates = [g for g in families if g.startswith(f'{year}|{exam}|')]
            if not candidates:
                raise ValueError(f'No family available in {year} {exam}')
            selected.append(rng.choice(candidates, size=1, replace=False)[0])
    return selected


def family_sample(groups, rng):
    """Remove whole families in random order until at least 15% of questions are out."""
    order = rng.permutation(sorted(groups.unique()))
    counts = groups.value_counts().loc[order].cumsum()
    stop = counts.searchsorted(np.ceil(0.15 * len(groups))) + 1
    return groups.index[~groups.isin(order[:stop])]


def family_folds(groups, seed):
    splitter = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for fit, val in splitter.split(groups, groups=groups):
        assert set(groups.iloc[fit]).isdisjoint(groups.iloc[val])
        yield groups.index[fit], groups.index[val]


def prepare(X, y):
    """Fit one transform and preserve feature names for consistent model inputs."""
    assert X.index.equals(y.index)
    prep = make_pipeline(SimpleImputer(strategy='mean', keep_empty_features=True), StandardScaler())
    Z = pd.DataFrame(prep.fit_transform(X), index=X.index, columns=X.columns)
    return prep, Z


def transform(prep, X):
    return pd.DataFrame(prep.transform(X), index=X.index, columns=X.columns)


def tune_lasso(X, y, groups, seed):
    """Evaluate the regularization path with a fresh transform in every family fold."""
    errors = []
    for fit, val in family_folds(groups, seed):
        prep, Z = prepare(X.loc[fit], y.loc[fit])
        # lasso_path has no intercept. StandardScaler centers X, so center y too.
        mean = y.loc[fit].mean()
        alphas, coefs, _ = lasso_path(
            Z.to_numpy(), y.loc[fit].to_numpy() - mean, alphas=LASSO_GRID, max_iter=100_000,
        )
        predictions = prep.transform(X.loc[val]) @ coefs + mean
        errors.append(np.mean((y.loc[val].to_numpy()[:, None] - predictions) ** 2, axis=0))
    return float(alphas[np.argmin(np.mean(errors, axis=0))])


def fit_lasso(Z, y, alpha):
    model = Lasso(alpha=alpha, max_iter=100_000).fit(Z, y)
    coefficients = pd.Series(model.coef_, index=Z.columns)
    return model, coefficients


@dataclass
class Selection:
    names: dict
    coefficients: pd.Series
    frequency: pd.Series
    draws: pd.DataFrame
    resample_support: pd.DataFrame
    alphas: dict
    lasso: Lasso
    prep: object
    Z: pd.DataFrame


def select_features(X, y, groups, *, seed, cv_seed, draws, threshold):
    """All inputs are restricted to the current training partition."""
    assert X.index.is_unique and X.index.equals(y.index) and X.index.equals(groups.index)
    prep, Z = prepare(X, y)
    alpha = tune_lasso(X, y, groups, cv_seed)
    lasso, coefficients = fit_lasso(Z, y, alpha)
    alphas = {'Suite training': alpha}
    selected = coefficients[coefficients.ne(0)].sort_values(key=abs, ascending=False).index.tolist()

    # Three distinct, training-only draws for the strict intersection.
    ids = X.index.sort_values()
    question_out = np.random.default_rng(seed).choice(ids, size=int(np.ceil(.15 * len(ids))), replace=False)
    samples = {
        'Question': X.index[~X.index.isin(question_out)],
        'Family': family_sample(groups, np.random.default_rng(seed + 1)),
        'Suite': X.index[~groups.isin(draw_suite(groups, seed + 2))],
    }
    supports = {}
    for i, (kind, keep) in enumerate(samples.items(), 1):
        alphas[kind] = tune_lasso(X.loc[keep], y.loc[keep], groups.loc[keep], cv_seed + i)
        _, sample_Z = prepare(X.loc[keep], y.loc[keep])
        _, coef = fit_lasso(sample_Z, y.loc[keep], alphas[kind])
        supports[kind] = coef.ne(0)
    supports = pd.DataFrame(supports)

    # Hold the training partition's tuned penalty fixed to measure sensitivity to family draws.
    rng = np.random.default_rng(seed + 3)
    binary = []
    for _ in range(draws):
        keep = family_sample(groups, rng)
        _, sample_Z = prepare(X.loc[keep], y.loc[keep])
        _, coef = fit_lasso(sample_Z, y.loc[keep], alpha)
        binary.append(coef.ne(0))
    selections = pd.DataFrame(binary, index=pd.RangeIndex(1, draws + 1, name='Draw'))
    frequency = selections.mean().rename('Selection frequency')
    names = {
        'All': list(X.columns),
        'Suite LASSO': selected,
        'Intersection': list(X.columns[supports.all(axis=1)]),
        'Stable': list(X.columns[frequency.ge(threshold)]),
    }
    if not all(names.values()):
        raise ValueError('An empty feature set was selected. Inspect training-only selection frequencies.')
    return Selection(names, coefficients, frequency, selections, supports, alphas, lasso, prep, Z)


@dataclass
class Fold:
    selection: Selection
    validation: pd.DataFrame
    y_fit: pd.Series
    y_val: pd.Series

    def arrays(self, feature_set):
        cols = self.selection.names[feature_set]
        return (self.selection.Z[cols].to_numpy(), self.y_fit.to_numpy(),
                self.validation[cols].to_numpy(), self.y_val.to_numpy())


def build_folds(X, y, groups, *, seed, cv_seed, draws, threshold):
    folds = []
    for k, (fit, val) in enumerate(family_folds(groups, cv_seed), 1):
        selection = select_features(
            X.loc[fit], y.loc[fit], groups.loc[fit], seed=seed + 100 * k,
            cv_seed=cv_seed + k, draws=draws, threshold=threshold,
        )
        folds.append(Fold(selection, transform(selection.prep, X.loc[val]), y.loc[fit], y.loc[val]))
    return folds


def fit_linear(selection, y, folds):
    """Tune Ridge by pooled family-validation MSE. OLS uses the identical matrices."""
    models = {}
    for name, cols in selection.names.items():
        sse = np.zeros(len(RIDGE_GRID))
        for fold in folds:
            x, target, val, observed = fold.arrays(name)
            for i, penalty in enumerate(RIDGE_GRID):
                predicted = Ridge(alpha=penalty).fit(x, target).predict(val)
                sse[i] += np.square(predicted - observed).sum()
        Z = selection.Z[cols]
        models[name, 'Ridge'] = Ridge(alpha=RIDGE_GRID[sse.argmin()]).fit(Z, y)
        models[name, 'OLS'] = LinearRegression().fit(Z, y)
    return models


# name, hidden widths, activation, dropout probability, bounded output
DESIGNS = [
    ('16 ReLU', (16,), nn.ReLU, 0, True),
    ('32 ReLU', (32,), nn.ReLU, 0, True),
    ('32-16 ReLU + dropout', (32, 16), nn.ReLU, .1, True),
    ('32-16 Tanh + dropout', (32, 16), nn.Tanh, .1, True),
    ('32-16 ReLU, linear output', (32, 16), nn.ReLU, .1, False),
]


def tensor(values):
    return torch.tensor(np.asarray(values), dtype=torch.float32)


def train_nn(design, x, y, seed, epochs, validation=None, patience=100):
    """Full-batch training. During tuning, keep the best validation SSE and epoch."""
    torch.manual_seed(seed)
    _, hidden, activation, dropout, bounded = design
    width, layers = x.shape[1], []
    for size in hidden:
        layers.extend([nn.Linear(width, size), activation()])
        if dropout:
            layers.append(nn.Dropout(dropout))
        width = size
    layers.append(nn.Linear(width, 1))
    if bounded:
        layers.append(nn.Sigmoid())
    model = nn.Sequential(*layers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    loss = nn.MSELoss()
    best_mse, best_epoch = np.inf, 0
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        error = loss(model(x).flatten(), y)
        error.backward()
        optimizer.step()
        if validation is not None:
            model.eval()
            with torch.no_grad():
                mse = loss(model(validation[0]).flatten(), validation[1]).item()
            if mse < best_mse - 1e-7:
                best_mse, best_epoch = mse, epoch
            if epoch - best_epoch >= patience:
                break
    if validation is None:
        return model.eval()
    if not np.isfinite(best_mse):
        raise RuntimeError('No finite validation loss')
    return best_mse * len(validation[1]), best_epoch


def fit_networks(selection, y, folds, seeds, max_epochs=1500):
    """Select each architecture and refit duration using training families only."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models, records, tuning = {}, [], []
    for name, cols in selection.names.items():
        batches = [tuple(map(tensor, f.arrays(name))) for f in folds]
        choices = []
        for design in DESIGNS:
            rmse, epochs = [], []
            for seed in seeds:
                sse = 0.
                for k, (x, target, val, observed) in enumerate(batches, 1):
                    error, epoch = train_nn(design, x, target, seed, max_epochs, (val, observed))
                    records.append((name, design[0], seed, k, epoch, error, len(observed)))
                    sse += error
                    epochs.append(epoch)
                rmse.append(np.sqrt(sse / len(y)))
            choices.append((np.mean(rmse), int(np.median(epochs)), design))
        score, duration, winner = min(choices, key=lambda choice: choice[0])
        tuning.append((name, winner[0], duration, score))
        models[name, 'NN'] = train_nn(winner, tensor(selection.Z[cols]), tensor(y), seeds[0], duration)
        print(f'{name} | {winner[0]} | {duration} epochs | tuning RMSE {score:.4f}', flush=True)
    details = pd.DataFrame(records, columns=['Inputs', 'Design', 'Seed', 'Fold', 'Epoch', 'SSE', 'Rows'])
    winners = pd.DataFrame(tuning, columns=['Inputs', 'Design', 'Epochs', 'Tuning RMSE']).set_index('Inputs')
    return models, winners, details
