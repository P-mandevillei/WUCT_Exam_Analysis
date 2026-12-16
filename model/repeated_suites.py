"""Paired evaluation of six frozen feature/model choices on repeated WUCT suites."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

import feature_selection as fs
import suite_experiment as suite

RESULTS = Path(__file__).resolve().parent / 'results'
OUT = RESULTS / 'repeated_suites'
SEEDS = range(43, 1042)  # Reserve the previously inspected seed 42 for replication.
MODELS = ['Suite XGB', 'GB10 XGB', 'All GB', 'GB43 GB', 'RF10 NN', 'Suite NN']
STRATA = [f'{year}|{exam}' for year in (2024, 2025, 2026) for exam in suite.EXAMS]


def load_data():
    """Restore the original row order before creating new family holdouts."""
    split = pd.read_csv(fs.DATA / 'splits.csv', index_col='qid', dtype=str)
    family = split[['year', 'exam_type', 'name_level_1']].agg('|'.join, axis=1)
    full = pd.concat([pd.read_csv(fs.DATA / f'{part}.csv', index_col='qid',
                                  float_precision='round_trip') for part in ('train', 'test')],
                     verify_integrity=True)
    assert split.index.is_unique and set(full.index) == set(split.index)
    full = full.loc[split.index]
    target = full.pop(fs.TARGET)
    assert full.shape == (672, 132) and family.nunique() == 95 and target.notna().all()
    return full, target, family


def save_draws(family):
    """Stage all family choices and their expanded question IDs before any fitting."""
    OUT.mkdir(parents=True, exist_ok=True)
    draws = pd.DataFrame([suite.draw_suite(family, seed) for seed in SEEDS],
                         index=pd.Index(SEEDS, name='seed'), columns=STRATA)
    draws.to_csv(OUT / 'test_families.csv')
    ids = pd.concat([pd.DataFrame({'seed': seed, 'qid': family.index[family.isin(row)]})
                     for seed, row in draws.iterrows()], ignore_index=True)
    ids.to_csv(OUT / 'test_ids.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})


def read_draws(family):
    """Load both manifests and check every family, stratum and question boundary."""
    draws = pd.read_csv(OUT / 'test_families.csv', index_col='seed')
    ids = pd.read_csv(OUT / 'test_ids.csv.gz')
    assert draws.index.tolist() == list(SEEDS) and draws.columns.tolist() == STRATA
    assert ids.seed.unique().tolist() == list(SEEDS) and not ids.duplicated().any()
    tests = {}
    for seed, rows in ids.groupby('seed'):
        choices = draws.loc[seed].tolist()
        assert [g.rsplit('|', 1)[0] for g in choices] == STRATA
        assert set(choices) == set(family.loc[rows.qid])
        mask = family.isin(choices).to_numpy()
        assert family.index[mask].tolist() == rows.qid.tolist()
        assert family[~mask].nunique() == 80 and family[mask].nunique() == 15
        tests[seed] = mask
    return tests


def frozen_settings(columns):
    membership = pd.read_csv(RESULTS / 'membership.csv')
    flags = membership.pivot(index='predictor', columns='run', values='final').loc[columns]
    names = {name: columns[flags[name].eq(1)].tolist()
             for name in ('Suite', 'GB10', 'All', 'GB43', 'RF10')}
    assert [len(cols) for cols in names.values()] == [43, 9, 132, 43, 10]
    # The original Suite NN ordered columns by decreasing absolute LASSO slope.
    slopes = pd.read_csv(RESULTS / 'coefficients.csv', index_col='predictor',
                         float_precision='round_trip').Suite_LASSO
    names['SuiteNN'] = slopes[slopes.ne(0)].sort_values(key=abs, ascending=False).index.tolist()
    assert set(names['SuiteNN']) == set(names['Suite'])
    xgb_cv = pd.read_csv(RESULTS / 'xgboost' / 'validation.csv', index_col='run')
    nn_cv = pd.read_csv(RESULTS / 'validation.csv', index_col='run')
    xgb_specs = {name: tuple(map(int, xgb_cv.loc[name, ['depth', 'l2', 'rounds']]))
                 for name in ('Suite', 'GB10')}
    nn_specs = {name: (nn_cv.loc[name, 'design'], int(nn_cv.loc[name, 'epochs']))
                for name in ('RF10', 'Suite')}
    return names, xgb_specs, nn_specs


def fit_draw(X, y, test, settings):
    """One split, one fit-only transformer and six fresh regressors."""
    names, xgb_specs, nn_specs = settings
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train_y = y.iloc[~test]
    prep, z = suite.prepare(X.iloc[~test], train_y)
    v = suite.transform(prep, X.iloc[test])
    pred = {}
    for name, (depth, l2, rounds) in xgb_specs.items():
        params = dict(objective='reg:squarederror', eval_metric='rmse', tree_method='hist',
                      max_depth=depth, eta=.03, min_child_weight=5, reg_lambda=l2,
                      subsample=1., colsample_bytree=1., seed=42, nthread=1)
        train = xgb.DMatrix(z[names[name]].to_numpy(), label=train_y, nthread=1)
        valid = xgb.DMatrix(v[names[name]].to_numpy(), nthread=1)
        pred[name+' XGB'] = xgb.train(params, train, num_boost_round=rounds).predict(valid)
    for name in ('All', 'GB43'):
        cols = names[name]
        gb = fs.tree('GB', 42).fit(z[cols], train_y)
        pred[name+' GB'] = gb.predict(v[cols])
    for name, (design, epochs) in nn_specs.items():
        spec = next(d for d in suite.DESIGNS if d[0] == design)
        cols = names['SuiteNN' if name == 'Suite' else name]
        net = suite.train_nn(spec, suite.tensor(z[cols]), suite.tensor(train_y), 42, epochs)
        with torch.no_grad():
            pred[name+' NN'] = net(suite.tensor(v[cols])).flatten().numpy()
    return np.column_stack([pred[m] for m in MODELS])


def check_original(X, y, family, settings):
    """Use the previously stored per-question predictions as a regression test."""
    test = family.isin(suite.draw_suite(family, 42)).to_numpy()
    old = pd.read_csv(RESULTS / 'predictions.csv', index_col='qid', float_precision='round_trip')
    old_xgb = pd.read_csv(RESULTS / 'xgboost' / 'predictions.csv', index_col='qid',
                          float_precision='round_trip')
    assert X.index[test].equals(old.index) and old.index.equals(old_xgb.index)
    reference = np.column_stack([old_xgb.Suite_tuned, old_xgb.GB10_tuned, old.All_GB,
                                 old.GB43_GB, old.RF10_NN, old.Suite_NN])
    with threadpool_limits(limits=1):
        actual = fit_draw(X, y, test, settings)
    errors = np.max(np.abs(actual - reference), axis=0)
    np.testing.assert_allclose(actual, reference, atol=1e-7, rtol=0)
    return pd.Series(errors, index=MODELS, name='Max absolute prediction difference')


def evaluate(X, y, family, settings, jobs=6):
    """Every worker gets the same saved test mask for all six fits on a draw."""
    tests = read_draws(family)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        arrays = Parallel(n_jobs=jobs, verbose=5, batch_size=4)(
            delayed(fit_draw)(X, y, test, settings) for test in tests.values())
    ids = pd.read_csv(OUT / 'test_ids.csv.gz')
    assert np.isfinite(np.vstack(arrays)).all()
    ids['observed'] = y.loc[ids.qid].to_numpy()
    ids[MODELS] = np.vstack(arrays)
    ids.to_parquet(OUT / 'predictions.parquet', index=False)
    return ids


def score(predictions):
    """Question-weighted errors within each draw. Each draw gets equal summary weight."""
    rows = []
    for seed, frame in predictions.groupby('seed'):
        y = frame.observed.to_numpy()
        err = frame[MODELS].to_numpy() - y[:, None]
        sst = ((y - y.mean())**2).sum()
        assert sst > 0
        for j, model in enumerate(MODELS):
            e = err[:, j]
            rows.append((seed, model, len(y), 1 - (e**2).sum()/sst,
                         np.sqrt((e**2).mean()), np.abs(e).mean()))
    scores = pd.DataFrame(rows, columns=['seed', 'model', 'test_n', 'R2', 'RMSE', 'MAE'])
    r2 = scores.pivot(index='seed', columns='model', values='R2')[MODELS]
    assert r2.index.tolist() == list(SEEDS) and np.isfinite(r2).all().all()
    scores.to_csv(OUT / 'metrics.csv', index=False)
    r2.to_csv(OUT / 'r2.csv')
    return scores, r2


def summarize(scores, r2):
    stats = r2.describe(percentiles=[.025, .05, .25, .50, .75, .95, .975]).T
    stats['negative'] = (r2 < 0).sum()
    stats['wins'] = r2.eq(r2.max(axis=1), axis=0).sum()
    stats['mean_rank'] = r2.rank(axis=1, ascending=False).mean()
    stats[['mean_RMSE', 'mean_MAE']] = scores.groupby('model')[['RMSE','MAE']].mean()
    stats = stats.sort_values('mean', ascending=False)
    pairs = []
    for a, b in combinations(stats.index, 2):
        delta = r2[a] - r2[b]
        pairs.append((a, b, delta.mean(), delta.median(), delta.std(), *delta.quantile([.025, .975]),
                      (delta > 0).sum(), (delta == 0).sum(), (delta < 0).sum(), (delta > 0).mean()))
    paired = pd.DataFrame(pairs, columns=['A','B','mean_delta','median_delta','sd_delta','p025',
                                          'p975','A_wins','ties','B_wins','A_win_rate'])
    stats.to_csv(OUT / 'summary.csv')
    paired.to_csv(OUT / 'paired.csv', index=False)
    return stats, paired


def plot_distributions(r2, stats):
    """Shared histogram bins and a paired comparison of the same six models."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import MultipleLocator, FormatStrFormatter

    order = stats.index.tolist()
    colors = {'NN': '#6348a8', 'XGB': '#006c66', 'GB': '#ba4c22'}
    palette = LinearSegmentedColormap.from_list('paired', ['#b96942', '#f7f5f1', '#007168'])
    fig = plt.figure(figsize=(13.5, 6.1), facecolor='white')
    left = fig.add_axes([.084, .17, .432, .65])
    right = fig.add_axes([.635, .17, .338, .65])
    ink, muted = '#172b3d', '#485d70'
    fig.text(.018, .933, 'How much does the test suite change the result?',
             fontsize=18, weight='bold', color=ink)
    fig.text(.018, .868, 'Test R² across 999 suites', fontsize=13, color=ink, weight='bold')
    fig.text(.571, .868, 'How often each row beat each column', fontsize=13, color=ink, weight='bold')

    lo = min(0, np.floor(r2.min().min()*10)/10)
    hi = np.ceil(r2.max().max()*10)/10
    bins = np.linspace(lo, hi, int(round((hi-lo)/.02)) + 1)
    counts = np.array([np.histogram(r2[name], bins=bins)[0] for name in order])
    for i, name in enumerate(order):
        y = len(order) - i - 1
        color = colors[name.split()[1]]
        heights = counts[i] * (.77 / counts.max())
        left.stairs(y + heights, bins, baseline=y, fill=True, color=color, alpha=.32)
        left.stairs(y + heights, bins, baseline=y, color=color, linewidth=1)
        mean = stats.loc[name, 'mean']
        left.plot([mean, mean], [y-.04, y+.78], color=color, lw=1.7)
        left.text(hi+.015, y+.31, f'{mean:.3f}', va='center', fontsize=10,
                  color=color, weight='bold')
    left.set(xlim=(lo, hi), ylim=(-.06, len(order)-.1),
             yticks=np.arange(len(order))+.31, yticklabels=order[::-1])
    left.xaxis.set_major_locator(MultipleLocator(.1))
    left.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    left.tick_params(length=0, pad=6, labelsize=10, colors=ink)
    left.set_axisbelow(True)
    left.grid(axis='x', color='#e3e9ed', lw=.8)
    left.axvline(0, color='#687781', lw=.9, ls='--')
    fig.text(.018, .052, 'Vertical marks and numbers show means. Each bin spans 0.02 R².',
             fontsize=10, color=muted)

    wins = np.array([[(r2[a] > r2[b]).mean() if a != b else np.nan
                      for b in order] for a in order])
    right.imshow(wins, cmap=palette, vmin=0, vmax=1, aspect='auto')
    for i in range(len(order)):
        for j in range(len(order)):
            w = wins[i, j]
            label = '–' if i == j else f'{w:.1%}'
            right.text(j, i, label, ha='center', va='center', fontsize=10,
                       color='white' if w > .78 or w < .10 else ink)
    right.set(xticks=range(len(order)), yticks=range(len(order)),
              xticklabels=[s.replace(' ', '\n') for s in order], yticklabels=order)
    right.tick_params(length=0, pad=6, labelsize=10, colors=ink)
    for edge in np.arange(.5, len(order)-1):
        right.axhline(edge, lw=1.5, color='white')
        right.axvline(edge, lw=1.5, color='white')
    for ax in (left, right):
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.571, .052, 'Each comparison uses identical held-out families.', fontsize=10, color=muted)
    return fig
