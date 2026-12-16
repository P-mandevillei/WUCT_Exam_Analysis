"""Nested family validation for the experiments in model.ipynb."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from threadpoolctl import threadpool_limits

import suite_experiment as suite

DATA = Path(__file__).resolve().parent / 'data'
TARGET = 'normalized_average_score'
DIGEST = 'a2a2f26b438df2fb21769ffec7268534ebedec4674dd06e21dd74ca584fe11da'
SEEDS = (42, 52, 62)
LIMITS = (10, 20, 30, 40, 43, 60, 80)
TREES = ('RF', 'GB')


def load_training():
    train = pd.read_csv(DATA / 'train.csv', index_col='qid', float_precision='round_trip')
    splits = pd.read_csv(DATA / 'splits.csv', index_col='qid', dtype=str)
    meta = pd.read_csv(DATA / 'predictors.csv', index_col='predictor',
                       usecols=['predictor', 'proposed_group', 'permutation_bundle'])
    y = train.pop(TARGET)
    assert train.shape == (556, 132) and train.columns.equals(meta.index)
    assert meta.index.is_unique and not meta.isna().any().any()
    assert meta.proposed_group.nunique() == 14 and meta.permutation_bundle.nunique() == 113
    assert splits.index.is_unique and len(splits) == 672
    assert train.index.equals(splits.index[splits.split == 'train'])
    families = splits[['year', 'exam_type', 'name_level_1']].agg('|'.join, axis=1)
    groups = families.loc[train.index]
    test_ids = splits.index[splits.split == 'test']
    assert groups.nunique() == 80 and len(test_ids) == 116
    assert set(suite.draw_suite(families, 42)) == set(families.loc[test_ids])
    assert set(groups).isdisjoint(families.loc[test_ids])
    fold = splits.loc[train.index, 'validation_fold'].astype(int)
    outer = [(fold.index[fold != k], fold.index[fold == k]) for k in range(1, 6)]
    for (fit, val), (a, b) in zip(outer, suite.family_folds(groups, 44)):
        assert fit.equals(a) and val.equals(b)
    return train, y, groups, meta, outer, families.loc[test_ids]


def partitions(groups, outer):
    """Key zero denotes the final selection. All indices are training qids."""
    return {0: outer, **{k: list(suite.family_folds(groups.loc[fit], 44 + k))
                        for k, (fit, _) in enumerate(outer, 1)}}


def tree(kind, seed):
    if kind == 'RF':
        return RandomForestRegressor(n_estimators=500, max_features=.5, min_samples_leaf=5,
                                     random_state=seed, n_jobs=1)
    if kind == 'GB':
        return GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=.03,
                                         min_samples_leaf=5, loss='squared_error', random_state=seed)
    raise ValueError(kind)


def permutation_delta(model, X, y, bundles, orders):
    """Update only trees that split on a shuffled column. Batch all 20 repeats.

    Both ensembles are additive (constant initialization for squared-error GB).
    Keep the unperturbed contribution of every unaffected tree in the baseline.
    """
    X = np.ascontiguousarray(X, dtype=np.float32)
    base = model.predict(X)
    if isinstance(model, RandomForestRegressor):
        trees, weight = model.estimators_, 1 / len(model.estimators_)
    else:
        trees, weight = model.estimators_.ravel(), model.learning_rate
    affected = [[] for _ in bundles]
    bundle_id = {j: i for i, cols in enumerate(bundles) for j in cols}
    for estimator in trees:
        t = estimator.tree_
        original = t.predict(X).ravel()
        for i in {bundle_id[j] for j in t.feature if j >= 0}:
            affected[i].append((t, original))
    batch = np.tile(X, (orders.shape[1], 1))
    changes = np.zeros(len(bundles))
    for i, cols in enumerate(bundles):
        if not affected[i]:
            continue
        batch[:, cols] = X[orders[i].ravel()][:, cols]
        diff = np.zeros(orders.shape[1:])
        for t, original in affected[i]:
            diff += t.predict(batch).reshape(diff.shape) - original
        # Pair squared errors before averaging so unchanged predictions give exactly zero.
        shift = weight * diff
        changes[i] = np.mean(shift * (2 * (base - y) + shift))
        batch[:, cols] = np.tile(X[:, cols], (orders.shape[1], 1))
    return changes


def _rank_fold(X, y, fit, val, bundles, k, j):
    with threadpool_limits(limits=1):
        prep, Z = suite.prepare(X.loc[fit], y.loc[fit])
        V = prep.transform(X.loc[val])
        results = []
        for seed in SEEDS:
            rng = np.random.default_rng([seed, k, j])
            orders = np.array([[rng.permutation(len(val)) for _ in range(20)] for _ in bundles])
            for kind in TREES:
                model = tree(kind, seed).fit(Z.to_numpy(), y.loc[fit])
                delta = permutation_delta(model, V, y.loc[val].to_numpy(), bundles, orders)
                results.append((k, j, seed, kind, len(val), delta))
        return results


def rank_trees(X, y, meta, parts, jobs=4):
    by_bundle = meta.groupby('permutation_bundle', sort=False).indices
    batches = Parallel(n_jobs=jobs, verbose=5)(
        delayed(_rank_fold)(X, y, fit, val, list(by_bundle.values()), k, j)
        for k, splits in parts.items() for j, (fit, val) in enumerate(splits, 1))
    rows = [(k, j, seed, kind, n, *delta) for batch in batches
            for k, j, seed, kind, n, delta in batch]
    raw = pd.DataFrame(rows, columns=['outer', 'inner', 'seed', 'selector', 'n', *by_bundle])
    return pd.DataFrame({key: np.average(frame[list(by_bundle)], weights=frame.n, axis=0)
                         for key, frame in raw.groupby(['selector', 'outer'])},
                        index=pd.Index(by_bundle.keys(), name='bundle')).rename_axis(
                            columns=['selector', 'outer'])


def tree_columns(importance, meta, limit):
    """Keep a prefix of the positive ranking. Return columns in frozen CSV order."""
    order = importance[importance > 0].sort_index().sort_values(ascending=False, kind='stable')
    sizes = meta.permutation_bundle.value_counts().loc[order.index]
    kept = order.index[sizes.cumsum() <= limit]
    if kept.empty:
        raise ValueError(f'Empty tree selection for {importance.name} at {limit}')
    return meta.index[meta.permutation_bundle.isin(kept)].tolist()


RHOS = (.10, .25, .50, .75, .90)
FRACTIONS = np.logspace(0, -3, 41)
CUTOFF = 1e-7


class SparseGroup:
    """Solve squared loss / (2n) plus the sparse group penalty on standardized X."""

    def __init__(self, Z, y, meta):
        self.mean = y.mean()
        self.gram = Z.T @ Z / len(y)
        self.cross = Z.T @ (y - self.mean) / len(y)
        self.L = np.linalg.eigvalsh(self.gram)[-1]
        self.codes = pd.factorize(meta.proposed_group)[0]
        self.weights = np.sqrt(np.bincount(self.codes))

    def prox(self, b, step, rho):
        # Nonoverlapping groups permit soft thresholding followed by block shrinkage.
        z = np.sign(b) * np.maximum(np.abs(b) - step * rho, 0)
        norms = np.sqrt(np.bincount(self.codes, weights=z*z))
        scale = np.maximum(1 - step * (1-rho) * self.weights / np.maximum(norms, 1e-100), 0)
        return z * scale[self.codes]

    def zero_penalty(self, rho):
        # KKT at zero iff prox(X'y/n, lambda) is zero in every group.
        lo, hi = 0., np.max(np.abs(self.cross)) / rho
        for _ in range(55):
            mid = (lo + hi) / 2
            if self.prox(self.cross, mid, rho).any():
                lo = mid
            else:
                hi = mid
        return hi

    def solve(self, rho, penalty, start):
        # Accelerated proximal gradient with adaptive restart and a fixed-point check.
        b = point = start
        t = 1.
        for iteration in range(1, 30001):
            new = self.prox(point - (self.gram @ point - self.cross) / self.L,
                            penalty / self.L, rho)
            if np.max(np.abs(new - point)) * self.L < 1e-9:
                return new, iteration
            if (point - new) @ (new - b) > 0:
                point, t = new, 1.
            else:
                next_t = (1 + np.sqrt(1 + 4*t*t)) / 2
                point, t = new + (t - 1) / next_t * (new - b), next_t
            b = new
        raise RuntimeError(f'Sparse Group LASSO failed to converge: {rho=}, {penalty=}')


def _sgl_fold(X, y, meta, fit, val):
    with threadpool_limits(limits=1):
        prep, Z = suite.prepare(X.loc[fit], y.loc[fit])
        problem = SparseGroup(Z.to_numpy(), y.loc[fit].to_numpy(), meta)
        V = prep.transform(X.loc[val])
        obs = y.loc[val].to_numpy()
        rows = []
        for rho in RHOS:
            maximum = problem.zero_penalty(rho)
            b = np.zeros(X.shape[1])
            for frac in FRACTIONS:
                b, it = problem.solve(rho, maximum * frac, b)
                sse = np.sum((V @ b + problem.mean - obs)**2)
                rows.append((sse, np.sum(np.abs(b) > CUTOFF), it))
        return np.array(rows)


def select_sparse(X, y, meta, parts, jobs=4):
    paths = Parallel(n_jobs=jobs, verbose=5)(
        delayed(_sgl_fold)(X, y, meta, fit, val)
        for splits in parts.values() for fit, val in splits)
    coefficients, choices = {}, []
    grid = [(rho, frac) for rho in RHOS for frac in FRACTIONS]
    for i, (k, splits) in enumerate(parts.items()):
        ids = X.index[X.index.isin(pd.Index(np.concatenate([v for _, v in splits])))]
        scores = np.array(paths[5*i:5*i+5])
        sse, size, _ = scores.sum(axis=0).T
        best = np.lexsort((size, sse))[0]
        rho, frac = grid[best]
        _, Z = suite.prepare(X.loc[ids], y.loc[ids])
        problem = SparseGroup(Z.to_numpy(), y.loc[ids].to_numpy(), meta)
        penalty = frac * problem.zero_penalty(rho)
        b, it = problem.solve(rho, penalty, np.zeros(X.shape[1]))
        kept = np.abs(b) > CUTOFF
        if not kept.any():
            raise ValueError(f'Empty Sparse Group LASSO fit in partition {k}')
        coefficients[k] = b
        choices.append((k, rho, frac, penalty, sse[best] / len(ids), problem.mean,
                        kept.sum(), meta.proposed_group[kept].nunique(), int(scores[:,:,2].max()), it))
    return (pd.DataFrame(coefficients, index=meta.index),
            pd.DataFrame(choices, columns=['outer', 'rho', 'fraction', 'penalty', 'inner_mse',
                                           'intercept', 'columns', 'groups', 'max_path_iter',
                                           'refit_iter']).set_index('outer'))


def input_sets(X, y, groups, meta, outer, coefficients, ranks):
    """One column list per run and fitting partition, shared across estimators."""
    sets, lasso = {}, {}
    for k, ids in enumerate([X.index] + [fit for fit, _ in outer]):
        alpha = suite.tune_lasso(X.loc[ids], y.loc[ids], groups.loc[ids], 44 + k)
        _, Z = suite.prepare(X.loc[ids], y.loc[ids])
        _, coef = suite.fit_lasso(Z, y.loc[ids], alpha)
        lasso[k] = coef
        sets[k] = {
            'All': list(meta.index),
            'Suite': coef[coef != 0].sort_values(key=abs, ascending=False).index.tolist(),
            'SGL': meta.index[coefficients[k].abs() > CUTOFF].tolist(),
        }
        for kind in TREES:
            for limit in LIMITS:
                sets[k][f'{kind}{limit}'] = tree_columns(ranks[kind, k], meta, limit)
    assert len(sets[0]['Suite']) == 43
    return sets, pd.DataFrame(lasso)


def _validate_set(k, runs, x, target, val, observed):
    """Reuse a single path and neural training history for identical fold inputs."""
    import torch
    from sklearn.linear_model import Ridge
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        ridge = [np.square(Ridge(alpha=a).fit(x, target).predict(val) - observed).sum()
                 for a in suite.RIDGE_GRID]
        tree_sse = {}
        for kind in TREES:
            if any(run.startswith(kind) or run == 'All' for run in runs):
                pred = tree(kind, SEEDS[0]).fit(x, target).predict(val)
                tree_sse[kind] = np.square(pred - observed).sum()
        tx, ty, vx, vy = map(suite.tensor, (x, target, val, observed))
        nn = [[suite.train_nn(d, tx, ty, seed, 1500, (vx, vy)) for seed in SEEDS]
              for d in suite.DESIGNS]
        return k, runs, np.array(ridge), np.array(nn), tree_sse


def tune_models(X, y, meta, outer, sets, jobs=4):
    """Tune by pooled validation error. Median refit epoch uses all 15 seed/fold runs."""
    tasks = []
    for k, (fit, val) in enumerate(outer, 1):
        prep, Z = suite.prepare(X.loc[fit], y.loc[fit])
        V = suite.transform(prep, X.loc[val])
        unique = {}
        for run, cols in sets[k].items():
            unique.setdefault(tuple(cols), []).append(run)
        for cols, runs in unique.items():
            tasks.append(delayed(_validate_set)(
                k, runs, Z[list(cols)].to_numpy(), y.loc[fit].to_numpy(),
                V[list(cols)].to_numpy(), y.loc[val].to_numpy()))
    results = Parallel(n_jobs=jobs, verbose=5)(tasks)
    cache = {(k, run): (ridge, nn, trees)
             for k, runs, ridge, nn, trees in results for run in runs}
    n = np.array([len(v) for _, v in outer])
    summary, folds = [], []
    for run in sets[0]:
        ridge, nn, trees = zip(*(cache[k, run] for k in range(1, 6)))
        ridge, nn = np.array(ridge), np.array(nn)
        a = ridge.sum(axis=0).argmin()
        design_scores = np.sqrt(nn[:,:,:,0].sum(axis=0) / n.sum()).mean(axis=1)
        d = design_scores.argmin()
        summary.append(dict(run=run, alpha=suite.RIDGE_GRID[a], design=suite.DESIGNS[d][0],
                            epochs=int(np.median(nn[:,d,:,1])), NN=design_scores[d],
                            Ridge=np.sqrt(ridge[:,a].sum() / n.sum()),
                            **{kind: np.sqrt(sum(t[kind] for t in trees) / n.sum())
                               for kind in TREES if run.startswith(kind) or run == 'All'}))
        for i, rows in enumerate(n):
            cols = sets[i+1][run]
            folds.append(dict(run=run, fold=i+1, rows=rows, columns=len(cols),
                              fields=meta.loc[cols, 'permutation_bundle'].nunique(),
                              Ridge=np.sqrt(ridge[i,a] / rows),
                              NN=np.sqrt(nn[i,d,:,0] / rows).mean(),
                              **{kind: np.sqrt(sse / rows) for kind, sse in trees[i].items()
                                 if run.startswith(kind) or run == 'All'}))
    return pd.DataFrame(summary).set_index('run'), pd.DataFrame(folds).set_index(['run','fold'])


def choose_limits(cv):
    return {kind: min(LIMITS, key=lambda limit: (cv.loc[f'{kind}{limit}', 'NN'], limit))
            for kind in TREES}


def selection_table(meta, sets):
    """Fold indicators preserve membership even for runs that share a final set."""
    table = {}
    for name in sets[0]:
        for k in sets:
            table[name, k] = meta.index.isin(sets[k][name])
    flags = pd.DataFrame(table, index=meta.index, dtype=int)
    flags.columns.names = ['run', 'partition']
    out = flags.stack('run', future_stack=True).reset_index()
    out['fold_count'] = out[list(range(1, 6))].sum(axis=1)
    return out.rename(columns={0:'final', **{k:f'fold{k}' for k in range(1,6)}})


def refit(X, y, sets, cv, limits, sparse, lasso):
    """Only train the locked comparisons. No test data are passed here."""
    import torch
    from sklearn.linear_model import Ridge
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    prep, Z = suite.prepare(X, y)
    runs = ['All', 'Suite', 'SGL']
    for kind, limit in limits.items():
        chosen = f'{kind}{limit}'
        runs.append(chosen)
        if sets[0][chosen] != sets[0][kind+'43']:
            runs.append(kind+'43')
    models, slopes = {}, {'Suite_LASSO': lasso[0], 'SGL_direct': sparse[0]}
    for run in runs:
        cols = sets[0][run]
        z = Z[cols]
        row = cv.loc[run]
        ridge = Ridge(alpha=row.alpha).fit(z, y)
        slopes[run+'_Ridge'] = pd.Series(ridge.coef_, index=cols)
        models[run, 'Ridge'] = ridge
        design = next(d for d in suite.DESIGNS if d[0] == row.design)
        models[run, 'NN'] = suite.train_nn(design, suite.tensor(z), suite.tensor(y),
                                           SEEDS[0], int(row.epochs))
        for kind in TREES:
            if run == 'All' or run.startswith(kind):
                models[run, kind] = tree(kind, SEEDS[0]).fit(z, y)
    return prep, models, pd.DataFrame(slopes).reindex(X.columns).rename_axis('predictor')


def score_suite(prep, models, slopes, sets, y, test_families, meta):
    """Pair every score with the corresponding predictions on the same suite IDs."""
    import torch
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    test = pd.read_csv(DATA / 'test.csv', index_col='qid', float_precision='round_trip')
    digest = hashlib.sha256('\n'.join(sorted(test.index)).encode()).hexdigest()
    assert digest == DIGEST and test.index.equals(test_families.index)
    observed = test.pop(TARGET)
    V = suite.transform(prep, test)
    preds = {'Suite_LASSO': V @ slopes.Suite_LASSO + y.mean(),
             'SGL_direct': V @ slopes.SGL_direct + y.mean()}
    for (run, model), fitted in models.items():
        batch = V[sets[0][run]]
        with torch.no_grad():
            preds[run+'_'+model] = (fitted(suite.tensor(batch)).flatten().numpy()
                                    if model == 'NN' else fitted.predict(batch))
    pred = pd.DataFrame(preds, index=test.index)
    assert np.isfinite(pred).all().all()
    references = dict(Ridge='Suite_Ridge', NN='Suite_NN', RF='All_RF', GB='All_GB',
                      direct='Suite_LASSO', LASSO='Suite_LASSO')
    metrics, family_rows = [], []
    for label, values in pred.items():
        run, model = label.split('_')
        ref = references[model]
        cols = sets[0][run]
        metrics.append(dict(fit=label, reference=ref, columns=len(cols),
                            fields=meta.loc[cols, 'permutation_bundle'].nunique(),
                            RMSE=np.sqrt(mean_squared_error(observed, values)),
                            MAE=mean_absolute_error(observed, values), R2=r2_score(observed, values)))
        errors = values - observed
        base = pred[ref] - observed
        for family, e in errors.groupby(test_families):
            b = base.loc[e.index]
            family_rows.append(dict(fit=label, family=family, n=len(e), RMSE=np.sqrt((e**2).mean()),
                                    MAE=e.abs().mean(), reference=ref, ref_RMSE=np.sqrt((b**2).mean()),
                                    delta_SSE=(e**2-b**2).sum(), delta_MAE=(e.abs()-b.abs()).mean()))
    scores = pd.DataFrame(metrics).set_index('fit')
    for col in ['RMSE', 'MAE', 'R2']:
        scores['delta_'+col] = scores[col] - scores.loc[scores.reference, col].to_numpy()
    pred.insert(0, 'observed', observed)
    pred.insert(0, 'family', test_families)
    return pred, scores, pd.DataFrame(family_rows)


def plot_curves(cv, folds):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, layout='constrained')
    sizes = folds.groupby(level='run')['columns'].mean()
    for ax, kind, title in zip(axes, TREES, ['Random forest', 'Gradient boosting']):
        names = [f'{kind}{limit}' for limit in LIMITS]
        for model, color, marker in zip(['NN', 'Ridge', kind], ['#007469','#bb4c22','#4255a6'], 'os^'):
            ax.plot(sizes.loc[names], cv.loc[names, model], marker=marker, color=color, label=model)
            ax.scatter(132, cv.loc['All', model], marker=marker, edgecolor=color, facecolor='white')
        ax.set(title=title, xlabel='Mean columns retained across five folds',
               xticks=[10, 20, 30, 40, 50, 60, 70, 80, 100, 132])
        ax.grid(axis='y', alpha=.25)
        ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(.5, -.15))
    axes[0].set_ylabel('Pooled validation RMSE')
    fig.suptitle('Validation error by selector  ·  Open markers show all 132 columns')
    return fig
