"""Grouped permutation SHAP sensitivity check for the frozen WUCT networks.

Run from the project root with uv run python model/shap_audit.py. The underlying
game replaces entire fields with values from one training question. Estimate
interventional Shapley values along paired forward and reverse permutations.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, parallel_config, delayed
from threadpoolctl import threadpool_limits

import repeated_suites as rep
from final_models.predict import load_model

OUT = Path(__file__).resolve().parent / 'results' / 'shap_audit'
MODELS = {'Suite NN': 'suite_nn', 'RF10 NN': 'rf10_nn'}
SEED = 20261216


@torch.inference_mode()
def grouped_shap(net, x, background, groups, seed):
    """One random order and its reverse per question/background pair.

    Generate hybrid input rows explicitly. A shared insertion step for columns
    of the same field keeps the observed indicator patterns intact.
    """
    rng = np.random.default_rng(seed)
    codes, fields = pd.factorize(groups, sort=False)
    p, b = len(fields), len(background)
    baseline = net(background).mean().item()
    steps = np.arange(p+1)[None, :, None]
    donor = background.numpy()
    phi = np.zeros((len(x), p))
    for i, row in enumerate(x.numpy()):
        # position[j, k] is the entry step of field k for reference j.
        position = rng.permuted(np.broadcast_to(np.arange(p), (b, p)), axis=1)
        for pos in (position, p-1-position):
            hybrid = np.where(steps > pos[:, None, codes], row, donor[:, None, :])
            values = net(torch.from_numpy(hybrid.reshape(-1, len(row)))).view(b, p+1).numpy()
            contributions = np.take_along_axis(np.diff(values, axis=1), pos, axis=1)
            phi[i] += contributions.mean(axis=0, dtype=np.float64) / 2
    np.testing.assert_allclose(phi.sum(axis=1) + baseline, net(x).flatten().numpy(),
                               atol=1e-6, rtol=0)
    return pd.DataFrame(phi, columns=fields), baseline


def refit_draw(seed, X, y, mask, names, specs, bundles):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    prep, z = rep.suite.prepare(X.iloc[~mask], y.iloc[~mask])
    v = rep.suite.transform(prep, X.iloc[mask])
    background = np.random.default_rng([SEED,seed]).choice(len(z), 128, replace=False)
    scores, preds = [], {}
    for label in MODELS:
        key = label.split()[0]
        cols = names['SuiteNN' if key == 'Suite' else key]
        design, epochs = specs[key]
        spec = next(d for d in rep.suite.DESIGNS if d[0] == design)
        fit = rep.suite.tensor(z[cols])
        net = rep.suite.train_nn(spec, fit, rep.suite.tensor(y.iloc[~mask]), 42, epochs)
        valid = rep.suite.tensor(v[cols])
        with torch.no_grad():
            preds[label] = net(valid).flatten().numpy()
        phi, _ = grouped_shap(net, valid, fit[background], bundles.loc[cols], [SEED, seed, 1])
        scores.append(pd.DataFrame(dict(seed=seed, model=label, field=phi.columns,
                                        importance=phi.abs().mean().values)))
    return pd.concat(scores), pd.DataFrame(preds, index=v.index)


def frozen_attributions(X, mask, bundles, label, role):
    torch.set_num_threads(1)
    model = load_model(MODELS[label], role)
    x = model.transform(X)
    # Identical background and permutation schedules for the two checkpoints.
    phi, baseline = grouped_shap(model.network, x, x[~mask], bundles.loc[model.features], SEED)
    phi.index = X.index
    phi.insert(0, 'baseline', baseline)
    phi.insert(0, 'held_out_seed42', mask)
    phi.to_csv(OUT / f'{MODELS[label]}_{role}.csv')
    return phi.iloc[:, 2:]


def compare(a, b, k):
    return (a.rank().corr(b.rank()), len(set(a.nlargest(k).index) & set(b.nlargest(k).index)))


def run():
    OUT.mkdir(exist_ok=True)
    X, y, family = rep.load_data()
    names, _, specs = rep.frozen_settings(X.columns)
    bundles = pd.read_csv(rep.fs.DATA / 'predictors.csv', index_col='predictor').permutation_bundle
    test42 = family.isin(rep.suite.draw_suite(family, 42)).to_numpy()
    masks = rep.read_draws(family)
    seeds = np.random.default_rng(SEED).choice(list(masks), 50, replace=False)
    old_preds = pd.read_parquet(rep.OUT / 'predictions.parquet', columns=['seed','qid',*MODELS])
    with parallel_config(backend='loky', inner_max_num_threads=1):
        results = Parallel(n_jobs=4, verbose=5)(
            delayed(refit_draw)(int(s), X, y, masks[s], names, specs, bundles) for s in seeds)
        for seed, (_, preds) in zip(seeds, results):
            reference = old_preds[old_preds.seed == seed].set_index('qid')[list(MODELS)]
            assert reference.index.equals(preds.index)
            np.testing.assert_allclose(preds, reference, rtol=0, atol=1e-6)
        sample = pd.concat([scores for scores, _ in results], ignore_index=True)
        sample.to_csv(OUT / 'refits.csv', index=False)
        checkpoints = [(label, role) for label in MODELS for role in ('analysis', 'deployment')]
        explanations = Parallel(n_jobs=4, verbose=5)(
            delayed(frozen_attributions)(X, test42, bundles, *key) for key in checkpoints)
    phis = dict(zip(checkpoints, explanations))
    tables, diagnostics = [], []
    for label in MODELS:
        k = 5 if label == 'Suite NN' else 3
        a, d = [phis[label, role].abs() for role in ('analysis', 'deployment')]
        folds = sample[sample.model==label].pivot(index='seed', columns='field', values='importance')
        ranks = folds.rank(axis=1, ascending=False)
        table = pd.DataFrame(dict(analysis_test=a.loc[test42].mean(), analysis_bank=a.mean(),
                                  deployment_test=d.loc[test42].mean(), deployment_bank=d.mean(),
                                  refit_median=folds.median(), refit_q25=folds.quantile(.25),
                                  refit_q75=folds.quantile(.75), median_rank=ranks.median(),
                                  top_k_count=(ranks<=k).sum()))
        table = table.sort_values('analysis_test', ascending=False)
        table.index.name = 'field'
        table.insert(0, 'model', label)
        tables.append(table)
        for first, second in [('analysis_test','deployment_test'), ('analysis_bank','deployment_bank'),
                              ('analysis_test','analysis_bank'), ('analysis_test','deployment_bank'),
                              ('analysis_test','refit_median')]:
            diagnostics.append((label, first, second, k, *compare(table[first], table[second], k)))
        for seed, row in folds.iterrows():
            diagnostics.append((label,'analysis_test',str(seed),k,*compare(table.analysis_test,row,k)))
        print(table.head(10).to_string(), flush=True)
    pd.concat(tables).to_csv(OUT/'importance.csv')
    checks = pd.DataFrame(diagnostics, columns=['model','first','second','k','spearman','shared_top_k'])
    checks.to_csv(OUT/'agreement.csv',index=False)
    print(checks[~checks.second.str.isnumeric()].to_string(index=False))
    print(checks[checks.second.str.isnumeric()].groupby('model').spearman.describe())


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
