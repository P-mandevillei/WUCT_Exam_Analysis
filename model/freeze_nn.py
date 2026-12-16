"""Refit and snapshot the two final WUCT NNs. Run from model/ for a new release."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from threadpoolctl import threadpool_limits

import repeated_suites as rep
import suite_experiment as suite
from final_models.predict import ROOT, load_model

OUTPUT = rep.RESULTS / 'final_nn'


def digest(ids):
    return hashlib.sha256('\n'.join(sorted(ids)).encode('utf8')).hexdigest()


def freeze(root=ROOT, results=OUTPUT):
    """Write a new release only after all four checkpoints pass reload and parity tests."""
    root, results = Path(root), Path(results)
    if (root / 'manifest.json').exists():
        raise FileExistsError('This release is frozen. Supply fresh root and results paths for a new fit.')
    X, y, groups = rep.load_data()
    names, _, specs = rep.frozen_settings(X.columns)
    test = groups.isin(suite.draw_suite(groups, 42))
    assert test.sum() == 116 and digest(X.index[test]) == rep.fs.DIGEST
    assert groups[test].nunique() == 15 and groups[~test].nunique() == 80
    assert set(groups[test]).isdisjoint(groups[~test])
    previous = pd.read_csv(rep.RESULTS / 'predictions.csv', index_col='qid', float_precision='round_trip')
    assert previous.index.equals(X.index[test])
    raw = pd.read_csv(rep.RESULTS.parents[1] / 'features/features_organized/features.csv',
                      float_precision='round_trip').set_index('qid', drop=False).loc[X.index]
    configs = {'suite_nn': ('Suite', names['SuiteNN']), 'rf10_nn': ('RF10', names['RF10'])}
    assert specs == {'Suite': ('32-16 Tanh + dropout', 28), 'RF10': ('32-16 Tanh + dropout', 18)}
    manifest = dict(version=1, target=rep.fs.TARGET, suite_seed=42, test_qids_sha256=rep.fs.DIGEST,
                    versions=dict(torch=str(torch.__version__), numpy=np.__version__,
                                  pandas=pd.__version__, sklearn=sklearn.__version__),
                    artifacts={})
    rows = []
    predictions = pd.DataFrame({'family': groups, 'analysis_split': np.where(test,'test','train'),
                                'observed': y}, index=X.index)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with TemporaryDirectory() as temp, threadpool_limits(limits=1):
        stage = Path(temp)
        for role in ('analysis', 'deployment'):
            (stage / role).mkdir()
            ids = X.index[~test] if role == 'analysis' else X.index
            prep, z = suite.prepare(X.loc[ids], y.loc[ids])
            transformed = suite.transform(prep, X)
            for name, (selector, cols) in configs.items():
                design, epochs = specs[selector]
                spec = next(d for d in suite.DESIGNS if d[0] == design)
                net = suite.train_nn(spec, suite.tensor(z[cols]), suite.tensor(y.loc[ids]), 42, epochs)
                net.eval().requires_grad_(False)
                config = dict(version=1, name=name, role=role, features=cols, target=rep.fs.TARGET,
                              train_n=len(ids), train_qids_sha256=digest(ids),
                              design=design, widths=[32,16], activation='tanh', dropout=.1,
                              output='sigmoid', seed=42, epochs=epochs, optimizer='AdamW',
                              learning_rate=.003, weight_decay=.01, batch='full', loss='MSE',
                              preprocessing='mean imputation then population z-score')
                idx = X.columns.get_indexer(cols)
                assert (idx >= 0).all() and len(set(cols)) == len(cols)
                checkpoint = dict(config=config, state_dict=net.state_dict(),
                                  impute=torch.from_numpy(prep[0].statistics_[idx]),
                                  center=torch.from_numpy(prep[1].mean_[idx]),
                                  scale=torch.from_numpy(prep[1].scale_[idx]))
                key = f'{role}/{name}.pt'
                torch.save(checkpoint, stage / key)
                manifest['artifacts'][key] = dict(config, sha256=hashlib.sha256((stage/key).read_bytes()).hexdigest())
                with torch.inference_mode():
                    predictions[f'{role}_{name}'] = net(suite.tensor(transformed[cols])).flatten().numpy().astype(float)

        (stage/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf8')
        for key, config in manifest['artifacts'].items():
            name, role = config['name'], config['role']
            loaded = load_model(name, role, stage)
            pred = predictions[f'{role}_{name}']
            for frame in (X, raw):
                np.testing.assert_allclose(loaded.predict(frame), pred, atol=1e-7, rtol=0)
            if role == 'analysis':
                saved = previous[configs[name][0]+'_NN']
                np.testing.assert_allclose(loaded.predict(X[test]), saved, atol=1e-7, rtol=0)
                # Use the actual test batch for exact parity with the prior analysis.
                predictions.loc[test, f'{role}_{name}'] = loaded.predict(X[test]).astype(float)
                pred = predictions[f'{role}_{name}']
            for split in (('train', 'test') if role == 'analysis' else ('in_sample',)):
                ids = X.index if role == 'deployment' else X.index[test if split == 'test' else ~test]
                obs, fit = y.loc[ids], pred.loc[ids]
                rows.append(dict(model=name, role=role, split=split, n=len(ids),
                                 R2=r2_score(obs, fit), RMSE=np.sqrt(mean_squared_error(obs, fit)),
                                 MAE=mean_absolute_error(obs, fit)))
        metrics = pd.DataFrame(rows)
        metrics.to_csv(stage / 'metrics.csv', index=False)
        predictions.to_csv(stage / 'predictions.csv')
        files = {root / key: stage / key for key in manifest['artifacts']}
        files.update({results / f: stage / f for f in ['metrics.csv', 'predictions.csv']})
        files[root / 'manifest.json'] = stage / 'manifest.json'
        if any(path.exists() for path in files):
            raise FileExistsError('Choose new output paths to avoid replacing frozen files.')
        for path, source in files.items():
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open('xb') as handle:
                handle.write(source.read_bytes())
    return metrics


if __name__ == '__main__':
    print(freeze().to_string(index=False))
