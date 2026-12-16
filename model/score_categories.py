"""Evaluate ordered score bands from the existing held-out regression predictions."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

RESULTS = Path(__file__).resolve().parent / 'results'
OUT = RESULTS / 'score_categories'
MODELS = ['Suite NN', 'RF10 NN']
LABELS = np.array(['hard', 'medium', 'easy'])  # Increasing fraction of points earned
CUTS = [.3, .6]
METRICS = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1',
           'auc_above_030', 'auc_above_060', 'ordinal_auc']


def bands(x):
    """The lower category includes the cut point itself."""
    return np.searchsorted(CUTS, x, side='left')


def evaluate(frame, split):
    values = frame[['observed', *MODELS]].to_numpy(dtype=float)
    assert np.isfinite(values).all() and np.all((values >= 0) & (values <= 1))
    codes = bands(values)
    labeled = frame[[split, 'qid']].copy()
    labeled[['observed', *MODELS]] = LABELS[codes]
    assert not labeled.duplicated([split, 'qid']).any()
    rows = []
    for key, ix in frame.groupby(split).indices.items():
        y, predictions = codes[ix, 0], codes[ix, 1:]
        scores = values[ix, 1:]
        support = np.bincount(y, minlength=3)
        assert (support > 0).all()
        # Each column ranks the original continuous output for one model.
        ranks = rankdata(scores, axis=0, method='average')
        aucs = []
        for threshold in range(2):
            positive = y > threshold
            n = positive.sum()
            # Mann-Whitney form of binary ROC AUC, giving half credit for ties.
            aucs.append((ranks[positive].sum(axis=0) - n*(n+1)/2) / (n*(len(y)-n)))
        for j, model in enumerate(MODELS):
            pred = predictions[:, j]
            cm = np.bincount(3*y + pred, minlength=9).reshape(3, 3)
            tp, counts = cm.diagonal(), cm.sum(axis=0)
            precision = np.divide(tp, counts, out=np.zeros(3), where=counts > 0)
            recall = tp/support
            f1 = 2*tp/(support + counts)
            a, b = aucs[0][j], aucs[1][j]
            metrics = [tp.sum()/len(y), precision.mean(), recall.mean(), f1.mean(), a, b, (a+b)/2]
            if split == 'test_year' or key in (43, 542, 1041) or (counts == 0).any():
                prf = precision_recall_fscore_support(y, pred, labels=[0,1,2],
                                                     average='macro', zero_division=0)[:3]
                ref = [accuracy_score(y, pred), *prf,
                       *(roc_auc_score(y > t, scores[:, j]) for t in range(2))]
                np.testing.assert_allclose(metrics[:6], ref, rtol=0, atol=1e-12)
            rows.append([key, model, len(y), *support, *counts, *metrics])
    cols = [split, 'model', 'test_n', *['true_'+s for s in LABELS],
            *['pred_'+s for s in LABELS], *METRICS]
    metrics = pd.DataFrame(rows, columns=cols)
    assert metrics[METRICS].ge(0).all().all() and metrics[METRICS].le(1).all().all()
    return labeled, metrics


def main():
    boundaries = [0, .3, np.nextafter(.3, 1), .6, np.nextafter(.6, 1), 1]
    assert LABELS[bands(boundaries)].tolist() == ['hard', 'hard', 'medium', 'medium', 'easy', 'easy']
    columns = ['qid', 'observed', *MODELS]
    suites = pd.read_parquet(RESULTS/'repeated_suites/predictions.parquet', columns=['seed', *columns])
    years = pd.read_csv(RESULTS/'year_holdouts/predictions.csv', usecols=['test_year', *columns],
                        float_precision='round_trip')
    ids = pd.read_csv(RESULTS/'repeated_suites/test_ids.csv.gz')
    assert suites[['seed','qid']].equals(ids) and len(suites) == 105634
    assert sorted(suites.seed.unique()) == list(range(43,1042))
    assert years.qid.is_unique and years.test_year.value_counts().to_dict() == {2024:257, 2025:214, 2026:201}
    assert years.qid.str[:4].astype(int).eq(years.test_year).all()
    assert set(suites.qid) == set(years.qid)
    np.testing.assert_array_equal(suites.observed, years.set_index('qid').loc[suites.qid, 'observed'])
    OUT.mkdir(exist_ok=True)
    summaries = []
    for dataset, frame, split in [('suites', suites, 'seed'), ('years', years, 'test_year')]:
        labeled, metrics = evaluate(frame, split)
        assert len(metrics) == frame[split].nunique()*len(MODELS)
        if dataset == 'suites':
            labeled.to_csv(OUT/'suites_labels.csv.gz', index=False, compression={'method':'gzip', 'mtime':0})
        else:
            labeled.to_csv(OUT/'years_labels.csv', index=False)
            print(metrics.round(5).to_string(index=False))
        metrics.to_csv(OUT/f'{dataset}_metrics.csv', index=False)
        mean = metrics.groupby('model')[METRICS].mean().sort_values('macro_f1', ascending=False)
        mean.insert(0, 'dataset', dataset)
        summaries.append(mean)
        print(mean.round(6).to_string())
        reference = metrics.drop_duplicates(split)
        print('Always medium accuracy', (reference.true_medium / reference.test_n).mean())
        print('Missing predictions by category', metrics[['pred_easy','pred_medium','pred_hard']].eq(0).sum().to_dict())
        print('Mean share predicted medium', (metrics.pred_medium / metrics.test_n).groupby(metrics.model).mean())
    pd.concat(summaries).to_csv(OUT/'summary.csv')


if __name__ == '__main__':
    main()

