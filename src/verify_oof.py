"""Read-only verification from uci-secom.csv, with optional archived OOF comparison."""
from importlib import import_module
import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
import eval_framework as ef

torch.set_num_threads(2)
ad = import_module('05_anomaly_detection')
models = {'xgb': import_module('03_supervised_xgb').xgb_fit_predict,
          'if': ad.fit_predict_if, 'ae': ad.fit_predict_ae, 'lof': ad.fit_predict_lof}


def select(x):
    return list(x.columns[(x.isna().mean() <= .5) & (x.nunique() > 1)])


def report(labels, scores, name):
    k = round(len(labels) * .05)
    order = np.argsort(-scores, kind='stable')
    hits = labels[order[:k]].sum()
    print(name, 'AP', round(average_precision_score(labels, scores), 6),
          'k TP FP FN', k, hits, k-hits, labels.sum()-hits,
          'cutoff tie', scores[order[k-1]] == scores[order[k]], flush=True)


def paired(y, a, b):
    # Conditional on fixed OOF scores. Omits refit and serial dependence.
    rng = np.random.default_rng(42)
    diff = []
    for _ in range(3000):
        idx = rng.integers(len(y), size=len(y))
        diff.append(average_precision_score(y[idx], a[idx]) -
                    average_precision_score(y[idx], b[idx]))
    print('AE minus IF AP paired interval:', np.quantile(diff, [.025, .975]), flush=True)


def main():
    dev, hold = ef.time_split(ef.load_raw())
    x = dev[ef.feature_columns(dev)]
    y, yt = dev.y.to_numpy(), hold.y.to_numpy()
    assert (len(y), y.sum(), len(yt), yt.sum()) == (1175, 90, 392, 14)
    cols = select(x)
    print('development features:', len(cols), flush=True)
    archive = ef.DATA_PROC / 'oof_scores.parquet'
    if archive.exists():
        old = pd.read_parquet(archive)
        for col in [ef.TIME_COL, 'y']:
            np.testing.assert_array_equal(old[col], dev[col])
    splits = []
    for r in range(5):
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=ef.SEED+r).split(x, y):
            splits.append((r, tr, va, select(x.iloc[tr])))
    print('fold filters differing from global:', sum(c != cols for _, _, _, c in splits))
    scores = {}
    for name, fit in models.items():
        original, local = np.full((2, 5, len(y)), np.nan)
        for r, tr, va, c in splits:
            def predict(features):
                return fit(x.iloc[tr][features], y[tr], x.iloc[va][features])
            original[r, va] = predict(cols)
            local[r, va] = original[r, va] if cols == c else predict(c)
        assert np.isfinite([original, local]).all()
        s = original.mean(axis=0)
        scores[name] = local.mean(axis=0)
        if archive.exists():
            print('max difference from archive:', np.max(abs(old['score_'+name]-s)))
            report(y, old['score_'+name].to_numpy(), name+' archived')
        report(y, s, name+' dev filter')
        report(y, scores[name], name+' fold filter')
        test = fit(x[cols], y, hold[cols])
        report(yt, test, name+' temporal')
        cal = IsotonicRegression(out_of_bounds='clip').fit(scores[name], y)
        flag = cal.predict(test) >= 1/21
        fp, fn = (flag & (yt == 0)).sum(), ((~flag) & (yt == 1)).sum()
        print('temporal FP FN cost', fp, fn, fp+20*fn, flush=True)
    paired(y, scores['ae'], scores['if'])


if __name__ == '__main__':
    main()
