from collections import Counter
from itertools import product

import numpy as np
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from gct_pipeline.radiomics.combat import Combat


def split(y, n, seed):
    if np.bincount(y, minlength=2).min() < n:
        raise ValueError("folds")
    return StratifiedKFold(n, shuffle=True, random_state=seed).split(y, y)


def screen(x, y, v):
    h = Combat().fit(x)
    a, b = h.transform(x), h.transform(v)
    keep = []
    for j in np.flatnonzero(h.ok_):
        c = np.sort(np.unique(a[:, j], return_counts=True)[1])
        if len(c) > 1 and not (len(c) / len(x) < 0.01 and c[-1] / c[-2] > 19):
            keep.append(j)
    r = rankdata(a[:, keep], axis=0)
    r -= r.mean(0)
    r /= np.linalg.norm(r, axis=0)
    sel = []
    for i in range(0, len(keep), 128):
        end = min(i + 128, len(keep))
        corr = np.abs(r[:, :end].T @ r[:, i:end])
        prev = np.arange(end)[:, None] < np.arange(i, end)
        sel.extend(np.asarray(keep)[i:end][~((corr > 0.9) & prev).any(0)])
    if not sel:
        raise ValueError("selection")
    s = StandardScaler().fit(a[:, sel])
    a, b = s.transform(a[:, sel]), s.transform(b[:, sel])
    order = np.argsort(-np.nan_to_num(f_classif(a, y)[0], nan=-np.inf), kind="stable")
    return a[:, order], b[:, order], np.array(sel)[order]


def lasso(z, y, k, c):
    a, b, cols = z
    m = LogisticRegression(
        C=c,
        penalty="l1",
        solver="liblinear",
        class_weight="balanced",
        max_iter=5000,
        random_state=42,
    ).fit(a[:, :k], y)
    return m.decision_function(b[:, :k]), cols[:k][np.abs(m.coef_[0]) > 1e-8]


class Selection(BaseEstimator, TransformerMixin):
    def __init__(self, repeats=5):
        self.repeats = repeats

    def fit(self, x, y):
        y = np.asarray(y, int)
        freq = Counter()
        grid = list(product((10, 20, 50, 100, None), (0.01, 0.1, 1.0, 10.0)))
        for rep in range(self.repeats):
            for j, (tr, va) in enumerate(split(y, 5, 42 + rep)):
                scores = np.zeros(len(grid))
                for a, b in split(y[tr], 3, 43 + 100 * rep + j):
                    z = screen(x.iloc[tr[a]], y[tr[a]], x.iloc[tr[b]])
                    for i, (k, c) in enumerate(grid):
                        scores[i] += roc_auc_score(
                            y[tr[b]], lasso(z, y[tr[a]], k, c)[0]
                        )
                z = screen(x.iloc[tr], y[tr], x.iloc[va])
                _, cols = lasso(z, y[tr], *grid[int(np.argmax(scores))])
                freq.update(cols.tolist())
        self.combat_ = Combat().fit(x)
        order = sorted(freq, key=lambda i: (-freq[i], self.combat_.cols_[i]))
        self.indices_ = [
            i for i in order if freq[i] >= 0.8 * 5 * self.repeats
        ] or order[:10]
        if not self.indices_:
            raise ValueError("selection")
        self.frequencies_ = {self.combat_.cols_[i]: freq[i] for i in order}
        self.names_ = [self.combat_.cols_[i] for i in self.indices_]
        return self

    def transform(self, x):
        return self.combat_.transform(x)[:, self.indices_]
