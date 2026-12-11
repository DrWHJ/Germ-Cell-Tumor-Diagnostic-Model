import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import precision_recall_curve, roc_curve
import statsmodels.api as sm
from statsmodels.stats.proportion import proportion_confint
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning


def numbers(y, p, cut):
    order = np.argsort(-p, kind="stable")
    s, t = p[order], y[order]
    end = np.flatnonzero(np.r_[np.diff(s) != 0, True])
    tp = np.cumsum(t)[end]
    fp = end + 1 - tp
    a, b = sum(y), len(y) - sum(y)
    auc = np.trapz(np.r_[0, tp / a], np.r_[0, fp / b])
    ap = np.sum(np.diff(np.r_[0, tp]) * tp / (end + 1)) / a
    vote = p >= cut
    hit = np.sum(vote & (y == 1))
    f1 = 2 * hit / max(vote.sum() + a, 1)
    return np.array([auc, ap, np.mean((p - y) ** 2), f1])


def draws(y, n):
    rng = np.random.default_rng(42)
    groups = [np.flatnonzero(y == i) for i in np.unique(y)]
    for _ in range(n):
        yield np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])


def calibration(y, p):
    l = logit(np.clip(p, 1e-6, 1 - 1e-6))
    for k, X, offset, j in (
        ("intercept", np.ones((len(y), 1)), l, 0),
        ("slope", sm.add_constant(l, has_constant="add"), None, 1),
    ):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", PerfectSeparationWarning)
                if np.linalg.matrix_rank(X) < X.shape[1]:
                    raise ValueError(k)
                fit = sm.GLM(y, X, offset=offset, family=sm.families.Binomial()).fit()
                if not fit.converged:
                    raise ValueError(k)
                yield k, fit.params[j], *fit.conf_int()[j]
        except (
            ValueError,
            FloatingPointError,
            np.linalg.LinAlgError,
            PerfectSeparationWarning,
        ):
            yield k, np.nan, np.nan, np.nan


def evaluate(d, folder, n=2000):
    if (
        d.index.has_duplicates
        or not d.y.isin((0, 1)).all()
        or not d.score.dropna().between(0, 1).all()
        or not d.threshold.between(0, 1).all()
        or d.threshold.nunique() != 1
    ):
        raise ValueError("predictions")
    metrics, dca, curves, bins, coverage = [], [], [], [], []
    for cohort, all_rows in d.groupby("cohort"):
        g = all_rows.dropna(subset=["score"]).sort_index()
        y, p = g.y.to_numpy(int), g.score.to_numpy(float)
        coverage.append(
            dict(
                cohort=cohort,
                total=len(all_rows),
                scored=len(g),
                no_score=len(all_rows) - len(g),
                events=int(y.sum()),
            )
        )
        if len(np.unique(y)) < 2:
            continue
        for method, cut in (("development", g.threshold.iloc[0]), ("common", 0.5)):
            vals = numbers(y, p, cut)
            boot = np.array([numbers(y[ix], p[ix], cut) for ix in draws(y, n)])
            ci = np.quantile(boot, [0.025, 0.975], axis=0).T

            def add(k, value, lo, hi):
                metrics.append(
                    dict(
                        cohort=cohort,
                        rule=method,
                        threshold=cut,
                        metric=k,
                        value=value,
                        lower=lo,
                        upper=hi,
                    )
                )

            for j, k in enumerate(("AUROC", "AP", "Brier", "F1")):
                add(k, vals[j], *ci[j])
            b = p >= cut
            for k, ok, mask in (
                ("sensitivity", b, y == 1),
                ("specificity", ~b, y == 0),
                ("accuracy", b == y, np.ones(len(y), bool)),
                ("PPV", y == 1, b),
                ("NPV", y == 0, ~b),
            ):
                total, hits = int(mask.sum()), int(ok[mask].sum())
                add(
                    k,
                    hits / total if total else np.nan,
                    *(
                        proportion_confint(hits, total, method="wilson")
                        if total
                        else (np.nan, np.nan)
                    ),
                )
        for k, val, lo, hi in calibration(y, p):
            metrics.append(dict(cohort=cohort, metric=k, value=val, lower=lo, upper=hi))
        q = min(5, max(1, len(g) // 5))
        groups = (
            pd.qcut(g.score, q=q, duplicates="drop")
            if p.min() < p.max()
            else np.zeros(len(g))
        )
        for _, h in g.groupby(groups, observed=True):
            bins.append(
                dict(
                    cohort=cohort,
                    n=len(h),
                    predicted=h.score.mean(),
                    observed=h.y.mean(),
                )
            )
        f, t, c = roc_curve(y, p)
        curves.extend(
            dict(cohort=cohort, curve="ROC", x=x, y=z, threshold=v)
            for x, z, v in zip(f, t, c)
        )
        precision, recall, c = precision_recall_curve(y, p)
        curves.extend(
            dict(cohort=cohort, curve="PR", x=x, y=z, threshold=v)
            for x, z, v in zip(recall, precision, np.r_[c, np.nan])
        )
        for c in np.arange(1, 100) / 100:
            b = p >= c
            benefit = (np.sum(b & (y == 1)) - np.sum(b & (y == 0)) * c / (1 - c)) / len(
                y
            )
            dca.append(
                dict(
                    cohort=cohort,
                    threshold=c,
                    model=benefit,
                    all=y.mean() - (1 - y.mean()) * c / (1 - c),
                    none=0,
                )
            )
    for name, rows in (
        ("metrics", metrics),
        ("dca", dca),
        ("curves", curves),
        ("calibration", bins),
        ("coverage", coverage),
    ):
        pd.DataFrame(rows).to_csv(folder / (name + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("predictions")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    evaluate(pd.read_csv(a.predictions, dtype={"id": str}).set_index("id"), a.output)
