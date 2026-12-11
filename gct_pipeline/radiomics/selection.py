from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from gct_pipeline.radiomics.combat import Combat


@dataclass
class FeatureRanking:
    """Selected columns in input order and the two first-stage audit tables."""

    names: list
    frequency: pd.DataFrame
    folds: pd.DataFrame


def _group_splits(y, patients, maximum, seed):
    per_patient = pd.Series(y, index=patients).groupby(level=0).first()
    highest = min(maximum, int(per_patient.value_counts().min()))
    for n_splits in range(highest, 1, -1):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(cv.split(y, y, patients))
        if all(np.unique(y[a]).size == np.unique(y[b]).size == 2 for a, b in splits):
            return splits
    raise ValueError("Unable to form patient-grouped folds containing both classes")


def _screen(train, y, valid):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    a, b = imputer.fit_transform(train), imputer.transform(valid)

    keep = []
    for col in range(a.shape[1]):
        counts = np.sort(np.unique(a[:, col], return_counts=True)[1])
        if len(counts) < 2:
            continue
        near_constant = len(counts) / len(a) < 0.01 and counts[-1] / counts[-2] > 19
        if not near_constant:
            keep.append(col)
    if not keep:
        raise ValueError("No nonconstant radiomic features in this training fold")

    # Compare each candidate with every preceding column, including previously dropped columns.
    ranks = rankdata(a[:, keep], axis=0)
    ranks -= ranks.mean(axis=0)
    ranks /= np.linalg.norm(ranks, axis=0)
    columns = []
    for start in range(0, len(keep), 128):
        end = min(start + 128, len(keep))
        correlations = np.abs(ranks[:, :end].T @ ranks[:, start:end])
        earlier = np.arange(end)[:, None] < np.arange(start, end)
        high = correlations > 0.90
        # At the exact cutoff reproduce the source script's pandas comparison.
        for left, right in np.argwhere(earlier & (np.abs(correlations - 0.90) < 1e-14)):
            pair = a[:, [keep[left], keep[start + right]]]
            high[left, right] = abs(pd.DataFrame(pair).corr(method="spearman").iat[0, 1]) > 0.90
        columns.extend(np.asarray(keep)[start:end][~(high & earlier).any(axis=0)])
    columns = np.asarray(columns)
    scaler = StandardScaler().fit(a[:, columns])
    a, b = scaler.transform(a[:, columns]), scaler.transform(b[:, columns])
    f_scores = f_classif(a, y)[0]
    f_scores[np.isnan(f_scores)] = np.finfo(float).min
    order = np.argsort(f_scores, kind="mergesort")
    return a, b, columns, order


def _lasso(screened, y, k, c):
    a, b, columns, order = screened
    # SelectKBest breaks ties using stable argsort and passes columns in original order.
    kept = np.arange(len(order)) if k == "all" else np.sort(order[-k:])
    model = LogisticRegression(
        C=c, penalty="l1", solver="liblinear", class_weight="balanced",
        max_iter=5000, random_state=42,
    ).fit(a[:, kept], y)
    return model, b[:, kept], columns[kept][np.abs(model.coef_[0]) > 1e-8]


def _rank(data, y, repeats, dataset):
    columns = data.columns
    patients = pd.Index(data.index, dtype="string").str.strip()
    y = np.asarray(y)
    if y.shape != (len(data),) or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected one binary label per row and both classes")
    if patients.hasnans or (patients == "").any():
        raise ValueError("Missing patient identifier")
    if pd.Series(y, index=patients).groupby(level=0).nunique().gt(1).any():
        raise ValueError("Conflicting labels for the same patient")
    if not isinstance(repeats, (int, np.integer)) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    y = y.astype(int)
    patients = patients.to_numpy(dtype=str)
    counts = np.zeros(len(columns), dtype=int)
    k_values = [k for k in (10, 20, 50, 100) if k <= len(columns)] + ["all"]
    grid = list(product(k_values, np.logspace(-2, 1, 4)))
    records = []
    for repeat in range(repeats):
        outer = _group_splits(y, patients, 5, 42 + repeat)
        for fold, (train, valid) in enumerate(outer, 1):
            scores = []
            inner = _group_splits(y[train], patients[train], 3, 42 + repeat * 100 + fold)
            for subtrain, subvalid in inner:
                tr, va = train[subtrain], train[subvalid]
                screened = _screen(data.iloc[tr], y[tr], data.iloc[va])
                split_scores = []
                for k, c in grid:
                    estimator, features, _ = _lasso(screened, y[tr], k, c)
                    split_scores.append(roc_auc_score(y[va], estimator.decision_function(features)))
                scores.append(split_scores)
            k, c = grid[int(np.argmax(np.mean(scores, axis=0)))]
            screened = _screen(data.iloc[train], y[train], data.iloc[valid])
            estimator, features, picked = _lasso(screened, y[train], k, c)
            counts[picked] += 1
            records.append(dict(
                dataset=dataset, repeat=repeat + 1, fold=fold,
                train_rows=len(train), valid_rows=len(valid),
                train_patients=len(np.unique(patients[train])),
                valid_patients=len(np.unique(patients[valid])),
                selected_feature_count=len(picked),
                valid_auc=roc_auc_score(y[valid], estimator.predict_proba(features)[:, 1]),
                best_anova_k=k, best_C=float(c),
            ))
    return _summarize(columns, counts, records)


def _summarize(columns, counts, records):
    frequency = pd.DataFrame({
        "feature": columns, "selected_count": counts, "total_outer_folds": len(records),
        "selection_frequency": counts / len(records),
    }).sort_values(["selected_count", "feature"], ascending=[False, True], ignore_index=True)
    chosen = frequency.loc[frequency.selection_frequency >= 0.8, "feature"]
    if chosen.empty:
        chosen = frequency.loc[frequency.selected_count > 0, "feature"].head(10)
    if chosen.empty:
        raise RuntimeError("L1 selected no features in any training partition")
    selected = set(chosen)
    ordered_names = [name for name in columns if name in selected]
    return FeatureRanking(ordered_names, frequency, pd.DataFrame(records))


def rank_features(features, y, repeats=5, *, dataset="Four"):
    """Rank unharmonized candidate values as in the original first-stage script.

    The DataFrame index supplies patient groups, which may repeat. Labels are
    positional 0/1 values. Supply only radiomic candidates, in their original order.
    References to selected columns can be reused on unchanged source values.
    """
    if not isinstance(features, pd.DataFrame) or features.columns.has_duplicates:
        raise ValueError("Expected a DataFrame with distinct feature names")
    data = features.apply(pd.to_numeric, errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(axis="columns", how="all")
    if data.empty:
        raise ValueError("No numeric radiomic candidates")
    return _rank(data, y, repeats, dataset)


class Selection(BaseEstimator, TransformerMixin):
    """Select names on input features. Fit ComBat on this training partition."""

    def __init__(self, repeats=5, fixed_features=None):
        self.repeats = repeats
        self.fixed_features = fixed_features

    def fit(self, x, y=None):
        columns = [name for name in x if "__" in name]
        if self.fixed_features is None:
            ranking = rank_features(x[columns], y, repeats=self.repeats, dataset="training")
            self.names_ = ranking.names
            self.frequencies_ = dict(zip(ranking.frequency.feature, ranking.frequency.selected_count))
        else:
            if isinstance(self.fixed_features, str):
                raise ValueError("fixed_features must be a sequence of feature names")
            self.names_ = list(self.fixed_features)
            if not self.names_ or len(set(self.names_)) != len(self.names_):
                raise ValueError("Fixed feature names must be nonempty and unique")
            missing = sorted(set(self.names_) - set(columns))
            if missing:
                raise ValueError(f"Fixed radiomic features missing from training inputs: {missing}")
            self.frequencies_ = {}
        self.combat_ = Combat().fit(x)
        indices = {name: i for i, name in enumerate(self.combat_.cols_)}
        self.indices_ = [indices[name] for name in self.names_]
        return self

    def transform(self, x):
        return self.combat_.transform(x)[:, self.indices_]
