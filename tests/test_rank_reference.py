"""Regression checks for the patient-grouped first-stage selector."""

import unittest

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gct_pipeline.radiomics.selection import Selection, _group_splits, _summarize, rank_features


class RankReferenceTest(unittest.TestCase):
    def test_grouped_nested_selection_matches_sklearn_reference(self):
        rng = np.random.default_rng(54)
        patients = np.repeat([f"P{i:03}" for i in range(60)], 2)
        y = np.repeat(np.tile([0, 1], 30), 2)
        values = rng.normal(size=(len(y), 8))
        values[:, 2] += 2 * y
        values[::11, 0] = np.nan
        x = pd.DataFrame(values, columns=list("abcdefgh"), index=patients)
        # Constant and duplicate columns are known exclusions before ANOVA.
        x["copy_of_a"] = x.a
        x["constant"] = 12
        x["empty"] = np.nan
        result = rank_features(x, y, repeats=1)
        nonredundant = x.iloc[:, :8]
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
        counts = pd.Series(0, index=x.columns.drop("empty"))
        for i, (train, valid) in enumerate(cv.split(x, y, patients), 1):
            inner = StratifiedGroupKFold(3, shuffle=True, random_state=42 + i)
            pipe = make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler(),
                SelectKBest(f_classif, k="all"),
                LogisticRegression(penalty="l1", solver="liblinear", class_weight="balanced",
                                   max_iter=5000, random_state=42),
            )
            # Ten original candidates yield k=10 or 'all'. Filtering leaves eight,
            # so either value fits the same eight columns, with k=10 winning ties.
            model = GridSearchCV(
                pipe, {"logisticregression__C": np.logspace(-2, 1, 4)},
                scoring="roc_auc", cv=list(inner.split(train, y[train], patients[train])),
            ).fit(nonredundant.iloc[train], y[train])
            record = result.folds.iloc[i - 1]
            self.assertEqual(record.best_anova_k, 10)
            self.assertEqual(record.best_C, model.best_params_["logisticregression__C"])
            prediction = model.predict_proba(nonredundant.iloc[valid])[:, 1]
            self.assertAlmostEqual(record.valid_auc, roc_auc_score(y[valid], prediction))
            keep = abs(model.best_estimator_[-1].coef_[0]) > 1e-8
            counts.loc[nonredundant.columns[keep]] += 1
        observed = result.frequency.set_index("feature").selected_count.to_dict()
        self.assertEqual(observed, counts.to_dict())
        self.assertEqual(result.names, [c for c in x if c in set(counts[counts >= 4].index)])
        data = x.drop(columns="empty").add_prefix("T1__")
        data["age"] = rng.integers(5, 50, len(data))
        data["sex"] = rng.integers(0, 2, len(data))
        data["scanner"] = np.where(data.T1__c > data.T1__c.median(), "GE", "Siemens")
        fold_selection = Selection(repeats=1).fit(data, y)
        self.assertEqual(fold_selection.names_, ["T1__" + name for name in result.names])

    def test_small_groups_and_fallback(self):
        patients = np.repeat(["a", "b", "c", "d", "e", "f"], 2)
        y = np.repeat([0, 0, 0, 1, 1, 1], 2)
        folds = _group_splits(y, patients, 5, 42)
        self.assertLessEqual(len(folds), 3)
        for train, valid in folds:
            self.assertFalse(set(patients[train]) & set(patients[valid]))
            self.assertEqual(set(y[valid]), {0, 1})
        features = list("mlkjihgfedcba")
        counts = np.array([0] + [1] * 12)
        result = _summarize(features, counts, [{}] * 5)
        self.assertEqual(result.names, list("jihgfedcba"))
        result = _summarize(["d", "c", "b", "a"], np.array([0, 1, 0, 2]), [{}] * 5)
        self.assertEqual(result.names, ["c", "a"])
        with self.assertRaisesRegex(RuntimeError, "no features"):
            _summarize(["a", "b"], np.zeros(2, int), [{}] * 5)

    def test_fixed_features_fit_only_training_combat(self):
        rng = np.random.default_rng(2)
        x = pd.DataFrame(rng.normal(size=(40, 5)), columns=[f"T1__{i}" for i in range(5)])
        x["age"] = rng.integers(8, 40, len(x))
        x["sex"] = rng.integers(0, 2, len(x))
        x["scanner"] = ["GE", "Siemens"] * 20
        train = x.iloc[:30]
        original = train.copy()
        selected = Selection(fixed_features=["T1__3", "T1__0"]).fit(train)
        pd.testing.assert_frame_equal(train, original)
        self.assertEqual(selected.names_, ["T1__3", "T1__0"])
        held = x.iloc[30:].copy()
        expected = selected.combat_.transform(held)[:, [3, 0]]
        np.testing.assert_allclose(selected.transform(held), expected)
        with self.assertRaisesRegex(ValueError, "missing"):
            Selection(fixed_features=["T1__missing"]).fit(train)
        with self.assertRaisesRegex(ValueError, "scanner"):
            selected.transform(held.assign(scanner="unseen"))
