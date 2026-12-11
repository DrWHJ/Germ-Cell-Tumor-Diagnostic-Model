import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from gct_pipeline.data.cases import endpoint
from gct_pipeline.modeling import design, study
from gct_pipeline.radiomics import selection


def ranking(names):
    return selection.FeatureRanking(
        list(names),
        pd.DataFrame({
            "feature": names,
            "selected_count": [5] * len(names),
            "selection_frequency": [1.0] * len(names),
        }),
        pd.DataFrame({"fold": range(1, 6)}),
    )


class FeatureSelectionScopeTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        count = 72
        rng = np.random.default_rng(310)
        row = np.arange(count)
        cases = pd.DataFrame({
            "cohort": ["development"] * 60 + ["internal"] * 4 + ["external"] * 4 + ["temporal"] * 4,
            "diagnosis": np.where(row % 2, "germinoma", "other"),
            "age": rng.integers(5, 65, count),
            "sex": (row // 3) % 2,
            "location": np.where(row % 3, "sellar", "pineal"),
            "scanner": np.where(row % 4 < 2, "scanner-A", "scanner-B"),
        }, index=[f"case-{v:03d}" for v in row])
        self.development = cases.iloc[:60]
        self.evaluation = cases.iloc[60:]
        self.features = pd.DataFrame(
            rng.normal(size=(count, 4)), index=cases.index,
            columns=["T1__one", "T1__two", "T1__three", "T1__four"],
        )

    def provider(self, scope, branch="RA", source="manual"):
        args = SimpleNamespace(
            feature_selection_scope=scope, branch=branch, source=source,
            seq=["T1"], no_markers=True, repeats=1, task="primary", jobs=1, work=self.work,
        )
        return design.Provider(args, None, self.features)

    def test_shared_names_keep_fold_specific_harmonization(self):
        provider = self.provider("development")
        names = ["T1__four", "T1__two"]
        observed_fits = []
        combat_fit = selection.Combat.fit

        def fit_combat(instance, values):
            observed_fits.append(tuple(values.index))
            return combat_fit(instance, values)

        with patch.object(design, "rank_features", return_value=ranking(names)) as rank, \
             patch.object(selection, "rank_features", side_effect=AssertionError("unexpected second ranking")), \
             patch.object(selection.Combat, "fit", fit_combat):
            provider.prepare(self.development)
            ranked_features, outcomes = rank.call_args.args
            pd.testing.assert_frame_equal(ranked_features, self.features.loc[self.development.index])
            pd.testing.assert_series_equal(outcomes, endpoint(self.development, "primary"))
            for train in (self.development.iloc[:38], self.development.iloc[18:]):
                x, _, held, fitted = provider.view(train, self.evaluation)
                self.assertEqual(list(fitted.selector.names_), names)
                self.assertEqual(x.shape, (len(train), len(names)))
                self.assertEqual(held.shape, (len(self.evaluation), len(names)))
                self.assertEqual(observed_fits[-1], tuple(train.index))
                np.testing.assert_allclose(
                    fitted.selector.combat_.med_,
                    self.features.loc[train.index].median().to_numpy(),
                )
            self.assertEqual(len(observed_fits), 2)
            rank.assert_called_once()
        saved = json.loads((self.work / "development_features.json").read_text())
        self.assertEqual(saved["selected"], names)
        self.assertEqual(saved["development_patients"], len(self.development))
        self.assertTrue((self.work / "feature_selection_frequency.csv").is_file())
        self.assertTrue((self.work / "feature_selection_fold_records.csv").is_file())

    def test_automatic_fusion_shared_ranking_uses_out_of_fold_inputs(self):
        provider = self.provider("development", "FU", "auto")
        calls = []

        def imaging_inputs(train, held):
            calls.append((set(train.index), set(held.index)))
            return self.features.loc[held.index], pd.Series(0, index=held.index)

        with patch.object(provider, "inputs", side_effect=imaging_inputs), \
             patch.object(design, "rank_features", return_value=ranking(["T1__one"])) as rank:
            provider.prepare(self.development)
        dev_ids = set(self.development.index)
        seen = set()
        for training, predicted in calls:
            self.assertFalse(training & predicted)
            self.assertEqual(training | predicted, dev_ids)
            self.assertFalse(seen & predicted)
            seen.update(predicted)
        self.assertEqual(len(calls), 5)
        self.assertEqual(seen, dev_ids)
        self.assertListEqual(rank.call_args.args[0].index.tolist(), self.development.index.tolist())

    def test_fold_scope_reselects_on_each_training_partition(self):
        provider = self.provider("fold")
        partitions = (self.development.iloc[:38], self.development.iloc[18:])
        choices = (["T1__one", "T1__two"], ["T1__three", "T1__four"])
        with patch.object(design, "rank_features", side_effect=AssertionError("unexpected shared ranking")), \
             patch.object(selection, "rank_features", side_effect=[ranking(x) for x in choices]) as rank:
            provider.prepare(self.development)
            for train, expected in zip(partitions, choices):
                _, _, _, fitted = provider.view(train, self.evaluation)
                self.assertEqual(list(fitted.selector.names_), expected)
                inputs, outcomes = rank.call_args.args
                pd.testing.assert_frame_equal(inputs, self.features.loc[train.index])
                np.testing.assert_array_equal(outcomes, endpoint(train, "primary"))
            self.assertEqual(rank.call_count, 2)
        self.assertIsNone(provider.fixed_features)
        self.assertFalse((self.work / "development_features.json").exists())

    def test_development_scope_rejects_mixed_patients_and_unprepared_use(self):
        provider = self.provider("development")
        with self.assertRaises(ValueError):
            provider.view(self.development, self.evaluation)
        for invalid in (
            self.development.iloc[:0],
            pd.concat([self.development, self.evaluation]),
            pd.concat([self.development, self.development.iloc[:1]]),
        ):
            with self.subTest(n=len(invalid)), self.assertRaises(ValueError):
                provider.prepare(invalid)
        with patch.object(design, "rank_features", return_value=ranking(["T1__one"])) as rank:
            provider.prepare(self.development)
            with self.assertRaises(ValueError):
                provider.prepare(self.development.iloc[4:])
            rank.assert_called_once()
        with self.assertRaises(ValueError):
            provider.view(self.development, self.development.iloc[:4])

    def test_study_train_prepares_before_cv_and_scores_all_held_patients(self):
        provider = self.provider("development")
        candidate = [("LogisticRegression", {}, LogisticRegression(max_iter=300))]
        with patch.object(study, "candidates", return_value=candidate), \
             patch.object(design, "rank_features", return_value=ranking(["T1__two"])) as rank:
            oof, held, threshold = study.train(
                self.development, self.evaluation, provider.a, provider,
            )
        rank.assert_called_once()
        self.assertListEqual(rank.call_args.args[0].index.tolist(), self.development.index.tolist())
        self.assertListEqual(oof.index.tolist(), self.development.index.tolist())
        self.assertListEqual(held.index.tolist(), self.evaluation.index.tolist())
        self.assertTrue(np.isfinite(oof).all() and np.isfinite(held).all())
        self.assertTrue(0 <= threshold <= 1)
        for path in self.work.glob("fold_*.json"):
            record = json.loads(path.read_text())
            self.assertEqual(record["selected"], ["T1__two"])
            self.assertTrue(set(record["validation"]).issubset(self.development.index))
        self.assertEqual(len(list(self.work.glob("fold_*.json"))), 5)


if __name__ == "__main__":
    unittest.main()
