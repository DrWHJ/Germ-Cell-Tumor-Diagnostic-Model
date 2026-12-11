import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from gct_pipeline.data.cases import clinical, endpoint, folds
from gct_pipeline.radiomics.selection import Selection, rank_features


class Design:
    def __init__(self, branch, markers=True, repeats=5, fixed_features=None):
        self.branch, self.markers, self.repeats = branch, markers, repeats
        self.fixed_features = fixed_features

    def fit(self, d, x, y):
        if self.branch in ("RA", "FU"):
            self.selector = Selection(
                self.repeats, fixed_features=self.fixed_features
            ).fit(pd.concat([d[["age", "sex", "scanner"]], x], axis=1), y)
        if self.branch in ("CL", "FU"):
            self.encoder = OneHotEncoder(
                handle_unknown="ignore", sparse_output=False
            ).fit(d[["location"]].astype(str))
        return self

    def transform(self, d, x, dp):
        values = []
        if self.branch in ("CL", "FU"):
            c = clinical(d, self.markers)
            values.extend(
                (
                    c.drop(columns="location").to_numpy(float),
                    self.encoder.transform(c[["location"]].astype(str)),
                )
            )
        if self.branch in ("RA", "FU"):
            values.append(
                self.selector.transform(
                    pd.concat([d[["age", "sex", "scanner"]], x], axis=1)
                )
            )
        if self.branch == "FU":
            if not dp.isin((0, 1)).all():
                raise ValueError(("vote", dp.index[dp.isna()].tolist()))
            values.append(dp.to_numpy()[:, None])
        return np.column_stack(values)


class Provider:
    def __init__(self, a, im, matrix=None):
        self.a, self.im, self.matrix = a, im, matrix
        if a.feature_selection_scope not in ("development", "fold"):
            raise ValueError("Unknown radiomic feature selection scope")
        self.cache = {}
        self.fixed_features = None

    @staticmethod
    def _check_development(tr):
        if tr.empty or not tr.index.is_unique or not tr.cohort.eq("development").all():
            raise ValueError("Training requires unique patients from the development cohort only")

    def prepare(self, development):
        """Lock radiomic column names before the downstream classifier splits."""
        self._check_development(development)
        a = self.a
        if a.branch not in ("RA", "FU") or a.feature_selection_scope == "fold":
            return
        if self.fixed_features is not None:
            raise ValueError("Development radiomic feature list is already locked")
        x, _ = self.training_inputs(development)
        if not x.index.equals(development.index):
            raise ValueError("Feature rows must match the development patients in order")
        dataset = "+".join(a.seq)
        result = rank_features(
            x, endpoint(development, a.task), repeats=a.repeats, dataset=dataset
        )
        self.fixed_features = tuple(result.names)
        # Only names cross training partitions. Every downstream fit learns its
        # own harmonization parameters on its training patients.
        result.frequency.to_csv(a.work / "feature_selection_frequency.csv", index=False)
        result.folds.to_csv(a.work / "feature_selection_fold_records.csv", index=False)
        metadata = dict(
            scope="development", task=a.task, source=a.source, sequences=a.seq,
            development_patients=len(development), repeats=a.repeats,
            selection_partitions=len(result.folds), frequency_threshold=0.80,
            used_fallback=not bool(result.frequency["selection_frequency"].ge(0.80).any()),
            selected=self.fixed_features,
        )
        (a.work / "development_features.json").write_text(json.dumps(metadata, indent=2))

    def inputs(self, tr, va):
        a = self.a
        if a.branch == "CL":
            return None, None
        if a.source == "auto" or a.branch in ("FU", "DL"):
            out = self.im.predict(tr, va, a.source, a.branch in ("FU", "DL"))
        else:
            out = (
                va.manual.rename("mask").to_frame()
                if self.matrix is None
                else pd.DataFrame(index=va.index)
            )
        if a.branch == "DL":
            return None, out.score
        if self.matrix is not None:
            x = self.matrix.loc[va.index]
        else:
            from gct_pipeline.radiomics.features import extract, extractor

            e = extractor(a.scale, a.width, a.bins)
            rows = []
            for i in va.index:
                key = (i, out.loc[i, "mask"])
                if key not in self.cache:
                    self.cache[key] = extract(va.loc[[i]], out["mask"], a.seq, e)
                rows.append(self.cache[key])
            x = pd.concat(rows)
        return x, out.vote if a.branch == "FU" else None

    def training_inputs(self, tr):
        """Use out-of-fold masks and votes when an upstream model is involved."""
        a = self.a
        if (a.source == "auto" and a.branch == "RA") or a.branch == "FU":
            parts = [self.inputs(t, v) for t, v in folds(tr, a.task)]
            x = pd.concat([q[0] for q in parts]).loc[tr.index]
            dp = (
                pd.concat([q[1] for q in parts]).loc[tr.index]
                if a.branch == "FU"
                else None
            )
        else:
            x, dp = self.inputs(tr, tr)
        return x, dp

    def view(self, tr, va):
        self._check_development(tr)
        if len(tr.index.intersection(va.index)):
            raise ValueError("Training and prediction patients overlap")
        a = self.a
        if (
            a.branch in ("RA", "FU")
            and a.feature_selection_scope == "development"
            and self.fixed_features is None
        ):
            raise ValueError("Prepare the development radiomic feature list before fitting")
        x, dp = self.training_inputs(tr)
        y = endpoint(tr, a.task)
        design = Design(
            a.branch, not a.no_markers, a.repeats, self.fixed_features
        ).fit(tr, x, y)
        v, dv = self.inputs(tr, va)
        return (
            design.transform(tr, x, dp),
            y.to_numpy(),
            design.transform(va, v, dv),
            design,
        )
