import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from gct_pipeline.data.cases import clinical, endpoint, folds
from gct_pipeline.radiomics.selection import Selection


class Design:
    def __init__(self, branch, markers=True, repeats=5):
        self.branch, self.markers, self.repeats = branch, markers, repeats

    def fit(self, d, x, y):
        if self.branch in ("RA", "FU"):
            self.selector = Selection(self.repeats).fit(
                pd.concat([d[["age", "sex", "scanner"]], x], axis=1), y
            )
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
        self.cache = {}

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

    def view(self, tr, va):
        a = self.a
        if a.source == "auto" and a.branch == "RA" or a.branch == "FU":
            parts = [self.inputs(t, v) for t, v in folds(tr, a.task)]
            x = pd.concat([q[0] for q in parts]).loc[tr.index]
            dp = (
                pd.concat([q[1] for q in parts]).loc[tr.index]
                if a.branch == "FU"
                else None
            )
        else:
            x, dp = self.inputs(tr, tr)
        v, dv = self.inputs(tr, va)
        y = endpoint(tr, a.task)
        design = Design(a.branch, not a.no_markers, a.repeats).fit(tr, x, y)
        return (
            design.transform(tr, x, dp),
            y.to_numpy(),
            design.transform(va, v, dv),
            design,
        )
