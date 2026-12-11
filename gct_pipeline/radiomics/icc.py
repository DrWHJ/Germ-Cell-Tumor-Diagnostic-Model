import argparse

import numpy as np
import pandas as pd

from gct_pipeline.data.cases import cases


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("manifest", "manual", "auto", "output"):
        p.add_argument(k)
    a = p.parse_args()
    d = cases(a.manifest)
    ids = d.index[d.cohort.eq("development")]

    def read(f):
        return (
            pd.read_csv(f, dtype={"id": str})
            .set_index("id", verify_integrity=True)
            .loc[ids]
        )

    u, v = read(a.manual), read(a.auto)
    if set(u.columns) != set(v.columns):
        raise ValueError("features")
    rows = []
    for f in u:
        x = np.stack([u[f], v[f]], axis=1)
        x = x[np.isfinite(x).all(1)]
        n, k = x.shape
        est = np.nan
        if n >= 2:
            mean = x.mean()
            mr = k * np.var(x.mean(1), ddof=1)
            mc = n * np.var(x.mean(0), ddof=1)
            me = ((x - x.mean(0) - x.mean(1)[:, None] + mean) ** 2).sum() / (
                (k - 1) * (n - 1)
            )
            den = mr + (k - 1) * me + k * (mc - me) / n
            if den != 0:
                est = (mr - me) / den
        rows.append(dict(feature=f, n=n, icc=est))
    pd.DataFrame(rows).to_csv(a.output, index=False)
