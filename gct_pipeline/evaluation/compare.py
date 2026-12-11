import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from gct_pipeline.evaluation.evaluate import draws, numbers

PAIRS = [
    ("A-FU", "CL"),
    ("M-FU", "CL"),
    ("M-FU", "A-FU"),
    ("A-FU", "A-DL"),
    ("A-FU", "A-RA"),
    ("M-FU", "M-DL"),
    ("M-FU", "M-RA"),
]


def contrast(y, a, b):
    def kernel(p):
        d = p[y == 1, None] - p[None, y == 0]
        return (d > 0) + 0.5 * (d == 0)

    k = kernel(a) - kernel(b)
    est = k.mean()
    se = np.sqrt(
        k.mean(0).var(ddof=1) / k.shape[1] + k.mean(1).var(ddof=1) / k.shape[0]
    )
    pv = 2 * norm.sf(abs(est / se)) if se > 0 else (1.0 if est == 0 else np.nan)
    bs = [
        numbers(y[ix], a[ix], 0.5)[0] - numbers(y[ix], b[ix], 0.5)[0]
        for ix in draws(y, 2000)
    ]
    return est, est - 1.96 * se, est + 1.96 * se, pv, *np.quantile(bs, [0.025, 0.975])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    for name in sorted(set(sum((list(q) for q in PAIRS), []))):
        p.add_argument("--" + name, required=True, dest=name)
    args = vars(p.parse_args())
    out = args.pop("output")
    data = None
    for name, path in args.items():
        f = (
            pd.read_csv(path, dtype={"id": str})
            .set_index("id", verify_integrity=True)
            .sort_index()
        )
        if data is None:
            data = f[["cohort", "y"]].copy()
        pd.testing.assert_frame_equal(data[["cohort", "y"]], f[["cohort", "y"]])
        if not f.score.between(0, 1).all():
            raise ValueError(name)
        data[name] = f.score
    rows = []
    for c, g in data.groupby("cohort"):
        for a, b in PAIRS:
            vals = contrast(g.y.to_numpy(), g[a].to_numpy(), g[b].to_numpy())
            rows.append([c, a, b, *vals])
    r = pd.DataFrame(
        rows,
        columns=[
            "cohort",
            "a",
            "b",
            "diff",
            "lower",
            "upper",
            "p",
            "boot_lower",
            "boot_upper",
        ],
    )
    r["holm"] = (
        r.groupby("cohort")
        .p.transform(lambda v: multipletests(v.fillna(1), method="holm")[1])
        .where(r.p.notna())
    )
    r.to_csv(out, index=False)
