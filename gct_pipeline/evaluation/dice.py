import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

from gct_pipeline.data.cases import cases
from gct_pipeline.evaluation.evaluate import draws
from gct_pipeline.segmentation.vote import geometry


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument("masks")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    d = cases(a.manifest)
    m = pd.read_csv(a.masks, dtype={"id": str}).set_index("id", verify_integrity=True)
    rows = []
    for i, f in m.iterrows():
        r = d.loc[i]
        h, v = sitk.ReadImage(r.manual), sitk.ReadImage(f["mask"])
        if not geometry(h, v):
            raise ValueError(i)
        x, y = sitk.GetArrayFromImage(h), sitk.GetArrayFromImage(v)
        if not np.isin(x, (0, 1)).all() or not np.isin(y, (0, 1)).all() or not x.any():
            raise ValueError(i)
        ml = np.prod(h.GetSpacing()) / 1000
        rows.append(
            dict(
                id=i,
                cohort=r.cohort,
                gct=int(r.diagnosis != "other"),
                dice=2 * np.sum((x > 0) & (y > 0)) / (x.sum() + y.sum()),
                reference_ml=x.sum() * ml,
                predicted_ml=y.sum() * ml,
            )
        )
    result = pd.DataFrame(rows)
    result.to_csv(a.output, index=False)
    summary = []
    for c, g in result.groupby("cohort"):
        z = g.dice.to_numpy()
        lo, hi = np.quantile(
            [z[ix].mean() for ix in draws(g.gct.to_numpy(), 1000)], [0.025, 0.975]
        )
        summary.append(dict(cohort=c, mean=z.mean(), lower=lo, upper=hi, n=len(g)))
    pd.DataFrame(summary).to_csv(
        a.output.with_name(a.output.stem + "_summary.csv"), index=False
    )
