import argparse
from pathlib import Path

import pandas as pd

from gct_pipeline.data.cases import SEQ, cases, folds
from gct_pipeline.segmentation.imaging import Imaging


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument("work", type=Path)
    p.add_argument("--seq", nargs="+", choices=SEQ, default=SEQ)
    p.add_argument("--net", choices=["GCTMedNeXt", "GCTUNet"], default="GCTMedNeXt")
    a = p.parse_args()
    d = cases(a.manifest)
    tr, va = d[d.cohort.eq("development")], d[d.cohort.ne("development")]
    a.work.mkdir(parents=True, exist_ok=False)
    im = Imaging(a.work, "primary", a.net, roi_seq=a.seq)
    rows = [
        im.apply(t, v, "roi").rename("mask").to_frame().assign(fold=j)
        for j, (t, v) in enumerate(folds(tr, "primary"))
    ]
    if len(va):
        rows.append(im.apply(tr, va, "roi").rename("mask").to_frame().assign(fold=-1))
    pd.concat(rows).join(d[["cohort"]]).to_csv(a.work / "masks.csv")
