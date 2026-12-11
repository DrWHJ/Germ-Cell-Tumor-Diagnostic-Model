import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk


def geometry(a, b):
    return (
        a.GetDimension() == b.GetDimension() == 3
        and a.GetSize() == b.GetSize()
        and all(
            np.allclose(f(a), f(b), atol=1e-5, rtol=0)
            for f in (
                lambda v: v.GetDirection(),
                lambda v: v.GetOrigin(),
                lambda v: v.GetSpacing(),
            )
        )
    )


def counts(x, roi=None):
    if x.ndim != 3 or not np.isin(x, (0, 1, 2)).all():
        raise ValueError("labels")
    if roi is not None:
        if roi.shape != x.shape or not np.isin(roi, (0, 1)).all():
            raise ValueError("roi")
        x = x[roi != 0]
    a, b = int(np.sum(x == 1)), int(np.sum(x == 2))
    return dict(
        n_negative=a,
        n_positive=b,
        score=b / (a + b) if a + b else np.nan,
        vote=int(b >= a) if a + b else np.nan,
    )


def vote(seg, mask=None):
    im = sitk.ReadImage(str(seg))
    roi = None
    if mask is not None:
        m = sitk.ReadImage(str(mask))
        if not geometry(m, im):
            raise ValueError("geometry")
        roi = sitk.GetArrayFromImage(m)
    return counts(sitk.GetArrayFromImage(im), roi)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("predictions", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--roi", type=Path)
    args = p.parse_args()
    files = sorted(args.predictions.glob("*.nii.gz"))
    if not files:
        raise ValueError("predictions")
    pd.DataFrame(
        [
            {"id": f.name[:-7], **vote(f, args.roi / f.name if args.roi else None)}
            for f in files
        ]
    ).to_csv(args.output, index=False)
