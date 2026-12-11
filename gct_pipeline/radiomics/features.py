import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from radiomics import featureextractor

from gct_pipeline.data.cases import SEQ, cases


def same(a, b):
    if (
        a.GetDimension() != 3
        or b.GetDimension() != 3
        or a.GetSize() != b.GetSize()
        or any(
            not np.allclose(f(a), f(b), atol=1e-5, rtol=0)
            for f in (
                lambda i: i.GetSpacing(),
                lambda i: i.GetOrigin(),
                lambda i: i.GetDirection(),
            )
        )
    ):
        raise ValueError("geometry")


def extractor(scale, width, bins):
    if (
        scale <= 0
        or (width is None) == (bins is None)
        or (width is not None and width <= 0)
        or (bins is not None and bins < 2)
    ):
        raise ValueError("discretization")
    kw = {"binWidth": width} if width is not None else {"binCount": bins}
    e = featureextractor.RadiomicsFeatureExtractor(
        normalize=True,
        normalizeScale=scale,
        resampledPixelSpacing=[1, 1, 1],
        interpolator="sitkBSpline",
        force2D=False,
        additionalInfo=False,
        **kw,
    )
    e.disableAllImageTypes()
    for k, v in (
        ("Original", {}),
        ("LoG", {"sigma": [2.0, 3.0, 4.0, 5.0]}),
        ("Wavelet", {}),
    ):
        e.enableImageTypeByName(k, customArgs=v)
    e.disableAllFeatures()
    for k in ("shape", "firstorder", "glcm", "gldm", "glrlm", "glszm", "ngtdm"):
        e.enableFeatureClassByName(k)
    return e


def extract(d, masks, seq, e):
    rows = []
    for i, r in d.iterrows():
        m = sitk.ReadImage(str(masks.loc[i]))
        if not set(np.unique(sitk.GetArrayViewFromImage(m))) <= {0, 1}:
            raise ValueError((i, "mask"))
        row = {}
        for s in seq:
            im = sitk.ReadImage(r[s])
            same(im, m)
            values = e.execute(im, m, label=1)
            if len(values) != 1223:
                raise ValueError((i, s, len(values)))
            row.update({s + "__" + k: float(v) for k, v in values.items()})
        rows.append(row)
    return pd.DataFrame(rows, index=d.index)


def main():
    p = argparse.ArgumentParser(fromfile_prefix_chars="@")
    p.add_argument("manifest")
    p.add_argument("mask")
    p.add_argument("output", type=Path)
    p.add_argument("--seq", nargs="+", choices=SEQ, default=SEQ)
    p.add_argument("--scale", required=True, type=float)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--width", type=float)
    g.add_argument("--bins", type=int)
    a = p.parse_args()
    d = cases(a.manifest)
    m = d[a.mask].map(lambda f: (Path(a.manifest).resolve().parent / f).resolve())
    x = extract(d, m, a.seq, extractor(a.scale, a.width, a.bins))
    x.to_csv(a.output)
    a.output.with_suffix(".json").write_text(
        json.dumps(vars(a), default=str), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
