import argparse
import json
from pathlib import Path
import subprocess
import sys

from gct_pipeline.modeling.persistence import load_model
import numpy as np
import pandas as pd
import SimpleITK as sitk

from gct_pipeline.data.cases import SEQ
from gct_pipeline.paths import environment
from gct_pipeline.segmentation.imaging import link
from gct_pipeline.segmentation.vote import geometry, vote


def predict(d, seq, model, work):
    src, out = work / "in", work / "out"
    for i, r in d.iterrows():
        ref = sitk.ReadImage(r[seq[0]])
        for j, s in enumerate(seq):
            if not geometry(ref, sitk.ReadImage(r[s])):
                raise ValueError((i, s))
            link(r[s], src / f"{i}_{j:04}.nii.gz")
    env = {**environment(neural=True), "nnUNet_compile": "false"}
    subprocess.run(
        [
            sys.executable,
            "-m",
            "gct_pipeline.segmentation.network",
            "predict",
            "-i",
            str(src),
            "-o",
            str(out),
            "-m",
            str(model),
            "-f",
            "all",
        ],
        env=env,
        check=True,
    )
    return pd.Series({i: str(out / (i + ".nii.gz")) for i in d.index})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--features", type=Path)
    a = p.parse_args()
    cfg = json.loads((a.run / "config.json").read_text())
    models = json.loads((a.run / "frozen.json").read_text())
    d = pd.read_csv(a.manifest, dtype={"id": str, "scanner": str}).set_index(
        "id", verify_integrity=True
    )
    if (
        d.index.hasnans
        or not d.index.str.fullmatch(r"[A-Za-z0-9_-]+").all()
        or d.index.str.lower().duplicated().any()
    ):
        raise ValueError("id")
    for key in [*SEQ, "manual"]:
        if key in d:
            d[key] = d[key].map(
                lambda x: str((a.manifest.resolve().parent / x).resolve())
            )
    a.output.mkdir(parents=True, exist_ok=False)
    masks = (
        predict(d, SEQ, a.run / models["roi"], a.output / "roi")
        if "roi" in models
        else d.get("manual")
    )
    out = pd.DataFrame(index=d.index)
    if "class" in models:
        labels = predict(d, cfg["seq"], a.run / models["class"], a.output / "class")
        out = pd.DataFrame(
            [vote(labels[i], masks[i]) for i in d.index], index=d.index
        ).rename(columns={"score": "fraction"})
    if cfg["branch"] == "DL":
        out["score"], cut = out.fraction, 0.5
    else:
        package = load_model(a.run / "model.joblib")
        cut = package["threshold"]
        valid = out.vote.notna() if "vote" in out else pd.Series(True, index=d.index)
        if cfg["branch"] in ("RA", "FU") and not a.features:
            valid &= masks.map(
                lambda f: np.any(sitk.GetArrayFromImage(sitk.ReadImage(str(f))) != 0)
            )
        good = d.loc[valid]
        out["score"] = np.nan
        if len(good):
            x = None
            if cfg["branch"] in ("RA", "FU"):
                if a.features:
                    if cfg["source"] != "manual":
                        raise ValueError("features")
                    x = (
                        pd.read_csv(a.features, dtype={"id": str})
                        .set_index("id", verify_integrity=True)
                        .loc[good.index]
                    )
                else:
                    from gct_pipeline.radiomics.features import extract, extractor

                    x = extract(
                        good,
                        masks,
                        cfg["seq"],
                        extractor(cfg["scale"], cfg["width"], cfg["bins"]),
                    )
            dp = out.loc[valid, "vote"] if "vote" in out else None
            z = package["design"].transform(good, x, dp)
            out.loc[valid, "score"] = package["model"].predict_proba(z)[:, 1]
    out["threshold"] = cut
    out["call"] = (out.score >= cut).astype("Int64").where(out.score.notna())
    out.to_csv(a.output / "predictions.csv")
