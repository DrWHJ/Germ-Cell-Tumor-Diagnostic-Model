import argparse
import os
import subprocess
from pathlib import Path

import SimpleITK as sitk

from gct_pipeline.data.cases import SEQ, cases
from gct_pipeline.radiomics.features import same


def run(*args):
    subprocess.run(
        list(map(str, args)),
        check=True,
        env={**os.environ, "FSLOUTPUTTYPE": "NIFTI_GZ"},
    )


def prepare(r, folder):
    folder.mkdir(parents=True, exist_ok=False)
    corrected = {}
    for s in SEQ:
        corrected[s] = folder / (s + "_n4.nii.gz")
        run("N4BiasFieldCorrection", "-d", 3, "-i", r[s], "-o", corrected[s])
    ref = corrected["T1C"]
    brain = folder / "brain.nii.gz"
    run("bet", ref, brain, "-m")
    mask = sitk.Cast(
        sitk.ReadImage(str(folder / "brain_mask.nii.gz")) > 0, sitk.sitkUInt8
    )
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(mask)
    box = stats.GetBoundingBox(1)
    for s in SEQ:
        f = corrected[s]
        if s != "T1C":
            run(
                "antsRegistrationSyNQuick.sh",
                "-d",
                3,
                "-f",
                ref,
                "-m",
                f,
                "-t",
                "r",
                "-o",
                folder / (s + "_"),
            )
            f = folder / (s + "_Warped.nii.gz")
        im = sitk.ReadImage(str(f))
        same(im, mask)
        dest = folder / (s + ".nii.gz")
        sitk.WriteImage(
            sitk.RegionOfInterest(sitk.Mask(im, mask), box[3:], box[:3]), str(dest)
        )
        r[s] = str(dest.resolve())
    if r.get("manual"):
        im = sitk.ReadImage(r.manual)
        same(im, mask)
        if sitk.GetArrayViewFromImage(im).max() > 1:
            raise ValueError("manual")
        cropped = sitk.RegionOfInterest(im, box[3:], box[:3])
        if (sitk.GetArrayFromImage(im) != 0).sum() != (
            sitk.GetArrayFromImage(cropped) != 0
        ).sum():
            raise ValueError("crop")
        dest = folder / "manual.nii.gz"
        sitk.WriteImage(cropped, str(dest))
        r.manual = str(dest.resolve())
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument("work", type=Path)
    a = p.parse_args()
    d = cases(a.manifest, labeled=False)
    for i in d.index:
        d.loc[i] = prepare(d.loc[i].copy(), a.work / i)
    d.to_csv(a.work / "cases.csv")
