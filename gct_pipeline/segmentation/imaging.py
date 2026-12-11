import argparse
import hashlib
import json
import os
from pathlib import Path
from functools import lru_cache
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import SimpleITK as sitk

from gct_pipeline.data.cases import SEQ, cases, endpoint, folds
from gct_pipeline.segmentation.vote import geometry, vote

from gct_pipeline.paths import ROOT, environment

HERE = Path(__file__).resolve().parent


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    if not str(src).lower().endswith(".nii.gz"):
        sitk.WriteImage(sitk.ReadImage(str(src)), str(dst))
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


@lru_cache(maxsize=None)
def digest(path, size, time):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(path):
    stat = Path(path).stat()
    return digest(str(path), stat.st_size, stat.st_mtime_ns)


class Imaging:
    def __init__(
        self, root, task, net="GCTMedNeXt", seq=SEQ, controls=None, roi_seq=SEQ
    ):
        self.root = Path(root).resolve()
        self.task, self.net, self.seq = task, net, tuple(seq)
        self.controls = controls
        self.roi_seq = tuple(roi_seq)
        self.models = {}
        self.outputs = {}

    def apply(self, tr, va, stage):
        if stage == "roi" and self.task == "subtype" and self.controls is not None:
            tr = pd.concat([tr, self.controls]).sort_index()
        if (
            len(tr.index.intersection(va.index))
            or not tr.cohort.eq("development").all()
        ):
            raise ValueError("split")
        seq = self.roi_seq if stage == "roi" else self.seq
        key = (stage, tuple(tr.index), tuple(seq), self.net)
        inputs = tuple(
            (
                i,
                tuple(fingerprint(r[s]) for s in (*seq, "manual")),
                r.diagnosis if stage == "class" else None,
            )
            for i, r in tr.iterrows()
        )
        version = tuple(
            fingerprint(p) for p in (HERE / "trainers.py", HERE / "network.py", HERE / "imaging.py", ROOT / "environment/requirements-net.txt")
        )
        h = hashlib.sha256(
            repr(
                (key, self.task if stage == "class" else None, inputs, version)
            ).encode()
        ).hexdigest()[:24]
        folder = self.root / h
        name = "Dataset501_GCT"
        env = {
            **environment(neural=True),
            "nnUNet_raw": str(folder / "raw"),
            "nnUNet_preprocessed": str(folder / "prep"),
            "nnUNet_results": str(folder / "results"),
            "nnUNet_compile": "false",
        }
        def run(*args):
            subprocess.run(list(map(str, args)), check=True, env=env)

        model_dir = folder / "results" / name / (self.net + "__nnUNetPlans__3d_fullres")
        if (folder / "train.ok").is_file() and (
            model_dir / "fold_all" / "checkpoint_final.pth"
        ).is_file():
            self.models[key] = model_dir
        if key not in self.models:
            folder.mkdir(parents=True, exist_ok=False)
            raw = folder / "raw" / name
            (raw / "labelsTr").mkdir(parents=True)
            labels = (
                {"background": 0, "tumor": 1}
                if stage == "roi"
                else {"background": 0, "negative": 1, "positive": 2}
            )
            y = None if stage == "roi" else endpoint(tr, self.task)
            for i, r in tr.iterrows():
                ref = sitk.ReadImage(r.manual)
                arr = sitk.GetArrayViewFromImage(ref)
                if not np.isin(arr, (0, 1)).all() or not np.any(arr):
                    raise ValueError((i, "manual"))
                for j, s in enumerate(seq):
                    if not geometry(ref, sitk.ReadImage(r[s])):
                        raise ValueError((i, s))
                    link(r[s], raw / "imagesTr" / f"{i}_{j:04}.nii.gz")
                target = sitk.Cast(ref, sitk.sitkUInt8) * (
                    1 if stage == "roi" else 1 + int(y[i])
                )
                sitk.WriteImage(target, str(raw / "labelsTr" / (i + ".nii.gz")))
            (raw / "dataset.json").write_text(
                json.dumps(
                    dict(
                        channel_names=dict(enumerate(seq)),
                        labels=labels,
                        numTraining=len(tr),
                        file_ending=".nii.gz",
                    )
                )
            )
            run(
                "nnUNetv2_plan_and_preprocess",
                "-d",
                501,
                "-c",
                "3d_fullres",
                "--verify_dataset_integrity",
            )
            plan = folder / "prep" / name / "nnUNetPlans.json"
            data = json.loads(plan.read_text())
            cfg = data["configurations"]["3d_fullres"]
            cfg["batch_size"] = 2
            if self.net == "GCTMedNeXt":
                cfg["patch_size"] = [
                    max(16, int(n) // 16 * 16) for n in cfg["patch_size"]
                ]
            plan.write_text(json.dumps(data))
            run(
                sys.executable,
                "-m",
                "gct_pipeline.segmentation.network",
                "train",
                501,
                "3d_fullres",
                "all",
                "-tr",
                self.net,
            )
            self.models[key] = (
                folder / "results" / name / (self.net + "__nnUNetPlans__3d_fullres")
            )
            (folder / "train.ok").touch()
        new = va.loc[[i for i in va.index if (key, i) not in self.outputs]]
        if len(new):
            tag = hashlib.sha256(
                repr(
                    tuple(
                        (i, tuple(fingerprint(r[s]) for s in seq))
                        for i, r in new.iterrows()
                    )
                ).encode()
            ).hexdigest()[:20]
            src, dst = folder / ("in_" + tag), folder / ("out_" + tag)
            if (dst / "predict.ok").is_file() and all(
                (dst / (i + ".nii.gz")).is_file() for i in new.index
            ):
                self.outputs.update(
                    {(key, i): str(dst / (i + ".nii.gz")) for i in new.index}
                )
                return pd.Series(
                    [self.outputs[key, i] for i in va.index], index=va.index
                )
            for i, r in new.iterrows():
                ref = sitk.ReadImage(r[seq[0]])
                for j, s in enumerate(seq):
                    if not geometry(ref, sitk.ReadImage(r[s])):
                        raise ValueError((i, s))
                    link(r[s], src / f"{i}_{j:04}.nii.gz")
            run(
                sys.executable,
                "-m",
                "gct_pipeline.segmentation.network",
                "predict",
                "-i",
                src,
                "-o",
                dst,
                "-m",
                self.models[key],
                "-f",
                "all",
            )
            for i in new.index:
                f = dst / (i + ".nii.gz")
                if not f.is_file():
                    raise FileNotFoundError(f)
                self.outputs[key, i] = str(f)
            (dst / "predict.ok").touch()
        return pd.Series([self.outputs[key, i] for i in va.index], index=va.index)

    def predict(self, tr, va, source, need_vote):
        masks = self.apply(tr, va, "roi") if source == "auto" else va.manual
        out = masks.rename("mask").to_frame()
        if need_vote:
            seg = self.apply(tr, va, "class")
            for i in va.index:
                for k, v in vote(seg[i], masks[i]).items():
                    out.loc[i, k] = v
            out["segmentation"] = seg
        return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument("work", type=Path)
    p.add_argument("--task", choices=["primary", "subtype"], default="primary")
    p.add_argument("--source", choices=["manual", "auto"], default="auto")
    p.add_argument("--net", choices=["GCTUNet", "GCTMedNeXt"], default="GCTMedNeXt")
    p.add_argument("--seq", nargs="+", choices=SEQ, default=SEQ)
    a = p.parse_args()
    d = cases(a.manifest)
    controls = d[d.cohort.eq("development") & d.diagnosis.eq("other")]
    if a.task == "subtype":
        d = d[~d.diagnosis.eq("other")]
    tr, va = d[d.cohort.eq("development")], d[~d.cohort.eq("development")]
    a.work.mkdir(parents=True, exist_ok=False)
    im = Imaging(a.work, a.task, a.net, a.seq, controls)
    rows = []
    for j, (t, v) in enumerate(folds(tr, a.task)):
        rows.append(im.predict(t, v, a.source, True).assign(fold=j))
    if len(va):
        rows.append(im.predict(tr, va, a.source, True).assign(fold=-1))
    pd.concat(rows).join(d[["cohort"]]).to_csv(a.work / "votes.csv")


if __name__ == "__main__":
    main()
