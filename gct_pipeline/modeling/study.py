import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import ParameterGrid
from threadpoolctl import threadpool_limits

from gct_pipeline.data.cases import SEQ, cases, endpoint, folds
from gct_pipeline.modeling.design import Provider
from gct_pipeline.modeling.models import build_model_configs


def candidates(tr, a):
    configs = build_model_configs(int(endpoint(tr, a.task).value_counts().min()))
    model = a.model
    if model == "study":
        model = (
            ("CatBoost" if a.task == "primary" else "SVM-rbf")
            if a.branch == "FU"
            else "all"
        )
    if model == "all" and len(configs) != 16:
        raise ImportError("catboost/lightgbm/xgboost")
    names = list(configs) if model == "all" else [model]
    return [
        (k, params, configs[k][0])
        for k in names
        for params in ParameterGrid(configs[k][1])
    ]


def trial(spec, splits):
    name, params, base = spec
    scores = []
    for x, y, v, label in splits:
        m = clone(base).set_params(**params).fit(x, y)
        p = m.predict_proba(v)[:, 1]
        if not np.isfinite(p).all():
            return np.nan
        scores.append(roc_auc_score(label, p))
    return np.mean(scores)


def search(configs, splits, jobs, out):
    def score(s):
        with threadpool_limits(limits=1):
            try:
                return trial(s, splits)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                return np.nan

    values = joblib.Parallel(n_jobs=jobs)(joblib.delayed(score)(s) for s in configs)
    pd.DataFrame(
        [
            dict(model=s[0], params=json.dumps(s[1]), auc=v)
            for s, v in zip(configs, values)
        ]
    ).to_csv(out, index=False)
    return configs[int(np.nanargmax(values))]


def train(tr, va, a, source):
    if (
        va.cohort.eq("development").any()
        or not va.index.is_unique
        or len(tr.index.intersection(va.index))
    ):
        raise ValueError("The final evaluation must contain held-out patients only")
    source.prepare(tr)

    def get(t, v):
        x, y, xv, design = source.view(t, v)
        return (x, y, xv, endpoint(v, a.task).to_numpy()), design

    outer = []
    scores = pd.Series(index=tr.index, dtype=float)
    configs = candidates(tr, a)
    for i, (t, v) in enumerate(folds(tr, a.task)):
        inner = [get(u, w)[0] for u, w in folds(t, a.task)]
        name, params, model = search(configs, inner, a.jobs, a.work / f"grid_{i}.csv")
        batch, design = get(t, v)
        outer.append(batch)
        x, y, xv, _ = batch
        scores.loc[v.index] = (
            clone(model).set_params(**params).fit(x, y).predict_proba(xv)[:, 1]
        )
        info = dict(
            model=name,
            params=params,
            feature_selection_scope=(
                a.feature_selection_scope if a.branch in ("RA", "FU") else None
            ),
            validation=v.index.tolist(),
            selected=getattr(getattr(design, "selector", None), "names_", []),
        )
        (a.work / f"fold_{i}.json").write_text(json.dumps(info))
    name, params, base = search(configs, outer, a.jobs, a.work / "grid_final.csv")
    x, y, xv, design = source.view(tr, va)
    m = clone(base).set_params(**params).fit(x, y)
    cutoff = youden(endpoint(tr, a.task), scores)
    joblib.dump(
        dict(
            model=m,
            design=design,
            threshold=cutoff,
            task=a.task,
            source=a.source,
            seq=a.seq,
            config=params,
        ),
        a.work / "model.joblib",
    )
    return scores, pd.Series(m.predict_proba(xv)[:, 1], index=va.index), cutoff


def youden(y, p):
    f, t, cut = roc_curve(y, p, drop_intermediate=False)
    ok = np.isfinite(cut) & (cut >= 0) & (cut <= 1)
    return float(cut[ok][np.argmax((t - f)[ok])]) if ok.any() and np.ptp(p) > 0 else 0.5


def main():
    p = argparse.ArgumentParser(fromfile_prefix_chars="@")
    p.add_argument("manifest")
    p.add_argument("work", type=Path)
    p.add_argument("--task", choices=["primary", "subtype"], required=True)
    p.add_argument("--branch", choices=["CL", "RA", "DL", "FU"], required=True)
    p.add_argument("--source", choices=["auto", "manual"], default="auto")
    p.add_argument("--seq", choices=SEQ, nargs="+", default=SEQ)
    p.add_argument("--features", type=Path)
    p.add_argument("--network-cache", type=Path)
    p.add_argument("--scale", type=float)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--width", type=float)
    g.add_argument("--bins", type=int)
    p.add_argument("--model", default="study")
    p.add_argument("--net", choices=["GCTUNet", "GCTMedNeXt"], default="GCTMedNeXt")
    p.add_argument("--no-markers", action="store_true")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument(
        "--feature-selection-scope", choices=("development", "fold"), default="development",
        help="Select radiomic names once on development patients or anew in each training partition",
    )
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    if a.repeats < 1 or len(set(a.seq)) != len(a.seq):
        p.error("repeats/seq")
    if a.features and (a.source != "manual" or a.branch not in ("RA", "FU")):
        p.error("features/source")
    if (
        a.branch in ("RA", "FU")
        and not a.features
        and (a.scale is None or a.width is None and a.bins is None)
    ):
        p.error("scale/width/bins")
    d = cases(a.manifest)
    controls = d[d.cohort.eq("development") & d.diagnosis.eq("other")]
    if a.task == "subtype":
        d = d[d.diagnosis.ne("other")]
    tr, va = d[d.cohort.eq("development")], d[d.cohort.ne("development")]
    if not len(va):
        raise ValueError("evaluation")
    matrix = None
    if a.features:
        matrix = pd.read_csv(a.features, dtype={"id": str}).set_index(
            "id", verify_integrity=True
        )
        matrix = matrix[
            [c for c in matrix if any(c.startswith(s + "__") for s in a.seq)]
        ]
        if not len(matrix.columns):
            raise ValueError("features")
    a.work.mkdir(parents=True, exist_ok=False)
    (a.work / "config.json").write_text(json.dumps(vars(a), default=str, indent=2))
    from gct_pipeline.segmentation.imaging import Imaging

    source = Provider(
        a,
        Imaging(a.network_cache or a.work / "networks", a.task, a.net, a.seq, controls),
        matrix,
    )
    if a.branch == "DL":
        oof = pd.concat([source.inputs(t, v)[1] for t, v in folds(tr, a.task)])
        pred, threshold = source.inputs(tr, va)[1], 0.5
    else:
        oof, pred, threshold = train(tr, va, a, source)
    frozen = {}
    for (stage, ids, seq, net), path in source.im.models.items():
        wanted = (
            tr.index.union(controls.index)
            if stage == "roi" and a.task == "subtype"
            else tr.index
        )
        if set(ids) == set(wanted):
            frozen[stage] = os.path.relpath(path, a.work.resolve())
    (a.work / "frozen.json").write_text(json.dumps(frozen))
    out = d[["cohort"]].assign(
        y=endpoint(d, a.task), score=pd.concat([oof, pred]), threshold=threshold
    )
    out.to_csv(a.work / "predictions.csv")
    from gct_pipeline.evaluation.evaluate import evaluate

    evaluate(out, a.work)


if __name__ == "__main__":
    main()
