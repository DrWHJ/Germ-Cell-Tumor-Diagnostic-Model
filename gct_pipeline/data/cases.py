import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

SEQ = ("T1", "T1C", "T2", "FLAIR")
COHORT = ("development", "internal", "external", "temporal")
DX = ("other", "germinoma", "nggct", "mixed")


def cases(path, labeled=True):
    d = pd.read_csv(
        path, dtype={"id": str, "scanner": str}, keep_default_na=False, na_values=[""]
    )
    if (
        d.id.isna().any()
        or not d.id.str.fullmatch(r"[A-Za-z0-9_-]+").all()
        or d.id.str.lower().duplicated().any()
    ):
        raise ValueError("id")
    if labeled and (not d.cohort.isin(COHORT).all() or not d.diagnosis.isin(DX).all()):
        raise ValueError("cohort/diagnosis")
    for k in [*SEQ, "manual"]:
        if k in d:
            d[k] = [
                str((Path(path).resolve().parent / x).resolve())
                if pd.notna(x)
                else None
                for x in d[k]
            ]
    return d.set_index("id").sort_index()


def endpoint(d, task):
    if task == "primary":
        return d.diagnosis.ne("other").astype(int)
    if task != "subtype" or d.diagnosis.eq("other").any():
        raise ValueError(task)
    return d.diagnosis.isin(("nggct", "mixed")).astype(int)


def folds(d, task, n=5, seed=42):
    y = endpoint(d, task)
    if len(y.unique()) != 2 or y.value_counts().min() < n:
        raise ValueError("folds")
    for a, b in StratifiedKFold(n, shuffle=True, random_state=seed).split(d, y):
        yield d.iloc[a], d.iloc[b]


def clinical(d, markers=True):
    x = d[["age", "sex", "location"]].copy()
    if (
        x.isna().any().any()
        or not x.sex.isin((0, 1)).all()
        or not np.isfinite(x.age).all()
    ):
        raise ValueError("clinical")
    if markers:
        for key in ("afp", "hcg"):
            raw = pd.to_numeric(d[key])
            limit = pd.to_numeric(d[key + "_uln"])
            good = raw.notna()
            if (
                (raw[good] < 0)
                | (limit[good] <= 0)
                | ~np.isfinite(raw[good])
                | ~np.isfinite(limit[good])
            ).any():
                raise ValueError(key)
            x[key] = raw / limit
            for i in d.index[~good]:
                seed = int.from_bytes(
                    hashlib.sha256(f"42/{i}/{key}".encode()).digest()[:8], "little"
                )
                x.loc[i, key] = np.random.default_rng(seed).uniform()
    return x
