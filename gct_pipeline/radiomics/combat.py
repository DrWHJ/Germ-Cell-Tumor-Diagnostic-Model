import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class Combat(BaseEstimator, TransformerMixin):
    def fit(self, x, y=None):
        if x.scanner.isna().any() or not x.sex.isin((0, 1)).all():
            raise ValueError("scanner/sex")
        self.cols_ = [c for c in x if "__" in c]
        v = x[self.cols_].to_numpy(dtype=float, copy=True)
        v[~np.isfinite(v)] = np.nan
        self.med_ = np.nan_to_num(np.nanmedian(v, axis=0))
        v = np.where(np.isfinite(v), v, self.med_)
        b, inv, n = np.unique(x.scanner, return_inverse=True, return_counts=True)
        if min(n) < 2:
            raise ValueError(("scanner", b[n < 2].tolist()))
        self.batch_ = list(b)
        cov = x[["age", "sex"]].to_numpy(float)
        if not np.isfinite(cov).all():
            raise ValueError("age/sex")
        self.cov_ = cov.std(0) > 0
        design = np.column_stack((np.eye(len(b))[inv], cov[:, self.cov_]))
        if np.linalg.matrix_rank(design) != design.shape[1]:
            raise ValueError("scanner/age/sex rank")
        beta = np.linalg.lstsq(design, v, rcond=None)[0]
        self.base_ = (n / len(x)) @ beta[: len(b)]
        self.bio_ = beta[len(b) :]
        sd = np.sqrt(np.mean((v - design @ beta) ** 2, axis=0))
        self.ok_ = sd > 1e-8
        self.sd_ = np.where(self.ok_, sd, 1.0)
        z = ((v - self.base_ - cov[:, self.cov_] @ self.bio_) / self.sd_)[:, self.ok_]
        if z.shape[1] < 2:
            raise ValueError("features")
        self.params_ = {}
        for i, k in enumerate(b):
            w = z[inv == i]
            g, d = w.mean(0), w.var(0, ddof=1).clip(1e-8)
            gm, gv = g.mean(), max(g.var(ddof=1), 1e-8)
            m, s = d.mean(), max(d.var(ddof=1), 1e-8)
            a, h = 2 + m * m / s, m * (1 + m * m / s)
            u, t = g, d
            for _ in range(1000):
                un = (gv * len(w) * g + t * gm) / (gv * len(w) + t)
                tn = (h + ((w - un) ** 2).sum(0) / 2) / (a + len(w) / 2 - 1)
                err = max(
                    np.max(abs(un - u) / np.maximum(abs(u), 1e-8)),
                    np.max(abs(tn - t) / np.maximum(t, 1e-8)),
                )
                u, t = un, tn
                if err < 1e-4:
                    break
            else:
                raise ArithmeticError("ComBat")
            self.params_[k] = u, np.sqrt(t)
        return self

    def transform(self, x):
        v = x[self.cols_].to_numpy(float)
        v = np.where(np.isfinite(v), v, self.med_)
        c = x[["age", "sex"]].to_numpy(float)
        if (
            not np.isfinite(c).all()
            or not x.sex.isin((0, 1)).all()
            or not x.scanner.isin(self.batch_).all()
        ):
            raise ValueError(
                ("scanner/age/sex", list(set(x.scanner) - set(self.batch_)))
            )
        mu = self.base_ + c[:, self.cov_] @ self.bio_
        z = (v - mu) / self.sd_
        for k in x.scanner.unique():
            ix = np.ix_(x.scanner.eq(k).to_numpy(), self.ok_)
            u, t = self.params_[k]
            z[ix] = (z[ix] - u) / t
        z[:, ~self.ok_] = 0
        return z * self.sd_ + mu
