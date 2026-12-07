"""Backtested multi-model pipeline for hub daily order volume (CH-27).

Feature sets (all targets are log1p(OrderVolume), trained on open rows with volume > 0):
  A  global GBM with hub statistics of the history window, calendar/event/region/refurbishment
     features, recency-weighted.
  B  forecast-origin GBM: each example (origin o, day d >= o) only sees history before o;
     target is relative to the hub's 91-day level.
  C  A's features, target relative to the hub's trailing-year level as known 1..42 days earlier,
     plus hub/region/network momentum features (removes the growth trend trees can't extrapolate).
Learners: LightGBM (lgb), XGBoost (xgb); CatBoost (cat) and Elastic Net (enet) are supported but
were dropped from the final blend. A model is "<set>_<learner>", e.g. C_lgb.

Validation: folds 0-2 are the three 42-day windows before the test period, fold 3 is summer 2014
(same season as the test window). The blend learns non-negative weights + a global scale on the
out-of-fold predictions, then shrinks rows that are likely to be zero (first days after a long
closure) by (1 - P(zero)), which is optimal under RMSLE.

    python -P src/pipeline.py <data_dir>                       # everything -> submission.csv
    python -P src/pipeline.py <data_dir> --stage backtest      # -> work/oof_<model>.csv
    python -P src/pipeline.py <data_dir> --stage final         # -> work/test_<model>.csv
    python -P src/pipeline.py <data_dir> --stage blend         # -> submission.csv
"""
import argparse
import json
import os
import sys
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor, Pool
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solution import DROP, HORIZON, PARAMS, attach_stats, event_features, load, rmsle, rmspe, static_features  # noqa: E402

WORK = "work"
HALFLIFE = 180
MAX_ROUNDS = {"lgb": 3000, "xgb": 3000, "cat": 3000, "enet": 1, "et": 200, "rf": 200, "hr": 1, "nn": 16}
CHECKPOINTS = list(range(250, 3001, 250))
ALL_MODELS = ["A_lgb", "B_lgb", "C_lgb", "A_xgb", "B_xgb", "C_xgb", "C_et", "C_rf", "C_hr", "C_nn", "A_nn", "S_nn", "A_cat", "B_cat", "C_cat", "B_enet"]
FINAL_MODELS = ["A_lgb", "B_lgb", "C_lgb", "A_xgb", "B_xgb", "C_xgb"]  # cat/enet added nothing in the blend
THREADS = os.cpu_count()
CATS_A = ["HubID", "HubFormat", "AssortmentTier", "LoyaltyProgramInterval", "region"]
CATS_B = ["HubFormat", "AssortmentTier", "LoyaltyProgramInterval", "region"]
DROP_ALL = DROP | {"lv", "day_idx", "row"}
LY = 364  # same weekday one year back
MIN_ORIGIN = LY + 91  # need last year's pre-window
ORIGIN_STEP = 14


# ---------------------------------------------------------------- new row features
def regions(full):
    """Cluster hubs by their holiday + school-closure calendar (a proxy for region/state)."""
    c = full[~full.Date.between("2014-07-01", "2014-12-31")]  # 180 hubs have no rows here
    hol = c.pivot(index="HubID", columns="Date", values="RegionalHoliday")
    sch = c.pivot(index="HubID", columns="Date", values="SchoolClosureFlag")
    M = pd.concat([(hol > 0).astype(float).where(hol.notna()), sch], axis=1)
    pat = M.fillna(-1).astype(int).astype(str).agg("".join, axis=1)
    counts = pat.value_counts()
    good = list(counts[counts > 1].index)
    reps = np.stack([M[pat == p].iloc[0].values for p in good])
    out = {}
    for h, p in pat.items():
        if p in good:
            out[h] = good.index(p)
        else:  # incomplete calendar: nearest pattern on the cells we have
            v = M.loc[h].values
            ok = ~np.isnan(v)
            out[h] = int(np.argmin(np.abs(reps[:, ok] - v[ok]).sum(1)))
    return pd.Series(out)


def refurb_features(df):
    """Long closures (>= 5 consecutive closed days) look like refurbishments: demand
    usually spikes after reopening and dips just before closing."""
    closed = df.IsOpen.eq(0)
    new = closed.ne(closed.shift()) | df.HubID.ne(df.HubID.shift()) | df.Date.diff().dt.days.ne(1)
    tmp = df[["HubID", "Date"]].assign(closed=closed, run=new.cumsum())
    runs = tmp.groupby("run").agg(HubID=("HubID", "first"), start=("Date", "min"),
                                  end=("Date", "max"), closed=("closed", "first"))
    runs["len"] = (runs.end - runs.start).dt.days + 1
    long = runs[runs.closed & (runs.len >= 5)]
    left = df[["HubID", "Date"]].reset_index().sort_values("Date")
    back = pd.merge_asof(left, long[["HubID", "end", "len"]].sort_values("end"), left_on="Date",
                         right_on="end", by="HubID", direction="backward", allow_exact_matches=False)
    fwd = pd.merge_asof(left, long[["HubID", "start"]].sort_values("start"), left_on="Date",
                        right_on="start", by="HubID", direction="forward", allow_exact_matches=False)
    back, fwd = back.set_index("index").sort_index(), fwd.set_index("index").sort_index()
    df["days_since_refurb"] = (df.Date - back.end).dt.days.clip(upper=365).fillna(365).values
    df["refurb_len"] = back["len"].fillna(0).values
    df["days_until_refurb"] = (fwd.start - df.Date).dt.days.clip(upper=60).fillna(60).values
    return df


def prepare(data_dir):
    tr, te, hm = load(data_dir)
    tr["is_test"], te["is_test"] = 0, 1
    full = event_features(pd.concat([tr, te], ignore_index=True))  # sorted by hub, date
    full = refurb_features(full)
    full = static_features(full, hm)
    full["region"] = full.HubID.map(regions(full)).astype(int)
    gap_hubs = tr.groupby("HubID").size().lt(800)
    full["gap_hub"] = full.HubID.map(gap_hubs).astype(int)
    full["day_idx"] = (full.Date - full.Date.min()).dt.days
    full["lv"] = np.where((full.IsOpen == 1) & (full.OrderVolume > 0), np.log1p(full.OrderVolume), np.nan)
    full["row"] = np.arange(len(full))
    print("regions:", full.groupby("region").HubID.nunique().to_dict(), flush=True)
    return full


# ---------------------------------------------------------------- model B: forecast-origin features
class LagBuilder:
    def __init__(self, full):
        self.H, self.T = full.HubID.max(), full.day_idx.max() + 1
        self.h, self.d = full.HubID.values - 1, full.day_idx.values
        self.LV = np.full((self.H, self.T), np.nan, np.float32)
        self.LV[self.h, self.d] = full.lv.values
        self.PR = np.zeros((self.H, self.T), np.int8)
        self.PR[self.h, self.d] = full.PromoActive.values
        self.wd = np.zeros(self.T, int)
        self.wd[self.d] = full.Weekday.values
        self.R7 = pd.DataFrame(self.LV.T).rolling(7, center=True, min_periods=1).mean().T.values
        self.wd_row, self.pr_row = full.Weekday.values, full.PromoActive.values
        # cumulative sums for O(1) trailing means over any [a, b) day window
        fin = np.isfinite(self.LV)
        self.CS = np.concatenate([np.zeros((self.H, 1)), np.cumsum(np.where(fin, self.LV, 0), 1)], 1)
        self.CN = np.concatenate([np.zeros((self.H, 1)), np.cumsum(fin, 1)], 1)
        # the same per region (rows 0..R-1) and for the whole network (row R)
        self.hub_reg = full.groupby("HubID").region.first().reindex(range(1, self.H + 1)).fillna(0).astype(int).values
        R = self.hub_reg.max() + 1
        self.NET = R
        self.RCS = np.stack([self.CS[self.hub_reg == r].sum(0) for r in range(R)] + [self.CS.sum(0)])
        self.RCN = np.stack([self.CN[self.hub_reg == r].sum(0) for r in range(R)] + [self.CN.sum(0)])

    def rmean(self, r, a, b):
        """Mean log volume over all hub-days of region r (or NET) in days [a, b)."""
        a, b = np.clip(a, 0, self.T), np.clip(b, 0, self.T)
        n = self.RCN[r, b] - self.RCN[r, a]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n > 0, (self.RCS[r, b] - self.RCS[r, a]) / n, np.nan)

    def wmean(self, h, a, b):
        """Mean log volume of hubs h over days [a, b) (vectorised over rows)."""
        a, b = np.clip(a, 0, self.T), np.clip(b, 0, self.T)
        n = self.CN[h, b] - self.CN[h, a]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n > 0, (self.CS[h, b] - self.CS[h, a]) / n, np.nan), n

    @staticmethod
    def nm(x, axis=-1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(x, axis=axis)

    def hub_level(self, o):
        LV, nm = self.LV, self.nm
        L = {k: nm(LV[:, max(o - k, 0):o]) for k in (7, 14, 28, 91, 182, 364)}
        base = L[91].copy()
        for k in (182, 364):
            base = np.where(np.isnan(base), L[k], base)
        f = {"base": base}
        for k in (7, 14, 28, 182, 364):
            f[f"L{k}_rel"] = L[k] - base
        seg = LV[:, o - 91:o]
        f["open_frac91"] = np.isfinite(seg).mean(1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            f["std91"] = np.nanstd(seg, 1)
        seg2, wd2, pr2 = LV[:, o - 182:o], self.wd[o - 182:o], self.PR[:, o - 182:o]
        f["promo_lift182"] = nm(np.where(pr2 == 1, seg2, np.nan)) - nm(np.where(pr2 == 0, seg2, np.nan))
        dow = np.stack([nm(np.where(self.wd[o - 91:o] == w, seg, np.nan)) for w in range(1, 8)], 1)
        pdow = np.stack([np.stack([nm(np.where((wd2 == w) & (pr2 == p), seg2, np.nan)) for w in range(1, 8)], 1)
                         for p in (0, 1)], 1)
        ly_pre = nm(LV[:, o - LY - 91:o - LY])
        f["ly_shift"] = nm(LV[:, o - LY:o - LY + HORIZON]) - ly_pre
        f["ly_level_vs_now"] = ly_pre - base  # yoy growth
        return f, dow - base[:, None], pdow - base[:, None, None], ly_pre

    def frame(self, rows, o, rowfeats):
        """Features for row indices `rows` (all with day >= o), using history < o only."""
        f, dow, pdow, ly_pre = self.hub_level(o)
        h, d = self.h[rows], self.d[rows]
        wd, pr = self.wd_row[rows], self.pr_row[rows]
        X = rowfeats.iloc[rows].reset_index(drop=True)
        for k, v in f.items():
            X[k] = v[h]
        X["horizon"] = d - o
        X["dow_rel"] = dow[h, wd - 1]
        X["pdow_rel"] = pdow[h, pr, wd - 1]
        X["ly_day"] = self.LV[h, d - LY] - ly_pre[h]
        X["ly_r7"] = self.R7[h, d - LY] - ly_pre[h]
        X["ly_promo"] = self.PR[h, d - LY]
        X["ly2_day"] = np.where(d - 2 * LY >= 0, self.LV[h, np.maximum(d - 2 * LY, 0)], np.nan) - ly_pre[h]
        return X


# ---------------------------------------------------------------- data per feature set
def recency(dates, ref):
    return 0.5 ** ((ref - dates).dt.days.values / HALFLIFE) + 0.2


def data_a(full, cut, pred_mask):
    hist = full[(full.is_test == 0) & (full.Date < cut)]
    fa = attach_stats(full, hist)
    feats = [c for c in fa.columns if c not in DROP_ALL]
    tm = (fa.Date < cut) & (fa.is_test == 0) & fa.lv.notna()
    Xp = fa.loc[pred_mask, feats].reset_index(drop=True)
    return dict(X=fa.loc[tm, feats].reset_index(drop=True), y=fa.loc[tm, "lv"].values,
                w=recency(fa.loc[tm, "Date"], cut), Xp=Xp, off=np.zeros(len(Xp)), cats=CATS_A,
                rows=np.where(tm.values)[0], rows_p=np.where(pred_mask.values)[0])


def _level_feats(lb, h, d, end):
    """Hub level as known at `end` (exclusive): trailing 364-day mean + recent momentum."""
    T, n = lb.wmean(h, end - 364, end)
    f = {"lvl_T364": T, "lvl_n364": n}
    for k in (7, 28, 91):
        f[f"lvl_L{k}"] = lb.wmean(h, end - k, end)[0] - T
    f["lvl_ly_r7"] = np.where(d >= LY, lb.R7[h, np.maximum(d - LY, 0)], np.nan) - T
    # region / network momentum and last year's seasonal shape (date-level effects that a
    # per-row tree cannot average across hubs by itself)
    for tag, r in (("reg", lb.hub_reg[h]), ("net", np.full(len(h), lb.NET))):
        RT = lb.rmean(r, end - 364, end)
        for k in (28, 91):
            f[f"{tag}_L{k}"] = lb.rmean(r, end - k, end) - RT
        f[f"{tag}_ly"] = lb.rmean(r, d - LY - 3, d - LY + 4) - lb.rmean(r, end - 2 * LY, end - LY)
    return f


def data_c(full, lb, cut, pred_mask, seed=0):
    """Feature set A, but the target is log volume minus the hub's trailing-year level as it
    was known 1..42 days earlier (random lag for training rows, the true horizon at
    forecast time). Removes the growth trend that trees cannot extrapolate."""
    d = data_a(full, cut, pred_mask)
    rng = np.random.default_rng(seed)
    c = (cut - full.Date.min()).days
    rows, rows_p = d["rows"], d["rows_p"]
    lag = rng.integers(1, HORIZON + 1, len(rows))
    dd = lb.d[rows]
    f = _level_feats(lb, lb.h[rows], dd, dd - lag + 1)
    keep = (f["lvl_n364"] >= 100) & np.isfinite(f["lvl_T364"])
    X = d["X"].assign(lag=lag, **f)[keep].reset_index(drop=True)
    y = d["y"][keep] - f["lvl_T364"][keep]
    lag_p = lb.d[rows_p] - c + 1
    fp = _level_feats(lb, lb.h[rows_p], lb.d[rows_p], np.full(len(rows_p), c))
    fp["lvl_T364"] = np.where(np.isfinite(fp["lvl_T364"]), fp["lvl_T364"], np.nanmean(fp["lvl_T364"]))
    Xp = d["Xp"].assign(lag=lag_p, **fp)
    print(f"  data C: {keep.sum():,} rows (dropped {(~keep).sum():,} with <100 days of history)", flush=True)
    return dict(X=X, y=y, w=d["w"][keep], Xp=Xp, off=fp["lvl_T364"], cats=CATS_A)


def data_b(full, lb, rowfeats, cut, pred_mask):
    c = (cut - full.Date.min()).days
    parts, ys, ws = [], [], []
    for o in range(c - ORIGIN_STEP, MIN_ORIGIN - 1, -ORIGIN_STEP):
        rows = np.where((lb.d >= o) & (lb.d < min(o + HORIZON, c)) & full.lv.notna().values)[0]
        X = lb.frame(rows, o, rowfeats)
        y = full.lv.values[rows] - X.base.values
        ok = np.isfinite(y)
        parts.append(X[ok]); ys.append(y[ok])
        ws.append(recency(full.Date.iloc[rows[ok]].reset_index(drop=True), cut))
    X, y, w = pd.concat(parts, ignore_index=True), np.concatenate(ys), np.concatenate(ws)
    print(f"  data B: {len(parts)} origins, {len(y):,} rows", flush=True)
    Xp = lb.frame(np.where(pred_mask.values)[0], c, rowfeats)
    Xp["base"] = Xp.base.fillna(np.nanmean(Xp.base))
    return dict(X=X, y=y, w=w, Xp=Xp, off=Xp.base.values, cats=CATS_B)


# ---------------------------------------------------------------- learners
# Each returns predict(r) -> raw predictions on d["Xp"] using the first r rounds.
# yv (targets for Xp rows, NaN where unknown) is only used for progress logging.
def _valid(d, yv):
    if yv is None:
        return None, None
    ok = np.isfinite(yv)
    return d["Xp"][ok], yv[ok]


def fit_lgb(d, rounds, seed, yv=None):
    Xv, yv = _valid(d, yv)
    dtr = lgb.Dataset(d["X"], d["y"], weight=d["w"], categorical_feature=d["cats"], free_raw_data=True)
    sets = [dtr] if Xv is None else [dtr, lgb.Dataset(Xv, yv, reference=dtr)]
    m = lgb.train({**PARAMS, "seed": seed}, dtr, rounds, valid_sets=sets, callbacks=[lgb.log_evaluation(1000)])
    return lambda r: m.predict(d["Xp"], num_iteration=min(r, rounds))


def _as_cat(X, cats):
    X = X.copy()
    for c in cats:
        X[c] = pd.Categorical(X[c], categories=CAT_LEVELS[c])
    return X


def fit_xgb(d, rounds, seed, yv=None):
    params = dict(objective="reg:squarederror", eta=0.05, max_depth=10, min_child_weight=50,
                  subsample=0.9, colsample_bytree=0.7, reg_lambda=1.0, tree_method="hist",
                  max_bin=255, max_cat_to_onehot=1, nthread=THREADS, seed=seed)
    dtr = xgb.DMatrix(_as_cat(d["X"], d["cats"]), d["y"], weight=d["w"], enable_categorical=True)
    dp = xgb.DMatrix(_as_cat(d["Xp"], d["cats"]), enable_categorical=True)
    evals = [(dtr, "train")]
    Xv, yv = _valid(d, yv)
    if Xv is not None:
        evals.append((xgb.DMatrix(_as_cat(Xv, d["cats"]), yv, enable_categorical=True), "valid"))
    m = xgb.train(params, dtr, rounds, evals=evals, verbose_eval=1000)
    return lambda r: m.predict(dp, iteration_range=(0, min(r, rounds)))


def fit_cat(d, rounds, seed, yv=None):
    m = CatBoostRegressor(iterations=rounds, learning_rate=0.08, depth=8, l2_leaf_reg=3,
                          loss_function="RMSE", thread_count=THREADS, random_seed=seed,
                          border_count=254, verbose=1000, allow_writing_files=False)
    Xv, yv = _valid(d, yv)
    m.fit(Pool(d["X"], d["y"], weight=d["w"], cat_features=d["cats"]),
          eval_set=None if Xv is None else Pool(Xv, yv, cat_features=d["cats"]), use_best_model=False)
    return lambda r: m.predict(d["Xp"], ntree_end=min(r, rounds))


ENET_ONEHOT = ["Weekday", "month", "region", "HubFormat", "AssortmentTier", "LoyaltyProgramInterval",
               "RegionalHoliday", "promo_dow"]
ENET_BINS = [-1, 0, 1, 2, 3, 7, 14, 30, 1e9]


def _enet_matrix(X):
    X = X.copy()
    X["promo_dow"] = X.PromoActive * 10 + X.Weekday
    for c in [c for c in X.columns if c.startswith("days_")]:  # event distances are very non-linear
        X[c + "_bin"] = pd.cut(X[c], ENET_BINS).cat.codes
    onehot = ENET_ONEHOT + [c for c in X.columns if c.endswith("_bin")]
    num = X.drop(columns=onehot)
    nan_cols = [c for c in num.columns if num[c].isna().any()]
    num = pd.concat([num.fillna(0), num[nan_cols].isna().add_suffix("_nan").astype(float)], axis=1)
    return pd.concat([num, pd.get_dummies(X[onehot].astype(str), dtype=float)], axis=1)


def fit_enet(d, rounds, seed, yv=None, max_rows=400_000):
    n = len(d["X"])
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, min(n, max_rows), replace=False))
    M = _enet_matrix(pd.concat([d["X"].iloc[idx], d["Xp"]], ignore_index=True)).astype(np.float32)
    Mt, Mp = M.iloc[:len(idx)].values, M.iloc[len(idx):].values
    mu, sd = Mt.mean(0), Mt.std(0) + 1e-6
    m = ElasticNet(alpha=1e-4, l1_ratio=0.5, max_iter=3000, tol=1e-4, selection="random", random_state=seed)
    m.fit((Mt - mu) / sd, d["y"][idx], sample_weight=d["w"][idx])
    print(f"  enet: {M.shape[1]} cols, {np.sum(m.coef_ != 0)} non-zero", flush=True)
    p = m.predict((Mp - mu) / sd)
    return lambda r: p


def _bagged(cls, d, rounds, seed, **kw):
    """sklearn bagged trees on the (detrended) target; HubID etc. used as plain codes."""
    m = cls(n_estimators=rounds, n_jobs=THREADS, random_state=seed, bootstrap=True, **kw)
    m.fit(d["X"].fillna(-999).values.astype(np.float32), d["y"], sample_weight=d["w"])
    p = m.predict(d["Xp"].fillna(-999).values.astype(np.float32))
    del m
    return lambda r: p


def fit_et(d, rounds, seed, yv=None):
    return _bagged(ExtraTreesRegressor, d, rounds, seed, max_features=0.5, min_samples_leaf=10, max_samples=0.5)


def fit_rf(d, rounds, seed, yv=None):
    return _bagged(RandomForestRegressor, d, rounds, seed, max_features=0.33, min_samples_leaf=10, max_samples=0.3)


def _hr_design(X):
    """Small interpretable design for per-hub ridge: weekday/promo profile, holiday and
    closure proximity, school, yearly Fourier terms, month-start/end, recent momentum."""
    wd, pr, dom, doy = X.Weekday.values, X.PromoActive.values, X.day.values, X.dayofyear.values
    cols = [wd == k for k in range(1, 8)] + [pr] + [(pr == 1) & (wd == k) for k in range(1, 6)]
    cols += [X.SchoolClosureFlag.values, X.RegionalHoliday.values > 0, X.promo_next_day.values, X.promo_prev_day.values]
    for c in ("days_since_closed", "days_until_closed", "days_since_holiday", "days_until_holiday"):
        cols += [X[c].values == e for e in (1, 2, 3)]
    cols += [X.days_since_refurb.values <= 7, X.days_since_refurb.between(8, 30).values, X.days_until_refurb.values <= 7]
    cols += [X.closed_next7.values / 7, X.closed_prev7.values / 7]
    for k in range(1, 5):
        cols += [np.sin(2 * np.pi * k * doy / 365.25), np.cos(2 * np.pi * k * doy / 365.25)]
    cols += [dom <= 3, (dom >= 4) & (dom <= 7), (dom >= 25) & (dom <= 28), dom >= 29]
    cols += [X.lvl_L28.fillna(0).values, X.lvl_L91.fillna(0).values, X.lag.values / HORIZON]
    return np.column_stack(cols).astype(np.float64)


HR_ALPHA = {"global": 1.0, "hub": 30.0}


def fit_hr(d, rounds, seed, yv=None):
    """Hierarchical ridge: a global ridge, then one ridge per hub on its residuals
    (feature set C only: target relative to the hub's trailing-year level)."""
    M, Mp = _hr_design(d["X"]), _hr_design(d["Xp"])
    mu, sd = M.mean(0), M.std(0) + 1e-6
    Z = np.c_[np.ones(len(M)), (M - mu) / sd]
    Zp = np.c_[np.ones(len(Mp)), (Mp - mu) / sd]
    y, w = d["y"], d["w"]
    pen = np.r_[1e-3, np.ones(Z.shape[1] - 1)]
    beta = np.linalg.solve(Z.T @ (Z * w[:, None]) + HR_ALPHA["global"] * np.diag(pen), Z.T @ (w * y))
    r, p = y - Z @ beta, Zp @ beta
    hub, hub_p = d["X"].HubID.values, d["Xp"].HubID.values
    order = np.argsort(hub, kind="stable")
    bounds = np.searchsorted(hub[order], np.unique(hub_p))
    ends = np.searchsorted(hub[order], np.unique(hub_p), side="right")
    for h, a, b in zip(np.unique(hub_p), bounds, ends):
        idx = order[a:b]
        if len(idx) < 30:
            continue
        Zh, wh = Z[idx], w[idx]
        bh = np.linalg.solve(Zh.T @ (Zh * wh[:, None]) + HR_ALPHA["hub"] * np.diag(np.r_[1.0, pen[1:]]), Zh.T @ (wh * r[idx]))
        mp = hub_p == h
        p[mp] += Zp[mp] @ bh
    return lambda r_: p


NN_EMB = ["Weekday", "month", "day", "weekofyear", "year", "RegionalHoliday"]  # embedded besides d["cats"]
NN_SEEDS = 3  # a net is much noisier than a GBM; always average a few


def _nn_matrices(d):
    """Integer codes for embedded columns + standardised numerics (with NaN indicators)."""
    X, Xp = d["X"], d["Xp"]
    emb = list(d["cats"]) + [c for c in NN_EMB if c in X.columns and c not in d["cats"]]
    codes_t, codes_p, cards = [], [], []
    for c in emb:
        levels = np.sort(pd.concat([X[c], Xp[c]]).dropna().unique())
        codes_t.append(pd.Categorical(X[c], categories=levels).codes + 1)  # 0 = unseen
        codes_p.append(pd.Categorical(Xp[c], categories=levels).codes + 1)
        cards.append(len(levels) + 1)
    num = [c for c in X.columns if c not in emb]
    Nt, Np = X[num].astype(np.float32), Xp[num].astype(np.float32)
    nan_cols = [c for c in num if Nt[c].isna().any() or Np[c].isna().any()]
    wide = [c for c in num if Nt[c].abs().max() > 100]  # e.g. competitor distance: signed log
    Nt[wide], Np[wide] = np.sign(Nt[wide]) * np.log1p(Nt[wide].abs()), np.sign(Np[wide]) * np.log1p(Np[wide].abs())
    mu, sd = Nt.mean(), Nt.std().replace(0, 1)
    Nt, Np = ((Nt - mu) / sd).clip(-5, 5), ((Np - mu) / sd).clip(-5, 5)
    Nt = np.hstack([Nt.fillna(0).values, X[nan_cols].isna().values]).astype(np.float32)
    Np = np.hstack([Np.fillna(0).values, Xp[nan_cols].isna().values]).astype(np.float32)
    return np.stack(codes_t, 1).astype(np.int64), np.stack(codes_p, 1).astype(np.int64), Nt, Np, cards


def fit_nn(d, rounds, seed, yv=None, batch=2048, lr=2e-3):
    """MLP with entity embeddings (hub, weekday, month, region, ...); `rounds` = epochs.
    Predictions on Xp are snapshotted after every epoch so the backtest can pick the epoch."""
    import torch
    from torch import nn
    torch.manual_seed(seed)
    torch.set_num_threads(THREADS)
    Ct, Cp, Nt, Np, cards = _nn_matrices(d)
    y_mu = float(np.average(d["y"], weights=d["w"]))
    yt = torch.tensor(d["y"] - y_mu, dtype=torch.float32)
    wt = torch.tensor(d["w"] / d["w"].mean(), dtype=torch.float32)
    Ct, Nt, Cp, Np = torch.tensor(Ct), torch.tensor(Nt), torch.tensor(Cp), torch.tensor(Np)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.embs = nn.ModuleList([nn.Embedding(c, min(24, (c + 1) // 2)) for c in cards])
            d_in = sum(e.embedding_dim for e in self.embs) + Nt.shape[1]
            self.mlp = nn.Sequential(nn.Linear(d_in, 512), nn.ReLU(), nn.Dropout(0.1),
                                     nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.05),
                                     nn.Linear(256, 1))

        def forward(self, c, x):
            return self.mlp(torch.cat([e(c[:, i]) for i, e in enumerate(self.embs)] + [x], 1)).squeeze(1)

    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    steps = rounds * ((len(yt) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    ok = None if yv is None else np.isfinite(yv)
    snaps = []
    for ep in range(rounds):
        net.train()
        perm = torch.randperm(len(yt))
        for i in range(0, len(yt), batch):
            b = perm[i:i + batch]
            loss = (wt[b] * (net(Ct[b], Nt[b]) - yt[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            p = torch.cat([net(Cp[i:i + 65536], Np[i:i + 65536]) for i in range(0, len(Cp), 65536)]).numpy() + y_mu
        snaps.append(p)
        if ok is not None:
            print(f"    epoch {ep + 1}: valid rmse {np.sqrt(np.mean((p[ok] - yv[ok]) ** 2)):.5f}", flush=True)
    return lambda r: snaps[min(r, rounds) - 1]


LEARNERS = {"lgb": fit_lgb, "xgb": fit_xgb, "cat": fit_cat, "enet": fit_enet, "et": fit_et, "rf": fit_rf, "hr": fit_hr,
            "nn": fit_nn}
FIXED_SIZE = {"enet", "et", "rf", "hr"}  # no boosting-round checkpoints
CAT_LEVELS = {}


def score(df, col, scale=1.0):
    y, open_ = df.y.values, df.IsOpen.values == 1
    p = np.where(open_, np.expm1(df[col].values) * scale, 0.0)
    keep = ~((y == 0) & open_)
    return rmsle(y, p), rmsle(y[keep], p[keep]), rmspe(y, p)


def run_models(models, full, lb, rowfeats, cut, pred_mask, rounds_for, seeds, with_y):
    """Fit every model in `models` for one cut; returns {model: {rounds: log-pred array}}."""
    out, cache = {}, {}
    rows_p = np.where(pred_mask.values)[0]
    for name in models:
        fs, learner = name.split("_")
        if fs not in cache:
            cache.clear()  # keep at most one feature set in memory
            cache[fs] = {"A": lambda: data_a(full, cut, pred_mask),
                         "B": lambda: data_b(full, lb, rowfeats, cut, pred_mask),
                         "C": lambda: data_c(full, lb, cut, pred_mask)}[fs]()
        d = cache[fs]
        yv = (full.lv.values[rows_p] - d["off"]) if with_y else None
        rounds = rounds_for(name)
        ks = [r for r in CHECKPOINTS if r <= rounds] or [rounds] if with_y else [rounds]
        if learner in FIXED_SIZE:
            ks = [rounds]
        n_seeds = 1 if learner in ("enet", "hr") else seeds
        if learner == "nn":  # rounds are epochs; nets need seed averaging
            ks = list(range(2, rounds + 1, 2)) if with_y else [rounds]
            n_seeds = max(seeds, NN_SEEDS)
        preds = {}
        for s in range(n_seeds):
            print(f"  --- {time.strftime('%H:%M:%S')} {name} seed {s} rounds {rounds}", flush=True)
            predict = LEARNERS[learner](d, rounds, s, yv)
            for r in ks:
                preds.setdefault(r, []).append(predict(r) + d["off"])
        out[name] = {r: np.mean(v, axis=0) for r, v in preds.items()}
    return out


# ---------------------------------------------------------------- reopening zeros
# On the first day a hub is "open" after a closure of >= 7 days, ~46% of rows have zero
# orders (day 2: ~16%; last day before a long closure: ~3%). Under RMSLE the optimal
# prediction is E[log1p y] = (1 - P(zero)) * E[log1p y | y > 0], so we shrink those rows.
def zero_segments(data_dir):
    tr, te, _ = load(data_dir)
    f = event_features(pd.concat([tr.assign(is_test=0), te.assign(is_test=1)], ignore_index=True))
    seg = np.select([(f.closed_prev7 == 7) & (f.days_since_closed == 1),
                     (f.closed_prev7 >= 6) & (f.days_since_closed == 2),
                     (f.closed_next7 >= 6) & (f.days_until_closed == 1)], [1, 2, 3], 0)
    return f[["HubID", "Date", "Weekday", "is_test", "IsOpen", "OrderVolume"]].assign(seg=seg)


def zero_prob(segs, keys, before):
    """P(zero | open, segment) from training rows before `before`, mapped onto `keys` rows."""
    h = segs[(segs.is_test == 0) & (segs.IsOpen == 1) & (segs.Date < before)]
    g = h.groupby("seg").OrderVolume.agg(n="size", z=lambda v: (v == 0).sum())
    rate = ((g.z + 0.5) / (g.n + 1)).reindex(range(4)).fillna(0)
    k = keys[["HubID", "Date"]].merge(segs[["HubID", "Date", "seg", "Weekday"]], on=["HubID", "Date"], how="left")
    q = rate.values[k.seg.fillna(0).astype(int).values]
    # first reopening day: the zero rate depends strongly on weekday (Thu ~0.9, Fri ~0.2);
    # shrink weekday rates towards the segment rate with a prior worth 10 observations
    s1 = h[h.seg == 1]
    wd = s1.groupby("Weekday").OrderVolume.agg(n="size", z=lambda v: (v == 0).sum())
    wd_rate = (wd.z + 10 * rate[1]) / (wd.n + 10)
    m1 = (k.seg == 1).values
    q[m1] = k.Weekday[m1].map(wd_rate).fillna(rate[1]).values
    return q


# ---------------------------------------------------------------- stages
def fold_cut(full, k):
    """Folds 0-2: the three 42-day windows before the test period. Fold 3: summer 2014,
    the same season as the test window (school summer holidays, no regional holidays)."""
    if k == 3:
        return pd.Timestamp("2014-06-21")
    train_end = full.loc[full.is_test == 0, "Date"].max()
    return train_end - pd.Timedelta(days=HORIZON * (k + 1) - 1)


def read_oof(name):
    p = f"{WORK}/oof_{name}.csv"
    if not os.path.exists(p):
        return None
    return pd.read_csv(p, parse_dates=["Date"]).sort_values(["fold", "HubID", "Date"]).reset_index(drop=True)


def backtest(models, full, lb, rowfeats, folds):
    oofs = {m: [] for m in models}
    for k in folds:
        cut = fold_cut(full, k)
        vm = (full.is_test == 0) & (full.Date >= cut) & (full.Date < cut + pd.Timedelta(days=HORIZON))
        print(f"=== fold {k}: valid {cut.date()} .. {(cut + pd.Timedelta(days=HORIZON - 1)).date()}", flush=True)
        keys = full.loc[vm, ["HubID", "Date", "IsOpen", "OrderVolume"]].rename(columns={"OrderVolume": "y"}).reset_index(drop=True)
        keys["fold"] = k
        res = run_models(models, full, lb, rowfeats, cut, vm, lambda n: MAX_ROUNDS[n.split("_")[1]], 1, True)
        for name, preds in res.items():
            v = keys.copy()
            for r, p in preds.items():
                v[str(r)] = p
            last = str(max(preds))
            print(f"  {name} @{last}: RMSLE/excl/RMSPE " + " ".join(f"{s:.5f}" for s in score(v, last)), flush=True)
            oofs[name].append(v)
            old = read_oof(name)  # keep folds computed by earlier runs
            if old is not None:
                old = old[~old.fold.isin([x.fold.iloc[0] for x in oofs[name]])]
            new = pd.concat(([old] if old is not None else []) + oofs[name])
            new.sort_values(["fold", "HubID", "Date"]).to_csv(f"{WORK}/oof_{name}.csv", index=False)
    best = json.load(open(f"{WORK}/best_rounds.json")) if os.path.exists(f"{WORK}/best_rounds.json") else {}
    for name in models:
        oof = read_oof(name)
        cols = [c for c in oof.columns if c.isdigit() and oof[c].notna().all()]
        curve = {int(c): np.mean([score(oof[oof.fold == k], c)[1] for k in sorted(oof.fold.unique())]) for c in cols}
        best[name] = min(curve, key=curve.get)
        print(f"{name} mean excl-RMSLE by rounds:", " ".join(f"{r}:{s:.5f}" for r, s in sorted(curve.items())), flush=True)
    json.dump(best, open(f"{WORK}/best_rounds.json", "w"), indent=1)
    print("best rounds", best)


def final(models, full, lb, rowfeats, seeds):
    best = json.load(open(f"{WORK}/best_rounds.json"))
    cut = full.loc[full.is_test == 1, "Date"].min()
    tm = full.is_test == 1
    keys = full.loc[tm, ["Id", "HubID", "Date", "IsOpen"]].reset_index(drop=True)
    for name in models:
        rounds = max(1, int(best[name] * 1.05))
        print(f"=== final {name}", flush=True)
        res = run_models([name], full, lb, rowfeats, cut, tm, lambda n: rounds, seeds, False)
        t = keys.copy()
        t["pred"] = res[name][rounds]
        t.to_csv(f"{WORK}/test_{name}.csv", index=False)


def blend(data_dir, only=None):
    names = [n for n in ALL_MODELS if os.path.exists(f"{WORK}/oof_{n}.csv") and (not only or n in only)]
    best = json.load(open(f"{WORK}/best_rounds.json"))
    oofs = {n: read_oof(n) for n in names}
    folds = sorted(set.intersection(*[set(o.fold.unique()) for o in oofs.values()]))
    oofs = {n: o[o.fold.isin(folds)].reset_index(drop=True) for n, o in oofs.items()}
    ref = oofs[names[0]]
    for n, o in oofs.items():
        assert (o.HubID.values == ref.HubID.values).all() and (o.Date.values == ref.Date.values).all(), n
    for n, o in oofs.items():  # models whose backtest was interrupted: best checkpoint on their own folds
        if n not in best:
            cols = [c for c in o.columns if c.isdigit() and o[c].notna().all()]
            best[n] = int(min(cols, key=lambda c: np.mean([score(o[o.fold == k], c)[1] for k in folds])))
    P = np.column_stack([oofs[n][str(best[n])].values for n in names])
    y, open_, fold = ref.y.values, ref.IsOpen.values == 1, ref.fold.values
    keep = ~((y == 0) & open_)
    print("model      " + " ".join(f"fold{k}   " for k in folds) + "mean (RMSLE excl. open-zero rows)")
    for i, n in enumerate(names):
        p = np.where(open_, np.expm1(P[:, i]), 0)
        sc = [rmsle(y[(fold == k) & keep], p[(fold == k) & keep]) for k in folds]
        print(f"{n:10s} " + " ".join(f"{s:.5f}" for s in sc) + f"  {np.mean(sc):.5f}")

    def loss(theta):  # non-negative weights + a log-space offset (= global scale)
        w, c = theta[:-1], theta[-1]
        p = np.where(open_, np.expm1(P @ w + c), 0.0)
        return np.mean([rmsle(y[(fold == k) & keep], p[(fold == k) & keep]) for k in folds])

    x0 = np.r_[np.full(len(names), 1 / len(names)), 0.0]
    r = minimize(loss, x0, method="L-BFGS-B", bounds=[(0, 1.5)] * len(names) + [(-0.1, 0.1)])
    w, c = r.x[:-1], r.x[-1]
    print("weights:", {n: round(float(v), 3) for n, v in zip(names, w)}, f"offset {c:+.4f} (x{np.exp(c):.4f})  sum w {w.sum():.3f}")
    pb = np.where(open_, np.expm1(P @ w + c), 0.0)
    for k in folds:
        m = fold == k
        print(f"blend fold {k}: RMSLE {rmsle(y[m], pb[m]):.5f}  excl {rmsle(y[m & keep], pb[m & keep]):.5f}  RMSPE {rmspe(y[m], pb[m]):.5f}")
    print(f"blend mean excl {r.fun:.5f} over folds {folds}")
    segs = zero_segments(data_dir)
    lb_ = P @ w + c
    for k in folds:
        m = fold == k
        q = zero_prob(segs, ref[m], ref[m].Date.min())
        a0 = np.where(open_[m], np.expm1(lb_[m]), 0.0)
        a1 = np.where(open_[m], np.expm1((1 - q) * lb_[m]), 0.0)
        print(f"  fold {k} ALL rows: RMSLE {rmsle(y[m], a0):.5f} -> {rmsle(y[m], a1):.5f} with reopening-zero shrink"
              f" ({int((q > 0.01).sum())} rows shrunk, {int(((y[m] == 0) & open_[m]).sum())} open-zero rows)")
    json.dump({"models": names, "weights": w.tolist(), "offset": float(c), "folds": [int(k) for k in folds]},
              open(f"{WORK}/blend.json", "w"), indent=1)

    have = [n for n in names if os.path.exists(f"{WORK}/test_{n}.csv")]
    if have != names:
        print("missing test preds for", sorted(set(names) - set(have)), "- not writing submission")
        return
    T = [pd.read_csv(f"{WORK}/test_{n}.csv") for n in names]
    lp = np.column_stack([t.pred.values for t in T]) @ w + c
    q = zero_prob(segs, T[0].assign(Date=pd.to_datetime(T[0].Date)), pd.Timestamp("2100-01-01"))
    print("test rows shrunk for reopening zeros:", int((q > 0.01).sum()), "q:", np.round(q[q > 0.01], 3).tolist())
    lp = (1 - q) * lp
    p = np.where(T[0].IsOpen == 1, np.clip(np.expm1(lp), 0, None), 0.0)
    sub = pd.DataFrame({"Id": T[0].Id.astype(int), "OrderVolume": p}).sort_values("Id")
    path = "submission.csv" if WORK == "work" else f"{WORK}/submission.csv"
    sub.to_csv(path, index=False)
    print("wrote", path, sub.shape, sub.OrderVolume.describe().round(1).to_dict())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--stage", choices=["all", "backtest", "final", "blend"], default="all")
    ap.add_argument("--models", default=",".join(FINAL_MODELS))
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--folds", default="0,1,2,3")
    ap.add_argument("--blend-models", default="", help="restrict the blend to these models")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 fold, 100 rounds")
    a = ap.parse_args()
    global WORK, CHECKPOINTS
    if a.quick:
        WORK, CHECKPOINTS, a.folds = "work_quick", [50, 100], "0"
        MAX_ROUNDS.update(lgb=100, xgb=100, cat=100, nn=4)
    os.makedirs(WORK, exist_ok=True)
    models = a.models.split(",")
    if a.stage != "blend":
        full = prepare(a.data_dir)
        for c in set(CATS_A) | set(CATS_B):
            CAT_LEVELS[c] = np.sort(full[c].unique())
        lb = LagBuilder(full)
        rowfeats = full[[c for c in full.columns if c not in DROP_ALL | {"HubID"}]]
        if a.stage in ("all", "backtest"):
            backtest(models, full, lb, rowfeats, [int(k) for k in a.folds.split(",")])
        if a.stage in ("all", "final"):
            final(models, full, lb, rowfeats, a.seeds)
    blend(a.data_dir, [m for m in a.blend_models.split(",") if m])


if __name__ == "__main__":
    main()
