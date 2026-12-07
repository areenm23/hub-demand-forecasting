"""Hub daily order-volume forecast (CH-27).

Usage:
    python -P src/solution.py <data_dir> [--valid-only] [--seeds N]

Validation = the last 42 days of train (same horizon as test). The final model is
retrained on all of train with the validated number of rounds and written to
submission.csv next to this repo's root.
"""
import argparse
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

HORIZON = 42
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sept", "Oct", "Nov", "Dec"]


def rmsle(y, p):
    return float(np.sqrt(np.mean((np.log1p(p) - np.log1p(y)) ** 2)))


def rmspe(y, p):
    m = y > 0
    return float(np.sqrt(np.mean(((y[m] - p[m]) / y[m]) ** 2)))


def load(d):
    tr = pd.read_csv(f"{d}/orders_train.csv", parse_dates=["Date"])
    te = pd.read_csv(f"{d}/orders_test.csv", parse_dates=["Date"])
    hm = pd.read_csv(f"{d}/hub_metadata.csv")
    return tr, te, hm


# ---------------------------------------------------------------- features that only need the calendar/plan
def event_features(df):
    """Days since / until closures, holidays and promo boundaries, per hub.

    Uses only columns that are also given in the test file (IsOpen, PromoActive,
    holidays), so it is computed on train+test together.
    """
    df = df.sort_values(["HubID", "Date"]).reset_index(drop=True)
    day = (df.Date - df.Date.min()).dt.days.astype(float)
    g = df.HubID

    def since(flag):
        last = day.where(flag).groupby(g).ffill()
        return (day - last).clip(upper=60).fillna(60)

    def until(flag):
        nxt = day.where(flag).groupby(g).bfill()
        return (nxt - day).clip(upper=60).fillna(60)

    closed = df.IsOpen == 0
    hol = df.RegionalHoliday > 0
    promo_start = (df.PromoActive == 1) & (df.groupby("HubID").PromoActive.shift(1).fillna(0) == 0)
    promo_end = (df.PromoActive == 1) & (df.groupby("HubID").PromoActive.shift(-1).fillna(0) == 0)
    school = df.SchoolClosureFlag == 1

    df["days_since_closed"] = since(closed)
    df["days_until_closed"] = until(closed)
    df["days_since_holiday"] = since(hol)
    df["days_until_holiday"] = until(hol)
    df["days_since_promo_start"] = since(promo_start)
    df["days_until_promo_end"] = until(promo_end)
    df["days_since_school"] = since(school)
    df["days_until_school"] = until(school)

    # closures in the surrounding week (pent-up / pre-closure demand)
    for w in (3, 7):
        roll = closed.astype(int).groupby(g)
        df[f"closed_next{w}"] = roll.transform(lambda s: s[::-1].rolling(w, min_periods=1).sum()[::-1].shift(-1)).fillna(0)
        df[f"closed_prev{w}"] = roll.transform(lambda s: s.rolling(w, min_periods=1).sum().shift(1)).fillna(0)
    df["promo_next_day"] = df.groupby("HubID").PromoActive.shift(-1).fillna(0)
    df["promo_prev_day"] = df.groupby("HubID").PromoActive.shift(1).fillna(0)
    return df


def static_features(df, hm):
    hm = hm.copy()
    hm["LoyaltyProgramInterval"] = hm.LoyaltyProgramInterval.fillna("")
    df = df.merge(hm, on="HubID", how="left")
    df["year"] = df.Date.dt.year
    df["month"] = df.Date.dt.month
    df["day"] = df.Date.dt.day
    df["weekofyear"] = df.Date.dt.isocalendar().week.astype(int)
    df["dayofyear"] = df.Date.dt.dayofyear
    df["days_in_month_left"] = df.Date.dt.days_in_month - df.day

    df["CompetitorDistance"] = df.CompetitorDistance.fillna(1e5)
    comp_start = pd.to_datetime(
        dict(year=df.CompetitorOpenSinceYear, month=df.CompetitorOpenSinceMonth, day=1), errors="coerce")
    df["comp_open_months"] = ((df.Date - comp_start).dt.days / 30.4).clip(-12, 120)
    df["comp_open_months"] = df.comp_open_months.fillna(120)  # unknown -> long established

    loy_start = pd.to_datetime(
        df.LoyaltyProgramSinceYear.fillna(2100).astype(int).astype(str)
        + df.LoyaltyProgramSinceWeek.fillna(1).astype(int).astype(str).str.zfill(2) + "1",
        format="%G%V%u", errors="coerce")
    df["loyalty_weeks"] = ((df.Date - loy_start).dt.days / 7).where(df.LoyaltyProgram == 1)
    mon = df.month.map(lambda m: MONTHS[m - 1])
    in_interval = np.array([m in s.split(",") for m, s in zip(mon, df.LoyaltyProgramInterval)])
    df["loyalty_month"] = (in_interval & (df.loyalty_weeks >= 0)).astype(int)
    df["LoyaltyProgramInterval"] = df.LoyaltyProgramInterval.astype("category").cat.codes
    return df


# ---------------------------------------------------------------- hub statistics from the fit window only
def hub_stats(hist):
    """Per-hub aggregates of history (log scale). Recomputed per fold to avoid leakage."""
    h = hist[(hist.IsOpen == 1) & (hist.OrderVolume > 0)].copy()
    h["lv"] = np.log1p(h.OrderVolume)
    h["ls"] = np.log1p(h.AppSessions)
    last = h.Date.max()
    out = h.groupby("HubID").agg(hub_lv=("lv", "mean"), hub_lv_std=("lv", "std"), hub_ls=("ls", "mean"))
    out["hub_lv_per_session"] = out.hub_lv - out.hub_ls
    for days in (90, 180, 365):
        rec = h[h.Date > last - pd.Timedelta(days=days)].groupby("HubID").lv.mean()
        out[f"hub_trend_{days}"] = rec - out.hub_lv
    out["hub_promo_lift"] = h[h.PromoActive == 1].groupby("HubID").lv.mean() - h[h.PromoActive == 0].groupby("HubID").lv.mean()
    out["hub_open_frac"] = hist.groupby("HubID").IsOpen.mean()
    # same calendar window last year (seasonality of the forecast horizon)
    dow = h.groupby(["HubID", "Weekday"]).lv.mean().rename("hub_dow_lv").reset_index()
    dow["hub_dow_lv"] -= dow.HubID.map(out.hub_lv)
    pdow = h.groupby(["HubID", "PromoActive", "Weekday"]).lv.mean().rename("hub_promo_dow_lv").reset_index()
    pdow["hub_promo_dow_lv"] -= pdow.HubID.map(out.hub_lv)
    return out.reset_index(), dow, pdow


def attach_stats(df, hist):
    out, dow, pdow = hub_stats(hist)
    df = df.merge(out, on="HubID", how="left")
    df = df.merge(dow, on=["HubID", "Weekday"], how="left")
    df = df.merge(pdow, on=["HubID", "PromoActive", "Weekday"], how="left")
    return df


DROP = {"Id", "Date", "OrderVolume", "AppSessions", "IsOpen", "is_test",
        "CompetitorOpenSinceMonth", "CompetitorOpenSinceYear", "LoyaltyProgramSinceWeek", "LoyaltyProgramSinceYear"}
CATS = ["HubID", "HubFormat", "AssortmentTier", "LoyaltyProgramInterval"]

PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=127, min_data_in_leaf=50,
              feature_fraction=0.7, bagging_fraction=0.9, bagging_freq=1, lambda_l2=1.0,
              max_bin=255, verbose=-1, num_threads=os.cpu_count())


def fit_predict(train_rows, pred_rows, feats, rounds, seed, valid=None, halflife=None):
    m = (train_rows.IsOpen == 1) & (train_rows.OrderVolume > 0)
    w = None
    if halflife:  # recency weighting: favour the latest level/trend
        age = (train_rows.Date.max() - train_rows.loc[m, "Date"]).dt.days.values
        w = 0.5 ** (age / halflife) + 0.2
    dtr = lgb.Dataset(train_rows.loc[m, feats], np.log1p(train_rows.loc[m, "OrderVolume"]), weight=w,
                      categorical_feature=CATS, free_raw_data=False)
    sets, cb = [dtr], [lgb.log_evaluation(500)]
    if valid is not None:
        vm = (valid.IsOpen == 1) & (valid.OrderVolume > 0)
        sets.append(lgb.Dataset(valid.loc[vm, feats], np.log1p(valid.loc[vm, "OrderVolume"]), reference=dtr))
    model = lgb.train({**PARAMS, "seed": seed}, dtr, rounds, valid_sets=sets, callbacks=cb)
    p = np.expm1(model.predict(pred_rows[feats]))
    p[pred_rows.IsOpen.values == 0] = 0.0
    return np.clip(p, 0, None), model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--valid-only", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--halflife", type=float, default=None)
    ap.add_argument("--time-index", action="store_true")
    a = ap.parse_args()

    tr, te, hm = load(a.data_dir)
    tr["is_test"], te["is_test"] = 0, 1
    full = pd.concat([tr, te], ignore_index=True)
    full = static_features(event_features(full), hm)
    if a.time_index:
        full["t"] = (full.Date - full.Date.min()).dt.days
    feats_base = None

    # ---- validation: last HORIZON days of train
    cut = tr.Date.max() - pd.Timedelta(days=HORIZON - 1)
    hist = full[(full.is_test == 0) & (full.Date < cut)]
    fold = attach_stats(full[full.is_test == 0].copy(), hist)
    feats = [c for c in fold.columns if c not in DROP]
    feats_base = feats
    fit, val = fold[fold.Date < cut], fold[fold.Date >= cut]
    pv, model = fit_predict(fit, val, feats, a.rounds, seed=0, valid=val, halflife=a.halflife)
    y = val.OrderVolume.values
    curve = []
    for r in range(250, a.rounds + 1, 250):
        p = np.expm1(model.predict(val[feats], num_iteration=r)); p[val.IsOpen.values == 0] = 0
        curve.append((r, rmsle(y, p)))
    best_r = min(curve, key=lambda t: t[1])[0]
    print("valid RMSLE by rounds:", " ".join(f"{r}:{s:.4f}" for r, s in curve))
    pv = np.expm1(model.predict(val[feats], num_iteration=best_r)); pv[val.IsOpen.values == 0] = 0
    print(f"best rounds {best_r}  RMSLE(all rows) {rmsle(y, pv):.5f}  RMSPE(nonzero) {rmspe(y, pv):.5f}")
    open_m = val.IsOpen.values == 1
    print(f"RMSLE open rows only {rmsle(y[open_m], pv[open_m]):.5f}")
    keep = ~((y == 0) & open_m)  # open-but-zero rows are unpredictable outliers
    print(f"RMSLE excl. open-zero rows {rmsle(y[keep], pv[keep]):.5f}  log bias {np.mean(np.log1p(pv[keep & open_m]) - np.log1p(y[keep & open_m])):+.4f}")
    for f in (0.99, 1.0, 1.01, 1.02, 1.03):
        print(f"  scale {f}: RMSLE {rmsle(y, pv * f):.5f}  excl {rmsle(y[keep], pv[keep] * f):.5f}  RMSPE {rmspe(y, pv * f):.5f}")
    imp = pd.Series(model.feature_importance("gain"), feats).sort_values(ascending=False)
    print("top features:", ", ".join(f"{k}" for k in imp.index[:20]))
    pd.DataFrame({"HubID": val.HubID, "Date": val.Date, "y": y, "p": pv}).to_csv("valid_preds.csv", index=False)
    if a.valid_only:
        return

    # ---- final: all of train, predict test
    hist = full[full.is_test == 0]
    allf = attach_stats(full.copy(), hist)
    trn, tst = allf[allf.is_test == 0], allf[allf.is_test == 1].sort_values("Id")
    rounds = int(best_r * 1.05)
    preds = []
    for s in range(a.seeds):
        p, _ = fit_predict(trn, tst, feats_base, rounds, seed=s, halflife=a.halflife)
        preds.append(np.log1p(p))
    p = np.expm1(np.mean(preds, axis=0))
    p[tst.IsOpen.values == 0] = 0
    sub = pd.DataFrame({"Id": tst.Id.astype(int).values, "OrderVolume": p})
    sub.to_csv("submission.csv", index=False)
    print("wrote submission.csv", sub.shape, sub.OrderVolume.describe().round(1).to_dict())


if __name__ == "__main__":
    main()
