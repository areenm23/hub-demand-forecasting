"""TiDE-style sequence model: one global network that reads each hub's recent history and
the known future calendar, and outputs all 42 days at once.

Experimental: on fold 0 it scored 0.140-0.147 RMSLE vs 0.081 for the GBM blend, and got zero
blend weight (see README, "Deep-learning experiments"). Kept for reference, not used in the submission.

Per (hub, origin o) sample, everything is relative to the hub's level m = mean log1p volume
over the 91 days before o:
  history   last 28 days of (lv - m) + an observed mask (112 days in the first version)
  last year the same 42 days one year earlier, relative to that year's 91-day level, + mask
  future    per day: open, promo, school, holiday, day-of-month, event distances, weekday one-hot
  static    hub / region embeddings, format, assortment, competitor distance, m, yoy level change,
            91-day weekday profile and promo lift
The encoder (MLP) sees all of it flattened; a small decoder shared across horizons combines the
encoder's per-horizon vector with that day's calendar (TiDE's temporal decoder).

Writes work/oof_S_nn.csv (backtest) and work/test_S_nn.csv (final) in the pipeline's format, so
`python -P src/pipeline.py data --stage blend` can blend it with the GBMs.

    python -P src/seqnet.py data --stage backtest [--folds 0,1,2,3]
    python -P src/seqnet.py data --stage final --epochs <best>
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as pl  # noqa: E402

L, HZ, LY, STEP = 28, pl.HORIZON, 364, 5  # short raw history; longer patterns come in as summaries
HALFLIFE = 180
CHECKPOINTS = [4, 8, 12, 16, 20, 24, 30]
# per-day event features the GBMs found important (value clipped at, and divided by, the scale)
EVENT_COLS = {"days_since_closed": 14, "days_until_closed": 14, "days_since_holiday": 14, "days_until_holiday": 14,
              "closed_next7": 7, "closed_prev7": 7, "days_since_promo_start": 14, "days_until_promo_end": 14,
              "days_since_refurb": 30, "days_until_refurb": 30, "promo_next_day": 1, "promo_prev_day": 1}
NF = 5 + len(EVENT_COLS) + 7  # per-day future features: covariates + weekday one-hot


class Arrays:
    """Dense (hub, day) arrays over train + test."""

    def __init__(self, full):
        H, T = full.HubID.max(), full.day_idx.max() + 1
        h, d = full.HubID.values - 1, full.day_idx.values
        self.H, self.T = H, T
        self.lv = np.full((H, T), np.nan, np.float32)
        self.lv[h, d] = full.lv.values
        self.cov = np.zeros((H, T, 5 + len(EVENT_COLS)), np.float32)  # open, promo, school, holiday, dom, events
        for j, (c, scale) in enumerate(EVENT_COLS.items()):
            self.cov[h, d, 5 + j] = np.clip(full[c].values, 0, scale) / scale
        self.cov[h, d, 0] = full.IsOpen.values
        self.cov[h, d, 1] = full.PromoActive.values
        self.cov[h, d, 2] = full.SchoolClosureFlag.values
        self.cov[h, d, 3] = (full.RegionalHoliday.values > 0)
        dates = pd.date_range(full.Date.min(), periods=T)
        self.cov[:, :, 4] = (dates.day.values / 31.0)[None, :]
        self.dow = dates.dayofweek.values
        self.month = dates.month.values
        hub = full.groupby("HubID").first()
        self.region = hub.region.reindex(range(1, H + 1)).fillna(0).astype(int).values
        meta = hub[["HubFormat", "AssortmentTier", "CompetitorDistance"]].reindex(range(1, H + 1))
        self.fmt = meta.HubFormat.fillna(1).astype(int).values
        self.ast = meta.AssortmentTier.fillna(1).astype(int).values
        self.comp = np.log1p(meta.CompetitorDistance.fillna(1e5).values).astype(np.float32)

    def samples(self, hubs, origins, cut):
        """Model inputs for (hub, origin) pairs; targets masked to days < cut."""
        hh, oo = hubs[:, None], origins[:, None]
        nan = lambda a: np.where(np.isfinite(a), a, 0.0).astype(np.float32)
        with np.errstate(invalid="ignore"), np.testing.suppress_warnings() as sw:
            sw.filter(RuntimeWarning)
            m91 = np.nanmean(self.lv[hh, np.clip(oo + np.arange(-91, 0), 0, None)], 1)
            m364 = np.nanmean(self.lv[hh, np.clip(oo + np.arange(-364, 0), 0, None)], 1)
            ly_idx = oo + np.arange(-LY - 91, -LY)
            mly = np.nanmean(np.where(ly_idx >= 0, self.lv[hh, np.clip(ly_idx, 0, None)], np.nan), 1)
        m = np.where(np.isfinite(m91), m91, m364).astype(np.float32)
        # 91-day summaries (what the GBMs lean on): weekday profile and promo lift, relative to m
        i91 = np.clip(oo + np.arange(-91, 0), 0, None)
        w91, d91, p91 = self.lv[hh, i91], self.dow[i91], self.cov[hh, i91, 1]
        with np.errstate(invalid="ignore"), np.testing.suppress_warnings() as sw:
            sw.filter(RuntimeWarning)
            prof = np.stack([np.nanmean(np.where(d91 == k, w91, np.nan), 1) for k in range(7)], 1) - m[:, None]
            lift = np.nanmean(np.where(p91 == 1, w91, np.nan), 1) - np.nanmean(np.where(p91 == 0, w91, np.nan), 1)
        hist = self.lv[hh, np.clip(oo + np.arange(-L, 0), 0, None)] - m[:, None]
        hist = np.where(oo + np.arange(-L, 0) >= 0, hist, np.nan)
        ly_days = oo + np.arange(-LY, -LY + HZ)
        ly = np.where(ly_days >= 0, self.lv[hh, np.clip(ly_days, 0, None)], np.nan) - mly[:, None]
        fut_idx = np.clip(oo + np.arange(HZ), 0, self.T - 1)
        fut = self.cov[hh, fut_idx]  # n x HZ x (5 + events)
        dow = np.eye(7, dtype=np.float32)[self.dow[fut_idx]]  # n x HZ x 7
        futc = np.concatenate([fut, dow], 2)
        mon = self.month[origins]
        static = np.column_stack([
            m, self.comp[hubs], nan(m364 - m), nan(mly - m), nan(prof), nan(lift),
            np.sin(2 * np.pi * mon / 12), np.cos(2 * np.pi * mon / 12),
            np.eye(5, dtype=np.float32)[self.fmt[hubs]][:, 1:], np.eye(4, dtype=np.float32)[self.ast[hubs]][:, 1:]]).astype(np.float32)
        x = np.concatenate([nan(hist), np.isfinite(hist).astype(np.float32), nan(ly), np.isfinite(ly).astype(np.float32),
                            futc.reshape(len(hubs), -1), static], 1)
        days = oo + np.arange(HZ)
        tgt = np.where(days < self.T, self.lv[hh, np.clip(days, 0, self.T - 1)], np.nan) - m[:, None]
        tgt = np.where((days < cut) & (fut[:, :, 0] == 1), tgt, np.nan)
        return dict(x=x, futc=futc, hub=hubs, reg=self.region[hubs], m=m, y=tgt)


class TiDE(nn.Module):
    def __init__(self, d_in, n_hub, n_reg, p=16, hidden=256):
        super().__init__()
        self.hub, self.reg = nn.Embedding(n_hub + 1, 16), nn.Embedding(n_reg + 1, 4)
        self.enc = nn.Sequential(nn.Linear(d_in + 20, hidden), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(hidden // 2, HZ * p))
        self.dec = nn.Sequential(nn.Linear(p + NF, 64), nn.ReLU(), nn.Linear(64, 1))
        self.skip = nn.Linear(d_in + 20, HZ)  # TiDE's global linear residual
        self.p = p

    def forward(self, x, futc, hub, reg):
        z = torch.cat([x, self.hub(hub), self.reg(reg)], 1)
        e = self.enc(z).view(-1, HZ, self.p)
        return self.dec(torch.cat([e, futc], 2)).squeeze(2) + self.skip(z)


def train_predict(arr, cut, seed, epochs, pred_hubs, verbose_y=None, lr=1e-3, batch=1024):
    """Train on origins before `cut` (targets < cut); predict the 42 days from `cut`."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(pl.THREADS)
    origins = np.arange(cut - 1, L + 91, -STEP)
    hubs = np.repeat(np.arange(arr.H), len(origins))
    ors = np.tile(origins, arr.H)
    s = arr.samples(hubs, ors, cut)
    keep = np.isfinite(s["y"]).any(1) & np.isfinite(s["m"])
    s = {k: v[keep] for k, v in s.items()}
    w = (0.5 ** ((cut - ors[keep]) / HALFLIFE) + 0.2).astype(np.float32)
    xm, xs = s["x"].mean(0), s["x"].std(0) + 1e-6
    T = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt)
    std = lambda a: np.clip((a - xm) / xs, -5, 5)  # near-constant columns would otherwise explode
    X, F, Hb, Rg = T(std(s["x"])), T(s["futc"]), T(s["hub"] + 1, torch.long), T(s["reg"] + 1, torch.long)
    Y, M, W = T(np.nan_to_num(s["y"])), T(np.isfinite(s["y"])), T(w)
    p = arr.samples(pred_hubs, np.full(len(pred_hubs), cut), cut)
    Xp, Fp = T(std(p["x"])), T(p["futc"])
    Hp, Rp = T(p["hub"] + 1, torch.long), T(p["reg"] + 1, torch.long)
    net = TiDE(X.shape[1], arr.H, arr.region.max() + 1)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    steps = epochs * ((len(X) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    snaps = {}
    print(f"    {len(X):,} samples, {X.shape[1]} inputs", flush=True)
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), batch):
            b = perm[i:i + batch]
            err = (net(X[b], F[b], Hb[b], Rg[b]) - Y[b]) ** 2 * M[b]
            loss = (err.sum(1) * W[b]).sum() / (M[b].sum(1) * W[b]).sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if ep in CHECKPOINTS or ep == epochs:
            net.eval()
            with torch.no_grad():
                snaps[ep] = net(Xp, Fp, Hp, Rp).numpy() + p["m"][:, None]  # hubs x 42 log1p
                sub = torch.arange(0, len(X), max(1, len(X) // 20000))
                tr = ((net(X[sub], F[sub], Hb[sub], Rg[sub]) - Y[sub]) ** 2 * M[sub]).sum() / M[sub].sum()
            print(f"    epoch {ep}: train rmse {tr.sqrt().item():.5f}", flush=True)
            if verbose_y is not None:
                ok = np.isfinite(verbose_y)
                print(f"    epoch {ep}: valid rmse {np.sqrt(np.mean((snaps[ep][ok] - verbose_y[ok]) ** 2)):.5f}", flush=True)
    return snaps


def to_rows(full, arr, cut, mask, snaps):
    """Map hubs x 42 predictions onto the rows in `mask` (columns = epochs)."""
    rows = full[mask]
    h, k = rows.HubID.values - 1, rows.day_idx.values - cut
    out = rows[["HubID", "Date", "IsOpen"]].reset_index(drop=True)
    for ep, P in snaps.items():
        out[str(ep)] = P[h, k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--stage", choices=["backtest", "final"], required=True)
    ap.add_argument("--folds", default="0,1,2,3")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    full = pl.prepare(a.data_dir)
    arr = Arrays(full)
    hubs = np.arange(arr.H)
    if a.stage == "backtest":
        oof = []
        for k in [int(f) for f in a.folds.split(",")]:
            cutd = pl.fold_cut(full, k)
            cut = (cutd - full.Date.min()).days
            vm = (full.is_test == 0) & (full.Date >= cutd) & (full.Date < cutd + pd.Timedelta(days=HZ))
            truth = arr.lv[:, cut:cut + HZ]
            seeds = []
            for s in range(a.seeds):
                print(f"=== fold {k} seed {s} {time.strftime('%H:%M:%S')}", flush=True)
                seeds.append(train_predict(arr, cut, s, a.epochs, hubs, verbose_y=truth))
            snaps = {ep: np.mean([sd[ep] for sd in seeds], 0) for ep in seeds[0]}
            v = to_rows(full, arr, cut, vm, snaps)
            v["y"] = full.loc[vm, "OrderVolume"].values
            v["fold"] = k
            for ep in snaps:
                print(f"  fold {k} @{ep}: RMSLE/excl/RMSPE " + " ".join(f"{x:.5f}" for x in pl.score(v, str(ep))), flush=True)
            oof.append(v)
            old = pl.read_oof("S_nn")
            if old is not None:
                old = old[~old.fold.isin([x.fold.iloc[0] for x in oof])]
            pd.concat(([old] if old is not None else []) + oof)[["HubID", "Date", "IsOpen", "y", "fold", *map(str, snaps)]] \
                .sort_values(["fold", "HubID", "Date"]).to_csv(f"{pl.WORK}/oof_S_nn.csv", index=False)
    else:
        cutd = full.loc[full.is_test == 1, "Date"].min()
        cut = (cutd - full.Date.min()).days
        tm = full.is_test == 1
        seeds = [train_predict(arr, cut, s, a.epochs, hubs) for s in range(a.seeds)]
        P = np.mean([sd[a.epochs] for sd in seeds], 0)
        t = to_rows(full, arr, cut, tm, {a.epochs: P})
        t.insert(0, "Id", full.loc[tm, "Id"].astype(int).values)
        t.rename(columns={str(a.epochs): "pred"}).to_csv(f"{pl.WORK}/test_S_nn.csv", index=False)
        print("wrote", f"{pl.WORK}/test_S_nn.csv")


if __name__ == "__main__":
    main()
