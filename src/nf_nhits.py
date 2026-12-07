"""N-HiTS (neuralforecast) on the hub series: a well-tested library baseline for the
sequence-model experiments.

Series = log1p(volume) per hub on a complete daily grid; closed and missing days are excluded
from the loss with neuralforecast's `available_mask`. Known-future exogenous inputs: open,
promo, school, holiday, weekday and the event-distance features the GBMs use.
Writes work/oof_N_nhits.csv in the pipeline's format.

    python -P src/nf_nhits.py data --folds 0 --steps 1500
"""
import argparse
import logging
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as pl  # noqa: E402

warnings.filterwarnings("ignore")
logging.getLogger("lightning").setLevel(logging.ERROR)
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)

HZ = pl.HORIZON
EVENTS = {"days_since_closed": 14, "days_until_closed": 14, "days_since_holiday": 14, "days_until_holiday": 14,
          "closed_next7": 7, "closed_prev7": 7, "days_since_promo_start": 14, "days_until_promo_end": 14,
          "days_since_refurb": 30, "days_until_refurb": 30}
FUTR = ["open", "promo", "school", "holiday", "dom"] + [f"dow{k}" for k in range(7)] + list(EVENTS)


def long_frame(full):
    """Complete hub x day grid with target, mask and exogenous columns."""
    dates = pd.date_range(full.Date.min(), full.Date.max())
    grid = pd.MultiIndex.from_product([sorted(full.HubID.unique()), dates], names=["HubID", "Date"]).to_frame(index=False)
    f = grid.merge(full, on=["HubID", "Date"], how="left")
    df = pd.DataFrame({"unique_id": f.HubID.astype(str), "ds": f.Date})
    df["y"] = f.lv.fillna(0.0).astype("float32")
    df["available_mask"] = f.lv.notna().astype("float32")  # closed, missing and test days excluded
    df["open"] = f.IsOpen.fillna(0).astype("float32")
    df["promo"] = f.PromoActive.fillna(0).astype("float32")
    df["school"] = f.SchoolClosureFlag.fillna(0).astype("float32")
    df["holiday"] = (f.RegionalHoliday.fillna(0) > 0).astype("float32")
    df["dom"] = (f.Date.dt.day / 31).astype("float32")
    for k in range(7):
        df[f"dow{k}"] = (f.Date.dt.dayofweek == k).astype("float32")
    for c, s in EVENTS.items():
        df[c] = (f[c].fillna(s).clip(0, s) / s).astype("float32")
    df["is_test"] = f.is_test.fillna(0).values
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--folds", default="0")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--input", type=int, default=112)
    a = ap.parse_args()
    from neuralforecast import NeuralForecast
    from neuralforecast.models import NHITS

    full = pl.prepare(a.data_dir)
    df = long_frame(full)
    oof = []
    for k in [int(x) for x in a.folds.split(",")]:
        cut = pl.fold_cut(full, k)
        train = df[df.ds < cut].drop(columns="is_test")
        futr = df[(df.ds >= cut) & (df.ds < cut + pd.Timedelta(days=HZ))][["unique_id", "ds", *FUTR]]
        model = NHITS(h=HZ, input_size=a.input, futr_exog_list=FUTR, scaler_type="robust",
                      max_steps=a.steps, learning_rate=1e-3, batch_size=64, windows_batch_size=512,
                      val_check_steps=10 ** 9, random_seed=0, accelerator="cpu",
                      enable_progress_bar=False, enable_model_summary=False, logger=False)
        nf = NeuralForecast(models=[model], freq="D")
        print(f"=== fold {k}: train to {cut.date()}, {train.unique_id.nunique()} series", flush=True)
        nf.fit(train)
        fc = nf.predict(futr_df=futr).reset_index()
        fc["HubID"] = fc.unique_id.astype(int)
        vm = (full.is_test == 0) & (full.Date >= cut) & (full.Date < cut + pd.Timedelta(days=HZ))
        v = full.loc[vm, ["HubID", "Date", "IsOpen", "OrderVolume"]].rename(columns={"OrderVolume": "y"})
        v = v.merge(fc[["HubID", "ds", "NHITS"]].rename(columns={"ds": "Date", "NHITS": str(a.steps)}), on=["HubID", "Date"], how="left")
        v["fold"] = k
        print(f"  fold {k}: RMSLE/excl/RMSPE " + " ".join(f"{x:.5f}" for x in pl.score(v, str(a.steps))), flush=True)
        oof.append(v)
    pd.concat(oof)[["HubID", "Date", "IsOpen", "y", "fold", str(a.steps)]].sort_values(["fold", "HubID", "Date"]) \
        .to_csv(f"{pl.WORK}/oof_N_nhits.csv", index=False)


if __name__ == "__main__":
    main()
