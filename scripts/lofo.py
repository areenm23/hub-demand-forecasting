"""Leave-one-fold-out blend: fit weights+offset on 3 folds, score the 4th. Honest comparison of model sets.

Run from the repo root after the backtest has written work/oof_<model>.csv for every model named below
(the extra sets need: python -P src/pipeline.py data --models C_et,C_rf,C_hr --stage backtest).
"""
import sys, json, numpy as np
sys.path.insert(0, "src")
import pipeline as pl
from scipy.optimize import minimize
best = json.load(open("work/best_rounds.json"))
sets = {"locked v1 (6 GBMs)": ["A_lgb", "B_lgb", "C_lgb", "A_xgb", "B_xgb", "C_xgb"],
        "v2 (+ET, RF, hub ridge)": ["A_lgb", "B_lgb", "C_lgb", "A_xgb", "B_xgb", "C_xgb", "C_et", "C_rf", "C_hr"],
        "v1 + hub ridge only": ["A_lgb", "B_lgb", "C_lgb", "A_xgb", "B_xgb", "C_xgb", "C_hr"],
        "v1 + RF only": ["A_lgb", "B_lgb", "C_lgb", "A_xgb", "B_xgb", "C_xgb", "C_rf"]}
for label, names in sets.items():
    oo = {n: pl.read_oof(n) for n in names}
    ref = oo[names[0]]
    P = np.column_stack([oo[n][str(best[n])].values for n in names])
    y, op, fold = ref.y.values, ref.IsOpen.values == 1, ref.fold.values
    keep = ~((y == 0) & op)
    def loss(t, fs):
        p = np.where(op, np.expm1(P @ t[:-1] + t[-1]), 0)
        return np.mean([pl.rmsle(y[(fold == k) & keep], p[(fold == k) & keep]) for k in fs])
    out = []
    for k in range(4):
        tr = [f for f in range(4) if f != k]
        r = minimize(loss, np.r_[np.full(len(names), 1 / len(names)), 0], args=(tr,), method="L-BFGS-B",
                     bounds=[(0, 1.5)] * len(names) + [(-0.1, 0.1)])
        out.append(loss(r.x, [k]))
    print(f"{label:26s} held-out excl RMSLE per fold " + " ".join(f"{s:.5f}" for s in out) + f"  mean {np.mean(out):.5f}")
