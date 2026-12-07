import sys, pandas as pd, numpy as np
D = sys.argv[1]
tr = pd.read_csv(f"{D}/orders_train.csv", parse_dates=["Date"], low_memory=False)
te = pd.read_csv(f"{D}/orders_test.csv", parse_dates=["Date"], low_memory=False)
hm = pd.read_csv(f"{D}/hub_metadata.csv")
for n, d in [("train", tr), ("test", te), ("hub", hm)]:
    print(f"==== {n} {d.shape}"); print(d.dtypes.to_string()); print(d.isna().sum()[lambda s: s > 0].to_string())
print("train dates", tr.Date.min(), tr.Date.max(), tr.Date.nunique(), "hubs", tr.HubID.nunique())
print("test dates", te.Date.min(), te.Date.max(), te.Date.nunique(), "hubs", te.HubID.nunique())
print("test hubs not in train", set(te.HubID) - set(tr.HubID))
for c in ["IsOpen", "PromoActive", "RegionalHoliday", "SchoolClosureFlag", "Weekday"]:
    print(c, "train", tr[c].value_counts(dropna=False).to_dict(), "test", te[c].value_counts(dropna=False).to_dict())
print(tr.OrderVolume.describe().to_string())
print("zero vol & open", ((tr.OrderVolume == 0) & (tr.IsOpen == 1)).sum(), "nonzero & closed", ((tr.OrderVolume > 0) & (tr.IsOpen == 0)).sum())
print("negative", (tr.OrderVolume < 0).sum())
cnt = tr.groupby("HubID").size(); print("rows/hub", cnt.value_counts().head(10).to_dict())
print("hub cols:", {c: hm[c].nunique() for c in hm.columns})
for c in ["HubFormat", "AssortmentTier", "LoyaltyProgram", "LoyaltyProgramInterval"]:
    print(c, hm[c].value_counts(dropna=False).to_dict())
op = tr[tr.IsOpen == 1]
print("mean vol by weekday", op.groupby("Weekday").OrderVolume.mean().round(0).to_dict())
print("mean vol by promo", op.groupby("PromoActive").OrderVolume.mean().round(0).to_dict())
print("hub mean vol quantiles", op.groupby("HubID").OrderVolume.mean().quantile([0, .05, .5, .95, 1]).round(0).to_dict())
print("test open but NaN?", te.IsOpen.isna().sum(), te[te.IsOpen.isna()].HubID.unique())
# gaps per hub
g = tr.groupby("HubID").Date.agg(["min", "max", "count"])
print("hubs with start>2013-01-01", (g["min"] > "2013-01-01").sum(), "hubs ending before last", (g["max"] < tr.Date.max()).sum())
print(g[g["count"] < g["count"].max()].head(10))
# monthly level
print(op.groupby(op.Date.dt.to_period("M")).OrderVolume.mean().round(0).to_string())
