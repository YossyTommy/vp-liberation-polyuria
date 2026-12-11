"""rev_mimic_C.py - JCC revision, MIMIC-IV. Descriptive analyses for Reviewer 2.
C2 fluid intake 0-24 h after T0 (minor comment 2); C3 stays with and without evaluable urine charting (comment 5);
C4 mean arterial pressure 0-8 h after T0 and end of invasive ventilation within 24 h (comment 1, minor comment 1).
"""
import os, warnings
import numpy as np, pandas as pd
import rev_lib as R
from rev_lib import mc
warnings.filterwarnings("ignore")
OUT = os.path.join(R.OUT, "mimic"); os.makedirs(OUT, exist_ok=True)
D = R.load("D"); Pm = D[mc.populations(D)["primary"]].copy()
miqr = lambda x: "%.2f [%.2f-%.2f]" % (x.median(), x.quantile(.25), x.quantile(.75))
npc = lambda x: "%d (%.1f%%)" % (x.sum(), 100 * x.mean())
# ---- C2 ----------------------------------------------------------------------------------
I = R.load("ie_post24")
FL = I.ordercategorydescription.isin(["Continuous IV", "Bolus"])
sets = {"total_intake_L": I.amount > 0,
        "iv_crystalloid_L": FL & I.itemid.isin([225158, 225828, 226364, 225159, 225823, 225827, 225825, 220949, 220950]),
        "isotonic_crystalloid_L": FL & I.itemid.isin([225158, 225828, 226364]),
        "fluid_bolus_order_L": I.ordercategoryname == "03-IV Fluid Bolus",
        "free_water_L": (I.itemid == 225797) | (FL & (I.itemid == 220949)),
        "hypotonic_or_free_water_L": (I.itemid == 225797) | (FL & I.itemid.isin([220949, 225159, 225823]))}
for k, m in sets.items():
    Pm[k] = Pm.stay_id.map(I[m].groupby("stay_id").amount.sum()).fillna(0) / 1000
Pm["uo24_L"] = Pm.uo24_ml / 1000
rows = []
for lab, m in (("all", Pm.poly24 >= 0), ("polyuria within 24 h", Pm.poly24 == 1), ("no polyuria within 24 h", Pm.poly24 == 0),
               ("polyuria onset 0-8 h", Pm.poly8 == 1)):
    for g in ("VP", "NE"):
        s = Pm[m & (Pm.grp == g)]
        r = dict(subset=lab, group=g, n=len(s))
        for k in list(sets) + ["uo24_L"]:
            r[k] = miqr(s[k])
        r["any_free_water"] = npc(s.free_water_L > 0); r["any_hypotonic_or_free_water"] = npc(s.hypotonic_or_free_water_L > 0)
        r["any_fluid_bolus_order"] = npc(s.fluid_bolus_order_L > 0)
        rows.append(r)
c2 = pd.DataFrame(rows); c2.to_csv(os.path.join(OUT, "C2_fluid_intake_post24h.csv"), index=False)
pd.set_option("display.width", 300); print(c2.T.to_string())
# ---- C3 ----------------------------------------------------------------------------------
B = D[mc.cohort(D, obs_thr=0) & (D.vaso_at_t0 == 0) & (D.pre_poly == 0)].copy()
B["evaluable"] = (B.obs24 >= 12).astype(int)
B["death24"] = (B.death_t <= 24).astype(int); B["icuout24"] = (B.icuout_t <= 24).astype(int)
B["kdigo_ge1"] = (B.kdigo_pre >= 1).astype(float).where(B.kdigo_pre.notna())
rows = []
for g in ("VP", "NE"):
    for e in (1, 0):
        s = B[(B.grp == g) & (B.evaluable == e)]
        r = dict(group=g, urine_recorded_ge12_of_24=e, n=len(s), age=miqr(s.anchor_age), obs24=miqr(s.obs24),
                 press_h=miqr(s.press_h), lactate=miqr(s.lactate_pre24.dropna()), icu_stay_after_T0_h=miqr(s.icuout_t))
        for c in ("male", "sepsis", "card_surg", "cvicu", "vent_t0", "diur_pre24", "restart24", "icuout24", "death24", "hospital_expire_flag"):
            r[c] = npc(s[c])
        r["kdigo_ge1"] = npc(s.kdigo_ge1.dropna())
        rows.append(r)
c3 = pd.DataFrame(rows); c3.to_csv(os.path.join(OUT, "C3_evaluable_vs_not.csv"), index=False); print(c3.T.to_string())
# ---- C4 ----------------------------------------------------------------------------------
mp = R.load("mp"); mp = mp[mp.stay_id.isin(set(Pm.stay_id))].merge(Pm[["stay_id", "t0"]], on="stay_id")
mp["h"] = mc.hrs(mp.charttime, mp.t0)
for lab, lo, hi in (("map_0_8", 0, 8), ("map_8_24", 8, 24)):
    Pm[lab] = Pm.stay_id.map(mp[(mp.h >= lo) & (mp.h < hi)].groupby("stay_id").v.median())
x = mp[(mp.h >= 0) & (mp.h < 8)]
Pm["map_lt65_frac_0_8"] = Pm.stay_id.map(x.assign(l=x.v < 65).groupby("stay_id").l.mean())
pr = R.load("proc"); V_ = pr[(pr.itemid == 225792)].merge(Pm[["stay_id", "t0"]], on="stay_id")
V_ = V_[(V_.starttime <= V_.t0) & (V_.endtime >= V_.t0)]; V_["he"] = mc.hrs(V_.endtime, V_.t0)
ve = V_.groupby("stay_id").he.max()
Pm["vent_end_24"] = (Pm.stay_id.map(ve) <= 24).astype(int); Pm["vent_end_8"] = (Pm.stay_id.map(ve) <= 8).astype(int)
rows = []
for g in ("VP", "NE"):
    s = Pm[Pm.grp == g]; sv = s[s.vent_t0 == 1]
    rows.append(dict(group=g, n=len(s), map_base_6h_before=miqr(s.map_base.dropna()), map_0_8h=miqr(s.map_0_8.dropna()), map_8_24h=miqr(s.map_8_24.dropna()),
                     n_map_0_8=int(s.map_0_8.notna().sum()), frac_readings_lt65_0_8h=miqr(s.map_lt65_frac_0_8.dropna()),
                     stays_median_map_lt65_0_8h=npc((s.map_0_8.dropna() < 65)), ventilated_at_T0=len(sv),
                     ventilation_ended_within_8h=npc(sv.vent_end_8), ventilation_ended_within_24h=npc(sv.vent_end_24)))
c4 = pd.DataFrame(rows); c4.to_csv(os.path.join(OUT, "C4_map_ventilation.csv"), index=False); print(c4.T.to_string())
