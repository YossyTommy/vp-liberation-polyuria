"""rev_eicu_BC.py - JCC revision, eICU-CRD. B: polyuria around vasopressor restart by the agent restarted first;
C2 intake 0-24 h after T0 (total only; fluid composition is not recorded uniformly); C3 stays with and without
evaluable urine charting; C4 mean arterial pressure after T0. Descriptive. Definitions as rev_mimic_B.py / _C.py;
restart = first positive vasopressor record after T0 (as in the submitted analysis), agents = classes with a positive
record within 60 min of it."""
import os, warnings
import numpy as np, pandas as pd
import rev_eicu_lib as E
warnings.filterwarnings("ignore")
OUT = os.path.join(E.OUT, "eicu"); os.makedirs(OUT, exist_ok=True)
C = E.load("C"); PR = C[C.primary == 1].copy(); ids = set(PR.patientunitstayid)
miqr = lambda x: "%.2f [%.2f-%.2f]" % (x.median(), x.quantile(.25), x.quantile(.75)) if len(x) else ""
npc = lambda x: "%d (%.1f%%)" % (x.sum(), 100 * x.mean()) if len(x) else ""
pos = E.load("pos"); pp = pos[pos.patientunitstayid.isin(ids) & (pos.dt > 0)].copy()
PRESS = ["vp", "ne", "pe", "epi", "dopa", "ang"]
pp = pp[pp[["c_" + c for c in PRESS]].any(axis=1)]
first = pp.groupby("patientunitstayid").dt.min()
assert np.allclose((PR.patientunitstayid.map(first) / 60).values, PR.restart_h.values, equal_nan=True)
pp["first"] = pp.patientunitstayid.map(first)
a = pp[pp.dt <= pp["first"] + 60].groupby("patientunitstayid")[["c_" + c for c in PRESS]].any()


def cls(r):
    o = r[["c_pe", "c_epi", "c_dopa", "c_ang"]].any()
    if r.c_vp and not r.c_ne and not o: return "VP alone"
    if r.c_ne and not r.c_vp and not o: return "NE alone"
    if r.c_vp: return "VP + other vasopressor"
    if r.c_ne: return "NE + other (no VP)"
    return "other vasopressor only"


PR["agent"] = PR.patientunitstayid.map(a.apply(cls, axis=1))
ur = E.load("ur")
u2 = ur[ur.patientunitstayid.isin(ids)].merge(PR[["patientunitstayid", "t0", "weight_kg"]], on="patientunitstayid")
u2 = u2[u2.weight_kg > 0]; u2["h"] = np.floor((u2.intakeoutputoffset - u2.t0) / 60)
u3 = u2[(u2.h >= -24) & (u2.h < 72)]
hr = u3.groupby(["patientunitstayid", "h"]).agg(ml=("v", "sum"), w=("weight_kg", "first")).reset_index(); hr["rate"] = hr.ml / hr.w
rates = {s: dict(zip(g.h.astype(int), g.rate)) for s, g in hr.groupby("patientunitstayid")}


def windows(sid, t):
    rr = rates.get(sid, {}); b = int(np.floor(t))
    pre = [rr[h] for h in range(max(0, b - 4), b) if h in rr]; post = [rr[h] for h in range(b + 1, b + 7) if h in rr]
    last = [rr[h] for h in (b - 1, b - 2) if h in rr and h >= 0]
    res = None; run = 0
    for h in range(b + 1, b + 7):
        if h in rr and rr[h] <= 3:
            run += 1
            if run == 2: res = h + 1 - b; break
        else: run = 0
    return dict(n_pre=len(pre), n_post=len(post), pre=np.mean(pre) if pre else np.nan, post=np.mean(post) if post else np.nan,
                pre_gt3=np.mean([x > 3 for x in pre]) if pre else np.nan, post_gt3=np.mean([x > 3 for x in post]) if post else np.nan,
                last_gt3=bool(last and last[0] > 3), resolved6=res is not None)


Rz = PR[PR.restart_h <= 24].copy()
Rz = pd.concat([Rz, pd.DataFrame([windows(s, t) for s, t in zip(Rz.patientunitstayid, Rz.restart_h)], index=Rz.index)], axis=1)
Rz["poly_before"] = Rz.uo_onset_h <= Rz.restart_h; Rz["ongoing"] = Rz.poly_before & Rz.last_gt3
Rz["poly_after24"] = (Rz.uo_onset_h > Rz.restart_h) & (Rz.uo_onset_h <= 24); Rz["evaluable_w"] = (Rz.n_pre >= 2) & (Rz.n_post >= 3)
rows = []
for g in ("VP", "NE"):
    P_ = PR[PR.grp == g]
    rows.append(dict(group=g, first_restart_agent="(all stays)", n=len(P_), polyuria24=int(P_.polyuria_24h.sum()), restart24=int((P_.restart_h <= 24).sum())))
    for ag, s in Rz[Rz.grp == g].groupby("agent"):
        rows.append(dict(group=g, first_restart_agent=ag, n=len(s), restart_h_median=round(s.restart_h.median(), 1), polyuria24=int(s.polyuria_24h.sum()),
                         onset_before_restart=int(s.poly_before.sum()), ongoing_at_restart=int(s.ongoing.sum()),
                         ongoing_and_evaluable=int((s.ongoing & s.evaluable_w).sum()), onset_after_restart_24h=int(s.poly_after24.sum()),
                         evaluable_windows=int(s.evaluable_w.sum())))
b1 = pd.DataFrame(rows); b1.to_csv(os.path.join(OUT, "B1_restart_agent_counts.csv"), index=False)
pd.set_option("display.width", 250); print(b1.to_string(index=False))
rows = []
Ev = Rz[Rz.evaluable_w]
for g in ("VP", "NE"):
    for ag in ("VP alone", "NE alone", "VP + other vasopressor", "NE + other (no VP)", "other vasopressor only"):
        for lab, s in (("all restarts with evaluable windows", Ev[(Ev.grp == g) & (Ev.agent == ag)]),
                       ("polyuria ongoing at restart", Ev[(Ev.grp == g) & (Ev.agent == ag) & Ev.ongoing])):
            if len(s) == 0: continue
            d = s.post - s.pre
            rows.append(dict(group=g, agent=ag, subset=lab, n=len(s), pre=miqr(s.pre), post=miqr(s.post), change=miqr(d),
                             pct_hours_gt3_pre=round(100 * s.pre_gt3.mean(), 1), pct_hours_gt3_post=round(100 * s.post_gt3.mean(), 1), resolved_6h=int(s.resolved6.sum())))
b2 = pd.DataFrame(rows); b2.to_csv(os.path.join(OUT, "B2_urine_around_restart.csv"), index=False); print(b2.to_string(index=False))
# ---- C2 total intake 0-24 h --------------------------------------------------------------
it = E.load("intake"); it = it[it.patientunitstayid.isin(ids)].merge(PR[["patientunitstayid", "t0"]], on="patientunitstayid")
it["h"] = (it.intakeoutputoffset - it.t0) / 60
x = it[(it.h > 0) & (it.h <= 24)]
PR["intake_post24_l"] = PR.patientunitstayid.map(x.groupby("patientunitstayid").v.sum()) / 1000
PR["uo24_l"] = PR.uo_24h_ml / 1000
rows = []
for lab, m in (("all", PR.polyuria_24h >= 0), ("polyuria within 24 h", PR.polyuria_24h == 1), ("no polyuria within 24 h", PR.polyuria_24h == 0), ("polyuria onset 0-8 h", PR.poly8 == 1)):
    for g in ("VP", "NE"):
        s = PR[m & (PR.grp == g)]
        rows.append(dict(subset=lab, group=g, n=len(s), n_with_intake_record=int(s.intake_post24_l.notna().sum()),
                         total_intake_L=miqr(s.intake_post24_l.dropna()), uo24_L=miqr(s.uo24_l.dropna())))
c2 = pd.DataFrame(rows); c2.to_csv(os.path.join(OUT, "C2_intake_post24h.csv"), index=False); print(c2.to_string(index=False))
lab_ = it[(it.h > 0) & (it.h <= 24)].celllabel.astype(str).str.lower().value_counts().head(25); print(lab_.to_string())
# ---- C3 ----------------------------------------------------------------------------------
B = C[C.rs_primary == 1].copy(); B["ev"] = B.primary
B["death24"] = ((B.died_icu == 1) & (B.obs_after_t0_h <= 24)).astype(int); B["icuout24"] = (B.obs_after_t0_h <= 24).astype(int)
B["kdigo_ge1"] = B.kdigo_cat.isin(["1", "2", "3"]).astype(int)
rows = []
for g in ("VP", "NE"):
    for e in (1, 0):
        s = B[(B.grp == g) & (B.ev == e)]
        r = dict(group=g, urine_recorded_ge12_of_24=e, n=len(s), age=miqr(s.age_n.dropna()), obs24=miqr(s.obs_h_24), press_h=miqr(s.press_h_pre.dropna()),
                 apache4=miqr(s.apache4.dropna()), icu_stay_after_T0_h=miqr(s.obs_after_t0_h))
        for c in ("male", "sepsis", "card_surg", "cvicu", "mv_t0", "diur_pre24", "kdigo_ge1", "icuout24", "death24", "hosp_death"):
            r[c] = npc(s[c])
        r["restart24"] = npc((s.restart_h <= 24))
        rows.append(r)
c3 = pd.DataFrame(rows); c3.to_csv(os.path.join(OUT, "C3_evaluable_vs_not.csv"), index=False); print(c3.T.to_string())
# ---- C4 ----------------------------------------------------------------------------------
mp = pd.concat([pd.read_csv(os.path.join(E.EX, f)) for f in ("x_vap.csv", "x_vp.csv")], ignore_index=True)
mp = mp[mp.patientunitstayid.isin(ids)]; mp["map"] = pd.to_numeric(mp["map"], errors="coerce"); mp = mp[(mp["map"] > 10) & (mp["map"] < 200)]
mp = mp.merge(PR[["patientunitstayid", "t0"]], on="patientunitstayid"); mp["h"] = (mp.observationoffset - mp.t0) / 60
for lab, lo, hi in (("map_0_8", 0, 8), ("map_8_24", 8, 24)):
    PR[lab] = PR.patientunitstayid.map(mp[(mp.h >= lo) & (mp.h < hi)].groupby("patientunitstayid")["map"].median())
rows = [dict(group=g, n=len(s), map_base_6h_before=miqr(s.map_base.dropna()), map_0_8h=miqr(s.map_0_8.dropna()), map_8_24h=miqr(s.map_8_24.dropna()),
             n_map_0_8=int(s.map_0_8.notna().sum()), stays_median_map_lt65_0_8h=npc(s.map_0_8.dropna() < 65)) for g, s in ((g, PR[PR.grp == g]) for g in ("VP", "NE"))]
c4 = pd.DataFrame(rows); c4.to_csv(os.path.join(OUT, "C4_map.csv"), index=False); print(c4.T.to_string())
