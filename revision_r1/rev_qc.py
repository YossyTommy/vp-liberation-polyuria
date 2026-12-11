"""rev_qc.py - JCC revision: consistency checks requested by the co-author review (2026-12-11).
QC1 loop-diuretic rates by definition; QC2 stays excluded for urine charting on the denominator of the flow chart
(Figure 1b) and timing of death / ICU discharge; QC3 what 'restart within 2 h' can capture under the episode-joining rules."""
import os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import rev_lib as R
from rev_lib import mc
OUT = os.path.join(R.OUT, "qc"); os.makedirs(OUT, exist_ok=True)
npc = lambda x: "%d/%d (%.1f%%)" % (x.sum(), len(x), 100 * x.mean())
D = R.load("D"); Pm = D[mc.populations(D)["primary"]]
print("== QC1 MIMIC covariate diur_pre24 (IV loop, ICU inputevents):", {g: npc(s.diur_pre24) for g, s in Pm.groupby("grp")})
# ---- QC2 MIMIC: flow-chart denominator ----
F = D[mc.cohort(D, obs_thr=0)].copy()           # adult, T0 in ICU, alive at T0, no RRT, no pituitary/DI/brain-death code
F["ev"] = (F.obs24 >= 12).astype(int)
print("== QC2 MIMIC flow denominator:", {g: (len(s), int(s.ev.sum()), round(100 * s.ev.mean(), 1)) for g, s in F.groupby("grp")})
print("deaths before T0 in this set:", int((F.death_t < 0).sum()), "; death_t missing but hospital death:", int((F.death_t.isna() & (F.hospital_expire_flag == 1)).sum()))
rows = []
for lab, B in (("flow-chart denominator (Figure 1b step)", F), ("all other primary criteria met (as first reported)", F[(F.vaso_at_t0 == 0) & (F.pre_poly == 0)])):
    for g in ("VP", "NE"):
        for e in (1, 0):
            s = B[(B.grp == g) & (B.ev == e)]
            d24 = s.death_t <= 24; o24 = s.icuout_t <= 24
            rows.append(dict(denominator=lab, group=g, urine_ge12=e, n=len(s), vaso_running_at_T0=npc(s.vaso_at_t0 == 1),
                             death_le24h=npc(d24), death_le6h=npc(s.death_t <= 6), icu_out_le24h=npc(o24), death_or_out_le24h=npc(d24 | o24),
                             out_alive_le24h=npc(o24 & ~d24), neither_le24h=npc(~(d24 | o24)), bins_recorded_median=s.obs24.median(),
                             death_t_median_if_le24=round(s.death_t[d24].median(), 1) if d24.any() else np.nan))
q2 = pd.DataFrame(rows); q2.to_csv(os.path.join(OUT, "QC2_mimic_urine_exclusion.csv"), index=False)
pd.set_option("display.width", 250); print(q2.T.to_string())
x = F[(F.grp == "VP") & (F.ev == 0) & (F.vaso_at_t0 == 0) & (F.pre_poly == 0)]
print("VP, excluded, no vaso at T0: death_t quantiles", x.death_t.quantile([.1, .25, .5, .75, .9]).round(1).to_dict(), "min", round(x.death_t.min(), 2))
# ---- QC3 MIMIC: index-drug restart cannot occur within the joining gap (1 h) ----
print("== QC3 MIMIC restart_t < =1 h:", int((Pm.restart_t <= 1).sum()), "of", len(Pm), "; idx_restart_t min", round(Pm.idx_restart_t.min(), 2))
