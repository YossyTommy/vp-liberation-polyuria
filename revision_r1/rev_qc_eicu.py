import os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import rev_eicu_lib as E
OUT = os.path.join(E.OUT, "qc"); os.makedirs(OUT, exist_ok=True)
npc = lambda x: "%d/%d (%.1f%%)" % (x.sum(), len(x), 100 * x.mean())
C = E.load("C"); PR = C[C.primary == 1]
print("== QC1 eICU covariate diur_pre24:", {g: npc(s.diur_pre24) for g, s in PR.groupby("grp")})
F = C[C.riskset == 1].copy(); F["ev"] = F.urine_evaluable
print("== QC2 eICU flow denominator (risk set):", {g: (len(s), int(s.ev.sum()), round(100 * s.ev.mean(), 1)) for g, s in F.groupby("grp")})
rows = []
for lab, B in (("flow-chart denominator (risk set)", F), ("all other primary criteria met (as first reported)", C[C.rs_primary == 1].assign(ev=lambda d: d.primary))):
    for g in ("VP", "NE"):
        for e in (1, 0):
            s = B[(B.grp == g) & (B.ev == e)]
            d24 = (s.died_icu == 1) & (s.obs_after_t0_h <= 24); o24 = s.obs_after_t0_h <= 24
            rows.append(dict(denominator=lab, group=g, urine_ge12=e, n=len(s), any_urine_record=npc(s.has_urine_any == 1), icu_death_le24h=npc(d24),
                             icu_out_le24h=npc(o24), out_alive_le24h=npc(o24 & ~d24), neither_le24h=npc(~o24), bins_recorded_median=s.obs_h_24.median()))
q = pd.DataFrame(rows); q.to_csv(os.path.join(OUT, "QC2_eicu_urine_exclusion.csv"), index=False)
pd.set_option("display.width", 250); print(q.T.to_string())
# QC3: which agent can 'restart' within 2-3 h under the 180-min joining rule
pos = E.load("pos"); pp = pos[pos.patientunitstayid.isin(set(PR.patientunitstayid)) & (pos.dt > 0)]
own = np.where(pp.grp == "VP", pp.c_vp, pp.c_ne)
print("== QC3 eICU: positive records of the INDEX drug with 0 < dt <= 180 min:", int((own & (pp.dt <= 180)).sum()), "; min dt of index-drug record after T0:", pp.dt[own.astype(bool)].min())
for g in ("VP", "NE"):
    s = PR[PR.grp == g]
    print(g, "restart<=2h", int((s.restart_h <= 2).sum()), "restart 2-3h", int(((s.restart_h > 2) & (s.restart_h <= 3)).sum()), "restart 3-6h", int(((s.restart_h > 3) & (s.restart_h <= 6)).sum()), "of", len(s))
print("idx_stop_charted share:", PR.groupby("grp").idx_stop_charted.apply(lambda x: round(x.notna().mean() if x.dtype != bool else x.mean(), 3)).to_dict())
