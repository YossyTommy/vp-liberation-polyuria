"""rev_mimic_A.py - JCC revision, MIMIC-IV.
A  pre-T0 diuretics (Reviewer 1, comment 1): inventory by class, dose of IV loop diuretics,
   exclusion sensitivity analyses, 'diuretic-free' analysis, strata of IV loop dose.
C1 sustained liberation (Reviewer 2, comment 1): stays without vasopressor restart within 2/6/12/24 h.
Cohort, covariates, imputation and models are those of the submitted analysis (mimic_common / mimic_models).
"""
import os, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
import rev_lib as R
from rev_lib import mc, mm
warnings.filterwarnings("ignore")
OUT = os.path.join(R.OUT, "mimic"); os.makedirs(OUT, exist_ok=True)

D = R.load("D"); IMPS = R.load("IMPS"); coint = R.load("coint")
Pm = D[mc.populations(D)["primary"]].copy()
CLASSES = ["loop", "thiazide", "acetazolamide", "k_sparing", "v2_antagonist", "sglt2", "mannitol"]
ADMIN = r"^(?:Delayed |Partial )?(?:Administered|Started|Restarted|Confirmed)"
key = Pm[["stay_id", "hadm_id", "t0", "intime"]]


def exposure(w=None):
    """Exposure before T0 by class. w = hours before T0; None = from ICU admission to T0.
    adm_* administration recorded (ICU inputevents or eMAR); ord_* prescription order overlapping the window."""
    lo = lambda m: (m.t0 - pd.Timedelta(hours=w)) if w else m.intime
    X = pd.DataFrame(index=Pm.stay_id)
    dv = R.load("dv").merge(key, on="stay_id")
    dv = dv[(dv.starttime >= lo(dv)) & (dv.starttime < dv.t0)]
    X["iv_loop_ie"] = X.index.isin(set(dv.stay_id))
    dv["feq"] = np.where(dv.itemid == 229639, dv.amt * 40, dv.amt)
    X["iv_loop_feq_mg"] = dv.groupby("stay_id").feq.sum().reindex(X.index).fillna(0)
    ie = R.load("ie"); man = ie[ie.itemid.isin(mc.MANNITOL) & (ie.amount > 0)].merge(key, on="stay_id")
    man = man[(man.endtime >= lo(man)) & (man.starttime < man.t0)]
    e = R.load("emar_diur"); e = e[e.event_txt.fillna("").str.contains(ADMIN, regex=True)].merge(key, on="hadm_id")
    e = e[(e.charttime >= lo(e)) & (e.charttime < e.t0)]
    r = R.load("rx_diur").merge(key, on="hadm_id")
    r = r[(r.starttime < r.t0) & (r.stoptime.fillna(r.starttime) > lo(r))]
    for c in CLASSES + ["desmopressin"]:
        a = set(e.loc[e.cls == c, "stay_id"])
        if c == "loop": a |= set(dv.stay_id)
        if c == "mannitol": a |= set(man.stay_id)
        X["adm_" + c] = X.index.isin(a)
        X["ord_" + c] = X.index.isin(set(r.loc[r.cls == c, "stay_id"]))
        X["any_" + c] = X["adm_" + c] | X["ord_" + c]
    X["adm_any"] = X[["adm_" + c for c in CLASSES]].any(axis=1)
    X["any_any"] = X[["any_" + c for c in CLASSES]].any(axis=1)
    X["any_nonloop"] = X[["any_" + c for c in CLASSES if c != "loop"]].any(axis=1)
    return X


def nfmt(s, g):
    return "%d/%d (%.1f%%)" % (s[g].sum(), g.sum(), 100 * s[g].mean())


# ---- A1 inventory ---------------------------------------------------------------------
EXP = {w: exposure(w) for w in (6, 12, 24, None)}
vp = (Pm.set_index("stay_id").grp == "VP")
rows = []
for w, X in EXP.items():
    for c in CLASSES + ["desmopressin"]:
        for src, lab in (("adm_", "administration recorded"), ("ord_", "order overlapping window"), ("any_", "either")):
            s = X[src + c]
            rows.append(dict(window="ICU admission to T0" if w is None else "%d h before T0" % w, drug_class=c, source=lab,
                             VP=nfmt(s, vp.reindex(X.index).values), NE=nfmt(s, ~vp.reindex(X.index).values),
                             n_VP=int(s[vp.reindex(X.index).values].sum()), n_NE=int(s[~vp.reindex(X.index).values].sum())))
    for col, lab in (("iv_loop_ie", "IV loop diuretic, ICU inputevents (covariate definition)"), ("adm_any", "any diuretic class, administration recorded"),
                     ("any_any", "any diuretic class, administered or ordered"), ("any_nonloop", "any non-loop class, administered or ordered")):
        s = X[col]
        rows.append(dict(window="ICU admission to T0" if w is None else "%d h before T0" % w, drug_class="(summary)", source=lab,
                         VP=nfmt(s, vp.reindex(X.index).values), NE=nfmt(s, ~vp.reindex(X.index).values),
                         n_VP=int(s[vp.reindex(X.index).values].sum()), n_NE=int(s[~vp.reindex(X.index).values].sum())))
inv = pd.DataFrame(rows); inv.to_csv(os.path.join(OUT, "A1_diuretic_inventory.csv"), index=False)
print(inv[inv.window == "24 h before T0"].drop(columns=["n_VP", "n_NE"]).to_string(index=False))
print(inv[(inv.drug_class == "(summary)")].drop(columns=["n_VP", "n_NE"]).to_string(index=False))
# dose of IV loop diuretics (furosemide equivalents; bumetanide 1 mg = furosemide 40 mg), 24 h before T0
X24 = EXP[24]; dose = []
for g, m in (("VP", vp.reindex(X24.index).values), ("NE", ~vp.reindex(X24.index).values)):
    x = X24.loc[m & X24.iv_loop_ie.values, "iv_loop_feq_mg"]
    dose.append(dict(group=g, n_exposed=len(x), median=x.median(), q1=x.quantile(.25), q3=x.quantile(.75),
                     le40=int((x <= 40).sum()), gt40=int((x > 40).sum()), gt100=int((x > 100).sum())))
dose = pd.DataFrame(dose); dose.to_csv(os.path.join(OUT, "A1_iv_loop_dose_24h.csv"), index=False); print(dose.to_string(index=False))
eh = set(int(x) for x in open(os.path.join(R.WORK, "emar_hadm.txt")).read().split() if x.strip().isdigit()) if os.path.exists(os.path.join(R.WORK, "emar_hadm.txt")) else None
if eh:
    cov = Pm.assign(emar=Pm.hadm_id.isin(eh)).groupby("grp").emar.agg(["sum", "count", "mean"]); print("eMAR coverage\n", cov)
    cov.to_csv(os.path.join(OUT, "A1_emar_coverage.csv"))


# ---- models ---------------------------------------------------------------------------
def noagent_outcome(d, coint, hours=6):      # identical to mimic/02_primary_analysis.py
    on = d.set_index("stay_id").onset
    c = coint[coint.stay_id.isin(set(on.dropna().index))].copy()
    c["on"] = c.stay_id.map(on)
    hit = c[(c.he >= c.on - 2 - hours) & (c.h <= c.on)]
    bad = set(hit.stay_id)
    out = d.copy()
    for y, lo, hi in (("poly24", 0, 24), ("poly8", 0, 8), ("poly_8_24", 8, 24)):
        out[y + "_noagent"] = ((out.onset > lo) & (out.onset <= hi) & ~out.stay_id.isin(bad)).astype(int)
    return out


WCOV = ["vp", "age10", "male", "cvicu", "na_pre", "map_base", "log_lact", "diur_pre24", "fluid_pre24_l", "log_press_h",
        "ne_peak_c", "other_vaso_pre", "vent_t0", "steroid_pre24", "inotrope_t0", "sepsis", "card_surg", "emergency"]


def ror(d, onset="onset", bad=None):
    """Ratio of the odds ratios, onset 0-8 h vs >8-24 h (multinomial model, complete case; as mimic/04_window_test.py)."""
    P = d.copy()
    P["cat"] = np.select([P[onset] <= 8, (P[onset] > 8) & (P[onset] <= 24)], [1, 2], 0)
    if bad is not None: P.loc[P.stay_id.isin(bad), "cat"] = 0
    cv = [c for c in WCOV if P[c].nunique() > 1]
    Q = P.dropna(subset=cv).copy()
    Kd = pd.get_dummies(Q.kdigo_cat, prefix="k", drop_first=True).astype(float)
    Xm = sm.add_constant(pd.concat([Q[cv].astype(float), Kd], axis=1))
    r = sm.MNLogit(Q.cat, Xm).fit(disp=0, cov_type="cluster", cov_kwds={"groups": Q.subject_id}, maxiter=200)
    V = r.cov_params(); b1, b2 = r.params.loc["vp", 0], r.params.loc["vp", 1]
    v1, v2, c = V.loc[("1", "vp"), ("1", "vp")], V.loc[("2", "vp"), ("2", "vp")], V.loc[("1", "vp"), ("2", "vp")]
    dd, se = b1 - b2, np.sqrt(v1 + v2 - 2 * c)
    return dict(ROR=np.exp(dd), ROR_lo=np.exp(dd - 1.96 * se), ROR_hi=np.exp(dd + 1.96 * se), ROR_logse=se, ROR_n=int(r.nobs))


RES = []


def add(section, label, d, ys=mm.YS, do_ror=True, bad=None):
    cov = mm.COV_MI if d.diur_pre24.nunique() > 1 else mm.cov_without("diur_pre24")
    for y, yl in zip(ys, mm.YS):
        o = mm.or_mi(d, IMPS, y, cov=cov)["vp"]
        g = d.grp == "VP"
        RES.append(dict(section=section, analysis=label, outcome=yl, n_VP=int(g.sum()), n_NE=int((~g).sum()),
                        ev_VP=int(d.loc[g, y].sum()), ev_NE=int(d.loc[~g, y].sum()),
                        pct_VP=round(100 * d.loc[g, y].mean(), 1), pct_NE=round(100 * d.loc[~g, y].mean(), 1),
                        aOR=o["OR"], lo=o["lo"], hi=o["hi"], p=o["p"],
                        logse=(np.log(o["hi"]) - np.log(o["lo"])) / (2 * 1.96), diur_cov="yes" if "diur_pre24" in cov else "dropped"))
    if do_ror:
        try:
            r = ror(d, bad=bad)
            RES.append(dict(section=section, analysis=label, outcome="ROR 0-8 vs >8-24", n_VP=int((d.grp == "VP").sum()),
                            n_NE=int((d.grp != "VP").sum()), aOR=r["ROR"], lo=r["ROR_lo"], hi=r["ROR_hi"], logse=r["ROR_logse"]))
        except Exception as ex:
            print("ROR failed", label, ex)
    print(label, "done", flush=True)


sid = Pm.stay_id.values
add("check", "primary analysis (reproduction)", Pm)
for w in (6, 12, 24, None):
    X = EXP[w]; wl = "ICU admission to T0" if w is None else "%d h before T0" % w
    add("A2", "excluded: IV loop diuretic (ICU-charted), " + wl, Pm[~X.iv_loop_ie.reindex(sid).values])
    add("A2", "excluded: any diuretic class, administration recorded, " + wl, Pm[~X.adm_any.reindex(sid).values])
    add("A2", "excluded: any diuretic class, administered or ordered, " + wl, Pm[~X.any_any.reindex(sid).values])
Pn = noagent_outcome(Pm, coint)
bad = set(Pn.loc[Pn.onset.notna() & (Pn.poly24 == 1) & (Pn.poly24_noagent == 0), "stay_id"])
NA = ["poly24_noagent", "poly8_noagent", "poly_8_24_noagent"]
add("A3", "polyuria not preceded (6 h) by loop diuretic/mannitol/hypertonic saline [submitted sensitivity h]", Pn, NA, bad=bad)
add("A3", "diuretic-free: no diuretic class administered or ordered 24 h before T0 AND polyuria not preceded by agent",
    Pn[~EXP[24].any_any.reindex(sid).values], NA, bad=bad)
add("A3", "diuretic-free: no diuretic class administered or ordered 12 h before T0 AND polyuria not preceded by agent",
    Pn[~EXP[12].any_any.reindex(sid).values], NA, bad=bad)
f = EXP[24].iv_loop_feq_mg.reindex(sid).values
add("A4", "stratum: no IV loop diuretic 24 h before T0", Pm[f == 0], do_ror=False)
add("A4", "stratum: IV loop diuretic 24 h before T0, <=40 mg furosemide eq.", Pm[(f > 0) & (f <= 40)], do_ror=False)
add("A4", "stratum: IV loop diuretic 24 h before T0, >40 mg furosemide eq.", Pm[f > 40], do_ror=False)
rs = Pm.restart_t.fillna(np.inf)
for h in (2, 6, 12, 24):
    add("C1", "no vasopressor restart within %d h after T0" % h, Pm[rs > h])
res = pd.DataFrame(RES)
res["aOR_fmt"] = res.apply(lambda r: "%.2f (%.2f-%.2f)" % (r.aOR, r.lo, r.hi), axis=1)
res.to_csv(os.path.join(OUT, "A_C1_models.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 95)
print(res[["section", "analysis", "outcome", "n_VP", "n_NE", "ev_VP", "ev_NE", "aOR_fmt"]].to_string(index=False))
rt = pd.DataFrame([dict(hours=h, VP="%d/%d" % ((Pm.restart_t[Pm.grp == "VP"] <= h).sum(), (Pm.grp == "VP").sum()),
                        NE="%d/%d" % ((Pm.restart_t[Pm.grp == "NE"] <= h).sum(), (Pm.grp == "NE").sum())) for h in (1, 2, 6, 8, 12, 24)])
rt.to_csv(os.path.join(OUT, "C1_restart_by_hours.csv"), index=False); print(rt.to_string(index=False))
