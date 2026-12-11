"""rev_eicu_A.py - JCC revision, eICU-CRD. Same analyses as rev_mimic_A.py where the data allow.
Diuretic exposure before T0: medication table (orders; drug name, or HICL code when the name is missing, with the
HICL-to-class map learnt from the named rows), infusionDrug (charted infusions) and treatment table.
Usage: python3 rev_eicu_A.py inv | A2a | A2b | A3 | C1   (sections are run separately: 3-minute limit per command)
"""
import os, sys, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
import rev_eicu_lib as E
from rev_eicu_lib import es
warnings.filterwarnings("ignore")
OUT = os.path.join(E.OUT, "eicu"); os.makedirs(OUT, exist_ok=True)
SEC = sys.argv[1]
C = E.load("C"); PR = C[C.primary == 1].copy(); ids = set(PR.patientunitstayid)
OUTCOMES = ("polyuria_24h", "poly8", "poly_8_24")
CLS = [("loop", r"furosemide|lasix|bumetanide|bumex|torsemide|demadex|ethacryn"),
       ("thiazide", r"chlorothiazide|diuril|metolazone|zaroxolyn|chlorthalidone|indapamide|hydrochlorothiazide|hctz|thiazide"),
       ("acetazolamide", r"acetazolamide|diamox"),
       ("k_sparing", r"spironolactone|aldactone|eplerenone|amiloride|triamterene"),
       ("v2_antagonist", r"tolvaptan|samsca|conivaptan|vaprisol"),
       ("sglt2", r"gliflozin|jardiance|farxiga|invokana"),
       ("mannitol", r"mannitol|osmitrol"),
       ("desmopressin", r"desmopressin|ddavp")]
CLASSES = [c for c, _ in CLS if c != "desmopressin"]


def classify(s):
    s = s.astype(str).str.lower(); out = pd.Series(np.nan, index=s.index, dtype="object")
    for k, pat in CLS:
        out[out.isna() & s.str.contains(pat, regex=True)] = k
    return out


def events():
    f = E.P("diur_events")
    if os.path.exists(f): return pd.read_pickle(f)
    med = E.load("med"); med["cls"] = classify(med.drugname)
    named = med[med.cls.notna() & med.drughiclseqno.notna()]
    allnamed = med[(med.drugname != "nan") & med.drughiclseqno.notna()]
    share = named.groupby("drughiclseqno").size() / allnamed.groupby("drughiclseqno").size()
    hmap = named.groupby("drughiclseqno").cls.agg(lambda x: x.mode()[0])[share[share >= 0.9].index]
    nm = (med.drugname == "nan") & med.drughiclseqno.isin(hmap.index)
    med.loc[nm, "cls"] = med.loc[nm, "drughiclseqno"].map(hmap); med["by_hicl"] = nm
    m = med[med.cls.notna() & (med.drugordercancelled.astype(str) != "Yes") & med.patientunitstayid.isin(ids)]
    m = m[["patientunitstayid", "drugstartoffset", "drugstopoffset", "cls", "drugname", "dosage", "routeadmin", "prn", "by_hicl"]].assign(src="medication order")
    inf = E.load("inf"); i = inf[inf.patientunitstayid.isin(ids)].copy(); i["cls"] = classify(i.drugname)
    i = i[i.cls.notna()][["patientunitstayid", "infusionoffset", "cls"]].rename(columns={"infusionoffset": "drugstartoffset"}).assign(src="infusion record")
    trt = E.load("trt"); t = trt[trt.patientunitstayid.isin(ids)].copy(); ts = t.treatmentstring.astype(str)
    t["cls"] = classify(ts); t.loc[t.cls.isna() & ts.str.contains("diuretic", case=False) & ~ts.str.contains("osmotic", case=False), "cls"] = "loop"
    t.loc[t.cls.isna() & ts.str.contains("osmotic diuretic", case=False), "cls"] = "mannitol"
    t = t[t.cls.notna()][["patientunitstayid", "treatmentoffset", "cls"]].rename(columns={"treatmentoffset": "drugstartoffset"}).assign(src="treatment entry")
    ev = pd.concat([m, i, t], ignore_index=True).merge(PR[["patientunitstayid", "t0", "vp"]], on="patientunitstayid")
    ev["h"] = (ev.drugstartoffset - ev.t0) / 60
    ev["hstop"] = np.where((ev.src == "medication order") & (ev.drugstopoffset > ev.drugstartoffset), (ev.drugstopoffset - ev.t0) / 60, ev.h)
    ev.to_pickle(f); print("HICL codes mapped:", len(hmap), "; rows by HICL:", int(m.by_hicl.sum()), "of", len(m))
    return ev


EV = events()
sid = PR.patientunitstayid.values


def exposure(w=None, started_only=False):
    """Stays with an order started / infusion record / treatment entry in the window (w hours before T0, None = any time
    before T0 in the unit stay); unless started_only, medication orders still active in the window also count."""
    lo = -w if w else -1e9
    e = EV[(EV.h <= 0) & ((EV.h > lo) | ((not started_only) & (EV.hstop > lo)))]
    X = pd.DataFrame(index=sid)
    for c in CLASSES + ["desmopressin"]:
        X[c] = X.index.isin(set(e.loc[e.cls == c, "patientunitstayid"]))
    X["any"] = X[CLASSES].any(axis=1); X["nonloop"] = X[[c for c in CLASSES if c != "loop"]].any(axis=1)
    return X


vp = PR.vp.values == 1
nf = lambda s, g: "%d/%d (%.1f%%)" % (s[g].sum(), g.sum(), 100 * s[g].mean())
if SEC == "inv":
    rows = []
    for w in (6, 12, 24, None):
        for so in (True, False):
            X = exposure(w, so)
            for c in CLASSES + ["desmopressin", "any", "nonloop"]:
                rows.append(dict(window="before T0, any time in unit stay" if w is None else "%d h before T0" % w,
                                 definition="started in window" if so else "started or order active in window", drug_class=c,
                                 VP=nf(X[c].values, vp), NE=nf(X[c].values, ~vp), n_VP=int(X[c].values[vp].sum()), n_NE=int(X[c].values[~vp].sum())))
    inv = pd.DataFrame(rows); inv.to_csv(os.path.join(OUT, "A1_diuretic_inventory.csv"), index=False)
    pd.set_option("display.width", 220)
    print(inv[(inv.window == "24 h before T0")].drop(columns=["n_VP", "n_NE"]).to_string(index=False))
    print(inv[inv.drug_class.isin(["any", "loop"])].drop(columns=["n_VP", "n_NE"]).to_string(index=False))
    print("covariate diur_pre24:", nf(PR.diur_pre24.values == 1, vp), nf(PR.diur_pre24.values == 1, ~vp))
    e = EV[(EV.cls == "loop") & (EV.h > -24) & (EV.h <= 0)]
    print(e.groupby(["src"]).patientunitstayid.nunique().to_string())
    m = e[e.src == "medication order"].copy()
    mg = pd.to_numeric(m.dosage.astype(str).str.extract(r"^\s*([\d\.]+)\s*mg\b", flags=2)[0], errors="coerce")
    nmz = m.drugname.astype(str).str.lower()
    m["feq"] = mg * np.where(nmz.str.contains("bumet|bumex"), 40, np.where(nmz.str.contains("torse|demadex"), 2, 1))
    iv = m.routeadmin.astype(str).str.contains(r"^iv|intrav", case=False)
    d = []
    for g, lab in ((1, "VP"), (0, "NE")):
        x = m[m.vp == g]; ps = x.dropna(subset=["feq"]).groupby("patientunitstayid").feq.sum()
        d.append(dict(group=lab, stays_with_loop_order_24h=x.patientunitstayid.nunique(), orders=len(x), orders_dose_in_mg=int(x.feq.notna().sum()),
                      orders_named=int((~x.by_hicl.astype(bool)).sum()), orders_iv=int(iv[x.index].sum()),
                      per_order_feq_median=x.feq.median(), per_order_q1=x.feq.quantile(.25), per_order_q3=x.feq.quantile(.75),
                      stays_with_dose=len(ps), sum_ordered_feq_median=ps.median(), sum_q1=ps.quantile(.25), sum_q3=ps.quantile(.75)))
    d = pd.DataFrame(d); d.to_csv(os.path.join(OUT, "A1_loop_order_dose_24h.csv"), index=False); print(d.T.to_string())
    sys.exit()

XC = ["vp"] + es.COV


def ror(d, cat):
    Q = d.assign(cat=cat).dropna(subset=XC)
    xs = [c for c in XC if Q[c].nunique() > 1]
    r = sm.MNLogit(Q.cat, sm.add_constant(Q[xs].astype(float))).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": Q.hospitalid})
    V = r.cov_params(); b1, b2 = r.params.loc["vp", 0], r.params.loc["vp", 1]
    v1, v2, c = V.loc[("1", "vp"), ("1", "vp")], V.loc[("2", "vp"), ("2", "vp")], V.loc[("1", "vp"), ("2", "vp")]
    dd, se = b1 - b2, np.sqrt(v1 + v2 - 2 * c)
    return np.exp(dd), np.exp(dd - 1.96 * se), np.exp(dd + 1.96 * se), se


RES = []


def add(section, label, d, do_ror=True):
    for y in OUTCOMES:
        try:
            r = es.fit_or(d, y, "vp", es.COV, label=label)
            g = d.vp == 1
            RES.append(dict(section=section, analysis=label, outcome=y, n_VP=int(g.sum()), n_NE=int((~g).sum()), ev_VP=int(d.loc[g, y].sum()),
                            ev_NE=int(d.loc[~g, y].sum()), pct_VP=round(100 * d.loc[g, y].mean(), 1), pct_NE=round(100 * d.loc[~g, y].mean(), 1),
                            aOR=r["OR"], lo=r["lo"], hi=r["hi"], p=r["p"], logse=(np.log(r["hi"]) - np.log(r["lo"])) / 3.92,
                            n_hospitals=r["n_hospitals"], method=r["method"]))
        except Exception as ex:
            RES.append(dict(section=section, analysis=label, outcome=y, method="not estimable: %s" % type(ex).__name__))
    if do_ror:
        try:
            cat = np.select([d.poly8 == 1, d.poly_8_24 == 1], [1, 2], 0)
            o, lo, hi, se = ror(d, cat)
            RES.append(dict(section=section, analysis=label, outcome="ROR 0-8 vs >8-24", n_VP=int((d.vp == 1).sum()), n_NE=int((d.vp == 0).sum()),
                            aOR=o, lo=lo, hi=hi, logse=se))
        except Exception as ex:
            print("ROR failed", label, type(ex).__name__)
    print(label, "done", flush=True)


if SEC == "A2a":
    add("check", "primary analysis (reproduction)", PR)
    for w in (6, 12, 24):
        add("A2", "excluded: any diuretic class started %d h before T0" % w, PR[~exposure(w, True)["any"].values])
elif SEC == "A2b":
    for w in (6, 12, 24, None):
        wl = "any time before T0 in the unit stay" if w is None else "%d h before T0" % w
        add("A2", "excluded: any diuretic class started or order active, " + wl, PR[~exposure(w, False)["any"].values])
elif SEC == "A3":
    ev, osm = E.load("ev"), E.load("osm")
    co = pd.concat([ev[["patientunitstayid", "h"]], osm[["patientunitstayid", "h"]]]).merge(PR[["patientunitstayid", "uo_onset_h"]], on="patientunitstayid")
    bad = set(co.loc[(co.h <= co.uo_onset_h) & (co.h >= co.uo_onset_h - 6), "patientunitstayid"])
    PRh = PR.copy()
    for y in OUTCOMES:
        PRh[y] = np.where(PRh.patientunitstayid.isin(bad), 0, PRh[y])
    add("A3", "polyuria not preceded (6 h) by loop diuretic/mannitol/hypertonic saline [submitted robustness h, here with MICE]", PRh)
    add("A3", "diuretic-free: no diuretic class started or active 24 h before T0 AND polyuria not preceded by agent", PRh[~exposure(24, False)["any"].values])
    add("A3", "diuretic-free: no diuretic class started or active 12 h before T0 AND polyuria not preceded by agent", PRh[~exposure(12, False)["any"].values])
elif SEC == "C1":
    rs = PR.restart_h.fillna(np.inf)
    for h in (2, 6, 12, 24):
        add("C1", "no vasopressor restart within %d h after T0" % h, PR[rs > h])
    rt = pd.DataFrame([dict(hours=h, VP="%d/%d" % ((PR.restart_h[vp] <= h).sum(), vp.sum()), NE="%d/%d" % ((PR.restart_h[~vp] <= h).sum(), (~vp).sum())) for h in (1, 2, 6, 8, 12, 24)])
    rt.to_csv(os.path.join(OUT, "C1_restart_by_hours.csv"), index=False); print(rt.to_string(index=False))
res = pd.DataFrame(RES)
res["aOR_fmt"] = res.apply(lambda r: "%.2f (%.2f-%.2f)" % (r.aOR, r.lo, r.hi) if pd.notna(r.get("aOR")) else r.get("method"), axis=1)
res.to_csv(os.path.join(OUT, "A_C1_models_%s.csv" % SEC), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 100)
print(res[["analysis", "outcome", "n_VP", "n_NE", "ev_VP", "ev_NE", "aOR_fmt"]].to_string(index=False))
