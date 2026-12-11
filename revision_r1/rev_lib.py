"""rev_lib.py - JCC revision (JCRC-D-26-03901): staged, cached loading of the MIMIC-IV extracts.

The v20 pipeline (11_code/vp-liberation-polyuria) is imported unchanged; this module only
replaces load_all() by a staged version that writes one pickle per table, because the shell
used for the revision allows 3 GB of memory and 3 minutes per command. Definitions, cohort
construction (mimic_common.build) and models (mimic_models) are those of the submitted analysis.
Row-level files are written below WORK (local disk); aggregate tables below OUT.
"""
import os, sys, time, subprocess
import numpy as np
import pandas as pd

# Paths: set the environment variables below (see revision_r1/README.md). Defaults are relative to the repository.
REPO = os.environ.get("REV_REPO") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root (submitted pipeline)
RAW = os.environ.get("MIMIC_DIR") or os.path.join(REPO, "data", "mimiciv", "3.1")                 # PhysioNet MIMIC-IV v3.1 files
EXTRACTS = os.environ.get("REV_MIMIC_EXTRACTS") or os.path.join(REPO, "work", "mimic")              # csv extracts of mimic/01_extract.sh
WORK = os.environ.get("REV_WORK_MIMIC") or os.path.join(REPO, "work", "revision_r1", "mimic")       # row-level intermediates (not under version control)
OUT = os.environ.get("REV_OUT") or os.path.join(REPO, "out", "revision_r1")                         # aggregate tables
os.environ.setdefault("MIMIC_DIR", RAW)
os.environ.setdefault("WORK_DIR", os.path.dirname(WORK))
os.environ.setdefault("OUT_DIR", OUT)
sys.path.insert(0, os.path.join(REPO, "mimic"))
sys.path.insert(0, REPO)
import mimic_common as mc   # noqa: E402
import mimic_models as mm   # noqa: E402

mc.DATA = EXTRACTS
D_ = EXTRACTS


def P(name):
    return os.path.join(WORK, name + ".pkl")


def save(x, name):
    pd.to_pickle(x, P(name))


def load(name):
    return pd.read_pickle(P(name))


def chunks(fn, names, keep, key, chunksize=2_000_000):
    out = []
    for ch in pd.read_csv(os.path.join(D_, fn), header=None, names=names, chunksize=chunksize):
        ch = ch.dropna(subset=[key])
        out.append(ch[ch[key].astype("int64").isin(keep)])
    return pd.concat(out)


def stage_v():
    v = pd.read_csv(os.path.join(D_, "vaso2.csv"), header=None,
                    names=["subject_id", "stay_id", "starttime", "endtime", "itemid", "amount", "rate", "rateuom", "weight"])
    v = v[v.stay_id.notna()].copy()
    v["stay_id"] = v.stay_id.astype("int64")
    for c in ("starttime", "endtime"):
        v[c] = pd.to_datetime(v[c], errors="coerce")
    v = v.dropna(subset=["starttime", "endtime"]).sort_values(["stay_id", "itemid", "starttime"]).reset_index(drop=True)
    save(v, "v")
    stays = set(v.stay_id)
    icu = pd.read_csv(os.path.join(D_, "icustays.csv"), parse_dates=["intime", "outtime"])
    save(icu, "icu")
    save(pd.read_csv(os.path.join(D_, "patients.csv")), "pt")
    save(pd.read_csv(os.path.join(D_, "admissions.csv"), parse_dates=["admittime", "dischtime", "deathtime"]), "ad")
    hadm = set(icu[icu.stay_id.isin(stays)].hadm_id)
    save(stays, "stays"); save(hadm, "hadm")
    dv = pd.read_csv(os.path.join(D_, "diuretic_iv.csv"), header=None, names=["stay_id", "starttime", "itemid", "amt"])
    dv = dv[dv.stay_id.isin(stays)]
    dv["starttime"] = pd.to_datetime(dv.starttime, errors="coerce")
    save(dv, "dv")
    rr = pd.read_csv(os.path.join(D_, "rrt.csv"), header=None, names=["stay_id", "s", "e", "itemid"])
    for c in ("s", "e"):
        rr[c] = pd.to_datetime(rr[c], errors="coerce")
    save(rr, "rrt")
    print("v", len(v), "stays", len(stays), "hadm", len(hadm), "dv", len(dv), "rrt", len(rr))


def stage_u():
    stays = load("stays")
    u = chunks("urine.csv", ["stay_id", "charttime", "itemid", "value"], stays, "stay_id")
    u["charttime"] = pd.to_datetime(u.charttime, errors="coerce")
    u = u.dropna(subset=["charttime"])
    save(u, "u"); print("u", len(u))


def stage_labs(fn, name):
    hadm = load("hadm")
    x = chunks(fn, ["subject_id", "hadm_id", "itemid", "charttime", "v"], hadm, "hadm_id")
    x["hadm_id"] = x.hadm_id.astype("int64")
    x["charttime"] = pd.to_datetime(x.charttime, errors="coerce")
    x = x.dropna(subset=["charttime", "v"])
    save(x, name); print(name, len(x))


def stage_mp():
    stays = load("stays")
    mp = chunks("map.csv", ["stay_id", "charttime", "itemid", "v"], stays, "stay_id")
    mp["charttime"] = pd.to_datetime(mp.charttime, errors="coerce")
    save(mp.dropna(subset=["charttime"]), "mp"); print("mp", len(mp))


def load_all():
    data = {k: load(k) for k in ("v", "u", "icu", "pt", "ad", "lb", "lx", "mp", "dv", "rrt", "ie", "proc", "rx", "rxvp", "flag")}
    return data


def _read_parquet(f, *a, **k):          # the v20 code reads parquet caches; here they are pickles in WORK
    return pd.read_pickle(P(os.path.basename(f).replace(".parquet", "")))


pd.read_parquet = _read_parquet


def stage_ie(src=os.path.join(WORK, "ie.csv")):
    cat = ["amountuom", "rateuom", "ordercategorydescription", "statusdescription", "ordercategoryname"]
    out = []
    for ch in pd.read_csv(src, chunksize=1_500_000, dtype={c: "category" for c in cat}):
        for c in ("starttime", "endtime"):
            ch[c] = pd.to_datetime(ch[c])
        out.append(ch)
    cats = {c: sorted(set().union(*[set(o[c].cat.categories) for o in out])) for c in cat}
    for o in out:
        for c in cat:
            o[c] = o[c].cat.set_categories(cats[c])
    d = pd.concat(out, ignore_index=True)
    save(d, "ie_pressorstays"); save(d, "ie")
    print("ie", len(d), d.memory_usage(deep=True).sum() / 1e6, "MB")


def stage_small():
    p = pd.read_csv(os.path.join(RAW, "icu", "procedureevents.csv.gz"),
                    usecols=["subject_id", "stay_id", "starttime", "endtime", "itemid", "value", "statusdescription"])
    p = p[p.itemid.isin([225792, 225794, 225802, 225803, 225805, 225809, 225436, 225441, 224270])]
    for c in ("starttime", "endtime"):
        p[c] = pd.to_datetime(p[c])
    save(p, "proc_vent_rrt"); save(p, "proc")
    for t in ("diagnoses_icd", "procedures_icd", "d_icd_diagnoses", "d_icd_procedures", "drgcodes", "admissions"):
        save(pd.read_csv(os.path.join(RAW, "hosp", t + ".csv.gz")), t)
        print(t, flush=True)
    save(mc.dx_flags(load("hadm")), "flag")
    print("flag", load("flag").shape)


DIUR_CLASS = [("loop", r"furosemide|lasix|bumetanide|bumex|torsemide|demadex|ethacryn"),
              ("thiazide", r"chlorothiazide|diuril|metolazone|zaroxolyn|chlorthalidone|indapamide"),
              ("acetazolamide", r"acetazolamide|diamox"),
              ("k_sparing", r"spironolactone|aldactone|eplerenone|amiloride|triamterene"),
              ("v2_antagonist", r"tolvaptan|samsca|conivaptan|vaprisol"),
              ("sglt2", r"gliflozin|jardiance|farxiga|invokana"),
              ("mannitol", r"mannitol|osmitrol"),
              ("desmopressin", r"desmopressin|ddavp")]


def drug_class(s):
    s = s.fillna("").str.lower()
    out = pd.Series(pd.NA, index=s.index, dtype="object")
    for k, pat in DIUR_CLASS:
        out[out.isna() & s.str.contains(pat, regex=True)] = k
    return out


def stage_rx(src=os.path.join(WORK, "rx_sub.csv"), esrc=os.path.join(WORK, "emar_sub.csv")):
    hadm = load("hadm")
    rx = pd.read_csv(src, low_memory=False)
    low = rx.drug.fillna("").str.lower()
    cols = ["subject_id", "hadm_id", "starttime", "stoptime", "drug_type", "drug", "prod_strength", "dose_val_rx",
            "dose_unit_rx", "doses_per_24_hrs", "route"]
    a = rx[rx.hadm_id.isin(hadm) & low.str.contains(mc.STEROID_RX + "|desmopressin|ddavp", regex=True)][cols].copy()
    for c in ("starttime", "stoptime"):
        a[c] = pd.to_datetime(a[c], errors="coerce")
    save(a, "rx_steroid_ddavp"); save(a, "rx")
    b = rx[low.str.contains(r"vasopressin|pitressin", regex=True)][["subject_id", "hadm_id", "starttime", "drug", "route"]]
    save(b, "rx_vasopressin"); save(b, "rxvp")
    d = rx[rx.hadm_id.isin(hadm)].copy()
    d["cls"] = drug_class(d.drug)
    d = d[d.cls.notna()][cols + ["cls"]]
    for c in ("starttime", "stoptime"):
        d[c] = pd.to_datetime(d[c], errors="coerce")
    save(d, "rx_diur")
    e = pd.read_csv(esrc, low_memory=False)
    e = e[e.hadm_id.isin(hadm)].copy()
    e["cls"] = drug_class(e.medication)
    e = e[e.cls.notna()]
    e["charttime"] = pd.to_datetime(e.charttime, errors="coerce")
    save(e, "emar_diur")
    print("rx", len(a), "rxvp", len(b), "rx_diur", len(d), "emar_diur", len(e))
    print(d.cls.value_counts().to_string()); print(e.cls.value_counts().to_string())
    print(e.event_txt.value_counts().head(12).to_string())


def stage_build():
    t = time.time()
    data = load_all()
    print("loaded %.0fs" % (time.time() - t), flush=True)
    D, coint, Dd = mc.build(data)
    save(D, "D"); save(coint, "coint"); save(Dd, "Dd")
    hr = mc.hourly_bins(data["u"], D[["stay_id", "t0", "weight"]])
    save(hr, "hr")
    PP = mc.populations(D)
    Pm = D[PP["primary"]]
    print("build %.0fs" % (time.time() - t), "D", D.shape, "primary", Pm.grp.value_counts().to_dict(), flush=True)
    for y in ("poly24", "poly8", "poly_8_24", "restart24"):
        print(y, Pm.groupby("grp")[y].agg(["sum", "count"]).to_dict("index"))


def stage_impute():
    t = time.time()
    D = load("D")
    IMPS = mm.impute(D)
    save(IMPS, "IMPS")
    print("impute %.0fs" % (time.time() - t), flush=True)
    Pm = D[mc.populations(D)["primary"]]
    for y in mm.YS:
        print(y, mm.fmt(mm.or_mi(Pm, IMPS, y)["vp"]), flush=True)
    print("models %.0fs" % (time.time() - t))
