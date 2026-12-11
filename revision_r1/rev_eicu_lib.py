"""rev_eicu_lib.py - JCC revision: staged, cached use of the v20 eICU-CRD code (imported unchanged).
The filtered raw tables (ex) are written to the shell's local disk for speed; cohort tables are pickles in WORK."""
import os, sys, time
import numpy as np, pandas as pd
# REV_REPO / REV_WORK_EICU / REV_OUT / REV_EX override the locations (used when the scripts run directly on the Mac)
REPO = os.environ.get("REV_REPO") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
WORK = os.environ.get("REV_WORK_EICU") or os.path.join(REPO, "work", "revision_r1", "eicu")
OUT = os.environ.get("REV_OUT") or os.path.join(REPO, "out", "revision_r1")
EX = os.environ.get("REV_EX") or os.path.join(WORK, "extracts"); os.makedirs(EX, exist_ok=True)
os.environ.setdefault("EICU_DIR", os.path.join(REPO, "data", "eicu-crd", "2.0"))
os.environ.setdefault("WORK_DIR", os.path.dirname(WORK)); os.environ.setdefault("OUT_DIR", OUT)
sys.path.insert(0, os.path.join(REPO, "eicu")); sys.path.insert(0, REPO)
import eicu_common as ec   # noqa: E402
ec.ex_dir = lambda: EX
import eicu_extract as ex  # noqa: E402
ex.ex_dir = ec.ex_dir


def P(n): return os.path.join(WORK, n + ".pkl")
def save(x, n): pd.to_pickle(x, P(n))
def load(n): return pd.read_pickle(P(n))


def stage_ids():
    inf, dn = ex.load_infusions()
    ids = sorted(set(inf.loc[inf.c_vp | inf.c_ne, "patientunitstayid"]))
    pd.Series(ids).to_csv(os.path.join(EX, "ids.txt"), index=False, header=False)
    save(inf, "inf"); save(ids, "ids")
    print("infusionDrug rows", len(inf), "stays VP or NE", len(ids))

from types import SimpleNamespace
import eicu_cohort as eco   # noqa: E402
import eicu_stats as es     # noqa: E402
eco.ex_dir = ec.ex_dir
SRC_KEYS = ["pt", "apr", "apv", "dx", "adx", "trt", "rc", "ph", "med"]


def stage_src():
    ids = load("ids"); idset = set(ids)
    save(pd.read_csv(ex.raw("patient.csv.gz"), low_memory=False), "pt")
    save(pd.read_csv(ex.raw("apachePatientResult.csv.gz"), low_memory=False), "apr")
    save(pd.read_csv(ex.raw("apachePredVar.csv.gz"), low_memory=False), "apv")
    for n, k in (("diagnosis", "dx"), ("admissionDx", "adx"), ("treatment", "trt"), ("respiratoryCare", "rc"), ("pastHistory", "ph")):
        save(ex.read_filtered(n, idset), k); print(k, flush=True)
    med = pd.read_csv(os.path.join(EX, "x_medication.csv"), low_memory=False)
    med["drugname"] = med.drugname.astype(str)
    save(med, "med"); print("med", len(med))


def get_src():
    inf = load("inf")
    d = {k: load(k) for k in SRC_KEYS}
    return SimpleNamespace(inf=inf, dn=inf.drugname.astype(str), ids=load("ids"), **d)


def stage_cohort():
    t = time.time()
    src = get_src(); print("src %.0fs" % (time.time() - t), flush=True)
    C, aux = eco.build_primary_cohort(src, print)
    save(C, "C"); save(aux.ev, "ev"); save(aux.osm, "osm"); save(aux.flow, "flow")
    PR = C[C.primary == 1]
    print("cohort %.0fs" % (time.time() - t), C.shape, PR.grp.value_counts().to_dict(), flush=True)
    for y in ("polyuria_24h", "poly8", "poly_8_24"):
        if y in PR: print(y, PR.groupby("grp")[y].agg(["sum", "count"]).to_dict("index"))


def _tick(t, lab):
    print(lab, "%.0fs" % (time.time() - t), flush=True)


def stage_c1():
    """build_primary_cohort, part 1: episodes, groups, T0, vasopressor status (state pickled)."""
    t = time.time(); src = get_src()
    EP = eco.drug_episodes(src.inf, eco.GAP_MIN, eco.POINT_RECORD_MIN); _tick(t, "episodes")
    neonly, flow = eco.ne_only_stays(src, EP, print); _tick(t, "ne_only")
    C = eco.two_group_index(EP, neonly)
    C = eco.add_patient_columns(C, src.pt)
    pos = eco.positive_records(src.inf, C)
    ignore = pd.DataFrame({c: (C.grp.values == "VP") if c == "vp" else ((C.grp.values == "NE") if c == "ne" else False)
                           for c in eco.PRESS}, index=C.patientunitstayid.values)
    eco.running_at_t0(C, pos, EP, ignore, eco.POINT_RECORD_MIN); _tick(t, "running")
    _, ne_units = eco.pressor_summary(C, pos, EP); _tick(t, "pressor_summary")
    eco.risk_set(C, src.trt)
    save(C, "C_part1"); save(EP, "EP"); save(flow, "flow"); save(pos, "pos"); _tick(t, "saved")


def stage_c2():
    t = time.time(); C = load("C_part1"); inf = load("inf")
    ur, intake = eco.urine_and_intake_records(); _tick(t, "urine records")
    eco.urine_outcomes(C, inf, ur); _tick(t, "urine outcomes")
    save(C, "C_part2"); save(intake, "intake"); save(ur, "ur"); _tick(t, "saved")


def stage_c3():
    t = time.time(); C = load("C_part2"); src = get_src(); intake = load("intake")
    # memory: covariates() uses only two columns of infusionDrug and its drug names (3 GB limit of the shell)
    src.dn = src.inf.drugname.astype(str).astype("category")
    src.inf = src.inf[["patientunitstayid", "infusionoffset"]].copy()
    import gc; gc.collect(); _tick(t, "loaded")
    cov = eco.covariates(C, src, intake); _tick(t, "covariates")
    eco.populations(C)
    C["grp_label"] = C.grp.map({"VP": "VP", "NE": "NE-only"})
    save(C, "C"); save(cov.ev, "ev"); save(cov.osm, "osm"); save(cov.lab, "lab"); save(cov.na, "na")
    PR = C[C.primary == 1]
    print(C.shape, PR.grp.value_counts().to_dict())
    for y in ("polyuria_24h", "poly8", "poly_8_24"):
        if y in PR: print(y, PR.groupby("grp")[y].agg(["sum", "count"]).to_dict("index"))
