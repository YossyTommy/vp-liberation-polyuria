"""rev_mimic_B.py - JCC revision, MIMIC-IV. Reviewer 1, comment 2: polyuria around vasopressor restart,
by the agent restarted first (vasopressin alone vs norepinephrine alone vs other). Descriptive only.
Restart = first vasopressor episode starting after T0 (episodes joined at gaps <= 1 h, as in the submitted analysis);
agents of the restart = vasopressor episodes starting within 1 h of it. Urine output: hourly bins relative to T0, mL/kg/h.
"""
import os, warnings
import numpy as np, pandas as pd
import rev_lib as R
from rev_lib import mc
warnings.filterwarnings("ignore")
OUT = os.path.join(R.OUT, "mimic"); os.makedirs(OUT, exist_ok=True)
D = R.load("D"); v = R.load("v"); hr = R.load("hr")
Pm = D[mc.populations(D)["primary"]].copy()
ep = mc.episodes(v, 1.0)
ep = ep[ep.itemid.isin(mc.VASOP)].merge(Pm[["stay_id", "t0"]], on="stay_id")
ep["h"] = mc.hrs(ep.start, ep.t0); ep["he"] = mc.hrs(ep.end, ep.t0)
ep = ep[ep.h > 0]
first = ep.groupby("stay_id").h.min()
assert np.allclose(first.reindex(Pm.stay_id).values, Pm.restart_t.values, equal_nan=True)
ep["first"] = ep.stay_id.map(first)
a1 = ep[ep.h <= ep["first"] + 1].groupby("stay_id").itemid.agg(lambda s: frozenset(s))
a6 = ep[ep.h <= ep["first"] + 6].groupby("stay_id").itemid.agg(lambda s: frozenset(s))
dur = ep[(ep.h == ep["first"])].groupby("stay_id").apply(lambda g: (g.he - g.h).max())


def cls(s):
    if s == frozenset([mc.VP]): return "VP alone"
    if s == frozenset([mc.NE]): return "NE alone"
    if mc.VP in s: return "VP + other vasopressor"
    if mc.NE in s: return "NE + other (no VP)"
    return "other vasopressor only"


Pm["agent"] = Pm.stay_id.map(a1).map(lambda s: cls(s) if isinstance(s, frozenset) else np.nan)
Pm["alone6"] = Pm.stay_id.map(a6) == Pm.stay_id.map(a1)
Pm["rdur"] = Pm.stay_id.map(dur)
rates = {sid: dict(zip(g.h.astype(int), g.rate)) for sid, g in hr[hr.stay_id.isin(set(Pm.stay_id))].groupby("stay_id")}


def windows(sid, t):
    """Mean urine output before (4 bins, not before T0) and after (bins +1..+6) the hour containing t."""
    rr = rates.get(sid, {}); b = int(np.floor(t))
    pre = [rr[h] for h in range(max(0, b - 4), b) if h in rr]
    post = [rr[h] for h in range(b + 1, b + 7) if h in rr]
    last = [rr[h] for h in (b - 1, b - 2) if h in rr and h >= 0]
    res = None; run = 0
    for h in range(b + 1, b + 7):
        if h in rr and rr[h] <= 3:
            run += 1
            if run == 2: res = h + 1 - b; break
        else: run = 0
    return dict(n_pre=len(pre), n_post=len(post), pre=np.mean(pre) if pre else np.nan, post=np.mean(post) if post else np.nan,
                pre_gt3=np.mean([x > 3 for x in pre]) if pre else np.nan, post_gt3=np.mean([x > 3 for x in post]) if post else np.nan,
                last_gt3=bool(last and last[0] > 3), resolved6=res is not None, res_h=res)


Rz = Pm[Pm.restart_t <= 24].copy()
W = pd.DataFrame([windows(s, t) for s, t in zip(Rz.stay_id, Rz.restart_t)], index=Rz.index)
Rz = pd.concat([Rz, W], axis=1)
Rz["poly_before"] = Rz.onset <= Rz.restart_t
Rz["ongoing"] = Rz.poly_before & Rz.last_gt3
Rz["poly_after24"] = (Rz.onset > Rz.restart_t) & (Rz.onset <= 24)
Rz["evaluable"] = (Rz.n_pre >= 2) & (Rz.n_post >= 3)
# ---- B1 counts ---------------------------------------------------------------------------
rows = []
for g in ("VP", "NE"):
    P_ = Pm[Pm.grp == g]
    rows.append(dict(group=g, first_restart_agent="(all stays)", n=len(P_), polyuria24=int(P_.poly24.sum()), restart24=int((P_.restart_t <= 24).sum())))
    for a, s in Rz[Rz.grp == g].groupby("agent"):
        rows.append(dict(group=g, first_restart_agent=a, n=len(s), restart_h_median=round(s.restart_t.median(), 1),
                         same_agents_6h=int(s.alone6.sum()), polyuria24=int(s.poly24.sum()),
                         onset_before_restart=int(s.poly_before.sum()), ongoing_at_restart=int(s.ongoing.sum()),
                         ongoing_and_evaluable=int((s.ongoing & s.evaluable).sum()),
                         onset_after_restart_24h=int(s.poly_after24.sum()), evaluable_windows=int(s.evaluable.sum())))
b1 = pd.DataFrame(rows); b1.to_csv(os.path.join(OUT, "B1_restart_agent_counts.csv"), index=False)
pd.set_option("display.width", 250); print(b1.to_string(index=False))


# ---- B2 urine output before/after restart --------------------------------------------------
def summ(s, lab):
    d = s.post - s.pre
    q = lambda x, p: round(float(x.quantile(p)), 2) if len(x) else np.nan
    return dict(subset=lab, n=len(s), pre_median=q(s.pre, .5), pre_q1=q(s.pre, .25), pre_q3=q(s.pre, .75),
                post_median=q(s.post, .5), post_q1=q(s.post, .25), post_q3=q(s.post, .75),
                change_median=q(d, .5), change_q1=q(d, .25), change_q3=q(d, .75),
                pct_hours_gt3_pre=round(100 * s.pre_gt3.mean(), 1) if len(s) else np.nan,
                pct_hours_gt3_post=round(100 * s.post_gt3.mean(), 1) if len(s) else np.nan,
                resolved_6h=int(s.resolved6.sum()), post_mean_le3=int((s.post <= 3).sum()))


rows = []
E = Rz[Rz.evaluable]
for g in ("VP", "NE"):
    for a in ("VP alone", "NE alone", "VP + other vasopressor", "NE + other (no VP)", "other vasopressor only"):
        s = E[(E.grp == g) & (E.agent == a)]
        if len(s) == 0: continue
        rows.append(dict(group=g, agent=a, **summ(s, "all restarts with evaluable windows")))
        rows.append(dict(group=g, agent=a, **summ(s[s.ongoing], "polyuria ongoing at restart")))
        rows.append(dict(group=g, agent=a, **summ(s[~s.poly_before], "no polyuria before restart")))
# reference: polyuria without restart within 24 h, landmark = onset + median delay (onset -> restart) of the ongoing cases
og = Rz[Rz.ongoing & Rz.evaluable]
delay = float((og.restart_t - og.onset).median()) if len(og) else np.nan
N = Pm[(Pm.poly24 == 1) & ~(Pm.restart_t <= 24)].copy()
if len(og):
    N["lm"] = N.onset + delay
    Wn = pd.DataFrame([windows(s, t) for s, t in zip(N.stay_id, N.lm)], index=N.index)
    N = pd.concat([N, Wn], axis=1); N = N[(N.n_pre >= 2) & (N.n_post >= 3)]
    for g in ("VP", "NE"):
        s = N[N.grp == g]
        rows.append(dict(group=g, agent="no restart within 24 h (landmark = onset + %.1f h)" % delay, **summ(s, "polyuria, all")))
        rows.append(dict(group=g, agent="no restart within 24 h (landmark = onset + %.1f h)" % delay, **summ(s[s.last_gt3], "polyuria ongoing at landmark")))
b2 = pd.DataFrame(rows); b2.to_csv(os.path.join(OUT, "B2_urine_around_restart.csv"), index=False)
print(b2.to_string(index=False))
print("delay onset->restart among ongoing:", og.assign(d=og.restart_t - og.onset).groupby(["grp", "agent"]).d.describe().round(1).to_string())
Rz[["stay_id", "grp", "agent", "restart_t", "onset", "ongoing", "evaluable", "pre", "post", "rdur"]].to_pickle(R.P("B_restart_rows"))
x = Rz[(Rz.grp == "VP") & Rz.ongoing & Rz.evaluable][["agent", "restart_t", "onset", "pre", "post", "resolved6", "res_h", "rdur", "alone6"]].round(2)
print(x.sort_values(["agent", "restart_t"]).to_string(index=False))
