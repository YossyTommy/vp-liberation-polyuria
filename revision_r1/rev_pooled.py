"""rev_pooled.py - JCC revision: inverse-variance fixed-effect pooling of the database-specific estimates
(as pooled/01_pooled_estimates.py of the submitted analysis), with Cochran Q and I2."""
import os, glob
import numpy as np, pandas as pd
from scipy.stats import norm, chi2
OUT = os.environ.get("REV_OUT") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "revision_r1")
m = pd.read_csv(os.path.join(OUT, "mimic", "A_C1_models.csv"))
e = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(OUT, "eicu", "A_C1_models_*.csv")))], ignore_index=True)
e["outcome"] = e.outcome.replace({"polyuria_24h": "poly24"})
PAIRS = [("primary analysis (reproduction)", "primary analysis (reproduction)", "Primary analysis"),
         *[("excluded: any diuretic class, administered or ordered, %d h before T0" % w, "excluded: any diuretic class started or order active, %d h before T0" % w,
            "No diuretic (any class; administered, ordered or active order) in the %d h before T0" % w) for w in (6, 12, 24)],
         ("excluded: any diuretic class, administered or ordered, ICU admission to T0", "excluded: any diuretic class started or order active, any time before T0 in the unit stay",
          "No diuretic (any class) from ICU admission to T0"),
         ("polyuria not preceded (6 h) by loop diuretic/mannitol/hypertonic saline [submitted sensitivity h]",
          "polyuria not preceded (6 h) by loop diuretic/mannitol/hypertonic saline [submitted robustness h, here with MICE]",
          "Polyuria not preceded within 6 h by loop diuretic, mannitol or hypertonic saline"),
         *[("diuretic-free: no diuretic class administered or ordered %d h before T0 AND polyuria not preceded by agent" % w,
            "diuretic-free: no diuretic class started or active %d h before T0 AND polyuria not preceded by agent" % w,
            "Diuretic-free: no diuretic in the %d h before T0 and polyuria not preceded by an agent" % w) for w in (24, 12)],
         *[("no vasopressor restart within %d h after T0" % h,) * 2 + ("No vasopressor restart within %d h after T0" % h,) for h in (2, 6, 12, 24)]]
f = lambda o, l, h: "%.2f (%.2f-%.2f)" % (o, l, h)
rows = []
for ml, el, lab in PAIRS:
    for y in ("poly24", "poly8", "poly_8_24", "ROR 0-8 vs >8-24"):
        a, b = m[(m.analysis == ml) & (m.outcome == y)], e[(e.analysis == el) & (e.outcome == y)]
        if len(a) != 1 or len(b) != 1: print("missing", lab, y, len(a), len(b)); continue
        a, b = a.iloc[0], b.iloc[0]
        est, se = np.log([a.aOR, b.aOR]), np.array([a.logse, b.logse]); w = 1 / se ** 2
        p = (w * est).sum() / w.sum(); ps = np.sqrt(1 / w.sum()); Q = (w * (est - p) ** 2).sum()
        rows.append(dict(analysis=lab, outcome=y, mimic_n="%d/%d" % (a.n_VP, a.n_NE), eicu_n="%d/%d" % (b.n_VP, b.n_NE),
                         mimic=f(a.aOR, a.lo, a.hi), eicu=f(b.aOR, b.lo, b.hi), pooled=f(np.exp(p), np.exp(p - 1.96 * ps), np.exp(p + 1.96 * ps)),
                         pooled_est=np.exp(p), pooled_lo=np.exp(p - 1.96 * ps), pooled_hi=np.exp(p + 1.96 * ps), p=2 * norm.sf(abs(p / ps)),
                         I2=max(0, (Q - 1) / Q) * 100 if Q > 0 else 0, p_het=chi2.sf(Q, 1)))
r = pd.DataFrame(rows); r.to_csv(os.path.join(OUT, "pooled_revision.csv"), index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 90)
print(r[["analysis", "outcome", "mimic_n", "eicu_n", "mimic", "eicu", "pooled", "I2"]].round(0).to_string(index=False))
