# Analyses added during peer review (revision R1)

Post hoc analyses added in response to the reviewers of the manuscript (Journal of Critical Care,
JCRC-D-26-03901). They import the cohort construction, covariates, multiple imputation and models
of the submitted pipeline (`mimic/mimic_common.py`, `mimic/mimic_models.py`, `eicu/eicu_cohort.py`,
`eicu/eicu_stats.py`) without changing them. **No patient-level data are included.**

| Script | Content | Manuscript item (R1) |
|---|---|---|
| `rev_lib.py`, `stage.py` | MIMIC-IV: staged, cached loading of the extracts (one file per table) | – |
| `rev_mimic_A.py` | Diuretic exposure before T0 (classes, intravenous loop diuretic dose), exclusion of exposed stays (6, 12, 24 hr; ICU admission to T0), dose strata, stays without vasopressor reinitiation (2, 6, 12, 24 hr) | Supplementary Tables S3, S4 |
| `rev_mimic_B.py` | Vasopressor reinitiation by first agent; urine output around reinitiation | Supplementary Table S12 |
| `rev_mimic_C.py` | Fluid intake after T0, stays excluded for urine charting, mean arterial pressure, end of ventilation | Supplementary Tables S11, S13 |
| `rev_eicu_lib.py`, `estage.py` | eICU-CRD: staged loading | – |
| `rev_eicu_A.py` | eICU-CRD counterpart of `rev_mimic_A.py` (sections `inv`, `A2a`, `A2b`, `A3`, `C1`) | Supplementary Tables S3, S4 |
| `rev_eicu_BC.py` | eICU-CRD counterpart of `rev_mimic_B.py` and `rev_mimic_C.py` | Supplementary Tables S11–S13 |
| `rev_pooled.py` | Inverse-variance fixed-effect pooling with Cochran Q and I² | Supplementary Table S4 |
| `rev_qc.py`, `rev_qc_eicu.py` | Consistency checks (definitions of diuretic exposure; denominators of the urine-charting step of Figure 1b) | Supplementary Table S13 |

## Paths

Set by environment variables; the defaults are relative to the repository root.

| Variable | Meaning |
|---|---|
| `MIMIC_DIR`, `EICU_DIR` | PhysioNet files of MIMIC-IV v3.1 and eICU-CRD v2.0 |
| `REV_MIMIC_EXTRACTS` | csv extracts written by `mimic/01_extract.sh` |
| `REV_WORK_MIMIC`, `REV_WORK_EICU` | row-level intermediates (keep outside version control) |
| `REV_OUT` | aggregate output tables |
| `REV_REPO` | repository root, if the scripts are run from another location |

## Notes and limitations

* The scripts were written for a shell with 3 GB of memory and a 3-minute limit per command, which is why
  loading is staged and cached.
* `rev_lib.stage_ie` and `rev_lib.stage_rx` read pre-filtered csv subsets of the MIMIC-IV tables
  (`ie.csv`: `icu/inputevents` rows of the stays that received a vasopressor; `rx_sub.csv` and `emar_sub.csv`:
  `hosp/prescriptions` and `hosp/emar` rows whose drug name matches a diuretic class or desmopressin).
  These subsets were produced with one-off shell filters (`awk`, `grep`) that are not included here.
* In this published copy, the hard-coded local paths of the authors' environment were replaced by the
  environment variables above. The published copy was checked for syntax only; the reported results were
  produced with the original paths.
* Software: Python 3.11.18 with the package versions of `requirements.txt`. The primary estimates of the
  submitted analysis were reproduced in this environment before the added analyses were run.
* The plotting code of the manuscript is not included, as in the first public version.
