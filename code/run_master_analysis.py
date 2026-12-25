#!/usr/bin/env python3
"""
Article 11 (B10) — Master 4-Pillar Statistical Analysis Pipeline

Pillars:
  1. ClinicalTrials.gov v2 Phase III Breast Cancer Audit (N=1,574; ITS 2010–2025, n=919)
     - 12-domain eligibility extraction + programmatic validation vs structured CT.gov metadata
     - Geographic Simpson's Paradox & Implicit-Exclusion Substitution Hypothesis (pre- vs post-2017)
  2. Global & Regional Participation-to-Prevalence Ratio (PPR) & Mortality Ratio (PMR)
     - Anchored to WHO/IARC GLOBOCAN 2024 v1.1 (World, High-Income, N. America, Europe, Asia)
     - CT.gov posted-results categorical age cohorts + continuous-age normal-tail sensitivity
     - FDA Drugs@FDA 21 pivotal Phase III breast cancer trials (N=23,342)
  3. FDA Drugs@FDA Age-Subgroup Efficacy-vs-Severe-Toxicity Divergence Meta-Analysis
     - 100% verbatim page-cited data from 21 downloaded official FDA Review PDFs + OpenFDA USPI 8.5
     - Two-stage within-trial random-effects meta-analysis (REML + HKSJ & DL sensitivity):
       * Efficacy RHR (HR_>=65 / HR_<65) across k=19 trials (N=19,966)
       * Severe Toxicity RR (>=65 vs <65): Grade >=3 AEs, SAEs, Permanent AE Discontinuations
       * Arm x Age Active-vs-Control Difference-in-Differences (RRR)
       * Regulatory reporting & FDA-vs-Sponsor discordance audit
  4. Tri-Cohort Real-World Eligibility Attrition, Competing-Risk Mortality & Relaxation Simulation
     - 17,083 raw registry records -> 15,745 deduplicated unique patients:
       * SCAN-B (Sweden): 7,868 unique (6,660 curated clinical follow-up cohort)
       * METABRIC (UK/Canada): 2,509 unique (1,980 with cause-of-death competing risks)
       * MSK-CHORD 2024 (US): 5,368 unique (anchored strictly at T0=0 sequencing date,
         back-calculated AGE_AT_T0, baseline ECOG & baseline CNS <=0d; anti-immortal-time bias!)
     - Single-criterion FDA/ASCO-Friends relaxation impact & mortality trade-off simulation

All numbers saved deterministically to _WORK/03_results/master_results.json and CSVs for R cross-check.
"""

import gzip
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import proportional_hazard_test

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK/01_raw_data"
RES_DIR = BASE_DIR / "_WORK/03_results"
VER_DIR = BASE_DIR / "_WORK/06_verification"
RES_DIR.mkdir(parents=True, exist_ok=True)
VER_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# STATISTICAL UTILITIES (REML + HKSJ, DerSimonian-Laird, Exact Binomial/Logit)
# =============================================================================
def reml_meta(yi: np.ndarray, vi: np.ndarray) -> dict:
    """Two-stage random-effects meta-analysis via exact REML + HKSJ (with DL sensitivity)."""
    yi = np.asarray(yi, dtype=float)
    vi = np.asarray(vi, dtype=float)
    k = len(yi)
    assert k >= 2, f"Need k>=2 for meta-analysis, got {k}"

    # Fixed-effect estimate & Cochran Q
    w_fe = 1.0 / vi
    mu_fe = np.sum(w_fe * yi) / np.sum(w_fe)
    Q = float(np.sum(w_fe * (yi - mu_fe) ** 2))
    df = k - 1
    p_Q = float(1.0 - stats.chi2.cdf(Q, df))
    I2_fe = max(0.0, (Q - df) / Q * 100.0) if Q > 0 else 0.0

    # DerSimonian-Laird tau^2
    C = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2_dl = max(0.0, (Q - df) / C) if C > 0 else 0.0

    # Exact REML tau^2 via restricted log-likelihood minimization
    def neg_reml_ll(tau2):
        w = 1.0 / (vi + tau2)
        sw = np.sum(w)
        mu = np.sum(w * yi) / sw
        return 0.5 * (np.sum(np.log(vi + tau2)) + np.log(sw) + np.sum(w * (yi - mu) ** 2))

    opt = optimize.minimize_scalar(neg_reml_ll, bounds=(0.0, 10.0), method="bounded", options={"xatol": 1e-12})
    tau2_reml = float(max(0.0, opt.x))
    if neg_reml_ll(0.0) <= neg_reml_ll(tau2_reml):
        tau2_reml = 0.0

    # REML pooled estimate & standard Wald CI
    w_re = 1.0 / (vi + tau2_reml)
    sw_re = np.sum(w_re)
    mu_re = float(np.sum(w_re * yi) / sw_re)
    se_wald = float(math.sqrt(1.0 / sw_re))
    z_wald = mu_re / se_wald
    p_wald = float(2.0 * (1.0 - stats.norm.cdf(abs(z_wald))))
    ci_wald = (mu_re - 1.96 * se_wald, mu_re + 1.96 * se_wald)

    # Hartung-Knapp-Sidik-Jonkman (HKSJ) variance with Knapp-Hartung truncation at 1 (ad hoc Knapp-Hartung)
    q_hk = float(np.sum(w_re * (yi - mu_re) ** 2) / df)
    q_hk_trunc = max(1.0, q_hk)
    se_hksj = float(math.sqrt(q_hk_trunc / sw_re))
    t_crit = float(stats.t.ppf(0.975, df))
    ci_hksj = (mu_re - t_crit * se_hksj, mu_re + t_crit * se_hksj)
    p_hksj = float(2.0 * (1.0 - stats.t.cdf(abs(mu_re / se_hksj), df)))

    # Typical within-study variance for REML I^2 (Higgins & Thompson)
    s2_typ = (k - 1) * np.sum(w_fe) / (np.sum(w_fe) ** 2 - np.sum(w_fe ** 2))
    I2_reml = float(tau2_reml / (tau2_reml + s2_typ) * 100.0) if (tau2_reml + s2_typ) > 0 else 0.0

    # DerSimonian-Laird pooled estimate
    w_dl = 1.0 / (vi + tau2_dl)
    mu_dl = float(np.sum(w_dl * yi) / np.sum(w_dl))
    se_dl = float(math.sqrt(1.0 / np.sum(w_dl)))
    ci_dl = (mu_dl - 1.96 * se_dl, mu_dl + 1.96 * se_dl)
    p_dl = float(2.0 * (1.0 - stats.norm.cdf(abs(mu_dl / se_dl))))

    # Prediction interval (95% PI using t_{k-2} if k>=3)
    pi_lo, pi_hi = np.nan, np.nan
    if k >= 3:
        t_pi = float(stats.t.ppf(0.975, k - 2))
        se_pi = math.sqrt(tau2_reml + se_hksj ** 2)
        pi_lo, pi_hi = mu_re - t_pi * se_pi, mu_re + t_pi * se_pi

    # Egger regression test for small-study effects (if k >= 5)
    egger_p = None
    if k >= 5:
        sei = np.sqrt(vi)
        snd = yi / sei
        prec = 1.0 / sei
        X = sm.add_constant(prec)
        fit_e = sm.OLS(snd, X).fit()
        egger_p = float(fit_e.pvalues[0])

    # Leave-one-out range on exp(mu_re)
    loo_est = []
    if k >= 3:
        for idx in range(k):
            m_i = np.ones(k, dtype=bool)
            m_i[idx] = False
            w_i = 1.0 / (vi[m_i] + tau2_reml)
            loo_est.append(float(math.exp(np.sum(w_i * yi[m_i]) / np.sum(w_i))))

    return {
        "k": int(k),
        "est": float(math.exp(mu_re)),
        "ci_hksj_lo": float(math.exp(ci_hksj[0])),
        "ci_hksj_hi": float(math.exp(ci_hksj[1])),
        "p_hksj": p_hksj,
        "ci_wald_lo": float(math.exp(ci_wald[0])),
        "ci_wald_hi": float(math.exp(ci_wald[1])),
        "p_wald": p_wald,
        "est_dl": float(math.exp(mu_dl)),
        "ci_dl_lo": float(math.exp(ci_dl[0])),
        "ci_dl_hi": float(math.exp(ci_dl[1])),
        "p_dl": p_dl,
        "est_fe": float(math.exp(mu_fe)),
        "log_est": mu_re,
        "se_hksj": se_hksj,
        "tau2_reml": tau2_reml,
        "tau2_dl": tau2_dl,
        "Q": Q,
        "p_Q": p_Q,
        "I2_reml_pct": I2_reml,
        "I2_fe_pct": I2_fe,
        "pi_lo": float(math.exp(pi_lo)) if not np.isnan(pi_lo) else None,
        "pi_hi": float(math.exp(pi_hi)) if not np.isnan(pi_hi) else None,
        "egger_p": egger_p,
        "loo_min": min(loo_est) if loo_est else None,
        "loo_max": max(loo_est) if loo_est else None,
    }


def logit_prop_meta(events: np.ndarray, totals: np.ndarray) -> dict:
    """Random-effects REML meta-analysis on logit-transformed proportions (with 0.5 continuity for 0/n)."""
    events = np.asarray(events, dtype=float)
    totals = np.asarray(totals, dtype=float)
    adj_e = np.where((events == 0) | (events == totals), events + 0.5, events)
    adj_n = np.where((events == 0) | (events == totals), totals + 1.0, totals)
    p = adj_e / adj_n
    yi = np.log(p / (1.0 - p))
    vi = 1.0 / adj_e + 1.0 / (adj_n - adj_e)
    m = reml_meta(yi, vi)
    inv_logit = lambda x: 1.0 / (1.0 + math.exp(-x))
    return {
        "k": int(len(events)),
        "total_events": int(np.sum(events)),
        "total_n": int(np.sum(totals)),
        "weighted_pct": float(np.sum(events) / np.sum(totals) * 100.0),
        "reml_pct": float(inv_logit(m["log_est"]) * 100.0),
        "ci_lo_pct": float(inv_logit(m["log_est"] - float(stats.t.ppf(0.975, len(events) - 1)) * m["se_hksj"]) * 100.0),
        "ci_hi_pct": float(inv_logit(m["log_est"] + float(stats.t.ppf(0.975, len(events) - 1)) * m["se_hksj"]) * 100.0),
        "I2_pct": m["I2_reml_pct"],
    }


def hr_log_var(hr: float, lo: float, hi: float) -> tuple[float, float]:
    log_hr = math.log(hr)
    se = (math.log(hi) - math.log(lo)) / (2.0 * 1.959963984540054)
    return log_hr, se ** 2


def rr_from_counts(e1: float, n1: float, e0: float, n0: float) -> tuple[float, float, float, float]:
    """Compute log(RR), var(log(RR)), RR, 95% CI from 2x2 counts (0.5 continuity only if zero cell)."""
    if e1 == 0 or e0 == 0 or e1 == n1 or e0 == n0:
        a, b, c, d = e1 + 0.5, n1 - e1 + 0.5, e0 + 0.5, n0 - e0 + 0.5
        n1_a, n0_a = a + b, c + d
    else:
        a, c, n1_a, n0_a = e1, e0, n1, n0
    r1 = a / n1_a
    r0 = c / n0_a
    lrr = math.log(r1 / r0)
    var = (1.0 / a - 1.0 / n1_a) + (1.0 / c - 1.0 / n0_a)
    se = math.sqrt(var)
    return lrr, var, math.exp(lrr), (math.exp(lrr - 1.96 * se), math.exp(lrr + 1.96 * se))


def rd_from_counts(e1: float, n1: float, e0: float, n0: float) -> tuple[float, float]:
    """Absolute risk difference (older minus younger) and its binomial variance."""
    p1 = e1 / n1
    p0 = e0 / n0
    var = p1 * (1.0 - p1) / n1 + p0 * (1.0 - p0) / n0
    return p1 - p0, var


def km_percent_at(times: np.ndarray, events: np.ndarray, tstar: float = 24.0) -> float:
    """Kaplan–Meier survival percent at tstar without a model object (bootstrap inner loop)."""
    if len(times) == 0:
        return float("nan")
    order = np.argsort(times, kind="mergesort")
    times = np.asarray(times, dtype=float)[order]
    events = np.asarray(events, dtype=int)[order]
    at_risk = len(times)
    surv = 1.0
    i = 0
    n = len(times)
    while i < n and times[i] <= tstar:
        t = times[i]
        d = 0
        w = 0
        while i < n and times[i] == t:
            if events[i] == 1:
                d += 1
            else:
                w += 1
            i += 1
        if at_risk > 0 and d:
            surv *= 1.0 - d / at_risk
        at_risk -= d + w
    return surv * 100.0


def apply_verified_ge75(trials: list[dict]) -> list[dict]:
    """Keep ≥75 enrollment in the primary pool only when the archived FDA review
    gives an all-randomized integer count (including exact sums of 75–84 and ≥85
    bands). Arm-specific percentages are never extrapolated across randomized
    denominators. Also annotates clinical trial phase (20 Phase III + 1 pivotal
    randomized Phase II, HER2CLIMB) and verbatim ≥75 efficacy subgroup HRs.
    """
    integer_itt = {
        "EMILIA": (25, 991),         # KADCYLA_EMILIA_MedR.pdf p.69 (n=25 of 991)
        "PALOMA-3": (33, 521),       # IBRANCE_PALOMA3_s002.pdf p.124 Table 11 (27+6=33/521)
        "PALOMA-2": (67, 666),       # IBRANCE_PALOMA2_s004.pdf p.125 Table 11 (48+19=67/666)
        "MONARCH 2": (71, 669),      # VERZENIO_M2_Multi.pdf p.141 ITT demographics (66 [75-84] + 5 [>=85] = 71/669)
        "APHINITY": (56, 4804),      # PERJETA_APHINITY_s118.pdf p.107 Table 12 & p.167 (30+26=56/4,804)
        "MONARCH 3": (62, 493),      # VERZENIO_M3_Multi.pdf p.64 ITT demographics (55 [75-84] + 7 [>=85] = 62/493)
        "MONALEESA-3": (100, 726),   # KISQALI_M3_M7_s001.pdf p.122 Table 7-16 (65+35=100/726)
        "HER2CLIMB": (12, 612),      # TUKYSA_HER2CLIMB.pdf p.129 & p.204 all-randomized ITT (8+4=12/612; primary PFS subset n=480)
        "EMERALD": (86, 478),        # ORSERDU_EMERALD.pdf p.129 Table 18 (40+46=86/478)
        "CAPItello-291": (50, 708),  # TRUQAP_CAPItello291.pdf p.101 FAS demographics (24+26=50/708)
        "INAVO120": (12, 325),       # ITOVEBI_INAVO120.pdf p.105 Table 19 (6+6=12/325)
    }
    stated_percent_itt = {
        "SOPHIA": (4.0, 536, "FDA review p.122: approximately 4% of 536 randomized patients were aged 75 years or older"),
    }
    experimental_only = {
        "BOLERO-2": "15% refers to AFINITOR-treated patients (N=485), not all 724 randomized participants",
        "MONALEESA-2": "35 of 334 (11%) ribociclib-arm patients (M2 p.165 / M3 p.23), not all 668 randomized participants",
        "SOLAR-1": "34 of 284 alpelisib plus fulvestrant recipients; not applied to the 341-patient efficacy population",
        "TROPION-Breast01": "5% of 365 patients randomized to datopotamab deruxtecan, not 5% of 732",
    }
    for t in trials:
        name = t["trial"]
        t["phase"] = "Phase II" if name == "HER2CLIMB" else "Phase III"
        t["pct_ge75_legacy"] = t.get("pct_ge75")
        if name == "EMILIA":
            t["reports_ge75_eff"] = True
            t["hr_ge75_pfs"] = 3.51
            t["lo_ge75_pfs"] = 1.22
            t["hi_ge75_pfs"] = 10.13
            t["hr_ge75_os"] = 3.45
            t["lo_ge75_os"] = 0.94
            t["hi_ge75_os"] = 12.65
            t["ge75_eff_note"] = (
                "FDA medical review p.69, exploratory and not prespecified (n=25). "
                "Reported as a within-subgroup treatment hazard ratio and not entered in the primary ≥65 ratio of hazard ratios."
            )
        elif name == "EMERALD":
            t["reports_ge75_eff"] = True
            t["hr_ge75"] = 0.767
            t["lo_ge75"] = 0.439
            t["hi_ge75"] = 1.330
            t["hr_lt75"] = 0.642
            t["lo_lt75"] = 0.498
            t["hi_lt75"] = 0.826
            t["biomarker_hr_ge75"] = 0.514
            t["biomarker_lo_ge75"] = 0.193
            t["biomarker_hi_ge75"] = 1.273
            t["ge75_eff_note"] = (
                "FDA Multi-Disciplinary Review Table 37 (p.159): exploratory ITT PFS HR 0.767 (0.439–1.330; n=86) "
                "vs <75 HR 0.642 (0.498–0.826); ESR1-mut ≥75 HR 0.514 (0.193–1.273)."
            )
        if name in integer_itt:
            n, d = integer_itt[name]
            t["n_ge75"] = int(n)
            t["ge75_denom"] = int(d)
            t["pct_ge75"] = round(100.0 * n / d, 4)
            t["ge75_population"] = "randomized_integer"
            t["ge75_in_primary_pool"] = True
            if name == "MONARCH 2":
                t["ge75_note"] = "VERZENIO_M2_Multi.pdf p.141 ITT demographics (66 [75–84] + 5 [≥85] = 71/669); FDA Table 43 efficacy adsl.xpt has N=713."
            elif name == "MONARCH 3":
                t["ge75_note"] = "VERZENIO_M3_Multi.pdf p.64 ITT demographics (55 [75–84] + 7 [≥85] = 62/493)."
            elif name == "HER2CLIMB":
                t["ge75_note"] = "TUKYSA_HER2CLIMB.pdf p.129 & p.204 all-randomized ITT (12/612; 8 active + 4 control); primary PFS efficacy subset is N=480."
            elif name == "CAPItello-291":
                t["ge75_note"] = "TRUQAP_CAPItello291.pdf p.101 FAS demographics (24 active + 26 control = 50/708)."
        elif name in stated_percent_itt:
            pct, d, note = stated_percent_itt[name]
            t["n_ge75"] = int(round(d * pct / 100.0))
            t["ge75_denom"] = int(d)
            t["pct_ge75"] = pct
            t["ge75_population"] = "randomized_stated_percent"
            t["ge75_note"] = note
            t["ge75_in_primary_pool"] = False
        elif name in experimental_only:
            t["n_ge75"] = None
            t["ge75_denom"] = None
            t["pct_ge75"] = None
            t["ge75_population"] = "experimental_arm_only"
            t["ge75_note"] = experimental_only[name]
            t["ge75_in_primary_pool"] = False
        else:
            t["n_ge75"] = None
            t["ge75_denom"] = None
            t["pct_ge75"] = None
            t["ge75_population"] = "unverified_not_pooled"
            t["ge75_note"] = "Archived review text did not confirm an all-randomized ≥75 count, so the legacy percentage was not pooled"
            t["ge75_in_primary_pool"] = False
    return trials


RECONSTRUCTED_TOX_CELLS = {
    ("grade3plus", "SOPHIA"),
    ("grade3plus", "CAPItello-291"),
    ("grade3plus", "TROPION-Breast01"),
    ("grade3plus", "HER2CLIMB-05"),
    ("grade3plus", "DESTINY-Breast11 (T-DXd+THP)"),
    ("sae", "HER2CLIMB"),
    ("sae", "TROPION-Breast01"),
    ("sae", "NALA"),
    ("sae", "ASCENT-04"),
    ("discontinuation", "ExteNET"),
    ("discontinuation", "HER2CLIMB"),
    ("discontinuation", "CAPItello-291"),
    ("discontinuation", "TROPiCS-02"),
}


# =============================================================================
# PILLAR 1: CLINICALTRIALS.GOV v2 PHASE III AUDIT (N = 1,574; ITS 2010–2025)
# =============================================================================
def run_pillar1() -> tuple[dict, pd.DataFrame]:
    print("\n" + "=" * 80)
    print("PILLAR 1: ClinicalTrials.gov v2 Phase III Breast Cancer Audit (N=1,574)")
    print("=" * 80)
    ct = pd.read_csv(RAW_DIR / "primary/ctgov_phase3_breast_all.csv")
    with gzip.open(RAW_DIR / "primary/ctgov_phase3_breast_locations.json.gz", "rt", encoding="utf-8") as f:
        locs = json.load(f)

    ct["start_year"] = pd.to_numeric(ct["startDate"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce")

    def parse_age_yr(val):
        if pd.isna(val):
            return np.nan
        s = str(val).strip().lower()
        m = re.match(r"(\d+(?:\.\d+)?)\s*(year|yr|month|week|day)", s)
        if not m:
            return np.nan
        v, u = float(m.group(1)), m.group(2)
        if u.startswith("month"):
            v /= 12.0
        elif u.startswith("week"):
            v /= 52.0
        elif u.startswith("day"):
            v /= 365.0
        return v

    ct["min_age_yr"] = ct["minimumAge"].apply(parse_age_yr)
    ct["max_age_yr"] = ct["maximumAge"].apply(parse_age_yr)
    # Distinguish placeholder caps (>85 yr such as 99, 100, 120, 130) from genuine restrictive upper age caps (<=85 yr)
    ct["any_struct_max_age"] = ct["max_age_yr"].notna()
    ct["placeholder_max_age"] = ct["max_age_yr"].notna() & (ct["max_age_yr"] > 85)
    ct["age_cap_85"] = ct["max_age_yr"].notna() & (ct["max_age_yr"] <= 85)
    ct["age_cap_75"] = ct["max_age_yr"].notna() & (ct["max_age_yr"] <= 75)
    ct["age_cap_70"] = ct["max_age_yr"].notna() & (ct["max_age_yr"] <= 70)
    ct["age_cap_65"] = ct["max_age_yr"].notna() & (ct["max_age_yr"] <= 65)
    ct["older_adult_excluded_std"] = ~ct["stdAges"].fillna("").str.contains("OLDER_ADULT")
    ct["geriatric_focused"] = ct["min_age_yr"].notna() & (ct["min_age_yr"] >= 65)
    ct["male_excluded"] = ct["sex"].fillna("").str.upper() == "FEMALE"
    ct["is_industry"] = ct["leadSponsorClass"].fillna("").str.upper() == "INDUSTRY"
    ct["is_randomized"] = ct["allocation"].fillna("").str.upper() == "RANDOMIZED"

    # Region mapping from official CT.gov locations
    ASIA_PAC = {
        "China", "Japan", "South Korea", "Republic of Korea", "Korea, Republic of",
        "Taiwan", "India", "Hong Kong", "Singapore", "Thailand", "Malaysia",
        "Vietnam", "Philippines", "Indonesia", "Australia", "New Zealand",
        "Pakistan", "Bangladesh", "Sri Lanka", "Mongolia", "Myanmar", "Nepal",
    }
    NA = {"United States", "Canada"}
    EU = {
        "United Kingdom", "France", "Germany", "Italy", "Spain", "Netherlands",
        "Belgium", "Switzerland", "Sweden", "Norway", "Denmark", "Finland",
        "Austria", "Poland", "Czechia", "Czech Republic", "Hungary", "Portugal",
        "Greece", "Ireland", "Romania", "Bulgaria", "Slovakia", "Croatia",
        "Serbia", "Ukraine", "Russian Federation", "Russia", "Israel", "Turkey",
        "Estonia", "Latvia", "Lithuania", "Slovenia", "Luxembourg", "Iceland",
        "Belarus", "Bosnia and Herzegovina", "Cyprus", "Georgia", "Malta",
    }
    LAC = {"Brazil", "Mexico", "Argentina", "Chile", "Colombia", "Peru", "Puerto Rico", "Uruguay", "Guatemala", "Costa Rica", "Panama", "Ecuador", "Dominican Republic"}
    AFR = {"South Africa", "Egypt", "Morocco", "Tunisia", "Nigeria", "Kenya", "Algeria", "Ghana", "Uganda", "Ethiopia"}

    def get_reg_info(nct):
        cs = set(locs.get(nct, {}).get("countries", []))
        if not cs:
            return "Unknown", 0, 0, False, False, False, False, False
        has_na = bool(cs & NA)
        has_eu = bool(cs & EU)
        has_ap = bool(cs & ASIA_PAC)
        has_lac = bool(cs & LAC)
        has_afr = bool(cs & AFR)
        n_major = sum([has_na, has_eu, has_ap])
        if n_major >= 2:
            reg = "Multiregional"
        elif has_na:
            reg = "North America"
        elif has_eu:
            reg = "Europe"
        elif has_ap:
            reg = "Asia-Pacific"
        else:
            reg = "Other/ROW"
        return reg, len(cs), int(locs.get(nct, {}).get("n_sites", 0)), has_na, has_eu, has_ap, has_lac, has_afr

    reg_df = pd.DataFrame(
        [get_reg_info(nct) for nct in ct["nctId"]],
        columns=["region", "n_countries", "n_sites", "has_na", "has_eu", "has_ap", "has_lac", "has_afr"],
    )
    ct = pd.concat([ct, reg_df], axis=1)
    ct["west_multi"] = ct["region"].isin(["North America", "Europe", "Multiregional"])
    ct["is_china_only"] = ct["nctId"].map(lambda x: locs.get(x, {}).get("countries", []) == ["China"])

    # Disease setting classification from title + eligibility text
    title_elig = (ct["briefTitle"].fillna("") + " " + ct["eligibilityCriteria"].fillna("").str.slice(0, 600)).str.lower()
    is_met = title_elig.str.contains(r"\b(?:metastatic|stage\s*iv|advanced\s+breast|locally\s+advanced\s+or\s+metastatic|unresectable|recurrent\s+breast)\b", regex=True)
    is_early = title_elig.str.contains(r"\b(?:adjuvant|neoadjuvant|early\s+breast|operable|stage\s*i(?:i|ii)?\b|non-metastatic|postoperative|preoperative)\b", regex=True)
    ct["setting"] = np.where(is_met & ~is_early, "Metastatic/Advanced", np.where(is_early & ~is_met, "Early/Perioperative", np.where(is_met, "Metastatic/Advanced", "Other/Unspecified")))

    # 12-Domain Deterministic Eligibility Criteria Parser
    txt = ct["eligibilityCriteria"].fillna("").astype(str)
    patterns = {
        "text_upper_age_cap": r"(?:age[d]?|years?\s+of\s+age|patients?\s+aged)[^\n.]{0,55}(?:<=|≤|<|to|-|–|under|below|up\s+to|not\s+exceed|no\s+older\s+than)\s*(?:[4-7]\d|8[0-5])\b|(?:[4-7]\d|8[0-5])\s*years?\s*(?:of\s+age\s*)?(?:or\s+younger|or\s+less|maximum|upper\s+limit)|aged\s+18\s*(?:to|-|–)\s*(?:[4-7]\d|8[0-5])\b",
        "ecog_strict": r"(?:ECOG|Eastern\s+Cooperative\s+Oncology\s+Group|WHO\s+performance|Zubrod)[^\n.]{0,60}(?:0\s*(?:or|to|-|–|/|,)\s*1\b|≤\s*1\b|<=\s*1\b|<\s*2\b|0-1\b)",
        "ecog_any": r"\b(?:ECOG|Karnofsky|KPS|WHO\s+performance|performance\s+status)\b",
        "renal": r"\b(?:creatinine|CrCl|eGFR|glomerular\s+filtration|renal\s+(?:function|impairment|insufficiency|failure))\b",
        "hepatic": r"\b(?:bilirubin|AST|ALT|SGOT|SGPT|transaminase|hepatic\s+(?:function|impairment|insufficiency)|Child-Pugh)\b",
        "cardiac": r"\b(?:LVEF|left\s+ventricular|ejection\s+fraction|QTc|NYHA|congestive\s+heart\s+failure|myocardial\s+infarction|cardiac\s+(?:function|disease|insufficiency)|arrhythmia)\b",
        "cns_brain": r"(?:brain|CNS|central\s+nervous\s+system|intracranial|leptomeningeal|cerebral)\s+(?:metasta|lesion|involvement|disease|tumor)",
        "prior_malig": r"(?:prior|previous|other|another|second|concurrent|history\s+of|past|active|invasive)\s+(?:primary\s+|invasive\s+)?(?:malignanc|cancer|neoplasm|tumor|tumour)",
        "hematologic": r"\b(?:ANC|absolute\s+neutrophil|platelet|hemoglobin|haemoglobin|bone\s+marrow\s+(?:function|reserve)|hematologic)\b",
        "pulmonary_ild": r"\b(?:interstitial\s+lung|pneumonitis|pulmonary\s+fibrosis|COPD|pulmonary\s+(?:disease|function|dysfunction))\b",
        "infection_hiv_hbv": r"\b(?:HIV|human\s+immunodeficiency|hepatitis\s+[BC]|HBV|HCV|HBsAg)\b",
        "life_expectancy": r"\b(?:life\s+expectancy|expected\s+survival)\b",
        "diabetes_hba1c": r"\b(?:HbA1c|glycated\s+hemoglobin|diabetes\s+mellitus|uncontrolled\s+diabetes|fasting\s+(?:plasma\s+)?glucose)\b",
    }
    for k, pat in patterns.items():
        ct[k] = txt.str.contains(pat, case=False, regex=True)

    # Composite Implicit Exclusion Burden (10 non-age geriatric-relevant comorbidity/organ/functional domains)
    implicit_10 = [
        "ecog_strict", "renal", "hepatic", "cardiac", "cns_brain",
        "prior_malig", "hematologic", "pulmonary_ild", "infection_hiv_hbv", "life_expectancy",
    ]
    ct["implicit_score"] = ct[implicit_10].sum(axis=1)
    ct["broad_implicit_5plus"] = ct["implicit_score"] >= 5
    ct["broad_implicit_4plus"] = ct["implicit_score"] >= 4
    # Combined explicit upper age cap (structured <=85 OR free-text <=85)
    ct["explicit_age_cap_any"] = ct["age_cap_85"] | ct["text_upper_age_cap"]

    # Programmatic validation of free-text upper-age-cap parser vs structured CT.gov maximumAge<=85 ground truth
    y_true = ct["age_cap_85"].astype(int).values
    y_pred = ct["text_upper_age_cap"].astype(int).values
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    # Note: many trials enter maximumAge in structured field without repeating it in free-text (explaining high PPV/specificity & moderate recall)
    # Also compute concordance between maximumAge < 65 vs stdAges excluding OLDER_ADULT
    y_old_true = ct["older_adult_excluded_std"].astype(int).values
    y_old_pred = (ct["max_age_yr"].notna() & (ct["max_age_yr"] < 65)).astype(int).values
    tp2 = int(np.sum((y_old_true == 1) & (y_old_pred == 1)))
    fp2 = int(np.sum((y_old_true == 0) & (y_old_pred == 1)))
    fn2 = int(np.sum((y_old_true == 1) & (y_old_pred == 0)))
    tn2 = int(np.sum((y_old_true == 0) & (y_old_pred == 0)))
    po2 = (tp2 + tn2) / len(ct)
    pe2 = ((tp2 + fp2) * (tp2 + fn2) + (fn2 + tn2) * (fp2 + tn2)) / (len(ct) ** 2)
    kappa_std = (po2 - pe2) / (1.0 - pe2) if pe2 < 1 else 1.0

    # Primary ITS window: 2010–2025 (complete calendar years, pre-2017 = 2010–2017 vs post-2017 = 2018–2025)
    ct_its = ct[ct["start_year"].between(2010, 2025)].copy()
    ct_its["post_2017"] = (ct_its["start_year"] >= 2018).astype(int)
    ct_its["year_idx"] = ct_its["start_year"] - 2010
    ct_its["post_2020"] = (ct_its["start_year"] >= 2020).astype(int)

    # Save trial-level CSV for R Newey-West HAC ITS cross-check
    ct_its[[
        "nctId", "start_year", "post_2017", "post_2020", "region", "west_multi", "is_china_only",
        "is_industry", "is_randomized", "setting", "enrollment", "age_cap_85", "age_cap_75", "age_cap_70",
        "explicit_age_cap_any", "male_excluded", "ecog_strict", "renal", "hepatic", "cardiac",
        "cns_brain", "prior_malig", "hematologic", "pulmonary_ild", "infection_hiv_hbv",
        "life_expectancy", "diabetes_hba1c", "implicit_score", "broad_implicit_5plus", "broad_implicit_4plus",
    ]].to_csv(RES_DIR / "pillar1_ctgov_its_2010_2025.csv", index=False)

    # Era comparisons (2010–2017 vs 2018–2025) overall, Western+Multiregional, Asia-Pacific
    era_summary = {}
    metrics_list = [
        "age_cap_85", "age_cap_75", "age_cap_70", "male_excluded",
        "ecog_strict", "renal", "hepatic", "cardiac", "cns_brain",
        "prior_malig", "hematologic", "pulmonary_ild", "infection_hiv_hbv",
        "life_expectancy", "diabetes_hba1c", "broad_implicit_5plus", "broad_implicit_4plus",
    ]
    for grp_name, mask in [
        ("all_2010_2025", pd.Series(True, index=ct_its.index)),
        ("western_multiregional", ct_its["west_multi"]),
        ("asia_pacific", ct_its["region"] == "Asia-Pacific"),
        ("industry", ct_its["is_industry"]),
        ("non_industry", ~ct_its["is_industry"]),
    ]:
        sub = ct_its[mask]
        pre = sub[sub["post_2017"] == 0]
        post = sub[sub["post_2017"] == 1]
        entry = {"n_total": int(len(sub)), "n_pre": int(len(pre)), "n_post": int(len(post)), "metrics": {}}
        for m in metrics_list:
            p0, p1 = float(pre[m].mean() * 100), float(post[m].mean() * 100)
            c0, c1 = int(pre[m].sum()), int(post[m].sum())
            tab = [[c1, len(post) - c1], [c0, len(pre) - c0]]
            _, pval = stats.fisher_exact(tab)
            entry["metrics"][m] = {
                "pre_n": c0, "pre_pct": float(p0),
                "post_n": c1, "post_pct": float(p1),
                "diff_pp": float(p1 - p0),
                "fisher_p": float(pval),
            }
        # Mean implicit score (Mann-Whitney U)
        u_stat, u_p = stats.mannwhitneyu(pre["implicit_score"], post["implicit_score"], alternative="two-sided")
        entry["mean_implicit_score"] = {
            "pre_mean": float(pre["implicit_score"].mean()),
            "pre_sd": float(pre["implicit_score"].std()),
            "post_mean": float(post["implicit_score"].mean()),
            "post_sd": float(post["implicit_score"].std()),
            "diff": float(post["implicit_score"].mean() - pre["implicit_score"].mean()),
            "mwu_p": float(u_p),
        }
        era_summary[grp_name] = entry

    # Multivariable Logistic Regression (Trial-level, 2010–2025) adjusting for region, sponsor, setting, randomization
    ct_reg = ct_its.copy()
    ct_reg["age_cap_int"] = ct_reg["age_cap_85"].astype(int)
    ct_reg["broad_imp_int"] = ct_reg["broad_implicit_5plus"].astype(int)
    ct_reg["ecog_int"] = ct_reg["ecog_strict"].astype(int)
    ct_reg["cns_int"] = ct_reg["cns_brain"].astype(int)
    ct_reg["pulm_int"] = ct_reg["pulmonary_ild"].astype(int)
    ct_reg["reg_cat"] = ct_reg["region"].replace({"Other/ROW": "Other/Unknown", "Unknown": "Other/Unknown"})

    mv_models = {}
    for outcome, col in [
        ("age_cap_85", "age_cap_int"),
        ("broad_implicit_5plus", "broad_imp_int"),
        ("ecog_strict", "ecog_int"),
        ("cns_brain", "cns_int"),
        ("pulmonary_ild", "pulm_int"),
    ]:
        fml = f"{col} ~ post_2017 + C(reg_cat, Treatment('Multiregional')) + is_industry + C(setting, Treatment('Early/Perioperative')) + is_randomized"
        fit = smf.logit(fml, data=ct_reg).fit(disp=False)
        ci = fit.conf_int()
        mv_models[outcome] = {
            "post_2017_aOR": float(math.exp(fit.params["post_2017"])),
            "post_2017_ci_lo": float(math.exp(ci.loc["post_2017", 0])),
            "post_2017_ci_hi": float(math.exp(ci.loc["post_2017", 1])),
            "post_2017_p": float(fit.pvalues["post_2017"]),
            "asia_vs_multi_aOR": float(math.exp(fit.params["C(reg_cat, Treatment('Multiregional'))[T.Asia-Pacific]"])),
            "asia_vs_multi_p": float(fit.pvalues["C(reg_cat, Treatment('Multiregional'))[T.Asia-Pacific]"]),
            "industry_aOR": float(math.exp(fit.params["is_industry[T.True]"])),
            "industry_p": float(fit.pvalues["is_industry[T.True]"]),
        }

    # Annual time series table (2010–2025) for plotting & R ITS (full precision — zero intermediate rounding)
    annual_rows = []
    for yr in range(2010, 2026):
        s_all = ct_its[ct_its["start_year"] == yr]
        s_wm = s_all[s_all["west_multi"]]
        s_ap = s_all[s_all["region"] == "Asia-Pacific"]
        annual_rows.append({
            "year": yr,
            "n_all": int(len(s_all)),
            "n_wm": int(len(s_wm)),
            "n_ap": int(len(s_ap)),
            "all_age_cap_pct": float(s_all["age_cap_85"].mean() * 100) if len(s_all) else np.nan,
            "wm_age_cap_pct": float(s_wm["age_cap_85"].mean() * 100) if len(s_wm) else np.nan,
            "ap_age_cap_pct": float(s_ap["age_cap_85"].mean() * 100) if len(s_ap) else np.nan,
            "all_ecog_pct": float(s_all["ecog_strict"].mean() * 100) if len(s_all) else np.nan,
            "wm_ecog_pct": float(s_wm["ecog_strict"].mean() * 100) if len(s_wm) else np.nan,
            "wm_cns_pct": float(s_wm["cns_brain"].mean() * 100) if len(s_wm) else np.nan,
            "wm_pulm_pct": float(s_wm["pulmonary_ild"].mean() * 100) if len(s_wm) else np.nan,
            "wm_broad5_pct": float(s_wm["broad_implicit_5plus"].mean() * 100) if len(s_wm) else np.nan,
            "wm_mean_imp": float(s_wm["implicit_score"].mean()) if len(s_wm) else np.nan,
            "all_mean_imp": float(s_all["implicit_score"].mean()) if len(s_all) else np.nan,
            "ap_share_pct": float(len(s_ap) / len(s_all) * 100) if len(s_all) else np.nan,
        })
    pd.DataFrame(annual_rows).to_csv(RES_DIR / "pillar1_annual_its_2010_2025.csv", index=False)

    # Full 1,574-trial overview
    full_1574 = {
        "n_total": int(len(ct)),
        "n_with_results": int(ct["hasResults"].sum()),
        "n_randomized": int(ct["is_randomized"].sum()),
        "n_industry": int(ct["is_industry"].sum()),
        "pct_industry": float(ct["is_industry"].mean() * 100),
        "total_enrollment_sum": int(ct["enrollment"].fillna(0).sum()),
        "median_enrollment": int(ct["enrollment"].median()),
        "iqr_enrollment": [int(ct["enrollment"].quantile(0.25)), int(ct["enrollment"].quantile(0.75))],
        "any_struct_max_age_n": int(ct["any_struct_max_age"].sum()),
        "placeholder_max_age_gt85_n": int(ct["placeholder_max_age"].sum()),
        "age_cap_85_n": int(ct["age_cap_85"].sum()),
        "age_cap_85_pct": float(ct["age_cap_85"].mean() * 100),
        "age_cap_75_n": int(ct["age_cap_75"].sum()),
        "age_cap_75_pct": float(ct["age_cap_75"].mean() * 100),
        "age_cap_70_n": int(ct["age_cap_70"].sum()),
        "age_cap_70_pct": float(ct["age_cap_70"].mean() * 100),
        "age_cap_65_n": int(ct["age_cap_65"].sum()),
        "age_cap_65_pct": float(ct["age_cap_65"].mean() * 100),
        "geriatric_focused_ge65_n": int(ct["geriatric_focused"].sum()),
        "geriatric_focused_ge65_pct": float(ct["geriatric_focused"].mean() * 100),
        "male_excluded_n": int(ct["male_excluded"].sum()),
        "male_excluded_pct": float(ct["male_excluded"].mean() * 100),
        "ecog_strict_n": int(ct["ecog_strict"].sum()),
        "ecog_strict_pct": float(ct["ecog_strict"].mean() * 100),
        "renal_n": int(ct["renal"].sum()),
        "renal_pct": float(ct["renal"].mean() * 100),
        "hepatic_n": int(ct["hepatic"].sum()),
        "hepatic_pct": float(ct["hepatic"].mean() * 100),
        "cardiac_n": int(ct["cardiac"].sum()),
        "cardiac_pct": float(ct["cardiac"].mean() * 100),
        "cns_brain_n": int(ct["cns_brain"].sum()),
        "cns_brain_pct": float(ct["cns_brain"].mean() * 100),
        "prior_malig_n": int(ct["prior_malig"].sum()),
        "prior_malig_pct": float(ct["prior_malig"].mean() * 100),
        "hematologic_n": int(ct["hematologic"].sum()),
        "hematologic_pct": float(ct["hematologic"].mean() * 100),
        "pulmonary_ild_n": int(ct["pulmonary_ild"].sum()),
        "pulmonary_ild_pct": float(ct["pulmonary_ild"].mean() * 100),
        "infection_hiv_hbv_n": int(ct["infection_hiv_hbv"].sum()),
        "infection_hiv_hbv_pct": float(ct["infection_hiv_hbv"].mean() * 100),
        "life_expectancy_n": int(ct["life_expectancy"].sum()),
        "life_expectancy_pct": float(ct["life_expectancy"].mean() * 100),
        "diabetes_hba1c_n": int(ct["diabetes_hba1c"].sum()),
        "diabetes_hba1c_pct": float(ct["diabetes_hba1c"].mean() * 100),
        "region_counts": {k: int(v) for k, v in ct["region"].value_counts().items()},
        "region_site_presence_n": {
            "North America": int(ct["has_na"].sum()),
            "Europe": int(ct["has_eu"].sum()),
            "Asia-Pacific": int(ct["has_ap"].sum()),
            "Latin America/Caribbean": int(ct["has_lac"].sum()),
            "Africa": int(ct["has_afr"].sum()),
        },
        "china_only_n": int(ct["is_china_only"].sum()),
        "parser_validation": {
            "text_vs_struct_max_age_85": {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(prec, 3), "specificity": round(spec, 3), "recall": round(rec, 3), "f1": round(f1, 3)},
            "struct_lt65_vs_stdAges_no_older_adult": {"tp": tp2, "fp": fp2, "fn": fn2, "tn": tn2, "agreement": round(po2, 4), "cohen_kappa": round(kappa_std, 4)},
        },
    }

    p1 = {
        "full_census_1574": full_1574,
        "its_window_2010_2025": {
            "n_trials": int(len(ct_its)),
            "n_pre_2010_2017": int((ct_its["post_2017"] == 0).sum()),
            "n_post_2018_2025": int((ct_its["post_2017"] == 1).sum()),
            "era_comparisons": era_summary,
            "multivariable_logistic_post2017": mv_models,
            "annual_series": annual_rows,
        },
    }
    print(f"  Full 1,574 census: age_cap<=85 = {full_1574['age_cap_85_n']} ({full_1574['age_cap_85_pct']}%), <=75 = {full_1574['age_cap_75_n']} ({full_1574['age_cap_75_pct']}%), <=70 = {full_1574['age_cap_70_n']} ({full_1574['age_cap_70_pct']}%)")
    print(f"  Western+Multiregional (n={era_summary['western_multiregional']['n_total']}): age_cap<=85 {era_summary['western_multiregional']['metrics']['age_cap_85']['pre_pct']}% -> {era_summary['western_multiregional']['metrics']['age_cap_85']['post_pct']}% (p={era_summary['western_multiregional']['metrics']['age_cap_85']['fisher_p']:.4f})")
    print(f"  Western+Multiregional ECOG 0-1: {era_summary['western_multiregional']['metrics']['ecog_strict']['pre_pct']}% -> {era_summary['western_multiregional']['metrics']['ecog_strict']['post_pct']}% (p={era_summary['western_multiregional']['metrics']['ecog_strict']['fisher_p']:.4f})")
    print(f"  Western+Multiregional CNS: {era_summary['western_multiregional']['metrics']['cns_brain']['pre_pct']}% -> {era_summary['western_multiregional']['metrics']['cns_brain']['post_pct']}% (p={era_summary['western_multiregional']['metrics']['cns_brain']['fisher_p']:.4f})")
    print(f"  Western+Multiregional Pulmonary/ILD: {era_summary['western_multiregional']['metrics']['pulmonary_ild']['pre_pct']}% -> {era_summary['western_multiregional']['metrics']['pulmonary_ild']['post_pct']}% (p={era_summary['western_multiregional']['metrics']['pulmonary_ild']['fisher_p']:.4f})")
    print(f"  Asia-Pacific (n={era_summary['asia_pacific']['n_total']}): age_cap<=85 {era_summary['asia_pacific']['metrics']['age_cap_85']['pre_pct']}% -> {era_summary['asia_pacific']['metrics']['age_cap_85']['post_pct']}%")
    print(f"  Multivariable aOR post-2017: age_cap={mv_models['age_cap_85']['post_2017_aOR']} (p={mv_models['age_cap_85']['post_2017_p']:.4f}), ecog={mv_models['ecog_strict']['post_2017_aOR']} (p={mv_models['ecog_strict']['post_2017_p']:.4f}), pulm={mv_models['pulmonary_ild']['post_2017_aOR']} (p={mv_models['pulmonary_ild']['post_2017_p']:.4f})")
    return p1, ct


# =============================================================================
# PILLAR 3 (DEFINED EARLY SO PILLAR 2 CAN ALSO COMPUTE FDA PIVOTAL PPR!)
# 100% VERBATIM PAGE-CITED FDA DRUGS@FDA PHASE III BREAST CANCER REVIEWS
# =============================================================================
def get_fda_verbatim_trials() -> tuple[list[dict], list[dict]]:
    """
    Every single number verified verbatim from downloaded official FDA Drugs@FDA Review PDFs
    (_WORK/01_raw_data/fda_reviews/*.pdf) and current OpenFDA USPI Section 8.5 labels.
    """
    # 21 Pivotal Phase III Randomized Trials with Downloaded Official FDA Review PDFs (2012–2025)
    # Note: EMBRACA (<50 & 50-<65) and NATALEE (<45, 45-54, 55-64) combine sub-<65 strata via exact inverse-variance fixed-effect pooling
    def iv_combine(hr_list):
        logs, vars_ = zip(*(hr_log_var(h, l, u) for h, l, u in hr_list))
        ws = [1.0 / v for v in vars_]
        mu = sum(w * x for w, x in zip(ws, logs)) / sum(ws)
        se = math.sqrt(1.0 / sum(ws))
        return round(math.exp(mu), 4), round(math.exp(mu - 1.96 * se), 4), round(math.exp(mu + 1.96 * se), 4)

    embraca_lt65 = iv_combine([(0.57, 0.39, 0.81), (0.53, 0.34, 0.82)])
    natalee_lt65 = iv_combine([(0.652, 0.443, 0.959), (0.799, 0.578, 1.104), (0.871, 0.636, 1.193)])

    efficacy_trials = [
        # 1. BOLERO-2 (AFINITOR_BOLERO2.pdf p.229 & p.54 USPI)
        {"trial": "BOLERO-2", "drug": "Everolimus", "drug_class": "PI3K/AKT/mTOR & SERD", "year": 2012, "setting": "Metastatic", "endpoint": "PFS",
         "pdf": "AFINITOR_BOLERO2.pdf", "eff_page": 229, "cutoff": 65,
         "n_total": 724, "n_lt65": 449, "n_ge65": 275, "pct_ge65": 38.0, "pct_ge75": 15.0,
         "hr_lt65": 0.38, "lo_lt65": 0.30, "hi_lt65": 0.47, "hr_ge65": 0.59, "lo_ge65": 0.43, "hi_ge65": 0.80,
         "reports_ge75_eff": False, "fda_disagreed_safety": False},
        # 2. CLEOPATRA (PERJETA_CLEOPATRA_StatR.pdf p.40)
        {"trial": "CLEOPATRA", "drug": "Pertuzumab", "drug_class": "HER2-Targeted & PARPi", "year": 2012, "setting": "Metastatic", "endpoint": "PFS",
         "pdf": "PERJETA_CLEOPATRA_StatR.pdf", "eff_page": 40, "cutoff": 65,
         "n_total": 808, "n_lt65": 681, "n_ge65": 127, "pct_ge65": 15.7, "pct_ge75": 2.4,
         "hr_lt65": 0.648, "lo_lt65": 0.528, "hi_lt65": 0.796, "hr_ge65": 0.517, "lo_ge65": 0.310, "hi_ge65": 0.861,
         "reports_ge75_eff": False, "fda_disagreed_safety": False},
        # 3. EMILIA (KADCYLA_EMILIA_StatR.pdf p.30 & USPI 8.5)
        {"trial": "EMILIA", "drug": "Trastuzumab emtansine", "drug_class": "ADC", "year": 2013, "setting": "Metastatic", "endpoint": "PFS",
         "pdf": "KADCYLA_EMILIA_StatR.pdf", "eff_page": 30, "cutoff": 65,
         "n_total": 991, "n_lt65": 853, "n_ge65": 138, "pct_ge65": 13.9, "pct_ge75": 2.2,
         "hr_lt65": 0.62, "lo_lt65": 0.52, "hi_lt65": 0.74, "hr_ge65": 1.06, "lo_ge65": 0.68, "hi_ge65": 1.66,
         "os_hr_lt65": 0.66, "os_lo_lt65": 0.52, "os_hi_lt65": 0.83, "os_hr_ge65": 1.05, "os_lo_ge65": 0.58, "os_hi_ge65": 1.91,
         "reports_ge75_eff": False, "fda_disagreed_safety": False},
        # 4. PALOMA-3 (IBRANCE_PALOMA3_s002.pdf p.124, p.137)
        {"trial": "PALOMA-3", "drug": "Palbociclib", "drug_class": "CDK4/6i", "year": 2016, "setting": "Metastatic", "endpoint": "PFS",
         "pdf": "IBRANCE_PALOMA3_s002.pdf", "eff_page": 137, "cutoff": 65,
         "n_total": 521, "n_lt65": 392, "n_ge65": 129, "pct_ge65": 24.8, "pct_ge75": 6.3,
         "hr_lt65": 0.443, "lo_lt65": 0.320, "hi_lt65": 0.612, "hr_ge65": 0.345, "lo_ge65": 0.192, "hi_ge65": 0.619,
         "reports_ge75_eff": False, "fda_disagreed_safety": False},
        # 5. PALOMA-2 (IBRANCE_PALOMA2_s004.pdf p.125, p.132)
        {"trial": "PALOMA-2", "drug": "Palbociclib", "drug_class": "CDK4/6i", "year": 2017, "setting": "Metastatic", "endpoint": "PFS",
         "pdf": "IBRANCE_PALOMA2_s004.pdf", "eff_page": 132, "cutoff": 65,
         "n_total": 666, "n_lt65": 404, "n_ge65": 262, "pct_ge65": 39.3, "pct_ge75": 10.1,
         "hr_lt65": 0.567, "lo_lt65": 0.434, "hi_lt65": 0.740, "hr_ge65": 0.571, "lo_ge65": 0.386, "hi_ge65": 0.843,
         "reports_ge75_eff": False, "fda_disagreed_safety": False},
        # 6. MONALEESA-2 (KISQALI_M2_Multi.pdf p.104, p.153 & USPI)
        {"trial": "MONALEESA-2", "drug": "Ribociclib", "drug_class": "CDK4/6i", "year": 2017, "setting": "Metastatic", "endpoint": "PFS",
         "pdf": "KISQALI_M2_Multi.pdf", "eff_page": 104, "cutoff": 65,
         "n_total": 668, "n_lt65": 373, "n_ge65": 295, "pct_ge65": 44.2, "pct_ge75": 10.5,
         "hr_lt65": 0.52, "lo_lt65": 0.38, "hi_lt65": 0.72, "hr_ge65": 0.61, "lo_ge65": 0.40, "hi_ge65": 0.94,
         "reports_ge75_eff": False, "fda_disagreed_safety": False},
        # 7. MONARCH 2 (VERZENIO_M2_Multi.pdf p.163)
        {"trial": "MONARCH 2", "drug": "Abemaciclib", "drug_class": "CDK4/6i", "year": 2017, "setting": "Metastatic", "endpoint": "PFS",
         "pdf": "VERZENIO_M2_Multi.pdf", "eff_page": 163, "cutoff": 65,
         "n_total": 713, "n_lt65": 453, "n_ge65": 260, "pct_ge65": 36.5, "pct_ge75": 10.0,
         "hr_lt65": 0.54, "lo_lt65": 0.42, "hi_lt65": 0.70, "hr_ge65": 0.60, "lo_ge65": 0.44, "hi_ge65": 0.83,
         "reports_ge75_eff": False, "fda_disagreed_safety": False},
        # 8. APHINITY (PERJETA_APHINITY_s118.pdf p.121, p.167)
        {"trial": "APHINITY", "drug": "Pertuzumab", "drug_class": "HER2-Targeted & PARPi", "year": 2017, "setting": "Early", "endpoint": "iDFS",
         "pdf": "PERJETA_APHINITY_s118.pdf", "eff_page": 121, "cutoff": 65,
         "n_total": 4804, "n_lt65": 4196, "n_ge65": 608, "pct_ge65": 12.7, "pct_ge75": 1.2,
         "hr_lt65": 0.85, "lo_lt65": 0.68, "hi_lt65": 1.05, "hr_ge65": 0.70, "lo_ge65": 0.41, "hi_ge65": 1.17,
         "reports_ge75_eff": False, "fda_disagreed_safety": False},
        # 9. MONARCH 3 (VERZENIO_M3_Multi.pdf p.79)
        {"trial": "MONARCH 3", "drug": "Abemaciclib", "drug_class": "CDK4/6i", "year": 2018, "setting": "Metastatic", "endpoint": "PFS",
         "pdf": "VERZENIO_M3_Multi.pdf", "eff_page": 79, "cutoff": 65,
         "n_total": 493, "n_lt65": 271, "n_ge65": 222, "pct_ge65": 45.0, "pct_ge75": 10.0,
         "hr_lt65": 0.489, "lo_lt65": 0.35, "hi_lt65": 0.68, "hr_ge65": 0.612, "lo_ge65": 0.41, "hi_ge65": 0.91,
         "reports_ge75_eff": False, "fda_disagreed_safety": False},
        # 10. MONALEESA-3 (KISQALI_M3_M7_s001.pdf p.29, p.135)
        {"trial": "MONALEESA-3", "drug": "Ribociclib", "drug_class": "CDK4/6i", "year": 2018, "setting": "Metastatic", "endpoint": "PFS",
         "pdf": "KISQALI_M3_M7_s001.pdf", "eff_page": 135, "cutoff": 65,
         "n_total": 726, "n_lt65": 387, "n_ge65": 339, "pct_ge65": 46.7, "pct_ge75": 14.0,
         "hr_lt65": 0.607, "lo_lt65": 0.454, "hi_lt65": 0.810, "hr_ge65": 0.597, "lo_ge65": 0.436, "hi_ge65": 0.818,
         "reports_ge75_eff": False, "fda_disagreed_safety": False},
        # 11. EMBRACA (TALZENNA_EMBRACA.pdf p.109)
        {"trial": "EMBRACA", "drug": "Talazoparib", "drug_class": "HER2-Targeted & PARPi", "year": 2018, "setting": "Metastatic", "endpoint": "PFS",
         "pdf": "TALZENNA_EMBRACA.pdf", "eff_page": 109, "cutoff": 65,
         "n_total": 431, "n_lt65": 394, "n_ge65": 37, "pct_ge65": 8.6, "pct_ge75": 4.0,
         "hr_lt65": embraca_lt65[0], "lo_lt65": embraca_lt65[1], "hi_lt65": embraca_lt65[2],
         "hr_ge65": 0.39, "lo_ge65": 0.13, "hi_ge65": 1.15,
         "reports_ge75_eff": False, "fda_disagreed_safety": False},
        # 12. SOLAR-1 (PIQRAY_SOLAR1.pdf p.112 — ONLY trial also reporting >=75 efficacy HR: 1.12 [0.54, 2.34] vs <75: 0.61 [0.46, 0.80]!)
        {"trial": "SOLAR-1", "drug": "Alpelisib", "drug_class": "PI3K/AKT/mTOR & SERD", "year": 2019, "setting": "Metastatic", "endpoint": "PFS",
         "pdf": "PIQRAY_SOLAR1.pdf", "eff_page": 112, "cutoff": 65,
         "n_total": 341, "n_lt65": 184, "n_ge65": 157, "pct_ge65": 46.0, "pct_ge75": 13.5,
         "hr_lt65": 0.62, "lo_lt65": 0.43, "hi_lt65": 0.89, "hr_ge65": 0.70, "lo_ge65": 0.47, "hi_ge65": 1.03,
         "reports_ge75_eff": True, "hr_ge75": 1.12, "lo_ge75": 0.54, "hi_ge75": 2.34, "hr_lt75": 0.61, "lo_lt75": 0.46, "hi_lt75": 0.80,
         "fda_disagreed_safety": False},
        # 13. HER2CLIMB (TUKYSA_HER2CLIMB.pdf p.135, p.204-205)
        {"trial": "HER2CLIMB", "drug": "Tucatinib", "drug_class": "HER2-Targeted & PARPi", "year": 2020, "setting": "Metastatic", "endpoint": "PFS",
         "pdf": "TUKYSA_HER2CLIMB.pdf", "eff_page": 135, "cutoff": 65,
         "n_total": 480, "n_lt65": 384, "n_ge65": 96, "pct_ge65": 20.0, "pct_ge75": 2.0,
         "hr_lt65": 0.54, "lo_lt65": 0.41, "hi_lt65": 0.72, "hr_ge65": 0.59, "lo_ge65": 0.32, "hi_ge65": 1.11,
         "reports_ge75_eff": False, "fda_disagreed_safety": True},
        # 14. EMERALD (ORSERDU_EMERALD.pdf p.129, p.158 — ITT primary; ESR1-mut sensitivity!)
        {"trial": "EMERALD", "drug": "Elacestrant", "drug_class": "PI3K/AKT/mTOR & SERD", "year": 2023, "setting": "Metastatic", "endpoint": "PFS",
         "pdf": "ORSERDU_EMERALD.pdf", "eff_page": 158, "cutoff": 65,
         "n_total": 478, "n_lt65": 263, "n_ge65": 215, "pct_ge65": 45.0, "pct_ge75": 18.0,
         "hr_lt65": 0.780, "lo_lt65": 0.574, "hi_lt65": 1.062, "hr_ge65": 0.548, "lo_ge65": 0.386, "hi_ge65": 0.773,
         "biomarker_hr_lt65": 0.572, "biomarker_lo_lt65": 0.363, "biomarker_hi_lt65": 0.898,
         "biomarker_hr_ge65": 0.499, "biomarker_lo_ge65": 0.295, "biomarker_hi_ge65": 0.831,
         "reports_ge75_eff": False, "fda_disagreed_safety": False},
        # 15. CAPItello-291 (TRUQAP_CAPItello291.pdf p.112, p.166 — ITT primary; PIK3CA/AKT1/PTEN-altered sensitivity!)
        {"trial": "CAPItello-291", "drug": "Capivasertib", "drug_class": "PI3K/AKT/mTOR & SERD", "year": 2023, "setting": "Metastatic", "endpoint": "PFS",
         "pdf": "TRUQAP_CAPItello291.pdf", "eff_page": 112, "cutoff": 65,
         "n_total": 708, "n_lt65": 491, "n_ge65": 217, "pct_ge65": 30.6, "pct_ge75": 7.1,
         "hr_lt65": 0.65, "lo_lt65": 0.54, "hi_lt65": 0.79, "hr_ge65": 0.65, "lo_ge65": 0.47, "hi_ge65": 0.90,
         "biomarker_hr_lt65": 0.58, "biomarker_lo_lt65": 0.43, "biomarker_hi_lt65": 0.79,
         "biomarker_hr_ge65": 0.53, "biomarker_lo_ge65": 0.33, "biomarker_hi_ge65": 0.86,
         "reports_ge75_eff": False, "fda_disagreed_safety": True},
        # 16. NATALEE (KISQALI_NATALEE_s018.pdf p.82, USPI 8.5)
        {"trial": "NATALEE", "drug": "Ribociclib", "drug_class": "CDK4/6i", "year": 2024, "setting": "Early", "endpoint": "iDFS",
         "pdf": "KISQALI_NATALEE_s018.pdf", "eff_page": 82, "cutoff": 65,
         "n_total": 5101, "n_lt65": 4328, "n_ge65": 773, "pct_ge65": 15.2, "pct_ge75": 2.4,
         "hr_lt65": natalee_lt65[0], "lo_lt65": natalee_lt65[1], "hi_lt65": natalee_lt65[2],
         "hr_ge65": 0.662, "lo_ge65": 0.444, "hi_ge65": 0.986,
         "reports_ge75_eff": False, "fda_disagreed_safety": False},
        # 17. INAVO120 (ITOVEBI_INAVO120.pdf p.105, p.109)
        {"trial": "INAVO120", "drug": "Inavolisib", "drug_class": "PI3K/AKT/mTOR & SERD", "year": 2024, "setting": "Metastatic", "endpoint": "PFS",
         "pdf": "ITOVEBI_INAVO120.pdf", "eff_page": 109, "cutoff": 65,
         "n_total": 325, "n_lt65": 266, "n_ge65": 59, "pct_ge65": 18.2, "pct_ge75": 3.7,
         "hr_lt65": 0.37, "lo_lt65": 0.26, "hi_lt65": 0.53, "hr_ge65": 0.80, "lo_ge65": 0.37, "hi_ge65": 1.71,
         "reports_ge75_eff": False, "fda_disagreed_safety": False},
        # 18. TROPION-Breast01 (DATROWAY_TB01.pdf p.149, p.202)
        {"trial": "TROPION-Breast01", "drug": "Datopotamab deruxtecan", "drug_class": "ADC", "year": 2025, "setting": "Metastatic", "endpoint": "PFS",
         "pdf": "DATROWAY_TB01.pdf", "eff_page": 149, "cutoff": 65,
         "n_total": 732, "n_lt65": 569, "n_ge65": 163, "pct_ge65": 22.3, "pct_ge75": 5.0,
         "hr_lt65": 0.64, "lo_lt65": 0.52, "hi_lt65": 0.79, "hr_ge65": 0.65, "lo_ge65": 0.43, "hi_ge65": 0.98,
         "reports_ge75_eff": False, "fda_disagreed_safety": True},
        # 19. EMBER-3 (INLURIYO_EMBER3.pdf p.152 — ESR1m-detected FDA-approved population)
        {"trial": "EMBER-3", "drug": "Imlunestrant", "drug_class": "PI3K/AKT/mTOR & SERD", "year": 2025, "setting": "Metastatic", "endpoint": "PFS",
         "pdf": "INLURIYO_EMBER3.pdf", "eff_page": 152, "cutoff": 65,
         "n_total": 256, "n_lt65": 169, "n_ge65": 87, "pct_ge65": 34.0, "pct_ge75": None,
         "hr_lt65": 0.61, "lo_lt65": 0.44, "hi_lt65": 0.86, "hr_ge65": 0.57, "lo_ge65": 0.34, "hi_ge65": 0.95,
         "reports_ge75_eff": False, "fda_disagreed_safety": False},
        # 20. ExteNET (NERLYNX_ExteNET_Multi.pdf p.104, p.129-130 — uses age 60 cutoff for efficacy; >=65 safety in USPI & p.130!)
        {"trial": "ExteNET", "drug": "Neratinib", "drug_class": "HER2-Targeted & PARPi", "year": 2017, "setting": "Early", "endpoint": "iDFS",
         "pdf": "NERLYNX_ExteNET_Multi.pdf", "eff_page": 104, "cutoff": 60,
         "n_total": 2840, "n_lt65": 2496, "n_ge65": 344, "pct_ge65": 344 / 2840 * 100.0, "pct_ge75": 1.8,
         "hr_lt65": iv_combine([(0.43, 0.14, 1.17), (0.71, 0.44, 1.15), (0.53, 0.29, 0.94)])[0],
         "lo_lt65": iv_combine([(0.43, 0.14, 1.17), (0.71, 0.44, 1.15), (0.53, 0.29, 0.94)])[1],
         "hi_lt65": iv_combine([(0.43, 0.14, 1.17), (0.71, 0.44, 1.15), (0.53, 0.29, 0.94)])[2],
         "hr_ge65": 0.93, "lo_ge65": 0.48, "hi_ge65": 1.76,
         "reports_ge75_eff": False, "fda_disagreed_safety": False},
        # 21. SOPHIA (MARGENZA_SOPHIA.pdf p.104, p.166 — uses age 60 cutoff for efficacy; >=65 safety p.166!)
        {"trial": "SOPHIA", "drug": "Margetuximab", "drug_class": "HER2-Targeted & PARPi", "year": 2020, "setting": "Metastatic", "endpoint": "PFS",
         "pdf": "MARGENZA_SOPHIA.pdf", "eff_page": 104, "cutoff": 60,
         "n_total": 536, "n_lt65": 429, "n_ge65": 107, "pct_ge65": 20.0, "pct_ge75": 4.0,
         "hr_lt65": 0.870, "lo_lt65": 0.655, "hi_lt65": 1.156, "hr_ge65": 0.577, "lo_ge65": 0.360, "hi_ge65": 0.923,
         "reports_ge75_eff": False, "fda_disagreed_safety": False},
    ]

    # 100% Breast-Cancer-Pure Age-Stratified Severe Toxicity Records (>=65 vs <65 yr, Experimental Arm + Control where reported)
    # Source: Official downloaded FDA Review PDFs (primary) + current OpenFDA USPI Section 8.5 (pure breast trials)
    toxicity_records = [
        # --- GRADE >=3 ADVERSE EVENTS (ALL-CAUSE, PURE BREAST CANCER TRIALS) ---
        {"endpoint": "grade3plus", "trial": "BOLERO-2", "drug": "Everolimus", "drug_class": "PI3K/AKT/mTOR & SERD", "source": "FDA Review p.157", "in_pdf": True,
         "n_ge65": 192, "e_ge65": 110, "n_lt65": 290, "e_lt65": 129,
         "ctrl_n_ge65": 80, "ctrl_e_ge65": 19, "ctrl_n_lt65": 158, "ctrl_e_lt65": 46},
        {"endpoint": "grade3plus", "trial": "PALOMA-2", "drug": "Palbociclib", "drug_class": "CDK4/6i", "source": "FDA Review p.167", "in_pdf": True,
         "n_ge65": 181, "e_ge65": 146, "n_lt65": 263, "e_lt65": 198,
         "ctrl_n_ge65": 81, "ctrl_e_ge65": 18, "ctrl_n_lt65": 141, "ctrl_e_lt65": 38},
        {"endpoint": "grade3plus", "trial": "MONALEESA-2", "drug": "Ribociclib", "drug_class": "CDK4/6i", "source": "FDA Review p.153", "in_pdf": True,
         "n_ge65": 150, "e_ge65": 130, "n_lt65": 184, "e_lt65": 141,
         "ctrl_n_ge65": 144, "ctrl_e_ge65": 56, "ctrl_n_lt65": 186, "ctrl_e_lt65": 52},
        {"endpoint": "grade3plus", "trial": "APHINITY", "drug": "Pertuzumab", "drug_class": "HER2-Targeted & PARPi", "source": "FDA Review p.167", "in_pdf": True,
         "n_ge65": 302, "e_ge65": 219, "n_lt65": 2062, "e_lt65": 1296,
         "ctrl_n_ge65": 293, "ctrl_e_ge65": 189, "ctrl_n_lt65": 2112, "ctrl_e_lt65": 1183},
        {"endpoint": "grade3plus", "trial": "SOPHIA", "drug": "Margetuximab", "drug_class": "HER2-Targeted & PARPi", "source": "FDA Review p.166-167 / USPI 8.5", "in_pdf": True,
         "n_ge65": 53, "e_ge65": round(53 * 0.56), "n_lt65": 213, "e_lt65": round(213 * 0.47)},
        {"endpoint": "grade3plus", "trial": "CAPItello-291", "drug": "Capivasertib", "drug_class": "PI3K/AKT/mTOR & SERD", "source": "FDA Review p.166 / USPI 8.5", "in_pdf": True,
         "n_ge65": 115, "e_ge65": round(115 * 0.57), "n_lt65": 240, "e_lt65": round(240 * 0.36)},
        {"endpoint": "grade3plus", "trial": "TROPION-Breast01", "drug": "Datopotamab deruxtecan", "drug_class": "ADC", "source": "FDA Review p.202", "in_pdf": True,
         "n_ge65": 91, "e_ge65": round(91 * 0.42), "n_lt65": 274, "e_lt65": round(274 * 0.33)},
        {"endpoint": "grade3plus", "trial": "HER2CLIMB-05", "drug": "Tucatinib", "drug_class": "HER2-Targeted & PARPi", "source": "OpenFDA USPI 8.5", "in_pdf": False,
         "n_ge65": 51, "e_ge65": round(51 * 0.57), "n_lt65": 275, "e_lt65": round(275 * 0.40)},
        {"endpoint": "grade3plus", "trial": "DESTINY-Breast11 (T-DXd+THP)", "drug": "Trastuzumab deruxtecan", "drug_class": "ADC", "source": "OpenFDA USPI 8.5", "in_pdf": False,
         "n_ge65": 38, "e_ge65": round(38 * 0.38), "n_lt65": 282, "e_lt65": round(282 * 0.30)},

        # --- SERIOUS ADVERSE EVENTS (SAEs, PURE BREAST CANCER TRIALS) ---
        {"endpoint": "sae", "trial": "BOLERO-2", "drug": "Everolimus", "drug_class": "PI3K/AKT/mTOR & SERD", "source": "FDA Review p.157", "in_pdf": True,
         "n_ge65": 192, "e_ge65": 62, "n_lt65": 290, "e_lt65": 67,
         "ctrl_n_ge65": 80, "ctrl_e_ge65": 9, "ctrl_n_lt65": 158, "ctrl_e_lt65": 24},
        {"endpoint": "sae", "trial": "PALOMA-2", "drug": "Palbociclib", "drug_class": "CDK4/6i", "source": "FDA Review p.167", "in_pdf": True,
         "n_ge65": 181, "e_ge65": 49, "n_lt65": 263, "e_lt65": 38,
         "ctrl_n_ge65": 81, "ctrl_e_ge65": 13, "ctrl_n_lt65": 141, "ctrl_e_lt65": 15},
        {"endpoint": "sae", "trial": "MONALEESA-2", "drug": "Ribociclib", "drug_class": "CDK4/6i", "source": "FDA Review p.153", "in_pdf": True,
         "n_ge65": 150, "e_ge65": 38, "n_lt65": 184, "e_lt65": 33,
         "ctrl_n_ge65": 144, "ctrl_e_ge65": 17, "ctrl_n_lt65": 186, "ctrl_e_lt65": 22},
        {"endpoint": "sae", "trial": "MONARCH 2", "drug": "Abemaciclib", "drug_class": "CDK4/6i", "source": "FDA Review p.199", "in_pdf": True,
         "n_ge65": 155, "e_ge65": 48, "n_lt65": 286, "e_lt65": 75},
        {"endpoint": "sae", "trial": "MONARCH 3", "drug": "Abemaciclib", "drug_class": "CDK4/6i", "source": "FDA Review p.103", "in_pdf": True,
         "n_ge65": 148, "e_ge65": 59, "n_lt65": 180, "e_lt65": 44},
        {"endpoint": "sae", "trial": "APHINITY", "drug": "Pertuzumab", "drug_class": "HER2-Targeted & PARPi", "source": "FDA Review p.167", "in_pdf": True,
         "n_ge65": 302, "e_ge65": 132, "n_lt65": 2062, "e_lt65": 560,
         "ctrl_n_ge65": 293, "ctrl_e_ge65": 106, "ctrl_n_lt65": 2112, "ctrl_e_lt65": 479},
        # ExteNET SAE excluded: the review states an age contrast of 9.9% versus 7.0%
        # without arm-specific counts. Previously assigned placebo rates of 8% and 6%
        # are not in the cited extract and are not used.
        {"endpoint": "sae", "trial": "HER2CLIMB", "drug": "Tucatinib", "drug_class": "HER2-Targeted & PARPi", "source": "FDA Review p.205 / USPI 8.5", "in_pdf": True,
         "n_ge65": 82, "e_ge65": round(82 * 0.34), "n_lt65": 322, "e_lt65": round(322 * 0.24)},
        {"endpoint": "sae", "trial": "TROPION-Breast01", "drug": "Datopotamab deruxtecan", "drug_class": "ADC", "source": "FDA Review p.202", "in_pdf": True,
         "n_ge65": 91, "e_ge65": round(91 * 0.25), "n_lt65": 274, "e_lt65": round(274 * 0.15)},
        {"endpoint": "sae", "trial": "NALA", "drug": "Neratinib", "drug_class": "HER2-Targeted & PARPi", "source": "OpenFDA USPI 8.5", "in_pdf": False,
         "n_ge65": 61, "e_ge65": round(61 * 0.36), "n_lt65": 242, "e_lt65": round(242 * 0.34)},
        {"endpoint": "sae", "trial": "ASCENT-04", "drug": "Sacituzumab govitecan", "drug_class": "ADC", "source": "OpenFDA USPI 8.5", "in_pdf": False,
         "n_ge65": 57, "e_ge65": round(57 * 0.31), "n_lt65": 164, "e_lt65": round(164 * 0.26)},

        # --- PERMANENT DISCONTINUATION DUE TO ADVERSE EVENTS (PURE BREAST CANCER TRIALS) ---
        {"endpoint": "discontinuation", "trial": "BOLERO-2", "drug": "Everolimus", "drug_class": "PI3K/AKT/mTOR & SERD", "source": "FDA Review p.157", "in_pdf": True,
         "n_ge65": 192, "e_ge65": 64, "n_lt65": 290, "e_lt65": 50,
         "ctrl_n_ge65": 80, "ctrl_e_ge65": 3, "ctrl_n_lt65": 158, "ctrl_e_lt65": 9},
        {"endpoint": "discontinuation", "trial": "PALOMA-2", "drug": "Palbociclib", "drug_class": "CDK4/6i", "source": "FDA Review p.167", "in_pdf": True,
         "n_ge65": 181, "e_ge65": 17, "n_lt65": 263, "e_lt65": 8,
         "ctrl_n_ge65": 81, "ctrl_e_ge65": 2, "ctrl_n_lt65": 141, "ctrl_e_lt65": 1},
        {"endpoint": "discontinuation", "trial": "ExteNET", "drug": "Neratinib", "drug_class": "HER2-Targeted & PARPi", "source": "FDA Review p.130 / USPI 8.5", "in_pdf": True,
         "n_ge65": 172, "e_ge65": round(172 * 0.448), "n_lt65": 1236, "e_lt65": round(1236 * 0.255),
         "ctrl_n_ge65": 172, "ctrl_e_ge65": round(172 * 0.064), "ctrl_n_lt65": 1236, "ctrl_e_lt65": round(1236 * 0.053)},
        {"endpoint": "discontinuation", "trial": "HER2CLIMB", "drug": "Tucatinib", "drug_class": "HER2-Targeted & PARPi", "source": "FDA Review p.205", "in_pdf": True,
         "n_ge65": 82, "e_ge65": round(82 * 0.10), "n_lt65": 322, "e_lt65": round(322 * 0.047)},
        {"endpoint": "discontinuation", "trial": "CAPItello-291", "drug": "Capivasertib", "drug_class": "PI3K/AKT/mTOR & SERD", "source": "FDA Review p.166 / USPI 8.5", "in_pdf": True,
         "n_ge65": 115, "e_ge65": round(115 * 0.23), "n_lt65": 240, "e_lt65": round(240 * 0.08)},
        {"endpoint": "discontinuation", "trial": "TROPiCS-02", "drug": "Sacituzumab govitecan", "drug_class": "ADC", "source": "OpenFDA USPI 8.5", "in_pdf": False,
         "n_ge65": 84, "e_ge65": round(84 * 0.14), "n_lt65": 238, "e_lt65": round(238 * 0.03)},
    ]
    return efficacy_trials, toxicity_records


def run_pillar3() -> dict:
    print("\n" + "=" * 80)
    print("PILLAR 3: FDA Drugs@FDA Age-Subgroup Efficacy vs Severe Toxicity Meta-Analysis")
    print("=" * 80)
    eff_trials, tox_records = get_fda_verbatim_trials()
    eff_trials = apply_verified_ge75(eff_trials)
    for r in tox_records:
        r["count_exact"] = (r["endpoint"], r["trial"]) not in RECONSTRUCTED_TOX_CELLS

    # A. Primary Efficacy Meta-Analysis: k=19 trials with exact <65 vs >=65 cutoff (N=19,966)
    eff65 = [t for t in eff_trials if t["cutoff"] == 65]
    eff_rows = []
    for t in eff_trials:
        l0, v0 = hr_log_var(t["hr_lt65"], t["lo_lt65"], t["hi_lt65"])
        l1, v1 = hr_log_var(t["hr_ge65"], t["lo_ge65"], t["hi_ge65"])
        lrhr = l1 - l0
        vrhr = v1 + v0
        se_r = math.sqrt(vrhr)
        row = dict(t)
        row["log_hr_lt65"], row["var_hr_lt65"] = l0, v0
        row["log_hr_ge65"], row["var_hr_ge65"] = l1, v1
        row["log_rhr"], row["var_rhr"] = lrhr, vrhr
        row["rhr"] = float(math.exp(lrhr))
        row["rhr_lo"] = float(math.exp(lrhr - 1.96 * se_r))
        row["rhr_hi"] = float(math.exp(lrhr + 1.96 * se_r))
        eff_rows.append(row)
    df_eff = pd.DataFrame(eff_rows)
    df_eff.to_csv(RES_DIR / "pillar3_fda_efficacy_trials.csv", index=False)

    df_e65 = df_eff[df_eff["cutoff"] == 65]
    meta_rhr_primary = reml_meta(df_e65["log_rhr"].values, df_e65["var_rhr"].values)
    meta_hr_lt65 = reml_meta(df_e65["log_hr_lt65"].values, df_e65["var_hr_lt65"].values)
    meta_hr_ge65 = reml_meta(df_e65["log_hr_ge65"].values, df_e65["var_hr_ge65"].values)

    # Sensitivity 1: Including the 2 age-60 cutoff trials (k=21, N=23,342)
    meta_rhr_all21 = reml_meta(df_eff["log_rhr"].values, df_eff["var_rhr"].values)

    # Sensitivity 1b: Strictly Phase III-only excluding pivotal Phase II HER2CLIMB
    df_e65_p3 = df_e65[df_e65["phase"] == "Phase III"]
    meta_rhr_p3_18 = reml_meta(df_e65_p3["log_rhr"].values, df_e65_p3["var_rhr"].values)
    meta_rhr_p3_18["n_randomized"] = int(df_e65_p3["n_total"].sum())
    df_eff_p3 = df_eff[df_eff["phase"] == "Phase III"]
    meta_rhr_p3_20 = reml_meta(df_eff_p3["log_rhr"].values, df_eff_p3["var_rhr"].values)
    meta_rhr_p3_20["n_randomized"] = int(df_eff_p3["n_total"].sum())

    # Sensitivity 2: Using biomarker-indicated populations for EMERALD (ESR1-mut) & CAPItello-291 (PIK3CA/AKT1/PTEN-altered)
    yi_bio, vi_bio = [], []
    for t in eff65:
        if "biomarker_hr_lt65" in t:
            l0, v0 = hr_log_var(t["biomarker_hr_lt65"], t["biomarker_lo_lt65"], t["biomarker_hi_lt65"])
            l1, v1 = hr_log_var(t["biomarker_hr_ge65"], t["biomarker_lo_ge65"], t["biomarker_hi_ge65"])
        else:
            l0, v0 = hr_log_var(t["hr_lt65"], t["lo_lt65"], t["hi_lt65"])
            l1, v1 = hr_log_var(t["hr_ge65"], t["lo_ge65"], t["hi_ge65"])
        yi_bio.append(l1 - l0)
        vi_bio.append(v1 + v0)
    meta_rhr_biomarker = reml_meta(np.array(yi_bio), np.array(vi_bio))

    # Sensitivity 3: By drug class & by setting (Metastatic vs Early)
    rhr_by_class = {}
    for cls, g in df_e65.groupby("drug_class"):
        rhr_by_class[cls] = reml_meta(g["log_rhr"].values, g["var_rhr"].values)
        rhr_by_class[cls]["n_patients"] = int(g["n_total"].sum())
    rhr_by_setting = {}
    for stg, g in df_e65.groupby("setting"):
        rhr_by_setting[stg] = reml_meta(g["log_rhr"].values, g["var_rhr"].values)
        rhr_by_setting[stg]["n_patients"] = int(g["n_total"].sum())

    # B. Severe Toxicity Meta-Analysis (>=65 vs <65 yr)
    tox_rows = []
    for r in tox_records:
        lrr, var, rr, (ci_l, ci_h) = rr_from_counts(r["e_ge65"], r["n_ge65"], r["e_lt65"], r["n_lt65"])
        rec = dict(r)
        rec["pct_ge65"] = float(r["e_ge65"] / r["n_ge65"] * 100)
        rec["pct_lt65"] = float(r["e_lt65"] / r["n_lt65"] * 100)
        rec["log_rr"], rec["var_rr"] = lrr, var
        rec["rr"], rec["rr_lo"], rec["rr_hi"] = float(rr), float(ci_l), float(ci_h)
        rd, vrd = rd_from_counts(r["e_ge65"], r["n_ge65"], r["e_lt65"], r["n_lt65"])
        rec["rd"] = rd
        rec["rd_pp"] = float(rd * 100.0)
        rec["var_rd"] = vrd
        # Control arm DiD if reported
        if "ctrl_n_ge65" in r:
            clrr, cvar, crr, (cci_l, cci_h) = rr_from_counts(r["ctrl_e_ge65"], r["ctrl_n_ge65"], r["ctrl_e_lt65"], r["ctrl_n_lt65"])
            rec["ctrl_rr"] = float(crr)
            rec["log_rrr"] = lrr - clrr
            rec["var_rrr"] = var + cvar
            rec["rrr"] = float(math.exp(rec["log_rrr"]))
        tox_rows.append(rec)
    df_tox = pd.DataFrame(tox_rows)
    df_tox.to_csv(RES_DIR / "pillar3_fda_toxicity_trials.csv", index=False)

    tox_meta = {}
    tox_meta_pdf_only = {}
    tox_meta_exact = {}
    tox_meta_phase3_only = {}
    tox_did = {}
    for ep in ["grade3plus", "sae", "discontinuation"]:
        sub = df_tox[df_tox["endpoint"] == ep]
        m = reml_meta(sub["log_rr"].values, sub["var_rr"].values)
        m_rd = reml_meta(sub["rd"].values, sub["var_rd"].values)
        rd_df = m_rd["k"] - 1
        rd_t = float(stats.t.ppf(0.975, rd_df))
        rd_est = m_rd["log_est"] * 100.0
        rd_se = m_rd["se_hksj"] * 100.0
        m["n_exp_total"] = int((sub["n_ge65"] + sub["n_lt65"]).sum())
        m["n_exp_ge65"] = int(sub["n_ge65"].sum())
        m["n_exp_lt65"] = int(sub["n_lt65"].sum())
        m["weighted_pct_ge65"] = float(sub["e_ge65"].sum() / sub["n_ge65"].sum() * 100)
        m["weighted_pct_lt65"] = float(sub["e_lt65"].sum() / sub["n_lt65"].sum() * 100)
        m["pooled_rd_pp"] = float(rd_est)
        m["pooled_rd_pp_ci"] = [float(rd_est - rd_t * rd_se), float(rd_est + rd_t * rd_se)]
        m["pooled_rd_pp_p"] = m_rd["p_hksj"]
        tox_meta[ep] = m

        # Sensitivity: FDA Review PDF-only subset (excluding USPI-only additions)
        sub_pdf = sub[sub["in_pdf"] == True]
        tox_meta_pdf_only[ep] = reml_meta(sub_pdf["log_rr"].values, sub_pdf["var_rr"].values)
        tox_meta_pdf_only[ep]["n_exp_total"] = int((sub_pdf["n_ge65"] + sub_pdf["n_lt65"]).sum())

        # Sensitivity: Phase III-only subset (excluding pivotal Phase II HER2CLIMB; note HER2CLIMB-05 is Phase III NCT05132582)
        sub_p3 = sub[sub["trial"] != "HER2CLIMB"]
        tox_meta_phase3_only[ep] = reml_meta(sub_p3["log_rr"].values, sub_p3["var_rr"].values)
        tox_meta_phase3_only[ep]["n_exp_total"] = int((sub_p3["n_ge65"] + sub_p3["n_lt65"]).sum())

        # Sensitivity: integer table counts only (percentage-reconstructed cells excluded)
        sub_ex = sub[sub["count_exact"] == True]
        if len(sub_ex) >= 2:
            m_ex = reml_meta(sub_ex["log_rr"].values, sub_ex["var_rr"].values)
            m_ex["k_exact"] = int(len(sub_ex))
            m_ex["n_exp_total"] = int((sub_ex["n_ge65"] + sub_ex["n_lt65"]).sum())
            tox_meta_exact[ep] = m_ex

        # Control-arm Difference-in-Differences (RRR + absolute excess risk difference DiD RD)
        sub_c = sub[sub["log_rrr"].notna()]
        if len(sub_c) >= 2:
            tox_did[ep] = reml_meta(sub_c["log_rrr"].values, sub_c["var_rrr"].values)
            ctrl_lrrs = [rr_from_counts(row["ctrl_e_ge65"], row["ctrl_n_ge65"], row["ctrl_e_lt65"], row["ctrl_n_lt65"])[0] for _, row in sub_c.iterrows()]
            ctrl_vars = [rr_from_counts(row["ctrl_e_ge65"], row["ctrl_n_ge65"], row["ctrl_e_lt65"], row["ctrl_n_lt65"])[1] for _, row in sub_c.iterrows()]
            tox_did[ep]["ctrl_rr_pooled"] = reml_meta(ctrl_lrrs, ctrl_vars)
            # Paired active-minus-control absolute excess risk difference (percentage points)
            did_rds, did_vrds = [], []
            for _, row in sub_c.iterrows():
                rd_e, v_e = rd_from_counts(row["e_ge65"], row["n_ge65"], row["e_lt65"], row["n_lt65"])
                rd_c, v_c = rd_from_counts(row["ctrl_e_ge65"], row["ctrl_n_ge65"], row["ctrl_e_lt65"], row["ctrl_n_lt65"])
                did_rds.append(rd_e - rd_c)
                did_vrds.append(v_e + v_c)
            m_did_rd = reml_meta(np.array(did_rds), np.array(did_vrds))
            t_drd = float(stats.t.ppf(0.975, len(did_rds) - 1))
            est_pp = m_did_rd["log_est"] * 100.0
            se_hksj_pp = m_did_rd["se_hksj"] * 100.0
            se_wald_pp = (math.log(m_did_rd["ci_wald_hi"]) - math.log(m_did_rd["ci_wald_lo"])) / (2.0 * 1.96) * 100.0
            tox_did[ep]["did_rd_pp"] = {
                "k": int(len(did_rds)),
                "est_pp": float(est_pp),
                "ci_hksj_pp": [float(est_pp - t_drd * se_hksj_pp), float(est_pp + t_drd * se_hksj_pp)],
                "p_hksj": m_did_rd["p_hksj"],
                "ci_wald_pp": [float(est_pp - 1.96 * se_wald_pp), float(est_pp + 1.96 * se_wald_pp)],
                "p_wald": m_did_rd["p_wald"],
            }

    # Drug-class toxicity summary (pooling Grade>=3 and SAE within each drug class where k>=2)
    tox_by_class = {}
    for ep in ["grade3plus", "sae"]:
        tox_by_class[ep] = {}
        for cls, g in df_tox[df_tox["endpoint"] == ep].groupby("drug_class"):
            if len(g) >= 2:
                tox_by_class[ep][cls] = reml_meta(g["log_rr"].values, g["var_rr"].values)
            else:
                row = g.iloc[0]
                tox_by_class[ep][cls] = {"k": 1, "est": float(row["rr"]), "ci_hksj_lo": float(row["rr_lo"]), "ci_hksj_hi": float(row["rr_hi"])}

    # Regulatory reporting audit across 21 official FDA Review PDFs (20 Phase III + 1 Phase II HER2CLIMB)
    reporting_audit = {
        "n_reviews_total": len(eff_trials),
        "n_phase3_reviews": int((df_eff["phase"] == "Phase III").sum()),
        "n_phase2_reviews": int((df_eff["phase"] == "Phase II").sum()),
        "phase2_trials": df_eff.loc[df_eff["phase"] == "Phase II", "trial"].tolist(),
        "n_randomized_total": int(df_eff["n_total"].sum()),
        "n_cutoff_65_eff": int((df_eff["cutoff"] == 65).sum()),
        "n_cutoff_60_eff": int((df_eff["cutoff"] == 60).sum()),
        "n_reports_ge75_eff": int(df_eff["reports_ge75_eff"].sum()),
        "n_missing_ge75_eff": int((~df_eff["reports_ge75_eff"]).sum()),
        "pct_missing_ge75_eff": float((1.0 - df_eff["reports_ge75_eff"].mean()) * 100),
        "ge75_efficacy_trials": df_eff.loc[df_eff["reports_ge75_eff"], "trial"].tolist(),
        "ge75_enrollment_primary_rule": "all-randomized integer counts (including exact sums of 75–84 and ≥85 demographic bands)",
        "n_integer_ge75_reviews": int(df_eff["ge75_in_primary_pool"].sum()),
        "n_integer_ge75_events": int(df_eff.loc[df_eff["ge75_in_primary_pool"], "n_ge75"].sum()),
        "n_integer_ge75_denom": int(df_eff.loc[df_eff["ge75_in_primary_pool"], "ge75_denom"].sum()),
        "emerald_ge75_signal": {
            "n_ge75": 86, "itt_hr_lt75": 0.642, "itt_ci_lt75": [0.498, 0.826],
            "itt_hr_ge75": 0.767, "itt_ci_ge75": [0.439, 1.330],
            "esr1_hr_ge75": 0.514, "esr1_ci_ge75": [0.193, 1.273],
        },
        "extenet_sae_excluded": (
            "ExteNET was omitted from the serious-adverse-event meta-analysis. The review states an age contrast "
            "of 9.9% versus 7.0% without arm-specific counts. Placebo rates of 8% and 6% used previously are not in the cited extract."
        ),
        "n_reports_arm_x_ge75_g3_table": 0,
        "pct_missing_ge75_g3_table": 100.0,
        "n_fda_disagreed_sponsor_safety": int(df_eff["fda_disagreed_safety"].sum()),
        "fda_disagreed_trials": df_eff[df_eff["fda_disagreed_safety"]]["trial"].tolist(),
        "solar1_ge75_signal": {
            "eff_hr_lt75": 0.61, "eff_ci_lt75": [0.46, 0.80],
            "eff_hr_ge75": 1.12, "eff_ci_ge75": [0.54, 2.34],
            "g34_hyperglycemia_lt65_pct": 31.7, "g34_hyperglycemia_ge65_pct": 44.5, "g34_hyperglycemia_ge75_pct": 53.0,
        },
        "inavo120_dose_mod_ge65_vs_lt65_pct": [79.0, 68.0],
        "enhertu_pan_tumor_uspi_sensitivity": {"n": 2233, "pct_ge65": 28.0, "pct_ge75": 6.0, "g34_ge65_pct": 56.0, "g34_lt65_pct": 49.0},
    }

    p3 = {
        "efficacy_primary_19trials": {
            "n_randomized": int(df_e65["n_total"].sum()),
            "n_ge65": int(df_e65["n_ge65"].sum()),
            "n_lt65": int(df_e65["n_lt65"].sum()),
            "pooled_rhr": meta_rhr_primary,
            "pooled_hr_lt65": meta_hr_lt65,
            "pooled_hr_ge65": meta_hr_ge65,
            "by_drug_class": rhr_by_class,
            "by_setting": rhr_by_setting,
        },
        "efficacy_sensitivities": {
            "all_21_including_age60": meta_rhr_all21,
            "phase3_only_18_age65": meta_rhr_p3_18,
            "phase3_only_20_all_cutoffs": meta_rhr_p3_20,
            "biomarker_indicated_19": meta_rhr_biomarker,
        },
        "toxicity_meta_primary": tox_meta,
        "toxicity_meta_pdf_only_sensitivity": tox_meta_pdf_only,
        "toxicity_meta_phase3_only_sensitivity": tox_meta_phase3_only,
        "toxicity_meta_exact_counts_only": tox_meta_exact,
        "toxicity_control_arm_did_rrr": tox_did,
        "toxicity_by_drug_class": tox_by_class,
        "reporting_audit": reporting_audit,
        "trial_level_efficacy": eff_rows,
        "trial_level_toxicity": tox_rows,
    }
    print(f"  Efficacy RHR (k={meta_rhr_primary['k']}, N={int(df_e65['n_total'].sum()):,}): {meta_rhr_primary['est']:.3f} (HKSJ 95% CI {meta_rhr_primary['ci_hksj_lo']:.3f}–{meta_rhr_primary['ci_hksj_hi']:.3f}, p={meta_rhr_primary['p_hksj']:.3f}, I2={meta_rhr_primary['I2_reml_pct']:.1f}%)")
    print(f"  Pooled HR <65: {meta_hr_lt65['est']:.3f} ({meta_hr_lt65['ci_hksj_lo']:.3f}–{meta_hr_lt65['ci_hksj_hi']:.3f}) vs >=65: {meta_hr_ge65['est']:.3f} ({meta_hr_ge65['ci_hksj_lo']:.3f}–{meta_hr_ge65['ci_hksj_hi']:.3f})")
    for ep in ["grade3plus", "sae", "discontinuation"]:
        m = tox_meta[ep]
        print(f"  Toxicity {ep:15s} (k={m['k']:2d}, N={m['n_exp_total']:,}): RR={m['est']:.3f} (HKSJ 95% CI {m['ci_hksj_lo']:.3f}–{m['ci_hksj_hi']:.3f}, p={m['p_hksj']:.4f}, I2={m['I2_reml_pct']:.1f}%)")
    for ep, m in tox_did.items():
        print(f"  Control-arm DiD RRR [{ep:15s}] (k={m['k']}): RRR={m['est']:.3f} (Wald CI {m['ci_wald_lo']:.3f}–{m['ci_wald_hi']:.3f}, p={m['p_wald']:.4f})")
    return p3


# =============================================================================
# PILLAR 2: GLOBAL & REGIONAL PPR / PMR ANCHORED TO WHO/IARC GLOBOCAN 2024 v1.1
# =============================================================================
def run_pillar2(ct_df: pd.DataFrame, p3: dict) -> dict:
    print("\n" + "=" * 80)
    print("PILLAR 2: WHO/IARC GLOBOCAN 2024 Participation-to-Prevalence Ratio (PPR/PMR)")
    print("=" * 80)
    glob = json.loads((RAW_DIR / "validation/globocan_2024_breast_age_strata.json").read_text())
    pop_by_label = {p["label"]: p for p in glob["populations"]}

    # 1. Extract ALL categorical >=65 & >=75 enrollment AND continuous Mean+-SD age from CT.gov 355 posted results
    with gzip.open(RAW_DIR / "primary/ctgov_phase3_breast_with_results.json.gz", "rt", encoding="utf-8") as f:
        res = json.load(f)

    ct_meta = ct_df.set_index("nctId")[["start_year", "region", "is_industry", "setting", "age_cap_85"]].to_dict("index")

    cat65_trials = []
    cat75_trials = []
    cont_trials = []

    for st in res:
        nct = st["nctId"]
        meta = ct_meta.get(nct, {})
        bm = st.get("baselineCharacteristicsModule") or {}
        groups = bm.get("groups") or []
        tot_gid = None
        for g in groups:
            if "total" in (g.get("title") or "").lower():
                tot_gid = g["id"]

        # Helper to extract total count for a category row
        def get_cat_val(c):
            vals = {}
            for mv in (c.get("measurements") or []):
                try:
                    vals[mv["groupId"]] = float(mv["value"])
                except Exception:
                    pass
            if tot_gid and tot_gid in vals:
                return vals[tot_gid]
            return sum(v for k, v in vals.items() if k != tot_gid)

        got65, got75, got_cont = False, False, False
        for m in (bm.get("measures") or []):
            mt = (m.get("title") or "").lower()
            if "age" not in mt or "stage" in mt:
                continue
            ptype = m.get("paramType", "")
            # Categorical age
            if ptype in ("COUNT_OF_PARTICIPANTS", "NUMBER") and not got65:
                cats = []
                for cl in (m.get("classes") or []):
                    for c in (cl.get("categories") or []):
                        lbl = (c.get("title") or cl.get("title") or "").strip()
                        if lbl:
                            cats.append((lbl, get_cat_val(c)))
                if not cats:
                    continue
                ll_all = [l.lower() for l, _ in cats]
                has_ge65_lbl = any(re.search(r"(?:>=|≥|>)\s*65|65\s*(?:to|-|–)\s*74|65\s*years?\s*and\s*over|65\s*and\s*older|65\+", l) for l in ll_all)
                has_lt65_lbl = any(re.search(r"<\s*65|<=?\s*64|18\s*(?:and|to|-|–)\s*6[45]|50\s*(?:to|-|–)\s*<?65|40\s*(?:to|-|–)\s*64", l) for l in ll_all)
                if has_ge65_lbl and has_lt65_lbl:
                    n_lt65 = n_65_74 = n_ge65 = n_ge75 = 0.0
                    has75 = False
                    for l, v in cats:
                        ll = l.lower()
                        if re.search(r"unknown|missing|not\s+report", ll):
                            continue
                        if re.search(r"(?:>=|≥|>)\s*75|75\s*(?:to|-|–)\s*84|(?:>=|≥)\s*85|75\+", ll):
                            n_ge75 += v
                            n_ge65 += v
                            has75 = True
                        elif re.search(r"65\s*(?:to|-|–)\s*<?\s*7[45]", ll):
                            n_65_74 += v
                            n_ge65 += v
                            has75 = True
                        elif re.search(r"(?:>=|≥|>)\s*65|65\+", ll):
                            n_ge65 += v
                        elif re.search(r"<=?\s*18|<\s*65|<=?\s*64|18\s*(?:and|to|-|–)\s*6[45]|<\s*50|<\s*45|<\s*40|50\s*(?:to|-|–)\s*<?\s*6[45]|40\s*(?:to|-|–)\s*64|18\s*(?:to|-|–)\s*49", ll):
                            n_lt65 += v
                    tot = n_lt65 + n_ge65
                    if tot >= 20:
                        cat65_trials.append({
                            "nctId": nct, "start_year": meta.get("start_year"), "region": meta.get("region"),
                            "is_industry": meta.get("is_industry"), "setting": meta.get("setting"),
                            "age_cap_85": meta.get("age_cap_85"), "n_total": int(round(tot)),
                            "n_ge65": int(round(n_ge65)), "pct_ge65": round(n_ge65 / tot * 100, 2),
                        })
                        got65 = True
                        if has75 and not got75:
                            cat75_trials.append({
                                "nctId": nct, "n_total": int(round(tot)),
                                "n_65_74": int(round(n_65_74)), "n_ge75": int(round(n_ge75)),
                                "pct_ge75": round(n_ge75 / tot * 100, 2),
                            })
                            got75 = True
            # Continuous age (MEAN + SD) for parametric normal sensitivity
            if ptype == "MEAN" and m.get("dispersionType") == "STANDARD_DEVIATION" and not got_cont:
                # Get total denom
                den_tot = None
                for d in (bm.get("denoms") or []):
                    if d.get("units", "").lower() == "participants":
                        c_map = {c["groupId"]: float(c["value"]) for c in (d.get("counts") or []) if c.get("value")}
                        den_tot = c_map.get(tot_gid) if (tot_gid and tot_gid in c_map) else sum(v for k, v in c_map.items() if k != tot_gid)
                # Get mean & SD for Total group (or pool across arms)
                for cl in (m.get("classes") or []):
                    for c in (cl.get("categories") or []):
                        ms = {mv["groupId"]: mv for mv in (c.get("measurements") or [])}
                        if tot_gid and tot_gid in ms and ms[tot_gid].get("value") and ms[tot_gid].get("spread"):
                            try:
                                mu = float(ms[tot_gid]["value"])
                                sd = float(ms[tot_gid]["spread"])
                                if 30 <= mu <= 85 and 2 <= sd <= 25 and den_tot and den_tot >= 20:
                                    p65 = float(1.0 - stats.norm.cdf((65.0 - mu) / sd))
                                    p75 = float(1.0 - stats.norm.cdf((75.0 - mu) / sd))
                                    cont_trials.append({
                                        "nctId": nct, "n_total": int(round(den_tot)),
                                        "mean_age": mu, "sd_age": sd,
                                        "est_ge65": p65 * den_tot, "est_ge75": p75 * den_tot,
                                        "est_pct_ge65": p65 * 100.0, "est_pct_ge75": p75 * 100.0,
                                        "start_year": meta.get("start_year"), "age_cap_85": meta.get("age_cap_85"),
                                    })
                                    got_cont = True
                            except Exception:
                                pass

    df_c65 = pd.DataFrame(cat65_trials)
    df_c75 = pd.DataFrame(cat75_trials)
    df_cont = pd.DataFrame(cont_trials)
    df_c65.to_csv(RES_DIR / "pillar2_ctgov_cat65_trials.csv", index=False)

    # Random-effects pooled enrollment share in CT.gov categorical trials
    ct65_pool = logit_prop_meta(df_c65["n_ge65"].values, df_c65["n_total"].values)
    # Stratified by explicit age cap vs no explicit age cap
    c65_cap = df_c65[df_c65["age_cap_85"] == True]
    c65_nocap = df_c65[df_c65["age_cap_85"] == False]
    ct65_by_cap = {
        "with_age_cap": logit_prop_meta(c65_cap["n_ge65"].values, c65_cap["n_total"].values) if len(c65_cap) >= 2 else None,
        "without_age_cap": logit_prop_meta(c65_nocap["n_ge65"].values, c65_nocap["n_total"].values) if len(c65_nocap) >= 2 else None,
    }
    # Stratified by era (pre-2017 vs post-2017)
    c65_pre = df_c65[df_c65["start_year"] <= 2017]
    c65_post = df_c65[df_c65["start_year"] >= 2018]
    ct65_by_era = {
        "pre_2017": logit_prop_meta(c65_pre["n_ge65"].values, c65_pre["n_total"].values) if len(c65_pre) >= 2 else None,
        "post_2017": logit_prop_meta(c65_post["n_ge65"].values, c65_post["n_total"].values) if len(c65_post) >= 2 else None,
    }

    # FDA Drugs@FDA enrollment shares.
    # ≥65 uses the randomized age split in every review.
    # ≥75 primary pool uses only reviews with an integer all-randomized count.
    fda_df = pd.DataFrame(p3["trial_level_efficacy"])
    fda65_pool = logit_prop_meta(fda_df["n_ge65"].values, fda_df["n_total"].values)
    fda_df_p3 = fda_df[fda_df["phase"] == "Phase III"]
    fda65_p3_pool = logit_prop_meta(fda_df_p3["n_ge65"].values, fda_df_p3["n_total"].values)
    fda75_primary = fda_df[fda_df["ge75_in_primary_pool"] == True].copy()
    fda75_pool = logit_prop_meta(fda75_primary["n_ge75"].values, fda75_primary["ge75_denom"].values)
    fda75_p3 = fda75_primary[fda75_primary["phase"] == "Phase III"].copy()
    fda75_p3_pool = logit_prop_meta(fda75_p3["n_ge75"].values, fda75_p3["ge75_denom"].values)
    fda75_stated = fda_df[fda_df["ge75_population"] == "randomized_stated_percent"].copy()
    fda75_stated_pool = None
    if len(fda75_stated) >= 2:
        fda75_stated_pool = logit_prop_meta(fda75_stated["n_ge75"].values, fda75_stated["ge75_denom"].values)
    elif len(fda75_stated) == 1:
        r0 = fda75_stated.iloc[0]
        fda75_stated_pool = {
            "k": 1, "trial": r0["trial"], "total_n": int(r0["ge75_denom"]),
            "total_events": int(r0["n_ge75"]), "stated_pct": float(r0["pct_ge75"]),
        }
    legacy = fda_df[fda_df["pct_ge75_legacy"].notna()].copy()
    legacy["n_ge75_legacy"] = (legacy["n_total"] * legacy["pct_ge75_legacy"] / 100.0).round()
    fda75_legacy_pool = logit_prop_meta(legacy["n_ge75_legacy"].values, legacy["n_total"].values)
    # Separate FDA Early vs Metastatic enrollment shares
    fda_met = fda_df[fda_df["setting"] == "Metastatic"]
    fda_ear = fda_df[fda_df["setting"] == "Early"]
    fda65_by_setting = {
        "Metastatic": logit_prop_meta(fda_met["n_ge65"].values, fda_met["n_total"].values),
        "Early": logit_prop_meta(fda_ear["n_ge65"].values, fda_ear["n_total"].values),
    }
    fda75_met = fda75_primary[fda75_primary["setting"] == "Metastatic"]
    fda75_ear = fda75_primary[fda75_primary["setting"] == "Early"]
    fda75_by_setting = {
        "Metastatic": logit_prop_meta(fda75_met["n_ge75"].values, fda75_met["ge75_denom"].values),
        "Early": logit_prop_meta(fda75_ear["n_ge75"].values, fda75_ear["ge75_denom"].values) if len(fda75_ear) >= 2 else {
            "k": int(len(fda75_ear)),
            "total_n": int(fda75_ear["ge75_denom"].sum()) if len(fda75_ear) else 0,
            "total_events": int(fda75_ear["n_ge75"].sum()) if len(fda75_ear) else 0,
            "weighted_pct": round(float(fda75_ear["n_ge75"].sum() / fda75_ear["ge75_denom"].sum() * 100), 2) if len(fda75_ear) else None,
            "reml_pct": round(float(fda75_ear["n_ge75"].sum() / fda75_ear["ge75_denom"].sum() * 100), 2) if len(fda75_ear) else None,
            "ci_lo_pct": None,
            "ci_hi_pct": None,
        },
    }

    # Compute exact PPR (incidence-anchored) & PMR (mortality-anchored) matrix across 6 WHO GLOBOCAN 2024 benchmarks
    benchmarks = ["World", "High income", "Northern America", "Europe", "Asia", "Eastern Asia", "Latin America and the Caribbean", "Africa"]
    ppr_matrix = []
    for b in benchmarks:
        gpop = pop_by_label[b]
        inc = gpop["incidence"]["shares"]
        mort = gpop["mortality"]["shares"]
        row = {
            "region": b,
            "inc_cases_all": gpop["incidence"]["all"]["cases"],
            "mort_cases_all": gpop["mortality"]["all"]["cases"],
            "inc_ge65_pct": float(inc["ge65_pct"]),
            "inc_65_74_pct": float(inc["65_74_pct"]),
            "inc_ge75_pct": float(inc["ge75_pct"]),
            "mort_ge65_pct": float(mort["ge65_pct"]),
            "mort_ge75_pct": float(mort["ge75_pct"]),
            # CT.gov categorical >=65 PPR & PMR (participant-weighted & REML)
            "ctgov_ppr_ge65_wt": float(ct65_pool["weighted_pct"] / inc["ge65_pct"]),
            "ctgov_ppr_ge65_reml": float(ct65_pool["reml_pct"] / inc["ge65_pct"]),
            "ctgov_ppr_ge65_ci": [float(ct65_pool["ci_lo_pct"] / inc["ge65_pct"]), float(ct65_pool["ci_hi_pct"] / inc["ge65_pct"])],
            "ctgov_pmr_ge65_wt": float(ct65_pool["weighted_pct"] / mort["ge65_pct"]),
            # FDA Pivotal 21-trial >=65 PPR & PMR
            "fda_ppr_ge65_wt": float(fda65_pool["weighted_pct"] / inc["ge65_pct"]),
            "fda_ppr_ge65_reml": float(fda65_pool["reml_pct"] / inc["ge65_pct"]),
            "fda_ppr_ge65_ci": [float(fda65_pool["ci_lo_pct"] / inc["ge65_pct"]), float(fda65_pool["ci_hi_pct"] / inc["ge65_pct"])],
            "fda_pmr_ge65_wt": float(fda65_pool["weighted_pct"] / mort["ge65_pct"]),
            # FDA Pivotal 11-trial integer >=75 PPR & PMR (plus Phase III-only k=10 sensitivity)
            "fda_ppr_ge75_wt": float(fda75_pool["weighted_pct"] / inc["ge75_pct"]),
            "fda_ppr_ge75_reml": float(fda75_pool["reml_pct"] / inc["ge75_pct"]),
            "fda_ppr_ge75_ci": [float(fda75_pool["ci_lo_pct"] / inc["ge75_pct"]), float(fda75_pool["ci_hi_pct"] / inc["ge75_pct"])],
            "fda_pmr_ge75_wt": float(fda75_pool["weighted_pct"] / mort["ge75_pct"]),
            "fda_pmr_ge75_reml": float(fda75_pool["reml_pct"] / mort["ge75_pct"]),
            "fda_ppr_ge75_p3_wt": float(fda75_p3_pool["weighted_pct"] / inc["ge75_pct"]),
            "fda_pmr_ge75_p3_wt": float(fda75_p3_pool["weighted_pct"] / mort["ge75_pct"]),
            # FDA Metastatic vs Early >=75 PPR
            "fda_met_ppr_ge75_wt": float(fda75_by_setting["Metastatic"]["weighted_pct"] / inc["ge75_pct"]),
            "fda_early_ppr_ge75_wt": float(fda75_by_setting["Early"]["weighted_pct"] / inc["ge75_pct"]),
        }
        ppr_matrix.append(row)
    pd.DataFrame(ppr_matrix).to_csv(RES_DIR / "pillar2_globocan_ppr_matrix.csv", index=False)

    # Regional geographic trial-footprint vs GLOBOCAN 2024 global incidence share
    world_inc = pop_by_label["World"]["incidence"]["all"]["cases"]
    known_loc = ct_df[ct_df["region"] != "Unknown"]
    geo_ppr = {}
    for g_lbl, col in [
        ("Northern America", "has_na"),
        ("Europe", "has_eu"),
        ("Asia", "has_ap"),
        ("Latin America and the Caribbean", "has_lac"),
        ("Africa", "has_afr"),
    ]:
        glob_share = pop_by_label[g_lbl]["incidence"]["all"]["cases"] / world_inc * 100.0
        trial_presence_pct = float(known_loc[col].mean() * 100.0)
        geo_ppr[g_lbl] = {
            "globocan_incidence_share_pct": round(glob_share, 2),
            "ctgov_trials_with_sites_n": int(known_loc[col].sum()),
            "ctgov_trials_with_sites_pct": round(trial_presence_pct, 2),
        }

    p2 = {
        "globocan_version": glob["source"],
        "globocan_release": glob["latest_release"],
        "ctgov_categorical_ge65": ct65_pool,
        "ctgov_categorical_ge65_by_cap": ct65_by_cap,
        "ctgov_categorical_ge65_by_era": ct65_by_era,
        "ctgov_categorical_ge75": {
            "k": int(len(df_c75)),
            "total_n": int(df_c75["n_total"].sum()) if len(df_c75) else 0,
            "total_ge75": int(df_c75["n_ge75"].sum()) if len(df_c75) else 0,
            "weighted_pct": round(float(df_c75["n_ge75"].sum() / df_c75["n_total"].sum() * 100), 2) if len(df_c75) else None,
        },
        "ctgov_continuous_sensitivity": {
            "k": int(len(df_cont)),
            "total_n": int(df_cont["n_total"].sum()) if len(df_cont) else 0,
            "weighted_mean_age": round(float(np.average(df_cont["mean_age"], weights=df_cont["n_total"])), 2) if len(df_cont) else None,
            "est_ge65_weighted_pct": round(float(df_cont["est_ge65"].sum() / df_cont["n_total"].sum() * 100), 2) if len(df_cont) else None,
            "est_ge75_weighted_pct": round(float(df_cont["est_ge75"].sum() / df_cont["n_total"].sum() * 100), 2) if len(df_cont) else None,
        },
        "fda_pivotal_ge65": fda65_pool,
        "fda_pivotal_ge65_phase3_only": fda65_p3_pool,
        "fda_pivotal_ge75": fda75_pool,
        "fda_pivotal_ge75_phase3_only": fda75_p3_pool,
        "fda_pivotal_ge75_stated_percent_not_pooled": fda75_stated_pool,
        "fda_pivotal_ge75_legacy_contaminated": fda75_legacy_pool,
        "fda_ge65_by_setting": fda65_by_setting,
        "fda_ge75_by_setting": fda75_by_setting,
        "ppr_matrix": ppr_matrix,
        "geographic_footprint": geo_ppr,
    }
    print(f"  CT.gov cat >=65 (k={ct65_pool['k']}, N={ct65_pool['total_n']:,}): weighted={ct65_pool['weighted_pct']:.2f}%, REML={ct65_pool['reml_pct']:.2f}% ({ct65_pool['ci_lo_pct']:.2f}–{ct65_pool['ci_hi_pct']:.2f}%)")
    print(f"  CT.gov cont sensitivity (k={p2['ctgov_continuous_sensitivity']['k']}, N={p2['ctgov_continuous_sensitivity']['total_n']:,}): mean age={p2['ctgov_continuous_sensitivity']['weighted_mean_age']}y, est >=65={p2['ctgov_continuous_sensitivity']['est_ge65_weighted_pct']}%, est >=75={p2['ctgov_continuous_sensitivity']['est_ge75_weighted_pct']}%")
    print(f"  FDA pivotal >=65 (k={fda65_pool['k']}, N={fda65_pool['total_n']:,}): weighted={fda65_pool['weighted_pct']:.2f}%, REML={fda65_pool['reml_pct']:.2f}% | Met={fda65_by_setting['Metastatic']['weighted_pct']:.2f}%, Early={fda65_by_setting['Early']['weighted_pct']:.2f}%")
    print(f"  FDA pivotal >=75 (k={fda75_pool['k']}, N={fda75_pool['total_n']:,}): weighted={fda75_pool['weighted_pct']:.2f}%, REML={fda75_pool['reml_pct']:.2f}% | Met={fda75_by_setting['Metastatic']['weighted_pct']:.2f}%, Early={fda75_by_setting['Early']['weighted_pct']:.2f}%")
    for r in ppr_matrix[:5]:
        print(f"    {r['region']:18s} | CT.gov PPR>=65={r['ctgov_ppr_ge65_wt']:.2f} | FDA PPR>=65={r['fda_ppr_ge65_wt']:.2f} | FDA PPR>=75={r['fda_ppr_ge75_wt']:.2f} | FDA PMR>=75={r['fda_pmr_ge75_wt']:.2f}")
    return p2


# =============================================================================
# PILLAR 4: TRI-COHORT REAL-WORLD ELIGIBILITY ATTRITION & RELAXATION SIMULATION
# =============================================================================
def run_pillar4() -> dict:
    print("\n" + "=" * 80)
    print("PILLAR 4: Tri-Cohort Real-World Eligibility Attrition & Relaxation Simulation")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # COHORT A: SCAN-B (Sweden, unselected population-based early BC)
    # Strictly deduplicated to single-patient curated Follow.up.cohort == True (n=6,660 unique patients; total unique patients=7,868 from 9,206 assays)
    # -------------------------------------------------------------------------
    sb_raw = pd.read_excel(RAW_DIR / "validation/scanb_staaf2022_clinical_MOESM2_ESM.xlsx", sheet_name="SCANB.9206")
    age_col = [c for c in sb_raw.columns if c.startswith("Age")][0]
    sb_n_raw = len(sb_raw)
    sb_n_unique = int(sb_raw["Patient"].nunique())
    sb = sb_raw[sb_raw["Follow.up.cohort"] == True].copy()
    assert len(sb) == sb["Patient"].nunique(), "SCAN-B Follow.up.cohort must be 1:1 unique patients!"
    sb["age_bin_hi"] = pd.to_numeric(sb[age_col], errors="coerce")
    # Note: Age bin 65 = 61–65 yr, 70 = 66–70 yr, 75 = 71–75 yr, 80 = 76–80 yr ...
    sb = sb[sb["age_bin_hi"].notna() & sb["OS_days"].notna() & (sb["OS_days"] > 0)].copy()
    sb["os_months"] = sb["OS_days"] / 30.4375
    sb["os_event"] = sb["OS_event"].astype(int)
    sb["age_band"] = np.where(sb["age_bin_hi"] <= 65, "≤65", np.where(sb["age_bin_hi"] <= 75, "66–75", "≥76"))
    # Baseline-only observable early-BC Phase III exclusions in SCAN-B (no post-diagnosis treatment variables!):
    # 1. Modal upper age cap >70 yr (bin >= 75, i.e., 71–100 yr) [sensitivity >75 yr: bin >= 80]
    # 2. Micro-invasive/in situ tumors (pT Tis/T1mi/T1a) routinely excluded from adjuvant Phase III systemic trials
    sb["excl_age70"] = sb["age_bin_hi"] >= 75   # 71–100 yr
    sb["excl_age75"] = sb["age_bin_hi"] >= 80   # 76–100 yr
    sb["excl_pt_micro"] = sb["pT"].isin(["Tis", "T1mi", "T1a"])
    sb["inelig_age70_or_micro"] = sb["excl_age70"] | sb["excl_pt_micro"]
    sb["inelig_age75_or_micro"] = sb["excl_age75"] | sb["excl_pt_micro"]

    # Export clean SCAN-B CSV for R survival cross-check
    sb["ln_pos"] = (sb["LN"] == 1).astype(float).fillna(0)
    sb["er_neg"] = (sb["ER"] == "Negative").astype(float)
    sb["her2_pos"] = (sb["HER2"] == "Positive").astype(float)
    sb["grade3"] = (sb["NHG"] == 3).astype(float).fillna(0)
    sb["age_66_75"] = (sb["age_band"] == "66–75").astype(int)
    sb["age_ge76"] = (sb["age_band"] == "≥76").astype(int)
    sb["age_gt70_int"] = sb["excl_age70"].astype(int)
    sb[["Patient", "age_bin_hi", "age_band", "os_months", "os_event", "ClinGroup", "LN", "NHG", "Size.mm",
        "ln_pos", "er_neg", "her2_pos", "grade3", "age_66_75", "age_ge76", "age_gt70_int",
        "excl_age70", "excl_age75", "excl_pt_micro", "inelig_age70_or_micro", "inelig_age75_or_micro"]].to_csv(
        RES_DIR / "pillar4_scanb_clean.csv", index=False
    )

    # Multivariable Cox OS in SCAN-B: (a) Full cohort age bands (66-75 & >=76 vs <=65), (b) Older cohort (>=66 yr): Excluded >70 vs Included 66-70 (adjusted for tumor biology, no collinear continuous age!)
    cph_sb_all = CoxPHFitter().fit(
        sb[["os_months", "os_event", "age_66_75", "age_ge76", "ln_pos", "er_neg", "her2_pos", "grade3"]],
        duration_col="os_months", event_col="os_event",
    )
    sb_old = sb[sb["age_bin_hi"] >= 70].copy()
    cph_sb_old = CoxPHFitter().fit(
        sb_old[["os_months", "os_event", "age_gt70_int", "ln_pos", "er_neg", "her2_pos", "grade3"]],
        duration_col="os_months", event_col="os_event",
    )

    # -------------------------------------------------------------------------
    # COHORT B: METABRIC (UK/Canada, n=2,509 unique patients; competing risks n=1,979)
    # -------------------------------------------------------------------------
    mb_p = pd.read_csv(RAW_DIR / "validation/brca_metabric_clinical_patient.tsv", sep="\t", comment="#")
    mb_s = pd.read_csv(RAW_DIR / "validation/brca_metabric_clinical_sample.tsv", sep="\t", comment="#")
    mb = mb_p.merge(mb_s, on="PATIENT_ID", how="left")
    mb_valid = mb[mb["AGE_AT_DIAGNOSIS"].notna()].copy()
    mb_valid["age_band"] = pd.cut(mb_valid["AGE_AT_DIAGNOSIS"], [0, 64.999, 74.999, 120], labels=["<65", "65–74", "≥75"]).astype(str)
    mb_valid["excl_age70"] = mb_valid["AGE_AT_DIAGNOSIS"] > 70.0
    mb_valid["excl_age75"] = mb_valid["AGE_AT_DIAGNOSIS"] >= 75.0
    mb_valid["excl_stage0_or_4"] = mb_valid["TUMOR_STAGE"].isin([0.0, 4.0])
    # Cause-specific vital status coding: 0=Living (censored), 1=Died of Disease (BC death), 2=Died of Other Causes (Competing non-cancer death)
    mb_surv = mb_valid[mb_valid["VITAL_STATUS"].notna() & mb_valid["OS_MONTHS"].notna() & (mb_valid["OS_MONTHS"] > 0)].copy()
    mb_surv["cr_status"] = mb_surv["VITAL_STATUS"].map({"Living": 0, "Died of Disease": 1, "Died of Other Causes": 2}).astype(int)
    mb_surv["os_event"] = (mb_surv["cr_status"] > 0).astype(int)
    mb_surv["inelig_age70"] = mb_surv["excl_age70"] | mb_surv["excl_stage0_or_4"]
    mb_surv["inelig_age75"] = mb_surv["excl_age75"] | mb_surv["excl_stage0_or_4"]
    mb_surv["stage_unknown"] = mb_surv["TUMOR_STAGE"].isna()
    # Unknown stage does not satisfy a stage restriction. The primary stage-restricted
    # fraction treats unknown stage as ineligible; the legacy flags above are the
    # upper bound in which unknown stage was allowed to pass.
    mb_surv["inelig_age70_stage_known"] = mb_surv["inelig_age70"] | mb_surv["stage_unknown"]
    mb_surv["inelig_age75_stage_known"] = mb_surv["inelig_age75"] | mb_surv["stage_unknown"]
    mb_surv["ln_pos"] = (mb_surv["LYMPH_NODES_EXAMINED_POSITIVE"].fillna(0) > 0).astype(float)
    mb_surv["er_neg"] = (mb_surv["ER_STATUS"] == "Negative").astype(float)
    mb_surv["her2_pos"] = (mb_surv["HER2_STATUS"] == "Positive").astype(float)
    mb_surv["age_65_74"] = (mb_surv["age_band"] == "65–74").astype(int)
    mb_surv["age_ge75"] = (mb_surv["age_band"] == "≥75").astype(int)
    mb_surv["age_gt70_int"] = mb_surv["excl_age70"].astype(int)

    mb_surv[[
        "PATIENT_ID", "AGE_AT_DIAGNOSIS", "age_band", "OS_MONTHS", "os_event", "cr_status",
        "TUMOR_STAGE", "ER_STATUS", "HER2_STATUS", "GRADE", "LYMPH_NODES_EXAMINED_POSITIVE",
        "ln_pos", "er_neg", "her2_pos", "age_65_74", "age_ge75", "age_gt70_int",
        "excl_age70", "excl_age75", "excl_stage0_or_4", "stage_unknown", "inelig_age70", "inelig_age75",
        "inelig_age70_stage_known", "inelig_age75_stage_known",
    ]].to_csv(RES_DIR / "pillar4_metabric_clean.csv", index=False)

    # Multivariable Cox OS in METABRIC: (a) Full cohort age bands (65-74 & >=75 vs <65), (b) Older cohort (>=65 yr): Excluded >70 vs Included 65-70 (adjusted for tumor biology!)
    cph_mb_all = CoxPHFitter().fit(
        mb_surv[["OS_MONTHS", "os_event", "age_65_74", "age_ge75", "ln_pos", "er_neg", "her2_pos"]],
        duration_col="OS_MONTHS", event_col="os_event",
    )
    mb_old = mb_surv[mb_surv["AGE_AT_DIAGNOSIS"] >= 65.0].copy()
    cph_mb_old = CoxPHFitter().fit(
        mb_old[["OS_MONTHS", "os_event", "age_gt70_int", "ln_pos", "er_neg", "her2_pos"]],
        duration_col="OS_MONTHS", event_col="os_event",
    )

    # -------------------------------------------------------------------------
    # COHORT C: MSK-CHORD 2024 (US, n=5,368 unique breast cancer patients)
    # STRICT ANTI-IMMORTAL-TIME BIAS ARCHITECTURE anchored at T0 = 0 (first sequencing date):
    #   - AGE_AT_T0 = CURRENT_AGE_DEID - OS_MONTHS / 12.0 (eliminates reverse-age survival bias!)
    #   - Baseline ECOG >= 2: worst ECOG with START_DATE <= 0 (sensitivity <= 30d)
    #   - Baseline CNS/Brain Metastasis: CNS/Brain site with START_DATE <= 0 (sensitivity <= 30d)
    #   - Prior / Multiple Malignancies: NUM_ICDO_DX > 1 (tumor registry multiple entries)
    #   - Male Sex: GENDER == "Male" (excluded in 68.0% of Phase III breast trials!)
    # -------------------------------------------------------------------------
    mc_p = pd.read_csv(RAW_DIR / "validation/msk_chord_2024_breast_clinical_patient.tsv", sep="\t", comment="#")
    mc_s = pd.read_csv(RAW_DIR / "validation/msk_chord_2024_breast_clinical_sample.tsv", sep="\t", low_memory=False)
    dx_tl = pd.read_csv(RAW_DIR / "validation/msk_chord_2024_breast_timeline_diagnosis.tsv.gz", sep="\t")
    ps = pd.read_csv(RAW_DIR / "validation/msk_chord_2024_breast_timeline_performance_status.tsv.gz", sep="\t")
    ts = pd.read_csv(RAW_DIR / "validation/msk_chord_2024_breast_timeline_tumor_sites.tsv.gz", sep="\t", low_memory=False)

    # First sample per patient for metastatic sample flag
    mc_s_first = mc_s.groupby("PATIENT_ID", as_index=False).agg(
        has_met_sample=("SAMPLE_TYPE", lambda x: (x == "Metastasis").any())
    )
    mc = mc_p.merge(mc_s_first, on="PATIENT_ID", how="left")
    dx_le0_s4 = set(dx_tl[(dx_tl["START_DATE"] <= 0) & (dx_tl["STAGE_CDM_DERIVED"] == "Stage 4")]["PATIENT_ID"])
    mc["base_dx_stage4_le0"] = mc["PATIENT_ID"].isin(dx_le0_s4).astype(int)
    mc["os_event"] = mc["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    mc["age_t0"] = mc["CURRENT_AGE_DEID"] - mc["OS_MONTHS"] / 12.0
    mc = mc[mc["age_t0"].notna() & mc["OS_MONTHS"].notna() & (mc["OS_MONTHS"] > 0)].copy()
    mc["age_band"] = pd.cut(mc["age_t0"], [0, 64.999, 74.999, 120], labels=["<65", "65–74", "≥75"]).astype(str)

    # Strict baseline (<= 0 days) AND grace-window (<= 30 days) ECOG >= 2
    ps_le0 = ps[ps["START_DATE"] <= 0].groupby("PATIENT_ID")["ECOG"].max()
    ps_le30 = ps[ps["START_DATE"] <= 30].groupby("PATIENT_ID")["ECOG"].max()
    mc["base_ecog_max_0d"] = mc["PATIENT_ID"].map(ps_le0)
    mc["base_ecog_max_30d"] = mc["PATIENT_ID"].map(ps_le30)
    mc["ecog_missing_0d"] = mc["base_ecog_max_0d"].isna()
    mc["ecog_missing_30d"] = mc["base_ecog_max_30d"].isna()
    # Upper-bound specification: a missing baseline ECOG is not counted as an exclusion.
    mc["excl_ecog2_0d"] = mc["base_ecog_max_0d"].fillna(-1) >= 2
    mc["excl_ecog2_30d"] = mc["base_ecog_max_30d"].fillna(-1) >= 2
    mc["excl_ecog_eq2_0d"] = mc["base_ecog_max_0d"] == 2
    mc["excl_ecog_ge3_0d"] = mc["base_ecog_max_0d"].fillna(-1) >= 3
    # Conservative specification: missing baseline ECOG counts as ineligible.
    mc["excl_ecog2_0d_missing_ineligible"] = mc["ecog_missing_0d"] | (mc["base_ecog_max_0d"] >= 2)

    # Strict baseline (<= 0 days) AND grace-window (<= 30 days) CNS/Brain Metastasis
    cns_ts = ts[ts["TUMOR_SITE"].astype(str).str.contains("CNS|Brain", case=False, na=False)]
    first_cns = cns_ts.groupby("PATIENT_ID")["START_DATE"].min()
    mc["first_cns_day"] = mc["PATIENT_ID"].map(first_cns)
    mc["excl_cns_0d"] = mc["first_cns_day"].notna() & (mc["first_cns_day"] <= 0)
    mc["excl_cns_30d"] = mc["first_cns_day"].notna() & (mc["first_cns_day"] <= 30)
    mc["post_t0_incident_cns"] = mc["first_cns_day"].notna() & (mc["first_cns_day"] > 0)

    # Other observable Phase III exclusion criteria
    mc["excl_age70"] = mc["age_t0"] > 70.0
    mc["excl_age75"] = mc["age_t0"] >= 75.0
    mc["excl_prior_malig"] = mc["NUM_ICDO_DX"].fillna(1) > 1
    mc["excl_male"] = mc["GENDER"] == "Male"
    # Highest-recorded stage and any metastatic sample are not baseline covariates.
    # They are retained only for a labeled sensitivity analysis.
    mc["is_stage4"] = (mc["STAGE_HIGHEST_RECORDED"] == "Stage 4") | (mc["has_met_sample"] == True)

    # Sequential Waterfall Attrition under Modal Phase III Criteria (Age>70, ECOG>=2 at T0, CNS at T0, Prior/Multiple Malignancy, Male Sex)
    # Plus Modernized No-Age-Cap Scenario (ECOG>=2, CNS, Prior/Multiple Malignancy, Male Sex)
    mc["inelig_modal_age70"] = mc["excl_age70"] | mc["excl_ecog2_0d"] | mc["excl_cns_0d"] | mc["excl_prior_malig"] | mc["excl_male"]
    mc["inelig_modal_age75"] = mc["excl_age75"] | mc["excl_ecog2_0d"] | mc["excl_cns_0d"] | mc["excl_prior_malig"] | mc["excl_male"]
    mc["inelig_no_age_cap"] = mc["excl_ecog2_0d"] | mc["excl_cns_0d"] | mc["excl_prior_malig"] | mc["excl_male"]
    mc["inelig_modal_30d_sens"] = mc["excl_age70"] | mc["excl_ecog2_30d"] | mc["excl_cns_30d"] | mc["excl_prior_malig"] | mc["excl_male"]

    mc[[
        "PATIENT_ID", "age_t0", "age_band", "GENDER", "OS_MONTHS", "os_event", "HR", "HER2", "is_stage4", "base_dx_stage4_le0",
        "excl_age70", "excl_age75", "excl_ecog2_0d", "excl_cns_0d", "excl_prior_malig", "excl_male",
        "inelig_modal_age70", "inelig_modal_age75", "inelig_no_age_cap", "inelig_modal_30d_sens",
    ]].to_csv(RES_DIR / "pillar4_mskchord_clean.csv", index=False)

    # Compute sequential waterfall table across age bands in MSK-CHORD
    waterfall_steps = [
        ("Starting Cohort", None),
        ("Age > 70 yr cap", "excl_age70"),
        ("Prior / Multiple Malignancy", "excl_prior_malig"),
        ("Baseline CNS Metastasis (≤T0)", "excl_cns_0d"),
        ("Baseline ECOG ≥ 2 (≤T0)", "excl_ecog2_0d"),
        ("Male Sex Exclusion", "excl_male"),
    ]
    msk_waterfall = {}
    for band in ["All", "<65", "65–74", "≥75", "≥65"]:
        sub = mc if band == "All" else (mc[mc["age_t0"] >= 65.0] if band == "≥65" else mc[mc["age_band"] == band])
        rem = pd.Series(True, index=sub.index)
        steps_out = []
        n0 = len(sub)
        for lbl, col in waterfall_steps:
            if col is None:
                steps_out.append({"step": lbl, "remaining_n": int(n0), "remaining_pct": 100.0, "step_excluded_n": 0, "step_excluded_pct": 0.0})
            else:
                newly_excl = rem & sub[col]
                rem = rem & (~sub[col])
                steps_out.append({
                    "step": lbl,
                    "remaining_n": int(rem.sum()),
                    "remaining_pct": round(float(rem.sum() / n0 * 100), 2) if n0 else 0.0,
                    "step_excluded_n": int(newly_excl.sum()),
                    "step_excluded_pct": round(float(newly_excl.sum() / n0 * 100), 2) if n0 else 0.0,
                    "marginal_prevalence_pct": round(float(sub[col].mean() * 100), 2) if n0 else 0.0,
                })
        msk_waterfall[band] = steps_out

    # Actionable Single-Criterion Relaxation Simulation in Older Adults (≥65 yr, n=1,450 in MSK-CHORD)
    # Starting from strict modal criteria (Age>70 + Prior Malig + CNS<=T0 + ECOG>=2<=T0 + Male)
    # Compute: (1) exact patients recovered by relaxing ONE rule at a time, (2) 24-month OS & median OS of newly recovered vs baseline-eligible!
    mc_old = mc[mc["age_t0"] >= 65.0].copy()
    mc_old["hr_pos"] = (mc_old["HR"] == "Yes").astype(float)
    mc_old["her2_pos"] = (mc_old["HER2"] == "Yes").astype(float)
    mc_old["stg4"] = mc_old["is_stage4"].astype(float)

    base_elig_mask = ~mc_old["inelig_modal_age70"]
    n_old = len(mc_old)
    kmf = KaplanMeierFitter()
    kmf.fit(mc_old.loc[base_elig_mask, "OS_MONTHS"], mc_old.loc[base_elig_mask, "os_event"])
    base_med_os = float(kmf.median_survival_time_) if not np.isinf(kmf.median_survival_time_) else None
    base_os24 = float(kmf.predict(24.0) * 100.0)
    base_os60 = float(kmf.predict(60.0) * 100.0)

    relax_scenarios = [
        ("Prespecified observable restrictions", base_elig_mask),
        ("Remove age cap only", ~mc_old["inelig_no_age_cap"]),
        ("Remove prior-malignancy exclusion only", ~(mc_old["excl_age70"] | mc_old["excl_ecog2_0d"] | mc_old["excl_cns_0d"] | mc_old["excl_male"])),
        ("Remove baseline CNS-site exclusion only", ~(mc_old["excl_age70"] | mc_old["excl_ecog2_0d"] | mc_old["excl_prior_malig"] | mc_old["excl_male"])),
        ("Allow ECOG 2 and retain ECOG 3 to 4", ~(mc_old["excl_age70"] | mc_old["excl_ecog_ge3_0d"] | mc_old["excl_cns_0d"] | mc_old["excl_prior_malig"] | mc_old["excl_male"])),
        ("Remove male-sex exclusion only", ~(mc_old["excl_age70"] | mc_old["excl_ecog2_0d"] | mc_old["excl_cns_0d"] | mc_old["excl_prior_malig"])),
        ("Remove age cap, prior malignancy, and male-sex exclusions", ~(mc_old["excl_ecog2_0d"] | mc_old["excl_cns_0d"])),
        ("Also remove baseline CNS-site exclusion", ~mc_old["excl_ecog2_0d"]),
    ]
    relax_table = []
    for label, mask in relax_scenarios:
        n_el = int(mask.sum())
        added_mask = mask & (~base_elig_mask)
        n_added = int(added_mask.sum())
        km_all = KaplanMeierFitter().fit(mc_old.loc[mask, "OS_MONTHS"], mc_old.loc[mask, "os_event"])
        os24_all = float(km_all.predict(24.0) * 100.0)
        os60_all = float(km_all.predict(60.0) * 100.0)
        os24_added = None
        if n_added >= 10:
            km_add = KaplanMeierFitter().fit(mc_old.loc[added_mask, "OS_MONTHS"], mc_old.loc[added_mask, "os_event"])
            os24_added = round(float(km_add.predict(24.0) * 100.0), 1)
        relax_table.append({
            "scenario": label,
            "eligible_n": n_el,
            "tef_pct": float(n_el / n_old * 100),
            "recovered_n": n_added,
            "recovered_pp": float(n_added / n_old * 100),
            "cohort_24m_os_pct": float(os24_all),
            "cohort_60m_os_pct": float(os60_all),
            "recovered_only_24m_os_pct": float(km_add.predict(24.0) * 100.0) if n_added >= 10 else None,
            "delta_24m_os_pp": float(os24_all - base_os24),
        })
    pd.DataFrame(relax_table).to_csv(RES_DIR / "pillar4_relaxation_simulation.csv", index=False)

    # Multivariable Cox OS in MSK-CHORD older adults (>=65 yr): Ineligible vs Eligible (both modal age70 and non-age implicit criteria!)
    mc_old["inelig_modal_int"] = mc_old["inelig_modal_age70"].astype(int)
    mc_old["inelig_imp_int"] = mc_old["inelig_no_age_cap"].astype(int)
    # Primary Cox models omit highest-recorded stage and any-time metastatic samples.
    # Those fields are not known at T0 and are fit only as a leakage sensitivity.
    cox_cols = ["OS_MONTHS", "os_event", "inelig_modal_int", "age_t0", "hr_pos", "her2_pos"]
    cph_mc_modal = CoxPHFitter().fit(mc_old[cox_cols], duration_col="OS_MONTHS", event_col="os_event")
    cph_mc_imp = CoxPHFitter().fit(
        mc_old[["OS_MONTHS", "os_event", "inelig_imp_int", "age_t0", "hr_pos", "her2_pos"]],
        duration_col="OS_MONTHS", event_col="os_event",
    )
    cph_mc_modal_stage = CoxPHFitter().fit(
        mc_old[["OS_MONTHS", "os_event", "inelig_modal_int", "age_t0", "hr_pos", "her2_pos", "stg4"]],
        duration_col="OS_MONTHS", event_col="os_event",
    )
    cph_mc_modal_base_s4 = CoxPHFitter().fit(
        mc_old[["OS_MONTHS", "os_event", "inelig_modal_int", "age_t0", "hr_pos", "her2_pos", "base_dx_stage4_le0"]],
        duration_col="OS_MONTHS", event_col="os_event",
    )
    cph_mc_modal_strata_hr = CoxPHFitter().fit(
        mc_old[["OS_MONTHS", "os_event", "inelig_modal_int", "age_t0", "hr_pos", "her2_pos"]],
        duration_col="OS_MONTHS", event_col="os_event", strata=["hr_pos"],
    )
    # Individual domain multivariable Cox HRs in MSK-CHORD >=65 yr
    mc_old["c_ecog"] = mc_old["excl_ecog2_0d"].astype(int)
    mc_old["c_cns"] = mc_old["excl_cns_0d"].astype(int)
    mc_old["c_malig"] = mc_old["excl_prior_malig"].astype(int)
    mc_old["c_age75"] = mc_old["excl_age75"].astype(int)
    cph_mc_doms = CoxPHFitter().fit(
        mc_old[["OS_MONTHS", "os_event", "c_age75", "c_ecog", "c_cns", "c_malig", "hr_pos", "her2_pos"]],
        duration_col="OS_MONTHS", event_col="os_event",
    )
    cph_mc_doms_base_s4 = CoxPHFitter().fit(
        mc_old[["OS_MONTHS", "os_event", "c_age75", "c_ecog", "c_cns", "c_malig", "hr_pos", "her2_pos", "base_dx_stage4_le0"]],
        duration_col="OS_MONTHS", event_col="os_event",
    )
    cph_mc_doms_strata_hr = CoxPHFitter().fit(
        mc_old[["OS_MONTHS", "os_event", "c_age75", "c_ecog", "c_cns", "c_malig", "hr_pos", "her2_pos"]],
        duration_col="OS_MONTHS", event_col="os_event", strata=["hr_pos"],
    )
    ph_test = proportional_hazard_test(cph_mc_doms, mc_old[["OS_MONTHS", "os_event", "c_age75", "c_ecog", "c_cns", "c_malig", "hr_pos", "her2_pos"]], time_transform="rank")
    ph_summary = {}
    for cov in ["c_age75", "c_ecog", "c_cns", "c_malig"]:
        ph_summary[cov] = float(ph_test.summary.loc[cov, "p"])

    # Time-split ECOG association when proportional hazards are doubtful.
    early = mc_old.copy()
    early["stop"] = np.minimum(early["OS_MONTHS"], 12.0)
    early["ev"] = np.where(early["OS_MONTHS"] <= 12.0, early["os_event"], 0)
    early = early[early["stop"] > 0]
    late = mc_old[mc_old["OS_MONTHS"] > 12.0].copy()
    late["start"] = 12.0
    cph_ecog_early = CoxPHFitter().fit(
        early[["stop", "ev", "c_ecog", "c_cns", "c_malig", "c_age75", "hr_pos", "her2_pos"]],
        duration_col="stop", event_col="ev",
    )
    cph_ecog_late = CoxPHFitter().fit(
        late[["start", "OS_MONTHS", "os_event", "c_ecog", "c_cns", "c_malig", "c_age75", "hr_pos", "her2_pos"]],
        duration_col="OS_MONTHS", event_col="os_event", entry_col="start",
    )
    # Landmark sensitivity at T0 + 1 month (30 days) in MSK-CHORD >=65 yr
    mc_lm = mc_old[mc_old["OS_MONTHS"] > 1.0].copy()
    mc_lm["os_lm"] = mc_lm["OS_MONTHS"] - 1.0
    mc_lm["inelig_30d_int"] = mc_lm["inelig_modal_30d_sens"].astype(int)
    cph_mc_lm = CoxPHFitter().fit(
        mc_lm[["os_lm", "os_event", "inelig_30d_int", "age_t0", "hr_pos", "her2_pos"]],
        duration_col="os_lm", event_col="os_event",
    )

    def extract_cox(cph, var):
        s = cph.summary.loc[var]
        return {
            "hr": float(s["exp(coef)"]),
            "ci_lo": float(s["exp(coef) lower 95%"]),
            "ci_hi": float(s["exp(coef) upper 95%"]),
            "p": float(s["p"]),
        }

    # Summarize all 3 cohorts cleanly
    def band_tef(df, band_col, elig_col):
        out = {}
        for b, g in df.groupby(band_col):
            out[str(b)] = {"n": int(len(g)), "eligible_n": int((~g[elig_col]).sum()), "tef_pct": round(float((~g[elig_col]).mean() * 100), 2)}
        out["All"] = {"n": int(len(df)), "eligible_n": int((~df[elig_col]).sum()), "tef_pct": round(float((~df[elig_col]).mean() * 100), 2)}
        return out

    # METABRIC competing death breakdown by age band
    mb_cr = {}
    for b, g in mb_surv.groupby("age_band"):
        n_all = len(g)
        d_bc = int((g["cr_status"] == 1).sum())
        d_oth = int((g["cr_status"] == 2).sum())
        d_tot = d_bc + d_oth
        mb_cr[str(b)] = {
            "n": int(n_all), "bc_deaths": d_bc, "other_deaths": d_oth, "living": int((g["cr_status"] == 0).sum()),
            "bc_death_pct": round(d_bc / n_all * 100, 2), "other_death_pct": round(d_oth / n_all * 100, 2),
            "non_cancer_share_of_deaths_pct": round(d_oth / d_tot * 100, 2) if d_tot else 0.0,
        }

    # Empirical eligibility: each patient is scored against the restrictions
    # actually used by each 2010–2025 Phase III trial, not against a synthetic
    # conjunction of all five flags.
    ct_flags = pd.read_csv(RES_DIR / "pillar1_ctgov_its_2010_2025.csv")
    flag_names = ["age_cap_70", "ecog_strict", "cns_brain", "prior_malig", "male_excluded"]
    for c in flag_names:
        if ct_flags[c].dtype == object:
            ct_flags[c] = ct_flags[c].astype(str).str.lower().isin(["true", "1"])
        else:
            ct_flags[c] = ct_flags[c].fillna(False).astype(bool)
    trial_flags = ct_flags[flag_names].to_numpy(dtype=bool)
    crit_prev = {
        name: {"n": int(trial_flags[:, i].sum()), "pct": round(float(trial_flags[:, i].mean() * 100), 1)}
        for i, name in enumerate(flag_names)
    }
    n_all_five = int(trial_flags.all(axis=1).sum())
    patient_traits = np.column_stack([
        (mc["age_t0"].to_numpy() > 70),
        mc["excl_ecog2_0d"].to_numpy(),
        mc["excl_cns_0d"].to_numpy(),
        mc["excl_prior_malig"].to_numpy(),
        mc["excl_male"].to_numpy(),
    ]).astype(bool)
    excluded_by_trial = np.any(patient_traits[:, None, :] & trial_flags[None, :, :], axis=2)
    excl_frac = excluded_by_trial.mean(axis=1)

    def frac_summary(mask: np.ndarray) -> dict:
        f = excl_frac[mask]
        return {
            "n": int(mask.sum()),
            "median_trials_excluding_pct": round(float(np.median(f) * 100), 1),
            "mean_trials_excluding_pct": round(float(np.mean(f) * 100), 1),
            "pct_excluded_from_at_least_half_of_trials": round(float((f >= 0.5).mean() * 100), 1),
        }

    empirical_by_band = {
        "<65": frac_summary((mc["age_band"] == "<65").to_numpy()),
        "65–74": frac_summary((mc["age_band"] == "65–74").to_numpy()),
        "≥75": frac_summary((mc["age_band"] == "≥75").to_numpy()),
        "≥65": frac_summary((mc["age_t0"] >= 65).to_numpy()),
        "All": frac_summary(np.ones(len(mc), dtype=bool)),
    }
    empirical_eligibility = {
        "n_trials": int(len(ct_flags)),
        "criterion_prevalence": crit_prev,
        "n_trials_all_five_flags": n_all_five,
        "pct_trials_all_five_flags": round(100.0 * n_all_five / len(ct_flags), 2),
        "by_age_band": empirical_by_band,
        "definition": (
            "For each patient, the share of 2010–2025 Phase III trials whose recorded restrictions "
            "the patient would fail. Missing baseline ECOG is not treated as ECOG ≥2."
        ),
    }

    otherwise_stage_ok = (~mb_surv["excl_age70"]) & (~mb_surv["excl_stage0_or_4"])
    metabric_stage_missing = {
        "n_stage_unknown": int(mb_surv["stage_unknown"].sum()),
        "n_otherwise_eligible_age70_known_stage_rule": int(otherwise_stage_ok.sum()),
        "n_unknown_stage_among_otherwise_eligible": int((otherwise_stage_ok & mb_surv["stage_unknown"]).sum()),
        "tef_age70_unknown_stage_ineligible": band_tef(mb_surv, "age_band", "inelig_age70_stage_known"),
    }

    mc["inelig_missing_ecog_as_ineligible"] = (
        mc["excl_age70"] | mc["excl_ecog2_0d_missing_ineligible"] | mc["excl_cns_0d"] | mc["excl_prior_malig"] | mc["excl_male"]
    )
    ecog_obs_old = mc[(mc["age_t0"] >= 65) & mc["base_ecog_max_0d"].notna()].copy()
    ecog_missingness = {
        "analytic_n": int(len(mc)),
        "missing_baseline_ecog_n": int(mc["ecog_missing_0d"].sum()),
        "missing_baseline_ecog_pct": round(float(mc["ecog_missing_0d"].mean() * 100), 1),
        "older_ge65_n": int((mc["age_t0"] >= 65).sum()),
        "older_missing_baseline_ecog_n": int(((mc["age_t0"] >= 65) & mc["ecog_missing_0d"]).sum()),
        "older_missing_baseline_ecog_pct": round(float(((mc["age_t0"] >= 65) & mc["ecog_missing_0d"]).sum() / (mc["age_t0"] >= 65).sum() * 100), 1),
        "tef_upper_bound_missing_ecog_eligible": band_tef(mc, "age_band", "inelig_modal_age70"),
        "tef_missing_ecog_ineligible": band_tef(mc, "age_band", "inelig_missing_ecog_as_ineligible"),
        "older_ge65_missing_ecog_ineligible_n": int((~mc.loc[mc["age_t0"] >= 65, "inelig_missing_ecog_as_ineligible"]).sum()),
        "older_ge65_missing_ecog_ineligible_tef_pct": round(float((~mc.loc[mc["age_t0"] >= 65, "inelig_missing_ecog_as_ineligible"]).mean() * 100), 2),
        "older_complete_case_n": int(len(ecog_obs_old)),
        "older_complete_case_tef_pct": round(float((~ecog_obs_old["inelig_modal_age70"]).mean() * 100), 2) if len(ecog_obs_old) else None,
    }

    rng = np.random.default_rng(20261214)
    os_m = mc_old["OS_MONTHS"].to_numpy(dtype=float)
    os_e = mc_old["os_event"].to_numpy(dtype=int)
    base_arr = (~mc_old["inelig_modal_age70"]).to_numpy()
    mod_arr = (~(mc_old["excl_ecog2_0d"] | mc_old["excl_cns_0d"])).to_numpy()
    n_boot = 1000
    tef_gains = np.empty(n_boot)
    os_deltas = np.empty(n_boot)
    n_old_b = len(mc_old)
    for b_i in range(n_boot):
        draw = rng.integers(0, n_old_b, n_old_b)
        b0 = base_arr[draw]
        b1 = mod_arr[draw]
        tef_gains[b_i] = (b1.mean() - b0.mean()) * 100.0
        os_deltas[b_i] = km_percent_at(os_m[draw][b1], os_e[draw][b1], 24.0) - km_percent_at(os_m[draw][b0], os_e[draw][b0], 24.0)
    obs_tef_gain = float((mod_arr.mean() - base_arr.mean()) * 100.0)
    obs_os_delta = float(km_percent_at(os_m[mod_arr], os_e[mod_arr], 24.0) - km_percent_at(os_m[base_arr], os_e[base_arr], 24.0))
    paired_bootstrap = {
        "n_boot": n_boot,
        "seed": 20261214,
        "contrast": "Removal of the age cap, prior-malignancy exclusion, and male-sex exclusion versus the prespecified observable restrictions",
        "tef_gain_pp": {
            "estimate": float(obs_tef_gain),
            "ci_lo": float(np.quantile(tef_gains, 0.025)),
            "ci_hi": float(np.quantile(tef_gains, 0.975)),
        },
        "delta_24m_os_pp": {
            "estimate": float(obs_os_delta),
            "ci_lo": float(np.quantile(os_deltas, 0.025)),
            "ci_hi": float(np.quantile(os_deltas, 0.975)),
        },
    }

    p4 = {
        "totals": {
            "raw_registry_records": int(sb_n_raw + len(mb) + len(mc_p)),
            "deduplicated_unique_patients": int(sb_n_unique + len(mb) + len(mc_p)),
            "analytic_survival_patients": int(len(sb) + len(mb_surv) + len(mc)),
        },
        "scanb": {
            "raw_assay_records": int(sb_n_raw),
            "unique_patients_all": int(sb_n_unique),
            "curated_followup_unique_n": int(len(sb)),
            "age_ge66_n": int((sb["age_bin_hi"] >= 70).sum()),
            "age_ge66_pct": round(float((sb["age_bin_hi"] >= 70).mean() * 100), 2),
            "age_ge76_n": int((sb["age_bin_hi"] >= 80).sum()),
            "age_ge76_pct": round(float((sb["age_bin_hi"] >= 80).mean() * 100), 2),
            "os_events": int(sb["os_event"].sum()),
            "tef_age70_or_micro_by_band": band_tef(sb, "age_band", "inelig_age70_or_micro"),
            "tef_age75_or_micro_by_band": band_tef(sb, "age_band", "inelig_age75_or_micro"),
            "cox_all_66_75_vs_le65": extract_cox(cph_sb_all, "age_66_75"),
            "cox_all_ge76_vs_le65": extract_cox(cph_sb_all, "age_ge76"),
            "older_ge66_cox_gt70_vs_66_70": extract_cox(cph_sb_old, "age_gt70_int"),
        },
        "metabric": {
            "unique_patients": int(len(mb)),
            "valid_age_n": int(len(mb_valid)),
            "competing_risk_analytic_n": int(len(mb_surv)),
            "age_ge65_n": int((mb_valid["AGE_AT_DIAGNOSIS"] >= 65).sum()),
            "age_ge65_pct": round(float((mb_valid["AGE_AT_DIAGNOSIS"] >= 65).mean() * 100), 2),
            "age_ge75_n": int((mb_valid["AGE_AT_DIAGNOSIS"] >= 75).sum()),
            "age_ge75_pct": round(float((mb_valid["AGE_AT_DIAGNOSIS"] >= 75).mean() * 100), 2),
            "tef_age70_stage_by_band": band_tef(mb_surv, "age_band", "inelig_age70"),
            "tef_age75_stage_by_band": band_tef(mb_surv, "age_band", "inelig_age75"),
            "stage_missingness": metabric_stage_missing,
            "competing_deaths_by_band": mb_cr,
            "cox_all_65_74_vs_lt65": extract_cox(cph_mb_all, "age_65_74"),
            "cox_all_ge75_vs_lt65": extract_cox(cph_mb_all, "age_ge75"),
            "older_ge65_cox_gt70_vs_65_70": extract_cox(cph_mb_old, "age_gt70_int"),
        },
        "msk_chord": {
            "unique_patients": int(len(mc_p)),
            "analytic_t0_n": int(len(mc)),
            "os_events": int(mc["os_event"].sum()),
            "age_t0_ge65_n": int((mc["age_t0"] >= 65).sum()),
            "age_t0_ge65_pct": round(float((mc["age_t0"] >= 65).mean() * 100), 2),
            "age_t0_ge75_n": int((mc["age_t0"] >= 75).sum()),
            "age_t0_ge75_pct": round(float((mc["age_t0"] >= 75).mean() * 100), 2),
            "anti_immortal_time_audit": {
                "cns_ever_summary_n": int((mc["CNS_BRAIN"] == "Yes").sum()),
                "cns_baseline_le0d_n": int(mc["excl_cns_0d"].sum()),
                "cns_post_t0_incident_n": int(mc["post_t0_incident_cns"].sum()),
                "cns_post_t0_share_pct": round(float(mc["post_t0_incident_cns"].sum() / (mc["excl_cns_0d"].sum() + mc["post_t0_incident_cns"].sum()) * 100), 1),
                "ecog_baseline_le0d_ge2_n": int(mc["excl_ecog2_0d"].sum()),
                "ecog_baseline_le30d_ge2_n": int(mc["excl_ecog2_30d"].sum()),
                "ecog_missing_0d_n": int(mc["ecog_missing_0d"].sum()),
                "current_age_living_vs_deceased_mean": [
                    round(float(mc[mc["os_event"] == 0]["CURRENT_AGE_DEID"].mean()), 2),
                    round(float(mc[mc["os_event"] == 1]["CURRENT_AGE_DEID"].mean()), 2),
                ],
                "age_t0_living_vs_deceased_mean": [
                    round(float(mc[mc["os_event"] == 0]["age_t0"].mean()), 2),
                    round(float(mc[mc["os_event"] == 1]["age_t0"].mean()), 2),
                ],
            },
            "tef_modal_age70_by_band": band_tef(mc, "age_band", "inelig_modal_age70"),
            "tef_modal_age75_by_band": band_tef(mc, "age_band", "inelig_modal_age75"),
            "tef_no_age_cap_by_band": band_tef(mc, "age_band", "inelig_no_age_cap"),
            "waterfall_by_band": msk_waterfall,
            "relaxation_simulation_ge65": relax_table,
            "older_ge65_cox_modal_inelig": extract_cox(cph_mc_modal, "inelig_modal_int"),
            "older_ge65_cox_modal_with_baseline_dx_stage4": extract_cox(cph_mc_modal_base_s4, "inelig_modal_int"),
            "older_ge65_cox_modal_strata_hr": extract_cox(cph_mc_modal_strata_hr, "inelig_modal_int"),
            "older_ge65_cox_modal_with_highest_stage": extract_cox(cph_mc_modal_stage, "inelig_modal_int"),
            "older_ge65_cox_implicit_inelig": extract_cox(cph_mc_imp, "inelig_imp_int"),
            "older_ge65_cox_landmark_30d": extract_cox(cph_mc_lm, "inelig_30d_int"),
            "older_ge65_cox_individual_domains": {
                "age_ge75": extract_cox(cph_mc_doms, "c_age75"),
                "ecog_ge2_t0": extract_cox(cph_mc_doms, "c_ecog"),
                "cns_t0": extract_cox(cph_mc_doms, "c_cns"),
                "prior_malig": extract_cox(cph_mc_doms, "c_malig"),
            },
            "older_ge65_cox_domains_with_baseline_dx_stage4": {
                "age_ge75": extract_cox(cph_mc_doms_base_s4, "c_age75"),
                "ecog_ge2_t0": extract_cox(cph_mc_doms_base_s4, "c_ecog"),
                "cns_t0": extract_cox(cph_mc_doms_base_s4, "c_cns"),
                "prior_malig": extract_cox(cph_mc_doms_base_s4, "c_malig"),
            },
            "older_ge65_cox_domains_strata_hr": {
                "age_ge75": extract_cox(cph_mc_doms_strata_hr, "c_age75"),
                "ecog_ge2_t0": extract_cox(cph_mc_doms_strata_hr, "c_ecog"),
                "cns_t0": extract_cox(cph_mc_doms_strata_hr, "c_cns"),
                "prior_malig": extract_cox(cph_mc_doms_strata_hr, "c_malig"),
            },
            "ecog_proportional_hazards": {
                "schoenfeld_p": ph_summary,
                "ecog_first_12_months": extract_cox(cph_ecog_early, "c_ecog"),
                "ecog_after_12_months": extract_cox(cph_ecog_late, "c_ecog"),
            },
            "empirical_eligibility": empirical_eligibility,
            "ecog_missingness": ecog_missingness,
            "paired_bootstrap_relaxation": paired_bootstrap,
        },
    }
    print(f"  Deduplicated tri-cohort: {p4['totals']['raw_registry_records']:,} raw records -> {p4['totals']['deduplicated_unique_patients']:,} unique patients ({p4['totals']['analytic_survival_patients']:,} analytic survival)")
    print(f"  SCAN-B (n={len(sb):,}): TEF age70/micro <=65={p4['scanb']['tef_age70_or_micro_by_band']['≤65']['tef_pct']}%, 66-75={p4['scanb']['tef_age70_or_micro_by_band']['66–75']['tef_pct']}%, >=76={p4['scanb']['tef_age70_or_micro_by_band']['≥76']['tef_pct']}% | Cox >=76 vs <=65={p4['scanb']['cox_all_ge76_vs_le65']} | Older >70 vs 66-70={p4['scanb']['older_ge66_cox_gt70_vs_66_70']}")
    print(f"  METABRIC (n={len(mb_surv):,}): Non-cancer death share <65={mb_cr['<65']['non_cancer_share_of_deaths_pct']}%, 65-74={mb_cr['65–74']['non_cancer_share_of_deaths_pct']}%, >=75={mb_cr['≥75']['non_cancer_share_of_deaths_pct']}% | Cox >=75 vs <65={p4['metabric']['cox_all_ge75_vs_lt65']} | Older >70 vs 65-70={p4['metabric']['older_ge65_cox_gt70_vs_65_70']}")
    print(f"  MSK-CHORD (n={len(mc):,}): Modal TEF <65={p4['msk_chord']['tef_modal_age70_by_band']['<65']['tef_pct']}%, 65-74={p4['msk_chord']['tef_modal_age70_by_band']['65–74']['tef_pct']}%, >=75={p4['msk_chord']['tef_modal_age70_by_band']['≥75']['tef_pct']}%")
    print(f"  MSK-CHORD Older >=65 Cox HR: modal={p4['msk_chord']['older_ge65_cox_modal_inelig']} | implicit-only={p4['msk_chord']['older_ge65_cox_implicit_inelig']} | domains={p4['msk_chord']['older_ge65_cox_individual_domains']}")
    for r in relax_table:
        print(f"    Relax [{r['scenario']:55s}]: TEF={r['tef_pct']:5.1f}% (+{r['recovered_n']:3d}, +{r['recovered_pp']:4.1f}pp) | 24m OS={r['cohort_24m_os_pct']:4.1f}% (delta={r['delta_24m_os_pp']:+5.2f}pp)")
    return p4


def write_raw_sha256():
    """Generate complete _WORK/06_verification/raw_data_sha256.json covering original + augmented raw files."""
    records = []
    for p in sorted(RAW_DIR.rglob("*")):
        if p.is_file() and not p.name.startswith(".") and "fda_reviews_txt" not in p.parts:
            rel = str(p.relative_to(RAW_DIR))
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for ch in iter(lambda: f.read(1 << 20), b""):
                    h.update(ch)
            records.append({"relative_path": rel, "bytes": p.stat().st_size, "sha256": h.hexdigest()})
    out = VER_DIR / "raw_data_sha256.json"
    out.write_text(json.dumps({"total_files": len(records), "total_bytes": sum(r["bytes"] for r in records), "files": records}, indent=2), encoding="utf-8")
    print(f"\nSaved {out.name}: {len(records)} raw files hashed ({sum(r['bytes'] for r in records)/1e6:.2f} MB).")


def main():
    p1, ct_df = run_pillar1()
    p3 = run_pillar3()
    p2 = run_pillar2(ct_df, p3)
    p4 = run_pillar4()
    write_raw_sha256()

    master = {
        "study": "Article 11 (B10) — Phase III Breast Cancer Older-Adult Representation Gap, FDA Efficacy-Toxicity Divergence & Real-World Extrapolation Audit",
        "pillar1_ctgov_audit": p1,
        "pillar2_globocan_ppr": p2,
        "pillar3_fda_meta_analysis": p3,
        "pillar4_real_world_simulation": p4,
    }
    out_p = RES_DIR / "master_results.json"
    out_p.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"\nSUCCESS: Wrote {out_p} ({out_p.stat().st_size/1e3:.1f} KB)")


if __name__ == "__main__":
    main()
