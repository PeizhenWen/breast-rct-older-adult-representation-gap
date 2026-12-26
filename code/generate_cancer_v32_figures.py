#!/usr/bin/env python3
"""
Article 11 (A11) — v3.2 Publication-Grade Vector Figure Generator for Cancer (ACS / Wiley)
Main Display Architecture (3F + 2T):
  Main:
    - Figure_1.pdf: ClinicalTrials.gov Phase III Eligibility Shifts (2010–2025 ITS & Western/Multiregional Exclusions)
    - Figure_2.pdf: Pivotal FDA Within-Trial Efficacy Parity (RHR, marking HER2CLIMB† Phase II) vs Experimental-Arm Severe Toxicity Escalation (RR)
    - Figure_3.pdf: Real-World Competing-Risk Mortality (METABRIC) & Actionable Eligibility Criterion-Relaxation Trade-Offs (MSK-CHORD)
  Supplementary (embedded at 300 DPI in Supplementary_Material.docx):
    - Figure_S1.pdf/.png: Older-Adult Trial Share vs WHO/IARC GLOBOCAN 2024 v1.1 (k=11 verbatim integer >=75 pool) & Regional PPR/PMR Heatmap
    - Figure_S2.pdf/.png: FDA Efficacy RHR Funnel Diagnostics & Active-vs-Control Arm Toxicity Forest Contrast (with HKSJ 95% CIs)
    - Figure_S3.pdf/.png: SCAN-B Unselected Population-Based OS & MSK-CHORD Baseline T0 CNS Immortal-Time Bias Audit
    - Figure_S4.pdf/.png: MSK-CHORD Older-Adult Composite Five-Restriction Attrition Cascade & Multivariable Domain OS Predictors

Standards:
  - Exact journal full width: 170.0 mm (6.692913 in)
  - 100% TrueType Times New Roman (pdf.fonttype = 42, Type 3 = 0), zero background gridlines
  - Single-pass Decimal ROUND_HALF_UP from full-precision unrounded floats
  - Italic P for statistical p-values (AMA / Cancer house convention), Unicode minus (−) and multiplication (×)
"""
import json
import math
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "axes.grid": False,
    "font.size": 7.2,
    "axes.titlesize": 7.9,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.2,
    "axes.labelweight": "bold",
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "axes.unicode_minus": True,
})

BASE_DIR = Path(__file__).resolve().parents[2]
RES_DIR = BASE_DIR / "_WORK/03_results"
FIG_DIR = BASE_DIR / "_WORK/04_figures"
PREV_DIR = FIG_DIR / "v32_previews"
for d in [FIG_DIR, PREV_DIR]:
    d.mkdir(parents=True, exist_ok=True)

W_IN = 170.0 / 25.4  # Exact 170.0 mm

# Colorblind-safe clinical journal palette
C_NAVY = "#1B4F72"
C_BLUE = "#2E86AB"
C_CRIM = "#C0392B"
C_AMBER = "#D97706"
C_TEAL = "#2A9D8F"
C_SLATE = "#5C6B73"
C_PURP = "#6C5B7B"

M = json.loads((RES_DIR / "master_results.json").read_text(encoding="utf-8"))


def rhu(val: float, nd: int = 2) -> str:
    q = Decimal("1") if nd == 0 else Decimal("1." + "0" * nd)
    return str(Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP))


def fmt_signed(val: float, nd: int = 1) -> str:
    s = rhu(abs(val), nd)
    return f"+{s}" if val >= 0 else f"\u2212{s}"


def fmt_p(p: float, nd: int = 3) -> str:
    if p < 0.001:
        return r"$\mathit{P}$ < 0.001"
    if p >= 0.01 and nd == 2:
        return rf"$\mathit{{P}}$ = {rhu(p, 2)}"
    return rf"$\mathit{{P}}$ = {rhu(p, nd)}"


def save_fig(fig, stem: str):
    pdf_work = FIG_DIR / f"{stem}.pdf"
    png_prev = PREV_DIR / f"{stem}.png"
    fig.savefig(pdf_work, format="pdf", dpi=300)
    fig.savefig(png_prev, format="png", dpi=300)
    plt.close(fig)
    print(f"  Saved {pdf_work.name} ({pdf_work.stat().st_size:,} B) & {png_prev.name}")


# =============================================================================
# MAIN FIGURE 1: Geographic Divergence in Explicit Upper Age Caps & Concurrent Implicit Exclusions
# =============================================================================
def make_fig1():
    ann = pd.read_csv(RES_DIR / "pillar1_annual_its_2010_2025.csv")
    wm = M["pillar1_ctgov_audit"]["its_window_2010_2025"]["era_comparisons"]["western_multiregional"]["metrics"]
    its = M["r_crosscheck"]["its_newey_west"]

    fig = plt.figure(figsize=(W_IN, 4.50))

    # Panel A: Interrupted Time Series (2010–2025)
    ax = fig.add_axes([0.085, 0.23, 0.405, 0.69])
    yrs = ann["year"].values
    ax.axvline(2017.5, color=C_SLATE, linestyle="--", linewidth=0.9, zorder=1)
    ax.text(2010.35, 113.5, "ASCO\u2013Friends\n2017 guidance", fontsize=6.2, color=C_SLATE, va="top", ha="left")

    for col, color, marker, label in [
        ("ap_age_cap_pct", C_AMBER, "s", "Asia-Pacific (n = 330)"),
        ("all_age_cap_pct", C_SLATE, "^", "Global aggregate (n = 919)"),
        ("wm_age_cap_pct", C_NAVY, "o", "Western/Multiregional (n = 486)"),
    ]:
        y = ann[col].values
        ax.plot(yrs, y, marker=marker, markersize=3.2, linewidth=0.95, alpha=0.55, color=color, linestyle=":")
        for seg_mask in [yrs <= 2017, yrs >= 2018]:
            xs, ys = yrs[seg_mask], y[seg_mask]
            coef = np.polyfit(xs, ys, 1)
            ax.plot(xs, np.polyval(coef, xs), color=color, linewidth=1.8, label=label if seg_mask[0] else None)

    wm_lvl = its["wm_age_cap_pct"]["level_change_2018"]
    wm_p = its["wm_age_cap_pct"]["level_change_p"]
    ap_sl = its["ap_age_cap_pct"]["slope_change_per_yr"]
    ap_p = its["ap_age_cap_pct"]["slope_change_p"]

    ax.annotate(
        f"Western 2018 level:\n\u2212{rhu(abs(wm_lvl), 1)} pp ({fmt_p(wm_p, 3)})",
        xy=(2018.3, 12.2), xytext=(2019.9, 25.0),
        fontsize=6.1, color=C_NAVY, fontweight="bold", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8),
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92),
    )
    ax.annotate(
        f"Asia-Pacific slope change:\n\u2212{rhu(abs(ap_sl), 1)} pp/yr ({fmt_p(ap_p, 3)})",
        xy=(2023.4, 71.0), xytext=(2018.0, 102.0),
        fontsize=6.1, color="#9A5300", fontweight="bold", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color="#9A5300", lw=0.8),
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92),
    )

    ax.set_xlim(2009.5, 2025.6)
    ax.set_ylim(0, 116)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks([2010, 2013, 2016, 2019, 2022, 2025])
    ax.set_xlabel("Trial Start Year")
    ax.set_ylabel("Trials With Upper Age Cap \u226485 yr (%)")
    ax.set_title("A  Explicit Upper Age Caps (2010\u20132025)", loc="left", pad=6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, frameon=True,
              facecolor="white", edgecolor="#D0D7DE", fontsize=6.1, handlelength=1.6, columnspacing=0.9)
    ax.grid(False)

    # Panel B: Pre- vs Post-2017 Shifts in Western & Multiregional Trials
    ax2 = fig.add_axes([0.675, 0.23, 0.305, 0.69])
    dom_specs = [
        ("Explicit Age Cap (\u226485 yr)", "age_cap_85"),
        ("Prior Malignancy", "prior_malig"),
        ("Strict ECOG 0\u20131", "ecog_strict"),
        ("Pulmonary / ILD", "pulmonary_ild"),
        ("HIV / HBV / HCV", "infection_hiv_hbv"),
        ("CNS / Brain Mets", "cns_brain"),
        ("Broad Implicit (\u22655 dom.)", "broad_implicit_5plus"),
        ("Cardiac / LVEF / QTc", "cardiac"),
    ]
    y_pos = np.arange(len(dom_specs))
    h = 0.35
    pre_vals = [wm[k]["pre_pct"] for _, k in dom_specs]
    post_vals = [wm[k]["post_pct"] for _, k in dom_specs]

    ax2.barh(y_pos + h / 2, pre_vals, height=h, color="#9EB8C9")
    bar_cols = [C_TEAL if wm[k]["diff_pp"] < 0 else C_CRIM for _, k in dom_specs]
    ax2.barh(y_pos - h / 2, post_vals, height=h, color=bar_cols)

    for i, (_, k) in enumerate(dom_specs):
        d = wm[k]["diff_pp"]
        pv = wm[k]["fisher_p"]
        star = "**" if pv < 0.01 else ("*" if pv < 0.05 else "")
        mx = max(pre_vals[i], post_vals[i])
        txt_col = C_TEAL if d < 0 else (C_CRIM if pv < 0.05 else C_SLATE)
        ax2.text(mx + 1.3, y_pos[i], f"{fmt_signed(d, 1)} pp{star}", va="center", ha="left",
                 fontsize=6.2, color=txt_col, fontweight="bold" if star else "normal")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for lbl, _ in dom_specs], fontsize=6.4)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 68)
    ax2.set_xticks([0, 20, 40, 60])
    ax2.set_xlabel("Trial Prevalence (%)")
    ax2.set_title("B  Western/Multiregional Exclusions", loc="left", pad=6)
    ax2.grid(False)

    handles = [
        Patch(facecolor="#9EB8C9", label="2010\u20132017 (n = 244)"),
        Patch(facecolor=C_TEAL, label="2018\u20132025 (Declined)"),
        Patch(facecolor=C_CRIM, label="2018\u20132025 (Increased)"),
    ]
    ax2.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.42, -0.17), ncol=2, frameon=True,
               facecolor="white", edgecolor="#D0D7DE", fontsize=6.1, handlelength=1.2, columnspacing=0.8)

    save_fig(fig, "Figure_1")


# =============================================================================
# MAIN FIGURE 2: FDA Efficacy RHR vs Experimental-Arm Severe Toxicity RR
# =============================================================================
def make_fig2():
    p3 = M["pillar3_fda_meta_analysis"]
    eff = [t for t in p3["trial_level_efficacy"] if t["cutoff"] == 65]
    cls_order = ["CDK4/6i", "PI3K/AKT/mTOR & SERD", "HER2-Targeted & PARPi", "ADC"]
    eff.sort(key=lambda x: (cls_order.index(x["drug_class"]), x["year"], x["trial"]))
    rhr_pool = p3["efficacy_primary_19trials"]["pooled_rhr"]
    rhr_p3 = p3["efficacy_sensitivities"]["phase3_only_18_age65"]

    fig = plt.figure(figsize=(W_IN, 7.15))

    # Panel A: Within-Trial Efficacy RHR
    ax = fig.add_axes([0.200, 0.165, 0.275, 0.775])
    cls_colors = {"CDK4/6i": C_NAVY, "PI3K/AKT/mTOR & SERD": C_BLUE, "HER2-Targeted & PARPi": C_TEAL, "ADC": C_PURP}
    y_coords, labels = [], []
    y_cur = 0
    for t in eff:
        y_coords.append(y_cur)
        tag = "\u2020" if t["phase"] == "Phase II" else ""
        labels.append(f"{t['trial']}{tag} ({t['year']})")
        c = cls_colors[t["drug_class"]]
        ax.plot([t["rhr_lo"], t["rhr_hi"]], [y_cur, y_cur], color=c, linewidth=1.1, zorder=2)
        ax.plot(t["rhr"], y_cur, "s", color=c, markersize=3.8, zorder=3)
        y_cur += 1

    y_pool = y_cur + 0.85
    ax.axhline(y_cur - 0.15, color="#B0BCC4", linewidth=0.6)
    diamond_x = [rhr_pool["ci_hksj_lo"], rhr_pool["est"], rhr_pool["ci_hksj_hi"], rhr_pool["est"]]
    diamond_y = [y_pool, y_pool - 0.35, y_pool, y_pool + 0.35]
    ax.fill(diamond_x, diamond_y, color=C_NAVY, zorder=4)
    ax.axvline(1.0, color=C_SLATE, linestyle="--", linewidth=0.9, zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(0.17, 5.6)
    assert all(ax.get_xlim()[0] < t["rhr_lo"] <= t["rhr"] <= t["rhr_hi"] < ax.get_xlim()[1] for t in eff)
    ax.set_xticks([0.25, 0.5, 1.0, 2.0, 4.0])
    ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.set_xticklabels(["0.25", "0.5", "1.0", "2.0", "4.0"], fontsize=6.3)
    ax.set_yticks(y_coords + [y_pool])
    ax.set_yticklabels(
        labels + [f"Pooled REML (k = 19)\nRHR = {rhu(rhr_pool['est'],2)} ({rhu(rhr_pool['ci_hksj_lo'],2)}\u2013{rhu(rhr_pool['ci_hksj_hi'],2)})"],
        fontsize=6.2,
    )
    ax.invert_yaxis()
    ax.set_xlabel("Ratio of HRs (HR\u226565 / HR<65)\n\u2190 Greater \u226565  |  Attenuated \u226565 \u2192", fontsize=6.4)
    ax.set_title("A  Within-Trial Efficacy (RHR)", loc="left", pad=6)
    ax.text(
        1.36, y_pool,
        f"{fmt_p(rhr_pool['p_hksj'], 2)}\n$\\mathit{{I}}^2$ = {rhu(rhr_pool['I2_reml_pct'], 1)}%",
        fontsize=6.1, color=C_NAVY, fontweight="bold", va="center", ha="left",
    )
    ax.grid(False)

    cls_handles = [
        Patch(facecolor=C_NAVY, label="CDK4/6i"),
        Patch(facecolor=C_BLUE, label="PI3K/AKT/mTOR/SERD"),
        Patch(facecolor=C_TEAL, label="HER2 / PARPi"),
        Patch(facecolor=C_PURP, label="ADC"),
    ]
    ax.legend(handles=cls_handles, loc="upper center", bbox_to_anchor=(0.45, -0.105), ncol=2, frameon=True,
              facecolor="white", edgecolor="#D0D7DE", fontsize=6.1, handlelength=1.1, columnspacing=0.8)

    # Footnote well below Panel A legend with generous white space
    fig.text(
        0.025, 0.015,
        f"\u2020HER2CLIMB is a pivotal randomized Phase II trial (all other trials Phase III); Phase III-only sensitivity (k = 18): RHR = {rhu(rhr_p3['est'],2)} ({rhu(rhr_p3['ci_hksj_lo'],2)}\u2013{rhu(rhr_p3['ci_hksj_hi'],2)}).",
        fontsize=6.1, color="#222222", ha="left", va="bottom",
    )

    # Panel B: Experimental-Arm Severe Toxicity Relative Risk
    ax2 = fig.add_axes([0.742, 0.165, 0.238, 0.775])
    tox_df = pd.DataFrame(p3["trial_level_toxicity"])
    ep_specs = [
        ("grade3plus", "Grade \u22653 Adverse Events", C_AMBER),
        ("sae", "Serious Adverse Events (SAEs)", C_BLUE),
        ("discontinuation", "Permanent AE Discontinuation", C_CRIM),
    ]
    ax2.axvline(1.0, color=C_SLATE, linestyle="--", linewidth=0.9, zorder=1)
    y2 = 0.0
    yticks2, ylbls2 = [], []
    for ep_key, ep_title, col in ep_specs:
        sub = tox_df[tox_df["endpoint"] == ep_key]
        ax2.text(
            0.59, y2, ep_title, fontsize=6.5, fontweight="bold", color=col, va="center", ha="left", zorder=10,
            bbox=dict(boxstyle="square,pad=0.34", facecolor="white", edgecolor="none", alpha=1.0),
        )
        y2 += 0.96
        for _, r in sub.iterrows():
            t_short = r["trial"].replace(" (T-DXd+THP)", "")
            if t_short == "HER2CLIMB":
                t_short = "HER2CLIMB\u2020"
            p_ge = rhu(r["e_ge65"] / r["n_ge65"] * 100.0, 0)
            p_lt = rhu(r["e_lt65"] / r["n_lt65"] * 100.0, 0)
            ax2.plot([r["rr_lo"], r["rr_hi"]], [y2, y2], color=col, linewidth=1.0, alpha=0.88, zorder=3)
            ax2.plot(r["rr"], y2, "o", color=col, markersize=3.4, zorder=4)
            yticks2.append(y2)
            ylbls2.append(f"{t_short} ({p_ge}% vs {p_lt}%)")
            y2 += 0.85
        pm = p3["toxicity_meta_primary"][ep_key]
        dx = [pm["ci_hksj_lo"], pm["est"], pm["ci_hksj_hi"], pm["est"]]
        dy = [y2, y2 - 0.30, y2, y2 + 0.30]
        ax2.fill(dx, dy, color=col, zorder=5)
        yticks2.append(y2)
        p_txt = fmt_p(pm["p_hksj"], 3)
        ylbls2.append(f"Pooled RR = {rhu(pm['est'],2)} ({rhu(pm['ci_hksj_lo'],2)}\u2013{rhu(pm['ci_hksj_hi'],2)})")
        ax2.text(min(pm["ci_hksj_hi"] * 1.12, 4.0), y2, p_txt, fontsize=6.1, color=col, fontweight="bold", va="center", zorder=6)
        y2 += 1.38

    ax2.set_xscale("log")
    ax2.set_xlim(0.55, 13.8)
    assert all(ax2.get_xlim()[0] < t["rr_lo"] <= t["rr"] <= t["rr_hi"] < ax2.get_xlim()[1] for t in p3["trial_level_toxicity"])
    ax2.set_xticks([0.6, 1.0, 2.0, 5.0, 10.0])
    ax2.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax2.set_xticklabels(["0.6", "1.0", "2.0", "5.0", "10.0"], fontsize=6.3)
    ax2.set_yticks(yticks2)
    ax2.set_yticklabels(ylbls2, fontsize=6.1)
    ax2.invert_yaxis()
    ax2.set_xlabel("Relative Risk (Active Arm, \u226565/<65)\n\u2190 Lower  |  Higher in \u226565 \u2192", fontsize=6.4)
    ax2.set_title("B  Toxicity Risk (\u226565/<65)", loc="left", pad=6)
    ax2.grid(False)

    save_fig(fig, "Figure_2")


# =============================================================================
# MAIN FIGURE 3: METABRIC Competing-Risk Mortality & MSK-CHORD Relaxation Trade-Offs
# =============================================================================
def make_fig3():
    cr = M["r_crosscheck"]["metabric_competing_risks"]
    p4 = M["pillar4_real_world_simulation"]
    rel = p4["msk_chord"]["relaxation_simulation_ge65"]
    mb_bands = p4["metabric"]["competing_deaths_by_band"]

    fig = plt.figure(figsize=(W_IN, 4.30))

    # Panel A: METABRIC 10-Year Aalen-Johansen Cumulative Incidence
    ax = fig.add_axes([0.085, 0.16, 0.365, 0.75])
    band_keys = ["<65", "65–74", "≥75"]
    aj = cr["aalen_johansen_by_age_band"]
    bc10 = [aj[k]["bc_10yr_pct"] for k in band_keys]
    oth10 = [aj[k]["other_10yr_pct"] for k in band_keys]
    bc_err = [[aj[k]["bc_10yr_pct"] - aj[k]["bc_10yr_ci"][0] for k in band_keys],
              [aj[k]["bc_10yr_ci"][1] - aj[k]["bc_10yr_pct"] for k in band_keys]]
    oth_err = [[aj[k]["other_10yr_pct"] - aj[k]["other_10yr_ci"][0] for k in band_keys],
               [aj[k]["other_10yr_ci"][1] - aj[k]["other_10yr_pct"] for k in band_keys]]

    x = np.arange(3)
    w = 0.34
    ax.bar(x - w / 2, bc10, width=w, yerr=bc_err, capsize=2.8, error_kw={"lw": 0.8}, color=C_BLUE,
           label=r"Breast-cancer death (sHR = 1.00, $\mathit{P}$ = 0.99)")
    ax.bar(x + w / 2, oth10, width=w, yerr=oth_err, capsize=2.8, error_kw={"lw": 0.8}, color=C_CRIM,
           label=r"Other-cause death (sHR = 5.78, $\mathit{P}$ < 0.001)")

    for i in range(3):
        ax.text(x[i] - w / 2, bc10[i] + bc_err[1][i] + 1.5, f"{rhu(bc10[i], 1)}%",
                ha="center", va="bottom", fontsize=6.4, color=C_NAVY, fontweight="bold")
        ax.text(x[i] + w / 2, oth10[i] + oth_err[1][i] + 1.5, f"{rhu(oth10[i], 1)}%",
                ha="center", va="bottom", fontsize=6.4, color=C_CRIM, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([
        f"<65 yr\n(n = {mb_bands['<65']['n']:,})",
        f"65\u201374 yr\n(n = {mb_bands['65–74']['n']:,})",
        f"\u226575 yr\n(n = {mb_bands['≥75']['n']:,})",
    ], fontsize=6.4)
    ax.set_ylim(0, 58)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_ylabel("10-Year Aalen\u2013Johansen CIF (%)")
    ax.set_title("A  METABRIC Competing Risk (n = 1,979)", loc="left", pad=6)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D0D7DE", fontsize=6.1)
    ax.grid(False)

    # Panel B: MSK-CHORD Actionable Relaxation Gain vs 24-Month OS Shift
    ax2 = fig.add_axes([0.635, 0.16, 0.340, 0.75])
    sub_rel = [r for r in rel[1:]]
    short_lbl = [
        "Age Cap Only (>70 yr)",
        "Prior Malignancy Only",
        "Baseline CNS Only",
        "Allow ECOG 2 (Excl. 3\u20134)",
        "Male Sex Only",
        "Age + Prior Malig. + Male",
        "Above + Drop CNS-Site",
    ]
    y2 = np.arange(len(sub_rel))
    rec_pp = [r["recovered_pp"] for r in sub_rel]
    dos = [r["delta_24m_os_pp"] for r in sub_rel]
    bcols = [C_BLUE, C_TEAL, C_CRIM, C_AMBER, C_SLATE, C_NAVY, C_PURP]
    ax2.barh(y2, rec_pp, height=0.56, color=bcols, alpha=0.88)
    ax2.axhline(4.5, color=C_SLATE, linestyle="--", linewidth=0.75)

    for i in range(len(sub_rel)):
        d_s = fmt_signed(dos[i], 1)
        r_s = rhu(rec_pp[i], 1)
        ax2.text(rec_pp[i] + 1.8, y2[i], f"+{r_s} pp (\u0394OS {d_s} pp)",
                 va="center", ha="left", fontsize=6.1,
                 fontweight="bold" if i in (0, 1, 5) else "normal", color="#1A1A1A")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(short_lbl, fontsize=6.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 128)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Eligibility Gain (Percentage Points)")
    ax2.set_title("B  Relaxation Trade-Off (n = 1,450)", loc="left", pad=6)
    ax2.grid(False)

    save_fig(fig, "Figure_3")


# =============================================================================
# SUPPLEMENTARY FIGURE S1: Older-Adult Share vs GLOBOCAN 2024 (k=11 exact >=75) & PPR/PMR Heatmap
# =============================================================================
def make_figS1():
    p2 = M["pillar2_globocan_ppr"]
    mat = {r["region"]: r for r in p2["ppr_matrix"]}

    fig = plt.figure(figsize=(W_IN, 4.30))

    ax = fig.add_axes([0.190, 0.14, 0.310, 0.77])
    cats = [
        "FDA Early Stage\n(\u226565: k = 3; \u226575: k = 1)",
        "CT.gov Continuous\n(k = 205)",
        "CT.gov Categorical\n(\u226565: k = 59; \u226575: k = 4)",
        "FDA Pivotal All\n(\u226565: k = 21; \u226575: k = 11)",
        "FDA Metastatic\n(\u226565: k = 18; \u226575: k = 10)",
        "WHO World\nIncidence",
        "WHO High-Inc.\nIncidence",
        "WHO High-Inc.\nMortality",
    ]
    v65 = [
        p2["fda_ge65_by_setting"]["Early"]["weighted_pct"],
        p2["ctgov_continuous_sensitivity"]["est_ge65_weighted_pct"],
        p2["ctgov_categorical_ge65"]["weighted_pct"],
        p2["fda_pivotal_ge65"]["weighted_pct"],
        p2["fda_ge65_by_setting"]["Metastatic"]["weighted_pct"],
        mat["World"]["inc_ge65_pct"],
        mat["High income"]["inc_ge65_pct"],
        mat["High income"]["mort_ge65_pct"],
    ]
    v75 = [
        p2["fda_ge75_by_setting"]["Early"]["weighted_pct"],
        p2["ctgov_continuous_sensitivity"]["est_ge75_weighted_pct"],
        p2["ctgov_categorical_ge75"]["weighted_pct"],
        p2["fda_pivotal_ge75"]["weighted_pct"],
        p2["fda_ge75_by_setting"]["Metastatic"]["weighted_pct"],
        mat["World"]["inc_ge75_pct"],
        mat["High income"]["inc_ge75_pct"],
        mat["High income"]["mort_ge75_pct"],
    ]
    y = np.arange(len(cats))
    h = 0.36
    ax.barh(y - h / 2, v65, height=h, color=C_BLUE, label="Age \u226565 yr")
    ax.barh(y + h / 2, v75, height=h, color=C_CRIM, label="Age \u226575 yr")
    ax.axhline(4.5, color=C_SLATE, linestyle="--", linewidth=0.8)

    for i in range(len(cats)):
        ax.text(v65[i] + 1.2, y[i] - h / 2, f"{rhu(v65[i], 1)}%", va="center", ha="left", fontsize=6.2, color=C_NAVY, fontweight="bold")
        suffix = " (k = 4)" if i == 2 else ""
        ax.text(v75[i] + 1.2, y[i] + h / 2, f"{rhu(v75[i], 1)}%{suffix}", va="center", ha="left", fontsize=6.2, color=C_CRIM)

    ax.set_yticks(y)
    ax.set_yticklabels(cats, fontsize=6.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 90)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel("Older-Adult Share (%)")
    ax.set_title("A  Trial Share vs GLOBOCAN 2024", loc="left", pad=6)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D7DE", fontsize=6.2)
    ax.grid(False)

    ax2 = fig.add_axes([0.625, 0.14, 0.285, 0.77])
    cax = fig.add_axes([0.922, 0.14, 0.017, 0.77])
    regs = ["World", "High income", "Northern America", "Europe", "Asia", "Eastern Asia"]
    reg_lbls = [r if r != "High income" else "High Income" for r in regs]
    cols_hm = ["CT.gov\nPPR\u226565", "FDA\nPPR\u226565", "FDA\nPPR\u226575", "FDA\nPMR\u226565", "FDA\nPMR\u226575"]
    data_hm = np.array([
        [mat[r]["ctgov_ppr_ge65_wt"], mat[r]["fda_ppr_ge65_wt"], mat[r]["fda_ppr_ge75_wt"], mat[r]["fda_pmr_ge65_wt"], mat[r]["fda_pmr_ge75_wt"]]
        for r in regs
    ])
    im = ax2.imshow(data_hm, cmap="RdYlBu", vmin=0.05, vmax=1.05, aspect="auto")
    for r_i in range(len(regs)):
        for c_i in range(len(cols_hm)):
            val = data_hm[r_i, c_i]
            txt_c = "white" if (val < 0.28 or val > 0.88) else "#111111"
            ax2.text(c_i, r_i, rhu(val, 2), ha="center", va="center", fontsize=6.7, fontweight="bold", color=txt_c)

    ax2.set_xticks(np.arange(len(cols_hm)))
    ax2.set_xticklabels(cols_hm, fontsize=6.1)
    ax2.set_yticks(np.arange(len(regs)))
    ax2.set_yticklabels(reg_lbls, fontsize=6.5)
    ax2.set_title("B  Equity Ratios (Target 0.80\u20131.20)", loc="left", pad=6)
    for spine in ax2.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=6.2)
    cbar.set_label("PPR / PMR", fontsize=6.6, labelpad=3)

    save_fig(fig, "Figure_S1")


# =============================================================================
# SUPPLEMENTARY FIGURE S2: FDA Funnel Diagnostics & Active-vs-Control Toxicity Interval Forest (with HKSJ 95% CIs!)
# =============================================================================
def make_figS2():
    p3 = M["pillar3_fda_meta_analysis"]
    eff = [t for t in p3["trial_level_efficacy"] if t["cutoff"] == 65]
    rhr_p = p3["efficacy_primary_19trials"]["pooled_rhr"]
    did = p3["toxicity_control_arm_did_rrr"]
    tox_p = p3["toxicity_meta_primary"]

    fig = plt.figure(figsize=(W_IN, 4.35))

    # Panel A: Funnel Plot
    ax = fig.add_axes([0.095, 0.23, 0.365, 0.68])
    log_r = np.array([t["log_rhr"] for t in eff])
    se_r = np.array([math.sqrt(t["var_rhr"]) for t in eff])
    mu = rhr_p["log_est"]
    se_grid = np.linspace(0.01, max(se_r) * 1.12, 100)
    ax.fill_betweenx(se_grid, mu - 1.96 * se_grid, mu + 1.96 * se_grid, color="#EEF4F8", alpha=0.8, zorder=0)
    ax.plot(mu - 1.96 * se_grid, se_grid, "--", color=C_SLATE, linewidth=0.8)
    ax.plot(mu + 1.96 * se_grid, se_grid, "--", color=C_SLATE, linewidth=0.8)
    ax.axvline(mu, color=C_NAVY, linewidth=1.1)
    ax.axvline(0.0, color=C_CRIM, linestyle=":", linewidth=0.9)
    ax.scatter(log_r, se_r, s=24, color=C_BLUE, edgecolor=C_NAVY, linewidth=0.6, zorder=3)
    ax.invert_yaxis()
    ax.set_xlabel("Within-Trial log(RHR)")
    ax.set_ylabel("Standard Error of log(RHR)")
    ax.set_title(rf"A  Efficacy RHR Funnel (Egger $\mathit{{P}}$ = {rhu(rhr_p['egger_p'], 2)})", loc="left", pad=6)
    ax.text(0.97, 0.96, f"k = 19 trials\nLOO RHR: {rhu(rhr_p['loo_min'],2)}\u2013{rhu(rhr_p['loo_max'],2)}",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.2,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#D0D7DE"))

    # Panel B: Point + 95% HKSJ CI Forest Contrast (Experimental RR vs Control RR vs Paired DiD RRR)
    ax2 = fig.add_axes([0.625, 0.23, 0.355, 0.68])
    eps = [("grade3plus", "Grade \u22653 AEs"), ("sae", "Serious AEs"), ("discontinuation", "AE Discontinuation")]
    y_centers = np.array([0.0, 1.35, 2.70])
    offsets = [-0.28, 0.0, 0.28]

    ax2.axvline(1.0, color=C_SLATE, linestyle="--", linewidth=0.85, zorder=1)
    for i, (k, _) in enumerate(eps):
        items = [
            (tox_p[k]["est"], tox_p[k]["ci_hksj_lo"], tox_p[k]["ci_hksj_hi"], C_CRIM, "s"),
            (did[k]["ctrl_rr_pooled"]["est"], did[k]["ctrl_rr_pooled"]["ci_hksj_lo"], did[k]["ctrl_rr_pooled"]["ci_hksj_hi"], "#6C8A9C", "o"),
            (did[k]["est"], did[k]["ci_hksj_lo"], did[k]["ci_hksj_hi"], C_NAVY, "D"),
        ]
        for (est, lo, hi, col, mk), off in zip(items, offsets):
            yy = y_centers[i] + off
            ax2.plot([lo, hi], [yy, yy], color=col, linewidth=1.35, zorder=3)
            ax2.plot(est, yy, marker=mk, color=col, markersize=4.0, zorder=4)
            ax2.text(hi * 1.07, yy, f"{rhu(est,2)} ({rhu(lo,2)}\u2013{rhu(hi,2)})",
                     va="center", ha="left", fontsize=6.0, color=col, fontweight="bold" if col != "#6C8A9C" else "normal")

    ax2.set_xscale("log")
    ax2.set_xlim(0.30, 16.5)
    ax2.set_xticks([0.5, 1.0, 2.0, 4.0])
    ax2.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax2.set_xticklabels(["0.5", "1.0", "2.0", "4.0"], fontsize=6.4)
    ax2.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax2.set_yticks(y_centers)
    ax2.set_yticklabels([lbl for _, lbl in eps], fontsize=6.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Pooled RR or DiD RRR (95% HKSJ CI, Log Scale)")
    ax2.set_title("B  Active vs Control Toxicity Contrast", loc="left", pad=6)

    leg_h = [
        Line2D([0], [0], color=C_CRIM, marker="s", markersize=4.0, lw=1.3, label="Experimental RR (\u226565/<65)"),
        Line2D([0], [0], color="#6C8A9C", marker="o", markersize=4.0, lw=1.3, label="Control RR (\u226565/<65, k = 3\u20134)"),
        Line2D([0], [0], color=C_NAVY, marker="D", markersize=4.0, lw=1.3, label="Paired DiD RRR (HKSJ CI)"),
    ]
    ax2.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.40, -0.17), ncol=2, frameon=True,
               facecolor="white", edgecolor="#D0D7DE", fontsize=6.0, handlelength=1.4, columnspacing=0.8)
    ax2.grid(False)

    save_fig(fig, "Figure_S2")


# =============================================================================
# SUPPLEMENTARY FIGURE S3: SCAN-B Unselected Cohort OS & MSK-CHORD Baseline T0 CNS Audit
# =============================================================================
def make_figS3():
    sb = pd.read_csv(RES_DIR / "pillar4_scanb_clean.csv")
    audit = M["pillar4_real_world_simulation"]["msk_chord"]["anti_immortal_time_audit"]

    fig = plt.figure(figsize=(W_IN, 4.15))

    ax = fig.add_axes([0.095, 0.15, 0.400, 0.76])
    kmf = KaplanMeierFitter()
    sb_bands = M["pillar4_real_world_simulation"]["scanb"]["tef_age70_or_micro_by_band"]
    for band, col, lbl in [
        ("≤65", C_TEAL, f"\u226465 yr (n = {sb_bands['≤65']['n']:,})"),
        ("66–75", C_BLUE, f"66\u201375 yr (n = {sb_bands['66–75']['n']:,})"),
        ("≥76", C_CRIM, f"\u226576 yr (n = {sb_bands['≥76']['n']:,})"),
    ]:
        sub = sb[sb["age_band"] == band]
        kmf.fit(sub["os_months"], sub["os_event"], label=lbl)
        kmf.plot_survival_function(ax=ax, ci_show=True, color=col, linewidth=1.5)
    ax.set_xlim(0, 96)
    ax.set_ylim(0.42, 1.02)
    ax.set_xticks([0, 24, 48, 72, 96])
    ax.set_xlabel("Follow-up Time Since Diagnosis (Months)")
    ax.set_ylabel("Overall Survival Probability")
    ax.set_title("A  SCAN-B Unselected Cohort OS (n = 6,657)", loc="left", pad=6)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D0D7DE", fontsize=6.2)
    ax.text(0.03, 0.30, "Adjusted Cox OS:\n\u226576 vs \u226465: aHR = 7.61\n>70 vs 66\u201370: aHR = 2.95",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.1,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#D0D7DE"))
    ax.grid(False)

    ax2 = fig.add_axes([0.605, 0.15, 0.370, 0.76])
    cats = ["CNS Summary\n(Ever Recorded)", "True Baseline\nCNS (\u2264T0)", "Post-T0 Incident\nCNS (>T0)"]
    vals = [audit["cns_ever_summary_n"], audit["cns_baseline_le0d_n"], audit["cns_post_t0_incident_n"]]
    cols = [C_SLATE, C_NAVY, C_CRIM]
    ax2.bar(np.arange(3), vals, width=0.54, color=cols, alpha=0.88)
    for i, v in enumerate(vals):
        ax2.text(i, v + 35, f"n = {v:,}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=cols[i])
    ax2.annotate("58.4% of dated ever-CNS\n(905/1,550; 28 undated)\noccurred AFTER T0", xy=(2.0, vals[2] + 150),
                 xytext=(1.55, 1430), ha="center", fontsize=6.1, color=C_CRIM, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_CRIM, lw=0.85))
    ax2.set_xticks(np.arange(3))
    ax2.set_xticklabels(cats, fontsize=6.3)
    ax2.set_ylim(0, 1900)
    ax2.set_ylabel("Number of Patients (MSK-CHORD)")
    ax2.set_title("B  MSK-CHORD Baseline T0 CNS Audit", loc="left", pad=6)
    ax2.grid(False)

    save_fig(fig, "Figure_S3")


# =============================================================================
# SUPPLEMENTARY FIGURE S4: MSK-CHORD Older-Adult Attrition Cascade & Domain OS Predictors
# =============================================================================
def make_figS4():
    p4 = M["pillar4_real_world_simulation"]
    mc_res = p4["msk_chord"]
    wf = mc_res["waterfall_by_band"]["≥65"]

    fig = plt.figure(figsize=(W_IN, 4.30))

    # Panel A: Sequential Attrition Cascade (n = 1,450)
    ax = fig.add_axes([0.085, 0.16, 0.385, 0.75])
    steps_lbl = [
        "All \u226565\nCohort",
        "Age Cap\n(>70 yr)",
        "Prior\nMalig.",
        "Baseline\nCNS",
        "Baseline\nECOG \u22652",
        "Male\nSex",
    ]
    rem_pct = [r["remaining_pct"] for r in wf]
    drop_pct = [r["step_excluded_pct"] for r in wf]
    x = np.arange(len(wf))
    cols = [C_NAVY, C_CRIM, C_AMBER, C_BLUE, C_PURP, C_TEAL]
    ax.bar(x, rem_pct, width=0.58, color=cols, alpha=0.88, edgecolor="white", linewidth=0.6)
    for i in range(len(wf)):
        ax.text(x[i], rem_pct[i] + 1.8, f"{rhu(rem_pct[i], 1)}%\n({wf[i]['remaining_n']:,})",
                ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#222222")
        if i > 0:
            y_drop = 66.0 if i == 1 else rem_pct[i] + 18.0
            ax.text(x[i], y_drop, f"\u2212{rhu(drop_pct[i], 1)} pp",
                    ha="center", va="bottom", fontsize=6.1, color=C_CRIM, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(steps_lbl, fontsize=6.2)
    ax.set_ylim(0, 120)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Conservative Upper-Bound Eligible (%)")
    ax.set_title("A  Attrition Cascade (MSK-CHORD \u226565 yr)", loc="left", pad=6)
    ax.grid(False)

    # Panel B: Multivariable Cox aHR (Older Adults >=65 yr, n = 1,450)
    ax2 = fig.add_axes([0.640, 0.16, 0.340, 0.75])
    doms = mc_res["older_ge65_cox_individual_domains"]
    imp = mc_res["older_ge65_cox_implicit_inelig"]
    rows_b = [
        ("Baseline ECOG \u22652", doms["ecog_ge2_t0"], C_CRIM),
        ("Baseline CNS Mets", doms["cns_t0"], C_CRIM),
        ("Age \u226575 vs 65\u201374 yr", doms["age_ge75"], C_AMBER),
        ("Any Implicit Exclusion", imp, C_NAVY),
        ("Prior Malignancy", doms["prior_malig"], C_TEAL),
    ]
    y2 = np.arange(len(rows_b))
    for i, (lbl, d, col) in enumerate(rows_b):
        ax2.plot([d["ci_lo"], d["ci_hi"]], [y2[i], y2[i]], color=col, linewidth=1.6, zorder=3)
        ax2.plot(d["hr"], y2[i], "D", color=col, markersize=4.6, zorder=4)
        p_s = fmt_p(d["p"], 2)
        ax2.text(d["ci_hi"] * 1.07, y2[i], f"{rhu(d['hr'],2)} ({rhu(d['ci_lo'],2)}\u2013{rhu(d['ci_hi'],2)})\n{p_s}",
                 va="center", ha="left", fontsize=6.1, color=col, fontweight="bold")

    ax2.axvline(1.0, color=C_SLATE, linestyle="--", linewidth=0.9, zorder=1)
    ax2.set_xscale("log")
    ax2.set_xlim(0.76, 6.4)
    ax2.set_xticks([0.8, 1.0, 1.5, 2.0, 3.0])
    ax2.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax2.set_xticklabels(["0.8", "1.0", "1.5", "2.0", "3.0"], fontsize=6.4)
    ax2.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax2.set_yticks(y2)
    ax2.set_yticklabels([r[0] for r in rows_b], fontsize=6.4)
    ax2.invert_yaxis()
    ax2.set_xlabel("Adjusted OS Hazard Ratio (95% CI, Log Scale)")
    ax2.set_title("B  Older-Adult OS Predictors (\u226565 yr)", loc="left", pad=6)
    ax2.grid(False)

    save_fig(fig, "Figure_S4")


def main():
    import sys
    if "--only-fig2" in sys.argv:
        print("Regenerating ONLY Figure_2.pdf (preserving all other 6 PASS figures at 0-byte drift)...")
        make_fig2()
        return
    print("Generating v3.2 Cancer (ACS) Figures: 3 Main PDFs + 4 Supplementary PDFs/PNGs...")
    make_fig1()
    make_fig2()
    make_fig3()
    make_figS1()
    make_figS2()
    make_figS3()
    make_figS4()
    print("ALL 7 v3.2 FIGURES GENERATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
