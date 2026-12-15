#!/usr/bin/env Rscript
# Study — Independent R 4.5 Statistical Cross-Check & Competing-Risk / ITS Module
# Computes:
#   1. Segmented Interrupted Time Series (ITS, 2010-2025, pre- vs post-2017) with Newey-West HAC SEs
#      (lmtest + sandwich) overall and stratified by Western+Multiregional vs Asia-Pacific
#   2. METABRIC Aalen-Johansen Competing-Risk Cumulative Incidence (5-yr & 10-yr) & Fine-Gray
#      Subdistribution Hazard Models (cmprsk::cuminc & cmprsk::crr) separating breast-cancer death
#      from competing non-cancer mortality across age bands and Eligible vs Ineligible older women
#   3. Independent survival::coxph verification across SCAN-B, METABRIC, and MSK-CHORD
#   4. Saves r_crosscheck_results.json and _WORK/06_verification/r_session_info.txt

suppressPackageStartupMessages({
  library(jsonlite)
  library(survival)
  library(cmprsk)
  library(sandwich)
  library(lmtest)
})

script_arg <- commandArgs(trailingOnly = FALSE)[grep("^--file=", commandArgs(trailingOnly = FALSE))]
script_path <- gsub("~\\+~", " ", sub("^--file=", "", script_arg))
base_dir <- normalizePath(file.path(dirname(script_path), "..", ".."))
res_dir  <- file.path(base_dir, "_WORK", "03_results")
ver_dir  <- file.path(base_dir, "_WORK", "06_verification")

# Save R session info lock
sink(file.path(ver_dir, "r_session_info.txt"))
cat("R Session Info for Study\n")
print(sessionInfo())
sink()

# =============================================================================
# 1. SEGMENTED ITS WITH NEWEY-WEST HAC STANDARD ERRORS (2010-2025, break=2018)
# =============================================================================
ann <- read.csv(file.path(res_dir, "pillar1_annual_its_2010_2025.csv"))
ann$t <- ann$year - 2010
ann$post <- ifelse(ann$year >= 2018, 1, 0)
# Center post-intervention time at 0 in 2018 so the level coefficient is the
# discontinuity at the first post-guidance year, not one year earlier.
ann$t_post <- ifelse(ann$year >= 2018, ann$year - 2018, 0)

fit_its <- function(df, ycol) {
  fml <- as.formula(paste(ycol, "~ t + post + t_post"))
  m <- lm(fml, data = df)
  nw <- coeftest(m, vcov = NeweyWest(m, lag = 2, prewhite = FALSE))
  list(
    pre_slope_per_yr = round(unname(nw["t", "Estimate"]), 3),
    pre_slope_se = round(unname(nw["t", "Std. Error"]), 3),
    pre_slope_p = unname(nw["t", "Pr(>|t|)"]),
    level_change_2018 = round(unname(nw["post", "Estimate"]), 3),
    level_change_se = round(unname(nw["post", "Std. Error"]), 3),
    level_change_p = unname(nw["post", "Pr(>|t|)"]),
    slope_change_per_yr = round(unname(nw["t_post", "Estimate"]), 3),
    slope_change_se = round(unname(nw["t_post", "Std. Error"]), 3),
    slope_change_p = unname(nw["t_post", "Pr(>|t|)"]),
    post_slope_per_yr = round(unname(nw["t", "Estimate"] + nw["t_post", "Estimate"]), 3)
  )
}

its_results <- list(
  all_age_cap_pct = fit_its(ann, "all_age_cap_pct"),
  wm_age_cap_pct = fit_its(ann, "wm_age_cap_pct"),
  ap_age_cap_pct = fit_its(ann, "ap_age_cap_pct"),
  wm_ecog_pct = fit_its(ann, "wm_ecog_pct"),
  wm_cns_pct = fit_its(ann, "wm_cns_pct"),
  wm_pulm_pct = fit_its(ann, "wm_pulm_pct"),
  wm_mean_imp = fit_its(ann, "wm_mean_imp"),
  all_mean_imp = fit_its(ann, "all_mean_imp"),
  ap_share_pct = fit_its(ann, "ap_share_pct")
)

cat("=== R NEWEY-WEST HAC ITS (2010-2025) ===\n")
for (nm in names(its_results)) {
  r <- its_results[[nm]]
  cat(sprintf("  %-18s | pre_slope=%+.2f/yr | level_2018=%+.2f (p=%.4f) | slope_chg=%+.2f/yr (p=%.4f)\n",
              nm, r$pre_slope_per_yr, r$level_change_2018, r$level_change_p, r$slope_change_per_yr, r$slope_change_p))
}

# =============================================================================
# 2. METABRIC AALEN-JOHANSEN COMPETING RISKS & FINE-GRAY MODELS (cmprsk)
# =============================================================================
mb <- read.csv(file.path(res_dir, "pillar4_metabric_clean.csv"))
mb$band_clean <- factor(mb$age_band, levels = c("<65", "65–74", "≥75"))

# Aalen-Johansen CIF at 60 mo (5 yr) and 120 mo (10 yr) by age band
ci_band <- cuminc(ftime = mb$OS_MONTHS, fstatus = mb$cr_status, group = mb$band_clean, cencode = 0)
tp_band <- timepoints(ci_band, times = c(60, 120))
est_m <- tp_band$est
var_m <- tp_band$var

aj_by_band <- list()
for (b in c("<65", "65–74", "≥75")) {
  k1 <- paste(b, "1")
  k2 <- paste(b, "2")
  aj_by_band[[b]] <- list(
    bc_5yr_pct = round(unname(est_m[k1, "60"]) * 100, 2),
    bc_5yr_ci = round(c(max(0, est_m[k1, "60"] - 1.96 * sqrt(var_m[k1, "60"])), min(1, est_m[k1, "60"] + 1.96 * sqrt(var_m[k1, "60"]))) * 100, 2),
    other_5yr_pct = round(unname(est_m[k2, "60"]) * 100, 2),
    other_5yr_ci = round(c(max(0, est_m[k2, "60"] - 1.96 * sqrt(var_m[k2, "60"])), min(1, est_m[k2, "60"] + 1.96 * sqrt(var_m[k2, "60"]))) * 100, 2),
    bc_10yr_pct = round(unname(est_m[k1, "120"]) * 100, 2),
    bc_10yr_ci = round(c(max(0, est_m[k1, "120"] - 1.96 * sqrt(var_m[k1, "120"])), min(1, est_m[k1, "120"] + 1.96 * sqrt(var_m[k1, "120"]))) * 100, 2),
    other_10yr_pct = round(unname(est_m[k2, "120"]) * 100, 2),
    other_10yr_ci = round(c(max(0, est_m[k2, "120"] - 1.96 * sqrt(var_m[k2, "120"])), min(1, est_m[k2, "120"] + 1.96 * sqrt(var_m[k2, "120"]))) * 100, 2)
  )
}
gray_p_bc <- unname(ci_band$Tests["1", "pv"])
gray_p_other <- unname(ci_band$Tests["2", "pv"])

# Competing risks inside older women (>=65 yr): Excluded (>70 yr) vs Eligible (65-70 yr)
mb_old <- mb[mb$AGE_AT_DIAGNOSIS >= 65, ]
mb_old$age70_grp <- ifelse(mb_old$AGE_AT_DIAGNOSIS > 70, "Age >70 (Excluded)", "Age 65-70 (Eligible)")
ci_old <- cuminc(ftime = mb_old$OS_MONTHS, fstatus = mb_old$cr_status, group = mb_old$age70_grp, cencode = 0)
tp_old <- timepoints(ci_old, times = c(60, 120))

aj_old_elig <- list()
for (g in c("Age 65-70 (Eligible)", "Age >70 (Excluded)")) {
  k1 <- paste(g, "1")
  k2 <- paste(g, "2")
  aj_old_elig[[g]] <- list(
    bc_5yr_pct = round(unname(tp_old$est[k1, "60"]) * 100, 2),
    other_5yr_pct = round(unname(tp_old$est[k2, "60"]) * 100, 2),
    bc_10yr_pct = round(unname(tp_old$est[k1, "120"]) * 100, 2),
    other_10yr_pct = round(unname(tp_old$est[k2, "120"]) * 100, 2)
  )
}

# Fine-Gray subdistribution hazard models across full METABRIC cohort (age bands vs <65, adjusted for LN+, ER-, HER2+)
mb$age_65_74 <- as.numeric(mb$age_band == "65–74")
mb$age_ge75  <- as.numeric(mb$age_band == "≥75")
mb$ln_pos    <- as.numeric(!is.na(mb$LYMPH_NODES_EXAMINED_POSITIVE) & mb$LYMPH_NODES_EXAMINED_POSITIVE > 0)
mb$er_neg    <- as.numeric(!is.na(mb$ER_STATUS) & mb$ER_STATUS == "Negative")
mb$her2_pos  <- as.numeric(!is.na(mb$HER2_STATUS) & mb$HER2_STATUS == "Positive")

X_all <- as.matrix(mb[, c("age_65_74", "age_ge75", "ln_pos", "er_neg", "her2_pos")])
fg_bc    <- crr(ftime = mb$OS_MONTHS, fstatus = mb$cr_status, cov1 = X_all, failcode = 1, cencode = 0)
fg_other <- crr(ftime = mb$OS_MONTHS, fstatus = mb$cr_status, cov1 = X_all, failcode = 2, cencode = 0)

ext_fg <- function(fit, var) {
  s <- summary(fit)$coef[var, ]
  ci <- summary(fit)$conf.int[var, ]
  list(shr = round(unname(s["exp(coef)"]), 3), ci_lo = round(unname(ci["2.5%"]), 3), ci_hi = round(unname(ci["97.5%"]), 3), p = unname(s["p-value"]))
}

# Fine-Gray in METABRIC older women (>=65 yr) for Age >70 vs 65-70 (relaxation trade-off!)
mb_old$ln_pos    <- as.numeric(!is.na(mb_old$LYMPH_NODES_EXAMINED_POSITIVE) & mb_old$LYMPH_NODES_EXAMINED_POSITIVE > 0)
mb_old$er_neg    <- as.numeric(!is.na(mb_old$ER_STATUS) & mb_old$ER_STATUS == "Negative")
mb_old$her2_pos  <- as.numeric(!is.na(mb_old$HER2_STATUS) & mb_old$HER2_STATUS == "Positive")
mb_old$age_gt70  <- as.numeric(mb_old$AGE_AT_DIAGNOSIS > 70)
X_old70 <- as.matrix(mb_old[, c("age_gt70", "ln_pos", "er_neg", "her2_pos")])
fg_old70_bc    <- crr(ftime = mb_old$OS_MONTHS, fstatus = mb_old$cr_status, cov1 = X_old70, failcode = 1, cencode = 0)
fg_old70_other <- crr(ftime = mb_old$OS_MONTHS, fstatus = mb_old$cr_status, cov1 = X_old70, failcode = 2, cencode = 0)

# =============================================================================
# 3. INDEPENDENT R survival::coxph CROSS-CHECK ACROSS ALL 3 COHORTS
# =============================================================================
sb <- read.csv(file.path(res_dir, "pillar4_scanb_clean.csv"))
cox_sb_all <- coxph(Surv(os_months, os_event) ~ age_66_75 + age_ge76 + ln_pos + er_neg + her2_pos + grade3, data = sb)
sb_old <- sb[sb$age_bin_hi >= 70, ]
cox_sb_old <- coxph(Surv(os_months, os_event) ~ age_gt70_int + ln_pos + er_neg + her2_pos + grade3, data = sb_old)

cox_mb_all <- coxph(Surv(OS_MONTHS, os_event) ~ age_65_74 + age_ge75 + ln_pos + er_neg + her2_pos, data = mb)
cox_mb_old <- coxph(Surv(OS_MONTHS, os_event) ~ age_gt70 + ln_pos + er_neg + her2_pos, data = mb_old)

mc <- read.csv(file.path(res_dir, "pillar4_mskchord_clean.csv"))
mc_old <- mc[mc$age_t0 >= 65, ]
mc_old$inelig_modal_int <- as.numeric(mc_old$inelig_modal_age70 == "True" | mc_old$inelig_modal_age70 == TRUE)
mc_old$inelig_imp_int   <- as.numeric(mc_old$inelig_no_age_cap == "True" | mc_old$inelig_no_age_cap == TRUE)
mc_old$hr_pos   <- as.numeric(mc_old$HR == "Yes")
mc_old$her2_pos <- as.numeric(mc_old$HER2 == "Yes")
# Primary models omit highest-recorded stage, which is not a baseline covariate.
cox_mc_modal <- coxph(Surv(OS_MONTHS, os_event) ~ inelig_modal_int + age_t0 + hr_pos + her2_pos, data = mc_old)
cox_mc_imp   <- coxph(Surv(OS_MONTHS, os_event) ~ inelig_imp_int + age_t0 + hr_pos + her2_pos, data = mc_old)
mc_old$c_ecog  <- as.numeric(mc_old$excl_ecog2_0d == "True" | mc_old$excl_ecog2_0d == TRUE)
mc_old$c_cns   <- as.numeric(mc_old$excl_cns_0d == "True" | mc_old$excl_cns_0d == TRUE)
mc_old$c_malig <- as.numeric(mc_old$excl_prior_malig == "True" | mc_old$excl_prior_malig == TRUE)
mc_old$c_age75 <- as.numeric(mc_old$excl_age75 == "True" | mc_old$excl_age75 == TRUE)
cox_mc_doms <- coxph(Surv(OS_MONTHS, os_event) ~ c_age75 + c_ecog + c_cns + c_malig + hr_pos + her2_pos, data = mc_old)
zph_doms <- cox.zph(cox_mc_doms)$table

ext_cox <- function(fit, var) {
  s <- summary(fit)$coefficients[var, ]
  ci <- summary(fit)$conf.int[var, ]
  list(hr = round(unname(s["exp(coef)"]), 3), ci_lo = round(unname(ci["lower .95"]), 3), ci_hi = round(unname(ci["upper .95"]), 3), p = unname(s["Pr(>|z|)"]))
}

out <- list(
  its_newey_west = its_results,
  metabric_competing_risks = list(
    aalen_johansen_by_age_band = aj_by_band,
    gray_test_p_bc_by_band = gray_p_bc,
    gray_test_p_other_by_band = gray_p_other,
    fine_gray_bc_death = list(age_65_74_vs_lt65 = ext_fg(fg_bc, "age_65_74"), age_ge75_vs_lt65 = ext_fg(fg_bc, "age_ge75")),
    fine_gray_other_death = list(age_65_74_vs_lt65 = ext_fg(fg_other, "age_65_74"), age_ge75_vs_lt65 = ext_fg(fg_other, "age_ge75")),
    older_ge65_aj_age70_vs_65_70 = aj_old_elig,
    older_ge65_gray_p_bc = unname(ci_old$Tests["1", "pv"]),
    older_ge65_gray_p_other = unname(ci_old$Tests["2", "pv"]),
    older_ge65_fine_gray_age70_bc = ext_fg(fg_old70_bc, "age_gt70"),
    older_ge65_fine_gray_age70_other = ext_fg(fg_old70_other, "age_gt70")
  ),
  r_cox_crosscheck = list(
    scanb_all_ge76_vs_le65 = ext_cox(cox_sb_all, "age_ge76"),
    scanb_older_gt70_vs_66_70 = ext_cox(cox_sb_old, "age_gt70_int"),
    metabric_all_ge75_vs_lt65 = ext_cox(cox_mb_all, "age_ge75"),
    metabric_older_gt70_vs_65_70 = ext_cox(cox_mb_old, "age_gt70"),
    mskchord_older_modal = ext_cox(cox_mc_modal, "inelig_modal_int"),
    mskchord_older_implicit = ext_cox(cox_mc_imp, "inelig_imp_int")
  ),
  r_msk_cox_zph_p = list(
    c_age75 = unname(zph_doms["c_age75", "p"]),
    c_ecog = unname(zph_doms["c_ecog", "p"]),
    c_cns = unname(zph_doms["c_cns", "p"]),
    c_malig = unname(zph_doms["c_malig", "p"]),
    hr_pos = unname(zph_doms["hr_pos", "p"]),
    her2_pos = unname(zph_doms["her2_pos", "p"]),
    global = unname(zph_doms["GLOBAL", "p"])
  )
)

write_json(out, file.path(res_dir, "r_crosscheck_results.json"), auto_unbox = TRUE, pretty = TRUE)

master_path <- file.path(res_dir, "master_results.json")
if (file.exists(master_path)) {
  master_obj <- fromJSON(master_path, simplifyVector = FALSE)
  master_obj$r_crosscheck <- out
  write_json(master_obj, master_path, auto_unbox = TRUE, pretty = TRUE, null = "null")
  cat("Merged r_crosscheck into master_results.json\n")
}

cat("\n=== METABRIC AALEN-JOHANSEN 10-YR CIF ===\n")
for (b in names(aj_by_band)) {
  r <- aj_by_band[[b]]
  cat(sprintf("  Age %-6s | 10-yr BC death=%.1f%% | 10-yr Non-cancer death=%.1f%%\n", b, r$bc_10yr_pct, r$other_10yr_pct))
}
cat(sprintf("  Fine-Gray >=75 vs <65: BC sHR=%.2f (%.2f-%.2f, p=%.4f) | Non-cancer sHR=%.2f (%.2f-%.2f, p=%.4g)\n",
            out$metabric_competing_risks$fine_gray_bc_death$age_ge75_vs_lt65$shr,
            out$metabric_competing_risks$fine_gray_bc_death$age_ge75_vs_lt65$ci_lo,
            out$metabric_competing_risks$fine_gray_bc_death$age_ge75_vs_lt65$ci_hi,
            out$metabric_competing_risks$fine_gray_bc_death$age_ge75_vs_lt65$p,
            out$metabric_competing_risks$fine_gray_other_death$age_ge75_vs_lt65$shr,
            out$metabric_competing_risks$fine_gray_other_death$age_ge75_vs_lt65$ci_lo,
            out$metabric_competing_risks$fine_gray_other_death$age_ge75_vs_lt65$ci_hi,
            out$metabric_competing_risks$fine_gray_other_death$age_ge75_vs_lt65$p))
cat("\n=== R survival::coxph CROSS-CHECK ===\n")
print(out$r_cox_crosscheck)
cat("\nR CROSS-CHECK COMPLETE.\n")
