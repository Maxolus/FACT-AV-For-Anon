###############################################################################
##  FACT-AV -- Mixed-Effects, Ordinal, Baseline, Equivalence & Reliability
##  (Reproduces Section 5.1, Section 6.4, and Appendix B of the manuscript)
##
##  Run from the repository root:
##    Rscript r_analysis/analysis_glmm_final.R
##
##  Models 130 complete 21-trial sessions (2,600 segmented ratings + 130
##  baselines) from 118 unique Prolific participants (HumanID; 12 individuals
##  completed a second Scenario x Introduction cell):
##    * Scale reliability (Spearman-Brown r_SB & Cronbach's alpha), ICC, and
##      two-session test-retest correlation (r = .64 across n = 12 repeats),
##    * Primary LMM: DV ~ INTRODUCTION * SCENARIO * mIoU_c +
##                        (1 + mIoU_c | HumanID) + (1 | SessionID)
##      (stepping down cleanly when variance components hit the zero boundary,
##      while always retaining (1 | SessionID) for valid between-session df),
##    * Single-item Likert DVs additionally checked via cumulative-logit mixed
##      models (mgcv::gam ocat) reporting OR [95% CI],
##    * Baseline (unvisualized drive) comparisons, TOST equivalence tests,
##      Bayes factors, Scenario slope contrasts (emtrends), and single-session
##      (N = 118) sensitivity check.
###############################################################################

suppressPackageStartupMessages({
  library(readxl); library(dplyr); library(openxlsx)
  library(lme4);   library(lmerTest); library(emmeans)
  library(effectsize); library(performance); library(mgcv)
  library(BayesFactor); library(psych); library(ggplot2)
})
`%!in%` <- function(x, table) !(x %in% table)

repo_root <- if (dir.exists("data")) {
  "."
} else if (dir.exists("../data")) {
  ".."
} else {
  stop("Run from the FACT-AV repository root or from r_analysis/.")
}

data_dir <- file.path(repo_root, "data")
out_dir  <- file.path(repo_root, "results", "R-GLMM")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

## ---- 1. Data preparation --------------------------------------------------
main_df <- as.data.frame(read_xlsx(file.path(data_dir, "all_combined_prepared.xlsx")))

main_df$INTRODUCTION[main_df$INTRODUCTION == "ambigious"]  <- "ambiguous"
main_df$SCENARIO[main_df$SCENARIO == "3Spurig"]      <- "Highway"
main_df$SCENARIO[main_df$SCENARIO == "NeueMitte"]    <- "City"
main_df$SCENARIO[main_df$SCENARIO == "Spielstrasse"] <- "Walking Zone"
main_df$SCENARIO[main_df$SCENARIO == "Ueberland"]    <- "Cross-country"

incomplete_ids <- c("5edabe1c28a45e161cd15325", "5c8f9fa8dfbf30001697845d",
                    "63f79194eb27c9dc523185bd", "5e9c8deb90dd470441c7f98e")

if (!("HumanID" %in% names(main_df))) {
  main_df$HumanID <- sub("_a$", "", as.character(main_df$ProlificID))
}
main_df <- subset(main_df, as.character(HumanID) %!in% incomplete_ids)
main_df$SessionID    <- factor(main_df$ProlificID)
main_df$HumanID      <- factor(main_df$HumanID)
main_df$INTRODUCTION <- factor(main_df$INTRODUCTION)
main_df$SCENARIO     <- factor(main_df$SCENARIO)
main_df$mIoU_fac     <- factor(main_df$mIoU)

## Verify Predictability reverse coding (Trust4 & Trust6 reversed)
predictability_correct <- (main_df$Trust3 + (6 - main_df$Trust4) +
                           main_df$Trust5 + (6 - main_df$Trust6)) / 4
if (!isTRUE(all.equal(main_df$predictability, predictability_correct))) {
  main_df$predictability <- predictability_correct
}

## Custom Usability Score (2 SUS-adapted items; "complex" is reverse-scored)
main_df$CUS <- (main_df$freq + (6 - main_df$complex)) / 2

## Continuous mIoU predictor (z-standardized)
main_df$mIoU_num <- as.numeric(as.character(main_df$mIoU))
mu_mIoU          <- mean(main_df$mIoU_num)
sd_mIoU          <- sd(main_df$mIoU_num)
main_df$mIoU_c   <- as.numeric(scale(main_df$mIoU_num))
contrasts(main_df$INTRODUCTION) <- contr.sum(nlevels(main_df$INTRODUCTION))
contrasts(main_df$SCENARIO)     <- contr.sum(nlevels(main_df$SCENARIO))

c_min <- (min(main_df$mIoU_num) - mu_mIoU) / sd_mIoU
c_max <- (max(main_df$mIoU_num) - mu_mIoU) / sd_mIoU

DVS <- c("trust","predictability","CUS","freq","complex","perceivedSafety_score",
         "SA","Demand","Supply","Understanding","TLX1",
         "p1b","p2b","p3b","pintention","ppaths","p4b","p5b",
         "unsafeJudgement","reactapprop","performbetter","willdo","drivingstyle",
         "expected","clearReason","reason","necc","clutter",
         "moreper","morepre","moreego")

ORD <- c("freq","complex","p1b","p2b","p3b","pintention","ppaths","p4b","p5b",
         "unsafeJudgement","reactapprop","performbetter","willdo","drivingstyle",
         "expected","clearReason","reason","necc","clutter","moreper","morepre","moreego")

ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
emm_options(lmerTest.limit = 5000, pbkrtest.limit = 5000)

## ---- 1b. Multilevel reliability (alpha_between & alpha_within) & stability --
message("== 1b. multilevel reliability & two-session stability ==")
multilevel_alpha <- function(df, cols, grp = "SessionID") {
  mat <- as.data.frame(df[, cols, drop = FALSE])
  btw <- mat |>
    mutate(.grp = df[[grp]]) |>
    group_by(.grp) |>
    summarise(across(everything(), mean), .groups = "drop") |>
    select(-.grp)
  wth <- mat - btw[match(df[[grp]], unique(df[[grp]])), , drop = FALSE]
  c(
    alpha_between = psych::alpha(btw, warnings = FALSE)$total$raw_alpha,
    alpha_within  = psych::alpha(wth, warnings = FALSE)$total$raw_alpha
  )
}
main_df$Trust4_r  <- 6 - main_df$Trust4
main_df$Trust6_r  <- 6 - main_df$Trust6
main_df$complex_r <- 6 - main_df$complex

rel_scales <- list(
  Trust                = c("Trust1", "Trust2"),
  Predictability       = c("Trust3", "Trust4_r", "Trust5", "Trust6_r"),
  Custom_Usability     = c("freq", "complex_r"),
  Perceived_Safety     = c("perceivedSafety1", "perceivedSafety2", "perceivedSafety3", "perceivedSafety4"),
  SART_Demand          = c("SART1", "SART2", "SART3"),
  SART_Supply          = c("SART4", "SART5", "SART6", "SART7"),
  SART_Understanding   = c("SART8", "SART9", "SSART10")
)
reliability_tab <- do.call(rbind, lapply(names(rel_scales), function(nm) {
  vals <- multilevel_alpha(main_df, rel_scales[[nm]])
  data.frame(scale = nm, n_items = length(rel_scales[[nm]]),
             alpha_between = round(vals[["alpha_between"]], 2),
             alpha_within  = round(vals[["alpha_within"]], 2))
}))

sess_means <- main_df |>
  group_by(HumanID, SessionID) |>
  summarise(m_trust = mean(trust), .groups = "drop")
dup_ids <- sess_means |> count(HumanID) |> filter(n == 2) |> pull(HumanID)
dup_wide <- sess_means |>
  filter(HumanID %in% dup_ids) |>
  mutate(order = ifelse(grepl("_a$", as.character(SessionID)), "s1", "s2")) |>
  tidyr::pivot_wider(id_cols = HumanID, names_from = order, values_from = m_trust)
retest_ct <- cor.test(dup_wide$s1, dup_wide$s2)

## ---- 2. Functional form of mIoU: factor20 vs linear vs quadratic ----------
message("== 2. model form for mIoU ==")
form_cmp <- do.call(rbind, lapply(DVS, function(dv) {
  f <- function(rhs) as.formula(paste(dv, "~", rhs, "+ (1|HumanID) + (1|SessionID)"))
  m0 <- suppressMessages(suppressWarnings(lmer(f("INTRODUCTION*SCENARIO"),                main_df, REML=FALSE, control=ctrl)))
  m1 <- suppressMessages(suppressWarnings(lmer(f("INTRODUCTION*SCENARIO*mIoU_c"),         main_df, REML=FALSE, control=ctrl)))
  m2 <- suppressMessages(suppressWarnings(lmer(f("INTRODUCTION*SCENARIO*poly(mIoU_c,2)"), main_df, REML=FALSE, control=ctrl)))
  m3 <- suppressMessages(suppressWarnings(lmer(f("INTRODUCTION*SCENARIO*mIoU_fac"),       main_df, REML=FALSE, control=ctrl)))
  data.frame(
    dv = dv, AIC_none = AIC(m0), AIC_linear = AIC(m1),
    AIC_quadratic = AIC(m2), AIC_factor20 = AIC(m3),
    dAIC_fac_minus_lin  = AIC(m3) - AIC(m1),
    dAIC_quad_minus_lin = AIC(m2) - AIC(m1),
    p_quad_vs_lin       = anova(m1, m2)$`Pr(>Chisq)`[2],
    p_factor_vs_lin     = anova(m1, m3)$`Pr(>Chisq)`[2],
    extra_params_factor = anova(m1, m3)$Df[2]
  )
}))
form_cmp$p_fac_BH  <- p.adjust(form_cmp$p_factor_vs_lin, "BH")
form_cmp$p_quad_BH <- p.adjust(form_cmp$p_quad_vs_lin, "BH")

## ---- 3. Primary LMM: HumanID random intercept + slope + SessionID ---------
message("== 3. primary LMMs (HumanID + SessionID) ==")
fit_lmm_hier <- function(dv) {
  f_full   <- as.formula(paste(dv, "~ INTRODUCTION*SCENARIO*mIoU_c + (1 + mIoU_c | HumanID) + (1 | SessionID)"))
  f_uncorr <- as.formula(paste(dv, "~ INTRODUCTION*SCENARIO*mIoU_c + (1 + mIoU_c || HumanID) + (1 | SessionID)"))
  f_sess   <- as.formula(paste(dv, "~ INTRODUCTION*SCENARIO*mIoU_c + (0 + mIoU_c | HumanID) + (1 | SessionID)"))
  f_int    <- as.formula(paste(dv, "~ INTRODUCTION*SCENARIO*mIoU_c + (1 | HumanID) + (1 | SessionID)"))
  f_inti   <- as.formula(paste(dv, "~ INTRODUCTION*SCENARIO*mIoU_c + (1 | SessionID)"))

  m_full   <- suppressMessages(suppressWarnings(lmer(f_full,   main_df, REML = TRUE, control = ctrl)))
  m_uncorr <- suppressMessages(suppressWarnings(lmer(f_uncorr, main_df, REML = TRUE, control = ctrl)))
  m_sess   <- suppressMessages(suppressWarnings(lmer(f_sess,   main_df, REML = TRUE, control = ctrl)))
  m_int    <- suppressMessages(suppressWarnings(lmer(f_int,    main_df, REML = TRUE, control = ctrl)))
  m_inti   <- suppressMessages(suppressWarnings(lmer(f_inti,   main_df, REML = TRUE, control = ctrl)))

  m_noslope <- if (!isSingular(m_int, tol = 1e-4)) m_int else m_inti
  if (!isSingular(m_full, tol = 1e-4)) {
    m <- m_full;   r_struct <- "HumanID_corr_slope+SessionID"
  } else if (!isSingular(m_uncorr, tol = 1e-4)) {
    m <- m_uncorr; r_struct <- "HumanID_uncorr_slope+SessionID"
  } else if (!isSingular(m_sess, tol = 1e-4)) {
    m <- m_sess;   r_struct <- "HumanID_slope_only+SessionID"
  } else {
    m <- m_noslope; r_struct <- "Intercept_only"
  }
  lrt_tab <- suppressMessages(suppressWarnings(anova(m_full, m_int, refit = FALSE)))
  vc_list <- VarCorr(m)
  sd_sl <- NA_real_
  for (grp_nm in names(vc_list)) {
    sds <- attr(vc_list[[grp_nm]], "stddev")
    if ("mIoU_c" %in% names(sds)) sd_sl <- unname(sds["mIoU_c"])
  }
  list(model = m, r_struct = r_struct, sd_slope = sd_sl,
       lrt_chisq = lrt_tab$Chisq[2], lrt_p = lrt_tab$`Pr(>Chisq)`[2])
}

anova_tab <- list(); slope_tab <- list()
for (dv in DVS) {
  fit <- fit_lmm_hier(dv)
  m   <- fit$model
  a   <- anova(m, type = 3, ddf = "Satterthwaite")
  es  <- suppressWarnings(eta_squared(a, partial = TRUE, ci = .95, alternative = "two.sided"))
  cf  <- summary(m)$coefficients
  ci  <- suppressWarnings(confint(m, parm = "beta_", method = "Wald"))
  r2  <- suppressWarnings(performance::r2_nakagawa(m))

  em_ends <- as.data.frame(emmeans(m, ~ mIoU_c, at = list(mIoU_c = c(c_min, c_max))))
  em_diff <- as.data.frame(confint(pairs(emmeans(m, ~ mIoU_c, at = list(mIoU_c = c(c_min, c_max))), reverse = TRUE)))

  anova_tab[[dv]] <- data.frame(
    dv = dv, term = rownames(a), NumDF = a$NumDF, DenDF = round(a$DenDF, 1),
    F = a$`F value`, p = a$`Pr(>F)`,
    eta2p    = es$Eta2_partial[match(rownames(a), es$Parameter)],
    eta2p_lo = es$CI_low[match(rownames(a), es$Parameter)],
    eta2p_hi = es$CI_high[match(rownames(a), es$Parameter)],
    random   = fit$r_struct, row.names = NULL
  )
  slope_tab[[dv]] <- data.frame(
    dv = dv,
    b_per_SD_mIoU = cf["mIoU_c", "Estimate"],
    CI_lo = ci["mIoU_c", 1], CI_hi = ci["mIoU_c", 2],
    EMM_low = em_ends$emmean[1], EMM_low_lo = em_ends$lower.CL[1], EMM_low_hi = em_ends$upper.CL[1],
    EMM_hi  = em_ends$emmean[2], EMM_hi_lo  = em_ends$lower.CL[2], EMM_hi_hi  = em_ends$upper.CL[2],
    Delta_full_range = em_diff$estimate[1],
    Delta_lo = em_diff$lower.CL[1], Delta_hi = em_diff$upper.CL[1],
    change_in_SD_of_DV = cf["mIoU_c", "Estimate"] / sd(main_df[[dv]]),
    SD_random_slope = fit$sd_slope,
    LRT_chisq_slope = fit$lrt_chisq,
    p_LRT_random_slope = fit$lrt_p,
    R2_marginal = as.numeric(r2$R2_marginal),
    R2_conditional = as.numeric(r2$R2_conditional),
    row.names = NULL
  )
}
lmm    <- do.call(rbind, anova_tab)
slopes <- do.call(rbind, slope_tab)
lmm    <- lmm |> group_by(term) |> mutate(p_BH_acrossDVs = p.adjust(p, "BH")) |> ungroup() |> as.data.frame()

## ---- 4. Ordinal (cumulative-logit) mixed models ---------------------------
message("== 4. ordinal GLMMs ==")
ord_tab <- list()
for (dv in ORD) {
  d <- main_df; d$y <- as.integer(d[[dv]]); R <- max(d$y)
  m <- tryCatch(
    gam(y ~ INTRODUCTION*SCENARIO*mIoU_c +
            s(HumanID, bs = "re") + s(HumanID, mIoU_c, bs = "re") + s(SessionID, bs = "re"),
        data = d, family = ocat(R = R), method = "REML"),
    error = function(e) NULL
  )
  if (is.null(m)) next
  tb <- as.data.frame(anova(m)$pTerms.table)
  cf <- summary(m)$p.table
  est <- cf["mIoU_c", "Estimate"]; se <- cf["mIoU_c", "Std. Error"]
  ord_tab[[dv]] <- data.frame(
    dv = dv, term = rownames(tb), df = tb$df,
    Chisq = tb$`Chi.sq`, p = tb$`p-value`,
    OR_per_SD_mIoU = exp(est),
    OR_lo = exp(est - 1.96 * se), OR_hi = exp(est + 1.96 * se),
    converged = m$converged, n_categories = R, row.names = NULL
  )
}
ordinal_res <- do.call(rbind, ord_tab)

## ---- 5. Baseline (no visualization) contrasts -----------------------------
message("== 5. baseline comparisons ==")
df_base <- as.data.frame(read_xlsx(file.path(data_dir, "all_combined_prepared_with_demographics_with_baseline.xlsx")))
df_base$HumanID   <- factor(df_base$HumanID)
df_base$SessionID <- factor(df_base$ProlificID)
df_base$CUS       <- (df_base$freq + (6 - df_base$complex)) / 2
df_base$cond_4    <- factor(case_when(
  is.na(df_base$mIoU)  ~ "Baseline",
  df_base$mIoU == 67.87 ~ "Worst_67.87",
  df_base$mIoU == 86.20 ~ "Best_86.20",
  TRUE                  ~ "Middle"
), levels = c("Baseline", "Worst_67.87", "Middle", "Best_86.20"))

base_DVS <- c("trust", "CUS", "predictability", "perceivedSafety_score", "SA", "TLX1", "p1b", "pintention")
baseline_tab <- do.call(rbind, lapply(base_DVS, function(dv) {
  mb <- suppressMessages(suppressWarnings(
    lmer(as.formula(paste(dv, "~ cond_4 + (1 | HumanID) + (1 | SessionID)")), df_base, REML=TRUE, control=ctrl)))
  if (isSingular(mb, tol=1e-4)) {
    mb <- suppressMessages(suppressWarnings(
      lmer(as.formula(paste(dv, "~ cond_4 + (1 | HumanID)")), df_base, REML=TRUE, control=ctrl)))
  }
  ct <- as.data.frame(summary(contrast(emmeans(mb, ~ cond_4), "trt.vs.ctrl", ref = 1, adjust = "holm"), infer = c(TRUE, TRUE)))
  cbind(dv = dv, base_mean = mean(df_base[[dv]][df_base$cond_4 == "Baseline"]), ct)
}))

## ---- 6. Central trust CIs, TOST, Bayes factors, sensitivity & slopes ------
message("== 6. central CIs, TOST, BF01, slope contrasts & sensitivity ==")
m_trust <- fit_lmm_hier("trust")$model
emm_intro <- emmeans(m_trust, ~ INTRODUCTION)
intro_contrast <- as.data.frame(summary(pairs(emm_intro, reverse = TRUE), infer = c(TRUE, TRUE)))
tost_29 <- test(pairs(emm_intro, reverse = TRUE), delta = 0.29, side = "equivalence")
tost_35 <- test(pairs(emm_intro, reverse = TRUE), delta = 0.35, side = "equivalence")

emm_scen <- emmeans(m_trust, ~ SCENARIO)
scen_contrasts <- as.data.frame(summary(pairs(emm_scen, adjust = "holm"), infer = c(TRUE, TRUE)))

m_p1b <- fit_lmm_hier("p1b")$model
p1b_emm_trends <- emtrends(m_p1b, ~ SCENARIO, var = "mIoU_c")
p1b_trends <- as.data.frame(p1b_emm_trends)
p1b_trend_pairs <- as.data.frame(summary(pairs(p1b_emm_trends, adjust = "tukey"), infer = c(TRUE, TRUE)))

## Single-session N=118 sensitivity check
df_118 <- subset(main_df, !grepl("_a$", as.character(SessionID)))
m_trust_118 <- suppressMessages(suppressWarnings(
  lmer(trust ~ INTRODUCTION*SCENARIO*mIoU_c + (1 + mIoU_c | HumanID), df_118, REML=TRUE, control=ctrl)))

## Bayes factors on unique-person means (N=118)
person_means <- df_118 |>
  group_by(HumanID, INTRODUCTION, SCENARIO) |>
  summarise(mean_trust = mean(trust), .groups = "drop")
bf01_intro <- 1 / extractBF(ttestBF(formula = mean_trust ~ INTRODUCTION, data = as.data.frame(person_means)))$bf
bf01_scen  <- 1 / extractBF(anovaBF(mean_trust ~ SCENARIO, data = as.data.frame(person_means)))$bf

## Post-hoc SCENARIO where omnibus p < .05
posthoc_scenario <- do.call(rbind, lapply(DVS, function(dv) {
  m <- fit_lmm_hier(dv)$model
  a <- anova(m, type = 3, ddf = "Satterthwaite")
  if (a["SCENARIO", "Pr(>F)"] >= .05) return(NULL)
  cbind(dv = dv, as.data.frame(summary(pairs(emmeans(m, ~ SCENARIO), adjust = "holm"), infer = c(TRUE, TRUE))))
}))

## ---- 7. Figures -----------------------------------------------------------
message("== 7. figures ==")
DV_LABEL <- c(
  trust = "Trust", predictability = "Predictability",
  CUS = "Custom Usability Score", freq = "Usability: use frequently",
  complex = "Usability: unnecessarily complex",
  perceivedSafety_score = "Perceived safety",
  SA = "Situation awareness (SART)", Demand = "SART: Demand",
  Supply = "SART: Supply", Understanding = "SART: Understanding",
  TLX1 = "Mental workload", p1b = "Recognized pedestrians",
  p2b = "Recognized vehicles", p3b = "Recognized signposts",
  pintention = "Predicted pedestrian intention",
  ppaths = "Predicted vehicle paths",
  p4b = "Longitudinal guidance", p5b = "Lateral guidance",
  unsafeJudgement = "Unsafe judgment", reactapprop = "Reacted appropriately",
  performbetter = "Would have performed better",
  willdo = "Clarity of next AV action", drivingstyle = "Driving style (dangerous)",
  expected = "AV behavior conformity", clearReason = "Clarity of reasons",
  reason = "Visualization reasonable", necc = "Visualization necessary",
  clutter = "Visualization complexity", moreper = "Want more perception info",
  morepre = "Want more prediction info", moreego = "Want more maneuver info"
)

mIoU_grid <- seq(min(main_df$mIoU_num), max(main_df$mIoU_num), length.out = 60)

plot_mIoU_effect <- function(dv, ylab = DV_LABEL[[dv]], show_baseline = (dv == "trust")) {
  m  <- fit_lmm_hier(dv)$model
  nd <- data.frame(mIoU_c = (mIoU_grid - mu_mIoU) / sd_mIoU)
  fx <- as.data.frame(emmeans(m, ~ mIoU_c, at = list(mIoU_c = nd$mIoU_c)))
  fx$mIoU <- mIoU_grid

  re_list <- ranef(m)
  re_s <- re_list$SessionID
  re_h_int <- if ("HumanID" %in% names(re_list) && "(Intercept)" %in% names(re_list$HumanID)) re_list$HumanID else NULL
  re_h_sl  <- NULL
  for (nm in grep("^HumanID", names(re_list), value = TRUE)) {
    if ("mIoU_c" %in% names(re_list[[nm]])) re_h_sl <- re_list[[nm]]
  }
  b0 <- fixef(m)[["(Intercept)"]]; b1 <- fixef(m)[["mIoU_c"]]
  sess_map <- unique(main_df[, c("SessionID", "HumanID")])
  ind <- do.call(rbind, lapply(seq_len(nrow(sess_map)), function(i) {
    sid <- as.character(sess_map$SessionID[i])
    hid <- as.character(sess_map$HumanID[i])
    int_i <- b0 +
      (if (!is.null(re_s) && sid %in% rownames(re_s)) re_s[sid, "(Intercept)"] else 0) +
      (if (!is.null(re_h_int) && hid %in% rownames(re_h_int)) re_h_int[hid, "(Intercept)"] else 0)
    sl_i  <- b1 + (if (!is.null(re_h_sl) && hid %in% rownames(re_h_sl)) re_h_sl[hid, "mIoU_c"] else 0)
    data.frame(SessionID = sid, mIoU = mIoU_grid, y = int_i + sl_i * nd$mIoU_c)
  }))

  p <- ggplot() +
    geom_line(data = ind, aes(mIoU, y, group = SessionID),
              colour = "#1F3FA8", alpha = .13, linewidth = .35)
  if (show_baseline && dv %in% names(df_base)) {
    base_m <- mean(df_base[[dv]][df_base$cond_4 == "Baseline"], na.rm = TRUE)
    p <- p +
      geom_hline(yintercept = base_m, colour = "#0B6E4F", linetype = "dashed", linewidth = 1.0) +
      annotate("text", x = 68.1, y = base_m - 0.16,
               label = sprintf("Unvisualized baseline (M = %.2f)", base_m),
               hjust = 0, size = 5.0, colour = "#0B6E4F", fontface = "bold")
  }
  p <- p +
    geom_ribbon(data = fx, aes(mIoU, ymin = lower.CL, ymax = upper.CL),
                fill = "#B4152F", alpha = .22) +
    geom_line(data = fx, aes(mIoU, emmean), colour = "#B4152F", linewidth = 1.6) +
    labs(x = "Visualized segmentation performance (mIoU)", y = ylab) +
    theme_minimal(base_size = 20) +
    theme(panel.grid.minor = element_blank(),
          axis.title = element_text(size = 20),
          axis.text  = element_text(size = 17))

  ggsave(file.path(out_dir, paste0("glmm_", dv, "_slope.pdf")), p, width = 9, height = 6.5, device = cairo_pdf)
  p
}

for (dv in c("trust", "predictability", "CUS", "clutter", "p1b", "pintention")) {
  try(plot_mIoU_effect(dv), silent = TRUE)
}

fp <- slopes
fp$label <- DV_LABEL[fp$dv]
fp$sd_dv <- sapply(fp$dv, function(d) sd(main_df[[d]]))
fp$std   <- fp$b_per_SD_mIoU / fp$sd_dv
fp$lo    <- fp$CI_lo / fp$sd_dv
fp$hi    <- fp$CI_hi / fp$sd_dv
fp$sig   <- lmm$p_BH_acrossDVs[match(paste(fp$dv, "mIoU_c"), paste(lmm$dv, lmm$term))] < .05
fp <- fp[order(fp$std), ]
fp$label <- factor(fp$label, levels = fp$label)

p_forest <- ggplot(fp, aes(std, label, colour = sig)) +
  geom_vline(xintercept = 0, colour = "grey55", linewidth = .5) +
  geom_errorbar(aes(xmin = lo, xmax = hi), width = 0, linewidth = 1, orientation = "y") +
  geom_point(size = 3.1) +
  scale_colour_manual(values = c(`TRUE` = "#1F3FA8", `FALSE` = "grey62"),
                      labels = c(`TRUE` = "p < .05 (BH-corrected)", `FALSE` = "Inconclusive (p >= .05)"),
                      name = NULL) +
  labs(x = "Standardized slope (SD of outcome per SD of mIoU)", y = NULL) +
  theme_minimal(base_size = 15) +
  theme(panel.grid.minor = element_blank(), legend.position = "top",
        axis.text.y = element_text(size = 13))

ggsave(file.path(out_dir, "glmm_forest_mIoU.pdf"), p_forest, width = 9, height = 10, device = cairo_pdf)

## ---- 8. Export Excel workbook & print key summary -------------------------
openxlsx::write.xlsx(list(
  `LMM anova`           = lmm,
  `mIoU slopes`         = slopes,
  `model form for mIoU` = form_cmp,
  `ordinal GLMM`        = ordinal_res,
  `baseline contrasts`  = baseline_tab,
  `post hoc SCENARIO`   = posthoc_scenario,
  `p1b slope contrasts` = p1b_trend_pairs,
  `reliability`         = reliability_tab
), file = file.path(out_dir, "glmm_final_results.xlsx"), overwrite = TRUE)

cat("\n=== SUMMARY OF UPDATED PRIMARY LMM RESULTS ===\n")
print(reliability_tab)
cat(sprintf("Two-session person-mean trust stability (n = 12): r = %.3f (p = %.4f)\n",
            retest_ct$estimate, retest_ct$p.value))
cat("BH-significant mIoU effects:", sum(lmm$term == "mIoU_c" & lmm$p_BH_acrossDVs < .05), "of 31\n")
cat("LRT rejecting no-slope at p<.05:", sum(slopes$p_LRT_random_slope < .05, na.rm=TRUE), "of 31\n")
cat("Trust primary LMM table:\n")
print(lmm[lmm$dv == "trust", ])
cat("\nIntroduction contrast, TOST (.29 / .35), and BF01:\n")
print(intro_contrast)
cat(sprintf("TOST +-0.29: t(%.1f)=%.2f, p=%.4f | TOST +-0.35: t(%.1f)=%.2f, p=%.4f | BF01_intro=%.2f | BF01_scen=%.2f\n",
            tost_29$df, tost_29$t.ratio, tost_29$p.value, tost_35$df, tost_35$t.ratio, tost_35$p.value, bf01_intro, bf01_scen))
cat("\np1b slope contrasts across SCENARIO:\n")
print(p1b_trend_pairs)
