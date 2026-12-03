###############################################################################
##  preparation.R -- builds the unified analysis datasets from raw survey files
##
##  Outputs in data/ (all excluding the 4 sessions with per-trial correctDNC
##  attention-check failures):
##    data/all_combined_prepared_with_demographics_with_baseline.xlsx  2730 rows
##    data/all_combined_prepared_with_demographics.xlsx                2600 rows
##    data/all_combined_prepared.xlsx                                  2600 rows
##
##  Sample structure:
##    134 completed LimeSurvey sessions across the 8 Scenario x Introduction
##    surveys -> minus 4 sessions with trial-level attention-check exclusions
##    (correctDNC == "N" on 1, 2, 9, and 14 trials) = 130 complete 21-trial
##    sessions from 118 unique Prolific participants (HumanID; 12 individuals
##    completed two separate survey cells, distinguished in ProlificID via "_a").
###############################################################################

suppressPackageStartupMessages({
  library(tidyverse)
  library(readxl)
  library(writexl)
})

repo_root <- if (dir.exists("data")) {
  "."
} else if (dir.exists("../data")) {
  ".."
} else {
  stop("Run from the FACT-AV repository root or from r_analysis/.")
}

raw_dir <- file.path(repo_root, "survey_transformed_with_demo")
if (!dir.exists(raw_dir)) {
  stop(
    "Raw per-cell LimeSurvey exports directory not found at ", raw_dir, ".\n",
    "The pre-built unified datasets produced by this script are already ",
    "committed under data/*.xlsx."
  )
}

files <- sort(list.files(path = raw_dir, pattern = "\\.xlsx$"))
main_df <- data.frame()
for (file in files) {
  temp_df <- read_excel(file.path(raw_dir, file))
  main_df <- bind_rows(main_df, temp_df)
}

main_df[, 13:55] <- lapply(main_df[, 13:55], as.numeric)

## Composite scale scores
# Trust in Automation -- Trust subscale (Koerber 2018), 2 items (1..5)
main_df$trust <- (main_df$Trust1 + main_df$Trust2) / 2.0

# Trust in Automation -- Predictability/Understandability subscale, 4 items (1..5)
# Trust4 ("reacts unpredictably") and Trust6 ("difficult to identify...") are reverse-keyed
main_df$predictability <- (main_df$Trust3 + (6 - main_df$Trust4) +
                           main_df$Trust5 + (6 - main_df$Trust6)) / 4.0

# Perceived safety, 4 semantic differentials (-3..+3; Faas et al. 2020)
main_df$perceivedSafety_score <- (main_df$perceivedSafety1 + main_df$perceivedSafety2 +
                                  main_df$perceivedSafety3 + main_df$perceivedSafety4) / 4.0

# SART (10-D; Taylor 2017)
main_df$Demand        <- main_df$SART1 + main_df$SART2 + main_df$SART3
main_df$Supply        <- main_df$SART4 + main_df$SART5 + main_df$SART6 + main_df$SART7
main_df$Understanding <- main_df$SART8 + main_df$SART9 + main_df$SSART10
main_df$SA            <- main_df$Understanding - (main_df$Demand - main_df$Supply)

# Drop trial rows skipped by per-trial correctDNC check
main_df <- na.omit(main_df)

# Extract numeric mIoU (NA for unvisualized baseline drive)
main_df <- main_df %>%
  mutate(mIoU = as.numeric(gsub("_", ".", str_extract(NETWORK, "(?<=-)[0-9]+_[0-9]+"))))

# Preserve person identifier (HumanID) and session identifier (ProlificID, with "_a" for first of two sessions)
main_df <- main_df %>%
  mutate(HumanID = as.character(ProlificID)) %>%
  group_by(HumanID) %>%
  mutate(
    INTRODUCTION = recode(INTRODUCTION, "ambigious" = "ambiguous"),
    SCENARIO     = recode(SCENARIO,
                          "3Spurig"      = "Highway",
                          "NeueMitte"    = "City",
                          "Spielstrasse" = "Walking Zone",
                          "Ueberland"    = "Cross-country"),
    combination  = paste(SCENARIO, INTRODUCTION),
    ProlificID   = ifelse(combination == last(combination),
                          as.character(HumanID), paste0(HumanID, "_a"))
  ) %>%
  ungroup()

# Exclude the 4 sessions with trial-level correctDNC attention failures (7, 12, 19, 20 of 21 trials valid)
incomplete_ids <- c(
  "5edabe1c28a45e161cd15325",   #  7 of 21 trials valid (14 correctDNC failures)
  "5c8f9fa8dfbf30001697845d",   # 12 of 21 trials valid ( 9 correctDNC failures)
  "5e9c8deb90dd470441c7f98e",   # 19 of 21 trials valid ( 2 correctDNC failures)
  "63f79194eb27c9dc523185bd"    # 20 of 21 trials valid ( 1 correctDNC failure)
)

main_df <- main_df %>%
  filter(!(HumanID %in% incomplete_ids)) %>%
  mutate(
    ProlificID = as.factor(ProlificID),
    HumanID    = as.factor(HumanID)
  )

stopifnot(
  nrow(main_df) == 2730,
  length(unique(main_df$ProlificID)) == 130,
  length(unique(main_df$HumanID)) == 118
)

out_dir <- file.path(repo_root, "data")
writexl::write_xlsx(main_df, file.path(out_dir, "all_combined_prepared_with_demographics_with_baseline.xlsx"))

seg_with_demo_df <- main_df %>% filter(!is.na(mIoU))
stopifnot(
  nrow(seg_with_demo_df) == 2600,
  length(unique(seg_with_demo_df$ProlificID)) == 130,
  length(unique(seg_with_demo_df$HumanID)) == 118
)
writexl::write_xlsx(seg_with_demo_df, file.path(out_dir, "all_combined_prepared_with_demographics.xlsx"))

demographic_cols <- c("Distance", "DrivingFrequency", "License", "Job", "Education", "Gender", "Age")
analysis_df <- seg_with_demo_df %>% select(-any_of(demographic_cols))
writexl::write_xlsx(analysis_df, file.path(out_dir, "all_combined_prepared.xlsx"))

cat("Wrote 3 unified files under data/ (130 complete sessions from 118 unique participants).\n")
