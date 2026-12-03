###############################################################################
##  demographics_final.R -- summarizes person-level (N = 118 unique individuals)
##  and session-level (130 completed sessions) demographics directly from the
##  committed unified dataset data/all_combined_prepared_with_demographics_with_baseline.xlsx.
###############################################################################

suppressPackageStartupMessages({
  library(dplyr)
  library(readxl)
})

repo_root <- if (dir.exists("data")) {
  "."
} else if (dir.exists("../data")) {
  ".."
} else {
  stop("Run from the FACT-AV repository root or from r_analysis/.")
}

data_fp <- file.path(repo_root, "data", "all_combined_prepared_with_demographics_with_baseline.xlsx")
df_all <- read_excel(data_fp)

sessions_130 <- df_all %>%
  distinct(ProlificID, .keep_all = TRUE) %>%
  mutate(
    Gender_lbl = recode(as.character(Gender), "A1" = "Women", "A2" = "Men", "A3" = "Non-binary"),
    Education_lbl = recode(as.character(Education),
                           "A3" = "High school", "A4" = "College", "A5" = "Vocational training"),
    Job_lbl = recode(as.character(Job),
                     "A2" = "College student", "A3" = "Employee", "A4" = "Self-employed",
                     "A5" = "Jobseeker", "A6" = "Other"),
    DrivingFreq_lbl = recode(as.character(DrivingFrequency),
                             "A1" = "Daily", "A2" = "Working days", "A3" = "3-4 times/week",
                             "A4" = "Once/week", "A5" = "1-3 times/month", "A6" = "<1 time/month"),
    Distance_lbl = recode(as.character(Distance),
                          "A1" = "<7,000 km", "A2" = "7,000-14,999 km", "A3" = "15,000-24,999 km",
                          "A4" = "25,000-32,999 km", "A5" = ">=33,000 km")
  )

# Match exact person-level deduplication order (first session encountered per HumanID)
unique_118 <- sessions_130 %>%
  arrange(desc(grepl("_a$", as.character(ProlificID)))) %>%
  distinct(HumanID, .keep_all = TRUE)

cat(sprintf("=== SAMPLE OVERVIEW: %d sessions from N = %d unique participants ===\n",
            nrow(sessions_130), nrow(unique_118)))
cat(sprintf("Age: M = %.2f, SD = %.2f, range = [%d, %d]\n",
            mean(unique_118$Age), sd(unique_118$Age), min(unique_118$Age), max(unique_118$Age)))
cat("Gender counts & %:\n")
print(table(unique_118$Gender_lbl))
print(round(prop.table(table(unique_118$Gender_lbl)) * 100, 2))
cat("Education counts & %:\n")
print(table(unique_118$Education_lbl))
print(round(prop.table(table(unique_118$Education_lbl)) * 100, 2))
cat("Employment counts:\n")
print(table(unique_118$Job_lbl))
cat(sprintf("Driver's license years: M = %.2f, SD = %.2f\n",
            mean(unique_118$License), sd(unique_118$License)))
cat("Driving frequency:\n")
print(table(unique_118$DrivingFreq_lbl))
cat("Annual driving distance:\n")
print(table(unique_118$Distance_lbl))
cat("\nCell counts across the 8 Scenario x Introduction conditions (130 sessions):\n")
print(table(sessions_130$SCENARIO, sessions_130$INTRODUCTION))
