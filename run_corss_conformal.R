# ==============================================================================
# Cross-Conformal Prediction Function
# Refactored from pipeline
# ==============================================================================

#' Run Cross-Conformal Prediction
#'
#' @param calib_file_pattern String. Sprintf pattern for calibration files (e.g., 'path/to/calib_fold%d.csv')
#' @param test_file_pattern String. Sprintf pattern for test files (e.g., 'path/to/test_fold%d.csv')
#' @param output_file String. Path where the resulting CSV will be saved.
#' @param alpha Numeric. Significance level (default 0.05 for 95% confidence).
#' @param k_folds Integer. Number of folds (default 10).
#' @param col_true_label String. Column name for ground truth (default "Ground.Truth").
#' @param col_pred_prob String. Column name for predicted probability (default "Probability").
#' @param col_id String. Optional column name for Patient/Row ID (e.g., "PatientID"). If provided, it is added to the output.
#'
#' @return A data frame containing p-values, average probabilities, and prediction sets.
run_cross_conformal <- function(calib_file_pattern, 
                                test_file_pattern, 
                                output_file, 
                                alpha = 0.05, 
                                k_folds = 10,
                                col_true_label = "Ground.Truth",
                                col_pred_prob = "Probability",
                                col_id = NULL) {
  
  cat("------------------------------------------------------------\n")
  cat("Starting Cross-Conformal Prediction\n")
  cat(sprintf("Folds: %d | Alpha: %.2f\n", k_folds, alpha))
  cat("------------------------------------------------------------\n")
  
  # --- 1. Helper: Conformity Score ---
  # Higher score = More conforming
  calculate_conformity <- function(probabilities, labels) {
    ifelse(labels == 1, probabilities, 1 - probabilities)
  }
  
  # --- 2. Initialization ---
  
  # Read the first test file to establish the number of test points
  first_test_file <- sprintf(test_file_pattern, 1)
  
  if (!file.exists(first_test_file)) {
    stop(paste("Error: First test file not found at:", first_test_file))
  }
  
  # Read CSV (Assuming headers exist now)
  test_df_init <- read.csv(first_test_file)
  n_test <- nrow(test_df_init)
  
  # Validate Probability Column Exists
  if (!(col_pred_prob %in% colnames(test_df_init))) {
    stop(sprintf("Error: Probability column '%s' not found in test file. Available columns: %s", 
                 col_pred_prob, paste(colnames(test_df_init), collapse=", ")))
  }
  
  # Extract Patient/Row IDs if column name is provided
  patient_ids <- NULL
  if (!is.null(col_id)) {
    if (col_id %in% colnames(test_df_init)) {
      patient_ids <- test_df_init[[col_id]]
      cat(sprintf("ID column '%s' found. It will be included in the output.\n", col_id))
    } else {
      warning(sprintf("ID column '%s' not found in test file. Output will NOT contain IDs. Available cols: %s", 
                      col_id, paste(colnames(test_df_init), collapse=", ")))
    }
  }
  
  # Check for Ground Truth in the test set (Handle Unlabeled Data)
  ground_truth <- NULL
  has_test_labels <- FALSE
  
  if (col_true_label %in% colnames(test_df_init)) {
    ground_truth <- test_df_init[[col_true_label]]
    has_test_labels <- TRUE
    cat(sprintf("Ground truth column '%s' found in test data. It will be included in the output.\n", col_true_label))
  } else {
    cat(sprintf("Ground truth column '%s' NOT found in test data. Output will be unlabeled.\n", col_true_label))
  }
  
  # Initialize vectors
  count_sums_0 <- numeric(n_test) 
  count_sums_1 <- numeric(n_test) 
  sum_probs    <- numeric(n_test) 
  total_calibration_size <- 0
  
  # --- 3. Main Loop Over Folds ---
  
  for (k in 1:k_folds) {
    
    # A. Construct File Paths
    calib_file <- sprintf(calib_file_pattern, k)
    test_file  <- sprintf(test_file_pattern, k)
    
    # B. Load Data
    if(!file.exists(calib_file)) warning(paste("Calibration file missing for fold", k))
    if(!file.exists(test_file))  warning(paste("Test file missing for fold", k))
    if(!file.exists(calib_file) || !file.exists(test_file)) next
    
    df_calib <- read.csv(calib_file)
    df_test  <- read.csv(test_file)
    
    # CRITICAL CHECKS
    # Calibration must have labels
    if (!(col_true_label %in% colnames(df_calib))) {
      stop(sprintf("Error in Fold %d: Calibration file is missing label column '%s'. Available: %s", 
                   k, col_true_label, paste(colnames(df_calib), collapse=", ")))
    }
    # Calibration must have probabilities
    if (!(col_pred_prob %in% colnames(df_calib))) {
      stop(sprintf("Error in Fold %d: Calibration file missing probability column '%s'.", k, col_pred_prob))
    }
    # Test must have probabilities
    if (!(col_pred_prob %in% colnames(df_test))) {
      stop(sprintf("Error in Fold %d: Test file missing probability column '%s'.", k, col_pred_prob))
    }
    
    if(nrow(df_test) != n_test) {
      stop(sprintf("Mismatch: Fold %d test set has %d rows, expected %d.", k, nrow(df_test), n_test))
    }
    
    # D. Calibration Scores (True Labels)
    calib_scores <- calculate_conformity(df_calib[[col_pred_prob]], df_calib[[col_true_label]])
    calib_scores_sorted <- sort(calib_scores)
    
    total_calibration_size <- total_calibration_size + length(calib_scores)
    
    # E. Test Scores (Postulated Labels) & Probability Accumulation
    test_probs <- df_test[[col_pred_prob]]
    sum_probs  <- sum_probs + test_probs 
    
    # Scenario 1: Postulate y = 0 (Score = 1 - Prob)
    test_scores_postulated_0 <- 1 - test_probs
    counts_0 <- findInterval(test_scores_postulated_0, calib_scores_sorted)
    count_sums_0 <- count_sums_0 + counts_0
    
    # Scenario 2: Postulate y = 1 (Score = Prob)
    test_scores_postulated_1 <- test_probs
    counts_1 <- findInterval(test_scores_postulated_1, calib_scores_sorted)
    count_sums_1 <- count_sums_1 + counts_1
    
    if(k %% 1 == 0) cat(sprintf("Processed Fold %d/%d...\n", k, k_folds))
  }
  
  # --- 4. Calculate P-Values & Sets ---
  
  p_values_0 <- (count_sums_0 + 1) / (total_calibration_size + 1)
  p_values_1 <- (count_sums_1 + 1) / (total_calibration_size + 1)
  
  avg_probs <- sum_probs / k_folds
  
  # Initialize Result DataFrame
  results <- data.frame(row_index = 1:n_test)
  
  # 1. Add ID if available (Crucial Step: This restores the ID to output)
  if (!is.null(patient_ids)) {
    results[[col_id]] <- patient_ids
  }
  
  # 2. Add Ground Truth only if it was found in the test set
  if (has_test_labels && !is.null(ground_truth)) {
    results[[col_true_label]] <- ground_truth
  }
  
  results$avg_probability <- avg_probs
  results$p_val_0 <- p_values_0
  results$p_val_1 <- p_values_1
  
  results$row_index <- NULL
  
  # Generate Prediction Sets
  results$prediction_set <- apply(results, 1, function(row) {
    set <- c()
    if (as.numeric(row["p_val_0"]) > alpha) set <- c(set, 0)
    if (as.numeric(row["p_val_1"]) > alpha) set <- c(set, 1)
    return(paste(set, collapse = ","))
  })
  
  results$prediction_set[results$prediction_set == ""] <- "Empty"
  
  # --- 5. Save & Return ---
  write.csv(results, output_file, row.names = FALSE)
  
  cat("------------------------------------------------------------\n")
  cat(sprintf("Done! Results saved to: %s\n", output_file))
  if (has_test_labels) {
    cat("Ground Truth was present and included in the output.\n")
  } else {
    cat("Note: Test data was unlabeled. Output contains no Ground Truth.\n")
  }
  cat("Summary of Prediction Sets:\n")
  print(table(results$prediction_set))
  cat("------------------------------------------------------------\n")
  
  return(results)
}


summarize_cohort_counts <- function(results_df, 
                                    col_id = "Id", 
                                    col_pred = "prediction_set", 
                                    pos_label = "1",
                                    neg_label = "0") {
  
  # --- Helper to calculate metrics for a vector of IDs ---
  calc_metrics <- function(ids) {
    if (length(ids) == 0) {
      return(c(Patients = 0, Knees = 0, Baselines = 0, Total = 0))
    }
    
    # 1. Total Patients (Unique first 7 chars)
    n_patients <- length(unique(substr(ids, 1, 7)))
    
    # 2. Knee Level Number (Unique first 8 chars)
    n_knees <- length(unique(substr(ids, 1, 8)))
    
    # 3. Baseline Number (Total rows containing "BL")
    n_baseline <- length(grep("BL", ids))
    
    # 4. Total Samples (Unique Full IDs)
    n_total <- length(unique(ids))
    
    return(c(Patients = n_patients, 
             Knees = n_knees, 
             Baselines = n_baseline,
             Total = n_total))
  }
  
  # --- 1. Analyze All Samples ---
  all_ids <- results_df[[col_id]]
  stats_all <- calc_metrics(all_ids)
  
  # --- 2. Analyze Positive Samples (Prediction Set == "1") ---
  pos_samples <- results_df[results_df[[col_pred]] == pos_label, ]
  pos_ids <- pos_samples[[col_id]]
  stats_pos <- calc_metrics(pos_ids)
  
  # --- 3. Analyze Negative Samples (Prediction Set == "0") ---
  neg_samples <- results_df[results_df[[col_pred]] == neg_label, ]
  neg_ids <- neg_samples[[col_id]]
  stats_neg <- calc_metrics(neg_ids)
  
  # --- 4. Format Output ---
  summary_df <- data.frame(
    Metric = c("Total Patients (Unique 7 chars)", 
               "Knee Level Count (Unique 8 chars)", 
               "Baseline Samples (Rows with 'BL')",
               "Total Samples (Unique Full IDs)"),
    All_Samples = as.numeric(stats_all),
    Positive_Samples = as.numeric(stats_pos),
    Negative_Samples = as.numeric(stats_neg)
  )
  
  # Calculate Percentages
  summary_df$Pct_Positive <- round((summary_df$Positive_Samples / summary_df$All_Samples) * 100, 2)
  summary_df$Pct_Negative <- round((summary_df$Negative_Samples / summary_df$All_Samples) * 100, 2)
  
  return(summary_df)
}

# --- Example Usage ---
# Assuming 'raw_results_df' is your loaded dataframe:
# summary_table <- summarize_cohort_counts(raw_results_df)
# print(summary_table)

# ==============================================================================
# Example Usage
# ==============================================================================
no_label_df <- read.csv('.',header=T)
colnames(no_label_df)
# 1. Define your file patterns
my_calib_pattern <- 'p18v%d_ckpt15_ratio6_posF_fc.csv'
my_test_pattern  <- 'p18v%d_ckpt15_ratio6_posF_fc.csv'
my_output_file   <- 'BMLSIZE_p18_ckpt15_ratio6_90.csv'

# 2. Run the function
# IMPORTANT: Replace "Id" with the actual column name of your IDs if it differs
results_df <- run_cross_conformal(
  calib_file_pattern = my_calib_pattern,
  test_file_pattern = my_test_pattern,
  output_file = my_output_file,
  alpha = 0.1,
  k_folds = 10,
  col_id = "Id" 
)
# 3. Quick check of results
head(results_df)


########
# metric calculation
# ==============================================================================
# Classification Metrics Helper
# Calculates F1, MCC, ROC-AUC, and Balanced Accuracy
# ==============================================================================

# Required library for AUC calculation
# install.packages("pROC") 
library(pROC)

#' Calculate Binary Classification Metrics
#'
#' @param results_df Dataframe. The output from run_cross_conformal containing labels and probabilities.
#' @param col_true String. Name of the Ground Truth column (default "Ground.Truth").
#' @param col_prob String. Name of the Probability column (default "avg_probability").
#' @param threshold Numeric. Threshold for converting probability to hard class (default 0.5).
#'
#' @return A named list containing F1, MCC, Balanced_Accuracy, and AUC.
calculate_performance_metrics <- function(results_df, 
                                          col_true = "Ground.Truth", 
                                          col_prob = "avg_probability", 
                                          threshold = 0.5) {
  
  # 1. Validation
  if (!all(c(col_true, col_prob) %in% colnames(results_df))) {
    stop(sprintf("Error: Columns '%s' or '%s' not found in dataframe.", col_true, col_prob))
  }
  
  # Extract vectors and ensure numeric
  y_true <- as.numeric(results_df[[col_true]])
  y_prob <- as.numeric(results_df[[col_prob]])
  
  # Remove NAs if any (metrics cannot handle NAs)
  valid_idx <- complete.cases(y_true, y_prob)
  y_true <- y_true[valid_idx]
  y_prob <- y_prob[valid_idx]
  
  # 2. Hard Predictions (0 or 1 based on threshold)
  y_pred <- ifelse(y_prob >= threshold, 1, 0)
  
  # 3. Confusion Matrix Components
  TP <- sum(y_pred == 1 & y_true == 1)
  TN <- sum(y_pred == 0 & y_true == 0)
  FP <- sum(y_pred == 1 & y_true == 0)
  FN <- sum(y_pred == 0 & y_true == 1)
  
  # 4. Calculate Metrics
  
  # --- F1 Score ---
  # F1 = 2 * (Precision * Recall) / (Precision + Recall)
  precision <- ifelse((TP + FP) == 0, 0, TP / (TP + FP))
  recall    <- ifelse((TP + FN) == 0, 0, TP / (TP + FN)) # Sensitivity
  
  f1_score  <- ifelse((precision + recall) == 0, 0, 
                      2 * (precision * recall) / (precision + recall))
  
  # --- MCC (Matthews Correlation Coefficient) ---
  numerator <- (as.numeric(TP) * TN) - (as.numeric(FP) * FN)
  denominator <- sqrt(as.numeric(TP + FP) * as.numeric(TP + FN) * as.numeric(TN + FP) * as.numeric(TN + FN))
  
  mcc <- ifelse(denominator == 0, 0, numerator / denominator)
  
  # --- Balanced Accuracy ---
  # (Sensitivity + Specificity) / 2
  specificity <- ifelse((TN + FP) == 0, 0, TN / (TN + FP))
  balanced_acc <- (recall + specificity) / 2
  
  # --- ROC AUC ---
  # Uses pROC library
  roc_obj <- pROC::roc(response = y_true, predictor = y_prob, quiet = TRUE)
  auc_val <- as.numeric(pROC::auc(roc_obj))
  
  # 5. Return Results
  metrics <- list(
    F1_Score = f1_score,
    MCC = mcc,
    Balanced_Accuracy = balanced_acc,
    AUC = auc_val,
    Confusion_Matrix = c(TP=TP, TN=TN, FP=FP, FN=FN)
  )
  
  # Print readable output
  cat("------------------------------------------------------------\n")
  cat("Performance Metrics (Threshold:", threshold, ")\n")
  cat("------------------------------------------------------------\n")
  cat(sprintf("AUC:               %.4f\n", auc_val))
  cat(sprintf("F1 Score:          %.4f\n", f1_score))
  cat(sprintf("MCC:               %.4f\n", mcc))
  cat(sprintf("Balanced Accuracy: %.4f\n", balanced_acc))
  cat(sprintf("Sensitivity (Rec): %.4f\n", recall))
  cat(sprintf("Specificity:       %.4f\n", specificity))
  cat("------------------------------------------------------------\n")
  
  return(metrics)
}








