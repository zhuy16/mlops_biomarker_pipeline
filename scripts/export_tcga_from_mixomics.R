suppressPackageStartupMessages({
  library(mixOmics)
})

# Load TCGA breast cancer data bundled in mixOmics.
data(breast.TCGA, package = "mixOmics")

# Training data with all three blocks and subtype labels.
X_train <- list(
  mRNA = breast.TCGA$data.train$mrna,
  miRNA = breast.TCGA$data.train$mirna,
  proteomics = breast.TCGA$data.train$protein
)
Y_train <- breast.TCGA$data.train$subtype

# Align rows across blocks by sample IDs.
sample_ids <- Reduce(intersect, lapply(X_train, rownames))
X_train <- lapply(X_train, function(block) {
  block[sample_ids, , drop = FALSE]
})

# Ensure labels follow the same aligned sample order.
if (!is.null(names(Y_train))) {
  Y_train <- Y_train[sample_ids]
} else {
  # Fallback if labels do not expose names; assumes original order already aligned.
  Y_train <- Y_train[seq_along(sample_ids)]
}

# Prefix block names to avoid feature name collisions after cbind.
prefixed_blocks <- Map(function(block_name, block_df) {
  colnames(block_df) <- paste0(block_name, "__", colnames(block_df))
  block_df
}, names(X_train), X_train)

combined <- do.call(cbind, prefixed_blocks)

out_df <- data.frame(
  sample_id = sample_ids,
  subtype = as.character(Y_train),
  combined,
  check.names = FALSE
)

# Keep only pipeline-supported subtypes.
out_df <- out_df[out_df$subtype %in% c("Basal", "Her2", "LumA"), , drop = FALSE]

out_path <- "data/raw/tcga_breast_cancer.csv"
dir.create(dirname(out_path), recursive = TRUE, showWarnings = FALSE)
write.csv(out_df, out_path, row.names = FALSE)

cat(sprintf("Wrote %s with %d rows and %d columns\n", out_path, nrow(out_df), ncol(out_df)))
