#!/sw/arch/RHEL9/EB_production/2025/software/R/4.4.2-gfbf-2025a/bin/Rscript

# PARAMETERS #########
base_dir <- "./rg_jackknife"
out_file <- "all_rg_diff_test.tsv"
nsamp    <- 100000     # MVN draws per region
seed     <- 1234       # set per region, so a region's p does not depend on
                       # which other regions are in the run
TRAIT_X  <- "IQ"
TRAIT_Y  <- "NonCogEA"

.libPaths(c("./rpackages", .libPaths()))
library(gdata)

# HELPER FUNCTIONS #########
jk_var <- function(F) {            # F: n x p matrix, one row per leave-one-out estimate
  n <- nrow(F)
  (n - 1) / n * crossprod(scale(F, scale = FALSE))
}

fill_matrix <- function(D, p) {
  res <- matrix(NA, p, p)
  lowerTriangle(res, diag = TRUE) <- D
  upperTriangle(res, diag = TRUE, byrow = TRUE) <- D
  res
}

# RUN ####################
test_region <- function(res_dir) {
  tmp   <- readRDS(file.path(res_dir, "S_loo.rds"))
  jackS <- t(sapply(tmp, lowerTriangle, diag = TRUE))

  # column order from the S-matrix names, rather than assuming [2,1] / [3,1]
  trait_names <- colnames(tmp[[1]])
  ix <- match(TRAIT_X, trait_names)
  iy <- match(TRAIT_Y, trait_names)
  imain <- setdiff(seq_along(trait_names), c(ix, iy))
  if (anyNA(c(ix, iy)) || length(imain) != 1)
    stop("expected columns ", TRAIT_X, ", ", TRAIT_Y, " and one region; got ",
         paste(trait_names, collapse = ", "))
  p <- length(trait_names)

  Sjack.vec <- colMeans(jackS)
  Sjack     <- fill_matrix(Sjack.vec, p)
  Vjack     <- jk_var(jackS)

  # point estimates from the full run if there is one, else the jackknife mean
  f_full <- file.path(res_dir, "S_full.rds")
  S <- if (file.exists(f_full)) readRDS(f_full) else Sjack
  if (any(diag(S) <= 0)) stop("non-positive h2 in the point estimate")
  R    <- cov2cor(S)
  rg_x <- R[ix, imain]
  rg_y <- R[iy, imain]

  set.seed(seed)
  rnd <- MASS::mvrnorm(nsamp, mu = Sjack.vec, Sigma = Vjack)

  delta <- numeric(nsamp)
  for (samp in 1:nrow(rnd)) {
    Srnd <- fill_matrix(rnd[samp, ], p)
    if (any(diag(Srnd) <= 0)) {      # rg undefined for a non-positive h2
      delta[samp] <- NA
      next
    }
    Rrnd <- cov2cor(Srnd)
    delta[samp] <- Rrnd[ix, imain] - Rrnd[iy, imain]
  }
  valid <- delta[!is.na(delta)]
  if (length(valid) < 0.5 * nsamp) stop("more than half of the MVN draws invalid")

  pval <- sum(valid > 0) / length(valid)
  pval <- min(pval, 1 - pval) * 2

  data.frame(
    region = trait_names[imain], trait_x = TRAIT_X, trait_y = TRAIT_Y,
    rg_x = rg_x, rg_y = rg_y, theta = rg_x - rg_y,
    theta_jk_mean = mean(valid), se_theta_jk = sd(valid),
    p_jk = max(pval, 1 / length(valid)), nsamp = nsamp,
    n_invalid_draws = nsamp - length(valid), status = "ok",
    stringsAsFactors = FALSE)
}

# --- all regions -------------------------------------------------------------
res_dirs <- dirname(Sys.glob(file.path(base_dir, "*", "results", "S_loo.rds")))
if (!length(res_dirs)) stop("No S_loo.rds found under ", base_dir, "/*/results/")
cat("Testing", length(res_dirs), "regions with", nsamp, "MVN draws each\n")

rows <- lapply(seq_along(res_dirs), function(k) {
  trait <- basename(dirname(res_dirs[k]))
  res <- tryCatch(test_region(res_dirs[k]), error = function(e) {
    message("  skipped ", trait, ": ", conditionMessage(e))
    data.frame(region = gsub("[^A-Za-z0-9_.]", "_", trait), trait_x = TRAIT_X,
               trait_y = TRAIT_Y, rg_x = NA, rg_y = NA, theta = NA,
               theta_jk_mean = NA, se_theta_jk = NA, p_jk = NA,
               nsamp = nsamp, n_invalid_draws = NA, 
               status = conditionMessage(e), stringsAsFactors = FALSE)
  })
  if (k %% 25 == 0) cat("  ", k, "/", length(res_dirs), "\n")
  res
})
out <- do.call(rbind, rows)

write.table(out, out_file, sep = "\t", quote = FALSE, row.names = FALSE)
cat("\nWritten:", out_file, "(", sum(out$status == "ok"), "tested,",
    sum(out$status != "ok"), "skipped )\n")