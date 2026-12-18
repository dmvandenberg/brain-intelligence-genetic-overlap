#!/sw/arch/RHEL9/EB_production/2025/software/R/4.4.2-gfbf-2025a/bin/Rscript
#SBATCH --job-name=jackknife
#SBATCH --output=./rg_jackknife/logs/jackknife_%j.log
#SBATCH --time=04:00:00
#SBATCH --partition=genoa
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=96
#SBATCH --export=ALL,OMP_NUM_THREADS=1
# =============================================================================
# jackknife.R — leave-one-block-out jackknife of the 3-trait LDSC S matrix
#
# Usage:
#   jackknife.R <trait1.sumstats.gz>
# for ss in ./sumstats/munged/*.sumstats.gz; do
#   sbatch jackknife.R $ss
# done
#
# 1. SNP set = HapMap3 ∩ all three GWAS ∩ LD reference (autosomes), ordered by
#    the LD reference's chr/pos and cut into N_BLOCKS contiguous blocks.
#    SNPs missing from the LD reference never enter ldsc(), so blocks made of
#    them would carry no jackknife information.
# 2. GenomicSEM::ldsc() on the full set and on each leave-one-block-out set,
#    in parallel on all allocated cores. (ldsc's own n.blocks = 200 is its
#    internal jackknife for V and is unrelated to these blocks.)
# 3. Writes to <OUT_BASE>/<trait1>/results/:
#      full.rds    complete ldsc() output of the full run (S, V, I, N, ...)
#      S_full.rds  S of the full run
#      S_loo.rds   named list of the LOO S matrices (loo_001, ...)
#      rg_se.tsv   full-run rg of trait1 with each of the other two traits
#    S_loo.rds is written last and marks the trait as done; finished traits
#    are skipped, and nothing is written if any run fails.
# =============================================================================

.libPaths(c("./rpackages", .libPaths()))
suppressPackageStartupMessages({
  library(GenomicSEM)
  library(data.table)
  library(parallel)
})


# --- config ------------------------------------------------------------------
OTHER_GWAS <- c(   # names are the S-matrix labels
  IQ       = "./sumstats/iq/Combined-FIS.ADD-INT_SNP.sumstats.gz",
  NonCogEA = "./iq/EA.non_cog.LDSC.sumstats.gz"
)
HM3      <- "./software/ldsc/w_hm3.snplist"
LD_DIR   <- "./software/ldsc/eur_w_ld_chr"
OUT_BASE <- "./rg_jackknife"
N_BLOCKS <- 200
CORES <- 95

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: jackknife.R <trait1.sumstats.gz>", call. = FALSE)

trait1  <- sub("\\.sumstats\\.gz$", "", basename(args[1]))
out_dir <- file.path(OUT_BASE, trait1, "results")

if (file.exists(file.path(out_dir, "S_loo.rds"))) {
  message(trait1, ": already done")
  quit(save = "no")
}
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# remove special characters
gwas <- c(setNames(args[1], gsub("[^A-Za-z0-9_.]", "_", trait1)), OTHER_GWAS)

# --- 1. SNP set and blocks ---------------------------------------------------
sumstats <- lapply(gwas, fread)

# read LD SNPs
ld <- rbindlist(lapply(1:22, function(chr)
  fread(file.path(LD_DIR, paste0(chr, ".l2.ldscore.gz")), select = c("CHR", "SNP", "BP"))))
ld <- ld[!duplicated(SNP)]

# Keep snps in HapMap3 ∩ all three GWAS ∩ LD reference (autosomes)
keep <- Reduce(intersect, c(list(fread(HM3)$SNP), lapply(sumstats, `[[`, "SNP")))
ld   <- ld[SNP %in% keep][order(CHR, BP)]
if (nrow(ld) < N_BLOCKS) stop("only ", nrow(ld), " SNPs for ", N_BLOCKS, " blocks")

block    <- ceiling(seq_len(nrow(ld)) / ceiling(nrow(ld) / N_BLOCKS))
n_blocks <- max(block)
cat(trait1, ":", nrow(ld), "SNPs in", n_blocks, "blocks,", CORES, "cores\n")

# --- 2. ldsc runs: b = 0 is the full set, b > 0 leaves out block b -----------
run_ldsc <- function(b) {
  tmp <- tempfile()
  dir.create(tmp)
  on.exit(unlink(tmp, recursive = TRUE))

  snps  <- ld$SNP[block != b]
  files <- file.path(tmp, paste0(names(sumstats), ".sumstats"))
  for (i in seq_along(sumstats)) fwrite(sumstats[[i]][SNP %in% snps], files[i], sep = "\t")

  capture.output(fit <- ldsc(
    traits          = files,
    sample.prev     = rep(NA, length(files)),
    population.prev = rep(NA, length(files)),
    ld              = LD_DIR,
    wld             = LD_DIR,
    trait.names     = names(sumstats),
    n.blocks        = 200,
    ldsc.log        = file.path(tmp, "ldsc"),
    stand           = TRUE
  ))
  rownames(fit$S) <- colnames(fit$S)
  fit
}

fits <- mclapply(0:n_blocks, run_ldsc, mc.cores = CORES, mc.preschedule = FALSE)

ok <- vapply(fits, function(f) is.list(f) && is.matrix(f$S), logical(1))
if (!all(ok)) {
  stop(sum(!ok), " run(s) failed (b = ", paste(which(!ok) - 1, collapse = ", "), "): ",
       fits[!ok][[1]], call. = FALSE)
}

# --- 3. outputs --------------------------------------------------------------
full  <- fits[[1]]
S_loo <- setNames(lapply(fits[-1], `[[`, "S"), sprintf("loo_%03d", seq_len(n_blocks)))

p  <- ncol(full$S)
rg <- full$S_Stand[-1, 1]
se <- sqrt(diag(full$V_Stand))[2:p]
rg_tab <- data.frame(trait1 = trait1, p1 = colnames(full$S)[1], p2 = colnames(full$S)[-1],
                     rg = rg, se = se, z = rg / se, p = 2 * pnorm(-abs(rg / se)))

saveRDS(full,    file.path(out_dir, "full.rds"))
saveRDS(full$S,  file.path(out_dir, "S_full.rds"))
write.table(rg_tab, file.path(out_dir, "rg_se.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
saveRDS(S_loo,   file.path(out_dir, "S_loo.rds"))

print(rg_tab, row.names = FALSE)