# Comprehensive overview of genetic overlap between brain measures and intelligence

This repository contains the code used in the study "Comprehensive overview of genetic overlap between brain measures and intelligence". Two main dependencies are GenomicSEM and the ENIGMA toolbox

To install GenomicSEM refer to the [maintained repository](https://github.com/GenomicSEM/GenomicSEM)
To install The enigma toolbox refer to the [readthedocs](https://enigma-toolbox.readthedocs.io/en/latest/), please note that the plotting software uses a render on the background which may not work on a HPC.

Scripts included in this repository are:
- *Jackknife.R* runs 200 leave-one-block-out three trait genetic correlation analysis using GenomicSEM for a fixed set of SNPs.
- *test_rg_diff.R* is used to compute the significance of differences between estimated genetic correlations through Monte Carlo simulation utilizing the block-jackknife results to estimate the sampling distribution of ∆rg = rg(brain, intelligence) - rg(brain, non-cognitive EA).
- *plot_figure_1.py* compiles results of the genetic correlations estimated and tested signifcances of differences. Applies FDR correction within phenotype groups and fits deming regression. Then plots as shown in figure 1.


