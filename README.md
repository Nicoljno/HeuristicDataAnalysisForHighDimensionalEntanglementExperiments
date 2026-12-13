# Heuristic data analysis for high-dimensional entanglement experiments

Julia scripts for the examples in the paper "Heuristic data analysis for high-dimensional entanglement experiments". The conditional gradient calculations use [Snoopi.jl](https://github.com/Nicoljno/Snoopi.jl), which also provides the multipartite examples.

## Setup

Start Julia in the directory containing the scripts. Install the dependencies once in your Julia environment.

```julia
using Pkg
Pkg.add(url="https://github.com/Nicoljno/Snoopi.jl", rev="main")
Pkg.add(["Ket", "MosekTools", "Plots", "LaTeXStrings", "DelimitedFiles"])
```

The steering and Bell calculations use MOSEK by default and require a valid license for that solver. To use Hypatia instead, pass `optimizer=Ket.Hypatia.Optimizer` to the corresponding function.

## Conditional gradient results

Load the functions once per Julia session, then run the blocks for the results you need.

```julia
include("cg_functions.jl")
```

Each call returns the result rows and replaces its output file. Use `output_file=nothing` to keep the results in memory or supply another filename to preserve an earlier run. In the text files, `d` is the local dimension, `m` is the number of settings per party, and `r` is the Schmidt number bound. The column `v_estimate` gives the heuristic critical visibility. The final projection supplies `primal`, `dual_gap` and `status`.

### Figure 1 — Entanglement with CGLMP measurements

To redraw the figure, run the following command in a terminal.

```sh
julia plot_CGLMP.jl
```

The script computes the witness curves from Observation 1 and saves the plot as a PDF file. To recompute the conditional gradient points first, run

```julia
run_high_dim_entanglement_cglmp(2:12; ranks=d -> max(1, d-2):(d-1))
```

This replaces the saved TSV with just the two ranks shown in the figure, or one rank for `d = 2`. Omit the `ranks` keyword generate all rows.

### Figure 2 — Steering with mutually unbiased bases

Only Bob’s measurements are trusted. Alice uses the first `m` bases returned by `Ket.mub(d)` to generate the target probabilities, and Bob uses their complex conjugates. The loop writes one TSV per setting count.

```julia
for m in 2:5
    run_high_dim_steering_mub(max(3, m-1):5; m=m, ranks=d -> 2:(d-1),
        output_file="results_high_dim_steering_$(m)MUB.tsv")
end
```

### Section VI.B — Bell nonlocality

Both parties’ measurements are uncharacterized in the Bell model. The first call generates the CGLMP table in `results_high_dim_bell_CGLMP.tsv`. The second runs the [Barrett–Kent–Pironio](https://doi.org/10.1103/PhysRevLett.97.170409) example with six settings, five outcomes and `r = 4`, saving `results_high_dim_bell_BKP.tsv`.

```julia
run_high_dim_bell_cglmp(3:8; ranks=d -> 2:(d-1))
run_high_dim_bell_bkp([5]; m=6, ranks=d -> [4])
```

### Section IV.C — Entanglement benchmark

For a small check with two trusted mutually unbiased bases, compare `v_estimate` with `v_mub_witness` in `results_high_dim_entanglement_MUB.tsv`.

```julia
run_high_dim_entanglement_mub(2:3; m=2)
```

For the default maximally entangled state mixed with uniform noise, the witness threshold is `(d - k + m*(k - 1)) / (m*(d - 1))`. The runners also accept a function `state_factory(d)` returning a normalized ket or density matrix. Use `lmo_options` for the linear minimization oracle and `seed` for its random starts.

## Appendix C — Witness comparison

Run these commands independently in a terminal. Both use two bases and `r = d - 1`.

**Table II.** Compare the Li et al. bound, Eq. (C17) and Observation 1 for CGLMP measurements in dimensions 2 through 12. The script writes `comparison_li_eigen_cglmp.txt`.

```sh
julia SN_witness_comparison.jl cglmp
```

**Equation (C25).** Sample one million random pairs of bases at `d = 10` and `r = 9`. The script writes the means and standard deviations to `comparison_li_eigen_random_d10_r9.txt`. Results vary slightly between runs.

```sh
julia SN_witness_comparison.jl
```

## Genuine multipartite entanglement

The critical visibility of noisy multipartite GHZ states for detecting genuine multipartite entanglement dimensionality can be computed by running

```sh
GME.jl 
```

It compares the analytical threshold of a minimal two-setting fidelity witness with the numerical estimate obtained by optimizing over the full measurement behavior using Snoopi.
