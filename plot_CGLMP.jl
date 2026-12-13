using LaTeXStrings
using Plots
using DelimitedFiles
using LinearAlgebra

results_file = joinpath(@__DIR__, "results_high_dim_entanglement_CGLMP.tsv")
output_file = joinpath(@__DIR__, "plot_high_dim_CGLMP.pdf")

# Observation 1 — CGLMP witness threshold for Schmidt number at most r.
function cglmp_witness(d, r)
    α = (0.0, 0.5)
    m = 2
    U_bases = [cis(2π * j * (a + α[x]) / d) / sqrt(d)
               for j in 0:d-1, a in 0:d-1, x in 1:2]
    N = m/d
    B = m
    olap_sq = zeros(d,d,m,m)
    @views for x in 1:m, y in 1:m
        olap_sq[:, :, x, y] .=
            abs2.(U_bases[:, :, x]' * U_bases[:, :, y])
    end

    H = reshape(permutedims(olap_sq, (1, 3, 2, 4)), d*m, d*m) .- 1/d
    lambda = eigmax(Symmetric(H))
    LL = r/d*(m-lambda)+lambda
    return real((LL - N)/(B - N))
end

results, _ = readdlm(results_file, '\t'; header=true)
d = Int.(results[:, 1])
k = Int.(results[:, 2])
v = Float64.(results[:, 4])
vt = cglmp_witness.(d, k)

k_second_indices = findall(k .== (d .- 2))
k_max_indices = findall(k .== (d .- 1))
k_second_indices = k_second_indices[sortperm(d[k_second_indices])]
k_max_indices = k_max_indices[sortperm(d[k_max_indices])]

gr(size = (1000, 500), linewidth = 4)
my_palette = [
    "#0072B2",
    "#D55E00", # v_W,  k=d-2: dark orange
    "#56B4E9",
    "#E69F00", # v_W,  k=d-1: light orange
]

p = plot(
    d[k_second_indices],
    v[k_second_indices];
    label=L"v_{\mathrm{CG}},\ r=d-2",
    color=my_palette[1],
    linestyle=:solid,
    marker=:diamond,
    markersize=5,
    xlabel=L"d",
    ylabel=L"v",
    xticks=2:12,
    left_margin=5.5Plots.mm,
    right_margin=5.8Plots.mm,
    bottom_margin=5Plots.mm,
    title="",
    legend = :right,
    lw = 3,
    xtickfont=font(20),
    ytickfont=font(20),
    guidefont=font(26),
    legendfont=font(20)
)

plot!(
    p,
    d[k_max_indices],
    v[k_max_indices];
    label=L"v_{\mathrm{CG}},\ r=d-1",
    color=my_palette[3],
    linestyle=:solid,
    marker=:diamond,
    linewidth=3,
    markersize=5,
)

plot!(
    p,
    d[k_second_indices],
    vt[k_second_indices];
    label=L"v_{\mathrm{W}},\ r=d-2",
    color=my_palette[2],
    linestyle=:dot,
    marker=:circle,
    linewidth=3,
    markersize=5,
)

plot!(
    p,
    d[k_max_indices],
    vt[k_max_indices];
    label=L"v_{\mathrm{W}},\ r=d-1",
    color=my_palette[4],
    linestyle=:dot,
    marker=:circle,
    linewidth=3,
    markersize=5,
)

isinteractive() && display(p)
savefig(p, output_file)
println("Plot saved to $output_file")
