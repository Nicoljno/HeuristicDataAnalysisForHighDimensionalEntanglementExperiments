using Snoopi
using Ket
using LinearAlgebra
using MosekTools
using Random

function cglmp_measurements(d::Int)

    α = [0.0, 0.5]
    β = [0.25, -0.25]

    PA = zeros(ComplexF64, d, d, d, 2)
    PB = zeros(ComplexF64, d, d, d, 2)

    for x in 1:2
        for a in 0:d-1
            u = zeros(ComplexF64, d)
            for j in 0:d-1
                u[j+1] = exp(2π * im * j * (a + α[x]) / d) / sqrt(d)
            end
            PA[:,:,a+1,x] = u * u'
        end
    end

    for y in 1:2
        for b in 0:d-1
            v = zeros(ComplexF64, d)
            for j in 0:d-1
                v[j+1] = exp(2π * im * j * (-b + β[y]) / d) / sqrt(d)
            end
            PB[:,:,b+1,y] = v * v'
        end
    end

    return PA, PB
end

function bkp_measurements(d::Int, m::Int=2)
    d >= 2 || throw(ArgumentError("d must be at least 2"))
    m >= 2 || throw(ArgumentError("m must be at least 2"))
    A = zeros(ComplexF64, d, d, d, m)
    B = similar(A)
    for x in 1:m, a in 0:d-1
        u = [cis(2π * j * (a - (x - 0.5) / m) / d) / sqrt(d) for j in 0:d-1]
        v = [cis(-2π * j * (a - x / m) / d) / sqrt(d) for j in 0:d-1]
        A[:, :, a+1, x] = u * u'
        B[:, :, a+1, x] = v * v'
    end
    return A, B
end

function mub_measurements(d::Int, m::Int=2)
    d >= 2 || throw(ArgumentError("d must be at least 2"))
    m >= 2 || throw(ArgumentError("m must be at least 2"))
    bases = Ket.mub(d)
    m <= length(bases) || throw(ArgumentError("Ket supplies only $(length(bases)) MUBs for d=$d"))
    A = zeros(ComplexF64, d, d, d, m)
    for x in 1:m, a in 1:d
        u = bases[x][:, a]
        A[:, :, a, x] = u * u'
    end
    return A, conj.(A)
end

function probability_distribution(state::Union{AbstractVector,AbstractMatrix}, A, B)
    da, _, oa, mx = size(A)
    db, _, ob, my = size(B)
    expected = state isa AbstractVector ? (da * db,) : (da * db, da * db)
    size(state) == expected || throw(DimensionMismatch("state must have size $expected"))
    # p[a,b,x,y] uses tensor order Alice ⊗ Bob.
    p = zeros(Float64, oa, ob, mx, my)
    for x in 1:mx, y in 1:my, a in 1:oa, b in 1:ob
        effect = kron(A[:, :, a, x], B[:, :, b, y])
        p[a, b, x, y] = real(state isa AbstractVector ?
            dot(state, effect * state) : tr(state * effect))
    end
    return p
end

function mub_ensemble_prob(v::Real, d::Int, m::Int=2; state=Ket.state_phiplus(d))
    isfinite(v) && 0 <= v <= 1 || throw(ArgumentError("v must lie in [0,1]"))
    A, B = mub_measurements(d, m)
    p = probability_distribution(state, A, B)
    return v .* p .+ (1 - v) / d^2, A, B
end

function mub_witness_visibility(p, p_noise, r::Int)
    d, _, m, _ = size(p)
    1 <= r <= d || throw(ArgumentError("r must lie in 1:d"))
    score(q) = sum(q[a, a, x, x] for a in 1:d, x in 1:m)
    clean, noise = score(p), score(p_noise)
    bound = 1 + (m - 1) * r / d
    # A crossing at 1 also covers the case of no violation along the noise line.
    clean <= bound + 100eps(Float64) && return 1.0
    return clamp((bound - noise) / (clean - noise), 0.0, 1.0)
end

function run_high_dim_entanglement_mub(
    dimensions=2:3;
    m::Int=2,
    ranks=d -> 1:(d - 1),
    state_factory=Ket.state_phiplus,
    seed::Int=1234,
    output_file=joinpath(@__DIR__, "results_high_dim_entanglement_MUB.tsv"),
    max_iteration::Int=typemax(Int),
    lmo_options::NamedTuple=(;),
    kwargs...,
)
    rows = NamedTuple[]
    io = output_file === nothing ? nothing : open(output_file, "w")
    try
        io === nothing || println(io, "d\tr\tm\tv_estimate\tv_mub_witness\tprimal\tdual_gap\tstatus")
        for d in dimensions
            p, A, B = mub_ensemble_prob(1.0, d, m; state=state_factory(d))
            p_noise = fill(1.0 / d^2, size(p))
            for r in ranks(d)
                lmo = Snoopi.SchmidtNumberLMO(A, B, r)
                oracle_options = merge((rng=MersenneTwister(seed + d * d + r),), lmo_options)
                v, _, result = visibility_threshold(lmo, p, p_noise;
                    max_iteration, lmo_options=oracle_options, kwargs...)
                vt = mub_witness_visibility(p, p_noise, r)
                row = (d=d, r=r, m=m, v_estimate=v, v_mub_witness=vt,
                       primal=result.primal, dual_gap=result.dual_gap, status=result.status)
                push!(rows, row)
                println("d=$d, r=$r, m=$m: v_estimate=$v, v_mub_witness=$vt, status=$(result.status)")
                if io !== nothing
                    println(io, join(values(row), '\t'))
                    flush(io)
                end
            end
        end
    finally
        io === nothing || close(io)
    end
    output_file === nothing || println("Results saved to $output_file")
    return rows
end

function run_high_dim_entanglement_cglmp(
    dimensions=2:3;
    ranks=d -> 1:(d - 1),
    state_factory=Ket.state_phiplus,
    seed::Int=1234,
    output_file=joinpath(@__DIR__, "results_high_dim_entanglement_CGLMP.tsv"),
    max_iteration::Int=typemax(Int),
    lmo_options::NamedTuple=(;),
    kwargs...,
)
    rows = NamedTuple[]
    io = output_file === nothing ? nothing : open(output_file, "w")
    try
        io === nothing || println(io, "d\tr\tm\tv_estimate\tprimal\tdual_gap\tstatus")
        for d in dimensions
            d >= 2 || throw(ArgumentError("d must be at least 2"))
            A, B = cglmp_measurements(d)
            p = probability_distribution(state_factory(d), A, B)
            p_noise = fill(1.0 / d^2, size(p))
            for r in ranks(d)
                lmo = Snoopi.SchmidtNumberLMO(A, B, r)
                oracle_options = merge((rng=MersenneTwister(seed + d * d + r),), lmo_options)
                v, _, result = visibility_threshold(lmo, p, p_noise;
                    max_iteration, lmo_options=oracle_options, kwargs...)
                row = (d=d, r=r, m=2, v_estimate=v,
                       primal=result.primal, dual_gap=result.dual_gap, status=result.status)
                push!(rows, row)
                println("d=$d, r=$r, m=2: v_estimate=$v, status=$(result.status)")
                if io !== nothing
                    println(io, join(values(row), '\t'))
                    flush(io)
                end
            end
        end
    finally
        io === nothing || close(io)
    end
    output_file === nothing || println("Results saved to $output_file")
    return rows
end

function run_high_dim_steering_mub(
    dimensions=2:3;
    m::Int=2,
    ranks=d -> 1:(d - 1),
    state_factory=Ket.state_phiplus,
    seed::Int=1,
    optimizer=Mosek.Optimizer,
    output_file=joinpath(@__DIR__, "results_high_dim_steering_MUB.tsv"),
    max_iteration::Int=typemax(Int),
    lmo_options::NamedTuple=(;),
    kwargs...,
)
    rows = NamedTuple[]
    io = output_file === nothing ? nothing : open(output_file, "w")
    try
        io === nothing || println(io, "d\tr\tm\tv_estimate\tprimal\tdual_gap\tstatus")
        for d in dimensions
            p, _, B = mub_ensemble_prob(1.0, d, m; state=state_factory(d))
            p_noise = fill(1.0 / d^2, size(p))
            for r in ranks(d)
                lmo = Snoopi.SteeringLMO(B, d, m, r; optimizer)
                oracle_options = merge((rng=MersenneTwister(seed + d * d + r),), lmo_options)
                v, _, result = visibility_threshold(lmo, p, p_noise;
                    max_iteration, lmo_options=oracle_options, kwargs...)
                row = (d=d, r=r, m=m, v_estimate=v,
                       primal=result.primal, dual_gap=result.dual_gap, status=result.status)
                push!(rows, row)
                println("d=$d, r=$r, m=$m: v_estimate=$v, status=$(result.status)")
                if io !== nothing
                    println(io, join(values(row), '\t'))
                    flush(io)
                end
            end
        end
    finally
        io === nothing || close(io)
    end
    output_file === nothing || println("Results saved to $output_file")
    return rows
end

function run_high_dim_bell_cglmp(
    dimensions=2:3;
    ranks=d -> 1:(d - 1),
    state_factory=Ket.state_phiplus,
    seed::Int=1234,
    optimizer=Mosek.Optimizer,
    output_file=joinpath(@__DIR__, "results_high_dim_bell_CGLMP.tsv"),
    max_iteration::Int=typemax(Int),
    lmo_options::NamedTuple=(;),
    kwargs...,
)
    rows = NamedTuple[]
    io = output_file === nothing ? nothing : open(output_file, "w")
    try
        io === nothing || println(io, "d\tr\tm\tv_estimate\tprimal\tdual_gap\tstatus")
        for d in dimensions
            d >= 2 || throw(ArgumentError("d must be at least 2"))
            A, B = cglmp_measurements(d)
            p = probability_distribution(state_factory(d), A, B)
            p_noise = fill(1.0 / d^2, size(p))
            for r in ranks(d)
                lmo = Snoopi.BellLMO{Float64}(2, 2, d, d, r; optimizer)
                oracle_options = merge((rng=MersenneTwister(seed + d * d + r),), lmo_options)
                v, _, result = visibility_threshold(lmo, p, p_noise;
                    max_iteration, lmo_options=oracle_options, kwargs...)
                row = (d=d, r=r, m=2, v_estimate=v,
                       primal=result.primal, dual_gap=result.dual_gap, status=result.status)
                push!(rows, row)
                println("d=$d, r=$r, m=2: v_estimate=$v, status=$(result.status)")
                if io !== nothing
                    println(io, join(values(row), '\t'))
                    flush(io)
                end
            end
        end
    finally
        io === nothing || close(io)
    end
    output_file === nothing || println("Results saved to $output_file")
    return rows
end

function run_high_dim_bell_bkp(
    dimensions=2:3;
    m::Int=2,
    ranks=d -> 1:(d - 1),
    state_factory=Ket.state_phiplus,
    seed::Int=1234,
    optimizer=Mosek.Optimizer,
    output_file=joinpath(@__DIR__, "results_high_dim_bell_BKP.tsv"),
    max_iteration::Int=typemax(Int),
    lmo_options::NamedTuple=(;),
    kwargs...,
)
    m >= 2 || throw(ArgumentError("m must be at least 2"))
    rows = NamedTuple[]
    io = output_file === nothing ? nothing : open(output_file, "w")
    try
        io === nothing || println(io, "d\tr\tm\tv_estimate\tprimal\tdual_gap\tstatus")
        for d in dimensions
            A, B = bkp_measurements(d, m)
            p = probability_distribution(state_factory(d), A, B)
            p_noise = fill(1.0 / d^2, size(p))
            for r in ranks(d)
                lmo = Snoopi.BellLMO{Float64}(m, m, d, d, r; optimizer)
                oracle_options = merge((rng=MersenneTwister(seed + d * d + r),), lmo_options)
                v, _, result = visibility_threshold(lmo, p, p_noise;
                    max_iteration, lmo_options=oracle_options, kwargs...)
                row = (d=d, r=r, m=m, v_estimate=v,
                       primal=result.primal, dual_gap=result.dual_gap, status=result.status)
                push!(rows, row)
                println("d=$d, r=$r, m=$m: v_estimate=$v, status=$(result.status)")
                if io !== nothing
                    println(io, join(values(row), '\t'))
                    flush(io)
                end
            end
        end
    finally
        io === nothing || close(io)
    end
    output_file === nothing || println("Results saved to $output_file")
    return rows
end
