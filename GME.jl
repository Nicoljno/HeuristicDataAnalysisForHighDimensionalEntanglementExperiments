using FrankWolfe
using Ket
using LinearAlgebra
using Snoopi

function pauli_xyz_measurements(::Type{T}) where {T<:Real}
    d = 2
    o = 2
    m = 3

    sqrt2 = sqrt(T(2))
    ii = complex(zero(T), one(T))

    # Pauli-X eigenstates
    ψxp = Complex{T}[one(T),  one(T)] / sqrt2
    ψxm = Complex{T}[one(T), -one(T)] / sqrt2

    # Pauli-Y eigenstates
    ψyp = Complex{T}[one(T),  ii] / sqrt2
    ψym = Complex{T}[one(T), -ii] / sqrt2

    # Pauli-Z eigenstates
    ψzp = Complex{T}[one(T), zero(T)]
    ψzm = Complex{T}[zero(T), one(T)]

    M = zeros(Complex{T}, d, d, o, m)

    # Setting 1: Pauli X
    M[:, :, 1, 1] .= ψxp * ψxp'
    M[:, :, 2, 1] .= ψxm * ψxm'

    # Setting 2: Pauli Y
    M[:, :, 1, 2] .= ψyp * ψyp'
    M[:, :, 2, 2] .= ψym * ψym'

    # Setting 3: Pauli Z
    M[:, :, 1, 3] .= ψzp * ψzp'
    M[:, :, 2, 3] .= ψzm * ψzm'

    return M
end


"""
    ghz_fidelity_measurements(T, d)

Return the measurement operators for the minimal GHZ fidelity witness in dimension `d`.
Setting `1` is the computational basis and setting `2` is the Fourier basis.
"""
function ghz_fidelity_measurements(::Type{T}, d::Int) where {T<:Real}
    d >= 2 || throw(ArgumentError("the local dimension must be at least 2"))

    M = zeros(Complex{T}, d, d, d, 2)

    for a in 1:d
        # Setting 1: computational basis.
        M[a, a, a, 1] = one(T)

        # Setting 2: Fourier basis, with j = a - 1 and k = 0, ..., d - 1.
        ket = Vector{Complex{T}}(undef, d)
        for k in 1:d
            phase = T(2) * T(pi) * T((a - 1) * (k - 1)) / T(d)
            ket[k] = cis(phase) / sqrt(T(d))
        end
        M[:, :, a, 2] .= ket * ket'
    end

    return M
end


function mub_measurements(
    ::Type{T},
    d::Int;
    settings::Int=d + 1,
) where {T<:Real}
    bases = mub(d)
    @assert 1 <= settings <= length(bases)

    M = zeros(Complex{T}, d, d, d, settings)
    for x in 1:settings, a in 1:d
        ket = Complex{T}.(@view bases[x][:, a])
        M[:, :, a, x] .= ket * ket'
    end

    return M
end


function ghz_behavior(
    v::T,
    Ms::Vector{Array{Complex{T},4}},
) where {T<:Real}

    @assert zero(T) <= v <= one(T)

    d = size(Ms[1], 1)
    o = size(Ms[1], 3)
    m = size(Ms[1], 4)
    N = length(Ms)
    D = d^N

    ρghz = state_ghz(N, d)
    ρnoise = Matrix{Complex{T}}(I, D, D) / T(D)

    ρ = v * ρghz + (one(T) - v) * ρnoise
    p = zeros(T, ntuple(i -> i <= N ? o : m, 2N))
    outputs = ntuple(i -> o, N)
    inputs = ntuple(i -> m, N)

    for output_index in CartesianIndices(outputs)
        output = Tuple(output_index)
        for input_index in CartesianIndices(inputs)
            input = Tuple(input_index)

            measurement = copy(@view Ms[1][:, :, output[1], input[1]])
            for i in 2:N
                measurement = kron(
                    measurement,
                    @view(Ms[i][:, :, output[i], input[i]]),
                )
            end

            p[output..., input...] = real(tr(ρ * measurement))
        end
    end

    return p
end


"""
    ghz_fidelity_witness(p)

Evaluate the value of the GHZ fidelity witness for a given behavior `p`: 
equal outcomes in the computational basis and outcomes summing
to zero modulo `d` in the Fourier basis.
"""
function ghz_fidelity_witness(p::AbstractArray{T}) where {T<:Real}
    iseven(ndims(p)) || throw(ArgumentError("a behavior must have 2N indices"))

    N = div(ndims(p), 2)
    d = size(p, 1)
    all(size(p, i) == d for i in 1:N) ||
        throw(ArgumentError("all parties must have d outcomes"))
    all(size(p, i) == 2 for i in (N + 1):(2N)) ||
        throw(ArgumentError("the Eq. (6) behavior must have two settings"))

    computational_inputs = ntuple(_ -> 1, N)
    fourier_inputs = ntuple(_ -> 2, N)
    witness_value = zero(T)

    for a in 1:d
        equal_outputs = ntuple(_ -> a, N)
        witness_value += p[equal_outputs..., computational_inputs...]
    end

    outputs = ntuple(_ -> d, N)
    for output_index in CartesianIndices(outputs)
        output = Tuple(output_index)
        if mod(sum(output) - N, d) == 0
            witness_value += p[output..., fourier_inputs...]
        end
    end

    return witness_value
end

T = Float64

d = 7
k = d-1
o = d
m = 2
N = 3

dims = ntuple(_ -> d, N)

# Measurements defining the minimal GHZ fidelity witness.
M = ghz_fidelity_measurements(T, d)
Ms = [copy(M) for _ in 1:N]
v = one(T)
pp = ghz_behavior(v, Ms)
p_noise = ones(T, size(pp)) / (o^N)

# Critical visibility of the fixed minimal fidelity witness.
W_ghz = ghz_fidelity_witness(pp)
W_noise = ghz_fidelity_witness(p_noise)
W_bound = one(T) + T(k) / T(d)
v_crit_eq6 = (W_bound - W_noise) / (W_ghz - W_noise)

println("Minimal GHZ witness value = $W_ghz")
println("Corresponding critical visibility = $v_crit_eq6")

lmo = Snoopi.MultipartiteLMO(dims, Ms, k)
f, grad! = Snoopi.fw_quadratic_f_and_grad(pp)
X0 = FrankWolfe.compute_extreme_point(lmo, -pp)


v_crit, witness, res = visibility_threshold(lmo, pp, p_noise, T(v))
println("Full-behavior optimized visibility threshold = $v_crit")
println("Dimension = $d, Schmidt rank = $k, Number of parties = $N")

println()
