using LinearAlgebra
using Statistics
using Ket

isempty(ARGS) || ARGS == ["cglmp"] || error("Usage: SN_witness_comparison.jl [cglmp]")
cglmp = ARGS == ["cglmp"]
dimensions = cglmp ? (2:12) : (10:10)
N_runs = cglmp ? 1 : 1_000_000
output_file = joinpath(@__DIR__, cglmp ? "comparison_li_eigen_cglmp.txt" : "comparison_li_eigen_random_d10_r9.txt")

open(output_file, "w") do io
    if cglmp
        println(io, "d\tvLi\tvnew\tvopt")
    else
        println(io, "d\tm\tE[v_li]\tE[v_new]\tE[v_λ]\tE[Δ_vλ]\tσ_eigen\tE[Δ_v]\tσ_new\tN_runs=", N_runs)
    end
    for d in dimensions
        count = 0
        tot_d_time = 0
        r = d - 1
        I_d = I(d)
        v = zeros(ComplexF64, d,d,d)
        for i = 1:d
            v[:,:,i] = ketbra(I_d[:,i])
        end
        rho = state_phiplus(d)
        for m=2:2
            eigen_time = 0
            vec_vt = []
            vec_vnew = []
            vec_vlambda = []
            for n_test=1:N_runs
                N = m/d
                B = m
                # Alice's CGLMP bases from Eq. (32), or random bases.
                if cglmp
                    α = (0.0, 0.5)
                    U_bases = [cis(2π * j * (a + α[x]) / d) / sqrt(d)
                               for j in 0:d-1, a in 0:d-1, x in 1:m]
                else
                    U_bases = zeros(ComplexF64, d,d,m)
                    for l=1:m
                        U_bases[:,:,l] .= random_unitary(d)
                    end
                end
                olap_sq = zeros(d,d,m,m)
                G = zeros(m,m)
                @views for z=1:m, zz=1:m
                    olap_sq[:,:,z,zz] .=
                        abs2.(U_bases[:,:,z]' * U_bases[:,:,zz])
                end
                # Li et al.
                for z=1:m, zz=1:m
                    G[z,zz] = 1 - (d+1) * minimum(olap_sq[:,:,z,zz]) +
                            sum(abs2, olap_sq[:,:,z,zz]) / d
                end

                T = min(m, real((1 + sqrt(1 + 2*d * sum( G[z,zz] for z in 1:m, zz in 1:m if z != zz ))) / 2))

                # Observation 1 — largest eigenvalue of the centered Gram matrix
                H = reshape(permutedims(olap_sq, (1,3,2,4)), d*m, d*m) .- 1/d
                timing = @timed eigmax(Symmetric(H))
                lambda = timing.value
                eigen_time += timing.time

                # Analytical bound, Eq. (C17)
                eta = zeros(m, m)
                for z=1:m, zz=1:m
                    if z != zz
                        eta[z,zz] = min(1.0,
                            sqrt(max(0.0, sum(abs2, olap_sq[:,:,z,zz]) - 1)), max(0.0, 1 - d*minimum(olap_sq[:,:,z,zz])))
                    end
                end
                row_sums = vec(sum(eta; dims=2))
                T_new = min(m, 1 + sqrt(maximum(eta * row_sums)))

                BB_new = r/d * (m - T_new) + T_new
                push!(vec_vnew, min(1, real((BB_new - N)/(B - N))))
                
                TT = r/d*(m-T)+T
                LL = r/d*(m-lambda)+lambda
                min(1, real((TT - N)/(B - N))) == 1 ? count += 1 : nothing

                push!(vec_vt, min(1, real((TT - N)/(B - N))))
                push!(vec_vlambda, real((LL - N)/(B - N)))
            end
            println("Time elapsed for m = ", m, " and d = ", d, " = ", eigen_time)
            tot_d_time += eigen_time
            vt = sum(vec_vt) / N_runs
            vlambda = sum(vec_vlambda) / N_runs
            vnew = sum(vec_vnew) / N_runs

            if cglmp
                println(io, d, "\t", vt, "\t", vnew, "\t", vlambda)
            else
                println(io, d, "\t", m, "\t",
                    vt, "\t", vnew, "\t", vlambda, "\t",
                    vlambda - vt, "\t",
                    std(vec_vlambda), "\t",
                    vnew - vt, "\t",
                    std(vec_vnew))
            end
        end
        println("Total eigenvalue calculation time = ", tot_d_time)
        println("Total trivial Li values = ", count)
    end
end
