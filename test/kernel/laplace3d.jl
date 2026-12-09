using DielectricBIE
import DielectricBIE as BI
using LinearAlgebra
using Random
using Test

function box3d_interface()
    return BI.single_dielectric_box3d(1.2, 0.8, 0.6, 4, 0.2, 2.0, 1.0, Float64; alpha = sqrt(2))
end

@testset "laplace3d kernels on meshed box" begin
    interface = box3d_interface()

    n = BI.num_points(interface)
    charges = randn(n)
    tol = 1e-12

    S_direct = BI.laplace3d_S(interface)
    S_direct[diagind(S_direct)] .= 0.0
    targets = zeros(Float64, 3, n)
    for (i, point) in enumerate(BI.eachpoint(interface))
        targets[1, i] = point.panel_point.point[1]
        targets[2, i] = point.panel_point.point[2]
        targets[3, i] = point.panel_point.point[3]
    end
    # SCTL's far field (a direct sum below 40000 targets) against the dense sums
    far = SCTLFarField(tol = tol)
    S_fmm = BI._pottrg_far(far, interface, targets) * charges
    @test norm(S_direct * charges - S_fmm) < 3e-14 * norm(S_direct * charges)          # 1.9e-15 measured

    DT_direct = BI.laplace3d_DT(interface)
    DT_direct[diagind(DT_direct)] .= 0.0
    DT_fmm = BI.apply_far!(zeros(n, 1), BI.far_field_operator(far, interface), reshape(charges, n, 1))[:, 1]
    @test norm(DT_direct * charges - DT_fmm) < 3e-14 * norm(DT_direct * charges)       # 1.9e-15 measured
end

@testset "laplace3d D constant density" begin
    interface = box3d_interface()
    D = BI.laplace3d_D(interface)
    D[diagind(D)] .= 0.0
    n = BI.num_points(interface)
    vals = D * ones(Float64, n)
    @test dot(abs.(vals .- 0.5), BI.all_weights(interface)) < 1e-1
end

function direct_D_trg(points, normals, weights, targets, charges)
    n = length(points)
    m = size(targets, 2)
    out = zeros(eltype(charges), m)
    for i in 1:m
        acc = zero(eltype(charges))
        trg = (targets[1, i], targets[2, i], targets[3, i])
        for j in 1:n
            acc += BI.laplace3d_grad(points[j], trg, normals[j]) * weights[j] * charges[j]
        end
        out[i] = acc
    end
    return out
end

@testset "laplace3d: SCTL's far field (point_charge_field, layer_field) against direct sums" begin
    Random.seed!(0)
    interface = box3d_interface()

    points = NTuple{3, Float64}[]
    normals = NTuple{3, Float64}[]
    weights = Float64[]
    for point in BI.eachpoint(interface)
        push!(points, point.panel_point.point)
        push!(normals, point.panel_point.normal)
        push!(weights, point.panel_point.weight)
    end

    n = length(points)
    charges = randn(n)
    tol = 1e-12

    targets = zeros(Float64, 3, n)
    for i in 1:n
        targets[1, i] = points[i][1]
        targets[2, i] = points[i][2]
        targets[3, i] = points[i][3]
    end

    S_direct = BI.laplace3d_S(interface)
    S_direct[diagind(S_direct)] .= 0.0
    far = SCTLFarField(tol = tol)
    X = reduce(hcat, collect.(points)); Nr = reduce(hcat, collect.(normals))
    # the single layer at the nodes by point charges (the coincident pair skipped), and the double layer at the nodes by
    # normal dipoles (layer_field's sign: n_s·(x_t - x_s), the negative of laplace3d_D's)
    S_fmm = point_charge_field(far, X, weights .* charges, targets)
    @test norm(S_direct * charges - S_fmm) < 3e-14 * norm(S_direct * charges)          # 2.1e-15 measured
    D_direct = BI.laplace3d_D(interface)
    D_direct[diagind(D_direct)] .= 0.0
    D_fmm = -vec(layer_field(far, X, Nr, zeros(1, n), reshape(weights .* charges, 1, n), targets))
    @test norm(D_direct * charges - D_fmm) < 3e-14 * norm(D_direct * charges)          # 1.8e-15 measured

    m = n + 2
    targets_off = zeros(Float64, 3, m)
    for i in 1:m
        idx = ((i - 1) % n) + 1
        targets_off[1, i] = points[idx][1] + 0.2 * normals[idx][1]
        targets_off[2, i] = points[idx][2] + 0.2 * normals[idx][2]
        targets_off[3, i] = points[idx][3] + 0.2 * normals[idx][3]
    end

    pot_direct = BI.laplace3d_pottrg(interface, targets_off) * charges
    pot_fmm = point_charge_field(far, X, weights .* charges, targets_off)
    @test norm(pot_direct - pot_fmm) < 3e-14 * norm(pot_direct)                        # 2.2e-15 measured

    D_trg_direct = direct_D_trg(points, normals, weights, targets_off, charges)
    D_trg_fmm = vec(layer_field(far, X, Nr, zeros(1, n), reshape(weights .* charges, 1, n), targets_off))
    @test norm(D_trg_direct - D_trg_fmm) < 3e-14 * norm(D_trg_direct)                  # 2.5e-15 measured
end

@testset "laplace3d box flux convergence" begin
    src = (0.1, 0.1, 0.1)
    n_quads = (2, 4, 6)
    errs = Float64[]

    for n_quad in n_quads
        interface = BI.single_dielectric_box3d(1.0, 1.0, 1.0, n_quad, 0.3, 2.0, 1.0, Float64; alpha = sqrt(2))
        flux = 0.0
        for p in BI.eachpoint(interface)
            flux += BI.laplace3d_grad(src, p.panel_point.point, p.panel_point.normal) * p.panel_point.weight
        end
        push!(errs, abs(flux - 1.0))
    end

    @test errs[2] <= errs[1]
    @test errs[3] <= errs[2]
    @test errs[3] < 1e-8
end
