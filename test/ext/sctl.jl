# Operator backends (far field x near quadrature) and SCTL.jl's.
using DielectricBIE
import DielectricBIE as BI
using LinearAlgebra, SparseArrays, Random
using HCubature
using Test

relerr(a, b) = norm(a - b) / norm(b)

# single-layer potential of the interpolated density at x, by adaptive cubature over every panel (reference)
function _ref_potential(itf, σ, x; rtol = 1e-12)
    acc = 0.0; off = 0
    for p in itf.panels
        nq = length(p.ru.x); vals = permutedims(reshape(σ[off+1:off+nq^2], nq, nq)); off += nq^2
        a, b, c, d = p.corners; cc = collect((a .+ b .+ c .+ d) ./ 4); bma = collect(b .- a); dma = collect(d .- a)
        area = norm(bma) * norm(dma); rx = zeros(nq); ry = zeros(nq)
        f = uv -> (BI.barycentric_row!(rx, p.ru.z0, p.ru.bw, uv[1]); BI.barycentric_row!(ry, p.rv.z0, p.rv.bw, uv[2]);
                   dot(rx, vals * ry) / (4π * norm(x .- (cc .+ bma .* (uv[1] / 2) .+ dma .* (uv[2] / 2)))) * area / 4)
        acc += hcubature(f, BI.StaticArrays.SVector(-1.0, -1.0), BI.StaticArrays.SVector(1.0, 1.0);
                         rtol = rtol, atol = 1e-15, maxevals = 10^7)[1]
    end
    return acc
end

# a self-defined near quadrature: any NearQuadrature with a near_corrections method
struct WrappedQuad <: BI.NearQuadrature
    inner::BI.NearQuadrature
end
BI.near_corrections(q::WrappedQuad, interface) = 2 .* BI.near_corrections(q.inner, interface)

@testset "operator backends" begin
    rng = MersenneTwister(7)
    itf = BI.single_dielectric_box3d(1.2, 0.8, 0.6, 8, 0.4, 4.0, 1.0, Float64)          # 40 panels, 2560 nodes
    n = BI.num_points(itf)
    X = randn(rng, n, 3)

    # SCTL's far field and the product near correction: the dense direct node rule plus the correction (a direct sum below
    # 40000 nodes, 2560 here); a vector is one column of the block
    A = dielectric_operator(itf; far = SCTLFarField(tol = 1e-12), near = GCQNearQuad(quad_tol = 1e-10))
    q = GCQNearQuad(quad_tol = 1e-10)
    C = BI.near_corrections(q, itf)
    τ = reduce(vcat, [fill(dielectric_tau(itf.eps_in[i], itf.eps_out[i]), BI.num_points(p))
                      for (i, p) in enumerate(itf.panels)])
    Yref = BI.laplace3d_DT(itf) * X .+ C * X .+ τ .* X
    @test relerr(A * X, Yref) < 1e-13                        # 7e-16 measured
    # The near correction's one- and three-column BLAS products can round differently.
    @test relerr(A * X[:, 2], (A * X)[:, 2]) <= 1e-14

    A2 = dielectric_operator(itf; far = SCTLFarField(tol = 1e-12), near = WrappedQuad(q))
    @test relerr(A2 * X - A * X, C * X) < 1e-10
    # ... or a matrix, or a function of the interface
    @test relerr(dielectric_operator(itf; far = SCTLFarField(tol = 1e-12), near = C) * X, A * X) < 1e-14
    @test relerr(dielectric_operator(itf; far = SCTLFarField(tol = 1e-12), near = i -> C) * X, A * X) < 1e-14
    @test_throws DimensionMismatch dielectric_operator(itf; near = spzeros(3, 3))
    @test default_far_field() isa SCTLFarField

    # GCQ interface: the same operator as the dense one (lhs_dielectric_box3d_gcq_dense: the node rule summed directly)
    ε = 10.0
    gcq = single_dielectric_box3d_gcq(1.0, 1.0, 1.0, ε, 1.0; nlev = 1, n_quad = 4,
                                      rule = edge_gcq_rule(ε, 1.0; tol = 1e-4))
    xg = randn(rng, BI.num_points(gcq))
    Ag_ref = lhs_dielectric_box3d_gcq_dense(gcq)
    Ag = dielectric_operator(gcq)                            # default far and near: SCTLFarField(), GCQNearQuad()
    @test relerr(Ag * xg, Ag_ref * xg) < 7e-13               # 7.3e-14 measured
    # corrections restricted to source panels: the GCQ method and the generic fallback (drop the other columns)
    gl = findall(is_gl_panel, gcq.panels); other = setdiff(eachindex(gcq.panels), gl)
    Cg_all = BI.near_corrections(GCQNearQuad(), gcq)
    @test BI.near_corrections(GCQNearQuad(), gcq, gl) + BI.near_corrections(GCQNearQuad(), gcq, other) ≈ Cg_all
    @test BI.near_corrections(CorrectionMatrix(Cg_all), gcq, other) == BI.near_corrections(GCQNearQuad(), gcq, other)
    @test default_near_quadrature(itf) isa GCQNearQuad
    @test default_near_quadrature(gcq) isa GCQNearQuad
    sph = BI._precompile_sphere_mesh().interface
    @test default_near_quadrature(sph) === GCQNearQuad()
    # on curved interfaces gcq_far is :max or :direction
    @test_throws ArgumentError BI.near_corrections(GCQNearQuad(gcq_far = :min), sph)
    Pgcq = sph.panels[findfirst(!is_gl_panel, sph.panels)]
    # A GCQ rule may be in v: exchanging u and v only permutes the nodes.
    Pv = BI.CurvedPanel(Pgcq.anchor, (u, v) -> Pgcq.lmap(v, u), Pgcq.rv, Pgcq.ru; kind = :edge, flip = !Pgcq.flip,
                         dmap = (u, v) -> reverse(Pgcq.dmap(v, u)))
    nu, nv = length(Pgcq.ru.x), length(Pgcq.rv.x)
    perm = vec(permutedims(reshape(1:(nu * nv), nv, nu)))
    Cu, Cv = (BI.near_corrections(GCQNearQuad(), DielectricInterface([P], [4.0], [1.0])) for P in (Pgcq, Pv))
    @test relerr(Matrix(Cv), Matrix(Cu)[perm, perm]) < 1e-11       # 2e-13 measured

    # Off-surface product potential against independent cubature.
    small = BI.single_dielectric_box3d(1.0, 1.0, 1.0, 4, 0.5, 4.0, 1.0, Float64)
    Xp, Np = BI._interface_targets_normals(small)
    σp = [cos(2Xp[1, i]) + Xp[2, i] * Xp[3, i] + 0.5 for i in 1:BI.num_points(small)]
    idp = [1, 17, 40, 77, 123, 200, 301, 333]
    Tp = hcat(Xp[:, idp] .+ (10.0 .^ -(1:length(idp)) ./ 2)' .* Np[:, idp], [0.1 0.9; 0.2 -0.3; 0.05 1.4])
    Pp = potential_operator(GCQPotential(quad_tol = 1e-10, far = SCTLFarField(tol = 1e-10)), small, Tp)
    @test size(Pp) == (size(Tp, 2), BI.num_points(small))
    up = Pp * σp
    uref = [_ref_potential(small, σp, Tp[:, t]) for t in axes(Tp, 2)]
    @test maximum(abs, up - uref) / maximum(abs, uref) < 1e-9
    Σp = [σp randn(rng, length(σp))]
    # linear up to the rounding of node rule minus correction, ~1e-16 / (distance to the nearest node): the targets
    # here reach 5e-9 from a node
    @test Pp * (Σp[:, 1] + 2Σp[:, 2]) ≈ Pp * Σp[:, 1] + 2 * (Pp * Σp[:, 2]) rtol = 1e-8
    @test isempty(potential_operator(GCQPotential(), small, zeros(3, 0)) * σp)
    # An order-six GL rule uses the same product evaluator.
    six = BI.single_dielectric_box3d(1.0, 1.0, 1.0, 6, 0.5, 4.0, 1.0, Float64)
    X6, N6 = BI._interface_targets_normals(six)
    σ6 = [cos(2X6[1, i]) + X6[2, i] * X6[3, i] + 0.5 for i in 1:BI.num_points(six)]
    T6 = X6[:, [3, 50, 101]] .+ [1e-2, 1e-4, 1e-6]' .* N6[:, [3, 50, 101]]
    u6 = potential_operator(GCQPotential(quad_tol = 1e-10, far = SCTLFarField(tol = 1e-10)), six, T6) * σ6
    @test maximum(abs, u6 - [_ref_potential(six, σ6, T6[:, t]) for t in 1:3]) / maximum(abs, u6) < 1e-9

    # GCQPotential with SCTL's far field
    Tg = hcat(rand(rng, 3, 20) .* 2 .- 1, [0.501, 0.499, 0.4999])
    ug = potential_operator(GCQPotential(far = SCTLFarField(tol = 1e-12)), gcq, Tg) * xg
    @test maximum(abs, ug - BI.potential_tensor(gcq, xg, [Tuple(Tg[:, t]) for t in axes(Tg, 2)])) / maximum(abs, ug) < 1e-10

    # batch mode: block GMRES through solve_dielectric_box3d_block (two sources, one solve)
    xs = -0.3:0.3:0.3
    P = [(x, y, z) for x in xs for y in xs for z in xs]
    pos = reduce(hcat, collect.(P))
    vss = [VolumeSource(pos, fill(0.027, length(P)), [exp(-((p[1] - c)^2 + p[2]^2 + p[3]^2) / 0.1) for p in P])
           for c in (0.0, 0.2)]
    boxes = [(center = (0.0, 0.0, 0.0), Lx = 4.0, Ly = 4.0, Lz = 4.0)]
    screening = (; screen_boxes = boxes, screen_epses = [11.7], screen_eps_out = 1.0)
    bitf = multi_dielectric_box3d_rhs_adaptive(4, 2.0, boxes, screening.screen_epses, vss, 1e-2; eps_out = 1.0)
    kw = (; screening..., fmm_tol = 1e-10, up_tol = 1e-10, rtol = 1e-11, itmax = 300)
    Σ0, _ = solve_dielectric_box3d_block(bitf, vss; kw...)                     # SCTLFarField(tol = fmm_tol)
    Σ1, _ = solve_dielectric_box3d_block(bitf, vss; kw..., far = SCTLFarField(tol = 1e-12))
    @test size(Σ1) == size(Σ0) == (BI.num_points(bitf), 2)
    @test relerr(Σ1, Σ0) < 1e-8
    # The batch default uses the same product potential and tolerance.
    # (range_factor is accepted and ignored), and V contracts that potential
    ev = GCQPotential(quad_tol = 1e-10, far = SCTLFarField(tol = 1e-10))
    Ps_b = potential_operator(ev, bitf, pos)
    Φd = BI.evaluate_batch_potential(bitf, Σ0, vss, pos; screening..., lhs_tol = 1e-10, volume_tol = 1e-8, range_factor = 3.0)
    Φs = BI.evaluate_batch_potential(bitf, Σ0, vss, pos; screening..., lhs_tol = 1e-10, volume_tol = 1e-8,
                                     potential = ev)
    @test maximum(abs, Φd - Φs) < 1e-13 * maximum(abs, Φs)
    Vd = BI.four_index_matrix(bitf, vss, Σ0; screening..., lhs_tol = 1e-10, volume_tol = 1e-8, range_factor = 3.0)
    Vs = BI.four_index_matrix(bitf, vss, Σ0; screening..., lhs_tol = 1e-10, volume_tol = 1e-8, potential = ev)
    tw = [v.weights .* v.density for v in vss]
    @test maximum(abs, Vd - Vs) < 1e-13 * maximum(abs, Vs)
    @test maximum(abs, Vs - [dot(tw[a], Φs[:, b]) for a in 1:2, b in 1:2]) < 1e-12 * maximum(abs, Vs)
    sref = [_ref_potential(bitf, Σ0[:, 1], pos[:, t]) for t in 1:4:size(pos, 2)]
    @test maximum(abs, Ps_b * Σ0[:, 1] - [_ref_potential(bitf, Σ0[:, 1], pos[:, t]) for t in axes(pos, 2)]) /
          maximum(abs, sref) < 1e-12
end

@testset "point_charge_field: SCTL's PVFMM against the direct sum" begin
    rng = MersenneTwister(21)
    S = rand(rng, 3, 50000); q = randn(rng, 50000); T = rand(rng, 3, 45000) .+ [1.5, 0.0, 0.0]   # 95k points: the FMM
    # the reference: the direct sums at 600 of the targets
    it = sort!(randperm(rng, size(T, 2))[1:600])
    u0 = [sum(q[s] / (4π * norm(T[:, t] .- S[:, s])) for s in eachindex(q)) for t in it]
    g0 = reduce(hcat, [sum(q[s] .* (S[:, s] .- T[:, t]) ./ (4π * norm(T[:, t] .- S[:, s])^3) for s in eachindex(q))
                       for t in it])
    for tol in (1e-6, 1e-10)
        u = point_charge_field(SCTLFarField(tol = tol), S, q, T); g = point_charge_field(SCTLFarField(tol = tol), S, q, T; grad = true)
        @test size(u) == (size(T, 2),) && size(g) == size(T)
        # the requested tolerance (measured: 1.1e-4 tol max|u0| at tol 1e-6, 3.5e-3 at 1e-10)
        @test maximum(abs, u[it] - u0) < tol * maximum(abs, u0)
        # the gradient to 2 tol (measured: 6.0e-3 tol max|g0| at tol 1e-6, 0.15 at 1e-10)
        @test maximum(abs, g[:, it] - g0) < 2 * tol * maximum(abs, g0)
    end
    @test size(point_charge_field(SCTLFarField(), S, q, zeros(3, 0); grad = true)) == (3, 0)
    # the RHS of a volume source by SCTL's far field and by the direct sum
    gsrc = BI.GaussianVolumeSource((0.0, 0.0, 0.0), 0.3, 12, 1e-6)
    iface = BI.single_dielectric_box3d(8.0, 8.0, 8.0, 3, 1.0, 4.0, 1.0)
    r0 = rhs_dielectric_box3d(iface, gsrc, 2.0)
    @test maximum(abs, rhs_dielectric_box3d(iface, gsrc, 2.0, SCTLFarField(tol = 1e-10)) - r0) < 1e-10 * maximum(abs, r0)
end

@testset "FMM3D is removed: no FMM3DFarField, far = :fmm3d and TOML far = \"fmm3d\" are ArgumentErrors" begin
    @test !isdefined(DielectricBIE, :FMM3DFarField) && !isdefined(DielectricBIE, :laplace3d_DT_fmm3d)
    @test_throws "FMM3D was removed" BI._gcq_far(:fmm3d)
    @test_throws ArgumentError BI._gcq_far(:fmm3d)
    @test BI._gcq_far(:sctl)(1e-9) == SCTLFarField(tol = 1e-9)
    mktempdir() do dir
        base = read(joinpath(@__DIR__, "..", "fixtures", "system_small.toml"), String)
        f = joinpath(dir, "c.toml"); write(f, base * "\n[backend]\nfar = \"fmm3d\"\n")
        @test_throws "FMM3D was removed" load_campaign(f)
    end
end
