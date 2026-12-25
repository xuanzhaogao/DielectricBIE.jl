using DielectricBIE
import DielectricBIE as BI
using LinearAlgebra
using SparseArrays: nzrange
using FastGaussQuadrature: gausslegendre, gaussjacobi
using Test

isdefined(@__MODULE__, :lens_patches) || include("../shape/lens_patches.jl")
include("../references/cubic_sphere_reference.jl")
include("../references/cubic_sphere_rows.jl")
include("../references/sphere12_rows.jl")

# Brute-force rows (:dt, :sl) of P for targets X (P's anchor frame) with normals N: nq-point Gauss-Legendre on each fine
# u-segment × nq points on each of 8 equal v-pieces, Gauss-Jacobi for the weight u^pw on the weighted edge segment (the
# cardinal functions divided by u^pw there), the cardinal functions from tensor_rule_interp and plain differences of
# positions (the targets are far enough away for both)
function gcq_brute_rows(P, X, N; nq = 48)
    ru, rv = P.ru, P.rv
    t, w = gausslegendre(nq)
    us = Float64[]; wu = Float64[]; Eus = Matrix{Float64}[]
    for (sa, sb) in ru.segs
        if sa == 0 && ru.pw != 0
            tj, wj = gaussjacobi(nq, 0.0, ru.pw)
            u = sb .* (1 .+ tj) ./ 2
            append!(us, u); append!(wu, (sb / 2)^(ru.pw + 1) .* wj)
            push!(Eus, BI.tensor_rule_interp(ru, u) ./ u .^ ru.pw)
        else
            u = sa .+ (sb - sa) .* (1 .+ t) ./ 2
            append!(us, u); append!(wu, (sb - sa) / 2 .* w)
            push!(Eus, BI.tensor_rule_interp(ru, u))
        end
    end
    Eu = reduce(vcat, Eus)
    vs = reduce(vcat, [(k - 1 .+ (1 .+ t) ./ 2) ./ 8 for k in 1:8]); wv = repeat(w ./ 16, 8)
    Ev = BI.tensor_rule_interp(rv, vs)
    Y = Matrix{NTuple{3, Float64}}(undef, length(us), length(vs)); JW = zeros(length(us), length(vs))
    Threads.@threads for a in eachindex(us)
        for b in eachindex(vs)
            Y[a, b] = BI.curved_lpoint(P, us[a], vs[b])
            JW[a, b] = BI.curved_frame(P, us[a], vs[b])[4] * wu[a] * wv[b]
        end
    end
    return map(eachindex(X)) do i
        Kd = similar(JW); Ks = similar(JW)
        for j in eachindex(JW)
            d = X[i] .- Y[j]; r = norm(d)
            Kd[j] = JW[j] * dot(N[i], d) / (4π * r^3); Ks[j] = JW[j] / (4π * r)
        end
        (vec(permutedims(Eu' * Kd * Ev)), vec(permutedims(Eu' * Ks * Ev)))
    end
end

function gcq_row_error(kind, row, ref, ref_sl, D)
    scale = sum(abs, ref)
    if kind === :dt
        scale = max(scale, sum(abs, ref_sl) / D)
    end
    return sum(abs, row .- ref) / scale
end

function test_curved_own_row(P, node, ref)
    # the rule's node can differ in the last bit between machines (CI 2026-12-21: 0.9801449282487681 against the stored
    # 0.9801449282487682), so compare to a few ulps; the rows below are evaluated at the stored ref.on
    @test all(isapprox.(own_row_parameters(P, node), ref.on; rtol = 0, atol = 4eps()))
    x, n = P.lpoints[node], P.normals[node]
    ws = BI._CurvedNearWS(P)
    for kind in (:dt, :sl)
        row = BI.gcq_curved_row(kind, P, x; n, on = ref.on, ws)
        @test gcq_row_error(kind, row, getproperty(ref, kind), ref.sl, ws.diam) <= 1e-12
        @test iszero(ws.caps)
    end
end

@testset "Curved quadrature quick checks" begin
    @testset "Stretched cubic sphere own row" begin
        test_curved_own_row(cubic_sphere_row_panel(), 64, CUBIC_SPHERE_OWN_ROW)
    end
    sphere = sphere12_row_panel()
    @testset "Sphere p12 corner own row" begin
        test_curved_own_row(sphere, 12, SPHERE12_OWN_ROW)
    end

    g = CurvedGeometry(lens_patches(1.0, π / 3, π / 3, 4.0, 4.0, 1.0))
    @testset "Off-panel row against direct quadrature" begin
        panels = curved_gcq_mesh(g; nlev = 0, n_quad = 8, tol = 1e-6).interface.panels
        P = first(p for p in panels if p.kind == :edge)
        u, v = 0.3, 0.8
        n = BI.curved_frame(P, u, v)[3]
        D = BI._gcq_curved_diam(P)
        x = BI.curved_lpoint(P, u, v) .+ (0.1 * D) .* n
        dt, sl = only(gcq_brute_rows(P, [x], [n]))
        ws = BI._CurvedNearWS(P)
        @test gcq_row_error(:dt, BI.gcq_curved_row(:dt, P, x; n, ws), dt, sl, D) <= 1e-12
        @test gcq_row_error(:sl, BI.gcq_curved_row(:sl, P, x; ws), sl, sl, D) <= 1e-12
    end

    @testset "Build equality across tasks" begin
        itf = DielectricInterface([sphere], [4.0], [1.0])
        q = GCQNearQuad()
        policy = BI._NodeRulePolicy(0.0)
        C = BI._gcq_curved_near_corrections(q, itf, [1]; policy, ntasks = 1)
        @test length(nzrange(C, 1)) > 2 * BI.CURVED_NEAR_CHUNK
        @test C == BI._gcq_curved_near_corrections(q, itf, [1]; policy, ntasks = 3)
        F, B = BI._dt_parts(SCTLFarField(), q, itf)
        close(F.fmm)
        @test B isa BlockCorrection
        Bcsc = BlockCorrection(C, itf)
        @test B.rows == Bcsc.rows && B.cols == Bcsc.cols
        @test isequal(B.blocks, Bcsc.blocks)
    end
end

@testset "Curved weighted rows in both coordinates" begin
    # The same patch transposed, including the break next to the singular segment.
    gl = BI.gl_tensor_rule(8)
    r = BI.gcq_tensor_rule(edge_gcq_rule([-1/3]; tol = 1e-8))
    f(u, v) = (u, v, 0.2u^2 + 0.3v^2)
    P = CurvedPanel((0., 0., 0.), f, r, gl)
    Q = CurvedPanel(P.anchor, (u, v) -> f(v, u), gl, r; flip = true)
    for u in (r.x[1], r.segs[1][2], 0.5)
        x = f(u, 0.4)
        n = BI.curved_frame(P, u, 0.4)[3]
        sl = BI.gcq_curved_row(:sl, P, x; on = (u, 0.4))
        for kind in (:dt, :sl)
            a = BI.gcq_curved_row(kind, P, x; n, on = (u, 0.4))
            b = BI.gcq_curved_row(kind, Q, x; n, on = (0.4, u))
            bt = vec(transpose(reshape(b, length(r.x), :)))
            @test gcq_row_error(kind, bt, a, sl, BI._gcq_curved_diam(P)) <= 1e-12
        end
    end
    @test_throws "weighted edge segment" BI.gcq_curved_row(:sl, Q, f(0., 0.4); on = (0.4, 0.))

    # A spherical Duffy triangle. On the unit sphere Dᵀ = S/2 pointwise.
    tri(u, v) = ((u, u*v, 1.) ./ sqrt(1 + u^2 * (1 + v^2))) .- (0., 0., 1.)
    T = CurvedPanel((0., 0., 1.), tri, r, r; kind = :corner)
    ws = BI._CurvedNearWS(T)
    for on in ((r.x[1], r.x[1]), (0.5, 0.25), (2.0^-19, 2.0^-18))
        x = tri(on...)
        n = T.anchor .+ x
        d = BI.gcq_curved_row(:dt, T, x; n, on, ws)
        s = BI.gcq_curved_row(:sl, T, x; on, ws)
        @test sum(abs, 2d - s) <= 1e-12 * sum(abs, s)
        @test iszero(ws.caps)
    end
end
