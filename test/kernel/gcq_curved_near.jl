# The shared curved box tree and self rows, checked against independent quadrature.
using DielectricBIE
import DielectricBIE as BI
using LinearAlgebra
using SparseArrays: nzrange
using FastGaussQuadrature: gausslegendre, gaussjacobi
using HCubature
using Test

include(joinpath(@__DIR__, "..", "shape", "lens_patches.jl"))
include(joinpath(@__DIR__, "near_reference.jl"))      # _near_row_ref
include("../references/split_sphere_rows.jl")
include("../references/cubic_sphere_reference.jl")
include("../references/cubic_sphere_rows.jl")
include("../references/sphere12_rows.jl")
include("../references/lens12_rows.jl")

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

@testset "tasks" begin
    g = CurvedGeometry(lens_patches(1.0, π / 3, π / 3, 4.0, 4.0, 1.0))
    itf = curved_gcq_mesh(g; nlev = 0, n_quad = 8, tol = 1e-6).interface
    ps = itf.panels
    Xabs, _ = BI._node_coords(itf)
    tree = BI.KDTree(Xabs)
    nodes = [(k, j) for (k, P) in enumerate(ps) for j in eachindex(P.lpoints)]
    q = GCQNearQuad()
    for k in (findfirst(p -> p.kind == :edge, ps), findfirst(is_gl_panel, ps))
        P = ps[k]
        R = BI._gcq_curved_radius(P, q.η_gcq, q.gcq_far)
        cand, dist = BI._gcq_curved_nearest(P, Xabs, tree, R)
        ts = sort!([t for (i, t) in enumerate(cand) if nodes[t][1] == k || dist[i] <= R])
        nv = length(P.rv.x)
        X = [(ps[s].anchor .- P.anchor) .+ ps[s].lpoints[j] for (s, j) in nodes[ts]]
        N = [ps[s].normals[j] for (s, j) in nodes[ts]]
        on = [s == k ? (P.ru.x[(j - 1) ÷ nv + 1], P.rv.x[mod1(j, nv)]) : (NaN, NaN)
              for (s, j) in nodes[ts]]
        @test BI._curved_rows_threaded(P, :dt, X, N, on; ntasks = 1) ==
              BI._curved_rows_threaded(P, :dt, X, N, on; ntasks = 8)
    end

    q = GCQNearQuad(curved_gl = :julia)
    sources = eachindex(ps)
    policy = BI._NodeRulePolicy(0.0)
    C = BI._gcq_curved_near_corrections(q, itf, sources; policy, ntasks = 1)
    @test count(c -> length(nzrange(C, first(c))) > BI.CURVED_NEAR_CHUNK, panel_column_ranges(itf)) >= 4
    @test C == BI._gcq_curved_near_corrections(q, itf, sources; policy, ntasks = 4)
end

@testset "gcq_curved_row: off-panel targets" begin
    # (a) an affine CurvedPanel on a GCQ edge TensorPanel of a box: the TensorPanel's rows by the converged reference
    # _near_row_ref (η = 8, 24-point leaves; tensor_near_row's 12-point leaves are themselves 4.7e-14 off at h = 0.1)
    itf = single_dielectric_box3d_gcq(1.0, 1.0, 1.0, 10.0, 1.0; nlev = 2, n_quad = 8,
                                      rule = edge_gcq_rule(10.0, 1.0; tol = 1e-8))
    Pt = first(p for p in itf.panels if p.kind == :edge)
    @test Pt.ru.pw != 0
    o, eu, ev, Lu, Lv, nP = Pt.o, Pt.eu, Pt.ev, Pt.Lu, Pt.Lv, Pt.normal
    Pc = BI.CurvedPanel(Pt.anchor, (u, v) -> o .+ (u * Lu) .* eu .+ (v * Lv) .* ev, Pt.ru, Pt.rv; kind = :edge,
                        flip = dot(cross(collect(eu), collect(ev)), collect(nP)) < 0, dmap = (u, v) -> (Lu .* eu, Lv .* ev))
    @test all(n -> isapprox(collect(n), collect(nP); atol = 1e-15), Pc.normals)
    # 20 targets across the panel's edge (u = 0), 1e-7 … 1e-1 from it, at and between node rows.
    vpos = sort([Pt.rv.x; (Pt.rv.x[1:end-1] .+ Pt.rv.x[2:end]) ./ 2])
    across = [o .+ (vpos[mod1(i, length(vpos))] * Lv) .* ev .- δ .* nP
              for (i, δ) in enumerate(10.0 .^ range(-7, -1, length = 20))]
    # 10 targets 1e-6 … 1e-1 above the plane, over points near the edge, in the middle and at the far end.
    upos = [5e-10, Pt.ru.x[1], (Pt.ru.x[1] + Pt.ru.x[2]) / 2, Pt.ru.x[4], (Pt.ru.x[9] + Pt.ru.x[10]) / 2, Pt.ru.x[end]]
    @test upos[1] < Pt.ru.segs[1][2]
    above = [o .+ (upos[mod1(i, length(upos))] * Lu) .* eu .+ (vpos[mod1(3i, length(vpos))] * Lv) .* ev .+ h .* nP
             for (i, h) in enumerate(10.0 .^ range(-6, -1, length = 10))]
    ksl(d) = 1 / (4π * norm(d))
    Dc = BI._curved_diam(Pc, 0.0, 1.0, 0.0, 1.0)
    for (targets, nt) in ((across, .-eu), (above, nP)), x in targets
        gap = BI._curved_closest(Pc, x)[3]
        bound_dt = gap >= 1e-3 * Dc ? 1e-12 : 1e-14 * Dc / gap
        rt = _near_row_ref(d -> dot(nt, d) / (4π * norm(d)^3), Pt, x; η = 8.0, M = 24)
        rs = _near_row_ref(ksl, Pt, x; η = 8.0, M = 24)
        dt = BI.gcq_curved_row(:dt, Pc, x; n = nt)
        sl = BI.gcq_curved_row(:sl, Pc, x)
        err_dt = gcq_row_error(:dt, dt, rt, rs, Dc)
        err_sl = gcq_row_error(:sl, sl, rs, rs, Dc)
        @test err_dt <= bound_dt
        @test err_sl <= 1e-12
    end

    # (b) the lens edge panel (curved, weighted edge rule) against brute force: 4 nodes of neighbouring panels (the
    # same patch, the patch beside, the cap's top GL panel, the other cap across the rim) and 4 points off the surface,
    # all at least 0.05 × P's diameter from P
    g = CurvedGeometry(lens_patches(1.0, π / 3, π / 3, 4.0, 4.0, 1.0))
    m = curved_gcq_mesh(g; nlev = 0, n_quad = 8, tol = 1e-6)
    ps = m.interface.panels
    kP = findfirst(p -> p.kind == :edge, ps)
    P = ps[kP]
    @test P.ru.pw != 0
    diam = BI._curved_diam(P, 0.0, 1.0, 0.0, 1.0)
    offset(T, j) = (T.anchor .- P.anchor) .+ T.lpoints[j]
    X = NTuple{3, Float64}[]; N = NTuple{3, Float64}[]
    for k in (2, 8, 12, 13)
        T = ps[k]
        ds = [BI._curved_closest(P, offset(T, j))[3] for j in eachindex(T.lpoints)]
        @test minimum(ds) < 0.05 * diam                                 # a neighbour of P
        j = argmin(j -> ds[j] >= 0.05 * diam ? ds[j] : Inf, eachindex(ds))
        push!(X, offset(T, j)); push!(N, T.normals[j])
    end
    for (u, v, s) in ((0.02, 0.5, 0.05), (0.5, 0.05, -0.05), (0.3, 0.8, 0.1), (0.9, 0.3, -0.3))
        _, _, nn, _ = BI.curved_frame(P, u, v)
        push!(X, BI.curved_lpoint(P, u, v) .+ (s * diam) .* nn); push!(N, nn)
    end
    ref = gcq_brute_rows(P, X, N)
    worst = [0.0, 0.0]
    for i in eachindex(X)
        rd = BI.gcq_curved_row(:dt, P, X[i]; n = N[i]); rs = BI.gcq_curved_row(:sl, P, X[i])
        worst[1] = max(worst[1], gcq_row_error(:dt, rd, ref[i][1], ref[i][2], diam))
        worst[2] = max(worst[2], gcq_row_error(:sl, rs, ref[i][2], ref[i][2], diam))
    end
    @test worst[1] <= 1e-12
    @test worst[2] <= 1e-12

    # (c) across the rim: the nodes of the other cap's edge panel Q nearest P (as in test/ext/sctl_curved.jl), offsets
    # from the anchors' difference; all rows finite, and the 4 targets farthest from the rim against brute force
    mid(p, u, v) = p.anchor .+ BI.curved_lpoint(p, u, v)
    kQ = argmin(k -> m.panel_patch[k] in 6:10 && ps[k].kind == :edge ?
                     norm(collect(mid(ps[k], 0.0, 0.5) .- mid(P, 0.0, 0.5))) : Inf, eachindex(ps))
    Q = ps[kQ]
    XQ = [offset(Q, j) for j in eachindex(Q.lpoints)]
    rim_ws = BI._CurvedNearWS(P)
    off = fill((NaN, NaN), length(XQ))
    rows = (BI._curved_panel_rows(rim_ws, :dt, XQ, Q.normals, off),
            BI._curved_panel_rows(rim_ws, :sl, XQ, nothing, off))
    @test all(r -> all(isfinite, r), rows)
    far = sortperm([BI._curved_closest(P, x)[3] for x in XQ])[end-3:end]
    refQ = gcq_brute_rows(P, XQ[far], Q.normals[far]; nq = 64)
    worst_rim = [0.0, 0.0]
    for (i, j) in enumerate(far), s in 1:2
        kind = s == 1 ? :dt : :sl
        err = gcq_row_error(kind, view(rows[s], j, :), refQ[i][s], refQ[i][2], diam)
        worst_rim[s] = max(worst_rim[s], err)
    end
    @test worst_rim[1] <= 1e-12
    @test worst_rim[2] <= 1e-12

    # (e) targets across the rim within a few widths of P's weighted edge segment [0, 2^-K] (6e-8 here): points of Q
    # 6.9e-8, 6.3e-10 and 7.5e-13 from P, where the quadtree would take the whole edge segment as a leaf. Its own rule
    # (interpolatory product weights for u^pw, exact to degree nz - 1) was off by up to 2.3e-7 of max|row| there; the
    # segment is now split, and the rows converge in η
    for (uq, vq) in ((1e-7, 0.5), (1e-9, 0.3), (1e-12, 0.77))
        x = (Q.anchor .- P.anchor) .+ BI.curved_lpoint(Q, uq, vq)
        nq = BI.curved_frame(Q, uq, vq)[3]
        gap = BI._curved_closest(P, x)[3]
        ws6 = BI._CurvedNearWS(P; η = 6.0)
        sl6 = BI.gcq_curved_row(:sl, P, x; ws = ws6)
        dt6 = BI.gcq_curved_row(:dt, P, x; n = nq, ws = ws6)
        sl = BI.gcq_curved_row(:sl, P, x; ws = rim_ws)
        dt = BI.gcq_curved_row(:dt, P, x; n = nq, ws = rim_ws)
        err_dt = gcq_row_error(:dt, dt, dt6, sl6, diam)
        err_sl = gcq_row_error(:sl, sl, sl6, sl6, diam)
        @test err_dt <= 1e-14 * diam / gap
        @test err_sl <= 1e-12
    end

    # (f) top-cap GL panel, with four neighbouring nodes and four off-surface targets.
    Pg = first(p for p in ps if p.kind == :gl)
    Dg = BI._gcq_curved_diam(Pg)
    offg(T, j) = (T.anchor .- Pg.anchor) .+ T.lpoints[j]
    Xg = NTuple{3, Float64}[]; Ng = NTuple{3, Float64}[]
    for T in ps
        T === Pg && continue
        ds = [BI._curved_closest(Pg, offg(T, j))[3] for j in eachindex(T.lpoints)]
        minimum(ds) < 0.1 * Dg || continue
        j = argmin(j -> ds[j] >= 0.05 * Dg ? ds[j] : Inf, eachindex(ds))
        0.05 * Dg <= ds[j] <= Dg || continue
        push!(Xg, offg(T, j)); push!(Ng, T.normals[j])
        length(Xg) == 4 && break
    end
    @test length(Xg) == 4
    for (u, v, s) in ((0.02, 0.5, 0.05), (0.5, 0.05, -0.1), (0.3, 0.8, 0.3), (0.9, 0.3, -1.0))
        nn = BI.curved_frame(Pg, u, v)[3]
        push!(Xg, BI.curved_lpoint(Pg, u, v) .+ (s * Dg) .* nn); push!(Ng, nn)
    end
    function brute_errors(panel, targets, normals; nq = 64)
        ref = gcq_brute_rows(panel, targets, normals; nq)
        D = BI._curved_diam(panel, 0.0, 1.0, 0.0, 1.0)
        return map(enumerate((:dt, :sl))) do (k, kind)
            maximum(eachindex(targets)) do j
                row = BI.gcq_curved_row(kind, panel, targets[j]; n = normals[j])
                gcq_row_error(kind, row, ref[j][k], ref[j][2], D)
            end
        end
    end
    worst_f = brute_errors(Pg, Xg, Ng)
    @test all(<=(1e-12), worst_f)

    # (g) elongated panel, with outgoing rays along the long, short and diagonal directions.
    r8 = BI.gl_tensor_rule(8)
    Pe = BI.CurvedPanel((0.0, 0.0, 0.0), (u, v) -> (4u, v, 0.1 * (4u)^2 + 0.05v^2), r8, r8)
    De = BI._gcq_curved_diam(Pe)
    Xe = NTuple{3, Float64}[]; Ne = NTuple{3, Float64}[]
    for (u, v, a, b) in ((1.0, 0.5, 1, 0), (0.5, 1.0, 0, 1), (1.0, 1.0, 1, 1))
        yu, yv, nn, _ = BI.curved_frame(Pe, u, v)
        tangent = Tuple(normalize(collect(a .* yu .+ b .* yv)))
        for s in (0.05, 0.3, 1.0), side in (-1, 1)
            direction = (tangent .+ side .* nn) ./ sqrt(2)
            push!(Xe, BI.curved_lpoint(Pe, u, v) .+ (s * De) .* direction); push!(Ne, nn)
        end
    end
    # The near short-side targets are close relative to the long u direction.
    worst_g = brute_errors(Pe, Xe, Ne; nq = 192)
    @test all(<=(1e-12), worst_g)

    # (h) the eight targets in (b) plus twelve offsets of the same panel, batched and one at a time.
    Xh, Nh = copy(X), copy(N)
    for (u, v, s) in Iterators.product((0.02, 0.5, 0.9), (0.15, 0.75), (-0.1, 0.1))
        nn = BI.curved_frame(P, u, v)[3]
        push!(Xh, BI.curved_lpoint(P, u, v) .+ (s * diam) .* nn); push!(Nh, nn)
    end
    ws = BI._CurvedNearWS(P)
    ref_sl = BI.gcq_curved_row(:sl, P, Xh[1]; ws)
    for kind in (:dt, :sl)
        normals = kind === :dt ? Nh : nothing
        Rbatch = BI._curved_panel_rows(ws, kind, Xh, normals, fill((NaN, NaN), length(Xh)))
        Rsingle = reduce(vcat, [BI._curved_panel_rows(ws, kind, Xh[j:j], normals === nothing ? nothing : Nh[j:j],
                                                      [(NaN, NaN)]) for j in eachindex(Xh)])
        @test maximum(abs, Rbatch .- Rsingle) <= 1e-15 * maximum(abs, Rsingle)
        row = BI.gcq_curved_row(kind, P, Xh[1]; n = Nh[1], ws = BI._CurvedNearWS(P))
        @test gcq_row_error(kind, row, view(Rbatch, 1, :), ref_sl, diam) <= 1e-12
    end
    @test_throws ArgumentError BI.gcq_curved_row(:sl, Pg, Xg[1]; ws)

    # (i) targets at the parameter resolution cap, including a point on the chart.
    x0 = BI.curved_lpoint(P, 0.4, 0.6)
    nn = BI.curved_frame(P, 0.4, 0.6)[3]
    r_on = vec(BI._curved_panel_rows(ws, :sl, [x0], nothing, [(0.4, 0.6)]))
    for gap in (1e-15, 0.0)
        x = x0 .+ (gap * diam) .* nn
        row = BI.gcq_curved_row(:sl, P, x; ws)
        @test all(isfinite, row) && ws.caps >= 1
        @test sum(abs, row .- r_on) <= 1e-8 * sum(abs, r_on)
    end
    root = BI._curved_box!(ws, (0.0, 1.0, 0.0, 1.0))
    x_sample = Tuple(root.Y[:, 1, 1])
    row = BI.gcq_curved_row(:sl, P, x_sample; ws, maxdepth = 0)
    @test all(isfinite, row) && ws.caps == 1
end

# Adaptive same-panel reference on the original patch map. Integrate the
# singular segment in polar coordinates and the other segments by cubature.
# Tangent and second-derivative path integrals resolve close separations.
const GCQ_REF_GL = Dict(n => ((t, w) = gausslegendre(n); ((1 .+ t) ./ 2, w ./ 2)) for n in (4, 8, 12, 24))
# Σ_j |node-rule Dᵀ entry| of P's row for the target x (P's frame) with normal n: the row's scale, for the reference's
# absolute tolerance
function node_rule_scale(P, x, n)
    s = 0.0
    for (y, w) in zip(P.lpoints, P.weights)
        d = x .- y; r2 = dot(d, d)
        r2 == 0 && continue
        s += abs(w * dot(n, d) / (4π * r2 * sqrt(r2)))
    end
    return s
end
gcq_ref_nsel(λ) = λ < 1e-4 ? 4 : λ < 1e-2 ? 8 : λ < 0.1 ? 12 : 24
struct GCQRefTarget{F, PA, PP}
    f::F; pa::PA; P::PP
    c::NTuple{2, Float64}; k0::Int                       # the target's parameters and fine u-segment
    x::NTuple{3, Float64}; n::NTuple{3, Float64}         # its position (f ∘ pa) and normal
    su::Float64; sv::Float64; FF::NTuple{3, Float64}     # |y_u|, |y_v| and the first fundamental form there
end
function gcq_ref_geo(f, pa, u, v)
    du = BI.ForwardDiff.Dual{Nothing}(u, 1.0, 0.0); dv = BI.ForwardDiff.Dual{Nothing}(v, 0.0, 1.0)
    y = f(pa(du, dv)...)
    val(k) = BI.ForwardDiff.value(y[k]); part(k, j) = BI.ForwardDiff.partials(y[k], j)
    return (val(1), val(2), val(3)), (part(1, 1), part(2, 1), part(3, 1)), (part(1, 2), part(2, 2), part(3, 2))
end
function GCQRefTarget(f, pa, P, c::NTuple{2, Float64})
    k0 = clamp(searchsortedlast([sa for (sa, _) in P.ru.segs], c[1]), 1, length(P.ru.segs))
    x, yu, yv = gcq_ref_geo(f, pa, c...)
    return GCQRefTarget(f, pa, P, c, k0, x, BI.curved_frame(P, c...)[3], sqrt(dot(yu, yu)),
                        sqrt(dot(yv, yv)), (dot(yu, yu), dot(yu, yv), dot(yv, yv)))
end
# y(c + Δ) - y(c), and n·(y(c + Δ) - y(c))
function gcq_ref_pdiff(T, Δ)
    σs, ws = GCQ_REF_GL[gcq_ref_nsel(hypot(Δ...))]
    s = (0.0, 0.0, 0.0)
    for (σ, w) in zip(σs, ws)
        _, yu, yv = gcq_ref_geo(T.f, T.pa, T.c[1] + σ * Δ[1], T.c[2] + σ * Δ[2])
        s = s .+ w .* (yu .* Δ[1] .+ yv .* Δ[2])
    end
    return s
end
function gcq_ref_nd(T, Δ)
    σs, ws = GCQ_REF_GL[gcq_ref_nsel(hypot(Δ...))]
    nf(t) = dot(T.n, T.f(T.pa(T.c[1] + t * Δ[1], T.c[2] + t * Δ[2])...))
    d2(σ) = BI.ForwardDiff.derivative(t -> BI.ForwardDiff.derivative(nf, t), σ)
    return sum(w * (1 - σ) * d2(σ) for (σ, w) in zip(σs, ws))
end
# K J φ at c + Δ (φ flattened nu × nv), φ_u on fine segment k (the weight u^pw left out if !weight)
function gcq_ref_f(T, Δ, k, kind; weight = true)
    P = T.P; ru, rv = P.ru, P.rv
    z = (T.c[1] + Δ[1], T.c[2] + Δ[2])
    y, yu, yv = gcq_ref_geo(T.f, T.pa, z...)
    J = norm(cross(collect(yu), collect(yv)))
    λ = hypot(Δ[1] * T.su, Δ[2] * T.sv)
    d = λ >= 0.2 ? y .- T.x : gcq_ref_pdiff(T, Δ)                          # y - x
    r2 = dot(d, d)
    numerator = kind === :sl ? 1.0 : -(λ < 1e-2 ? gcq_ref_nd(T, Δ) : dot(T.n, d)) / r2
    sa, sb = ru.segs[k]; nz = length(ru.z0)
    ℓ = similar(ru.bw)
    ℓ ./= BI._barycentric!(ℓ, ru.z0, ru.bw, 2 * ((T.c[1] - sa) + Δ[1]) / (sb - sa) - 1)
    eu = view(ru.P, (k - 1) * nz .+ (1:nz), :)' * ℓ
    weight && ru.pw != 0 && (eu .*= z[1]^ru.pw)
    ev = vec(BI.tensor_rule_interp(rv, (z[2],)))
    return vec((J * numerator / (4π * sqrt(r2))) .* eu .* ev')
end

function gcq_ref_polar(T, R, k, kind, tol, atol; maxevals = 10^6)
    ua, ub, va, vb = R; c = T.c
    corners = ((ua, va), (ub, va), (ub, vb), (ua, vb))
    I = zeros(length(T.P.ru.x) * length(T.P.rv.x))
    for i in 1:4
        p = corners[i]; q = corners[mod1(i + 1, 4)]
        p0 = (p[1] - c[1], p[2] - c[2]); e = (q[1] - p[1], q[2] - p[2])
        det = abs(p0[1] * e[2] - p0[2] * e[1])
        det == 0 && continue
        g11, g12, g22 = T.FF
        A = g11 * e[1]^2 + 2g12 * e[1] * e[2] + g22 * e[2]^2
        B = g11 * p0[1] * e[1] + g12 * (p0[1] * e[2] + p0[2] * e[1]) + g22 * p0[2] * e[2]
        tst = -B / A
        brk = 0 < tst < 1 ? (0.0, tst, 1.0) : (0.0, 1.0)
        inner = t -> begin
            dz = (p0[1] + t * e[1], p0[2] + t * e[2])
            hquadrature(ρ -> (ρ * det) .* gcq_ref_f(T, (ρ * dz[1], ρ * dz[2]), k, kind), 0.0, 1.0;
                        rtol = tol / 10, atol = atol / 10, maxevals)[1]
        end
        for j in 1:length(brk)-1
            I .+= hquadrature(inner, brk[j], brk[j+1]; rtol = tol, atol, maxevals)[1]
        end
    end
    return I
end
# Reference row in P's node order.
function gcq_ref_row(T::GCQRefTarget, kind; tol = 1e-13)
    scale = kind === :sl ? BI._gcq_curved_diam(T.P) : node_rule_scale(T.P, BI.curved_lpoint(T.P, T.c...), T.n)
    return gcq_ref_row(T, tol, tol * scale; kind)
end
function gcq_ref_row(T::GCQRefTarget, tol, atol; kind = :dt, maxevals = 2 * 10^6)
    P = T.P; ru = P.ru; c = T.c
    I = zeros(length(ru.x) * length(P.rv.x))
    for (k, (sa, sb)) in enumerate(ru.segs)
        if sa <= c[1] <= sb
            I .+= gcq_ref_polar(T, (sa, sb, 0.0, 1.0), k, kind, tol, atol)
            continue
        end
        # v-breakpoints graded toward v0 (v0 ± ℓ 4^j, ℓ the segment's width or u-distance, whichever is larger), so that
        # hcubature starts from boxes of moderate aspect ratio along these long strips
        ℓ = max(sb - sa, max(sa - c[1], c[1] - sb, 0.0)) * T.su / T.sv
        vbr = [c[2]]
        for sgn in (-1, 1), j in 0:40
            v = c[2] + sgn * ℓ * 4.0^j
            0 < v < 1 || break
            push!(vbr, v)
        end
        vbr = sort(vcat(vbr, 0.0, 1.0))
        for (va, vb) in zip(vbr[1:end-1], vbr[2:end])
            if sa == 0 && ru.pw != 0
                δ = sb; γ = 1 / (1 + ru.pw)                                   # u = δ w^γ: u^pw du = δ^(1+pw) γ dw
                f = x -> (δ^(1 + ru.pw) * γ) .* gcq_ref_f(T, (δ * x[1]^γ - c[1], x[2] - c[2]), k, kind; weight = false)
                I .+= hcubature(f, (0.0, va), (1.0, vb); rtol = tol, atol, maxevals)[1]
            else
                f = x -> gcq_ref_f(T, (x[1] - c[1], x[2] - c[2]), k, kind)
                I .+= hcubature(f, (sa, va), (sb, vb); rtol = tol, atol, maxevals)[1]
            end
        end
    end
    return vec(permutedims(reshape(I, length(ru.x), length(P.rv.x))))
end

struct CurvedTiling
    boxes::Vector{NTuple{4, Float64}}
end

BI._curved_add_box!(tiles::CurvedTiling, t, ws, box) = push!(tiles.boxes, box.rect)
BI._curved_add_row!(::CurvedTiling, t, row) = nothing

function curved_self_tiles(panel, on)
    ws = BI._CurvedNearWS(panel)
    tiles = CurvedTiling(NTuple{4, Float64}[])
    BI._curved_self_row!(tiles, ws, Val(:sl), BI.curved_lpoint(panel, on...), on, ws.η, ws.maxdepth)
    total = sum(Iterators.flatten((tiles.boxes, ws.self.rects))) do rect
        ua, ub, va, vb = Rational{BigInt}.(rect)
        (ub - ua) * (vb - va)
    end
    return !isempty(tiles.boxes) && total == 1
end

@testset "gcq_curved_row: targets on the panel" begin
    for (label, make_panel, node, ref) in (
        ("Stretched cubic sphere own row", cubic_sphere_row_panel, 64, CUBIC_SPHERE_OWN_ROW),
        ("Sphere p12 corner own row", sphere12_row_panel, 12, SPHERE12_OWN_ROW),
        ("Lens p12 corner own row", lens12_row_panel, 277, LENS12_OWN_ROW),
    )
        @testset "$label" begin
            P = make_panel()
            @test own_row_parameters(P, node) == ref.on
            x, n = P.lpoints[node], P.normals[node]
            ws = BI._CurvedNearWS(P)
            for kind in (:dt, :sl)
                row = BI.gcq_curved_row(kind, P, x; n, on = ref.on, ws)
                @test gcq_row_error(kind, row, getproperty(ref, kind), ref.sl, ws.diam) <= 1e-12
                @test iszero(ws.caps)
            end
        end
    end

    # On the unit sphere n·(x − y) = ±|x − y|²/2.
    gs = CurvedGeometry(lens_patches(1.0, π / 2, π / 2, 2.0, 8.0, 1.0))
    # Match the BLAS setting used to construct the reference rows' GCQ density basis.
    ms = BI._blas_single(() -> curved_gcq_mesh(gs; nlev = 3, n_quad = 8, tol = 1e-12))
    pss = ms.interface.panels
    S = pss[findfirst(k -> ms.panel_patch[k] <= 5 && pss[k].kind == :edge, eachindex(pss))]       # upper cap
    nus, nvs, ss = length(S.ru.x), length(S.rv.x), S.ru.segs
    sph = [(S.ru.x[a], S.rv.x[b]) for a in (1, nus) for b in (1, nvs)]
    push!(sph, (0.77, 1e-5))
    err_sphere = zeros(length(sph)); nx = zeros(length(sph))
    Threads.@threads for q in eachindex(sph)
        local on, x, n
        on = sph[q]
        x = BI.curved_lpoint(S, on...); n = BI.curved_frame(S, on...)[3]
        nx[q] = dot(n, S.anchor .+ x)
        rd = BI.gcq_curved_row(:dt, S, x; n, on)
        rs = BI.gcq_curved_row(:sl, S, x; on)
        err_sphere[q] = sum(abs, rd .- sign(nx[q]) .* rs ./ 2) / sum(abs, rs)     # outward (+1) or inward (-1)
    end
    @test all(t -> abs(t) ≈ 1, nx)
    @test all(err_sphere .<= 5.7e-11)

    # R25: Chebyshev endpoint curvature amplification of the copy's tail coefficients limits Dᵀ
    # at u₀ ≤ 1e-11. The solved digits (G1) decide acceptance.
    @testset "Split-sphere near-edge rows" begin
        s1, s5 = ss[1][2], ss[5][2]
        targets = ((1.5s1, 0.37), (s1, 0.37), (s5, 0.0))
        # Same-chart errors with the local self region and the 3e-16 copy tail threshold.
        measured_dt_errors = (1.136445e-11, 5.383903e-13, 1.367772e-10)
        D = BI._gcq_curved_diam(S)
        ws = BI._CurvedNearWS(S)
        for (on, ref, measured) in zip(targets, SPLIT_SPHERE_NEAR_EDGE_ROWS, measured_dt_errors)
            @test on == ref.on && on[1] <= 1e-11
            x = BI.curved_lpoint(S, on...)
            n = BI.curved_frame(S, on...)[3]
            @test abs(dot(n, S.anchor .+ x)) ≈ 1
            rd = BI.gcq_curved_row(:dt, S, x; n, on, ws)
            rs = BI.gcq_curved_row(:sl, S, x; on, ws)
            @test gcq_row_error(:dt, rd, ref.dt, ref.sl, D) <= min(3 * measured, 1e-9)
            @test gcq_row_error(:sl, rs, ref.sl, ref.sl, D) <= 1e-12
        end
    end

    # (c) the affine CurvedPanel of (off-panel targets, a) on the box's GCQ edge TensorPanel: single-layer rows of own
    # nodes against tensor_near_row, whose quadtree recurses toward a target on the panel to maxdepth. Nodes: the
    # innermost (in v's middle and at its end), the u-nodes nearest their fine segment's end (0.7 % and 8.6 % of its
    # width), one in the middle, and one whose Duffy square is clipped at v = 0
    affine(T) = BI.CurvedPanel(T.anchor, (u, v) -> T.o .+ (u * T.Lu) .* T.eu .+ (v * T.Lv) .* T.ev, T.ru, T.rv;
                               kind = T.kind, flip = dot(cross(collect(T.eu), collect(T.ev)), collect(T.normal)) < 0,
                               dmap = (u, v) -> (T.Lu .* T.eu, T.Lv .* T.ev))
    boxpanels(nq) = single_dielectric_box3d_gcq(1.0, 1.0, 1.0, 10.0, 1.0; nlev = 2, n_quad = nq,
                                                rule = edge_gcq_rule(10.0, 1.0; tol = 1e-8)).panels
    ksl(d) = 1 / (4π * norm(d))
    function flat_err(T, C, on; ref = nothing)                         # C's single-layer row against tensor_near_row's
        x = BI.curved_lpoint(C, on...)
        r = BI.gcq_curved_row(:sl, C, x; on)
        rt = ref === nothing ? tensor_near_row(ksl, T, x) : ref
        return sum(abs, r .- rt) / sum(abs, rt)
    end
    Pt = first(p for p in boxpanels(8) if p.kind == :edge)
    Pc = affine(Pt)
    worst_flat = maximum(((a, b),) -> flat_err(Pt, Pc, (Pc.ru.x[a], Pc.rv.x[b])),
                         ((1, 4), (1, 1), (20, 5), (8, 8), (13, 4), (11, 1)))
    @test worst_flat <= 1e-12
    # points that are not nodes: 1e-5 from v = 0 in the last segment (R's v = 0 side next to the target gets
    # 2 DUFFY_NSIDE points; 1.6e-9 with DUFFY_NSIDE), on the boundary of segments 5 and 6 at v0 = 0
    e_flat2 = maximum(on -> flat_err(Pt, Pc, on), ((0.77, 1e-5), (Pc.ru.segs[5][2], 0.0)))
    @test e_flat2 <= 1e-12
    # next to the weighted edge segment: in segment 2, and on its boundary with segment 1 (u0 = s1). tensor_near_row
    # takes that segment whole as a leaf (its interpolatory rule; 1.6e-12 … 1.9e-12 off here, moving with η), so the
    # reference is the curved row at η = 6
    s1 = Pc.ru.segs[1][2]
    e_flat3 = maximum(((1.5 * s1, 0.37), (s1, 0.37))) do on
        flat_err(Pt, Pc, on; ref = BI.gcq_curved_row(:sl, Pc, BI.curved_lpoint(Pc, on...); on, η = 6.0))
    end
    @test e_flat3 <= 1e-12
    # and, loosely, against tensor_near_row itself: η = 6 against η = 1.5 cannot catch a tiling error next to the
    # edge segment that does not move with η
    e_flat3t = maximum(on -> flat_err(Pt, Pc, on), ((1.5 * s1, 0.37), (s1, 0.37)))
    @test e_flat3t <= 2e-11                                             # 1.9e-12 measured (tensor_near_row's leaf)
    # n_quad 16: a v-end own node of the last segment and a point near its corner (u0, v0) = (0.501, 0.001), where 16
    # Gauss points in ρ left 6.9e-14 and 1.4e-12 (now 20, from the basis' degree)
    Pt16 = first(p for p in boxpanels(16) if p.kind == :edge); Pc16 = affine(Pt16)
    e_flat4 = maximum(on -> flat_err(Pt16, Pc16, on), ((Pc16.ru.x[11], Pc16.rv.x[1]), (0.501, 0.001)))
    @test e_flat4 <= 1e-12
    # panels of a 1 × 2 × 0.5 box, where |y_u| ≠ |y_v|, so that R takes the cuts of the quadtree's boxes in all its
    # forms: Gauss-Legendre × Gauss-Legendre panels (one segment in u: k = 1, pw = 0) with Lu/Lv = 1/2 (R strictly
    # inside the root box in v: it keeps a piece below and one above) and 4 (Δv ≥ 1: R is the whole panel), and the
    # last segment of GCQ edge panels with Lu/Lv = 4 (R is all of segment k) and 1/4 (cut from the box peeled off
    # the cluster)
    pbox = single_dielectric_box3d_gcq(1.0, 2.0, 0.5, 10.0, 1.0; nlev = 2, n_quad = 8,
                                       rule = edge_gcq_rule(10.0, 1.0; tol = 1e-8)).panels
    e_flat5 = maximum(((:gl, 0.5), (:gl, 4.0), (:edge, 4.0), (:edge, 0.25))) do (kind, ratio)
        T = first(p for p in pbox if p.kind == kind && p.Lu / p.Lv ≈ ratio)
        C = affine(T)
        flat_err(T, C, (C.ru.x[kind === :gl ? 4 : end], C.rv.x[4]))
    end
    @test e_flat5 <= 1e-12

    # Lens edge own nodes and boundary targets, and GL corner and middle nodes.
    patches = lens_patches(1.0, π / 3, π / 3, 4.0, 4.0, 1.0)
    mesh(p) = curved_gcq_mesh(CurvedGeometry(p); nlev = 0, n_quad = 8, tol = 1e-6)
    m = mesh(patches)
    ps = m.interface.panels
    kP = findfirst(p -> p.kind == :edge, ps)
    kG = argmax(k -> ps[k].anchor[3] + BI.curved_lpoint(ps[k], 0.5, 0.5)[3],
                (k for k in eachindex(ps) if ps[k].kind == :gl))
    P = ps[kP]; Q = ps[kG]
    nu = length(P.ru.x)
    own = [(P.ru.x[a], P.rv.x[b]) for (a, b) in ((1, 4), (nu, 5), (12, 1), (8, 4))]
    boundary = [(P.ru.x[5], 1.0), (P.ru.segs[3][2], 0.4), (0.7, 0.0)]
    gl = [(Q.ru.x[a], Q.rv.x[b]) for (a, b) in ((1, 1), (4, 4))]
    function check_lens(k, points, kinds; sl_atol = 1e-13, bounds = 1e-12)
        panel = ps[k]
        f, pa = patches[m.panel_patch[k]].map, m.panel_param[k]
        D = BI._gcq_curved_diam(panel)
        err = zeros(length(points), length(kinds))
        caps = zeros(Int, length(points))
        Threads.@threads for j in eachindex(points)
            local on, T, x, ws, ref, row
            on = points[j]
            T = GCQRefTarget(f, pa, panel, on)
            ref_sl = gcq_ref_row(T, 1e-13, sl_atol * D; kind = :sl)
            x = BI.curved_lpoint(panel, on...)
            ws = BI._CurvedNearWS(panel)
            for (i, kind) in enumerate(kinds)
                ref = kind === :sl ? ref_sl : gcq_ref_row(T, kind)
                row = BI.gcq_curved_row(kind, panel, x; n = T.n, on, ws)
                err[j, i] = gcq_row_error(kind, row, ref, ref_sl, D)
                caps[j] += ws.caps
            end
        end
        @test all(err .<= bounds)
        @test all(iszero, caps)
    end
    check_lens(kP, own, (:dt,))
    # The composite SL reference agreed to rounding with the row here.
    # Tighten the adaptive reference's per-tile accuracy at the boundary.
    # At (0.7, 0.0) two Dᵀ references agree to rounding. The copy limits this row.
    check_lens(kP, boundary, (:dt, :sl); sl_atol = 1e-16,
               bounds = [1e-12 1e-12; 1e-12 1e-12; 3.5e-12 1e-12])
    check_lens(kG, gl, (:dt, :sl))

    # Both charts leave a nonempty complement, and the edge target uses both sides of a break.
    r = BI.gl_tensor_rule(8)
    thin = BI.CurvedPanel((0.0, 0.0, 0.0), (u, v) -> (u / 32, v, 0.0), r, r)
    @test curved_self_tiles(thin, (0.4, 0.6))
    @test curved_self_tiles(P, boundary[2])

    # A flat sector has a nonaffine chart and zero Dᵀ kernel.
    sector(u, v) = ((0.5 + 0.5u) * cos(π * v / 4), (0.5 + 0.5u) * sin(π * v / 4), 0.0)
    A = BI.CurvedPanel((0.0, 0.0, 0.0), sector, r, r; kind = :gl)
    Da = BI._gcq_curved_diam(A)
    z, w = BI._gl01(48)
    ws = BI._CurvedNearWS(A)
    for (i, j) in ((1, 1), (8, 4), (4, 1), (4, 4))
        u, v = (r.x[i], r.x[j])
        T = GCQRefTarget(sector, (u, v) -> (u, v), A, (u, v))
        a, b = max(0.0, u - 0.3), min(1.0, u + 0.3)
        c, d = max(0.0, v - 0.3), min(1.0, v + 0.3)
        ref = gcq_ref_polar(T, (a, b, c, d), 1, :sl, 1e-13, 1e-14)
        for (ua, ub, va, vb) in ((0.0, a, 0.0, 1.0), (b, 1.0, 0.0, 1.0), (a, b, 0.0, c), (a, b, d, 1.0))
            ua < ub && va < vb || continue
            for (i, zi) in enumerate(z), (j, zj) in enumerate(z)
                ref .+= ((ub - ua) * (vb - va) * w[i] * w[j]) .*
                        gcq_ref_f(T, (ua - u + (ub - ua) * zi, va - v + (vb - va) * zj), 1, :sl)
            end
        end
        ref = vec(permutedims(reshape(ref, length(r.x), length(r.x))))
        sl = BI.gcq_curved_row(:sl, A, T.x; on = T.c, ws)
        dt = BI.gcq_curved_row(:dt, A, T.x; n = T.n, on = T.c, ws)
        @test gcq_row_error(:sl, sl, ref, ref, Da) <= 1e-12
        @test sum(abs, dt) <= 1e-13 * sum(abs, sl) / Da
    end

    # Shift the patch maps, including the geometry subsequently sampled by the copy.
    function shifted_patch(p, s)
        return SurfacePatch((u, v) -> p.map(u, v) .+ (s, 0.0, 0.0);
                            p.eps_in, p.eps_out, p.flip)
    end
    function dt_rows(panel)
        ws = BI._CurvedNearWS(panel)
        return map(own) do on
            x = BI.curved_lpoint(panel, on...)
            BI.gcq_curved_row(:dt, panel, x; n = BI.curved_frame(panel, on...)[3], on, ws)
        end
    end
    base = dt_rows(P)
    for s in (10.0, 100.0, 1000.0)
        panel = mesh(shifted_patch.(patches, s)).interface.panels[kP]
        worst = maximum(sum(abs, row .- ref) / sum(abs, ref) for (row, ref) in zip(dt_rows(panel), base))
        @test worst <= 1e-14
    end

    # The weighted edge segment, parameters outside the panel, and inconsistent x.
    for on in ((P.ru.segs[1][2] / 2, 0.5), (0.0, 0.3))
        err = try
            BI.gcq_curved_row(:sl, P, BI.curved_lpoint(P, on...); on)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("edge segment", err.msg)
    end
    on = own[1]
    x = BI.curved_lpoint(P, on...)
    ws = BI._CurvedNearWS(P)
    row = BI.gcq_curved_row(:sl, P, x; on, ws)
    @test BI.gcq_curved_row(:sl, P, x .+ (1e-15, -1e-15, 1e-15); on, ws) == row
    @test_throws ArgumentError BI.gcq_curved_row(:sl, P, x .+ (1e-9, 0.0, 0.0); on, ws)
    @test_throws ArgumentError BI.gcq_curved_row(:sl, P, x; on = (-0.1, 0.5), ws)
    @test_throws ArgumentError BI.gcq_curved_row(:sl, P, x; on, ws = BI._CurvedNearWS(Q))
end
