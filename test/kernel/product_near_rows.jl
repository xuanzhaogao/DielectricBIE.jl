# The leaf contraction of the near traversal (src/kernel/near_leaf.jl): the one weighted moment builder
# (_moment_map!) of clusters and multi-segment intervals, the leaf maps of parts of one segment, and the rows of
# _near_rows! (the walk with _near_leaf!), against references independent of that code: the test-only rows of
# near_reference.jl (their convergence is near_reference_converged, in product_near_walk.jl), the BigFloat closed forms
# of the rectangle, and Gauss-Legendre of 64 points per segment piece. Metrics and floors as in the plan's Global
# Constraints: cardinal max_j |Δ_j| / Σ_j |row_j| and densities |Δ·σ| / (|row| |σ|), each with the floor 16 eps × A
# (A_j = ∫ |K φ_j|) in the same norm. The cluster tables and their Gauss-Jacobi rules: near_tables.jl.
using DielectricBIE
import DielectricBIE as DB
using LinearAlgebra, Random
using Test

include(joinpath(@__DIR__, "near_reference.jl"))

# a rule with the given fine segments whose nodes are the fine nodes (P the identity, weight s^pw): every piecewise
# polynomial of degree nz - 1 (times s^pw) is in its span, and a cardinal function is one segment's Lagrange polynomial
function pnr_rule(segs; nz = 14, pw = 0.0)
    z0, wz = DB.gausslegendre(nz)
    x = reduce(vcat, [sa .+ (sb - sa) .* (1 .+ z0) ./ 2 for (sa, sb) in segs])
    w = reduce(vcat, [(sb - sa) / 2 .* wz for (sa, sb) in segs])
    return DB.TensorRule1D(x, w, segs, z0, wz, Matrix(1.0I, length(x), length(x)), pw)
end
# the segments of a graded GCQ rule: [0, 2^-K], then [2^-k, 2^-k+1] for k = K … 1
pnr_dyadic(K) = vcat([(0.0, 2.0^-K)], [(2.0^-k, 2.0^(1 - k)) for k in K:-1:1])
# A contiguous non-dyadic grid from 0: ends from 1 down, divided alternately by r1 and by r2 (`pairs` times), then
# [lo, the last end] and [0, lo]. A cluster whose last segment is short (a ratio below 2) splits into a cluster and an
# interval across segments (the half split cuts at the end nearest below half its length; a dyadic grid never makes
# one); a segment of ratio above 2 takes the moment builder's halving in an interval or a cluster
function pnr_nondyadic(r1, r2, pairs, lo)
    e = [1.0]
    for _ in 1:pairs
        push!(e, e[end] / r1, e[end] / (r1 * r2))
    end
    e = reverse(push!(e, lo, 0.0))
    return [(e[k], e[k + 1]) for k in 1:length(e) - 1]
end
# the Lagrange basis of the nodes z at t, by products
pnr_lagrange(z, t) = [prod(((t - z[m]) / (z[i] - z[m]) for m in eachindex(z) if m != i); init = 1.0) for i in eachindex(z)]
# The rule r on its grid refined until every positive piece of a weighted segment has β ≤ 2α (cut at α, 2α, 4α, … from
# its left end), with the same basis (P: each piece's fine nodes in its segment's Lagrange basis): the same rows, which
# the reference's leaves (s^pw in the weights of Gauss-Legendre leaves) integrate to rounding on such pieces only
function pnr_refined(r)
    nz = length(r.z0); segs = Tuple{Float64, Float64}[]; rows = Matrix{Float64}[]
    for (k, (sa, sb)) in enumerate(r.segs)
        cuts = [sa]
        if r.pw != 0 && sa > 0
            while 2 * cuts[end] < sb
                push!(cuts, 2 * cuts[end])
            end
        end
        push!(cuts, sb)
        Pk = r.P[(k - 1) * nz .+ (1:nz), :]
        length(cuts) == 2 && (push!(segs, (sa, sb)); push!(rows, Pk); continue)
        for i in 1:length(cuts) - 1
            a, b = cuts[i], cuts[i + 1]
            push!(segs, (a, b))
            δ = (b - a) .* (1 .+ r.z0) ./ 2
            push!(rows, reduce(vcat, [pnr_lagrange(r.z0, 2 * ((a - sa) + d) / (sb - sa) - 1)' for d in δ]) * Pk)
        end
    end
    return DB.TensorRule1D(r.x, r.w, segs, r.z0, r.wz, reduce(vcat, rows), r.pw)
end
# the panel whose rows _near_row_ref takes for those of P: P itself, or P with its rules refined (pnr_refined) where a
# weighted segment from a positive α ends beyond 2α
function pnr_ref_panel(P)
    wide(r) = r.pw != 0 && any(sg -> sg[1] > 0 && sg[2] > 2 * sg[1], r.segs)
    wide(P.ru) || wide(P.rv) || return P
    ru = wide(P.ru) ? pnr_refined(P.ru) : P.ru; rv = wide(P.rv) ? pnr_refined(P.rv) : P.rv
    return TensorPanel(P.normal, P.anchor, P.o, P.eu, P.ev, P.Lu, P.Lv, ru, rv, P.kind, P.plane)
end

# the kernels in the sign of _near_rows!: Dᵀ = n·(x - y) / (4π |x - y|³), single layer 1 / (4π |x - y|)
pnr_sl(d) = 1 / (4π * norm(d))
pnr_dt(n) = d -> (n[1] * d[1] + n[2] * d[2] + n[3] * d[3]) / (4π * norm(d)^3)
# the row of target t of R (nbu × nt × nbv), in the node order (i_u - 1) n_v + j_v
pnr_row(R, t) = vec(permutedims(R[:, t, :]))
# a TensorPanel in the orthonormal frame (eu, ev, eu × ev) at a fixed anchor
pnr_panel(ru, rv, Lu, Lv; eu = (1.0, 0.0, 0.0), ev = (0.0, 1.0, 0.0), o = (0.0, 0.0, 0.0)) =
    TensorPanel(Tuple(cross(collect(eu), collect(ev))), (0.1, 0.3, 0.7), o, eu, ev, Lu, Lv, ru, rv, :edge, 1)

# the rows of P at targets given in its anchor frame (xl), all in one batch, by _near_rows!
function pnr_rows(P, xls, kern; nrm = nothing)
    g = DB._near_geom(P)
    nt = length(xls)
    ur = zeros(nt); vr = zeros(nt); W = zeros(3, nt)
    for (t, xl) in enumerate(xls)
        ur[t], vr[t], w = DB._near_point(P, g, xl)
        W[:, t] .= w
    end
    T = DB._NearTargets(ur, vr, W, nrm === nothing ? nothing : reduce(hcat, collect.(nrm)))
    R = zeros(size(P.ru.P, 2), nt, size(P.rv.P, 2))
    DB._near_rows!(R, g, P.ru, P.rv, T, DB._NearWS(), kern)
    return R
end

# the number of (leaf, target) pairs of the walk of P's targets xls (its anchor frame) whose box satisfies pred
function pnr_leaf_count(pred, P, xls)
    g = DB._near_geom(P); fts = [DB._near_point(P, g, xl) for xl in xls]
    T = DB._NearTargets([f[1] for f in fts], [f[2] for f in fts], reduce(hcat, [collect(f[3]) for f in fts]), nothing)
    n = 0
    DB._near_walk!(g, P.ru, P.rv, T, DB._NearWS(), collect(eachindex(xls)), DB._near_roots(P.ru, P.rv)) do b, far
        n += pred(b) * length(far)
    end
    return n
end

# the corner rules of the triple junction (study 83: Si 11.9, SiO₂ 3.9 and the slab 2.4 in vacuum), u and v the most
# unequal pair of a corner panel
function pnr_tj_rules()
    boxes = [(center = (-129.453, 10.318, -132.0), Lx = 270.0, Ly = 270.0, Lz = 270.0),
             (center = (140.547, 10.318, -132.0), Lx = 270.0, Ly = 270.0, Lz = 270.0),
             (center = (5.547, 10.318, 7.5), Lx = 42.95357656, Ly = 44.06001031, Lz = 9.0)]
    m = DB.multi_dielectric_box3d_gcq(boxes, [11.9, 3.9, 2.4], 1.0; nlev = 0, n_quad = 12, tol = 1e-12)
    cs = [p for p in m.interface.panels if DB.is_gcq(p.ru) && DB.is_gcq(p.rv)]
    p = cs[argmax([abs(p.ru.pw - p.rv.pw) for p in cs])]
    return p.ru, p.rv
end

@testset "moment_unweighted_zero_start: a leaf [0, b] across three segments of an unweighted rule" begin
    r = pnr_rule([(0.0, 0.125), (0.125, 0.25), (0.25, 0.5), (0.5, 1.0)])
    tb = DB._tensor_near_tables(r)
    Q = DB.TENSOR_NEAR_Q; nb = size(r.P, 2); b = 0.375
    G = zeros(nb, Q)
    pts, _ = DB._moment_map!(G, r, tb, 0.0, 0.0, b, DB._NearWS().u)      # terminates (no halving toward s = 0)
    zq, wq = DB.gausslegendre(Q); bq = DB.gl_barycentric_weights(zq, wq)
    @test pts == b .* (1 .+ zq) ./ 2
    # 64 Gauss-Legendre points on each segment's piece: ∫ φ_j ℓ_q, ℓ_q the Lagrange polynomials of the leaf's points
    z64, w64 = DB.gausslegendre(64)
    Gr = zeros(nb, Q); A = zeros(nb, Q)                                 # and A = ∫ |φ_j| |ℓ_q|, the rounding's scale
    for (sa, sb) in ((0.0, 0.125), (0.125, 0.25), (0.25, b))
        s = sa .+ (sb - sa) .* (1 .+ z64) ./ 2
        E = DB.tensor_rule_interp(r, s)'; L = ((sb - sa) / 2 .* w64) .* DB._tensor_lagrange_mat(zq, bq, 2 .* s ./ b .- 1)'
        Gr .+= E * L; A .+= abs.(E) * abs.(L)
    end
    @test maximum(abs, G .- Gr) / maximum(abs, Gr) <= 1e-15 + 16 * eps() * maximum(A) / maximum(abs, Gr)
    @test all(iszero, G[(3 * 14 + 1):end, :])                          # the segment past b untouched
end

@testset "leaf_high_mode: one leaf at the admission boundary across a segment end, kinked and cardinal densities" begin
    rv = DB.gl_tensor_rule(8)
    z64, w64 = DB.gausslegendre(64)
    # (segments, weight, the leaf's u interval across the end s_j, Lv): the v side half the u side physically, so the
    # error is the u direction's (the kernel interpolated at 18 points against the basis' kink at s_j)
    for (segs, pw, ua, ub, sj, Lv) in (([(0.0, 0.25), (0.25, 0.5), (0.5, 1.0)], 0.0, 0.375, 0.75, 0.5, 0.75),
                                       ([(0.0, 0.1), (0.1, 0.5), (0.5, 1.0)], -0.6, 0.2, 0.75, 0.5, 1.1))
        ru = pnr_rule(segs; pw)
        g = DB._AffineGeom((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, Lv, 0.0), (0.0, 0.0, 0.0), hypot(1.0, Lv))
        tu, tv = DB._tensor_near_tables(ru), DB._tensor_near_tables(rv)
        box = DB._NearBox(0, ua, ub, 1, 0.25, 0.5, DB._ORIGIN0, DB._ORIGIN0, 3, 0)
        sh = DB._box_shape(g, box)
        nbu, nbv = size(ru.P, 2), size(rv.P, 2)
        for θ in (0.05, π / 2)                     # beyond the end u = ub, nearly in plane, and above the centre
            dir = (cos(θ), 0.0, sin(θ))
            nrm = normalize([0.3, -0.5, 0.8])
            for kern in (Val(:sl), Val(:dt))
                # the target 3 circumradii from the centre (the admission factor 1 + 2 η_leaf), just outside
                T = DB._NearTargets([sh.uc], [sh.vc], reshape(collect(3 * (1 + 1e-12) * sh.rad .* dir), 3, 1), reshape(nrm, 3, 1))
                Tin = DB._NearTargets([sh.uc], [sh.vc], reshape(collect(2.99 * sh.rad .* dir), 3, 1), reshape(nrm, 3, 1))
                @test DB._admit(g, box, T, 1) && !DB._admit(g, box, Tin, 1)
                R = zeros(nbu, 1, nbv)
                DB._near_leaf!(R, g, kern, box, [1], T, DB._NearWS(), ru, rv, tu, tv, 0)
                # reference: 64 points on each segment's piece of [ua, ub] × 64 on [0.25, 0.5]
                x = (sh.uc, sh.vc * Lv, 0.0) .+ T.w[:, 1]
                k = kern === Val(:sl) ? pnr_sl : pnr_dt(nrm)
                I = zeros(nbu, nbv); A = zeros(nbu, nbv)
                vs = 0.25 .+ 0.25 .* (1 .+ z64) ./ 2; wv = 0.25 / 2 .* w64
                Ev = DB.tensor_rule_interp(rv, vs)
                for (sa, sb) in segs
                    a, b = max(sa, ua), min(sb, ub)
                    a < b || continue
                    us = a .+ (b - a) .* (1 .+ z64) ./ 2; wu = (b - a) / 2 .* w64
                    Eu = DB.tensor_rule_interp(ru, us)
                    Kq = [k(x .- (u, v * Lv, 0.0)) * Lv * wu[i] * wv[j] for (i, u) in enumerate(us), (j, v) in enumerate(vs)]
                    I .+= Eu' * Kq * Ev; A .+= abs.(Eu') * abs.(Kq) * abs.(Ev)
                end
                Rm = R[:, 1, :]
                @test all(iszero, Rm[A .== 0])                       # the basis of segments the leaf misses
                @test maximum(abs.(Rm .- I)[A .> 0] ./ A[A .> 0]) <= 1e-13
                # the density |s - s_j| (its kink at the segment end), smooth in v: |Δ·σ| / (|row|·|σ|), floor 16 eps A·σ
                σ = abs.(ru.x .- sj) * ones(nbv)'
                den = sum(abs.(I) .* σ)
                @test abs(sum((Rm .- I) .* σ)) / den <= 1e-13 + 16 * eps() * sum(A .* σ) / den
            end
        end
    end
end

@testset "near_rows_nondyadic_walk: a non-dyadic weighted panel, whose walk admits cached clusters and intervals" begin
    # u: ratios 1.2 and 3 and one extreme segment [2^-30, 1.7e-3] (Codex's case: β/α = 1.8e6), pw = -0.9, the fine
    # nodes as nodes (cardinal functions jump at segment ends); v: Gauss-Legendre. The clusters holding the extreme
    # segment were one Gauss-Legendre pass over it (row errors 1e-2 of Σ|row|); they are the moment builder's maps now.
    # Parts of the extreme segment as leaves (the last two targets, inside it and above the edge) were 12 Gauss points
    # with s^pw in the weights (4e-2 … 1e-1 of Σ|row|); a weighted part with b > 2a is the moment builder's now
    ru = pnr_rule(pnr_nondyadic(1.2, 3.0, 5, 2.0^-30); nz = 10, pw = -0.9); rv = DB.gl_tensor_rule(8)
    P = pnr_panel(ru, rv, 0.25, 0.5); Pr = pnr_ref_panel(P)
    @test Pr !== P && length(Pr.ru.segs) > 2 * length(ru.segs)
    xls = [(0.1, 0.2, 2.0), (0.2, 0.25, 0.15), (0.05, 0.1, 0.02), (0.2, 0.3, 1e-6), (0.1, -0.05, 0.0),
           (0.17, 0.4, 0.05), (0.03, 0.25, 1e-4), (0.0125, 0.2, 1e-3), (2e-4, 0.3, 1e-4), (0.0, 0.25, 1e-9)]
    nt = Tuple(normalize([0.3, -0.5, 0.8]))
    Rs = pnr_rows(P, xls, Val(:sl)); Rd = pnr_rows(P, xls, Val(:dt); nrm = fill(nt, length(xls)))
    # the leaves of the same walk: cached clusters holding the extreme segment, intervals (each across a ratio-3
    # segment: the builder halves it), and parts of the extreme segment (the builder halves them too)
    @test pnr_leaf_count(b -> b.ku <= -2, P, xls) >= 1
    @test pnr_leaf_count(b -> b.ku == 0, P, xls) >= 1
    @test pnr_leaf_count(b -> b.ku == 2 && b.ua > 0 && b.ub > 2 * b.ua, P, xls) >= 1
    rng = MersenneTwister(1405)
    for (t, xl) in enumerate(xls)
        for (R, k) in ((Rs, pnr_sl), (Rd, pnr_dt(collect(nt))))
            ref = _near_row_ref(k, Pr, xl); A = _near_row_abs_ref(k, Pr, xl)
            Δ = pnr_row(R, t) .- ref
            @test maximum(abs, Δ) / sum(abs, ref) <= 1e-13 + 16 * eps() * maximum(A) / sum(abs, ref)
            for _ in 1:3
                σ = randn(rng, length(ref))
                den = dot(abs.(ref), abs.(σ))
                @test abs(dot(Δ, σ)) / den <= 1e-13 + 16 * eps() * dot(A, abs.(σ)) / den
            end
        end
    end
end

"""
    pnr_weighted_grad_big(x, A, B, p; q = 0, rtol = 1e-24) -> NTuple{3, BigFloat}

∇_x of weighted_sl_big (near_reference.jl): the gradient in x = (ξ, η, ζ) of ∫∫ u^p v^q / (4π |x - y|) over the
rectangle [0, A] × [0, B] (q = 0 or 1), the v integral J(X) of weighted_sl_big differentiated in closed form and the u
integral by `hquadrature` in BigFloat in s = u^(p+1), split at the target's own s when 0 < ξ < A (where the integrand
peaks at the scale of the target's distance). With ρ² = X² + ζ², X = u A - ξ: ∂/∂ξ = -(X/ρ) ∂/∂ρ, ∂/∂ζ = (ζ/ρ) ∂/∂ρ.
"""
function pnr_weighted_grad_big(x, A, B, p; q::Int = 0, rtol = 1e-24)
    q in (0, 1) || throw(ArgumentError("q must be 0 or 1"))
    setprecision(BigFloat, 192) do
        ξ, η, ζ = big.(x); A = big(A); B = big(B); p = big(p)
        # (∂J/∂ρ, ∂J/∂η) of J(X) = ∫_0^1 v^q B / sqrt(ρ² + (vB - η)²) dv
        function dJ(X)
            ρ2 = X^2 + ζ^2; ρ = sqrt(ρ2)
            RB = sqrt(ρ2 + (B - η)^2); R0 = sqrt(ρ2 + η^2)
            a = asinh((B - η) / ρ) + asinh(η / ρ)
            aρ = -((B - η) / RB + η / R0) / ρ; aη = 1 / R0 - 1 / RB
            q == 0 && return aρ, aη, ρ
            return (ρ / RB - ρ / R0 + η * aρ) / B, (-(B - η) / RB - η / R0 + a + η * aη) / B, ρ
        end
        function f(s)
            X = s^(1 / (p + 1)) * A - ξ
            jρ, jη, ρ = dJ(X)
            return [-(X / ρ) * jρ, jη, (ζ / ρ) * jρ]
        end
        cuts = 0 < ξ < A ? [big(0.0), (ξ / A)^(p + 1), big(1.0)] : [big(0.0), big(1.0)]
        I = sum(hquadrature(f, cuts[i], cuts[i + 1]; rtol, atol = 0, maxevals = 10^6)[1] for i in 1:length(cuts) - 1)
        return Tuple(A .* I ./ ((p + 1) * 4 * big(π)))
    end
end

@testset "near_rows_vs_reference: rows against _near_row_ref, 1e-12 … 2 panel sizes from the panel" begin
    run_full = get(ENV, "BI_RUN_FULL_TESTS", "0") == "1"
    rng = MersenneTwister(1404)
    # Gauss-Legendre directions of 12 nodes (n_quad = 12, the production degree): a part or a whole segment of one is
    # a leaf's 16 Gauss points against the segment's degree-11 basis (owner decision 2026-12-06 on limitation L2: with
    # 12 points, its own nodes for a whole segment, a leaf at the admission boundary erred by up to ~1e-11 of Σ|row|)
    gl = DB.gl_tensor_rule(12)
    wr = DB.gcq_tensor_rule(DB.edge_gcq_rule([-0.9]; tol = 1e-10))
    er = DB.gcq_tensor_rule(edge_gcq_rule(11.9, 1.0; tol = 1e-12))
    tju, tjv = pnr_tj_rules()
    # non-dyadic weighted rules, whose walks admit intervals (counted below): a GCQ rule on the graded grid with cells
    # halved (grid_tol, as polyhedron_mesh builds them: ratios 4/3 … 2), and the fine nodes as nodes on ratios 1.2 and 1.6
    # (every β ≤ 2α; wider weighted segments, which the builder halves as clusters, intervals and parts alike:
    # near_rows_nondyadic_walk)
    hr = DB.gcq_tensor_rule(DB.edge_gcq_rule([-0.278]; tol = 1e-12, grid_tol = 1e-12))
    nd = pnr_rule(pnr_nondyadic(1.2, 1.6, 10, 1.92^-10 / 1.5); nz = 10, pw = -0.6)
    Q = Matrix(qr([0.3 -1.1 0.7; 2.0 0.1 -0.4; 0.9 1.3 -2.2]).Q)        # a rotated frame
    eu, ev = Tuple(Q[:, 1]), Tuple(Q[:, 2])
    panels = [("GL×GL", pnr_panel(gl, gl, 0.5, 0.25; eu, ev)),
              ("GCQ×GL", pnr_panel(wr, gl, 0.25, 0.5)),
              ("GL×GCQ", pnr_panel(gl, er, 0.5, 0.25; eu, ev, o = (0.02, -0.01, 0.03))),
              ("GCQ×GCQ (triple junction, unequal)", pnr_panel(tju, tjv, 0.3, 0.2; eu, ev)),
              ("GCQ halved cells×GL", pnr_panel(hr, gl, 0.25, 0.5; eu, ev)),
              ("GCQ non-dyadic×GL", pnr_panel(nd, gl, 0.25, 0.5; eu, ev))]
    nper = run_full ? 200 : 50
    for (name, P) in panels
        Pr = pnr_ref_panel(P)
        n = collect(P.normal); a = collect(P.eu); b = collect(P.ev)
        diam = hypot(P.Lu, P.Lv)
        xls = NTuple{3, Float64}[]; nrms = NTuple{3, Float64}[]
        for i in 1:nper
            dist = 10.0^(-12 + (12 + log10(2 * diam)) * rand(rng))
            s = rand(rng, (-1.0, 1.0))
            near() = rand(rng, (0.0, 10.0^(-15 + 12 * rand(rng))))          # on the side, or near it
            u0, v0 = rand(rng), rand(rng)
            off = zeros(3)
            if i % 4 == 1                                                    # above the side u = 0 or v = 0
                rand(rng, Bool) ? (u0 = near()) : (v0 = near())
            elseif i % 4 == 2                                                # above the corner
                u0 = near(); v0 = near()
            elseif i % 4 == 3                                                # beside the panel, in plane or nearly
                u0 = rand(rng, (0.0, 1.0)); off = (u0 == 0 ? -1 : 1) * dist .* a
                dist *= rand(rng)
            end
            push!(xls, Tuple(collect(P.o) .+ (u0 * P.Lu) .* a .+ (v0 * P.Lv) .* b .+ off .+ (s * dist) .* n))
            push!(nrms, Tuple(normalize(randn(rng, 3))))
        end
        Rs = pnr_rows(P, xls, Val(:sl)); Rd = pnr_rows(P, xls, Val(:dt); nrm = nrms)
        (P.ru === hr || P.ru === nd) && @test pnr_leaf_count(b -> b.ku == 0, P, xls) > 0   # intervals in real walks
        for (t, xl) in enumerate(xls)
            for (R, k) in ((Rs, pnr_sl), (Rd, pnr_dt(collect(nrms[t]))))
                ref = _near_row_ref(k, Pr, xl); A = _near_row_abs_ref(k, Pr, xl)
                Δ = pnr_row(R, t) .- ref
                card = maximum(abs, Δ) / sum(abs, ref); fl = 16 * eps() * maximum(A) / sum(abs, ref)
                @test card <= 1e-13 + fl
                for _ in 1:3
                    σ = randn(rng, length(ref))
                    den = dot(abs.(ref), abs.(σ))                          # |row|·|σ| = Σ_j |row_j| |σ_j|
                    e = abs(dot(Δ, σ)) / den; fd = 16 * eps() * dot(A, abs.(σ)) / den
                    @test e <= 1e-13 + fd
                end
            end
        end
    end
    # A target 1e-18 and 1e-20 beside the side v = 0 (in plane) at u = 0.625 of the weighted direction: the walk hands
    # off to relative boxes in u, whose parts carry s^pw (the non-dyadic rule's, unrotated: the frame is the axes), vs the
    # BigFloat single layer and its gradient of the densities u^p and u^p v (weighted_sl_big, pnr_weighted_grad_big)
    P = pnr_panel(nd, gl, 0.25, 0.5)
    g = DB._near_geom(P)
    nbu, nbv = size(nd.P, 2), size(gl.P, 2)
    dens = ((0, ones(nbu * nbv)), (1, [v for u in nd.x for v in gl.x]))
    nrms = ((0.0, -1.0, 0.0), Tuple(normalize([0.3, -0.5, 0.8])))      # the neighbouring face's normal, a generic one
    for δ in (1e-18, 1e-20)
        w = (0.0, -δ, 0.0)
        Td = DB._NearTargets([0.625, 0.625], [0.0, 0.0], [collect(w) collect(w)], reduce(hcat, collect.(nrms)))
        Rd = DB._near_rows!(zeros(nbu, 2, nbv), g, nd, gl, Td, DB._NearWS(), Val(:dt))
        Rs = DB._near_rows!(zeros(nbu, 1, nbv), g, nd, gl, DB._NearTargets([0.625], [0.0], reshape(collect(w), 3, 1), nothing),
                            DB._NearWS(), Val(:sl))
        x = (0.625 * 0.25, -δ, 0.0)
        for (q, σ) in dens
            ref = weighted_sl_big(x, 0.25, 0.5, nd.pw; q)
            @test abs(dot(pnr_row(Rs, 1), σ) - ref) / abs(ref) <= 1e-13
            ∇ = pnr_weighted_grad_big(x, 0.25, 0.5, nd.pw; q)
            for (t, nt) in enumerate(nrms)
                ref = -sum(nt .* ∇)                                           # n·(x - y) / (4π r³) = -n·∇ 1/(4π r)
                @test abs(dot(pnr_row(Rd, t), σ) - ref) / abs(ref) <= 1e-13
            end
        end
    end
    # L2: a GCQ × GL(12) panel and a target 1.5 diameters below its corner, admitted at the root: in v the whole segment,
    # its degree-11 basis times the kernel, by the leaf's 16 Gauss points (by its 12 own nodes: 6.6e-13)
    P = pnr_panel(wr, gl, 0.25, 0.5)
    xl = (0.0, 2.534354368739365e-14, -0.8514134707645945); nt = normalize([0.3, -0.5, 0.8])
    for (k, nrm) in ((pnr_dt(nt), [Tuple(nt)]), (pnr_sl, nothing))
        ref = _near_row_ref(k, P, xl); A = _near_row_abs_ref(k, P, xl)
        Δ = pnr_row(pnr_rows(P, [xl], nrm === nothing ? Val(:sl) : Val(:dt); nrm), 1) .- ref
        @test maximum(abs, Δ) / sum(abs, ref) <= 1e-13 + 16 * eps() * maximum(A) / sum(abs, ref)
    end
end

@testset "near_rows_thin_rectangle: a thin GL(12) × GL(12) rectangle as one leaf at the admission boundary" begin
    # Codex's case (phase 1 review, (c) 7): the panel 1 × 0.05, its root admitted for a target 3 circumradii from its
    # centre, beyond its far end along u (in plane, then raised) or over a corner, and above it: along u the whole
    # segment's degree-11 basis times the kernel, which by the segment's 12 own nodes erred by ~4.5e-11 of Σ|row| (the
    # old box criterion split the panel first: 1.6e-16), by the leaf's 16 Gauss points now. Then a part of that segment,
    # [0.25, 0.75] × [0, 1], as one leaf at its own boundary along u, against 64 Gauss-Legendre points per direction
    gl = DB.gl_tensor_rule(12)
    P = pnr_panel(gl, gl, 1.0, 0.05)
    g = DB._near_geom(P); root = only(DB._near_roots(gl, gl)); sh = DB._box_shape(g, root)
    nt = normalize([0.3, -0.5, 0.8])
    dirs = [normalize([1.0, 0.0, 0.02]), normalize([1.0, 0.0, 1.0]), normalize([1.0, 0.05, 0.02]), [0.0, 0.0, 1.0]]
    for dir in dirs
        xl = Tuple(collect(DB._point(g, sh.uc, sh.vc)) .+ 3 * (1 + 1e-12) * sh.rad .* dir)
        ur, vr, w = DB._near_point(P, g, xl)
        @test DB._admit(g, root, DB._NearTargets([ur], [vr], reshape(collect(w), 3, 1), nothing), 1)
        for (k, kern, nrm) in ((pnr_sl, Val(:sl), nothing), (pnr_dt(nt), Val(:dt), [Tuple(nt)]))
            ref = _near_row_ref(k, P, xl); A = _near_row_abs_ref(k, P, xl)
            Δ = pnr_row(pnr_rows(P, [xl], kern; nrm), 1) .- ref
            @test maximum(abs, Δ) / sum(abs, ref) <= 1e-13 + 16 * eps() * maximum(A) / sum(abs, ref)
        end
    end
    tb = DB._tensor_near_tables(gl); nb = size(gl.P, 2)
    box = DB._NearBox(1, 0.25, 0.75, 1, 0.0, 1.0, DB._ORIGIN0, DB._ORIGIN0, 1, 0)
    bs = DB._box_shape(g, box)
    z64, w64 = DB.gausslegendre(64)
    us = 0.25 .+ 0.5 .* (1 .+ z64) ./ 2; vs = (1 .+ z64) ./ 2
    Eu = DB.tensor_rule_interp(gl, us); Ev = DB.tensor_rule_interp(gl, vs)
    for dir in dirs[1:3], (k, kern) in ((pnr_sl, Val(:sl)), (pnr_dt(nt), Val(:dt)))
        T = DB._NearTargets([bs.uc], [bs.vc], reshape(3 * (1 + 1e-12) * bs.rad .* dir, 3, 1), reshape(nt, 3, 1))
        @test DB._admit(g, box, T, 1)
        R = zeros(nb, 1, nb)
        DB._near_leaf!(R, g, kern, box, [1], T, DB._NearWS(), gl, gl, tb, tb, 0)
        x = DB._point(g, bs.uc, bs.vc) .+ Tuple(T.w[:, 1])
        Kq = [k(x .- DB._point(g, u, v)) * 0.05 * 0.25 * w64[i] * 0.5 * w64[j] for (i, u) in enumerate(us), (j, v) in enumerate(vs)]
        I = Eu' * Kq * Ev; A = abs.(Eu') * abs.(Kq) * abs.(Ev)
        @test maximum(abs.(R[:, 1, :] .- I) ./ A) <= 1e-13
    end
end

@testset "near_rows_nz16_admission: a whole GL(16) segment at its admission boundary (ruling R-z)" begin
    # A 1 × 1e-4 panel, GL(16) × GL(4), a target in its plane beyond the edge u = 1 at the root box's admission boundary
    # (1 + 2 η_leaf circumradii from its centre, just past it: the whole panel one leaf). Its 16 own nodes against the
    # degree-15 basis left ~ρ^-17 (1.1e-12 of A_j at η_leaf = 0.77, Codex's case); the leaf order max(16, ⌈(nz + 18)/2⌉)
    # gives nz = 16 17 points, ~ρ^-19. The row (the one leaf) against _near_row_ref with 24-point leaves: within 1e-13 of
    # A_j at η_leaf = 0.77 and 1
    ru = DB.gl_tensor_rule(16); rv = DB.gl_tensor_rule(4)
    @test DB._near_part_order(16) == 17 && length(DB._tensor_near_tables(ru).pgl[1]) == 17
    P = pnr_panel(ru, rv, 1.0, 1e-4); g = DB._near_geom(P)
    root = DB._near_roots(ru, rv)[1]; sh = DB._box_shape(g, root)
    tu, tv = DB._tensor_near_tables(ru), DB._tensor_near_tables(rv)
    for η_leaf in (0.77, 1.0)
        w = (1 + 2 * η_leaf) * (1 + 1e-12) * sh.rad .* (1.0, 0.0, 0.0)
        T = DB._NearTargets([sh.uc], [sh.vc], reshape(collect(w), 3, 1), nothing)
        @test DB._admit(g, root, T, 1; η_leaf)
        R = zeros(size(ru.P, 2), 1, size(rv.P, 2))
        DB._near_leaf!(R, g, Val(:sl), root, [1], T, DB._NearWS(), ru, rv, tu, tv, 0)
        xl = Tuple(collect(P.o) .+ collect(DB._point(g, sh.uc, sh.vc)) .+ collect(w))
        ref = _near_row_ref(pnr_sl, P, xl; η = 8.0, M = 24); A = _near_row_abs_ref(pnr_sl, P, xl; η = 8.0, M = 24)
        @test maximum(abs.(pnr_row(R, 1) .- ref) ./ A) <= 1e-13
    end
end

@testset "near_rows_nz20: 20 nodes per segment, the upper half of a segment as a leaf at the admission boundary" begin
    # A part of one segment, and a whole segment of fewer nodes, take max(16, ⌈(nz + 18)/2⌉) points of the leaf (ruling
    # R-z; 19 at nz = 20, whose whole segments keep their 20 own nodes): with nz = 20 (ninterp = 20) 16 points against
    # the degree-19 basis left 1e-12 of ∫|K φ_j| in one leaf of a basis of fine
    # cardinal functions (P = I), 2e-13 of A_j in its row. Thin panels 1 × 0.05 with a graded u-rule (P = I, and a GCQ
    # rule built with ninterp = 20, whose basis is smooth across its fine nodes), GL(12) in v; a target 3 circumradii
    # (1 + 1e-12) from the centre of the last segment's upper half, beyond it, raised or not, which the walk admits as
    # one leaf, and one 2 s_1 above the edge, whose walk admits the whole weighted segment [0, s_1] (its halves at the
    # same order). Rows against _near_row_ref with 24-point leaves (12 do not resolve the degree-19 basis): cardinal and
    # the brief's leaf bound 1e-13 of A_j; the leaf alone against 64 Gauss points per direction
    gl = DB.gl_tensor_rule(12)
    z64, w64 = DB.gausslegendre(64)
    nt = normalize([0.3, -0.5, 0.8])
    for ru in (pnr_rule(pnr_dyadic(12); nz = 20, pw = -0.268308),
               DB.gcq_tensor_rule(DB.edge_gcq_rule([-0.268308]; tol = 1e-12, ninterp = 20)))
        @test length(ru.z0) == 20 && length(DB._tensor_near_tables(ru).pgl[1]) == 19 == DB._near_part_order(20)
        P = pnr_panel(ru, gl, 1.0, 0.05); g = DB._near_geom(P)
        tu, tv = DB._tensor_near_tables(ru), DB._tensor_near_tables(gl)
        ns = length(ru.segs); sa, sb = ru.segs[ns]
        box = DB._NearBox(ns, (sa + sb) / 2, sb, 1, 0.0, 1.0, DB._ORIGIN0, DB._ORIGIN0, 2, 0)
        sh = DB._box_shape(g, box)
        us = box.ua .+ (box.ub - box.ua) .* (1 .+ z64) ./ 2; vs = (1 .+ z64) ./ 2
        Eu = DB.tensor_rule_interp(ru, us); Ev = DB.tensor_rule_interp(gl, vs)
        for dir in (normalize([1.0, 0.0, 0.02]), normalize([1.0, 0.3, 0.02]), normalize([1.0, 0.0, 1.0]))
            w = 3 * (1 + 1e-12) * sh.rad .* dir
            xl = Tuple(collect(DB._point(g, sh.uc, sh.vc)) .+ w)
            ur, vr, wt = DB._near_point(P, g, xl)
            leaves = DB._NearBox[]
            DB._near_walk!((b, f) -> push!(leaves, b), g, ru, gl, DB._NearTargets([ur], [vr], reshape(collect(wt), 3, 1), nothing),
                           DB._NearWS(), [1], DB._near_roots(ru, gl))
            @test any(b -> (b.ku, b.ua, b.ub, b.kv, b.va, b.vb) == (box.ku, box.ua, box.ub, box.kv, box.va, box.vb), leaves)
            for (k, kern, nrm) in ((pnr_sl, Val(:sl), nothing), (pnr_dt(nt), Val(:dt), [Tuple(nt)]))
                ref = _near_row_ref(k, P, xl; M = 24); A = _near_row_abs_ref(k, P, xl; M = 24)
                Δ = pnr_row(pnr_rows(P, [xl], kern; nrm), 1) .- ref
                @test maximum(abs, Δ) / sum(abs, ref) <= 1e-13 + 16 * eps() * maximum(A) / sum(abs, ref)
                @test maximum(abs.(Δ) ./ A) <= 1e-13
                # the leaf alone
                T = DB._NearTargets([sh.uc], [sh.vc], reshape(w, 3, 1), reshape(nt, 3, 1))
                R = zeros(size(ru.P, 2), 1, size(gl.P, 2))
                DB._near_leaf!(R, g, kern, box, [1], T, DB._NearWS(), ru, gl, tu, tv, 0)
                x = DB._point(g, sh.uc, sh.vc) .+ Tuple(w)
                J = 0.05 * (box.ub - box.ua) / 2 / 2
                Kq = [k(x .- DB._point(g, u, v)) * J * w64[i] * w64[j] for (i, u) in enumerate(us), (j, v) in enumerate(vs)]
                I = Eu' * Kq * Ev; Al = abs.(Eu') * abs.(Kq) * abs.(Ev)
                @test maximum(abs.(R[:, 1, :] .- I)[Al .> 0] ./ Al[Al .> 0]) <= 1e-13
            end
        end
        s1 = ru.segs[1][2]
        xl = Tuple(collect(P.o) .+ (0.5 * P.Lv) .* collect(P.ev) .+ (2 * s1) .* collect(P.normal))
        ur, vr, wt = DB._near_point(P, g, xl)
        leaves = DB._NearBox[]
        DB._near_walk!((b, f) -> push!(leaves, b), g, ru, gl, DB._NearTargets([ur], [vr], reshape(collect(wt), 3, 1), nothing),
                       DB._NearWS(), [1], DB._near_roots(ru, gl))
        @test any(b -> b.ku == 1 && b.ua == 0 && b.ub == s1 && b.ou.t1 == 0, leaves)
        for (k, kern, nrm) in ((pnr_sl, Val(:sl), nothing), (pnr_dt(nt), Val(:dt), [Tuple(nt)]))
            ref = _near_row_ref(k, P, xl; M = 24); A = _near_row_abs_ref(k, P, xl; M = 24)
            Δ = pnr_row(pnr_rows(P, [xl], kern; nrm), 1) .- ref
            @test maximum(abs, Δ) / sum(abs, ref) <= 1e-13 + 16 * eps() * maximum(A) / sum(abs, ref)
            @test maximum(abs.(Δ) ./ A) <= 1e-13
        end
    end
end

@testset "near_rows_subulp_edge: row sums at targets 1e-17 … 1e-20 from an edge at v = 0.625 vs closed forms" begin
    # an edge panel (Lu = Lv = 0.25, the graded rule across the edge u = 0, its fine nodes as nodes so that the
    # densities 1, u and v are in the span exactly; Gauss-Legendre along it), its frame the axes: a target is
    # (ξ, η, ζ) = w + (0, 0.625 Lv, 0) from the corner o exactly
    ru = pnr_rule(pnr_dyadic(30)); rv = DB.gl_tensor_rule(8)
    P = pnr_panel(ru, rv, 0.25, 0.25)
    g = DB._near_geom(P)
    nbu, nbv = size(ru.P, 2), size(rv.P, 2)
    dens = Dict(:one => ones(nbu * nbv), :u => [u for u in ru.x for v in rv.x], :v => [v for u in ru.x for v in rv.x])
    nrms = ((-1.0, 0.0, 0.0), Tuple(normalize([0.3, -0.5, 0.8])))       # the neighbouring face's normal, a generic one
    for base in ((0.0, 0.0, 0.0), (-1e-12, 0.0, 0.0), (0.0, 0.0, -1e-12))  # the shared edge; a distinct one in/off plane
        for δ in (1e-17, 1e-19, 1e-20)
            w = base .- (0.0, 0.0, δ)
            T = DB._NearTargets([0.0, 0.0], [0.625, 0.625], [collect(w) collect(w)], reduce(hcat, collect.(nrms)))
            Ts = DB._NearTargets([0.0], [0.625], reshape(collect(w), 3, 1), nothing)
            Rd = DB._near_rows!(zeros(nbu, 2, nbv), g, ru, rv, T, DB._NearWS(), Val(:dt))
            Rs = DB._near_rows!(zeros(nbu, 1, nbv), g, ru, rv, Ts, DB._NearWS(), Val(:sl))
            x = (w[1], 0.625 * 0.25 + w[2], w[3])
            for (σn, σ) in dens
                ref = rect_sl_big(x, 0.25, 0.25, σn)
                @test abs(dot(pnr_row(Rs, 1), σ) - ref) / abs(ref) <= 1e-13
                ∇ = rect_dt_big(x, 0.25, 0.25, σn)
                for (t, nt) in enumerate(nrms)
                    ref = -sum(nt .* ∇)                                       # n·(x - y) / (4π r³) = -n·∇ 1/(4π r)
                    @test abs(dot(pnr_row(Rd, t), σ) - ref) / abs(ref) <= 1e-13
                end
            end
        end
    end
end

# the orthonormal frame (â, b̂, n̂) of a rectangle panel's affine geometry (a ⊥ b exactly), its sides, in BigFloat; the
# local coordinates (ξ, η, ζ) of a point p of its anchor frame (o = 0, a polyhedron panel's)
function pnr_frame(g)
    a = big.(collect(g.a)); b = big.(collect(g.b)); n = cross(a, b)
    return (; ah = a ./ norm(a), bh = b ./ norm(b), nh = n ./ norm(n), La = norm(a), Lb = norm(b))
end
pnr_local(F, p) = (dot(F.ah, p), dot(F.bh, p), dot(F.nh, p))

@testset "near_rows_constructors_subulp: _near_point and _near_target targets 1e-12 … 1e-20 from a rotated polyhedron panel" begin
    # Codex 1: the production target constructors on polyhedron panels against the closed forms. The panel is the
    # rectangle A × B of a rotated box (A, B, C3 orthogonal exactly, dyadic; A + B along the axis e1) at a translated
    # corner C0; its unit normal (0, 2, -1)/√5 has no e1 part, so the anchor-frame points (X1, ε2, ε3) with tiny ε2, ε3
    # lie at exact sub-ulp offsets from its diagonal u = v and its corner (1, 1), and the exact local coordinates of each
    # Float64 target (BigFloat) give the reference. The neighbour Pt along C3 through the side u = 0, anchored at that
    # side's far end C0 + B, puts its nodes at sub-ulp offsets from P's corner (0, 1) (_near_target). And Codex's own
    # case: an axis-aligned unit square at (0.5, 0.625, 1e-17) (the old foot (0, 0) gave 14.19 for 0.5). The density
    # metric |Δ| / (|row|·|σ|) (a target above the side u = 0 has the density u's Dᵀ near 0); 1e-13, but for the deep
    # targets' Dᵀ along the panel 2e-12 (the tangential gradient gains O(1) at each of ~300 levels, and their rounding)
    A, B, C3, C0 = (0.5, 0.25, 0.5), (0.625, -0.25, -0.5), (0.0, 0.5, -0.25), (1.125, -2.375, 0.75)
    gl = DB.gl_tensor_rule(8); gq = DB.gcq_tensor_rule(edge_gcq_rule(10.0, 1.0; tol = 1e-8))
    poly(q, ru, rv) = CurvedPanel(q(0.0, 0.0), DB._BilinearMap(q, 0.0, 0.0, 1.0, 1.0, false, (7, 0, 0, 0), UInt(7)), ru, rv)
    Psq = poly(DB.BilinearQuad(C0, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0)), gl, gl)
    P = poly(DB.BilinearQuad(C0, A, B, (0.0, 0.0, 0.0)), gl, gl)
    Pt = poly(DB.BilinearQuad(C0 .+ B, C3, .-B, (0.0, 0.0, 0.0)), gq, gl)
    s5 = sqrt(big(5))
    xs = NTuple{3, Float64}[]
    for h in (1e-12, 1e-17, 1e-20)
        for u0 in (0.25, 0.5)                                    # above the diagonal point (u0, u0) = (9 u0 / 8, 0, 0)
            push!(xs, (9 * u0 / 8, Float64(2h / s5), Float64(-h / s5)))
        end
        # beside the side u = 1 (h out of it, h above), 1e-9 from the corner along it: ε2, ε3 solved for ξ = |A| + h and
        # ζ = h at X1 = 9/8 - 5δ/(3√5) (ξ = (2X1 + ε2 + 2ε3)/3, ζ = (2ε2 - ε3)/√5)
        X1 = Float64(big(9) / 8 - 5 * big(1e-9) / (3 * s5))
        R1 = big(9) / 4 + 3 * big(h) - 2 * big(X1); R2 = big(h) * s5
        ε2 = (R1 + 2 * R2) / 5
        push!(xs, (X1, Float64(ε2), Float64(2 * ε2 - R2)))
        # the corner (1, 1) = (9/8, 0, 0): above it; out of u = 1 and above; out of v = 1 and below
        append!(xs, [(9 / 8, Float64(2h / s5), Float64(-h / s5)), (9 / 8, h, 0.0), (9 / 8, -h, -h)])
    end
    g = DB._near_geom(P); F = pnr_frame(g)
    gt = DB._near_geom(Pt); at = Pt.anchor .- P.anchor
    # (panel, geometry, frame, targets: (ur, vr, w) and the exact local coordinates)
    tg = Tuple{Float64, Float64, NTuple{3, Float64}, NTuple{3, BigFloat}}[]
    for x in xs
        push!(tg, (DB._near_point(P, g, x)..., pnr_local(F, big.(collect(x)))))
    end
    for (ut, vt) in ((1e-20, 1e-20), (1e-17, 1e-12), (1e-12, 1e-17), (2e-20, 3e-20), (1e-20, 0.5))
        node = big.(collect(at)) .+ big(ut) .* big.(collect(gt.a)) .+ big(vt) .* big.(collect(gt.b))   # Pt's map, exactly
        push!(tg, (DB._near_target(P, g, Pt, gt, at, ut, vt, Tuple(Float64.(node)))..., pnr_local(F, node)))
    end
    # deeper, walked to 360 halvings (more than four rebases; w has a part along the panel, the foot's rounding)
    tgd = similar(tg, 0)
    for h in (1e-60, 1e-90), u0 in (0.25, 0.5)
        x = (9 * u0 / 8, Float64(2h / s5), Float64(-h / s5))
        push!(tgd, (DB._near_point(P, g, x)..., pnr_local(F, big.(collect(x)))))
    end
    gsq = DB._near_geom(Psq)
    cases = [("Codex's square", gsq, pnr_frame(gsq), [(DB._near_point(Psq, gsq, (0.5, 0.625, 1e-17))..., big.((0.5, 0.625, 1e-17)))], 120),
             ("rotated rectangle", g, F, tg, 120), ("rotated rectangle, deep", g, F, tgd, 360)]
    # Codex's number: the constant density's Dᵀ row sum with the panel's normal, 1/2 to rounding
    let (ur, vr, w, xl) = cases[1][4][1]
        R = DB._near_rows!(zeros(8, 1, 8), gsq, gl, gl, DB._NearTargets([ur], [vr], reshape(collect(w), 3, 1),
                                                                          reshape([0.0, 0.0, 1.0], 3, 1)), DB._NearWS(), Val(:dt))
        @test abs(sum(R) - 0.5) <= 1e-15
    end
    dens = Dict(:one => ones(64), :u => [u for u in gl.x for v in gl.x], :v => [v for u in gl.x for v in gl.x])
    worst = 0.0
    for (name, gg, FF, T, md) in cases
        nt = length(T)
        ur = [t[1] for t in T]; vr = [t[2] for t in T]; W = reduce(hcat, [collect(t[3]) for t in T])
        nrms = (Tuple(Float64.(FF.nh)), Tuple(normalize([0.3, -0.5, 0.8])))      # the panel's normal, a generic one
        Rs = DB._near_rows!(zeros(8, nt, 8), gg, gl, gl, DB._NearTargets(ur, vr, W, nothing), DB._NearWS(), Val(:sl);
                            max_depth = md)
        Rd = [DB._near_rows!(zeros(8, nt, 8), gg, gl, gl, DB._NearTargets(ur, vr, W, repeat(collect(n), 1, nt)), DB._NearWS(),
                             Val(:dt); max_depth = md) for n in nrms]
        for (t, tt) in enumerate(T), (σn, σ) in dens
            xl = tt[4]
            ref = rect_sl_big(xl, FF.La, FF.Lb, σn)
            r = pnr_row(Rs, t)
            e = abs(dot(r, σ) - ref) / dot(abs.(r), abs.(σ))
            @test e <= 1e-13
            worst = max(worst, Float64(e))
            ∇ = rect_dt_big(xl, FF.La, FF.Lb, σn)
            for (k, n) in enumerate(nrms)
                ref = -sum(pnr_local(FF, big.(collect(n))) .* ∇)            # n·(x - y) / (4π r³) = -n·∇ 1/(4π r)
                r = pnr_row(Rd[k], t)
                e = abs(dot(r, σ) - ref) / dot(abs.(r), abs.(σ))
                @test e <= (md > 120 && k == 2 ? 2e-12 : 1e-13)
                worst = max(worst, Float64(e))
            end
        end
    end
    println("near_rows_constructors_subulp: worst relative error $worst")
end

@testset "near_rows_generic_kern: a callable kernel behind the function barrier; the separations of _near_sep" begin
    gq = DB.gcq_tensor_rule(edge_gcq_rule(10.0, 1.0; tol = 1e-8)); gl = DB.gl_tensor_rule(8)
    # a rectangle (constant J) and a bilinear panel (J and the term u v c at every point)
    for g in (DB._AffineGeom((0.0, 0.0, 0.0), (0.25, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.0), hypot(0.25, 0.5)),
              DB._AffineGeom((0.1, 0.2, 0.3), (1.0, 0.1, 0.0), (0.2, 0.9, 0.1), (0.05, -0.03, 0.02), 1.5))
        nrm(u, v) = Tuple(normalize(cross(collect(g.a .+ v .* g.c), collect(g.b .+ u .* g.c))))
        # near the edge, below the resolution of v = 0.625 (relative boxes), and far
        T = DB._NearTargets([0.0, 0.3, 0.5], [0.4, 0.625, 0.5],
                            [collect(1e-9 .* nrm(0.0, 0.4)) collect(1e-19 .* nrm(0.3, 0.625)) collect(0.7 .* nrm(0.5, 0.5))], nothing)
        nbu, nbv = size(gq.P, 2), size(gl.P, 2)
        R1 = DB._near_rows!(zeros(nbu, 3, nbv), g, gq, gl, T, DB._NearWS(), Val(:sl))
        R2 = DB._near_rows!(zeros(nbu, 3, nbv), g, gq, gl, T, DB._NearWS(), d -> 1 / (4π * sqrt(d[1]^2 + d[2]^2 + d[3]^2)))
        @test all(t -> maximum(abs, R1[:, t, :] .- R2[:, t, :]) <= 1e-14 * maximum(abs, R1[:, t, :]), 1:3)
        # every leaf's kernel sees x - y as _near_sep forms it, bitwise, in the order (v point, target, u point)
        tu, tv = DB._tensor_near_tables(gq), DB._tensor_near_tables(gl)
        ws = DB._NearWS(); wsm = DB._NearWS(); same = true; nrel = 0
        R = zeros(nbu, 3, nbv)
        DB._near_walk!(g, gq, gl, T, ws, [1, 2, 3], DB._near_roots(gq, gl)) do b, far
            seen = NTuple{3, Float64}[]
            DB._near_leaf!(R, g, d -> (push!(seen, d); 1.0), b, far, T, ws, gq, gl, tu, tv, 0)
            pu, _ = DB._near_dir_map!(wsm.u, gq, tu, b.ku, b.ou, b.ua, b.ub)
            pv, _ = DB._near_dir_map!(wsm.v, gl, tv, b.kv, b.ov, b.va, b.vb)
            same &= seen == [DB._near_sep(g, b, T, t, pu[i], pv[j]) for j in eachindex(pv) for t in far for i in eachindex(pu)]
            nrel += b.ref != 0
        end
        @test same && nrel > 0
    end
end

@testset "near_rows_bilinear: rows on a bilinear panel (J and the term u v c at every point) vs tensor Gauss-Legendre" begin
    # targets 0.2 … 0.6 of the panel's diameter away, where 32 × 32 Gauss-Legendre points on each of 4 × 4 sub-squares of
    # [0, 1]² integrate the smooth integrand to rounding (positions differenced in Float64 are accurate there)
    g = DB._AffineGeom((0.1, 0.2, 0.3), (1.0, 0.1, 0.0), (0.2, 0.9, 0.1), (0.05, -0.03, 0.02), 1.5)
    r = DB.gl_tensor_rule(6)
    yp(u, v) = g.o .+ u .* g.a .+ v .* g.b .+ (u * v) .* g.c
    nrmp(u, v) = normalize(cross(collect(g.a .+ v .* g.c), collect(g.b .+ u .* g.c)))
    tang(u, v) = normalize(collect(g.a .+ v .* g.c))
    # (u, v of the foot, x - y(foot)): above the panel on either side, and beside the side u = 1
    specs = [(0.3, 0.6, 0.3 .* nrmp(0.3, 0.6)), (0.5, 0.5, -0.9 .* nrmp(0.5, 0.5)), (0.9, 0.1, 0.4 .* nrmp(0.9, 0.1)),
             (1.0, 0.5, 0.3 .* tang(1.0, 0.5) .+ 0.05 .* nrmp(1.0, 0.5))]
    nt = length(specs)
    ur = [s[1] for s in specs]; vr = [s[2] for s in specs]
    W = reduce(hcat, [s[3] for s in specs])
    Nt = reduce(hcat, [normalize([0.3, -0.5, 0.8] .+ 0.1 * t) for t in 1:nt])
    T = DB._NearTargets(ur, vr, W, Nt)
    nb = size(r.P, 2)
    Rd = DB._near_rows!(zeros(nb, nt, nb), g, r, r, T, DB._NearWS(), Val(:dt))
    Rs = DB._near_rows!(zeros(nb, nt, nb), g, r, r, DB._NearTargets(ur, vr, W, nothing), DB._NearWS(), Val(:sl))
    z, w = DB.gausslegendre(32)
    for t in 1:nt
        x = yp(ur[t], vr[t]) .+ W[:, t]
        Is = zeros(nb, nb); Id = zeros(nb, nb)
        for i in 0:3, j in 0:3
            us = (i .+ (1 .+ z) ./ 2) ./ 4; vs = (j .+ (1 .+ z) ./ 2) ./ 4
            Eu = DB.tensor_rule_interp(r, us); Ev = DB.tensor_rule_interp(r, vs)
            for (a, u) in enumerate(us), (b, v) in enumerate(vs)
                d = x .- yp(u, v); rr = norm(d)
                J = norm(cross(collect(g.a .+ v .* g.c), collect(g.b .+ u .* g.c))) * w[a] * w[b] / 64
                Is .+= (J / (4π * rr)) .* (Eu[a, :] * Ev[b, :]')
                Id .+= (J * dot(Nt[:, t], d) / (4π * rr^3)) .* (Eu[a, :] * Ev[b, :]')
            end
        end
        @test maximum(abs, Rs[:, t, :] .- Is) / sum(abs, Is) <= 1e-13
        @test maximum(abs, Rd[:, t, :] .- Id) / sum(abs, Id) <= 1e-13
    end
end

# ---- The leaf-map cache (src/kernel/near_leaf.jl) ----
# Targets for the cache tests on panel P (its anchor frame), with normals: above the interior at 1e-6 … 1 diameters,
# beside a side, and 1e-19 from the edge u = 0 at v = 0.625 (relative boxes); a deterministic mix
function pnr_cache_targets(P; n = 24)
    rng = MersenneTwister(23)
    nrm = collect(P.normal); a = collect(P.eu); b = collect(P.ev); diam = hypot(P.Lu, P.Lv)
    xls = NTuple{3, Float64}[]; ns = NTuple{3, Float64}[]
    for i in 1:n
        u0, v0 = rand(rng), rand(rng); d = 10.0^(-6 + 6 * rand(rng)) * diam
        x = i % 3 == 0 ? collect(P.o) .+ (u0 * P.Lu) .* a .+ (v0 * P.Lv) .* b .+ d .* nrm :
            i % 3 == 1 ? collect(P.o) .+ (1 + d / P.Lu) * P.Lu .* a .+ (v0 * P.Lv) .* b .+ 0.1 * d .* nrm :
                         collect(P.o) .+ (u0 * P.Lu) .* a .+ (v0 * P.Lv) .* b .- d .* nrm
        push!(xls, Tuple(x)); push!(ns, Tuple(normalize(randn(rng, 3))))
    end
    g = DB._near_geom(P)
    ur = zeros(n + 1); vr = zeros(n + 1); W = zeros(3, n + 1)
    for (t, xl) in enumerate(xls)
        ur[t], vr[t], w = DB._near_point(P, g, xl)
        W[:, t] .= w
    end
    ur[n + 1], vr[n + 1] = 0.0, 0.625; W[:, n + 1] .= -1e-19 .* nrm               # (relative boxes)
    push!(ns, Tuple(normalize([0.3, -0.5, 0.8])))
    return g, DB._NearTargets(ur, vr, W, reduce(hcat, collect.(ns)))
end
pnr_cache_rows(P, g, T, kern, ws) = DB._near_rows!(zeros(size(P.ru.P, 2), length(T.ur), size(P.rv.P, 2)), g, P.ru, P.rv, T,
                                                  ws, kern)
# whether a direction (k, a, b) with origin o of rule r looks the store up: absolute, a part or an interval, and not a
# whole segment whose map is the tables' own
pnr_cached(r, k, o, a, b) = o.t1 == 0 && k >= 0 && !(k > 0 && DB._near_part_tabled(r, DB._tensor_near_tables(r), k, a, b))
# the direction maps a walk of T looks up in the store, u and v
function pnr_cache_lookups(P, g, T)
    n = 0
    DB._near_walk!(g, P.ru, P.rv, T, DB._NearWS(), collect(eachindex(T.ur)), DB._near_roots(P.ru, P.rv)) do b, far
        n += pnr_cached(P.ru, b.ku, b.ou, b.ua, b.ub) + pnr_cached(P.rv, b.kv, b.ov, b.va, b.vb)
    end
    return n
end
# the store's keys never hold a whole segment whose map is the tables' own (of the panel's rules)
function pnr_no_tabled_keys(ws, P)
    rs = Dict(objectid(DB._tensor_near_tables(r).pk) => r for r in (P.ru, P.rv))
    return all(key -> key[2] == 0 || !DB._near_part_tabled(rs[key[1]], DB._tensor_near_tables(rs[key[1]]), key[2], key[3],
                                                             key[4]), keys(ws.maps))
end

@testset "leaf_map_cache_bitwise: rows with the leaf-map cache disabled, cold and warm, bit for bit" begin
    gl = DB.gl_tensor_rule(12)
    wr = DB.gcq_tensor_rule(DB.edge_gcq_rule([-0.9]; tol = 1e-10)); er = DB.gcq_tensor_rule(edge_gcq_rule(11.9, 1.0; tol = 1e-12))
    tju, tjv = pnr_tj_rules()
    Q = Matrix(qr([0.3 -1.1 0.7; 2.0 0.1 -0.4; 0.9 1.3 -2.2]).Q); eu, ev = Tuple(Q[:, 1]), Tuple(Q[:, 2])
    panels = [pnr_panel(wr, gl, 0.25, 0.5), pnr_panel(gl, er, 0.5, 0.25; eu, ev, o = (0.02, -0.01, 0.03)),
              pnr_panel(tju, tjv, 0.3, 0.2; eu, ev), pnr_panel(pnr_rule(pnr_dyadic(12); nz = 8, pw = -0.6), gl, 0.3, 0.3)]
    shared = DB._NearWS()                                       # one store through every panel and kernel
    for P in panels
        g, T = pnr_cache_targets(P)
        nlook = pnr_cache_lookups(P, g, T)
        for kern in (Val(:sl), Val(:dt))
            off = DB._NearWS(map_cache = 0)
            R0 = pnr_cache_rows(P, g, T, kern, off)
            cold = DB._NearWS()
            R1 = pnr_cache_rows(P, g, T, kern, cold)
            n1 = copy(cold.mapstat)
            R2 = pnr_cache_rows(P, g, T, kern, cold)               # warm: every map a hit
            @test R1 == R0 && R2 == R0 && pnr_cache_rows(P, g, T, kern, shared) == R0
            @test isempty(off.maps) && off.mapstat == [0, 0, 0, 0]
            # [floats held, hits, misses, clears]: one lookup per absolute part or interval of a leaf (clusters and
            # relative directions bypass the store), the cold walk's misses its distinct maps, the warm walk all hits
            @test n1[2] + n1[3] == nlook && n1[3] == length(cold.maps) > 0
            @test cold.mapstat[2] - n1[2] == nlook && cold.mapstat[3] == n1[3] && cold.mapstat[4] == 0
            @test cold.mapstat[1] == sum(e -> length(e[2]) + length(e[3]), values(cold.maps))
            @test pnr_no_tabled_keys(cold, P)
        end
    end
    @test_throws ArgumentError DB._NearWS(map_cache = -1)
end

@testset "leaf_map_cache_collision: another tables' map under a live key is replaced, the rows unchanged" begin
    # every entry of a warm store planted with another rule's tables (its pk) and NaN maps under its own key, as a hash
    # shared by two tables' vectors would: each such entry is a miss, re-formed and replaced, and the rows are the same
    wr = DB.gcq_tensor_rule(DB.edge_gcq_rule([-0.9]; tol = 1e-10)); gl = DB.gl_tensor_rule(12)
    P = pnr_panel(wr, gl, 0.25, 0.5)
    g, T = pnr_cache_targets(P)
    R0 = pnr_cache_rows(P, g, T, Val(:sl), DB._NearWS(map_cache = 0))
    ws = DB._NearWS()
    @test pnr_cache_rows(P, g, T, Val(:sl), ws) == R0
    other = DB._tensor_near_tables(DB.gl_tensor_rule(5)).pk
    planted = collect(keys(ws.maps))
    for key in planted
        e = ws.maps[key]
        ws.maps[key] = (other, fill(NaN, length(e[2])), fill(NaN, size(e[3])))
    end
    m0 = ws.mapstat[3]
    @test pnr_cache_rows(P, g, T, Val(:sl), ws) == R0
    @test ws.mapstat[3] - m0 == length(planted)                     # each planted entry a miss
    owner = Dict(objectid(DB._tensor_near_tables(r).pk) => DB._tensor_near_tables(r).pk for r in (P.ru, P.rv))
    @test all(key -> ws.maps[key][1] === owner[key[1]] && !any(isnan, ws.maps[key][3]), planted)
    @test ws.mapstat[1] == sum(e -> length(e[2]) + length(e[3]), values(ws.maps))
end

@testset "leaf_map_cache_stats: the opt-in totals of a build sum the workspaces' hits, misses and flushes" begin
    wr = DB.gcq_tensor_rule(DB.edge_gcq_rule([-0.9]; tol = 1e-10)); gl = DB.gl_tensor_rule(12)
    P = pnr_panel(wr, gl, 0.25, 0.5)
    g, T = pnr_cache_targets(P)
    ws = DB._NearWS(); small = DB._NearWS(map_cache = 5000)
    DB._near_map_stats_reset!()
    pnr_cache_rows(P, g, T, Val(:sl), ws)                           # off: nothing summed
    @test all(c -> c[] == 0, DB.NEAR_MAP_STATS)
    DB.NEAR_MAP_STATS_ON[] = true
    try
        s0 = copy(ws.mapstat)
        pnr_cache_rows(P, g, T, Val(:sl), ws); pnr_cache_rows(P, g, T, Val(:dt), small)
        @test DB.NEAR_MAP_STATS.hits[] == ws.mapstat[2] - s0[2] + small.mapstat[2]
        @test DB.NEAR_MAP_STATS.misses[] == ws.mapstat[3] - s0[3] + small.mapstat[3]
        @test DB.NEAR_MAP_STATS.flushes[] == small.mapstat[4] > 0
    finally
        DB.NEAR_MAP_STATS_ON[] = false; DB._near_map_stats_reset!()
    end
end

@testset "leaf_map_cache_rule_identity: rules with the same segments never share a map" begin
    # the same segments, nodes per segment and panel, different weights (and so different maps): one store for both
    segs = pnr_dyadic(12)
    ra, rb = pnr_rule(segs; pw = -0.6), pnr_rule(segs; pw = -0.9)
    gl = DB.gl_tensor_rule(10)
    Pa, Pb = pnr_panel(ra, gl, 0.25, 0.5), pnr_panel(rb, gl, 0.25, 0.5)
    g, T = pnr_cache_targets(Pa)
    off = DB._NearWS(map_cache = 0); ws = DB._NearWS()
    for P in (Pa, Pb, Pa, Pb)
        @test pnr_cache_rows(P, g, T, Val(:sl), ws) == pnr_cache_rows(P, g, T, Val(:sl), off)
    end
end

@testset "leaf_map_cache_bounded: a store filled past its cap is emptied, its rows unchanged" begin
    wr = DB.gcq_tensor_rule(DB.edge_gcq_rule([-0.9]; tol = 1e-10)); gl = DB.gl_tensor_rule(12)
    P = pnr_panel(wr, gl, 0.25, 0.5)
    g, T = pnr_cache_targets(P; n = 48)
    R0 = pnr_cache_rows(P, g, T, Val(:sl), DB._NearWS(map_cache = 0))
    full = DB._NearWS()
    @test pnr_cache_rows(P, g, T, Val(:sl), full) == R0
    for cap in (5000, 10)                                    # (10 floats: smaller than any map, which is then not kept)
        ws = DB._NearWS(map_cache = cap)
        @test pnr_cache_rows(P, g, T, Val(:sl), ws) == R0
        @test ws.mapstat[1] <= cap && ws.mapstat[1] == sum(e -> length(e[2]) + length(e[3]), values(ws.maps); init = 0)
        @test cap == 10 ? isempty(ws.maps) : ws.mapstat[4] > 0      # emptied on reaching the cap
        @test full.mapstat[1] > cap
    end
end

@testset "leaf_map_cache_threads: one store per workspace, tasks on the threads" begin
    wr = DB.gcq_tensor_rule(DB.edge_gcq_rule([-0.9]; tol = 1e-10)); gl = DB.gl_tensor_rule(12)
    P = pnr_panel(wr, gl, 0.25, 0.5)
    g, T = pnr_cache_targets(P)
    R0 = pnr_cache_rows(P, g, T, Val(:dt), DB._NearWS(map_cache = 0))
    wss = [DB._NearWS() for _ in 1:8]
    @test allunique(objectid.(getfield.(wss, :maps)))
    Rs = Vector{Array{Float64, 3}}(undef, 32)
    @sync for c in 1:8
        Threads.@spawn for i in c:8:32
            Rs[i] = pnr_cache_rows(P, g, T, Val(:dt), wss[c])
        end
    end
    @test all(R -> R == R0, Rs)
end

# the leaf contraction's product (_fma_mul!, near_leaf.jl): explicit vector fmas, 8/4/2 rows a block, a scalar fma for
# one row; every entry must be the scalar fma chain over k in order from 0, bit for bit, whatever the shape, the
# block an entry falls in and the operands' offsets and strides
function pnr_fma_chain_mismatches(rng)
    bad = 0; n = 0
    for m in 1:19, nn in (1, 3, 8, 9, 17), kk in (1, 2, 5, 18, 33)
        la = m + 3; A = randn(rng, la * kk + 7); bk, bj = 1, kk + 2; B = randn(rng, bj * nn + kk + 5)
        lc = m + 1; C = fill(NaN, lc * nn + 9)
        DB._fma_mul!(C, 4, lc, A, 2, la, B, 3, bk, bj, m, nn, kk)
        for j in 1:nn, i in 1:m
            r = 0.0
            for k in 1:kk
                r = fma(A[2 + i + (k - 1) * la], B[3 + 1 + (k - 1) * bk + (j - 1) * bj], r)
            end
            n += 1; bad += C[4 + i + (j - 1) * lc] !== r
        end
    end
    return n, bad
end

@testset "_fma_mul!: every entry the scalar fma chain, bit for bit" begin
    n, bad = pnr_fma_chain_mismatches(MersenneTwister(1))
    @test n == 36_100 && bad == 0
end
