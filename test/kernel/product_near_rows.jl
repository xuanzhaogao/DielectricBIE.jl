# The leaf contraction of the near traversal (src/kernel/product_near.jl): the one weighted moment builder
# (_moment_map!) of clusters and multi-segment intervals, the leaf maps of parts of one segment, and the rows of
# _near_rows! (the walk with _near_leaf!), against references independent of that code: the test-only rows of
# near_reference.jl (their convergence is near_reference_converged, in product_near_walk.jl), the BigFloat closed forms
# of the rectangle, and Gauss-Legendre of 64 points per segment piece. Metrics and floors as in the plan's Global
# Constraints: cardinal max_j |Δ_j| / Σ_j |row_j| and densities |Δ·σ| / (|row| |σ|), each with the floor 16 eps × A
# (A_j = ∫ |K φ_j|) in the same norm.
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

@testset "gauss_jacobi_accurate: the near tables' Gauss-Jacobi rules integrate (1 + x)^pw x^m to rounding" begin
    for pw in (-0.99, -0.9, -0.6, -0.27, 0.3), n in (12, 28, 32, 64)
        x, w = DB._gauss_jacobi(n, pw)
        # ∫_{-1}^{1} (1 + x)^pw ((1 + x)/2)^m dx = 2^(pw + 1) / (pw + m + 1)
        @test maximum(m -> abs(sum(w .* ((1 .+ x) ./ 2) .^ m) * (pw + m + 1) / 2^(pw + 1) - 1), 0:8) <= 8 * eps()
        xr, wr = _near_ref_gj(n, pw)                                       # the reference's own refinement
        @test maximum(abs.(x .- xr) ./ (1 .+ xr)) <= 4 * eps() && maximum(abs.(w .- wr) ./ wr) <= 1e-14
    end
end

# A[j, q] = ∫ |φ_j| |ℓ_q| s^pw over the cluster [0, s_k] (|P| and the segments' |Lagrange basis|; ℓ_q the Lagrange
# polynomials of its 18 points): the scale of the moments' rounding, by 64 points per segment
function pnr_absmom(r, k, qz, qbw)
    nz = length(r.z0); A = zeros(size(r.P, 2), length(qz)); sk = r.segs[k][2]
    for kk in 1:k
        sa, sb = r.segs[kk]
        wtd = sa == 0 && r.pw != 0
        t, w = wtd ? _near_ref_gq(64, r.pw) : DB.gausslegendre(64)
        s = sa .+ (sb - sa) .* (1 .+ t) ./ 2
        w = wtd ? ((sb - sa) / 2)^(r.pw + 1) .* w : (sb - sa) / 2 .* w .* (r.pw == 0 ? 1.0 : s .^ r.pw)
        Li = DB._tensor_lagrange_mat(r.z0, r.bw, 2 .* (s .- sa) ./ (sb - sa) .- 1)
        Lq = DB._tensor_lagrange_mat(qz, qbw, 2 .* s ./ sk .- 1)
        A .+= abs.(r.P[(kk - 1) * nz .+ (1:nz), :])' * (abs.(Li) * (w .* abs.(Lq')))
    end
    return A
end

@testset "moment_map_matches_tables: the moment builder reproduces the clusters' cached tables" begin
    # Both compute the moments exactly but for rounding, which a rule's rounded nodes put at up to ~1e-14 of the
    # largest moment (the Lagrange polynomials' derivatives amplify them: the builder at 32 and at 64 points differs by
    # as much as it differs from the tables' 64): the floor 16 eps × max A / max|clu| (A = ∫ |φ_j| |ℓ_q|)
    ws = DB._NearWS()
    rules = [DB.gcq_tensor_rule(edge_gcq_rule(10.0, 1.0; tol = 1e-8)),
             DB.gcq_tensor_rule(DB.edge_gcq_rule([-0.6]; tol = 1e-10)),
             DB.gcq_tensor_rule(DB.edge_gcq_rule([-0.9]; tol = 1e-10)),
             DB.gcq_tensor_rule(edge_gcq_rule(11.9, 1.0; tol = 1e-12)),
             DB.gcq_tensor_rule(DB.edge_gcq_rule([-0.5]; tol = 1e-8, ninterp = 20)),   # nz = 20
             pnr_rule(pnr_dyadic(12); nz = 8)]                                        # unweighted
    for r in rules
        tb = DB._tensor_near_tables(r)
        nb = size(r.P, 2)
        for k in eachindex(r.segs)
            G = zeros(nb, DB.TENSOR_NEAR_Q)
            pts, G2 = DB._moment_map!(G, r, tb, 0.0, 0.0, r.segs[k][2], ws.u)
            @test G2 === G && pts == tb.cx[k]
            m = maximum(abs, tb.clu[k])
            e = maximum(abs, G .- tb.clu[k]) / m
            @test e <= 1e-15 + 16 * eps() * maximum(pnr_absmom(r, k, tb.qz, tb.qbw)) / m
        end
    end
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
                # the density |s - s_j| (its kink at the segment end), smooth in v
                σ = abs.(ru.x .- sj) * ones(nbv)'
                @test abs(sum((Rm .- I) .* σ)) / sum(A .* σ) <= 1e-13
            end
        end
    end
end

@testset "near_rows_vs_reference: rows against _near_row_ref, 1e-12 … 2 panel sizes from the panel" begin
    run_full = get(ENV, "BI_RUN_FULL_TESTS", "0") == "1"
    rng = MersenneTwister(1404)
    # Gauss-Legendre directions of 8 nodes: a part of one segment is 12 Gauss points against the segment's degree-7
    # basis. With 12 nodes (a whole segment by its 12 own nodes, degree 11) a leaf at the admission boundary errs by up
    # to ~1e-11 (the plan's limitation L2, inherited: the planar walk's leaves are the same), pinned below
    gl = DB.gl_tensor_rule(8)
    wr = DB.gcq_tensor_rule(DB.edge_gcq_rule([-0.9]; tol = 1e-10))
    er = DB.gcq_tensor_rule(edge_gcq_rule(11.9, 1.0; tol = 1e-12))
    tju, tjv = pnr_tj_rules()
    Q = Matrix(qr([0.3 -1.1 0.7; 2.0 0.1 -0.4; 0.9 1.3 -2.2]).Q)        # a rotated frame
    eu, ev = Tuple(Q[:, 1]), Tuple(Q[:, 2])
    panels = [("GL×GL", pnr_panel(gl, gl, 0.5, 0.25; eu, ev)),
              ("GCQ×GL", pnr_panel(wr, gl, 0.25, 0.5)),
              ("GL×GCQ", pnr_panel(gl, er, 0.5, 0.25; eu, ev, o = (0.02, -0.01, 0.03))),
              ("GCQ×GCQ (triple junction, unequal)", pnr_panel(tju, tjv, 0.3, 0.2; eu, ev))]
    nper = run_full ? 200 : 50
    for (name, P) in panels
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
        for (t, xl) in enumerate(xls)
            for (R, k) in ((Rs, pnr_sl), (Rd, pnr_dt(collect(nrms[t]))))
                ref = _near_row_ref(k, P, xl); A = _near_row_abs_ref(k, P, xl)
                Δ = pnr_row(R, t) .- ref
                card = maximum(abs, Δ) / sum(abs, ref); fl = 16 * eps() * maximum(A) / sum(abs, ref)
                @test card <= 1e-13 + fl
                for _ in 1:3
                    σ = randn(rng, length(ref))
                    den = norm(ref) * norm(σ)
                    e = abs(dot(Δ, σ)) / den; fd = 16 * eps() * dot(A, abs.(σ)) / den
                    @test e <= 1e-13 + fd
                end
            end
        end
    end
    # L2: a GCQ × GL(12) panel and a target 1.5 diameters below its corner, admitted at the root: in v the whole segment
    # by its 12 nodes, its degree-11 basis times the kernel integrated by 12 Gauss points (6.6e-13; at η_leaf = 1.5, 2e-17)
    P = pnr_panel(wr, DB.gl_tensor_rule(12), 0.25, 0.5)
    xl = (0.0, 2.534354368739365e-14, -0.8514134707645945); nt = normalize([0.3, -0.5, 0.8])
    ref = _near_row_ref(pnr_dt(nt), P, xl); A = _near_row_abs_ref(pnr_dt(nt), P, xl)
    Δ = pnr_row(pnr_rows(P, [xl], Val(:dt); nrm = [Tuple(nt)]), 1) .- ref
    @test_broken maximum(abs, Δ) / sum(abs, ref) <= 1e-13 + 16 * eps() * maximum(A) / sum(abs, ref)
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
