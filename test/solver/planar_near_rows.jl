using DielectricBIE
import DielectricBIE as DB
using LinearAlgebra, SparseArrays
using Random
using Test
include(joinpath(@__DIR__, "planar_test_helpers.jl"))       # ep_rule, ep_panel, pl_*, ep_ref_rows, sp_self_ref

# The planar builders on the one near traversal (src/solver/planar_near.jl): flat panels with callable bilinear maps
# (GCQ × GL both ways, GCQ × GCQ with unequal rules, skew and rotated), through the public entry points and through
# _self_rows! / _near_rows! on the builders' geometry (_pn_geom), against the independent references of
# planar_test_helpers.jl (fine-grid boxes; a graded Duffy fan over the node's whole cell); the retired keywords and the
# parameters that pass through; callable maps against the polyhedron's _BilinearMap; the blocks against
# _near_pair_rows bit for bit; on-surface and near-contact targets of planar_slp_potential against closed forms.

const SP_ROT = let ax = normalize([0.3, -0.81, 0.47]), K = [0 -ax[3] ax[2]; ax[3] 0 -ax[1]; -ax[2] ax[1] 0]
    I + sin(0.7310281) * K + (1 - cos(0.7310281)) * K^2
end
const SP_ANCHOR = (37.3, -51.9, 93.1)
const SP_SHAPES = (skew = ([1.0, 0.0, 0.0], [0.2, 0.9, 0.0], [0.3, -0.25, 0.0]), wide = ([3.0, 0.0, 0.0], [0.0, 1.0, 0.0], zeros(3)),
                   tall = ([1.0, 0.0, 0.0], [0.0, 3.0, 0.0], zeros(3)))

# fixture panels on the skew bilinear quadrilateral u A + v B + u v C (rotated, moved): GCQ × GL in both orientations,
# and a GCQ × GCQ corner with unequal rules (exponents, tolerances and fine-segment counts) in u and v
function sp_panels(; scale = 1.0, shape = SP_SHAPES.skew)
    _, r1 = ep_rule(-0.6, 1e-8); _, r2 = ep_rule(-0.268308, 1e-12); rgl = DB.gl_tensor_rule(10)
    A, B, C = (scale .* SP_ROT * x for x in shape)
    return (edge_u = ep_panel(SP_ANCHOR, A, B, C, r1, rgl), edge_v = ep_panel(SP_ANCHOR, B, A, C, rgl, r1),
            corner = ep_panel(SP_ANCHOR, A, B, C, r1, r2))
end

# owned nodes of P: those nearest the edge(s), interior and far ones, as (i_u, j_v)
function sp_nodes(P)
    nu, nv = length(P.ru.x), length(P.rv.x)
    pick(n) = unique([1, 2, n ÷ 2, n])
    return [(i, j) for i in pick(nu) for j in pick(nv)]
end

# the owned targets of P at the nodes `ij`, in their cells (the self rows)
function sp_owned(P, ij)
    u = [P.ru.x[i] for (i, _) in ij]; v = [P.rv.x[j] for (_, j) in ij]
    return DB._NearTargets(u, v, zeros(3, length(ij)), nothing, [DB._self_cell(P, u[t], v[t]) for t in eachindex(ij)],
                           fill(DB._NO_EXCL, length(ij)))
end

# the single-layer rows of P at the targets T (owned ones their self rows), targets × nodes in the node order
# (i_u - 1) n_v + j_v: _self_rows! on the builders' geometry
function sp_rows(P, T; kw...)
    nbu, nbv = size(P.ru.P, 2), size(P.rv.P, 2); nt = length(T.ur)
    R = DB._self_rows!(zeros(nbu, nt, nbv), DB._pn_geom(P), P.ru, P.rv, T, DB._NearWS(); kw...)
    return reshape(permutedims(R, (2, 3, 1)), nt, nbu * nbv)
end

# the public path's self rows of P alone at its nodes ij: planar_slp_corrections plus the node rule it subtracts
function sp_public(P, ij; q = PlanarProductNearQuad())
    one = DB.DielectricInterface{CurvedPanel, Float64}([P], [2.0], [1.0])
    X = reduce(hcat, [collect(y) for y in P.points]); nv = length(P.rv.x)
    idx = [(i - 1) * nv + j for (i, j) in ij]
    return Matrix(DB.planar_slp_corrections(one; q))[idx, :] .+ pl_slp_node_block(P, X)[idx, :]
end

# max over the targets of max_j |R_j - ref_j| / Σ_j |ref_j|, and the rounding floor 100 ε max_j ∫|kernel φ_j| / Σ_j |ref_j|
sp_card(R, ref) = maximum(maximum(abs.(R[t, :] .- ref[t][1])) / sum(abs, ref[t][1]) for t in axes(R, 1))
sp_floor(ref) = maximum(100eps() * maximum(r[2]) / sum(abs, r[1]) for r in ref)
# the largest relative difference of two row sets
sp_rel(X, R) = maximum(maximum(abs.(X[t, :] .- R[t, :])) / sum(abs, R[t, :]) for t in axes(R, 1))

@testset "PlanarProductNearQuad: the retired keywords, the parameters that pass through" begin
    for (k, v) in ((:duffy, false), (:endpoint_rule, :moment), (:self, :cell), (:split, :peel))
        err = try
            PlanarProductNearQuad(; (k => v,)...); nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("`$k` is retired", err.msg) && occursin("one rule", err.msg)
    end
    @test_throws ArgumentError PlanarProductNearQuad(eta = 2.0)
    # values the traversal cannot take: η_leaf < 0 or max_depth < 0 would admit a box holding its target
    for kw in ((η = 0.0,), (η = -1.0,), (η_leaf = -0.1,), (max_depth = -1,))
        @test_throws ArgumentError PlanarProductNearQuad(; kw...)
    end
    @test PlanarProductNearQuad(η_leaf = 0.0, max_depth = 0).max_depth == 0
    q = PlanarProductNearQuad()
    @test (q.η, q.η_leaf, q.max_depth, q.symmetry, q.verbose) == (1.5, 1.0, 80, true, false)
    q = PlanarProductNearQuad(η = 2, η_leaf = 3, max_depth = 30, symmetry = false, verbose = true)
    @test (q.η, q.η_leaf, q.max_depth, q.symmetry, q.verbose) == (2.0, 3.0, 30, false, true)
    # max_depth and η_leaf reach the traversal: the potential of a density of the span 1e-9 over the corner panel's
    # interior (its only panel) against the reference row: the defaults reach it, a cap of 4 halvings does not, nor
    # leaves admitted at one circumradius (η_leaf = 0: 3.9e-9; at 1.1 circumradii 16 points still reach 1e-13)
    P = sp_panels()[:corner]; g = pl_geom(P); n = normalize(collect(P.normals[1]))
    one = DB.DielectricInterface{CurvedPanel, Float64}([P], [2.0], [1.0])
    σ = randn(MersenneTwister(3), DB.num_points(P))
    ro, mo = ep_ref_rows(P, DB._NearTargets([0.43], [0.61], reshape(1e-9 .* n, 3, 1), nothing))
    x = collect(P.anchor) .+ collect(g.o .+ pl_step(g, 0.0, 0.0, 0.43, 0.61)) .+ 1e-9 .* n
    ref = dot(ro[1, :], σ); sc = dot(mo[1, :], abs.(σ))
    err(q) = abs(planar_slp_potential(one, σ, reshape(x, 3, 1); q)[1] - ref) / sc
    @test err(PlanarProductNearQuad()) < 1e-13
    @test err(PlanarProductNearQuad(max_depth = 4)) > 1e-6
    @test err(PlanarProductNearQuad(η_leaf = 0.0)) > 1e-11
    @info "parameters pass through" default = err(PlanarProductNearQuad()) cap4 = err(PlanarProductNearQuad(max_depth = 4)) eta_leaf_0 = err(PlanarProductNearQuad(η_leaf = 0.0))
end

@testset "self rows at own nodes: the public path against the independent reference" begin
    for (name, P) in pairs(sp_panels())
        ij = sp_nodes(P); T = sp_owned(P, ij)
        R = sp_rows(P, T)
        ref = [sp_self_ref(P, T.ur[t], T.vr[t], T.cell[t]...) for t in eachindex(T.ur)]
        @test sp_card(R, ref) < 1e-13 + sp_floor(ref)
        # the public path (in the panel's canonical frame) gives the same rows to rounding, and a cap of 20 halvings
        # does not touch them (the self row's walk never halves that deep)
        Rp = sp_public(P, ij)
        @test sp_rel(Rp, R) < 1e-13
        @test sp_card(Rp, ref) < 1e-13 + sp_floor(ref)
        @test sp_card(sp_public(P, ij; q = PlanarProductNearQuad(max_depth = 20)), ref) < 1e-13 + sp_floor(ref)
        @info "self rows, public path" panel = name nodes = length(ij) card = sp_card(Rp, ref) floor = sp_floor(ref)
    end
end

@testset "GCQ × GCQ: u/v exchange and asymmetric corners" begin
    # the corner with its rules exchanged and its map transposed is the same panel: rows equal after reordering the
    # nodes, owned (self) and off-surface
    _, r1 = ep_rule(-0.6, 1e-8); _, r2 = ep_rule(-0.268308, 1e-12)
    A, B, C = (SP_ROT * x for x in SP_SHAPES.skew)
    P = ep_panel(SP_ANCHOR, A, B, C, r1, r2); Q = ep_panel(SP_ANCHOR, B, A, C, r2, r1)
    nu, nv = length(r1.x), length(r2.x)
    perm = [(j - 1) * nu + i for i in 1:nu for j in 1:nv]
    ij = sp_nodes(P); TP = sp_owned(P, ij); TQ = sp_owned(Q, [(j, i) for (i, j) in ij])
    n = normalize(cross(A, B))
    off = DB._NearTargets([0.0, 0.0, 0.3], [0.0, 0.4, 0.0], hcat(1e-7 .* n, 1e-4 .* n, 0.05 .* n), nothing)
    offQ = DB._NearTargets(off.vr, off.ur, off.w, nothing)
    for (Tp, Tq) in ((TP, TQ), (off, offQ))
        Rp = sp_rows(P, Tp); Rq = sp_rows(Q, Tq)
        @test maximum(maximum(abs.(Rq[t, perm] .- Rp[t, :])) / sum(abs, Rp[t, :]) for t in axes(Rp, 1)) < 1e-13
    end
end

@testset "self and corner rows against the independent reference: cardinal rows and densities to rounding" begin
    # one rule, exact for every density of the span: cardinal rows, densities of the GCQ family (s^p, a mixed-sign
    # one) and random densities all to 1e-13 plus the floor 100 ε ∫|kernel φ| in the metric's own norm
    rgl = DB.gl_tensor_rule(10)
    A, B, C = (SP_ROT * x for x in SP_SHAPES.skew)
    cases = [(ep_rule(p, tol)[2], rgl, tol) for (p, tol) in ((-0.9, 1e-12), (-0.6, 1e-12), (-0.268308, 1e-12), (-0.04, 1e-12),
                                                              (-0.268308, 1e-4), (-0.268308, 1e-8))]
    append!(cases, [(ep_rule(pu, tu)[2], ep_rule(pv, tv)[2], max(tu, tv))
                    for (pu, tu, pv, tv) in ((-0.6, 1e-8, -0.268308, 1e-12), (-0.9, 1e-12, -0.04, 1e-4), (-0.04, 1e-12, -0.9, 1e-8))])
    worst = Dict{Symbol, Float64}()
    for (ru, rv, tol) in cases
        P = ep_panel(SP_ANCHOR, A, B, C, ru, rv); Q = ep_panel(SP_ANCHOR, B, A, C, rv, ru)        # Q: u and v exchanged
        ij = sp_nodes(P); T = sp_owned(P, ij); TQ = sp_owned(Q, [(j, i) for (i, j) in ij])
        nu, nv = length(ru.x), length(rv.x); perm = [(j - 1) * nu + i for i in 1:nu for j in 1:nv]
        # owned nodes (self rows) and, for corners, off-surface targets over the corner and its edges
        n = normalize(collect(P.normals[1])); m = length(T.ur)
        refs = Vector{Any}(undef, m)
        Threads.@threads for t in 1:m
            refs[t] = sp_self_ref(P, T.ur[t], T.vr[t], T.cell[t]...)
        end
        R = sp_rows(P, T)
        # the exchanged panel: the same self rows after reordering the nodes
        @test maximum(maximum(abs.(sp_rows(Q, TQ)[t, perm] .- R[t, :])) / sum(abs, R[t, :]) for t in 1:m) < 1e-13
        if DB.is_gcq(rv)
            To = DB._NearTargets([0.0, 0.0, 0.3, 0.0], [0.0, 0.0, 0.0, 0.6], hcat(1e-2 .* n, 1e-8 .* n, 1e-6 .* n, 1e-5 .* n),
                                 nothing)
            ro, mo = ep_ref_rows(P, To)
            append!(refs, [(ro[t, :], mo[t, :]) for t in 1:4])
            R = vcat(R, sp_rows(P, To))
        end
        S = [u for u in ru.x for v in rv.x]; V = [v for u in ru.x for v in rv.x]
        pu = DB.is_gcq(ru) ? ru.pw : 0.0; pv = DB.is_gcq(rv) ? rv.pw : 0.0
        dens = (an = S .^ pu .* V .^ pv, mixsign = S .^ pu .* V .^ pv .* (1 .- 2 .* V .* S) .+ 0.5 .* cos.(3 .* V .+ S),
                rnd = randn(MersenneTwister(7), length(S)))
        for t in eachindex(refs)
            ref, mag = refs[t]
            ec = maximum(abs.(R[t, :] .- ref)) / sum(abs, ref); bc = 1e-13 + 100eps() * maximum(mag) / sum(abs, ref)
            @test ec <= bc
            worst[:card] = max(get(worst, :card, 0.0), ec / bc)
            for (dn, σ) in pairs(dens)
                sc = dot(abs.(ref), abs.(σ)); ed = abs(dot(R[t, :] .- ref, σ)) / sc
                bd = 1e-13 + 100eps() * dot(mag, abs.(σ)) / sc
                @test ed <= bd
                worst[dn] = max(get(worst, dn, 0.0), ed / bd)
            end
        end
    end
    for (k, v) in sort(collect(worst))
        @info "self/corner rows: worst error / budget" metric = k ratio = v
    end
end

@testset "self rows: the reference converges; invariance; the depth cap is not binding" begin
    P = sp_panels()[:corner]
    T = sp_owned(P, [(1, 1), (1, length(P.rv.x))])                      # the nodes nearest the corner and an edge
    for t in eachindex(T.ur)
        (r1, m1), (r2, _) = sp_self_ref(P, T.ur[t], T.vr[t], T.cell[t]...),
                            sp_self_ref(P, T.ur[t], T.vr[t], T.cell[t]...; c = 10.0, M = 28, grade = 0.15)
        @test maximum(abs.(r2 .- r1)) <= 1e-14 * sum(abs, r2) + 100eps() * maximum(m1)
    end
    T = sp_owned(P, sp_nodes(P))
    R = sp_rows(P, T; max_depth = 80)
    # uniformly rescaled (the single layer scales as the size), and unrotated at the origin: the same rows
    for s in (1e-3, 1e3)
        Ps = sp_panels(; scale = s)[:corner]
        @test sp_rel(sp_rows(Ps, T; max_depth = 80) ./ s, R) < 1e-13
    end
    P0 = ep_panel((0.0, 0.0, 0.0), SP_SHAPES.skew..., P.ru, P.rv)
    @test sp_rel(sp_rows(P0, T; max_depth = 80), R) < 1e-13
    # max_depth = 80 is not reached by the own nodes (200 gives the same rows) ...
    @test sp_rows(P, T; max_depth = 200) == R
    # ... and the cap is no certificate: a target 1e-9 over the interior with max_depth = 4 is far off
    n = normalize(collect(P.normals[1]))
    To = DB._NearTargets([0.43], [0.61], reshape(1e-9 .* n, 3, 1), nothing)
    ro, mo = ep_ref_rows(P, To)
    @test maximum(abs.(sp_rows(P, To; max_depth = 4)[1, :] .- ro[1, :])) > 1e-6 * sum(abs, ro[1, :])
    @test maximum(abs.(sp_rows(P, To; max_depth = 80)[1, :] .- ro[1, :])) <= 1e-13 * sum(abs, ro[1, :]) + 100eps() * maximum(mo)
end

# two faces of the octahedron sharing an edge, nlev 1: GL × GL, GCQ × GL and GCQ × GCQ panels (polyhedron panels)
function sp_two_faces(; tol = 1e-8, n_quad = 5)
    V = [1.0 -1.0 0.0 0.0 0.0 0.0; 0.0 0.0 1.0 -1.0 0.0 0.0; 0.0 0.0 0.0 0.0 1.0 -1.0]
    F0, _ = orient_outward(V, reduce(hcat, [(i == 1 ? 1 : -1) * (j == 3 ? 1 : -1) * (k == 5 ? 1 : -1) > 0 ? [i, j, k] : [i, k, j]
                                            for i in (1, 2), j in (3, 4), k in (5, 6)]))
    patches, quads = polyhedron_patches(V, F0; eps_in = 2.0)
    nlev = 1; npq = length(polyhedron_quad_rects(nlev))
    itf, _, _ = polyhedron_mesh(CurvedGeometry(patches), quads; nlev, n_quad, tol, corner = :gcq)
    ta = 1; tb = findfirst(t -> t != ta && length(intersect(F0[:, t], F0[:, ta])) == 2, axes(F0, 2))
    sel = [K for t in (ta, tb) for k in 3(t - 1) + 1:3t for K in (k - 1) * npq + 1:k * npq]
    return DB.DielectricInterface{CurvedPanel, Float64}(itf.panels[sel], itf.eps_in[sel], itf.eps_out[sel])
end

# owner panel and local index of every node
function sp_owners(ps)
    offs = cumsum([0; DB.num_points.(ps)]); n = offs[end]
    owner = [searchsortedlast(offs, t - 1) for t in 1:n]
    return offs, owner, [t - offs[owner[t]] for t in 1:n]
end

@testset "corrections and planar_slp_nodes on polyhedron panels" begin
    sub = sp_two_faces(); ps = sub.panels
    @test Set(P.kind for P in ps) == Set([:gl, :edge, :corner])
    @test all(P -> P.lmap isa DB._BilinearMap, ps)
    for kernel in (:slp, :dt)
        C1 = DB._pn_corrections(PlanarProductNearQuad(), sub, kernel)
        @test DB._pn_corrections(PlanarProductNearQuad(), sub, kernel) == C1         # deterministic
        C0 = DB._pn_corrections(PlanarProductNearQuad(symmetry = false), sub, kernel)  # reuse on and off
        @test norm(C1 - C0, Inf) < 1e-12 * norm(C0, Inf)
    end
    # planar_slp_nodes = direct node sum (the coincident node left out) + C σ: at selected nodes, Σ over the panels of
    # the panel's row at the node (its own panel's self row) for those within η diameters, else the node rule
    offs, owner, loc = sp_owners(ps); n = offs[end]
    X = reduce(hcat, [collect(y) for P in ps for y in P.points]); gs = map(DB._pn_geom, ps)
    near(k, t) = any(y -> norm(X[:, t] .- collect(y)) <= 1.5 * gs[k].diam, ps[k].points)
    targets = [offs[k] + 1 for k in eachindex(ps) if ps[k].kind != :gl][1:4]          # nodes nearest an edge or corner
    for σ in (ones(n), randn(MersenneTwister(5), n))
        u = planar_slp_nodes(sub, σ)
        for t in targets
            terms = map(eachindex(ps)) do k
                σk = σ[offs[k] + 1:offs[k + 1]]
                near(k, t) || return sum(ps[k].weights[j] * σk[j] / (4π * norm(X[:, t] .- collect(ps[k].points[j]))) for j in eachindex(σk))
                return dot(sp_rows(ps[k], DB._pn_targets(ps, gs, k, [t], owner, loc, zeros(3, n), :slp))[1, :], σk)
            end
            @test abs(u[t] - sum(terms)) <= 1e-13 * sum(abs, terms)
        end
    end
    # and against the independent reference (σ = 1, in the GCQ family) at two of those nodes, the references in the
    # builders' panel geometry (the targets are placed in it)
    u = planar_slp_nodes(sub, ones(n))
    for t in targets[1:2]
        ref = 0.0; mag = 0.0
        for k in eachindex(ps)
            if !near(k, t)
                ref += sum(ps[k].weights[j] / (4π * norm(X[:, t] .- collect(ps[k].points[j]))) for j in eachindex(ps[k].points))
                continue
            end
            Tk = DB._pn_targets(ps, gs, k, [t], owner, loc, zeros(3, n), :slp)
            r, m = owner[t] == k ? sp_self_ref(ps[k], Tk.ur[1], Tk.vr[1], Tk.cell[1]...; g = gs[k]) : ep_ref_rows(ps[k], Tk; g = gs[k])
            ref += sum(r); mag += sum(m)
        end
        @test abs(u[t] - ref) <= 1e-13 * abs(ref) + 100eps() * mag
        @info "planar_slp_nodes vs reference, σ = 1" node = t err = abs(u[t] - ref) / abs(ref)
    end
end

@testset "the blocks are the rows of _near_pair_rows, bit for bit, with the node rule subtracted" begin
    sub = sp_two_faces(; tol = 1e-6, n_quad = 4); ps = sub.panels
    offs, owner, loc = sp_owners(ps)
    X0, N0 = DB._interface_targets_normals(sub); X = Matrix{Float64}(X0); Nrm = Matrix{Float64}(N0)
    gs = map(DB._pn_geom, ps); frames = DB._pn_frame.(ps); cols = DB.panel_column_ranges(sub)
    # the defaults, and a non-default η_leaf and max_depth, which must reach the traversal: the blocks differ from the
    # defaults' (as rows, not only bits) and equal the rows _near_pair_rows computes with them
    for kernel in (:slp, :dt), reuse in (true, false), (η_leaf, max_depth) in ((1.0, 80), (2.5, 3))
        C = DB._pn_corrections(PlanarProductNearQuad(; symmetry = reuse, η_leaf, max_depth), sub, kernel)
        η_leaf == 1.0 || @test norm(C - DB._pn_corrections(PlanarProductNearQuad(symmetry = reuse), sub, kernel), Inf) >
                               1e-8 * norm(C, Inf)
        tsl, inpl = DB._pn_lists(ps, X, Nrm, frames, [g.diam for g in gs], 1.5, kernel)
        Ts = DB._pn_pairs(ps, gs, tsl, inpl, owner, loc, Nrm, kernel)
        Rs, plan = DB._near_pair_rows(ps, gs, Ts, kernel == :dt ? :dt : :sl; reuse, η_leaf, max_depth)
        same = true
        for k in eachindex(ps)
            E = zeros(length(tsl[k]), DB.num_points(ps[k]))
            for (t, r) in enumerate(findall(.!inpl[k]))
                E[r, :] .= vec(permutedims(Rs[k][:, t, :]))
            end
            DB._pn_sub_node_rule!(E, ps[k].points, ps[k].weights, tsl[k], X, Nrm, kernel == :dt)
            same &= Matrix(C[tsl[k], cols[k]]) == E
        end
        @test same
        @test reuse ? plan.computed < plan.eligible : plan.computed == plan.eligible
        kernel == :dt && @test any(any, inpl)                                       # in-plane rows (exact zeros) present
    end
    # the node-rule pass (its targets gathered once, no branch per entry) against the scalar loop it replaced, bit for
    # bit, with coincident pairs (skipped) among the targets
    rng = MersenneTwister(11); Xr = randn(rng, 3, 400); Nr = randn(rng, 3, 400); ts = sort(randperm(rng, 400)[1:150])
    pts = [Tuple(Xr[:, t]) for t in ts[1:7]]; append!(pts, [Tuple(randn(rng, 3)) for _ in 1:9]); wts = rand(rng, 16)
    for dt in (false, true)
        B0 = randn(MersenneTwister(12), 150, 16); B1 = copy(B0)
        @inbounds for j in eachindex(pts)
            y = pts[j]; wj = wts[j]
            for (r, i) in enumerate(ts)
                d1, d2, d3 = Xr[1, i] - y[1], Xr[2, i] - y[2], Xr[3, i] - y[3]
                r2 = d1^2 + d2^2 + d3^2
                r2 == 0 && continue
                B0[r, j] -= dt ? wj * (Nr[1, i] * d1 + Nr[2, i] * d2 + Nr[3, i] * d3) / (4π * r2 * sqrt(r2)) : wj / (4π * sqrt(r2))
            end
        end
        DB._pn_sub_node_rule!(B1, pts, wts, ts, Xr, Nr, dt)
        @test reinterpret(UInt64, B1) == reinterpret(UInt64, B0)
    end
end

@testset "flat panels with callable maps: the polyhedron's panels as plain closures" begin
    # the same panels with their maps as anonymous closures: _pn_geom probes them for bilinearity and takes their
    # corners, and a node beside a shared side is placed through it (located geometrically for callable maps, by curve
    # id for _BilinearMap). Row by row (not by the largest entry, the node rule's), the Dᵀ row sums at every near node
    # agree with the _BilinearMap panels' (placed by projection, the closures' row sums beside the edge moved by up to
    # 1.35e-9 here; the closed-form check in test/shape/polyhedron_mesh.jl saw 4.1e-11 on its wrapped panels), and so do
    # the single-layer rows, entry by entry
    sub = sp_two_faces(); ps = sub.panels
    wrap(P) = CurvedPanel(P.anchor, (u, v) -> P.lmap(u, v), P.ru, P.rv; kind = P.kind, flip = P.flip, dmap = P.dmap)
    cw = DB.DielectricInterface{CurvedPanel, Float64}(wrap.(ps), sub.eps_in, sub.eps_out)
    @test all(P -> !(P.lmap isa DB._BilinearMap), cw.panels)
    @test all(P.points == Q.points && P.normals == Q.normals for (P, Q) in zip(ps, cw.panels))
    @test all(g -> g isa DB._AffineGeom, map(DB._pn_geom, cw.panels))
    for kernel in (:slp, :dt)
        C = DB._pn_corrections(PlanarProductNearQuad(), sub, kernel); Cw = DB._pn_corrections(PlanarProductNearQuad(), cw, kernel)
        @test C.colptr == Cw.colptr && C.rowval == Cw.rowval
    end
    sd = sp_two_faces(; tol = 1e-14, n_quad = 6)                # nodes down to ~1e-7 of a panel from the edge
    sdw = DB.DielectricInterface{CurvedPanel, Float64}(wrap.(sd.panels), sd.eps_in, sd.eps_out)
    C = near_corrections(PlanarProductNearQuad(), sd); Cw = near_corrections(PlanarProductNearQuad(), sdw)
    X, N = DB._interface_targets_normals(sd); X = Matrix{Float64}(X); N = Matrix{Float64}(N)
    offs = cumsum([0; DB.num_points.(sd.panels)]); worst = 0.0
    for k in eachindex(sd.panels)
        cols = offs[k] + 1:offs[k + 1]; ts = C.rowval[nzrange(C, first(cols))]
        nr = DB.dt_node_rule_block(sd, k, X[:, ts], N[:, ts])
        sb = vec(sum(Matrix(C[ts, cols]) .+ nr; dims = 2)); sw = vec(sum(Matrix(Cw[ts, cols]) .+ nr; dims = 2))
        worst = max(worst, maximum(abs.(sw .- sb) ./ max.(1.0, abs.(sb))))
    end
    @test worst < 1e-12
    @info "callable maps vs _BilinearMap: Dᵀ row sums, worst relative difference" worst
    S = planar_slp_corrections(sd); Sw = planar_slp_corrections(sdw)
    @test S.colptr == Sw.colptr && S.rowval == Sw.rowval
    wsl = 0.0
    for k in eachindex(sd.panels)
        cols = offs[k] + 1:offs[k + 1]; ts = S.rowval[nzrange(S, first(cols))]
        nr = pl_slp_node_block(sd.panels[k], X[:, ts])
        rb = Matrix(S[ts, cols]) .+ nr; rw = Matrix(Sw[ts, cols]) .+ nr
        wsl = max(wsl, maximum(maximum(abs.(rw[r, :] .- rb[r, :])) / sum(abs, rb[r, :]) for r in axes(rb, 1)))
    end
    @test wsl < 1e-12
    @info "callable maps vs _BilinearMap: single-layer rows, worst max_j |Δ_j| / Σ_j |row_j|" wsl
    # a curved map is refused, and so is a panel that is not a CurvedPanel
    P = ps[1]
    bent = CurvedPanel(P.anchor, (u, v) -> P.lmap(u, v) .+ (0.0, 0.0, 0.01 * u^2), P.ru, P.rv; kind = P.kind)
    @test_throws "not bilinear" DB._pn_geom(bent)
    @test_throws ArgumentError planar_slp_corrections(DB.DielectricInterface{CurvedPanel, Float64}([bent], [2.0], [1.0]))
    box = single_dielectric_box3d_gcq(1.0, 1.0, 1.0, 2.0, 1.0; nlev = 0, n_quad = 4)
    @test_throws ArgumentError near_corrections(PlanarProductNearQuad(), box)
end

# ∫_c dA / (4π |x - y|) over the flat convex polygon c (corners in order, BigFloat) at any point x (BigFloat): the
# edges' h ln((ℓ⁺ + R⁺) / (ℓ⁻ + R⁻)) less |d| Ω, with h the signed distance of x's projection from the edge's line
# (positive inside), ℓ∓ the edge's ends along it from the projection's foot, R∓ their distances from x, d the height
# of x over the plane and Ω the polygon's solid angle from x (Van Oosterom-Strackee over a fan). ℓ + R for ℓ < 0 as
# (h² + d²) / (R - ℓ), without the cancellation (a target at a corner, h and d at the rounding of the corners' plane)
function sp_polygon_sl(c, x)
    n = cross(c[2] - c[1], c[3] - c[1]); n = n / norm(n)
    d = dot(n, x - c[1]); xp = x - d * n
    lr(l, h) = (R = sqrt(l^2 + h^2 + d^2); l >= 0 ? l + R : (h^2 + d^2) / (R - l))
    s = zero(BigFloat)
    for k in eachindex(c)
        a, b = c[k], c[mod1(k + 1, length(c))]
        t = (b - a) / norm(b - a); h = dot(cross(t, n), a - xp)
        h == 0 && continue
        s += h * log(lr(dot(t, b - xp), h) / lr(dot(t, a - xp), h))
    end
    Ω = zero(BigFloat)
    for k in 2:length(c) - 1
        r1, r2, r3 = c[1] - x, c[k] - x, c[k + 1] - x
        R1, R2, R3 = norm(r1), norm(r2), norm(r3)
        Ω += 2 * atan(dot(r1, cross(r2, r3)), R1 * R2 * R3 + dot(r1, r2) * R3 + dot(r1, r3) * R2 + dot(r2, r3) * R1)
    end
    return (s - abs(d) * abs(Ω)) / (4 * big(π))
end

# a flat square of side L split into 2 × 2 GL × GL panels (callable maps): corner o, sides along the unit vectors e1, e2
function sp_square(o, e1, e2; L = 1.0, nq = 6)
    r = DB.gl_tensor_rule(nq); h = L / 2
    A = Tuple(h .* e1); B = Tuple(h .* e2)
    return [CurvedPanel(Tuple(o .+ (i * h) .* e1 .+ (j * h) .* e2), (u, v) -> u .* A .+ v .* B, r, r;
                        kind = :gl, dmap = (u, v) -> (A, B)) for i in 0:1 for j in 0:1]
end

@testset "planar_slp_potential: on-surface and near-contact targets that are not nodes" begin
    setprecision(BigFloat, 256) do
        # the closed form against a 64² Gauss rule at a point 0.3 off a unit square, and at an in-plane point outside
        sq = [big.(v) for v in ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0])]
        z, wz = DB.gausslegendre(64)
        num(x) = sum(wz[i] * wz[j] / 4 / (4π * norm(x .- [(1 + z[i]) / 2, (1 + z[j]) / 2, 0.0])) for i in 1:64, j in 1:64)
        for x in ([0.3, 0.6, 0.3], [0.2, -0.4, 0.0], [1.7, 0.5, -0.9])
            @test abs(Float64(sp_polygon_sl(sq, big.(x))) - num(x)) < 1e-14
        end
        # Configurations, σ = 1 (exact in the GL × GL span): a flat square of 2 × 2 panels in z = 0 (exact contact: the
        # targets on its plane are exactly on it), the same square rotated and moved (on the surface to rounding), and
        # an open book of two such squares at a right angle sharing an edge (non-coplanar panels). Targets on the
        # surface: on a side two panels share, at the corner four share, inside a panel off its nodes, on a node, on
        # the outer boundary; on the book's shared edge and at its corner of four panels; and two-sided near contact:
        # each ± δ along the normal (δ = 1e-14 … 1e-4) and, beside the shared side, across it in the plane.
        e1, e2, e3 = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]
        Q = SP_ROT; o = collect(SP_ANCHOR)
        configs = [(:square, sp_square(zeros(3), e1, e2), [[zeros(3), e1, e1 .+ e2, e2]]),
                   (:square_rotated, sp_square(o, Q * e1, Q * e2), [[o, o .+ Q * e1, o .+ Q * (e1 .+ e2), o .+ Q * e2]]),
                   (:book, vcat(sp_square(zeros(3), e1, e2), sp_square(zeros(3), e2, e3)),
                    [[zeros(3), e1, e1 .+ e2, e2], [zeros(3), e2, e2 .+ e3, e3]])]
        worst = Dict{Symbol, Float64}()
        for (name, panels, polys) in configs
            itf = DB.DielectricInterface{CurvedPanel, Float64}(panels, fill(2.0, length(panels)), fill(1.0, length(panels)))
            loc(p) = name == :square_rotated ? o .+ Q * p : p                       # a point of the unrotated square
            nrm = name == :square_rotated ? Q * e3 : e3
            pts = [[0.5, 0.3, 0.0], [0.5, 0.5, 0.0], [0.21, 0.13, 0.0], [0.0, 0.4, 0.0], [1.0, 1.0, 0.0]]
            on = [loc(p) for p in pts]
            push!(on, collect(panels[2].points[8]))                                  # a node
            name == :book && append!(on, [[0.0, 0.37, 0.0], [0.0, 0.5, 0.0], [0.0, 0.37, 0.21]])
            near = Vector{Float64}[]
            for δ in (1e-14, 1e-9, 1e-4), s in (1, -1)
                append!(near, [x .+ (s * δ) .* nrm for x in on[1:3]])
                push!(near, loc([0.5 + s * δ, 0.3, 0.0]))                           # across the shared side
                name == :book && push!(near, [s * δ, 0.37, s * δ])                       # in and out of the dihedral
            end
            Tg = reduce(hcat, vcat(on, near))
            u = planar_slp_potential(itf, ones(DB.num_points(itf)), Tg)
            ref = [Float64(sum(sp_polygon_sl([big.(v) for v in p], big.(Tg[:, t])) for p in polys)) for t in axes(Tg, 2)]
            e = abs.(u .- ref) ./ abs.(ref)
            @test all(isfinite, u) && all(isfinite, ref)
            @test maximum(e) < 1e-13
            worst[name] = maximum(e)
        end
        @info "planar_slp_potential at contact, σ = 1: worst relative error" worst
        # a polyhedron (octahedron, ε = 2, GCQ edges and corners; σ = 1 in the GCQ family to the rules' tol): targets on
        # an edge (GCQ panels' weighted edge segments), at a vertex, inside a face, and ± δ off a face beside the edge
        V = [1.0 -1.0 0.0 0.0 0.0 0.0; 0.0 0.0 1.0 -1.0 0.0 0.0; 0.0 0.0 0.0 0.0 1.0 -1.0]
        F0, _ = orient_outward(V, reduce(hcat, [(i == 1 ? 1 : -1) * (j == 3 ? 1 : -1) * (k == 5 ? 1 : -1) > 0 ? [i, j, k] : [i, k, j]
                                                for i in (1, 2), j in (3, 4), k in (5, 6)]))
        patches, quads = polyhedron_patches(V, F0; eps_in = 2.0)
        itf, _, _ = polyhedron_mesh(CurvedGeometry(patches), quads; nlev = 1, n_quad = 6, tol = 1e-12, corner = :gcq)
        a, b, c = V[:, F0[1, 1]], V[:, F0[2, 1]], V[:, F0[3, 1]]
        nf = normalize(cross(b .- a, c .- a))
        mid = (a .+ b) ./ 2; inner = (a .+ b .+ c) ./ 3 .+ 0.1 .* (a .- c)
        Tg = reduce(hcat, vcat([mid, a, inner, mid .+ 0.013 .* (c .- mid)],
                               [mid .+ 0.013 .* (c .- mid) .+ (s * δ) .* nf for δ in (1e-12, 1e-6) for s in (1, -1)]))
        u = planar_slp_potential(itf, ones(DB.num_points(itf)), Tg)
        ref = [Float64(sum(sp_polygon_sl([big.(V[:, F0[i, f]]) for i in 1:3], big.(Tg[:, t])) for f in axes(F0, 2)))
               for t in axes(Tg, 2)]
        e = abs.(u .- ref) ./ abs.(ref)
        @test all(isfinite, u) && all(isfinite, ref)
        @test maximum(e) < 1e-12
        @info "planar_slp_potential on an octahedron, σ = 1" errors = e
    end
end

@testset "a rule's fine segments must tile [0, 1]" begin
    # The traversal integrates a rule's segments as given (rules without clusters are its roots one by one), so a
    # planar panel's rules are checked at the entry points: consecutive ends equal, 0 and 1 at the ends, exactly.
    # Without it a unit square with the segments [0, 0.4] and [0.6, 1] in both directions gave a single layer of
    # 0.04648 where the square's is 0.07390 (Codex, Phase 2 review).
    sq(ru, rv) = DB.DielectricInterface{CurvedPanel, Float64}([ep_panel((0.0, 0.0, 0.0), [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                                                                        zeros(3), ru, rv)], [2.0], [1.0])
    gl = DB.gl_tensor_rule(6)
    # (the ends joining is not enough: a grid that doubles back, [0, 0.75], [0.75, 0.25], [0.25, 1], joins at every end,
    # and a zero-width segment covers nothing; each segment must run forward, a < b)
    bad = (gap = [(0.0, 0.4), (0.6, 1.0)], overlap = [(0.0, 0.6), (0.4, 1.0)], ulp = [(0.0, 0.4), (nextfloat(0.4), 1.0)],
           short = [(0.0, 0.5), (0.5, 0.9)], late = [(0.1, 0.5), (0.5, 1.0)], one = [(0.2, 0.8)],
           back = [(0.0, 0.75), (0.75, 0.25), (0.25, 1.0)], zero = [(0.0, 0.5), (0.5, 0.5), (0.5, 1.0)])
    T = reshape([0.5, 0.5, 0.3], 3, 1)
    for (name, segs) in pairs(bad), (ru, rv) in ((pl_rule(segs), gl), (gl, pl_rule(segs)))
        itf = sq(ru, rv); σ = ones(DB.num_points(itf))
        @test_throws "must tile [0, 1]" planar_slp_corrections(itf)
        @test_throws ArgumentError near_corrections(PlanarProductNearQuad(), itf)
        @test_throws ArgumentError planar_slp_nodes(itf, σ)
        @test_throws ArgumentError planar_slp_potential(itf, σ, T)
    end
    # a contiguous non-dyadic grid is accepted, and integrates the whole square: σ = 1 against the closed form, off the
    # square and on it (at a node and off the nodes)
    nd = pl_rule([(0.0, 0.3), (0.3, 0.71), (0.71, 1.0)])
    itf = sq(nd, nd); σ = ones(DB.num_points(itf)); P = itf.panels[1]
    corners = [big.(v) for v in ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0])]
    Tg = hcat([0.5, 0.5, 0.3], [0.37, 0.61, 0.0], [0.71, 0.2, 1e-9], collect(P.points[5]))
    u = planar_slp_potential(itf, σ, Tg)
    ref = setprecision(BigFloat, 256) do
        [Float64(sp_polygon_sl(corners, big.(Tg[:, t]))) for t in axes(Tg, 2)]
    end
    @test maximum(abs.(u .- ref) ./ ref) < 1e-13
    un = planar_slp_nodes(itf, σ)
    refn = setprecision(BigFloat, 256) do
        [Float64(sp_polygon_sl(corners, big.(collect(y)))) for y in P.points]
    end
    @test maximum(abs.(un .- refn) ./ refn) < 1e-13
    @info "contiguous non-dyadic grid, σ = 1" potential = maximum(abs.(u .- ref) ./ ref) nodes = maximum(abs.(un .- refn) ./ refn)
end
