# Guarded reuse of near rows (src/solver/product_near.jl): a (panel, target) pair takes the row of an earlier pair only
# when a tier's own test says so. The exact tier: the canonical inputs (the panel and target moved by a signed
# permutation of the axes and a translation, which is exact; every row is evaluated there) bitwise equal, at any
# distance, own-node rows included. The gated tier (rotations): the inputs in the panel's own frame within
# δ = 1.5e-15 diam, the diameters within 4 eps, no own-node row, the target ≥ 1e-2 diam from the panel on both sides.
# The reviews' counterexamples [R2-2, R3-2] are not shared; shared rows against rows computed directly, in
# max_j |Δrow_j| / A_j with A_j = ∫ |K φ_j| from the reference (near_reference.jl) [R5-1]; reuse = false computes no
# key and every row.
using DielectricBIE
import DielectricBIE as DB
using LinearAlgebra, Printf
using Test

include(joinpath(@__DIR__, "..", "kernel", "near_reference.jl"))

# the kernels in the sign of _near_rows!: Dᵀ n·(x - y) / (4π |x - y|³), the single layer 1 / (4π |x - y|)
pnu_dt(n) = d -> (n[1] * d[1] + n[2] * d[2] + n[3] * d[3]) / (4π * norm(d)^3)
pnu_sl(d) = 1 / (4π * norm(d))
# the row of target t of R (nbu × nt × nbv), in the node order (i_u - 1) n_v + j_v
pnu_row(R, t) = vec(permutedims(R[:, t, :]))
# a TensorPanel [0, Lu] × [0, Lv] of the plane z = 0, its anchor and origin at 0 (its anchor frame is the global one)
pnu_rect(Lu, Lv, ru, rv) = TensorPanel((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                                       (0.0, 1.0, 0.0), Lu, Lv, ru, rv, :edge, 1)
# the targets of panel P at points of its anchor frame (_near_point), with the normals nrm (Dᵀ) or none
function pnu_targets(P, xls; nrm = nothing)
    g = DB._near_geom(P); nt = length(xls)
    ur = zeros(nt); vr = zeros(nt); W = zeros(3, nt)
    for (t, xl) in enumerate(xls)
        ur[t], vr[t], w = DB._near_point(P, g, xl)
        W[:, t] .= w
    end
    return DB._NearTargets(ur, vr, W, nrm === nothing ? nothing : reduce(hcat, collect.(nrm)))
end
pnu_tiers(plan) = (exact = count(==(1), reduce(vcat, plan.tier)), gated = count(==(2), reduce(vcat, plan.tier)))

# the cube with square faces, one bilinear quadrilateral per face corner (study 73)
function pnu_cube()
    quads = DB.BilinearQuad[]; patches = SurfacePatch[]
    for d in 1:3, s in (-1, 1)
        p, q = mod1(d + 1, 3), mod1(d + 2, 3)
        pt(a, b) = (x = zeros(3); x[d] = s / 2; x[p] = a / 2; x[q] = b / 2; x)
        f = [pt(-1, -1), pt(1, -1), pt(1, 1), pt(-1, 1)]                   # counterclockwise about e_d
        f = reduce(hcat, s > 0 ? f : reverse(f))
        g = vec(sum(f, dims = 2)) ./ 4
        for a in 1:4
            c = f[:, a]; A = (f[:, mod1(a + 1, 4)] .- c) ./ 2; B = (f[:, mod1(a - 1, 4)] .- c) ./ 2
            qq = DB.BilinearQuad(Tuple(c), Tuple(A), Tuple(B), Tuple(g .- c .- A .- B))
            push!(quads, qq); push!(patches, SurfacePatch(qq; eps_in = Inf, eps_out = 1.0))
        end
    end
    return CurvedGeometry(patches), quads
end
# the regular octahedron (its symmetries: the signed permutations) and the small stellated dodecahedron (60 triangles,
# study 79's body: the icosahedral group, of which only the 12 even signed permutations reach its vertices exactly)
function pnu_octahedron()
    V = [1.0 -1.0 0.0 0.0 0.0 0.0; 0.0 0.0 1.0 -1.0 0.0 0.0; 0.0 0.0 0.0 0.0 1.0 -1.0]
    F0 = reduce(hcat, [(i == 1 ? 1 : -1) * (j == 3 ? 1 : -1) * (k == 5 ? 1 : -1) > 0 ? [i, j, k] : [i, k, j]
                       for i in (1, 2), j in (3, 4), k in (5, 6)])
    F, _ = orient_outward(V, F0)
    patches, quads = polyhedron_patches(V, F; eps_in = Inf)
    return CurvedGeometry(patches), quads
end
function pnu_stellated()
    φ = (1 + sqrt(5)) / 2; a = φ - 1; b = φ; c = φ + 1
    V = Matrix([-1 -1 -1; -1 -1 1; -1 1 -1; -1 1 1; 1 -1 -1; 1 -1 1; 1 1 -1; 1 1 1; 0 -a -b; -a -b 0; -b 0 -a; 0 -a b;
                -a b 0; b 0 -a; 0 a -b; a -b 0; -b 0 a; 0 a b; a b 0; b 0 a; -c -b 0; -b 0 -c; 0 -c -b; -b 0 c; 0 -c b;
                -c b 0; 0 c -b; 0 c b; c -b 0; b 0 -c; b 0 c; c b 0]')
    F = Matrix([17 11 21; 11 1 21; 1 10 21; 10 2 21; 2 17 21; 15 9 22; 9 1 22; 1 11 22; 11 3 22; 3 15 22; 16 10 23;
                10 1 23; 1 9 23; 9 5 23; 5 16 23; 4 17 24; 17 2 24; 2 12 24; 12 18 24; 18 4 24; 6 12 25; 12 2 25; 2 10 25;
                10 16 25; 16 6 25; 4 13 26; 13 3 26; 3 11 26; 11 17 26; 17 4 26; 7 15 27; 15 3 27; 3 13 27; 13 19 27;
                19 7 27; 19 13 28; 13 4 28; 4 18 28; 18 8 28; 8 19 28; 6 16 29; 16 5 29; 5 14 29; 14 20 29; 20 6 29;
                7 14 30; 14 5 30; 5 9 30; 9 15 30; 15 7 30; 18 12 31; 12 6 31; 6 20 31; 20 8 31; 8 18 31; 20 14 32;
                14 7 32; 7 19 32; 19 8 32; 8 20 32]')
    F, _ = orient_outward(V, F)
    patches, quads = polyhedron_patches(V, F; eps_in = Inf)
    return CurvedGeometry(patches), quads
end

# The near pairs of a polyhedron mesh's panels, as the planar builder forms them: the nodes within η diameters of one of
# the panel's nodes; for Dᵀ those off the panel's plane (in it, with a parallel normal, the row is analytically zero),
# for the single layer also all the panel's own nodes, as owned targets in their cells (_self_cell). With `locs`, only
# the nodes of those local indices of the other panels are targets (congruent panels keep congruent target sets).
# Other panels' nodes by _near_target, in interface order. Returns (geometries, targets per panel, their nodes).
function pnu_pairs(itf, kernel::Symbol; η = 1.5, locs = nothing)
    ps = itf.panels
    offs = cumsum([0; [DB.num_points(P) for P in ps]])
    owner = zeros(Int, offs[end]); loc = zeros(Int, offs[end])
    for (k, P) in enumerate(ps), i in 1:DB.num_points(P)
        owner[offs[k] + i] = k; loc[offs[k] + i] = i
    end
    X = reduce(hcat, [collect(y) for P in ps for y in P.points])
    Nrm = reduce(hcat, [collect(n) for P in ps for n in P.normals])
    gs = DB._near_geom.(ps)
    cand = locs === nothing ? collect(axes(X, 2)) :
           [offs[k] + i for k in eachindex(ps) for i in locs if i <= DB.num_points(ps[k])]
    Ts = Vector{DB._NearTargets}(undef, length(ps)); tl = Vector{Vector{Int}}(undef, length(ps))
    for (k, P) in enumerate(ps)
        g = gs[k]; nP = collect(P.normals[1]); y0 = collect(P.points[1])
        ts = filter(cand) do t
            owner[t] == k && return false
            inplane = abs(dot(nP, X[:, t] .- y0)) <= 1e-13 * g.diam && norm(cross(nP, Nrm[:, t])) <= 1e-12
            kernel == :dt && inplane && return false
            any(y -> norm(X[:, t] .- collect(y)) <= η * g.diam, P.points)
        end
        kernel == :sl && (ts = sort(vcat(ts, offs[k] + 1:offs[k + 1])))
        nt = length(ts)
        ur = zeros(nt); vr = zeros(nt); W = zeros(3, nt); cell = fill((0, 0), nt)
        for (r, t) in enumerate(ts)
            Pt = ps[owner[t]]; nvt = length(Pt.rv.x); i = loc[t]
            ut, vt = Pt.ru.x[(i - 1) ÷ nvt + 1], Pt.rv.x[(i - 1) % nvt + 1]
            if owner[t] == k
                ur[r], vr[r] = ut, vt
                cell[r] = DB._self_cell(P, ut, vt)
            else
                at = Pt.anchor .- P.anchor
                ur[r], vr[r], w = DB._near_target(P, g, Pt, gs[owner[t]], at, ut, vt, at .+ Pt.lpoints[i])
                W[:, r] .= w
            end
        end
        Ts[k] = DB._NearTargets(ur, vr, W, kernel == :dt ? Nrm[:, ts] : nothing, cell, fill(DB._NO_EXCL, nt))
        tl[k] = ts
    end
    return gs, Ts, tl
end

# The distance from x to the flat convex quadrilateral of the corners C (3 × 4, in order around it), independent of
# the package: the projection on its plane if inside (every edge turning the same way), else the nearest edge
function pnu_quad_dist(C, x)
    n = normalize(cross(C[:, 2] .- C[:, 1], C[:, 4] .- C[:, 1]))
    h = dot(n, x .- C[:, 1]); p = x .- h .* n
    s = [dot(n, cross(C[:, mod1(i + 1, 4)] .- C[:, i], p .- C[:, i])) for i in 1:4]
    (all(>=(0), s) || all(<=(0), s)) && return abs(h)
    seg(a, b) = (t = clamp(dot(x .- a, b .- a) / dot(b .- a, b .- a), 0.0, 1.0); norm(x .- (a .+ t .* (b .- a))))
    return minimum(seg(C[:, i], C[:, mod1(i + 1, 4)]) for i in 1:4)
end
pnu_corners(g) = reduce(hcat, [collect(DB._point(g, u, v)) for (u, v) in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))])
# the target t of T as a point of the panel's anchor frame
pnu_x(g, T, t) = collect(DB._point(g, T.ur[t], T.vr[t])) .+ T.w[:, t]
pnu_q(v, p) = (s = sort(v); s[clamp(round(Int, p * length(s)), 1, length(s))])

@testset "reuse_square_counterexample: targets 1.416e-8 diam outside a unit square, 4e-14 apart, are not shared [R2-2]" begin
    gl = DB.gl_tensor_rule(8)
    P = pnu_rect(1.0, 1.0, gl, gl); g = DB._near_geom(P)
    h = 1.416e-8                                      # the distance from the square: h √2 = 1.416e-8 × its diameter √2
    near1 = (0.5, -h, h); near2 = (0.5, -h + 4e-14, h); near3 = (0.5, -h + 1e-15, h)
    far1 = (0.5, -0.3, 0.3); far2 = (0.5, -0.3 + 1e-15, 0.3)
    # two targets 1e-20 and 2e-20 from the edge: their exact keys agree (w rounded to 2^-50 diam), their inputs do not
    sub1 = (0.5, -1e-20, 1e-20); sub2 = (0.5, -2e-20, 1e-20)
    xs = [near1, near2, near3, far1, far2, sub1, sub2]
    T = pnu_targets(P, xs; nrm = fill((0.0, 0.0, 1.0), 7))
    Rs, plan = DB._near_pair_rows([P], [g], [T], :dt)
    # the Codex pair (4e-14 apart) and a pair within δ = 1.5e-15 diam but below the gate: each row its own
    @test plan.src[1][1:3] == [(0, 0), (0, 0), (0, 0)]
    # the same displacement 1e-15 at 0.3 √2 from the square (above the gate): shared through the gated tier, so the gate,
    # not the δ test, keeps the near pair apart
    @test plan.src[1][5] == (1, 4) && plan.tier[1][5] == 2
    # one exact key, two rows: the tier's test, not the key, decides
    @test plan.src[1][6:7] == [(0, 0), (0, 0)] && pnu_row(Rs[1], 6) != pnu_row(Rs[1], 7)
    # what sharing the near pair would cost: their constant-density Dᵀ rows (Σ_j row_j, the GL basis sums to 1)
    # against the closed form (n·(x - y) / (4π r³) = -n·∇ 1/(4π r)), and the closed forms' difference
    sums = [sum(Rs[1][:, t, :]) for t in 1:3]
    ref = [-Float64(rect_dt_big(x, 1.0, 1.0)[3]) for x in xs[1:3]]
    @test all(abs.(sums .- ref) .<= 1e-12 .* abs.(ref))
    rel = abs(ref[2] - ref[1]) / abs(ref[1])
    @test 1e-6 < rel < 3e-6
    @printf("  square: rows vs closed form %.1e; 4e-14 apart the rows differ by %.2e relative, 1e-15 apart by %.2e\n",
            maximum(abs.(sums .- ref) ./ abs.(ref)), rel, abs(ref[3] - ref[1]) / abs(ref[1]))
end

@testset "reuse_swapped_sides: rectangles (1, nextfloat(1)) and (nextfloat(1), 1) at one target are not shared [R3-2]" begin
    gl = DB.gl_tensor_rule(8)
    P1 = pnu_rect(1.0, nextfloat(1.0), gl, gl); P2 = pnu_rect(nextfloat(1.0), 1.0, gl, gl)
    x = (1 + 2e-12, 0.625, 1e-12); n = (0.0, 0.0, 1.0)
    ps = [P1, P2]; gs = DB._near_geom.(ps)
    Ts = [pnu_targets(P, [x]; nrm = [n]) for P in ps]
    Rs, plan = DB._near_pair_rows(ps, gs, Ts, :dt)
    @test plan.src == [[(0, 0)], [(0, 0)]] && plan.computed == 2 && plan.keys > 0
    # the gated inputs agree within δ (the shapes differ by 2.2e-16, the targets and normals not at all): the distance
    # gate is what keeps them apart
    gi = [DB._gated_inputs(DB._gated_panel(ps[k], gs[k]), gs[k], Ts[k], 1) for k in 1:2]
    δ = DB.REUSE_DELTA * gi[1].diam
    @test maximum(abs, gi[1].shape .- gi[2].shape) <= δ && maximum(abs, gi[1].x .- gi[2].x) <= δ &&
          gi[1].nrm == gi[2].nrm && abs(gi[1].diam - gi[2].diam) <= 4 * eps() * gi[1].diam
    @test gi[1].dist < DB.REUSE_GATE * gi[1].diam && !DB._gated_match(gi[2], gi[1])
    # their constant-density Dᵀ row sums against rect_dt_big, and how far apart sharing would have put them
    sums = [sum(Rs[k][:, 1, :]) for k in 1:2]
    ref = [-Float64(rect_dt_big(x, 1.0, nextfloat(1.0))[3]), -Float64(rect_dt_big(x, nextfloat(1.0), 1.0)[3])]
    @test all(abs.(sums .- ref) .<= 1e-12 .* abs.(ref))
    rel = abs(sums[2] - sums[1]) / abs(sums[1])
    @test 9e-5 < rel < 1e-4
    @printf("  swapped sides: row sums vs rect_dt_big %.1e; they differ by %.3e relative (closed forms %.3e)\n",
            maximum(abs.(sums .- ref) ./ abs.(ref)), rel, abs(ref[2] - ref[1]) / abs(ref[1]))
end

@testset "reuse_scales: congruent panels of two sizes are not shared" begin
    gq = DB.gcq_tensor_rule(edge_gcq_rule(10.0, 1.0; tol = 1e-8)); gl = DB.gl_tensor_rule(8)
    # twice the size; and 5 ulps larger, where the shapes and targets agree within δ but the diameters not to 4 eps
    for s in (2.0, 1 + 5 * eps())
        P1 = pnu_rect(1.0, 0.5, gq, gl); P2 = pnu_rect(s, 0.5s, gq, gl)
        ps = [P1, P2]; gs = DB._near_geom.(ps)
        xs = [(0.3, 0.2, 0.4), (1.2, 0.25, 0.05), (0.5, -0.4, 0.1)]       # all above the gate
        for kernel in (:dt, :sl)
            nrm = kernel == :dt ? fill(Tuple(normalize([0.2, -0.3, 1.0])), 3) : nothing
            Ts = [pnu_targets(P1, xs; nrm), pnu_targets(P2, [s .* x for x in xs]; nrm)]
            Rs, plan = DB._near_pair_rows(ps, gs, Ts, kernel)
            @test all(==((0, 0)), plan.src[2]) && plan.computed == 6
            # the single layer scales with the size: twice the panel, twice the row
            kernel == :sl && s == 2 && @test maximum(abs, Rs[2] .- 2 .* Rs[1]) <= 1e-13 * maximum(abs, Rs[2])
            if s != 2                                 # the diameter test is what keeps them apart
                gi = [DB._gated_inputs(DB._gated_panel(ps[k], gs[k]), gs[k], Ts[k], t) for k in 1:2, t in 1:3]
                δ = DB.REUSE_DELTA * gi[1, 1].diam
                @test all(DB._within(gi[1, t].x, gi[2, t].x, δ) && DB._within(gi[1, t].shape, gi[2, t].shape, δ) &&
                          DB._gated(gi[1, t]) && DB._gated(gi[2, t]) && !DB._gated_match(gi[2, t], gi[1, t]) for t in 1:3)
                @test abs(gi[2, 1].diam - gi[1, 1].diam) > 4 * eps() * gi[1, 1].diam
            end
        end
    end
end

@testset "reuse_own_nodes: the cube's own-node rows shared between congruent panels, equal to the unshared rows" begin
    gm, quads = pnu_cube()
    itf, _, _ = polyhedron_mesh(gm, quads; nlev = 1, n_quad = 4, tol = 1e-6, corner = :gcq)
    ps = itf.panels
    gs, Ts, _ = pnu_pairs(itf, :sl; locs = 1:7:400)
    on, plan = DB._near_pair_rows(ps, gs, Ts, :sl)
    off, plan0 = DB._near_pair_rows(ps, gs, Ts, :sl; reuse = false)
    own = [(k, t) for k in eachindex(ps) for t in eachindex(Ts[k].ur) if Ts[k].cell[t] != (0, 0)]
    shared_own = [(k, t) for (k, t) in own if plan.tier[k][t] == 1]
    # the 24 face corners are congruent by signed permutations, reflections included, which map an edge panel at U = 0
    # to one at V = 0 (u along V): three classes (rules and canonical shape), of the 24 corner panels, the 48 edge
    # panels and the 24 Gauss-Legendre panels. The first panel of a class computes its own nodes' rows, and every
    # other panel's own node takes the row of the first panel's same node (own nodes are in node order in Ts)
    class = [(objectid(P.ru), objectid(P.rv), plan.geom[k].a, plan.geom[k].b, plan.geom[k].c) for (k, P) in enumerate(ps)]
    rep = Dict{Any, Int}(); foreach(k -> get!(rep, class[k], k), eachindex(ps))
    @test sort([count(==(c), class) for c in keys(rep)]) == [24, 24, 48]
    @test all(plan.tier[k][t] == (k == rep[class[k]] ? 0 : 1) for (k, t) in own)
    own1(k) = findfirst(!=((0, 0)), Ts[k].cell)
    @test all(plan.src[k][t] == (rep[class[k]], t - own1(k) + own1(rep[class[k]])) for (k, t) in shared_own)
    # shared own-node rows equal the unshared rows bit for bit, by construction: both are evaluated from the canonical
    # inputs, which the exact tier found equal, each panel's own nodes in their own batches in node order
    @test all(on[k][:, t, :] == off[k][:, t, :] for (k, t) in own)
    # the exact tier's other shared rows (their batches differ between the two builds): reported, to rounding
    ex = [(k, t) for k in eachindex(ps) for t in eachindex(Ts[k].ur) if plan.tier[k][t] == 1 && Ts[k].cell[t] == (0, 0)]
    dev = maximum((maximum(abs, on[k][:, t, :] .- off[k][:, t, :]) / sum(abs, off[k][:, t, :]) for (k, t) in ex);
                  init = 0.0)
    @test !isempty(ex) && dev <= 4 * eps()
    # and the canonical frame against the panels' own frames (rows computed directly): rounding
    ws = DB._NearWS(); dn = 0.0
    for k in 1:3:length(ps), t in eachindex(Ts[k].ur)
        P = ps[k]; R = zeros(size(P.ru.P, 2), length(Ts[k].ur), size(P.rv.P, 2))
        Ts[k].cell[t] == (0, 0) ? DB._near_rows!(R, gs[k], P.ru, P.rv, Ts[k], ws, Val(:sl); tix = [t]) :
                                  DB._self_rows!(R, gs[k], P.ru, P.rv, Ts[k], ws; tix = [t])
        dn = max(dn, maximum(abs, R[:, t, :] .- off[k][:, t, :]) / sum(abs, R[:, t, :]))
    end
    @test dn <= 1e-13
    @printf("  cube nlev 1: %d pairs, %d own-node rows (%d shared, exact tier), %d other exact, %d gated\n",
            plan.eligible, length(own), length(shared_own), length(ex), pnu_tiers(plan).gated)
    @printf("  cube nlev 1: other exact rows vs unshared %.1e; canonical vs own frame %.1e\n", dev, dn)
end

@testset "reuse_gated_rotation: rotated meshes share rows through the gated tier, each within 1e-12 A_j [R5-1]" begin
    # the targets: node 61 of every panel of the stellated dodecahedron (its corner panels are 10 × 11 or 11 × 11), nodes
    # 1 and 61 of the octahedron's (node 1 beside a corner: near-edge targets of the neighbours)
    for (name, body, nlev, locs) in (("stellated", pnu_stellated, 0, [61]), ("octahedron", pnu_octahedron, 2, [1, 61]))
        gm, quads = body()
        itf, _, _ = polyhedron_mesh(gm, quads; nlev, n_quad = 4, tol = 1e-4, corner = :gcq)
        ps = itf.panels
        gs, Ts, _ = pnu_pairs(itf, :dt; locs)
        Rs, plan = DB._near_pair_rows(ps, gs, Ts, :dt)
        @test pnu_tiers(plan).gated >= 1
        # every shared row against the row computed directly (in the panel's own frame), in max_j |Δrow_j| / A_j with
        # A_j of the reference; the gated pairs' distances (diam) from their panels, the recipient's and the
        # representative's, by the distance to the panel itself
        err = [(Float64[], Float64[]) for _ in ps]; dist = [Float64[] for _ in ps]
        Threads.@threads :dynamic for k in eachindex(ps)
            P = ps[k]; g = gs[k]; T = Ts[k]; ws = DB._NearWS()
            for t in eachindex(T.ur)
                tier = plan.tier[k][t]; tier == 0 && continue
                R = DB._near_rows!(zeros(size(P.ru.P, 2), length(T.ur), size(P.rv.P, 2)), g, P.ru, P.rv, T, ws, Val(:dt);
                                   tix = [t])
                x = pnu_x(g, T, t)
                A = _near_row_abs_ref(pnu_dt(T.nrm[:, t]), (g.o, g.a, g.b, g.c), P.ru, P.rv, x)
                push!(err[k][tier], maximum(abs.(pnu_row(Rs[k], t) .- pnu_row(R, t)) ./ A))
                if tier == 2
                    k2, t2 = plan.src[k][t]
                    push!(dist[k], pnu_quad_dist(pnu_corners(g), x) / g.diam,
                          pnu_quad_dist(pnu_corners(gs[k2]), pnu_x(gs[k2], Ts[k2], t2)) / gs[k2].diam)
                end
            end
        end
        ee = reduce(vcat, first.(err)); eg = reduce(vcat, last.(err)); d = reduce(vcat, dist)
        @test length(eg) == plan.gated && length(ee) == plan.exact
        @test minimum(d) >= DB.REUSE_GATE                    # no shared pair below the gate on either side
        @test maximum(eg) <= 1e-12 && maximum(ee; init = 0.0) <= 1e-12
        @printf("  %s nlev %d: %d pairs, %d computed, %d exact, %d gated; gated pairs %.4f … %.2f diam from their panels\n",
                name, nlev, plan.eligible, plan.computed, plan.exact, plan.gated, minimum(d), maximum(d))
        @printf("  %s: max_j |Δrow_j|/A_j gated median %.1e, 90%% %.1e, 99%% %.1e, max %.1e; exact max %.1e\n", name,
                pnu_q(eg, 0.5), pnu_q(eg, 0.9), pnu_q(eg, 0.99), maximum(eg), maximum(ee; init = 0.0))
    end
end

# A_j = ∫ |K φ_j| has kinks where φ_j changes sign, which both quadratures resolve slowly (12 vs 48 points per leaf:
# 0.4 % on the rectangle's, 1 % on the bilinear one): a scale, compared at a few per cent
@testset "reuse_bilinear_reference: the bilinear A_j reference agrees with the rectangle's" begin
    gq = DB.gcq_tensor_rule(edge_gcq_rule(10.0, 1.0; tol = 1e-8)); gl = DB.gl_tensor_rule(8)
    P = pnu_rect(1.0, 0.5, gq, gl); g = DB._near_geom(P)
    n = Tuple(normalize([0.2, -0.3, 1.0]))
    for x in ((0.3, 0.2, 0.04), (1.05, 0.25, 0.02), (0.5, -0.1, 0.1))
        for kern in (pnu_dt(n), pnu_sl)
            A1 = _near_row_abs_ref(kern, P, x); A2 = _near_row_abs_ref(kern, (g.o, g.a, g.b, g.c), P.ru, P.rv, collect(x))
            @test maximum(abs.(A1 .- A2) ./ A1) <= 5e-2
        end
    end
end

@testset "reuse_off_no_keys: reuse = false computes no key and every eligible row" begin
    gm, quads = pnu_cube()
    itf, _, _ = polyhedron_mesh(gm, quads; nlev = 1, n_quad = 4, tol = 1e-6, corner = :gcq)
    for kernel in (:sl, :dt)
        gs, Ts, _ = pnu_pairs(itf, kernel; locs = 1:11:400)
        plan0 = DB._reuse_plan(itf.panels, gs, Ts, kernel; reuse = false)
        n = sum(T -> length(T.ur), Ts)
        @test plan0.keys == 0 && plan0.eligible == n && plan0.computed == n && plan0.exact == 0 && plan0.gated == 0
        @test all(all(==((0, 0)), s) for s in plan0.src)
        plan = DB._reuse_plan(itf.panels, gs, Ts, kernel)
        @test plan.keys >= n && plan.computed + plan.exact + plan.gated == n && plan.computed < n
    end
end
