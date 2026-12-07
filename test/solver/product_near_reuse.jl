# Guarded reuse of near rows (src/solver/product_near.jl): a (panel, target) pair takes the row of an earlier pair only
# when a tier's own test says so. The exact tier: the canonical inputs (the panel and target moved by a signed
# permutation of the axes and a translation, which is exact; every row is evaluated there) bitwise equal, at any
# distance, own-node rows included, and a shared row the recipient's own bit for bit whatever the batches they were
# computed in. The gated tier (rotations): the inputs in the panel's own frame within δ = 1.5e-15 diam, the diameters
# within 4 eps, no own-node row, the target ≥ 1e-2 diam from the panel on both sides, the representative's walk's
# record certifying that the recipient's walk takes the same leaves (its least decision gap above the pair's
# perturbation), and a conservative bound of max_j |Δrow_j| / A_j (the kernel, the Dᵀ numerator, the Jacobian, each
# side's rounding, and the leaves' error's change) within 1e-12. The reviews' counterexamples [R2-2, R3-2; Codex phase
# 2, items 1 and 2; its verification's admission straddles] are not shared or shared bitwise; shared rows against rows
# computed directly, in max_j |Δrow_j| / A_j with A_j = ∫ |K φ_j| from the reference (near_reference.jl) [R5-1];
# reuse = false computes no key and every row.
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

# a flat square of side L (GL(nq) × GL(nq) with a callable map, as the planar builder takes it), its corner at o, in the
# plane z = o[3], normal +z
function pnu_flat(o, L, nq)
    r = DB.gl_tensor_rule(nq); A = (L, 0.0, 0.0); B = (0.0, L, 0.0)
    return CurvedPanel(Tuple(o), (u, v) -> u .* A .+ v .* B, r, r; kind = :gl, dmap = (u, v) -> (A, B))
end
# the same square as a polyhedron panel (its map a _BilinearMap of the quadrilateral, as polyhedron_mesh builds them),
# rule r in both directions (one rule object for congruent panels, as a mesh shares them)
pnu_bsquare(o, L, r::DB.TensorRule1D) = pnu_brect(o, L, L, r, r)
function pnu_brect(o, Lu, Lv, ru::DB.TensorRule1D, rv::DB.TensorRule1D)
    q = DB.BilinearQuad(Tuple(o), (Lu, 0.0, 0.0), (0.0, Lv, 0.0), (0.0, 0.0, 0.0))
    return CurvedPanel(q(0.0, 0.0), DB._BilinearMap(q, 0.0, 0.0, 1.0, 1.0, false, (0, 0, 0, 0), UInt(7)), ru, rv)
end
# a one-node square of side 2^-20 in the plane z = x[3], normal +z, its node exactly at x (x ± 2^-21 exact here)
function pnu_node(x)
    s = 2.0^-20; r = DB.gl_tensor_rule(1); A = (s, 0.0, 0.0); B = (0.0, s, 0.0)
    return CurvedPanel((x[1] - s / 2, x[2] - s / 2, x[3]), (u, v) -> u .* A .+ v .* B, r, r; kind = :gl,
                       dmap = (u, v) -> (A, B))
end
# a TensorPanel congruent to pnu_rect(Lu, Lv, ru, rv), anchored elsewhere (the same inputs in its anchor frame)
pnu_rect_at(anchor, Lu, Lv, ru, rv) = TensorPanel((0.0, 0.0, 1.0), Tuple(anchor), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                                                  (0.0, 1.0, 0.0), Lu, Lv, ru, rv, :edge, 1)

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
    δ = DB.REUSE_DELTA * gi[1].gp.diam
    @test maximum(abs, gi[1].gp.shape .- gi[2].gp.shape) <= δ && maximum(abs, gi[1].x .- gi[2].x) <= δ &&
          gi[1].nrm == gi[2].nrm && abs(gi[1].gp.diam - gi[2].gp.diam) <= 4 * eps() * gi[1].gp.diam
    @test gi[1].dist < DB.REUSE_GATE * gi[1].gp.diam && DB._gated_match(gi[2], gi[1], 3.0, 0.0) < 0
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
                δ = DB.REUSE_DELTA * gi[1, 1].gp.diam
                @test all(DB._within(gi[1, t].x, gi[2, t].x, δ) && DB._within(gi[1, t].gp.shape, gi[2, t].gp.shape, δ) &&
                          DB._gated(gi[1, t]) && DB._gated(gi[2, t]) && DB._gated_match(gi[2, t], gi[1, t], 3.0, 0.0) < 0
                          for t in 1:3)
                @test abs(gi[2, 1].gp.diam - gi[1, 1].gp.diam) > 4 * eps() * gi[1, 1].gp.diam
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
    # the exact tier's other shared rows, computed in other batches than the recipients' own: bit for bit as well (the
    # leaf contraction's entries do not depend on the batch)
    ex = [(k, t) for k in eachindex(ps) for t in eachindex(Ts[k].ur) if plan.tier[k][t] == 1 && Ts[k].cell[t] == (0, 0)]
    dev = maximum((maximum(abs, on[k][:, t, :] .- off[k][:, t, :]) / sum(abs, off[k][:, t, :]) for (k, t) in ex);
                  init = 0.0)
    @test !isempty(ex) && all(on[k][:, t, :] == off[k][:, t, :] for (k, t) in ex)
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

@testset "reuse_gated_rotation: rotated meshes share rows through the gated tier, each within its bound and 1e-12 A_j [R5-1]" begin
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
        bnd = [Float64[] for _ in ps]; cert = [Float64[] for _ in ps]
        L = DB._gated_leaf(ps[1].ru, ps[1].rv, 1.0)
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
                    # the pair's bound β + D, and the measured error within it and the rows' rounding; the
                    # representative's recorded gap against the pair's need (the certificate of the same leaves)
                    b = DB._gated_bound(DB._gated_inputs(DB._gated_panel(P, g), g, T, t),
                                        DB._gated_inputs(DB._gated_panel(ps[k2], gs[k2]), gs[k2], Ts[k2], t2))
                    bd = b.β + 8 * L * b.τ / (1 - b.τ)
                    push!(bnd[k], bd); push!(cert[k], plan.gap[k2][t2] / plan.need[k][t])
                    last(err[k])[end] <= bd + 2 * DB.REUSE_ROUND || push!(bnd[k], NaN)
                end
            end
        end
        ee = reduce(vcat, first.(err)); eg = reduce(vcat, last.(err)); d = reduce(vcat, dist)
        β = reduce(vcat, bnd); c = reduce(vcat, cert)
        @test length(eg) == plan.gated && length(ee) == plan.exact
        @test length(β) == plan.gated && all(β .<= DB.REUSE_TOL - 2 * DB.REUSE_ROUND)               # (NaN: beyond)
        @test all(c .> 1)
        @test minimum(d) >= DB.REUSE_GATE                    # no shared pair below the gate on either side
        @test maximum(eg) <= 1e-12 && maximum(ee; init = 0.0) <= 1e-12
        @printf("  %s nlev %d: %d pairs, %d computed, %d exact, %d gated; gated pairs %.4f … %.2f diam from their panels\n",
                name, nlev, plan.eligible, plan.computed, plan.exact, plan.gated, minimum(d), maximum(d))
        @printf("  %s: max_j |Δrow_j|/A_j gated median %.1e, 90%% %.1e, 99%% %.1e, max %.1e; exact max %.1e\n", name,
                pnu_q(eg, 0.5), pnu_q(eg, 0.9), pnu_q(eg, 0.99), maximum(eg), maximum(ee; init = 0.0))
        @printf("  %s: bounds β + D median %.1e, max %.1e; largest error / (β + D + 2 REUSE_ROUND) %.2f; gap / need min %.1e, median %.1e; uncertified %d\n",
                name, pnu_q(β, 0.5), maximum(β), maximum(eg ./ (β .+ 2 * DB.REUSE_ROUND)), minimum(c), pnu_q(c, 0.5),
                plan.uncertified)
    end
end

@testset "reuse_gated_dt_numerator: targets 1e-12 and 1.001e-12 above a square are not shared (Codex phase 2, 1)" begin
    # Two unit squares 5 apart (polyhedron panels), each with a one-node panel above it at (0.5, -0.03), heights 1e-12 and
    # 1.001e-12, normals
    # +z: the two targets lie 0.03 from their squares (past the 1e-2 diam gate) and within δ of each other in the
    # squares' frames, but the Dᵀ numerator n·(x - y) is the height itself, which differs by 1e-15 in 1e-12, and so do
    # their rows (1e-3). Through the public build: the corrections with symmetry reuse are those without, bit for bit.
    s = 1e-6; r6 = DB.gl_tensor_rule(6)
    panels = [pnu_bsquare((0.0, 0.0, 0.0), 1.0, r6), pnu_bsquare((5.0, 0.0, 0.0), 1.0, r6),
              pnu_flat((0.5 - s / 2, -0.03 - s / 2, 1e-12), s, 1), pnu_flat((5.5 - s / 2, -0.03 - s / 2, 1.001e-12), s, 1)]
    itf = DB.DielectricInterface{CurvedPanel, Float64}(panels, fill(2.0, 4), fill(1.0, 4))
    Con = near_corrections(PlanarProductNearQuad(), itf)
    Coff = near_corrections(PlanarProductNearQuad(symmetry = false), itf)
    @test Con == Coff
    r1 = Vector(Coff[73, 1:36]); r2 = Vector(Coff[74, 37:72])           # the targets' corrections from their squares
    rel = maximum(abs.(r2 .- r1)) / maximum(abs.(r1))
    @test 5e-4 < rel < 2e-3
    @printf("  Dᵀ numerator: the two targets' rows differ by %.2e relative; with reuse == without: %s\n", rel, Con == Coff)
end

@testset "reuse_gated_certificate_dt: a Dᵀ admission straddle at the defaults is not shared (Codex phase 2 verify2, 1)" begin
    # Codex's case through the public build at the default settings (η_leaf = 1): a 1 × 1e-4 polyhedron panel, GCQ × GL(4),
    # and two one-node +z panels at y = 5e-5, z = 0.035 (past the 1e-2 diam gate), x = 1.9995916185748701 and
    # 1.9995916185748706, 4.4e-16 apart (within δ), on either side of the root box's admission: one gets the whole panel
    # as one leaf, the other its children, and their Dᵀ rows differ by the root leaf's error, 1.7e-11 of A_j (beyond the
    # former allowance from the leaf rules, which the Dᵀ kernel's constant exceeds 1000-fold). The corrections with
    # symmetry reuse are those without, bit for bit.
    gq = DB.gcq_tensor_rule(edge_gcq_rule(10.0, 1.0; tol = 1e-8)); g4 = DB.gl_tensor_rule(4)
    xs = [(1.9995916185748701, 5e-5, 0.035), (1.9995916185748706, 5e-5, 0.035)]
    panels = [pnu_brect((0.0, 0.0, 0.0), 1.0, 1e-4, gq, g4), pnu_node(xs[1]), pnu_node(xs[2])]
    @test panels[2].points[1] == xs[1] && panels[3].points[1] == xs[2]
    itf = DB.DielectricInterface{CurvedPanel, Float64}(panels, fill(2.0, 3), fill(1.0, 3))
    Con = near_corrections(PlanarProductNearQuad(), itf)
    Coff = near_corrections(PlanarProductNearQuad(symmetry = false), itf)
    @test Con == Coff
    # what sharing would cost: the two targets' own corrections (the node rule's part differs by rounding), / A_j
    n1 = DB.num_points(panels[1]); g = DB._near_geom(panels[1])
    A = _near_row_abs_ref(pnu_dt((0.0, 0.0, 1.0)), (g.o, g.a, g.b, g.c), gq, g4, collect(xs[2]); M = 48)
    d12 = maximum(abs.(Vector(Coff[n1 + 1, 1:n1]) .- Vector(Coff[n1 + 2, 1:n1])) ./ A)
    @test d12 > 2 * DB.REUSE_TOL
    @printf("  Dᵀ straddle at the defaults: the two rows differ by %.2e A_j; with reuse == without: %s\n", d12, Con == Coff)
end

@testset "reuse_gated_admission: targets δ apart across a leaf's admission at η_leaf = 0 (Codex phase 2, 1)" begin
    # targets on the root box's admission sphere at η_leaf = 0 (one circumradius from the square's centre), toward a corner
    # and 0.035 above the square, an ulp apart along the radius: one admitted at the root (the whole square one leaf, its
    # row poor), the other split. At η_leaf = 0 there is no gated tier (no leaf figure for the derivative term); at
    # η_leaf = 1 the pair is well inside every decision and shares
    gl = DB.gl_tensor_rule(8); P = pnu_rect(1.0, 1.0, gl, gl); g = DB._near_geom(P)
    root = DB._near_roots(gl, gl)[1]
    c = (0.5, 0.5, 0.0); dir = Tuple(normalize([1.0, 1.0, 0.07]))
    rad = DB._box_shape(g, root).rad
    xs = [c .+ (rad * (1 + k * eps())) .* dir for k in -16:16]
    Tx = pnu_targets(P, xs)
    adm = [DB._admit(g, root, Tx, t; η_leaf = 0.0) for t in eachindex(xs)]
    k = findfirst(i -> adm[i] != adm[i + 1], 1:length(xs) - 1)
    @test k !== nothing
    pair = [xs[k], xs[k + 1]]
    @test maximum(abs.(pair[1] .- pair[2])) < DB.REUSE_DELTA * g.diam
    @test DB._gated_leaf(gl, gl, 0.0) < 0 && DB._gated_leaf(gl, gl, 1 / 6) < 0 && DB._gated_leaf(gl, gl, 0.17) > 0
    for (η_leaf, shared) in ((0.0, false), (1.0, true))
        T = pnu_targets(P, pair)
        Rs, plan = DB._near_pair_rows([P], [g], [T], :sl; η_leaf)
        alone = DB._near_pair_rows([P], [g], [pnu_targets(P, pair[2:2])], :sl; η_leaf)[1][1]
        @test (plan.src[1][2] == (1, 1)) == shared
        # not shared: the second target's own row, bit for bit; shared: within 1e-12 of it, relative to A_j
        A = _near_row_abs_ref(pnu_sl, P, pair[2])
        err = maximum(abs.(pnu_row(Rs[1], 2) .- pnu_row(alone, 1)) ./ A)
        shared ? (@test err <= 1e-12) : (@test pnu_row(Rs[1], 2) == pnu_row(alone, 1))
        d12 = maximum(abs.(pnu_row(Rs[1], 1) .- pnu_row(Rs[1], 2)) ./ A)
        @printf("  admission straddle, η_leaf = %.0f: shared %s; the two rows differ by %.1e A_j\n", η_leaf, shared, d12)
    end
end

# two targets an ulp apart along the ray dir from the root box's centre, on either side of its admission at η_leaf (one
# admitted, the other split)
function pnu_straddle(P, g, ru, rv, dir, η_leaf)
    root = DB._near_roots(ru, rv)[1]; sh = DB._box_shape(g, root)
    c = DB._point(g, sh.uc, sh.vc); f = 1 + 2 * η_leaf
    xs = [c .+ (f * sh.rad * (1 + k * eps())) .* dir for k in -24:24]
    adm = [DB._admit(g, root, pnu_targets(P, xs), t; η_leaf) for t in eachindex(xs)]
    k = findfirst(i -> adm[i] != adm[i + 1], 1:length(xs) - 1)
    return k === nothing ? nothing : [xs[k], xs[k + 1]]
end

@testset "reuse_gated_leaf_straddle: pairs across a leaf's admission fail the certificate (Codex phase 2 verify, 1)" begin
    # Targets an ulp apart across the root's admission of a 1 × 1e-4 panel, in its plane beyond the edge u = 1, at
    # η_leaf = 0.77 and 1: one gets the whole panel as one leaf, the other its children, so their rows differ by the root
    # leaf's quadrature error. GL(16) × GL(4) (Codex's case: 1.1e-12 of A_j with the whole GL(16) segment by its own
    # nodes; 5e-14 by 17 points now) and a GCQ rule × GL(4) (the cluster's 18 points: 1.3e-12). The plan matches the
    # pair (β ~ 1e-15), and the representative's recorded gap, an ulp of the admission, is below the pair's need: the
    # share is withdrawn (uncertified) and the second target's row is its own, bit for bit.
    gq = DB.gcq_tensor_rule(edge_gcq_rule(10.0, 1.0; tol = 1e-8))
    for (name, ru, rv) in (("GL(16) × GL(4)", DB.gl_tensor_rule(16), DB.gl_tensor_rule(4)), ("GCQ × GL(4)", gq, DB.gl_tensor_rule(4)))
        P = pnu_rect(1.0, 1e-4, ru, rv); g = DB._near_geom(P)
        for η_leaf in (0.77, 1.0)
            pair = pnu_straddle(P, g, ru, rv, (1.0, 0.0, 0.0), η_leaf)
            @test pair !== nothing
            Rs, plan = DB._near_pair_rows([P], [g], [pnu_targets(P, pair)], :sl; η_leaf)
            alone = DB._near_pair_rows([P], [g], [pnu_targets(P, pair[2:2])], :sl; η_leaf)[1][1]
            A = _near_row_abs_ref(pnu_sl, P, pair[2]; M = 48)
            @test plan.src[1][2] == (0, 0) && plan.uncertified == 1 && plan.gated == 0 && plan.computed == 2
            @test plan.gap[1][1] < plan.need[1][2]
            @test pnu_row(Rs[1], 2) == pnu_row(alone, 1)
            d12 = maximum(abs.(pnu_row(Rs[1], 1) .- pnu_row(alone, 1)) ./ A)          # what sharing would cost
            @printf("  %s, η_leaf %.2f: x = %.17g; the rows differ by %.2e A_j; gap %.1e < need %.1e: not shared\n",
                    name, η_leaf, pair[2][1], d12, plan.gap[1][1], plan.need[1][2])
        end
    end
end

@testset "reuse_gated_certificate_record: the walk's gap record, and shares well inside it" begin
    # Two targets 1e-15 apart above a GCQ × GL(8) rectangle 1 × 0.6, well inside every decision: shared, the
    # representative's gap far above the need, the shared row within β + D and the rows' rounding of the recipient's own.
    # On a 1 × 0.5 rectangle the root's sides are at the split rule's tie (l_u = 2 l_v): every gap is 0, and no pair
    # shares through the gated tier (a rotated copy's rounding could split that box otherwise, and take other leaves).
    # (Round coordinates can tie an admission too: (0.3, 0.2, 0.4) above the 1 × 0.6 rectangle lies within 5.6e-17 of
    # one box's 3 circumradii, and is not shared.)
    gq = DB.gcq_tensor_rule(edge_gcq_rule(10.0, 1.0; tol = 1e-8)); gl = DB.gl_tensor_rule(8)
    P = pnu_rect(1.0, 0.6, gq, gl); g = DB._near_geom(P)
    P2 = pnu_rect(1.0, 0.5, gq, gl); g2 = DB._near_geom(P2)
    for kernel in (:sl, :dt)
        xs = [(0.3137, 0.2213, 0.4071), (0.3137 + 1e-15, 0.2213, 0.4071)]
        nrm = kernel == :dt ? fill(Tuple(normalize([0.2, -0.3, 1.0])), 2) : nothing
        T = pnu_targets(P, xs; nrm)
        Rs, plan = DB._near_pair_rows([P], [g], [T], kernel)
        alone = DB._near_pair_rows([P], [g], [pnu_targets(P, xs[2:2]; nrm = nrm === nothing ? nothing : nrm[2:2])],
                                   kernel)[1][1]
        @test plan.src[1][2] == (1, 1) && plan.tier[1][2] == 2 && plan.uncertified == 0
        @test plan.gap[1][1] > 1e6 * plan.need[1][2]
        gp = DB._gated_panel(P, g)
        b = DB._gated_bound(DB._gated_inputs(gp, g, T, 2), DB._gated_inputs(gp, g, T, 1))
        D = 8 * DB._gated_leaf(gq, gl, 1.0) * b.τ / (1 - b.τ)
        A = _near_row_abs_ref(kernel == :dt ? pnu_dt(nrm[2]) : pnu_sl, P, xs[2])
        err = maximum(abs.(pnu_row(Rs[1], 2) .- pnu_row(alone, 1)) ./ A)
        @test err <= b.β + D + 2 * DB.REUSE_ROUND
        @printf("  %s well inside: gap %.2e, need %.1e; error %.1e <= β %.1e + D %.1e + 2 REUSE_ROUND\n", kernel,
                plan.gap[1][1], plan.need[1][2], err, b.β, D)
        _, plan2 = DB._near_pair_rows([P2], [g2], [pnu_targets(P2, xs; nrm)], kernel)
        @test plan2.gap[1][1] == 0 && plan2.src[1][2] == (0, 0) && plan2.uncertified == 1
    end
    # the record of one walk: a target's gap is at most the admission gap of every leaf it gets (a leaf is a box it was
    # tested at); a target admitted at the depth cap, or handed off to relative boxes (1e-20 from an edge), gets -Inf;
    # a target without a record is walked as before (the same rows)
    xs = [(0.3137, 0.2213, 0.4071), (0.5113, 0.2617, 1.3e-3), (0.5, -1e-20, 1e-20)]
    T0 = pnu_targets(P, xs)
    for (max_depth, want) in ((80, [true, true, false]), (0, [false, false, false]))
        T = DB._NearTargets(T0.ur, T0.vr, T0.w, nothing, T0.cell, T0.excl, fill(Inf, 3))
        lg = [Inf, Inf, Inf]
        fac = 3.0
        leaf!(b, far) = foreach(t -> b.depth < max_depth && b.ref == 0 &&
                                     (lg[t] = min(lg[t], DB._admit_gap(g, b, T, t, DB._box_shape(g, b), fac))), far)
        DB._near_walk!(leaf!, g, gq, gl, T, DB._NearWS(), [1, 2, 3], DB._near_roots(gq, gl); η_leaf = 1.0, max_depth)
        @test isfinite.(T.gap) == want && all(T.gap[want] .> 0) && all(T.gap[.!want] .== -Inf)
        @test all(T.gap[want] .<= lg[want])
        R0 = zeros(size(gq.P, 2), 3, size(gl.P, 2)); R1 = copy(R0)
        DB._near_rows!(R0, g, gq, gl, T0, DB._NearWS(), Val(:sl); max_depth)
        DB._near_rows!(R1, g, gq, gl, T, DB._NearWS(), Val(:sl); max_depth)
        @test R0 == R1
    end
end

@testset "reuse_exact_batch_bitwise: a row shared across batches of other sizes is the recipient's own (Codex phase 2, 2)" begin
    nblas = BLAS.get_num_threads(); BLAS.set_num_threads(1)
    try
        # a GL(18) × GL(18) square's Dᵀ row from a batch of one, shared into batches of nine on a congruent square (the
        # target first, in the middle, last), against the recipient's own batch without reuse
        gl = DB.gl_tensor_rule(18)
        P1 = pnu_rect(1.0, 1.0, gl, gl); P2 = pnu_rect_at((3.0, 0.0, 0.0), 1.0, 1.0, gl, gl)
        ps = [P1, P2]; gs = DB._near_geom.(ps)
        x0 = (0.37, 0.61, 0.12); n0 = Tuple(normalize([0.3, -0.2, 1.0]))
        others = [(0.2 + 0.07i, 0.3 + 0.05i, 0.05 + 0.03i) for i in 1:8]
        on = [Tuple(normalize([sin(i), cos(i), 2.0])) for i in 1:8]
        for pos in (1, 5, 9)
            xs = copy(others); ns = copy(on); insert!(xs, pos, x0); insert!(ns, pos, n0)
            Ts = [pnu_targets(P1, [x0]; nrm = [n0]), pnu_targets(P2, xs; nrm = ns)]
            Rs, plan = DB._near_pair_rows(ps, gs, Ts, :dt)
            Ro, _ = DB._near_pair_rows(ps, gs, Ts, :dt; reuse = false)
            @test plan.src[2][pos] == (1, 1) && plan.tier[2][pos] == 1
            @test Rs[2][:, pos, :] == Ro[2][:, pos, :]
            @test Rs[2] == Ro[2]
        end
        # single layer: a square's own nodes, 5 of them on the first square (one batch of 5) and all 81 on the second,
        # whose nodes 6 … 81 it computes in partial owned batches (6 … 69, 70 … 81); without reuse 1 … 64, 65 … 81
        g9 = DB.gl_tensor_rule(9)
        Q1 = pnu_rect(1.0, 1.0, g9, g9); Q2 = pnu_rect_at((3.0, 0.0, 0.0), 1.0, 1.0, g9, g9)
        qs = [Q1, Q2]; qg = DB._near_geom.(qs)
        Ts = [DB._sub_targets(DB._self_targets(Q1), collect(1:5)), DB._self_targets(Q2)]
        Rs, plan = DB._near_pair_rows(qs, qg, Ts, :sl)
        Ro, _ = DB._near_pair_rows(qs, qg, Ts, :sl; reuse = false)
        @test plan.src[2][1:5] == [(1, t) for t in 1:5] && all(==(0x00), plan.tier[2][6:81])
        @test Rs[2] == Ro[2]
    finally
        BLAS.set_num_threads(nblas)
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
