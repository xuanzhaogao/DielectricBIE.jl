# The near traversal (src/kernel/near_walk.jl): one walk of a panel's quadtree for a batch of targets, an absolute
# box handing its targets off to target-relative boxes where the absolute parameters can no longer resolve them. The
# walk is a partition: the tests collect the leaves it admits (leaf!(box, far)) and check them exactly, in rational
# arithmetic on the boxes' bounds o + a, o + b (o the unevaluated sum of the origin's terms). Also the targets' side-line
# reconstruction (_near_target), the leaf-point coincidence error, and the test-only row references of
# near_reference.jl (converged before any later task uses them).
using DielectricBIE
import DielectricBIE as DB
using LinearAlgebra, Random
using Test

include(joinpath(@__DIR__, "near_reference.jl"))

const PNW_NOE = (NaN, NaN, NaN, NaN)

# (the exact checks pnw_q, pnw_terms, pnw_nterms, pnw_rect, pnw_tiles are near_reference.jl's, shared with the
# self-row tests)

# the leaves of every target: target => the boxes admitted for it, in the order of the walk (an error past `maxleaves`
# leaves: a walk that loses its target splits to the depth cap everywhere, exponentially many)
function pnw_walk(g, ru, rv, T, tix; roots = DB._near_roots(ru, rv), maxleaves = 10^6, kw...)
    L = Dict(t => DB._NearBox[] for t in eachindex(T.ur))
    n = Ref(0)
    function leaf!(b, far)
        (n[] += length(far)) > maxleaves && error("pnw_walk: more than $maxleaves leaves")
        foreach(t -> push!(L[t], b), far)
    end
    DB._near_walk!(leaf!, g, ru, rv, T, DB._NearWS(), collect(tix), roots; kw...)
    return L
end

# targets: (foot u, foot v, offset w, exclusion rectangle) each, single layer (no normals)
function pnw_targets(specs)
    n = length(specs)
    W = zeros(3, n)
    for (t, s) in enumerate(specs)
        W[:, t] .= s[3]
    end
    return DB._NearTargets([Float64(s[1]) for s in specs], [Float64(s[2]) for s in specs], W, nothing,
                           fill((0, 0), n), [NTuple{4, Float64}(s[4]) for s in specs])
end

# a bilinear panel in its anchor frame, a rectangle Lu × Lv, a point and the unit normal
pnw_bilinear() = DB._AffineGeom((0.1, 0.2, 0.3), (1.0, 0.1, 0.0), (0.2, 0.9, 0.1), (0.05, -0.03, 0.02), 1.5)
pnw_rect_geom(Lu, Lv) = DB._AffineGeom((0.0, 0.0, 0.0), (Lu, 0.0, 0.0), (0.0, Lv, 0.0), (0.0, 0.0, 0.0), hypot(Lu, Lv))
pnw_y(g, u, v) = g.o .+ u .* g.a .+ v .* g.b .+ (u * v) .* g.c
pnw_n(g, u, v) = Tuple(normalize(cross(collect(g.a .+ v .* g.c), collect(g.b .+ u .* g.c))))
# the same exactly (BigFloat of the Float64 data): a target's representation y(ur, vr) + w against the point it stands for
pnw_big(t) = BigFloat.(collect(t))
pnw_ybig(g, u, v) = pnw_big(g.o) .+ big(u) .* pnw_big(g.a) .+ big(v) .* pnw_big(g.b) .+ (big(u) * big(v)) .* pnw_big(g.c)

# A polyhedron panel cut from the bilinear quadrilateral q: its sub-rectangle [U0, U0 + dU] × [V0, V0 + dV] (u along V
# when swapped), anchored at q(U0, V0), its side u = 0 on curve c1 of geometry `gid` (as polyhedron_mesh builds them)
pnw_poly(q, U0, V0, dU, dV, swap, ru, rv; c1 = 0, gid = UInt(7)) =
    CurvedPanel(q(U0, V0), DB._BilinearMap(q, U0, V0, dU, dV, swap, (c1, 0, 0, 0), gid), ru, rv)
# a rotated, translated box: the sides A, B, C3 orthogonal exactly (dyadic), A + B along the axis e1, the corner C0
const PNW_A = (0.5, 0.25, 0.5)
const PNW_B = (0.625, -0.25, -0.5)
const PNW_C3 = (0.0, 0.5, -0.25)
const PNW_C0 = (1.125, -2.375, 0.75)

pnw_gcq() = DB.gcq_tensor_rule(edge_gcq_rule(10.0, 1.0; tol = 1e-8))
# the GCQ rule of the single density power s^p (the weight of its first segment)
pnw_wrule(p, tol) = DB.gcq_tensor_rule(DB.edge_gcq_rule([p]; tol))
# a rule with the given fine segments (nz Gauss-Legendre nodes each, P the identity): the walk reads only its segments
function pnw_rule(segs; nz = 6)
    z0, wz = DB.gausslegendre(nz)
    x = reduce(vcat, [sa .+ (sb - sa) .* (1 .+ z0) ./ 2 for (sa, sb) in segs])
    w = reduce(vcat, [(sb - sa) / 2 .* wz for (sa, sb) in segs])
    return DB.TensorRule1D(x, w, segs, z0, wz, Matrix(1.0I, length(x), length(x)), 0.0)
end

# the rectangle of an owned node (u0, v0): its fine u-segment whole, and along v an interval of the same physical
# length centred on it, clipped to its fine v-segment (the shape of a self row's Duffy rectangle)
function pnw_cell_rect(g, ru, rv, u0, v0)
    k = clamp(searchsortedlast(ru.segs, (u0, Inf)), 1, length(ru.segs)); (sa, sb) = ru.segs[k]
    l = clamp(searchsortedlast(rv.segs, (v0, Inf)), 1, length(rv.segs)); (ta, tb) = rv.segs[l]
    h = (sb - sa) * norm(g.a) / norm(g.b) / 2
    return (sa, sb, max(ta, v0 - h), min(tb, v0 + h))
end

# the cube with square faces, one bilinear quadrilateral per face corner (study 73), vertices V (3 × 8, axis-aligned),
# each vertex placed at tf(vertex) (a rotation and translation, say)
function pnw_cube(V; tf = identity)
    quads = DB.BilinearQuad[]; patches = SurfacePatch[]
    cen = vec(sum(V, dims = 2)) ./ 8
    for d in 1:3, s in (-1, 1)
        p, q = mod1(d + 1, 3), mod1(d + 2, 3)
        pt(a, b) = tf(V[:, findfirst(j -> sign(V[d, j] - cen[d]) == s && sign(V[p, j] - cen[p]) == a && sign(V[q, j] - cen[q]) == b,
                                     axes(V, 2))])
        f = [pt(-1, -1), pt(1, -1), pt(1, 1), pt(-1, 1)]
        F = reduce(hcat, s > 0 ? f : reverse(f))
        g = vec(sum(F, dims = 2)) ./ 4
        for a in 1:4
            cc = F[:, a]; A = (F[:, mod1(a + 1, 4)] .- cc) ./ 2; B = (F[:, mod1(a - 1, 4)] .- cc) ./ 2
            qq = DB.BilinearQuad(Tuple(cc), Tuple(A), Tuple(B), Tuple(g .- cc .- A .- B))
            push!(quads, qq); push!(patches, SurfacePatch(qq; eps_in = Inf, eps_out = 1.0))
        end
    end
    return CurvedGeometry(patches), quads
end

@testset "walk_tiles_panel: each target's leaves tile [0,1]² minus its exclusion, in both representations" begin
    gl, gq = DB.gl_tensor_rule(8), pnw_gcq()
    nd = pnw_rule([(0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.0)])     # a cluster split into an interval [0.3, 1]
    for (name, g, ru, rv) in (("GL×GL", pnw_bilinear(), gl, gl),
                              ("GCQ×GL", pnw_rect_geom(0.25, 1.0), gq, gl),
                              ("GCQ×GCQ", pnw_bilinear(), gq, gq),
                              ("non-dyadic segments × GL", pnw_rect_geom(1.0, 0.5), nd, gl))
        a = normalize(collect(g.a)); n(u, v) = pnw_n(g, u, v)
        j = findfirst(x -> x > (DB.is_gcq(ru) ? ru.segs[2][1] : 0.2), ru.x)
        u0, v0 = ru.x[j], rv.x[cld(length(rv.x), 2)]
        specs = [(0.5, 0.5, 2.0 .* n(0.5, 0.5), PNW_NOE),                    # far
                 (0.3, 0.7, 1e-3 .* n(0.3, 0.7), PNW_NOE),                   # near
                 (0.0, 0.4, 1e-9 .* (n(0.0, 0.4) .- Tuple(a)), PNW_NOE),     # beside the edge u = 0
                 (0.0, 0.625, 1e-19 .* n(0.0, 0.625), PNW_NOE),              # below the resolution of v = 0.625
                 (0.3, 0.7, 1e-18 .* n(0.3, 0.7), PNW_NOE),                  # ... of u = 0.3 and v = 0.7
                 (0.6, 0.2, 1e-18 .* n(0.6, 0.2), PNW_NOE),                  # at a segment end (0.6 for `nd`)
                 (u0, v0, (0.0, 0.0, 0.0), pnw_cell_rect(g, ru, rv, u0, v0)),  # an owned node and its rectangle
                 (0.31, 0.57, (0.0, 0.0, 0.0), (0.2, 0.45, 0.55, 0.6))]      # an on-surface target, any rectangle
        T = pnw_targets(specs)
        L = pnw_walk(g, ru, rv, T, eachindex(specs))
        for t in eachindex(specs)
            @test pnw_tiles(L[t], T.excl[t])
        end
        # the targets below the absolute resolution are resolved by relative boxes, the others never need them
        for t in (4, 5, 6)
            @test any(b -> b.ref == t && (b.ou.t1 != 0 || b.ov.t1 != 0), L[t]) && any(b -> b.ref == 0, L[t])
        end
        @test all(b -> b.ref == 0, L[1]) && all(b -> b.ref == 0, L[2]) && all(b -> b.ref == 0, L[8])
        @test all(b -> b.depth < 120, reduce(vcat, values(L)))           # admitted, never forced by the depth cap
    end
end

@testset "walk_batch_independent: a target's leaves alone, in a batch of 64, permuted" begin
    rng = MersenneTwister(7)
    g = pnw_bilinear(); gq = pnw_gcq(); gl = DB.gl_tensor_rule(10)
    a = Tuple(normalize(collect(g.a)))
    for (ru, rv) in ((gq, gl), (gq, gq))
        specs = map(1:64) do i
            u, v = rand(rng), rand(rng)
            n = pnw_n(g, u, v)
            i % 4 == 0 && return (u, v, 10.0^(-3 * rand(rng)) .* n, PNW_NOE)
            i % 4 == 1 && return (0.0, v, 10.0^(-20 * rand(rng)) .* (n .- a), PNW_NOE)
            i % 4 == 2 && return (u, v, 10.0^(-17 - 3 * rand(rng)) .* n, PNW_NOE)
            return (u, v, (0.0, 0.0, 0.0), (max(0.0, u - 0.02), min(1.0, u + 0.03), max(0.0, v - 0.01), min(1.0, v + 0.04)))
        end
        T = pnw_targets(specs)
        key(b) = (b.ku, b.ua, b.ub, b.kv, b.va, b.vb, b.ou.t1, b.ou.t2, b.ou.t3, b.ou.t4, b.ov.t1, b.ov.t2, b.ov.t3,
                  b.ov.t4, b.depth, b.ref)
        leaves(L, t) = sort(key.(L[t]))
        Lb = pnw_walk(g, ru, rv, T, 1:64)
        Lp = pnw_walk(g, ru, rv, T, randperm(rng, 64))
        alone = [leaves(pnw_walk(g, ru, rv, T, [t]), t) for t in 1:64]
        @test all(leaves(Lb, t) == alone[t] for t in 1:64)
        @test all(leaves(Lp, t) == alone[t] for t in 1:64)
        @test all(pnw_tiles(Lb[t], T.excl[t]) for t in 1:64)
        @test count(t -> any(b -> b.ref != 0, Lb[t]), 1:64) >= 16       # the relative representation in the batch
    end
end

# the separations of the 12 × 12 Gauss-Legendre points of a leaf from its far targets, by the traversal's arithmetic
# (an error at r² = 0); returns the smallest |x - y|
function pnw_check_points(g, b, far, T, panel)
    z, _ = DB.gausslegendre(12)
    dmin = Inf
    for t in far, zu in z, zv in z
        d = DB._near_sep(g, b, T, t, (b.ub - b.ua) * (1 + zu) / 2, (b.vb - b.va) * (1 + zv) / 2)
        dmin = min(dmin, sqrt(DB._near_r2(d, t, panel)))
    end
    return dmin
end

@testset "walk_subulp_edge: targets 1e-17 … 1e-20 from an edge at v = 0.625" begin
    itf = single_dielectric_box3d_gcq(1.0, 1.0, 1.0, 10.0, 1.0; nlev = 2, n_quad = 8, rule = edge_gcq_rule(10.0, 1.0; tol = 1e-8))
    p = first(q for q in itf.panels if q.kind == :edge && DB.is_gcq(q.ru))
    g = DB._near_geom(p)
    nP = p.normal; â = Tuple(normalize(collect(g.a)))
    for (case, base) in (("shared edge", (0.0, 0.0, 0.0)),               # the target on the neighbouring face
                         ("distinct parallel edge in plane", -1e-12 .* â),
                         ("distinct parallel edge off plane", -1e-12 .* nP))
        for δ in (1e-17, 1e-19, 1e-20)
            T = pnw_targets([(0.0, 0.625, base .- δ .* nP, PNW_NOE)])
            leaves = DB._NearBox[]; dmin = Ref(Inf)
            DB._near_walk!(g, p.ru, p.rv, T, DB._NearWS(), [1], DB._near_roots(p.ru, p.rv)) do b, far
                push!(leaves, b)
                dmin[] = min(dmin[], pnw_check_points(g, b, far, T, 5))   # no leaf point at r² = 0
            end
            @test pnw_tiles(leaves, PNW_NOE)
            # the smallest leaf, physically (its parallelogram's diagonal, exactly from the bounds)
            sz = minimum(b -> (r = pnw_rect(b); hypot(Float64(r[2] - r[1]) * norm(g.a), Float64(r[4] - r[3]) * norm(g.b))), leaves)
            dist = norm(base .- δ .* nP)
            if case == "shared edge"
                @test any(b -> b.ref == 1 && b.ov.t1 != 0, leaves)        # v handed off: eps(0.625) ≈ 1.1e-16
                # resolved at the target's own scale: the leaf beside the foot is admitted at d ≥ 3 × its circumradius,
                # a side ≤ δ/2 (diagonal 4.9e-18, 3.8e-20, 4.8e-21 for these δ; eps(0.625) × Lv = 2.8e-17)
                @test sz <= δ / 2
            else
                @test sz <= dist                                           # 1e-12 away: resolved at its distance
            end
            @test dmin[] >= dist * (1 - 1e-6)                             # every leaf point at least the distance away
        end
    end
end

@testset "walk_leaf_point_error: a leaf point at r² = 0 is an error" begin
    g = pnw_rect_geom(1.0, 1.0); gl = DB.gl_tensor_rule(4)
    z, _ = DB.gausslegendre(12)
    x3, x5 = (1 + z[3]) / 2, (1 + z[5]) / 2
    # with max_depth = 0 the whole square is the leaf: a target on its point (x3, x5), or 1e-200 above it (r² underflows)
    for w in ((0.0, 0.0, 0.0), (0.0, 0.0, 1e-200))
        T = pnw_targets([(x3, x5, w, PNW_NOE)])
        err = try
            DB._near_walk!((b, far) -> pnw_check_points(g, b, far, T, 7), g, gl, gl, T, DB._NearWS(), [1],
                           DB._near_roots(gl, gl); max_depth = 0)
            nothing
        catch e
            e
        end
        @test err isa ErrorException && occursin("near walk: target 1 on a leaf point of panel 7", err.msg)
    end
    # the runtime path: _near_rows! (the leaf contraction's own guard in _near_kernel!, not _near_r2) on the whole square
    # as the leaf, at the points of its runtime map, the target second in its batch behind one 0.3 above the square;
    # every kernel, on the point and 1e-200 above it
    tb = DB._tensor_near_tables(gl); root = only(DB._near_roots(gl, gl)); ws = DB._NearWS()
    pu = copy(DB._near_dir_map!(ws.u, gl, tb, root.ku, root.ou, root.ua, root.ub)[1])
    pv = copy(DB._near_dir_map!(ws.v, gl, tb, root.kv, root.ov, root.va, root.vb)[1])
    nb = size(gl.P, 2); nrm = [0.3 0.0; -0.5 0.0; 0.8 1.0]
    for w in ((0.0, 0.0, 0.0), (0.0, 0.0, 1e-200)), kern in (Val(:sl), Val(:dt), d -> 1 / sqrt(d[1]^2 + d[2]^2 + d[3]^2))
        T = DB._NearTargets([0.5, pu[3]], [0.5, pv[5]], [0.0 w[1]; 0.0 w[2]; 0.3 w[3]], nrm)
        err = try
            DB._near_rows!(zeros(nb, 2, nb), g, gl, gl, T, ws, kern; max_depth = 0, panel = 7)
            nothing
        catch e
            e
        end
        @test err isa ErrorException && occursin("near walk: target 2 on a leaf point of panel 7", err.msg)
    end
end

@testset "walk_rebase_keeps_width: a rebase keeps the box, its segment and a positive width" begin
    r = DB.gl_tensor_rule(8)
    g = pnw_rect_geom(1.0, 1.0)
    for (a, foot) in ((0.25, 0.875), (0.5, 0.5))
        b = DB._NearBox(1, a, nextfloat(a), 1, 0.5, 0.75, DB._ORIGIN0, DB._ORIGIN0, 50, 0)
        @test DB._narrow(b.ou, b.ua, b.ub) && !DB._can_split(b.ku, b.ua, b.ub)   # no midpoint in absolute parameters
        br = DB._rebase_box(b, 3, true, false)
        @test br.ref == 3 && br.ku == b.ku && br.depth == b.depth
        @test br.ua == 0 && br.ub > 0 && br.ou.t1 == a
        @test pnw_rect(br)[1:2] == (pnw_q(a), pnw_q(nextfloat(a)))      # the same interval, exactly
        @test (br.kv, br.va, br.vb, br.ov) == (b.kv, b.va, b.vb, b.ov)  # the other direction untouched
        @test DB._foot_diff(br.ou, 0.0, foot) == a - foot                # the difference from the foot, exact
        @test DB._can_split(br.ku, br.ua, br.ub)
        c1, c2, halved = DB._near_dir_split(r, br.ku, br.ua, br.ub)
        @test halved && c1[1] == c2[1] == b.ku && 0 == c1[2] < c1[3] == c2[2] < c2[3] == br.ub
        # walked as a root for its target at the box's lower corner: the splits go on below eps(a), tiling the box
        T = pnw_targets([(0.0, 0.0, (0.0, 0.0, 0.0), PNW_NOE), (0.0, 0.0, (0.0, 0.0, 0.0), PNW_NOE),
                         (a, 0.6, (0.0, 0.0, 1e-40), PNW_NOE)])
        L = pnw_walk(g, r, r, T, Int[]; roots = [br], max_depth = 400)
        @test pnw_tiles(L[3], PNW_NOE; dom = (a, nextfloat(a), 0.5, 0.75))
        @test all(b -> b.ref == 3, L[3]) && maximum(b -> b.depth, L[3]) > 100
        @test isempty(L[1]) && isempty(L[2])
    end
end

@testset "walk_rebase_repeated: a relative box rebased again, down to a fifth rebase" begin
    g = pnw_rect_geom(1.0, 1.0); gl = DB.gl_tensor_rule(8)
    vr = 0.625 + 2.0^-48           # the upper end of the box [0.625, 0.625 + 2^-48] that is handed off
    T = pnw_targets([(0.0, vr, (0.0, 0.0, 1e-33), PNW_NOE)])
    L = pnw_walk(g, gl, gl, T, [1])[1]
    @test pnw_tiles(L, PNW_NOE)
    # the chain of right children [0, 2^-48] → … → [prevfloat(2^-48), 2^-48] (relative to 0.625) is rebased again
    @test any(b -> b.ov.t1 == 0.625 && b.ov.t2 == prevfloat(2.0^-48), L)
    @test all(b -> b.depth < 120, L)
    # the leaf at the target: its closure holds the foot (0, vr)
    @test any(b -> (r = pnw_rect(b); r[1] == 0 && r[3] <= pnw_q(vr) <= r[4]), L)
    # far deeper (a raised depth cap): more than four rebases of v, each term appended
    T = pnw_targets([(0.0, vr, (0.0, 0.0, 1e-90), PNW_NOE)])
    L = pnw_walk(g, gl, gl, T, [1]; max_depth = 360)[1]
    @test pnw_tiles(L, PNW_NOE)
    @test any(b -> pnw_nterms(b.ov) > 4, L)
    @test all(b -> b.depth < 360, L)
    @test any(b -> (r = pnw_rect(b); r[1] == 0 && r[3] <= pnw_q(vr) <= r[4]), L)
end

@testset "walk_origin_exact: the origin is the exact sum of its rebases' offsets, however deep (Codex 1, second half)" begin
    # deep walks (to 360 halvings) for targets h above the panel whose offset w has a part τ along it, below the ulp of
    # the foot: the walk zooms on vr + τ, rebasing v five or six times, and every leaf lies in its exact place, the terms
    # appended. (The old fold kept four terms, vr + fl(o - vr): exact in these walks, since o - vr fits 53 bits wherever
    # the target is resolved (eps |τ| below the boxes' width at the fold); a target nearer the panel than eps |τ| is not
    # resolved at all, the walk's precondition. Codex's case below breaks it.)
    g = pnw_rect_geom(1.0, 1.0); gl = DB.gl_tensor_rule(8)
    vr = 0.625 + 2.0^-48
    for (τ, h) in ((-3e-71, 1e-80), (-3e-76, 1e-85), (1e-80, 1e-90), (-3e-81 + 1e-96, 1e-90))
        T = pnw_targets([(0.0, vr, (0.0, τ, h), PNW_NOE)])
        L = pnw_walk(g, gl, gl, T, [1]; max_depth = 360)[1]
        @test pnw_tiles(L, PNW_NOE)
        @test any(b -> pnw_nterms(b.ov) > 4, L)                               # beyond four rebases
        @test any(b -> (r = pnw_rect(b); r[1] == 0 && r[3] <= pnw_q(vr) + pnw_q(τ) <= r[4]), L)   # the leaf at x
    end
    # the same through the constructor: targets 1e-60 and 1e-90 above the diagonal point (3/8, 3/8) of a rotated
    # polyhedron rectangle (the anchor-frame point (27/64, ε2, ε3) beside its normal (0, 2, -1)/√5: the foot exact, w's
    # part along the panel ~1e-9 h)
    P = pnw_poly(DB.BilinearQuad(PNW_C0, PNW_A, PNW_B, (0.0, 0.0, 0.0)), 0.0, 0.0, 1.0, 1.0, false, gl, gl)
    gp = DB._near_geom(P)
    for h in (1e-60, 1e-90)
        ur, vr, w = DB._near_point(P, gp, (27 / 64, Float64(2h / sqrt(big(5))), Float64(-h / sqrt(big(5))) * (1 + 2.0^-30)))
        @test (ur, vr) == (0.375, 0.375)
        @test DB._dot3(w, gp.a) != 0 || DB._dot3(w, gp.b) != 0
        T = DB._NearTargets([ur], [vr], reshape(collect(w), 3, 1), nothing, [(0, 0)], [PNW_NOE])
        L = pnw_walk(gp, gl, gl, T, [1]; max_depth = 360)[1]
        @test pnw_tiles(L, PNW_NOE)
        h == 1e-90 && @test any(b -> pnw_nterms(b.ou) > 4 || pnw_nterms(b.ov) > 4, L)   # beyond four rebases
    end
    # Codex's case: four positive terms whose difference from a foot is not a Float64 (o - 0.6 needs ~170 bits; the old
    # fold kept 0.6 + fl(o - 0.6) and was off by 8.7e-19, by 1.2e-34 from the foot 0.625), a fifth appended: the sum
    # exact, no term lost
    o = DB._Origin((0.625, 3 * 2.0^-60, 5 * 2.0^-115, 7 * 2.0^-170))
    a = 9 * 2.0^-225
    o5 = DB._origin_push(o, a)
    @test pnw_q(o5) == pnw_q(o) + pnw_q(a) && pnw_nterms(o5) == 5
    @test pnw_terms(o5)[1:5] == [0.625, 3 * 2.0^-60, 5 * 2.0^-115, 7 * 2.0^-170, a]
end

@testset "walk_depth_guard: [0, b] is never narrow; the depth cap within the origin's terms (Task 1.3 review minors)" begin
    # a direction [0, b] keeps its relative precision: no hand-off (whose rebase at a = 0 would change nothing, forever)
    @test !DB._narrow(DB._ORIGIN0, 0.0, nextfloat(0.0)) && !DB._narrow(DB._ORIGIN0, 0.0, 1e-322)
    @test DB._narrow(DB._ORIGIN0, 0.5, nextfloat(0.5)) && DB._narrow(DB._ORIGIN0, 2.0^-1000, nextfloat(2.0^-1000))
    # a rebase per 51 halvings at most, one hand-off: from an absolute root at depth 0, max_depth ≤ 407 fits 8 terms
    g = pnw_rect_geom(1.0, 1.0); gl = DB.gl_tensor_rule(8)
    T = pnw_targets([(0.5, 0.5, (0.0, 0.0, 1.0), PNW_NOE)])
    @test_throws ArgumentError pnw_walk(g, gl, gl, T, [1]; max_depth = 1100)
    @test_throws ArgumentError pnw_walk(g, gl, gl, T, [1]; max_depth = 408)
    @test length(pnw_walk(g, gl, gl, T, [1]; max_depth = 407)[1]) == length(pnw_walk(g, gl, gl, T, [1])[1])
    # a relative root counts its terms: four, then at most one at once (a > 0: it may be stuck already) and one per 51
    # halvings
    o4 = DB._Origin((0.625, 2.0^-60, 2.0^-110, 2.0^-160))
    root(a, depth) = DB._NearBox(1, 0.0, 0.5, 1, a, a + 2.0^-212, DB._ORIGIN0, o4, depth, 1)
    @test length(pnw_walk(g, gl, gl, T, Int[]; roots = [root(0.0, 0)], max_depth = 254)[1]) == 1
    @test_throws ArgumentError pnw_walk(g, gl, gl, T, Int[]; roots = [root(0.0, 0)], max_depth = 255)
    @test length(pnw_walk(g, gl, gl, T, Int[]; roots = [root(2.0^-213, 0)], max_depth = 203)[1]) == 1
    @test_throws ArgumentError pnw_walk(g, gl, gl, T, Int[]; roots = [root(2.0^-213, 0)], max_depth = 204)
    @test length(pnw_walk(g, gl, gl, T, Int[]; roots = [root(2.0^-213, 50)], max_depth = 253)[1]) == 1
    @test_throws ArgumentError pnw_walk(g, gl, gl, T, Int[]; roots = [root(2.0^-213, 50)], max_depth = 254)
    # the deepest walks the guard admits stay within the terms: targets at sub-ulp offsets beside v = 0.625 + 2^-48
    vr = 0.625 + 2.0^-48
    for (τ, w3) in ((0.0, 1e-90), (0.0, 1e-120), (1e-110, 1e-120), (-1e-100, 1e-115))
        L = pnw_walk(g, gl, gl, pnw_targets([(0.0, vr, (0.0, τ, w3), PNW_NOE)]), [1]; max_depth = 407)[1]
        @test pnw_tiles(L, PNW_NOE) && maximum(b -> pnw_nterms(b.ov), L) <= 8
    end
end

@testset "shared_side_verified: a residual line offset is dropped only on an exact common line" begin
    off = (0.1, 0.3, 0.7)
    tolf(P, g) = 1e-12 * (g.diam + norm(collect(P.anchor)))
    # the target of P built from node i of Pt, the target's own affine point, and the reconstructed point
    function target(P, Pt, i)
        g, gt = DB._near_geom(P), DB._near_geom(Pt)
        at = Pt.anchor .- P.anchor
        nv = length(Pt.rv.x); ut, vt = Pt.ru.x[(i - 1) ÷ nv + 1], Pt.rv.x[(i - 1) % nv + 1]
        ur, vr, w = DB._near_target(P, g, Pt, gt, at, ut, vt, at .+ (Pt isa TensorPanel ? DB.tensor_lpoint(Pt, ut, vt) : Pt.lpoints[i]))
        xt = at .+ pnw_y(gt, ut, vt)
        return (; ur, vr, w, xt, x = pnw_y(g, ur, vr) .+ w, wu = DB._step(gt, 0.0, vt, ut, 0.0), g, gt, at, ut, vt)
    end
    scale = 4.0                                                           # coordinates up to ~2: rounding ~ eps × 4

    # polyhedra: two independent cubes, rotated (no edge along an axis: the faces' versions of a side differ by rounding)
    # and translated, the second shifted by 1e-13 (every edge line 1e-13 from its twin of the same curve id, inside the
    # old line tolerance): the old construction snaps, the new keeps the offset
    V = reduce(hcat, [[x, y, z] for z in (-0.5, 0.5) for y in (-0.5, 0.5) for x in (-0.5, 0.5)])
    Q = Matrix(qr(reshape(collect(1.0:9.0) .^ 1.5 .+ [0.3, -1.1, 0.7, 2.0, 0.1, -0.4, 0.9, 1.3, -2.2], 3, 3)).Q)
    s = 1e-13 .* (1.0, 1.0, 1.0) ./ sqrt(3.0)
    g1, q1 = pnw_cube(V; tf = x -> Q * x .+ collect(off)); g2, q2 = pnw_cube(V; tf = x -> Q * x .+ collect(off .+ s))
    itf1, _, _ = polyhedron_mesh(g1, q1; nlev = 1, n_quad = 6, tol = 1e-8, corner = :gcq)
    itf2, _, _ = polyhedron_mesh(g2, q2; nlev = 1, n_quad = 6, tol = 1e-8, corner = :gcq)
    nchk = 0; nsnap = 0
    for (k, Pt) in enumerate(itf2.panels)
        Pt.kind == :edge || continue
        c = Pt.lmap.side_curves[1]
        for P in itf1.panels
            (c in P.lmap.side_curves && P.normals[1] != itf1.panels[k].normals[1]) || continue
            i = 1                                                          # the node nearest the side u = 0
            tg = target(P, Pt, i)
            @test norm(tg.x .- tg.xt) <= 2 * eps() * scale                # the target where it is
            gf, gtf = DB._flat_geom(P), DB._flat_geom(Pt)
            o = DB._flat_target(gf, Pt, gtf, Pt.anchor .- P.anchor, tg.ut, tg.vt, Pt.lpoints[i], tolf(P, gf))
            nsnap += norm(DB._flat_step(gf, 0.0, 0.0, o[1], o[2]) .+ gf.o .+ o[3] .- tg.xt) > 1e-14   # the old one snapped
            nchk += 1
        end
    end
    @test nchk > 0 && nsnap > 0                                            # the old construction moved some by 8e-14

    # polyhedron: a side shared by two faces of one geometry is located, the residual kept (w = wu + f - y(ur, vr),
    # formed error-free: y(ur, vr) + w is the node by Pt's map, exactly but for the rounding of w)
    nloc = 0; nres = 0
    for Pt in itf1.panels, P in itf1.panels
        (Pt.kind == :edge && P !== Pt) || continue
        c = Pt.lmap.side_curves[1]
        j = findfirst(==(c), P.lmap.side_curves)
        (c != 0 && j !== nothing && P.normals[1] != Pt.normals[1]) || continue
        for i in 1:length(Pt.rv.x)                                         # the nodes of the first GCQ column
            tg = target(P, Pt, i)
            @test (j == 1 ? tg.ur == 0 : j == 2 ? tg.vr == 0 : j == 3 ? tg.ur == 1 : tg.vr == 1)
            f = tg.at .+ tg.gt.o .+ tg.vt .* tg.gt.b
            r = f .- pnw_y(tg.g, tg.ur, tg.vr)
            @test norm(tg.w .- tg.wu .- r) <= 4 * eps() * scale             # the residual in w
            @test norm(r) <= 4 * eps() * scale                                # the side located is the shared one
            @test norm(tg.x .- tg.xt) <= 2 * eps() * scale
            node = pnw_big(tg.at) .+ pnw_ybig(tg.gt, tg.ut, tg.vt)
            @test norm(pnw_ybig(tg.g, tg.ur, tg.vr) .+ pnw_big(tg.w) .- node) <= 2 * eps() * norm(tg.w) + 16 * eps()^2 * scale
            nloc += 1; nres += any(!=(0), r)
        end
    end
    @test nloc > 0 && nres > 0                                             # residuals of rounding exist, and are kept

    # TensorPanels of a translated box edge along x at (y0, z0): a coarse panel P on the face z = z0 and a fine one
    # Pt on y = y0 holding part of P's side (lengths not powers of two: the panels' versions of a foot differ by
    # rounding): one exact line, in both orders the residual across it dropped (w = the target's own step plus the
    # residual along the line, the rounding of the foot's λ, kept: the node exactly); a twin of Pt shifted 1e-13 off the
    # line keeps it all
    gq = pnw_gcq(); gl = DB.gl_tensor_rule(6)
    c = (off[1] - 0.5, off[2] + 0.5, off[3] + 0.5)
    P = TensorPanel((0.0, 0.0, 1.0), c, (0.0, 0.0, 0.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), 0.25, 0.7, gq, gl, :edge, 1)
    Pt = TensorPanel((0.0, 1.0, 0.0), c, (0.2, 0.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0), 0.125, 0.3, gq, gl, :edge, 2)
    Ps = TensorPanel((0.0, 1.0, 0.0), c .+ (0.0, 1e-13, 0.0), (0.2, 0.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0), 0.125, 0.3,
                     gq, gl, :edge, 3)
    for (S, Tp) in ((P, Pt), (Pt, P))
        nal = 0
        for i in 1:length(Tp.rv.x)
            tg = target(S, Tp, i)
            @test tg.ur == 0 && tg.w[2] == tg.wu[2] && tg.w[3] == tg.wu[3]   # on S's side u = 0, nothing across the line
            @test norm(tg.x .- tg.xt) <= 2 * eps() * scale
            node = pnw_big(tg.at) .+ pnw_ybig(tg.gt, tg.ut, tg.vt)
            @test norm(pnw_ybig(tg.g, tg.ur, tg.vr) .+ pnw_big(tg.w) .- node) <= 2 * eps() * norm(tg.w) + 16 * eps()^2 * scale
            nal += tg.w[1] != tg.wu[1]
        end
        @test nal > 0                                                      # residuals along the line exist, and are kept
    end
    for i in 1:length(Ps.rv.x)
        tg = target(P, Ps, i)
        @test tg.ur == 0 && tg.w != tg.wu                                 # located, but kept: not one line
        @test norm(tg.x .- tg.xt) <= 2 * eps() * scale
        @test abs(tg.w[2] - 1e-13) <= 1e-15                                # the 1e-13 is in the target's offset
    end
    # the rows of the public builder against _near_row_ref on these geometries need the builder (Task 3.2, rerun there)
    @test_skip false
end

@testset "near_point_local_foot: a polyhedron panel's target gets a foot beside it, x = y(foot) + w to rounding of w" begin
    gl = DB.gl_tensor_rule(6)
    # a rotated, translated rectangle, and a bilinear quadrilateral's sub-rectangle swapped (as an edge panel's)
    Pr = pnw_poly(DB.BilinearQuad(PNW_C0, PNW_A, PNW_B, (0.0, 0.0, 0.0)), 0.0, 0.0, 1.0, 1.0, false, gl, gl)
    Pb = pnw_poly(DB.BilinearQuad(PNW_C0, PNW_A, PNW_B, (0.05, -0.03, 0.02)), 0.25, 0.5, 0.5, 0.5, true, gl, gl)
    for P in (Pr, Pb)
        g = DB._near_geom(P)
        # the unit in-plane direction out of the side u = 1 (v = 1): y_u (y_v) less its part along y_v (y_u)
        tang(t, e) = (t = collect(t); e = normalize(collect(e)); Tuple(normalize(t .- dot(t, e) .* e)))
        outu(u, v) = tang(g.a .+ v .* g.c, g.b .+ u .* g.c); outv(u, v) = tang(g.b .+ u .* g.c, g.a .+ v .* g.c)
        specs = Tuple{Float64, Float64, NTuple{3, Float64}}[]
        for h in (1e-3, 1e-12, 1e-17, -1e-12)
            push!(specs, (0.3, 0.7, h .* pnw_n(g, 0.3, 0.7)))                                   # above the interior
            push!(specs, (1.0, 0.4, abs(h) .* outu(1.0, 0.4) .+ h .* pnw_n(g, 1.0, 0.4)))      # beside the side u = 1
            push!(specs, (1.0, 1.0, abs(h) .* (outu(1.0, 1.0) .+ outv(1.0, 1.0)) .+ h .* pnw_n(g, 1.0, 1.0)))  # past a corner
        end
        push!(specs, (0.5, 0.5, 3.0 .* pnw_n(g, 0.5, 0.5)))                                     # far
        for (u0, v0, off) in specs
            x = pnw_y(g, u0, v0) .+ off
            ur, vr, w = DB._near_point(P, g, x)
            @test 0 <= ur <= 1 && 0 <= vr <= 1
            @test norm(pnw_ybig(g, ur, vr) .+ pnw_big(w) .- pnw_big(x)) <= 2 * eps() * norm(w) + 16 * eps()^2 * norm(x)
            @test norm(w) <= 1.01 * norm(off) + 4 * eps() * norm(x)                             # beside it
        end
    end
end

@testset "near_target_shared_corner: a node near a shared corner is placed beside it, its offset along the side kept" begin
    gq = pnw_gcq(); gl = DB.gl_tensor_rule(6)
    # P the rectangle A × B at C0, its side u = 0 (C0 + v B) on curve 7; Pt the face along C3 through that side, anchored
    # at the side's far end C0 + B (u along C3, a GCQ direction; v along -B): Pt's corner (0, 0) is P's corner (0, 1)
    P = pnw_poly(DB.BilinearQuad(PNW_C0, PNW_A, PNW_B, (0.0, 0.0, 0.0)), 0.0, 0.0, 1.0, 1.0, false, gq, gl; c1 = 7)
    Pt = pnw_poly(DB.BilinearQuad(PNW_C0 .+ PNW_B, PNW_C3, .-PNW_B, (0.0, 0.0, 0.0)), 0.0, 0.0, 1.0, 1.0, false, gq, gl; c1 = 7)
    g, gt = DB._near_geom(P), DB._near_geom(Pt)
    at = Pt.anchor .- P.anchor
    @test at == PNW_B                                                       # (exact: dyadic)
    LB, LC = norm(collect(PNW_B)), norm(collect(PNW_C3))
    for (ut, vt) in ((1e-20, 1e-20), (1e-17, 1e-20), (1e-20, 1e-12), (2e-17, 3e-17), (1e-12, 0.5), (1e-20, 0.5),
                     (1e-17, 1 - 2.0^-30), (0.3, 1e-17))
        node = pnw_big(at) .+ pnw_ybig(gt, ut, vt)                          # the node by Pt's map, exactly
        ur, vr, w = DB._near_target(P, g, Pt, gt, at, ut, vt, Tuple(Float64.(node)))
        @test ur == 0                                                       # on P's side u = 0
        @test norm(pnw_ybig(g, ur, vr) .+ pnw_big(w) .- node) <= 2 * eps() * norm(w) + 16 * eps()^2 * norm(node)
        # beside it: w the node's step from its own side, and its offset along the side when within the ulp of 1 - vt
        # of P's corner (0, 1), the foot
        @test norm(w) <= ut * LC * (1 + 1e-12) + (vt < 1e-12 ? vt * LB * (1 + 1e-12) : 0.0) + 2 * eps() * LB
    end
end

@testset "walk_rows_match_planar: the planar leaf rule on the new walk gives the planar rows (transitional, Task 2.2)" begin
    V = reduce(hcat, [[x, y, z] for z in (-0.5, 0.5) for y in (-0.5, 0.5) for x in (-0.5, 0.5)])
    gm, quads = pnw_cube(V)
    itf, _, _ = polyhedron_mesh(gm, quads; nlev = 2, n_quad = 8, tol = 1e-10, corner = :gcq)
    ps = itf.panels; np = length(ps)
    # the panels of one face corner (its quadrilateral: edge, swapped edge, GL × GL and corner panels), all their targets
    own = 1:length(polyhedron_quad_rects(2))
    q = DB.PlanarProductNearQuad(symmetry = false)
    offs = cumsum([0; [DB.num_points(P) for P in ps]])
    owner = zeros(Int, offs[end]); loc = zeros(Int, offs[end])
    for (k, P) in enumerate(ps), i in 1:DB.num_points(P)
        owner[offs[k] + i] = k; loc[offs[k] + i] = i
    end
    X = reduce(hcat, [collect(y) for P in ps for y in P.points])
    Nrm = reduce(hcat, [collect(n) for P in ps for n in P.normals])
    gs = DB._flat_geom.(ps); cells = fill((0, 0), offs[end])
    worst = 0.0; ncmp = 0; nhand = 0
    for k in own
        P = ps[k]; gf = gs[k]; nP = collect(P.normals[1])
        # Dᵀ near targets off the panel's plane, within η diameters of one of its nodes
        ts = [t for t in axes(X, 2) if owner[t] != k && abs(dot(nP, X[:, t] .- collect(P.points[1]))) > 1e-10 &&
                                       any(y -> norm(X[:, t] .- collect(y)) <= q.η * gf.diam, P.points)]
        isempty(ts) && continue
        for ch in Iterators.partition(ts, 64)
            Tf = DB._pn_targets(ps, gs, k, collect(ch), owner, loc, Nrm, cells, :dt)
            Rp = DB._flat_rows(P, gf, Tf, q)
            nt = length(ch); nu, nv = size(P.ru.P, 2), size(P.rv.P, 2)
            R = zeros(nu, nt, nv); hand = falses(nt)
            tu, tv = DB._tensor_near_tables(P.ru), DB._tensor_near_tables(P.rv)
            ex = DB._flat_cluster_rules(P, tu, tv, q.endpoint_rule); wsf = DB._FlatWS(P.ru, P.rv)
            T = DB._NearTargets(Tf.ur, Tf.vr, Tf.w, Tf.nrm, Tf.cell, fill(PNW_NOE, nt))
            g = DB._AffineGeom(gf.o, gf.a, gf.b, gf.c, gf.diam)
            DB._near_walk!(g, P.ru, P.rv, T, DB._NearWS(), collect(1:nt), DB._near_roots(P.ru, P.rv);
                           η_leaf = q.η_leaf, max_depth = q.max_depth) do b, far
                b.ref != 0 && (hand[far] .= true; return)
                DB._flat_leaf!(R, P, gf, tu, tv, ex, wsf, Tf, b.ku, b.ua, b.ub, b.kv, b.va, b.vb, far)
            end
            Rm = reshape(permutedims(R, (2, 3, 1)), nt, nu * nv)
            for t in 1:nt
                hand[t] && (nhand += 1; continue)
                worst = max(worst, maximum(abs, Rm[t, :] .- Rp[t, :]) / sum(abs, Rp[t, :]))
                ncmp += 1
            end
        end
    end
    @test ncmp > 500 && nhand <= ncmp ÷ 100
    @test worst <= 1e-14
end

@testset "near_reference_independent: the reference sees an error in the package's barycentric path" begin
    # One barycentric weight of a GL(8) rule off by 1e-6 (its own P: its own near tables, built with it): the package's
    # basis between the nodes (_barycentric! through bw, in every leaf map and moment) is then a rational interpolant off
    # the Lagrange polynomial, and so are its rows; the reference evaluates the basis from the nodes alone. Intact, the
    # two agree to the rows' bound
    gl = DB.gl_tensor_rule(8)
    sl(d) = 1 / (4π * norm(d))
    for corrupt in (false, true)
        r = DB.TensorRule1D(gl.x, gl.w, gl.segs, gl.z0, gl.wz, copy(gl.P), gl.pw)
        corrupt && (r.bw[3] *= 1 + 1e-6)
        P = TensorPanel((0.0, 0.0, 1.0), (0.1, 0.3, 0.7), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.5, 0.25, r, r, :gl, 1)
        u, v, h = 0.3, 0.6, 0.01                                          # (the panel's frame is the axes)
        T = DB._NearTargets([u], [v], reshape([0.0, 0.0, h], 3, 1), nothing)
        R = DB._near_rows!(zeros(8, 1, 8), DB._near_geom(P), r, r, T, DB._NearWS(), Val(:sl))
        ref = _near_row_ref(sl, P, P.o .+ (u * P.Lu, v * P.Lv, h))
        card = maximum(abs, vec(permutedims(R[:, 1, :])) .- ref) / sum(abs, ref)
        corrupt ? (@test card > 1e-9) : (@test card <= 1e-13)
    end
end

@testset "near_reference_converged: _near_row_ref in η and leaf order, against BigFloat closed forms" begin
    run_full = get(ENV, "BI_RUN_FULL_TESTS", "0") == "1"
    nx = normalize([0.3, -0.5, 0.8])
    sl(d) = 1 / (4π * norm(d)); dt(d) = -dot(nx, d) / (4π * norm(d)^3)     # n·∇ 1/(4π r), the closed forms' sign
    card(a, b) = maximum(abs, a .- b) / sum(abs, b)
    # a GL × GL rectangle at a non-dyadic position (rows of densities 1, u, v exact in its span), and GCQ × GL
    # rectangles with the weights s^p, p = -0.6, -0.9 (the edge at u = 0)
    gl = DB.gl_tensor_rule(8)
    rect(ru, Lu, Lv) = TensorPanel((0.0, 0.0, 1.0), (0.1, 0.3, 0.7), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), Lu, Lv,
                                   ru, gl, DB.is_gcq(ru) ? :edge : :gl, 1)
    Pg = rect(gl, 0.5, 0.25)
    # targets in the panel's frame (ξ, η, ζ): above the middle, near the edge u = 0, close above the interior, beside,
    # 1e-12 above the interior (default; with BI_RUN_FULL_TESTS also 1e-7 … 1e-10 from the edge and the panel, each
    # case ≲ 1.5 s)
    tg = [(0.2, 0.1, 0.15), (1e-4, 0.13, 2e-4), (0.31, 0.17, 1e-6), (-0.05, 0.3, 0.02), (0.25, 0.125, 1e-12)]
    full_tg = [(1e-7, 0.12, 1e-7), (0.25, 0.125, 1e-10), (1e-9, 0.1, 1e-9), (0.6, -0.1, 1e-3)]
    for x in (run_full ? [tg; full_tg] : tg)
        xl = Pg.o .+ x                                     # eu, ev, normal = the axes
        for kern in (sl, dt)
            r6 = _near_row_ref(kern, Pg, xl; η = 6.0); r12 = _near_row_ref(kern, Pg, xl; η = 12.0)
            r24 = _near_row_ref(kern, Pg, xl; η = 6.0, M = 24)
            @test card(r12, r6) <= 1e-14 && card(r24, r6) <= 1e-14
            for σ in (:one, :u, :v)
                s = [σ == :one ? 1.0 : σ == :u ? u : v for u in gl.x for v in gl.x]
                ref = kern === sl ? rect_sl_big(x, Pg.Lu, Pg.Lv, σ) : sum(nx .* collect(rect_dt_big(x, Pg.Lu, Pg.Lv, σ)))
                @test abs(dot(r6, s) - ref) / sum(abs, r6 .* s) <= 1e-14
            end
        end
    end
    for p in (-0.6, -0.9)
        ru = pnw_wrule(p, 1e-10)
        Pw = rect(ru, 0.25, 0.5)
        wtg = [(0.1, 0.2, 0.05), (1e-3, 0.3, 1e-3), (1e-6, 0.3, 1e-6)]
        run_full && append!(wtg, [(-1e-4, 0.25, 1e-5), (0.05, 0.25, 1e-8), (0.3, -0.01, 0.01)])
        for x in wtg
            xl = Pw.o .+ x
            for kern in (sl, dt)
                r6 = _near_row_ref(kern, Pw, xl; η = 6.0); r12 = _near_row_ref(kern, Pw, xl; η = 12.0)
                r24 = _near_row_ref(kern, Pw, xl; η = 6.0, M = 24)
                @test card(r12, r6) <= 1e-14 && card(r24, r6) <= 1e-14
            end
            # the densities u^p and u^p v: the smooth factor 1 at the fine nodes, v = the GL nodes
            F = _near_row_ref_fine(sl, Pw, xl; η = 6.0)
            for qv in (0, 1)
                fv = qv == 0 ? ones(length(gl.x)) : gl.x
                ref = weighted_sl_big(x, Pw.Lu, Pw.Lv, p; q = qv)
                @test abs(sum(F * fv) - ref) / sum(abs.(F) * fv) <= 1e-14
            end
        end
    end
end
