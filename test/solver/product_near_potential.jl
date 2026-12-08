# Potentials on the one near builder [R2-4]: GCQPotential's TensorPanel and flat CurvedPanel (polyhedron) methods
# (src/solver/backends.jl), near_potential_blocks and the build in the order of a matched build (src/solver/near_blocks.jl:
# the targets snapped, the far operator at the snapped coordinates, its policy, then the blocks), potential_tensor and
# the planar potentials as its wrappers. The configuration; the owners' two frames; SCTL's element-local self rows of
# a shared coordinate whatever the order of its owners; the integrated rows of the snapping (shared coordinates, rounding
# aliases) on TensorPanel and polyhedron interfaces; the absolute accuracy against closed forms (rect_sl_big,
# weighted_sl_big, the polygon's) off the surface, on it inside a weighted edge segment and at its endpoint; the direct
# and the FMM3D far sums; the planar call forms; the differences from the baseline's potentials (reported, not asserted
# [R4-7]; the real nearbase is compared outside the suite: results/polyhedra3d/110_near_quad_throughput/t42/). Absorbs
# gcq_batched_potential.jl.
using DielectricBIE
import DielectricBIE as DB
using LinearAlgebra, SparseArrays, Random
using Test
using SCTL                                    # the GL×GL panels' blocks (gl = :sctl), SCTLFarField
include(joinpath(@__DIR__, "..", "kernel", "near_reference.jl"))   # rect_sl_big, weighted_sl_big, _near_row_ref
include("near_baseline_refs.jl")                                     # ref_snap_to_gl_nodes, ref_gcq_potential_tensor

# ---- helpers ----

# an interface of the panels (ε 2 inside, 1 outside)
pp_itf(ps) = DB.DielectricInterface{eltype(ps), Float64}(ps, fill(2.0, length(ps)), fill(1.0, length(ps)))
# a rule of nz-point Gauss-Legendre segments, the node values the fine values (P = I), the density's factor s^pw
function pp_rule(segs; nz = 14, pw = 0.0)
    z0, wz = DB.gausslegendre(nz)
    x = reduce(vcat, [sa .+ (sb - sa) .* (1 .+ z0) ./ 2 for (sa, sb) in segs])
    w = reduce(vcat, [(sb - sa) / 2 .* wz for (sa, sb) in segs])
    return DB.TensorRule1D(x, w, segs, z0, wz, Matrix(1.0I, length(x), length(x)), pw)
end
pp_dyadic(K) = vcat([(0.0, 2.0^-K)], [(2.0^-k, 2.0^(1 - k)) for k in K:-1:1])
# the rectangle [0, A] × [0, B] of the plane z = 0 (rect_sl_big's) as a TensorPanel, its rules ru, rv
pp_rect(ru, rv, A, B; kind = :edge) =
    TensorPanel((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), A, B, ru, rv, kind, 1)
# the box of the absorbed tests (n_quad 3: GL panels proxies of order 4; n_quad 4: their own SCTL elements)
pp_box(nq) = single_dielectric_box3d_gcq(1.0, 1.0, 1.0, 10.0, 1.0; nlev = 1, n_quad = nq,
                                         rule = edge_gcq_rule(10.0, 1.0; tol = 1e-4))
# a TensorPanel with the given points (and weights): a copy of P whose anchor and local origin split the same
# position differently (its SCTL element, P.anchor + its local map, is the same surface rounded otherwise)
pp_resplit(P, d, points) = (Q = TensorPanel(P.normal, P.anchor .+ d, P.o .- d, P.eu, P.ev, P.Lu, P.Lv, P.ru, P.rv, P.kind,
                                            P.plane);
                            TensorPanel{Float64}(Q.normal, Q.corners, Q.is_edge, Q.kind, Q.anchor, Q.o, Q.eu, Q.ev, Q.Lu,
                                                 Q.Lv, Q.ru, Q.rv, Q.plane, points, Q.weights))
# SCTL's element nodes of a panel that is its own element (order p)
function pp_elem_nodes(P, p)
    ext = Base.get_extension(DielectricBIE, :DielectricBIESCTLExt)
    el = QuadElemList(p, 1) do e, u, v
        ext._panel_param(P)[1](u, v)
    end
    X = Matrix{Float64}(first(node_coord(el))); close(el)
    return X
end
# ∫_c dA / (4π |x - y|) over the flat convex polygon c (corners in order) at x, in BigFloat (planar_near_rows.jl's
# sp_polygon_sl: the edges' h ln((ℓ⁺ + R⁺) / (ℓ⁻ + R⁻)) less |d| Ω)
function pp_polygon_sl(c, x)
    setprecision(BigFloat, 256) do
        c = [big.(collect(v)) for v in c]; x = big.(collect(x))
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
        return Float64((s - abs(d) * abs(Ω)) / (4 * big(π)))
    end
end
# the octahedron of the planar tests (GCQ edges and corners, flat CurvedPanels with bilinear maps)
function pp_octahedron(; nlev = 1, n_quad = 6, tol = 1e-12)
    V = [1.0 -1.0 0.0 0.0 0.0 0.0; 0.0 0.0 1.0 -1.0 0.0 0.0; 0.0 0.0 0.0 0.0 1.0 -1.0]
    F0, _ = orient_outward(V, reduce(hcat, [(i == 1 ? 1 : -1) * (j == 3 ? 1 : -1) * (k == 5 ? 1 : -1) > 0 ? [i, j, k] : [i, k, j]
                                            for i in (1, 2), j in (3, 4), k in (5, 6)]))
    patches, quads = polyhedron_patches(V, F0; eps_in = 2.0)
    itf, _, _ = polyhedron_mesh(CurvedGeometry(patches), quads; nlev, n_quad, tol, corner = :gcq)
    return itf
end
const PP_NR0 = DB._NodeRulePolicy(0.0)
pp_okey(ow) = [(o.panel, o.node) for o in ow]

# ---- the configuration and the order of a build ----

@testset "pot_config: GCQPotential's fields; near_potential_blocks in the order of a matched build" begin
    ev = GCQPotential()
    @test (ev.quad_tol, ev.η_gcq, ev.gcq_far, ev.gl, ev.scope, ev.admission, ev.assume_flat) ==
          (1e-12, 2.0, :max, :sctl, :all, :tensor, false)
    @test ev.far isa FMM3DFarField && ev.far.tol == 1e-12
    @test GCQPotential(far = :direct).far === :direct
    @test GCQPotential(far = SCTLFarField(tol = 1e-11)).far isa SCTLFarField
    for kw in ((far = :fmm,), (scope = :some,), (gl = :none,), (admission = :curved,), (gcq_far = :nearest,),
               (quad_tol = 0.0,), (η_gcq = -1.0,))
        @test_throws ArgumentError GCQPotential(; kw...)
    end
    # the runtime fine-grid fallback of tensor_near_row is gone (its rules without clusters walk from one root per
    # fine segment: laplace3d_tensor_near_row.jl)
    @test !isdefined(DB, :_tensor_near_row_fine)

    # near_potential_blocks: the targets snapped (_snap_targets, the scope's panels), their owners, per source panel its
    # sorted near targets and its block; the blocks are those of the far operator built at the snapped coordinates
    itf = pp_box(4)
    X, Nn = DB._interface_targets_normals(itf); X = Matrix{Float64}(X); Nn = Matrix{Float64}(Nn)
    T = hcat(X[:, 1:97:end] .+ 1e-15 .* Nn[:, 1:97:end], X[:, 3:101:end] .+ 1e-3 .* Nn[:, 3:101:end], [0.3, -0.2, 0.9])
    for sc in (:all, :gl, :none)
        q = GCQPotential(far = :direct, scope = sc)
        Xs, owners, tsl, blocks = DB.near_potential_blocks(itf, T; q)
        @test (Xs, owners) == DB._snap_targets(itf.panels, sc, T)
        @test length(tsl) == length(blocks) == length(itf.panels)
        @test all(k -> issorted(tsl[k]; lt = <=) && size(blocks[k]) == (length(tsl[k]), DB.num_points(itf.panels[k])),
                  eachindex(tsl))
        sc === :all && @test count(!isempty, owners) == length(1:97:size(X, 2))      # every 1e-15 target snapped
    end
    # the far operator and its pair decision, built together at the targets: FMM3D matched (rcut 2^-54 × the extent of
    # the nodes and the targets: FMM3D's box holds both), SCTL's PVFMM and the direct sum rcut 0; the blocks subtract the
    # node rule under that decision
    Xs, owners, _, _ = DB.near_potential_blocks(itf, T; q = GCQPotential())
    box = maximum(maximum(hcat(X, Xs); dims = 2) .- minimum(hcat(X, Xs); dims = 2))
    for (far, rc) in ((FMM3DFarField(1e-13), 2.0^-54 * box), (SCTLFarField(tol = 1e-12), 0.0), (:direct, 0.0))
        F, pol = DB._matched_pottrg_far(far, itf, Xs)
        @test size(F) == (size(Xs, 2), DB.num_points(itf)) && pol.rcut == rc
        p = DB._near_potential(itf, T, GCQPotential(; far))
        @test p.policy.rcut == rc && p.Xs == Xs
    end
    # no targets: an empty operator
    @test isempty(potential_operator(GCQPotential(), itf, zeros(3, 0)) * randn(DB.num_points(itf)))
    # CurvedPanels under admission = :tensor are the curved engine's (potential_operator routes them there):
    # near_potential_blocks, the builder's near part, refuses them rather than give other rows than the operator uses;
    # and that engine's FMM3D far sum is unmatched, so it refuses a `close` it would ignore
    oct = pp_octahedron(nlev = 0, n_quad = 4, tol = 1e-8)
    To = reshape([0.2, 0.3, 1.1], 3, 1)
    @test_throws "curved engine" DB.near_potential_blocks(oct, To; q = GCQPotential())
    @test size(DB.near_potential_blocks(oct, To; q = GCQPotential(admission = :planar, gl = :product))[1]) == (3, 1)
    @test_throws "close = 0 only" potential_operator(GCQPotential(far = FMM3DFarField(1e-12; close = 1e-3)), oct, To)
end

@testset "pot_owner_frames: an owner's anchor-frame coordinates and its element copy are two fields" begin
    # Task 4.1 put the element-local copy of a snapping with `node` (SCTLPotential's element nodes) into local_x, which the
    # builder reads in the panel's anchor frame. The copy is its own field now (elem_x, absolute): local_x is always
    # _owner_of's, so owners from a snapping with `node` give the builder the blocks of those without, and
    # _owner_elem_coords the copies (the stored node where there is none)
    g = DB.gl_tensor_rule(4)
    P = TensorPanel((0.0, 0.0, 1.0), (0.3, 0.1, 0.0), (0.013, 0.027, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.5, 0.4, g, g,
                    :gl, 1)
    Q = TensorPanel((0.0, 0.0, 1.0), (0.8, 0.1, 0.0), (0.013, 0.027, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.5, 0.4, g, g,
                    :gl, 1)
    itf = pp_itf([P, Q])
    cp(k, j) = (y = itf.panels[k].points[j]; (nextfloat(y[1]), y[2], prevfloat(y[3] + 1.0) - 1.0))
    T = hcat(collect(P.points[7]), collect(P.points[7]) .+ [0.0, 0.0, 1e-3], collect(Q.points[5]), [0.6, 0.3, 0.05])
    Xs, o1 = DB._snap_targets(itf.panels, :all, T)
    _, o2 = DB._snap_targets(itf.panels, :all, T; node = cp)
    @test [[o.local_x for o in ow] for ow in o2] == [[o.local_x for o in ow] for ow in o1]
    @test o1[1][1] == DB._owner_of(P, 1, 7, 4) && o1[1][1].elem_x == P.points[7] && o1[1][1].local_x == DB.tensor_lpoint(P, g.x[2], g.x[3])
    @test o2[1][1].elem_x == cp(1, 7) != P.points[7] && o2[3][1].elem_x == cp(2, 5)
    @test DB._owner_elem_coords(Xs, o2) == hcat(collect(cp(1, 7)), Xs[:, 2], collect(cp(2, 5)), Xs[:, 4])
    @test DB._owner_elem_coords(Xs, o1) == Xs
    q = GCQNearQuad(gl = :product, reuse = false)
    t1, b1, _ = DB._near_panel_blocks(itf, :sl, Xs, nothing, o1; q, policy = PP_NR0)
    t2, b2, _ = DB._near_panel_blocks(itf, :sl, Xs, nothing, o2; q, policy = PP_NR0)
    @test t1 == t2 && b1 == b2 && all(isfinite, b1[1]) && 1 in t1[1]
end

# ---- SCTL's element-local self rows of a shared coordinate ----

@testset "pot_sctl_owner_order: each element its own copy of a shared node, whatever the owners' order" begin
    # Two GL(4) × GL(4) TensorPanels (each its own SCTL element of order 4) over one square, with the same stored nodes
    # but their maps split differently between anchor and local origin, so that SCTL's element nodes (anchor + map at
    # SCTL's parameters) differ between them by rounding. A target on a stored node owns a node of both; SCTL gives its
    # Duffy self row only to a target equal to the element's node, so each element must get its own copy (the shared
    # coordinate was the last owner's: the other element's row was its off-node rule ~1e-16 from the node, a few % of
    # the row off). The node rule is formed at the common coordinate, both coincident nodes skipped.
    g = DB.gl_tensor_rule(4)
    A = TensorPanel((0.0, 0.0, 1.0), (0.3, 0.1, 0.7), (0.013, 0.027, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.5, 0.4, g, g,
                    :gl, 1)
    B = pp_resplit(A, (0.1, 0.1, 0.1), A.points)           # (4 of its 16 element nodes then differ from A's)
    itf = pp_itf([A, B])
    XA, XB = pp_elem_nodes(A, 4), pp_elem_nodes(B, 4)
    diff = [j for j in 1:16 if XA[:, j] != XB[:, j]]
    @test !isempty(diff)                                   # the two elements' copies of some nodes differ
    T = hcat(reduce(hcat, collect.(A.points)), [0.55, 0.3, 0.9])
    Xs, owners = DB._snap_targets(itf.panels, :all, T)
    @test Xs == T && all(t -> pp_okey(owners[t]) == [(1, t), (2, t)], 1:16)
    tol = 1e-10
    blk(ow, src) = DB._sctl_gl_blocks(itf, src, :sl, Xs, nothing, ow; tol, policy = PP_NR0)
    t12, b12 = blk(owners, [1, 2])
    t21, b21 = blk([reverse(ow) for ow in owners], [1, 2])
    @test t12 == t21 && b12 == b21                       # the owners' order does not matter
    # each element's rows at its own nodes: SCTL's Duffy self row of that element (S, from the element's own list) less
    # the node rule without the coincident nodes, as with the element's owner alone
    q = ElemQuadrature(Laplace3D_FxU())
    for (k, P) in enumerate((A, B))
        el = QuadElemList(4, 1) do e, u, v
            Base.get_extension(DielectricBIE, :DielectricBIESCTLExt)._panel_param(P)[1](u, v)
        end
        S = self_matrices(q, el; tol)[:, :, 1]; close(el)
        nr = [i == j ? 0.0 : P.weights[j] / (4π * norm(collect(P.points[i] .- P.points[j]))) for i in 1:16, j in 1:16]
        rows = b12[k][1:16, :]
        @test t12[k][1:16] == 1:16
        @test maximum(abs, rows .- (S .- nr)) <= 1e-13 * maximum(abs, S)
        tk, bk = blk([filter(o -> o.panel == k, ow) for ow in owners], [k])
        @test tk[k] == t12[k] && maximum(abs, bk[k] .- b12[k]) <= 1e-13 * maximum(abs, S)
    end
    close(q)
    # the public potentials at the shared nodes: finite, the same through GCQPotential's SCTL blocks either way
    σ = [cos(3y[1]) + y[2] for P in (A, B) for y in P.points]
    u = potential_operator(GCQPotential(far = :direct), itf, T) * σ
    @test all(isfinite, u)

    # sctl_gl_potential_corrections finds its owners by _snap_targets, whose radius is the mesh's, max(1e-13 × the
    # panel's size, 2^-48 × the nodes' extent), whatever other targets it is given (R-ll): a target 2e-14 off node 10
    # (below 1e-13 × the panel's size) lies on it and gets SCTL's self row of the element (the node rule at the target
    # as given), alone and beside a far target; one 1.8e-12 off it (below 2^-48 × the extent of the nodes and that far
    # target, the floor that was the batch's: Codex P4 1(a)) does not lie on it, alone or beside it, and its rows are
    # the same either way
    box = DB.single_dielectric_box3d(1.2, 0.8, 0.6, 8, 0.4, 4.0, 1.0, Float64)
    P1 = box.panels[1]; X1 = reduce(hcat, collect.(P1.points)); n1 = size(X1, 2)
    far = [1000.0, 0.1, 0.2]
    @test 2e-14 < 1e-13 * DB._gl_diam(P1) < 2.0^-49 * 1000 < 2.0^-48 * 1000
    el = QuadElemList(8, 1) do e, u, v
        Base.get_extension(DielectricBIE, :DielectricBIESCTLExt)._panel_param(P1)[1](u, v)
    end
    q = ElemQuadrature(Laplace3D_FxU()); S = self_matrices(q, el; tol)[:, :, 1]; close(el); close(q)
    cols = panel_column_ranges(box)[1]
    for δ in (2e-14, 2.0^-49 * 1000)
        xq = X1[:, 10] .+ δ .* collect(P1.normal)
        on = δ < 1e-13 * DB._gl_diam(P1)
        @test pp_okey.(DB._snap_targets(box.panels, :all, hcat(xq, far); eligible = [1])[2]) ==
              [on ? [(1, 10)] : NTuple{2, Int}[], NTuple{2, Int}[]]
        Ca = sctl_gl_potential_corrections(box, [1], reshape(xq, 3, 1); tol)
        Cq = sctl_gl_potential_corrections(box, [1], hcat(xq, far); tol)
        @test Ca[1, :] == Cq[1, :]
        on || continue
        nr = [P1.weights[j] / (4π * norm(xq .- X1[:, j])) for j in 1:n1]
        # (the node rule's term of node 10 itself, w / (4π δ), cancels the far sum's at the same target: its rounding
        # aside, the row is the element's self row)
        @test all(j -> abs(Cq[1, cols[j]] - (S[10, j] - nr[j])) <= 1e-12 * maximum(abs, S) + 4eps() * abs(nr[j]), 1:n1)
    end
end

@testset "pot_sctl_owner_order_polyhedron: the same on flat CurvedPanels (an octahedron's GL panel and a re-split twin)" begin
    # P: a GL(4) × GL(4) panel of the octahedron (a bilinear map, its own SCTL element of order 4); Q: the same surface
    # with its anchor moved by d and its map by -d (a callable map), its stored nodes P's, so that SCTL's element nodes
    # (anchor + map at SCTL's parameters) differ from P's by rounding at some nodes. A target on a stored node owns
    # both; each element gets its own copy, whatever the owners' order, and its rows are its own self rows (_owner_of's
    # and _panel_param's CurvedPanel methods: other code than the TensorPanel case)
    oct = pp_octahedron(nlev = 1, n_quad = 4, tol = 1e-8)
    P = first(p for p in oct.panels if p.kind == :gl)
    d = (0.1, 0.1, 0.1)
    Q0 = CurvedPanel(P.anchor .+ d, (u, v) -> P.lmap(u, v) .- d, P.ru, P.rv; kind = :gl, flip = P.flip)
    Q = CurvedPanel(Q0.anchor, Q0.lmap, Q0.dmap, Q0.ru, Q0.rv, Q0.kind, Q0.flip, Q0.lpoints, P.points, P.normals, P.weights)
    itf = DB.DielectricInterface{CurvedPanel, Float64}([P, Q], [2.0, 2.0], [1.0, 1.0])
    XP, XQ = pp_elem_nodes(P, 4), pp_elem_nodes(Q, 4)
    @test count(j -> XP[:, j] != XQ[:, j], 1:16) > 0
    @test maximum(j -> norm(XQ[:, j] .- collect(P.points[j])), 1:16) <= 1e-13 * DB._gl_diam(P)
    T = hcat(reduce(hcat, collect.(P.points)), collect(P.points[6]) .+ 0.3 .* collect(P.normals[6]))
    Xs, owners = DB._snap_targets(itf.panels, :all, T)
    @test Xs == T && all(t -> pp_okey(owners[t]) == [(1, t), (2, t)], 1:16) && isempty(owners[17])
    @test owners[3][1].local_x == P.lpoints[3] && owners[3][2].local_x == Q.lpoints[3] && owners[3][2].elem_x == P.points[3]
    tol = 1e-10
    blk(ow, src) = DB._sctl_gl_blocks(itf, src, :sl, Xs, nothing, ow; tol, policy = PP_NR0)
    t12, b12 = blk(owners, [1, 2])
    t21, b21 = blk([reverse(ow) for ow in owners], [1, 2])
    @test t12 == t21 && b12 == b21
    q = ElemQuadrature(Laplace3D_FxU())
    for (k, R) in enumerate((P, Q))
        el = QuadElemList(4, 1) do e, u, v
            Base.get_extension(DielectricBIE, :DielectricBIESCTLExt)._panel_param(R)[1](u, v)
        end
        S = self_matrices(q, el; tol)[:, :, 1]; close(el)
        nr = [i == j ? 0.0 : R.weights[j] / (4π * norm(collect(R.points[i] .- R.points[j]))) for i in 1:16, j in 1:16]
        @test t12[k][1:16] == 1:16
        @test maximum(abs, b12[k][1:16, :] .- (S .- nr)) <= 1e-13 * maximum(abs, S)
    end
    close(q)
end

# ---- the integrated rows of the snapping [R4-6] ----

@testset "pot_snap_rows: shared coordinates and rounding aliases, one row per (target, panel), coincident terms skipped" begin
    pol = PP_NR0
    q = GCQNearQuad(gl = :product, reuse = false)
    # (1) TensorPanels: two copies of one GL(4) × GL(4) panel (1 and 3) around another (2). A target on node 7 and one
    # 1e-15 of the panel's size off it own node 7 of both copies: each copy's row is its self row at node 7 (the square
    # build's, bit for bit), both coincident terms skipped; the potential is finite and the same at both targets
    g = DB.gl_tensor_rule(4)
    P = TensorPanel((0.0, 0.0, 1.0), (0.3, 0.1, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.5, 0.4, g, g,
                    :gl, 1)
    Q = TensorPanel((0.0, 0.0, 1.0), (0.8, 0.1, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.5, 0.4, g, g,
                    :gl, 1)
    itf = pp_itf([P, Q, P])
    y = collect(P.points[7])
    T = [y y .+ 1e-15 * DB._gl_diam(P) .* normalize([0.3, -0.5, 0.8])]
    ev = GCQPotential(gl = :product, far = :direct)
    Xs, owners, tsl, blocks = DB.near_potential_blocks(itf, T; q = ev)
    @test Xs == [y y] && all(ow -> [(o.panel, o.node) for o in ow] == [(1, 7), (3, 7)], owners)
    Xn, _ = DB._node_coords(itf)
    ts0, b0, _ = DB._near_panel_blocks(itf, :sl, Xn, nothing, DB._node_owners(itf); q, policy = pol)
    for k in (1, 3), t in 1:2
        r = findfirst(==(t), tsl[k])
        @test blocks[k][r, :] == b0[1][findfirst(==(7), ts0[1]), :]
    end
    σ = randn(MersenneTwister(1), DB.num_points(itf))
    u = potential_operator(ev, itf, T) * σ
    @test all(isfinite, u) && u[1] == u[2]

    # (2) a rounding alias: a GL(4) × GL(4) panel 1e-12 across at x = 4096 (the ulp there 9.1e-13), beside a unit panel
    # at the origin: two of its u-nodes round to one coordinate at each v. A target there owns both; its row is
    # integrated once, at the lower node's parameters (the square build's row of that node, bit for bit), and both
    # coincident terms are skipped
    U = TensorPanel((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0, 1.0, g, g, :gl, 1)
    S = TensorPanel((0.0, 0.0, 1.0), (4096.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1e-12, 1e-12, g, g,
                    :gl, 2)
    itf2 = pp_itf([U, S])
    al = [(i, j) for i in 1:16, j in 1:16 if i < j && S.points[i] == S.points[j]]
    @test !isempty(al)
    i, _ = first(al)
    grp = [m for m in 1:16 if S.points[m] == S.points[i]]                # the nodes at that coordinate, in order
    T2 = reshape(collect(S.points[i]), 3, 1)
    Xs2, ow2, tsl2, bl2 = DB.near_potential_blocks(itf2, T2; q = ev)
    @test pp_okey(ow2[1]) == [(2, m) for m in grp] && length(grp) >= 2
    Xn2, _ = DB._node_coords(itf2)
    tn2, bn2, _ = DB._near_panel_blocks(itf2, :sl, Xn2, nothing, DB._node_owners(itf2); q, policy = pol)
    @test bl2[2][1, :] == bn2[2][findfirst(==(16 + first(grp)), tn2[2]), :] && all(isfinite, bl2[2])

    # (3) a polyhedron interface: one GL panel of the octahedron twice (a node coordinate shared by two panels), under the
    # planar admission: both copies' rows at a node are its self row, the same, both coincident terms skipped
    oct = pp_octahedron(nlev = 1, n_quad = 4, tol = 1e-8)
    Pg = first(p for p in oct.panels if p.kind == :gl)
    itf3 = DB.DielectricInterface{CurvedPanel, Float64}([Pg, Pg], [2.0, 2.0], [1.0, 1.0])
    ev3 = GCQPotential(gl = :product, far = :direct, admission = :planar)
    T3 = reshape(collect(Pg.points[6]), 3, 1)
    _, ow3, tsl3, bl3 = DB.near_potential_blocks(itf3, T3; q = ev3)
    @test [(o.panel, o.node) for o in ow3[1]] == [(1, 6), (2, 6)]
    @test tsl3[1] == tsl3[2] == [1] && bl3[1] == bl3[2] && bl3[1][1, 6] != 0 && all(isfinite, bl3[1])
    Xn3, _ = DB._node_coords(itf3)
    q3 = GCQNearQuad(gl = :product, reuse = false, admission = :planar)
    tn3, bn3, _ = DB._near_panel_blocks(itf3, :sl, Xn3, nothing, DB._node_owners(itf3); q = q3, policy = pol)
    @test bl3[1][1, :] == bn3[1][findfirst(==(6), tn3[1]), :]
end

# ---- the absolute accuracy ----

@testset "pot_vs_reference: constant and linear densities on single panels, off the surface, against the closed forms" begin
    # The absolute accuracy gate: GCQPotential (the product rows, the direct node sum) of σ = 1 and σ = u (σ = v) on a
    # rectangle panel against rect_sl_big ≤ 1e-13 relative, Gauss-Legendre × Gauss-Legendre, multi-segment dyadic ×
    # Gauss-Legendre (its clusters and intervals) and dyadic × dyadic, at probes 1e-12 … 0.7 of the panel above it and
    # beside it, between its nodes (no node term dwarfs the potential: limitation L1); a GL panel of the octahedron
    # (planar admission) at σ = 1 against the polygon's closed form
    A, B = 0.25, 0.5
    gl8 = DB.gl_tensor_rule(8); dy = pp_rule(pp_dyadic(20))
    pts = [(0.37, 0.61), (0.013, 0.5), (1e-9, 0.3), (0.5, 0.999)]
    worst = 0.0
    for (ru, rv, kind) in ((gl8, gl8, :gl), (dy, gl8, :edge), (dy, dy, :corner))
        P = pp_rect(ru, rv, A, B; kind)
        itf = pp_itf([P])
        T = reduce(hcat, [[u * A, v * B, s * h * hypot(A, B)] for (u, v) in pts for h in (1e-12, 1e-9, 1e-6, 1e-3, 0.1, 0.7)
                          for s in (1, -1)])
        T = hcat(T, [-0.05, 0.25, 1e-3], [0.3, 0.55, 0.002], [0.12, -1e-6, -1e-9])           # beside the panel
        Pm = potential_operator(GCQPotential(gl = :product, far = :direct, quad_tol = 1e-15), itf, T)
        for (σs, f) in ((:one, (u, v) -> 1.0), (:u, (u, v) -> u), (:v, (u, v) -> v))
            σ = [f(u, v) for u in ru.x for v in rv.x]
            val = Pm * σ
            ref = [Float64(rect_sl_big(T[:, t], A, B, σs)) for t in axes(T, 2)]
            e = maximum(abs.(val .- ref) ./ abs.(ref))
            worst = max(worst, e)
            @test e <= 1e-13
        end
    end
    oct = pp_octahedron(nlev = 1, n_quad = 6, tol = 1e-8)
    Pg = first(p for p in oct.panels if p.kind == :gl)
    one = DB.DielectricInterface{CurvedPanel, Float64}([Pg], [2.0], [1.0])
    c = [Pg.anchor .+ DB.curved_lpoint(Pg, s, t) for (s, t) in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))]
    n = collect(Pg.normals[1]); d = DB._gl_diam(Pg)
    T = reduce(hcat, [collect(Pg.anchor .+ DB.curved_lpoint(Pg, u, v)) .+ (s * h * d) .* n
                      for (u, v) in ((0.37, 0.61), (0.02, 0.5)) for h in (1e-9, 1e-3, 0.5) for s in (1, -1)])
    u = potential_operator(GCQPotential(gl = :product, far = :direct, admission = :planar, quad_tol = 1e-15), one, T) *
        ones(DB.num_points(Pg))
    ref = [pp_polygon_sl(c, T[:, t]) for t in axes(T, 2)]
    e = maximum(abs.(u .- ref) ./ abs.(ref))
    @test e <= 1e-13
    (worst <= 1e-13 && e <= 1e-13) || @info "pot_vs_reference: worst relative error" rectangles = worst polyhedron = e
end

@testset "pot_weighted_region: the single layer inside a weighted edge segment and at its endpoint" begin
    # On a TensorPanel with a weighted dyadic rule in u (density u^pw × a polynomial), on-surface targets that are no
    # node: at u = s₁/4 and 3s₁/4 inside the weighted first segment [0, s₁] (Task 1.5's Duffy rectangle, u-extent in
    # [u0/2, 3u0/2]), and at its endpoint u = 0 (the walk to the depth cap, limitation L3 for the tail), against
    # weighted_sl_big; a corner (weighted in u and v) at its vertex with pw_u + pw_v ≤ -1, where the integral diverges,
    # throws an ArgumentError naming the target
    gl = DB.gl_tensor_rule(8)
    Lu, Lv = 0.25, 0.5
    worst = Dict{Float64, Vector{Float64}}()
    for pw in (-0.6, -0.9)
        ru = pp_rule(pp_dyadic(30); pw)
        P = pp_rect(ru, gl, Lu, Lv)
        s1 = ru.segs[1][2]
        specs = [(s1 / 4, 0.37), (3s1 / 4, 0.37), (s1 / 4, 0.5), (0.0, 0.37)]
        T = reduce(hcat, [[u0 * Lu, v0 * Lv, 0.0] for (u0, v0) in specs])
        ev = GCQPotential(gl = :product, far = :direct)
        Pm = potential_operator(ev, pp_itf([P]), T)
        p = DB._near_potential(pp_itf([P]), T, ev)
        @test p.stats.self_rows == 3                       # the Duffy rectangles inside the segment; the endpoint walked
        errs = Float64[]
        for qv in (0, 1)
            σ = [qv == 0 ? 1.0 : v for u in ru.x for v in gl.x]
            val = Pm * σ
            ref = [Float64(weighted_sl_big(T[:, t], Lu, Lv, pw; q = qv)) for t in axes(T, 2)]
            e = abs.(val .- ref) ./ abs.(ref)
            @test maximum(e[1:3]) <= 1e-12
            # the endpoint: the depth-capped tail, ~(2^-120)^(1 + pw) of the integral below the last box (L3), bounded by
            # 4 × that estimate (pw = -0.9: 1.43e-4 measured against the estimate 2.4e-4) plus the rounding of the sums
            @test e[4] <= 4 * 2.0^(-120 * (1 + pw)) + 1e-14
            append!(errs, e)
        end
        worst[pw] = errs
    end
    all(pw -> maximum(worst[pw][[1, 2, 3, 5, 6, 7]]) <= 1e-12 && max(worst[pw][4], worst[pw][8]) <= 4 * 2.0^(-120 * (1 + pw)) + 1e-14,
        keys(worst)) ||
        @info "pot_weighted_region: relative errors (u = s1/4, 3s1/4, s1/4 at v = 0.5, the endpoint; σ = u^pw, u^pw v)" worst
    # the corner: pw = -0.6 in u and v; the edge u = 0 at v = 0.37 is finite (p = -0.6 > -1), its vertex (0, 0) not
    rc = pp_rule(pp_dyadic(30); pw = -0.6)
    C = pp_rect(rc, rc, Lu, Lv; kind = :corner)
    ev = GCQPotential(gl = :product, far = :direct)
    u = potential_operator(ev, pp_itf([C]), reshape([0.0, 0.37 * Lv, 0.0], 3, 1)) * ones(DB.num_points(C))
    @test all(isfinite, u)
    err = try
        potential_operator(ev, pp_itf([C]), [0.3 0.0; 0.2 0.0; 0.1 0.0]); nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("target 2", err.msg) && occursin("diverges", err.msg)
end

@testset "pot_on_surface: targets on a TensorPanel that are no node, inside it, on its sides and corners" begin
    # A target on the panel but on no node gets the panel's row at its foot: the Duffy rectangle around it in its fine
    # cell plus the traversal of the rest, also on the panel's sides and at its corners (the rectangle then has the
    # target on its side or corner) and on a fine segment's end; against the closed form of the single layer on the
    # rectangle (weighted_sl_big with p = 0: σ = 1 and σ = v) ≤ 1e-12, Gauss-Legendre × Gauss-Legendre and dyadic ×
    # Gauss-Legendre (no weight)
    A, B = 0.25, 0.5
    gl8 = DB.gl_tensor_rule(8); dy = pp_rule(pp_dyadic(20))
    specs = [(0.37, 0.61), (1.0, 0.3), (0.4, 0.0), (1.0, 1.0), (0.25, 0.5), (0.5, 1.0), (0.0, 0.42)]
    T = reduce(hcat, [[u * A, v * B, 0.0] for (u, v) in specs])
    worst = 0.0
    for (ru, kind) in ((gl8, :gl), (dy, :edge))
        P = pp_rect(ru, gl8, A, B; kind)
        ev = GCQPotential(gl = :product, far = :direct, quad_tol = 1e-15)
        p = DB._near_potential(pp_itf([P]), T, ev)
        @test p.stats.self_rows == length(specs) && all(isempty, p.owners)        # all Duffy, none snapped
        Pm = potential_operator(ev, pp_itf([P]), T)
        for qv in (0, 1)
            σ = [qv == 0 ? 1.0 : v for u in ru.x for v in gl8.x]
            ref = [Float64(weighted_sl_big(T[:, t], A, B, 0.0; q = qv)) for t in axes(T, 2)]
            e = maximum(abs.(Pm * σ .- ref) ./ abs.(ref))
            worst = max(worst, e)
            @test e <= 1e-12
        end
    end
    worst <= 1e-12 || @info "pot_on_surface: worst relative error" worst
end

@testset "pot_height_kept: an unowned target off the panel's plane keeps its height, however small" begin
    # R-mm (Codex P4 verify 1, item 1): on the builder the height-zero on-surface row is a target's only when it owns a
    # node of the panel (exact or snapped) or its height above the panel's plane is within the mesh's rounding floor hb
    # (_snap_floor, 2^-48 × the nodes' extent). It was within max(1e-13 × the panel's diameter, hb), where the single
    # layer at a weighted edge still changes like δ^(1 + p) with the height δ. Codex's PEC edge: a unit TensorPanel with
    # the shipped u^-1/3 rule (edge_gcq_rule(Inf, 1.0), whose node values are the density), scope :none, the far sum
    # direct, probes (0, 0.37, ±8e-14), unowned and off the plane, and (0, 0.37, 0) on the edge: the probes' values
    # differ from the edge's by weighted_sl_big's change (8.04e-10 for σ = u^-1/3; it was 0), to 1e-14 of the potential
    pec = DB.gcq_tensor_rule(edge_gcq_rule(Inf, 1.0)); g8 = DB.gl_tensor_rule(8)
    P = pp_rect(pec, g8, 1.0, 1.0); one = pp_itf([P])
    @test pec.pw ≈ -1 / 3
    ev = GCQPotential(gl = :product, far = :direct, scope = :none)
    T = [0.0 0.0 0.0; 0.37 0.37 0.37; 8e-14 -8e-14 0.0]
    p = DB._near_potential(one, T, ev)
    @test all(isempty, p.owners) && p.Xs == T && p.stats.self_rows == 0
    for q in (0, 1)
        σ = [u^pec.pw * (q == 0 ? 1.0 : v) for u in pec.x for v in g8.x]
        u = potential_operator(ev, one, T) * σ
        ref = [weighted_sl_big(T[:, t], 1.0, 1.0, pec.pw; q) for t in 1:3]
        @test abs(ref[1] - ref[3]) > 2e-10
        @test all(t -> abs((u[t] - u[3]) - (ref[t] - ref[3])) <= 1e-14 * abs(ref[3]), 1:2)
        @test all(t -> abs(u[t] - ref[t]) <= 1e-13 * abs(ref[t]), 1:3)
    end

    # Heights in (hb, 1e-13 × the panel's diameter] and a little above, both signs, now off-surface rows (they were
    # on-surface ones), at the off-surface floors: ≤ 1e-13 relative, plus at a point above a node under scope :none the
    # cancellation of the node's term between the direct far sum and the correction (16 eps × Σ_j w_j |σ_j| / (4π r_j)):
    # between the nodes of a GL(8) × GL(8) panel and above its node 21 (σ = 1, u, v against rect_sl_big), and on the
    # PEC panel at u = s₁/4 inside the weighted edge segment and at u = 1e-3 (σ = u^-1/3 × (1, v) against
    # weighted_sl_big). Within hb (± hb/2) a target is on the panel to rounding: the row at its foot, the value at the
    # height 0 bit for bit (between nodes and by the edge, with the on-surface references there)
    A, B = 0.25, 0.5
    Pg = pp_rect(g8, g8, A, B; kind = :gl); Ig = pp_itf([Pg])
    d = DB._gl_diam(Pg); hb = DB._snap_floor(Ig.panels)
    hs = [2hb, 1e-14, 5e-14, 1e-13 * d, 3e-13 * d]
    @test hb < 1e-14 && 5e-14 < 1e-13 * d
    worst = Dict{String, Float64}()
    for (name, x0, onp) in (("between nodes", [0.37A, 0.61B], true),
                            ("above node 21", collect(Pg.points[21])[1:2], false))
        hon = onp ? [0.0, 0.5hb, -0.5hb] : Float64[]
        T = hcat(reduce(hcat, [[x0[1], x0[2], h] for h in hon]; init = zeros(3, 0)),
                 reduce(hcat, [[x0[1], x0[2], s * h] for h in hs for s in (1, -1)]))
        no = length(hon)
        @test DB._near_potential(Ig, T, ev).stats.self_rows == no
        for (σs, f) in ((:one, (u, v) -> 1.0), (:u, (u, v) -> u), (:v, (u, v) -> v))
            σ = [f(u, v) for u in g8.x for v in g8.x]
            val = potential_operator(ev, Ig, T) * σ
            ref = [Float64(rect_sl_big(T[:, t], A, B, σs)) for t in no + 1:size(T, 2)]
            fl = [sum(j -> abs(Pg.weights[j] * σ[j]) / (4π * norm(T[:, t] .- collect(Pg.points[j]))), eachindex(σ))
                  for t in no + 1:size(T, 2)]
            r = maximum(abs.(val[no + 1:end] .- ref) ./ (1e-13 .* abs.(ref) .+ 16eps() .* fl))
            worst["$name, σ = $σs"] = r
            @test r <= 1
            onp || continue
            @test val[2] === val[1] && val[3] === val[1]
            # (on the panel, σ = 1 and v: weighted_sl_big with p = 0, as pot_on_surface)
            σs === :u ||
                @test abs(val[1] - weighted_sl_big([x0; 0.0], A, B, 0.0; q = σs === :v ? 1 : 0)) <= 1e-13 * abs(val[1])
        end
    end
    dp = DB._gl_diam(P); hbp = DB._snap_floor(one.panels)
    for u0 in (pec.segs[1][2] / 4, 1e-3)
        hon = [0.0, 0.5hbp, -0.5hbp]
        T = hcat(reduce(hcat, [[u0, 0.37, h] for h in hon]),
                 reduce(hcat, [[u0, 0.37, s * h] for h in [2hbp, 1e-14, 5e-14, 1e-13 * dp, 3e-13 * dp]
                               for s in (1, -1)]))
        @test DB._near_potential(one, T, ev).stats.self_rows == 3
        for q in (0, 1)
            σ = [u^pec.pw * (q == 0 ? 1.0 : v) for u in pec.x for v in g8.x]
            val = potential_operator(ev, one, T) * σ
            @test val[2] === val[1] && val[3] === val[1]
            ref = [Float64(weighted_sl_big(T[:, t], 1.0, 1.0, pec.pw; q)) for t in [1; 4:size(T, 2)]]
            e = maximum(abs.(val[[1; 4:end]] .- ref) ./ abs.(ref))
            worst["PEC edge, u = $u0, q = $q"] = e / 1e-13
            @test e <= 1e-13
        end
    end
    all(<=(1), values(worst)) || @info "pot_height_kept: errors in their floors" worst
end

@testset "pot_direct_close_probes: the direct and the FMM3D far sums near nodes" begin
    # Off-surface probes 1e-6 … 1e-3 of a panel's size from nodes of edge, corner and GL panels (both sides).
    # (1) FMM3D with its `close` set (the nodes with a probe closer than close summed directly, exactly as the
    # subtraction) against the direct sum ≤ 1e-11 of max |u| plus the floor of far + correction, 16 eps of the probe's
    # node-term sum Σ_j w_j |σ_j| / (4π r_j) (the near node's term cancels between the two: L1; 1.6e4 against |u| ~ 0.05
    # at 1e-6 of a panel's size here).
    # (2) GCQPotential()'s own far sum, FMM3DFarField(1e-12) without close, pinned at every probe to 4 × a model (ruling
    # R-kk: the plan's L1 boundary restated as FMM3D's near-source error): the δ⁻² model 3e-18 Σ_j w_j |σ_j| / r_j² (its
    # frame's rounding of every source's term) plus the cancellation floor 16 eps Σ_j w_j |σ_j| / (4π r_j). Measured
    # |Δu| / model 0.15 … 1.32 here (its maxima per kind and distance 0.33 … 1.32), so a regression of an order of
    # magnitude fails; the error itself reaches ~2e-5 of max |u| at 1e-6 of a panel's size and ~1e-11 at 1e-3 (the
    # brief's 1e-11 down to 1e-6 holds only with `close`).
    # (3) Closer probes (1e-9, 1e-12) only with the direct sum, against the closed form on a single panel, to the
    # cancellation of the node's own term
    itf = pp_box(4)
    ps = itf.panels
    X, Nn = DB._interface_targets_normals(itf); X = Matrix{Float64}(X); Nn = Matrix{Float64}(Nn)
    cols = panel_column_ranges(itf); w = DB.all_weights(itf)
    σ = randn(MersenneTwister(2), DB.num_points(itf))
    @test GCQPotential().far == FMM3DFarField(1e-12)
    worst = 0.0; ratio = Dict{Tuple{Symbol, Float64}, Float64}()
    for kd in (:edge, :corner, :gl)
        k = findfirst(p -> p.kind == kd, ps); L = max(ps[k].Lu, ps[k].Lv)
        for δ in (1e-6, 1e-5, 1e-4, 1e-3)
            T = reduce(hcat, [X[:, t] .+ (s * δ * L) .* Nn[:, t] for t in cols[k][[1, 7, 13]] for s in (1, -1)])
            ud = potential_operator(GCQPotential(far = :direct), itf, T) * σ
            uc = potential_operator(GCQPotential(far = FMM3DFarField(1e-14; close = 1e-2)), itf, T) * σ
            uf = potential_operator(GCQPotential(), itf, T) * σ
            fl = DB._pn_direct_slp(X, w .* abs.(σ), Matrix{Float64}(T))                  # Σ_j w_j |σ_j| / (4π r_j)
            m2 = [sum(j -> w[j] * abs(σ[j]) / sum(abs2, T[:, t] .- X[:, j]), axes(X, 2)) for t in axes(T, 2)]
            worst = max(worst, maximum(abs.(uc .- ud) ./ (1e-11 * maximum(abs, ud) .+ 16eps() .* fl)))
            ratio[(kd, δ)] = maximum(abs.(uf .- ud) ./ (3e-18 .* m2 .+ 16eps() .* fl))
        end
    end
    @test worst <= 1
    @test all(<=(4), values(ratio))
    # closer: one GL × GL rectangle, σ = 1, the direct sum against rect_sl_big, to the cancellation of the node's own term
    # w / (4π δ) in (far sum) + (row − node rule) (L1: ~eps of it)
    P = pp_rect(DB.gl_tensor_rule(8), DB.gl_tensor_rule(8), 0.25, 0.5; kind = :gl)
    Tc = reduce(hcat, [collect(P.points[j]) .+ [0.0, 0.0, s * h * 0.5] for j in (1, 20, 37) for h in (1e-12, 1e-9) for s in (1, -1)])
    uc = potential_operator(GCQPotential(gl = :product, far = :direct, quad_tol = 1e-15), pp_itf([P]), Tc) * ones(64)
    ref = [Float64(rect_sl_big(Tc[:, t], 0.25, 0.5, :one)) for t in axes(Tc, 2)]
    floor_l1 = [sum(j -> P.weights[j] / (4π * norm(Tc[:, t] .- collect(P.points[j]))), 1:64) for t in axes(Tc, 2)]
    ec = maximum(abs.(uc .- ref) ./ (1e-13 .* ref .+ 16eps() .* floor_l1))
    @test ec <= 1
    (worst <= 1 && ec <= 1 && all(<=(4), values(ratio))) ||
        @info "pot_direct_close_probes" fmm3d_close_vs_direct_in_floors = worst default_fmm3d_over_model = sort(collect(ratio)) direct_close_vs_closed_form_in_floors = ec
end

@testset "pot_matched_fmm: targets in FMM3D's undecided band and below its cutoff, unsnapped" begin
    # With scope :none a target stays where it is. One 2^-56 × box from a node (below the policy's rcut = 2^-54 × box):
    # FMM3D skips the pair, and so do the matched direct sum of the node (its source summed directly: a target within
    # 2^-48 × box) and the subtraction: the value is the node's (the single layer is continuous). The unmatched FMM3D
    # with a coincident-only correction subtracted that node's ~wσ/(4π r) term, which FMM3D had skipped. One 2^-50 × box
    # off (in the band [2^-54, 2^-48] × box): the term is kept on both sides, as by the direct far sum
    itf = pp_box(4)
    ps = itf.panels
    X, Nn = DB._interface_targets_normals(itf); X = Matrix{Float64}(X); Nn = Matrix{Float64}(Nn)
    σ = randn(MersenneTwister(3), DB.num_points(itf))
    box = maximum(maximum(X; dims = 2) .- minimum(X; dims = 2))
    # a node on a face normal to z with a small x (so that a step of 2^-56 × box along x is representable), moved
    # along x: on the surface, off the node
    t0 = first(t for t in axes(X, 2) if abs(Nn[3, t]) == 1 && 1e-3 < abs(X[1, t]) < 0.05)
    T = hcat(X[:, t0], X[:, t0] .+ [2.0^-56 * box, 0.0, 0.0], X[:, t0] .+ [2.0^-50 * box, 0.0, 0.0])
    @test T[:, 2] != T[:, 1] && T[:, 3] != T[:, 1]
    @test DB._snap_floor(ps) > 2.0^-50 * box               # scope :all would snap them; :none keeps them
    uf = potential_operator(GCQPotential(far = FMM3DFarField(1e-13), scope = :none), itf, T) * σ
    ud = potential_operator(GCQPotential(far = :direct, scope = :none), itf, T) * σ
    un = potential_operator(GCQPotential(far = FMM3DFarField(1e-13)), itf, T[:, 1:1]) * σ    # on the node
    @test all(isfinite, uf)
    @test abs(uf[2] - un[1]) <= 1e-12 * abs(un[1])
    # the band: both far sums keep the node's term; what is left of it after the cancellation is rounding of wσ/(4π r)
    w = DB.all_weights(itf)[t0]; term = abs(w * σ[t0]) / (4π * 2.0^-50 * box)
    @test abs(uf[3] - ud[3]) <= 64eps() * term + 1e-12 * abs(un[1])
end

# ---- a target's value is its own: the batch, the scope, concurrent applications (the Codex review of Phase 4) ----

@testset "pot_batch_independent: a target's snapping, on-surface test and value, alone and in any batch" begin
    # The floor of the snap radius and of the on-surface test is the mesh's, 2^-48 × the nodes' extent (_snap_floor),
    # so that a target's snapping, its on-surface test and its value depend on its own coordinate and the mesh only. It
    # was 2^-48 × the extent of the nodes and the targets: a far target in the batch raised it for all the others (Codex
    # P4 1(a)). Codex's probe: a unit GL(4) × GL(4) panel, scope :none, the probe 2e-12 above it: off the surface alone
    # (the closed form at its height) and beside a target at x = 800, whose floor 2.8e-12 put it on the surface (its
    # value moved by the potential's jump across the panel, ~|z| σ / 2 = 1e-12)
    g4 = DB.gl_tensor_rule(4)
    P = pp_rect(g4, g4, 1.0, 1.0; kind = :gl)
    one = pp_itf([P])
    xp = [0.31, 0.38, 2e-12]; far = [800.0, 0.0, 0.0]
    ev1 = GCQPotential(gl = :product, far = :direct, scope = :none)
    σ1 = ones(DB.num_points(P))
    ua = potential_operator(ev1, one, reshape(xp, 3, 1)) * σ1
    ub = potential_operator(ev1, one, hcat(xp, far)) * σ1
    ref = Float64(rect_sl_big(xp, 1.0, 1.0))
    @test ua[1] === ub[1]
    @test abs(ub[1] - ref) <= 1e-14
    # the snapping's default floor and its callers: a target 2e-12 off a node of P (its radius max(1e-13 × the panel's
    # size, 2^-48 × the nodes' extent) = 1.4e-13) is neither moved onto it nor owns it, alone or beside x = 800; SCTL's
    # rows of it (sctl_gl_potential_corrections) and SCTLPotential's coordinate of it are the same alone and beside it
    y = collect(P.points[6]) .+ [0.0, 0.0, 2e-12]
    for T in (reshape(y, 3, 1), hcat(y, far))
        Xs, ow = DB._snap_targets(one.panels, :all, T)
        @test Xs[:, 1] == y && isempty(ow[1])
    end
    Ca = sctl_gl_potential_corrections(one, [1], reshape(y, 3, 1); tol = 1e-12)
    Cb = sctl_gl_potential_corrections(one, [1], hcat(y, far); tol = 1e-12)
    @test Ca[1, :] == Cb[1, :]
    ext = Base.get_extension(DielectricBIE, :DielectricBIESCTLExt)
    @test ext._sctl_potential_targets(one.panels, Dict(1 => pp_elem_nodes(P, 4)), hcat(y, far))[:, 1] == y

    # A random batch on the GCQ box (GCQ edges and corners, GL(4) panels: their own SCTL elements, gl = :sctl), the far
    # sum direct (itself independent of the batch): targets 0.05 … 5e-7 off nodes, 2e-12 off nodes, 2e-12 above points
    # of panels between their nodes, on such points, on nodes and 1e-15 off them (snapped), off the box, and one at
    # x = 800. Every target's value is the same, bit for bit, alone, in the batch and in the batch reversed (the near
    # rows of a potential are contracted each alone, _row_dots: a BLAS product's rounding of a row depends on the rows
    # beside it)
    itf = pp_box(4)
    X, Nn = DB._interface_targets_normals(itf); X = Matrix{Float64}(X); Nn = Matrix{Float64}(Nn)
    N = size(X, 2); cols = panel_column_ranges(itf)
    rng = MersenneTwister(51)
    σ = randn(rng, N)
    # the midpoint of a panel's first and last nodes: a point of the (flat) panel between its nodes
    mids = map(rand(rng, eachindex(itf.panels), 4)) do k
        c = cols[k]
        ((X[:, c[1]] .+ X[:, c[end]]) ./ 2, Nn[:, c[1]])
    end
    i1 = rand(rng, 1:N, 6); i2 = rand(rng, 1:N, 4); i3 = rand(rng, 1:N, 3)
    T = hcat(X[:, i1] .+ (0.5 .* 10.0 .^ (-1 .- 5 .* rand(rng, 6)))' .* Nn[:, i1], X[:, i2] .+ 2e-12 .* Nn[:, i2],
             reduce(hcat, [m .+ 2e-12 .* n for (m, n) in mids]), reduce(hcat, first.(mids)),
             X[:, i3], X[:, i3] .+ 1e-15 .* randn(rng, 3, 3), [1.7, 0.2, -0.3], [0.1, 0.2, 5.0], far)
    ev = GCQPotential(far = :direct)
    U = potential_operator(ev, itf, T) * σ
    @test all(isfinite, U)
    alone = [(potential_operator(ev, itf, T[:, t:t]) * σ)[1] for t in axes(T, 2)]
    bad = findall(t -> alone[t] !== U[t], axes(T, 2))
    @test isempty(bad)
    isempty(bad) || @info "pot_batch_independent: alone ≠ in the batch" bad diff = alone[bad] .- U[bad]
    p = reverse(axes(T, 2))
    @test potential_operator(ev, itf, T[:, p]) * σ == U[p]
end

# applications of A to the densities S by length(S) tasks at once, `reps` times over: how many differ from `ref` (the
# serial values)
function pp_hammer(A, S, ref; reps = 20)
    nbad = 0
    for _ in 1:reps
        ts = [Threads.@spawn(A * s) for s in S]
        nbad += count(i -> fetch(ts[i]) != ref[i], eachindex(S))
    end
    return nbad
end

@testset "pot_reentrant: one potential map applied by four tasks at once gives the serial values" begin
    # A potential map holds a BlockCorrection, whose products' buffer it keeps across applications, and a far evaluator
    # (SCTL's PVFMM keeps its tree and buffers): the applications of one map run one at a time (a lock per map around
    # the whole apply; Codex P4 2(a): four concurrent ones were off by up to 1e-3). Four tasks, each its own density, 20
    # times over: GCQPotential's maps with the direct far sum and SCTL's, on TensorPanels and on the curved engine's
    # CurvedPanels, and SCTLPotential's (SCTL's operator keeps its state too)
    itf = pp_box(4)
    X, Nn = DB._interface_targets_normals(itf); X = Matrix{Float64}(X); Nn = Matrix{Float64}(Nn)
    N = size(X, 2)
    rng = MersenneTwister(52)
    ids = rand(rng, 1:N, 300)
    T = hcat(X[:, ids] .+ (0.5 .* 10.0 .^ (-1 .- 4 .* rand(rng, 300)))' .* Nn[:, ids], rand(rng, 3, 20) .* 3 .- 1.5)
    maps = Any[(potential_operator(GCQPotential(; far), itf, T), N) for far in (:direct, SCTLFarField(tol = 1e-12))]
    sph = DB._precompile_sphere_mesh().interface
    Xc, Nc = DB._interface_targets_normals(sph)
    Tc = Matrix{Float64}(Xc[:, 1:7:end]) .+ 0.01 .* Matrix{Float64}(Nc[:, 1:7:end])
    push!(maps, (potential_operator(GCQPotential(quad_tol = 1e-8, far = SCTLFarField(tol = 1e-10)), sph, Tc),
                 DB.num_points(sph)))
    fb = DB.single_dielectric_box3d(1.0, 1.0, 1.0, 4, 0.5, 4.0, 1.0, Float64)
    push!(maps, (potential_operator(SCTLPotential(tol = 1e-10), fb, rand(rng, 3, 200) .* 2 .- 1), DB.num_points(fb)))
    for (i, (A, n)) in enumerate(maps)
        S = [randn(rng, n) for _ in 1:4]
        ref = [A * s for s in S]
        @test [A * s for s in S] == ref                     # (serially the same values every time)
        nbad = pp_hammer(A, S, ref)
        @test nbad == 0
        nbad == 0 || @info "pot_reentrant: map $i, concurrent applications off the serial values" nbad
    end
end

@testset "pot_owner_any_scope: a target on a stored node owns it under every scope" begin
    # scope decides where a target may be moved (the snapping), not what it lies on: a target equal to a stored node
    # owns it under :none and :gl as under :all, with the same (panel, node) order and records (Codex P4 3(b): under
    # :none it had none, so SCTL integrated it with its off-node rule at the node and its proxy-order check passed it).
    # On a node of a GL(4) panel (its own SCTL element: the Duffy self row) and of a GCQ edge panel (its self row) the
    # value is the same under every scope, bit for bit; on a node of a GL(3) panel (a proxy element of order 4) the same
    # ArgumentError. A target 1e-15 off the GCQ node is moved and owns it under :all only
    e = normalize([0.6, -0.48, 0.64])
    for nq in (4, 3)
        itf = pp_box(nq); ps = itf.panels
        kg = findfirst(is_gl_panel, ps); ke = findfirst(p -> p.kind == :edge, ps)
        yg = collect(ps[kg].points[6]); ye = collect(ps[ke].points[5])
        T = hcat(yg, ye, ye .+ 1e-15 * DB._gl_diam(ps[ke]) .* e, [0.3, -0.2, 0.9])
        sn = Dict(sc => DB._snap_targets(ps, sc, T) for sc in (:all, :gl, :none))
        @test pp_okey.(sn[:all][2]) == [[(kg, 6)], [(ke, 5)], [(ke, 5)], NTuple{2, Int}[]]
        for sc in (:gl, :none)
            Xs, ow = sn[sc]
            @test ow[1:2] == sn[:all][2][1:2] && isempty(ow[3]) && isempty(ow[4])
            @test Xs == T
        end
        σ = randn(MersenneTwister(53), DB.num_points(itf))
        val(sc, Tt) = potential_operator(GCQPotential(far = :direct, scope = sc), itf, Tt) * σ
        if nq == 4
            ua = val(:all, T[:, [1, 2, 4]])
            @test all(isfinite, ua)
            @test val(:gl, T[:, [1, 2, 4]]) == ua && val(:none, T[:, [1, 2, 4]]) == ua
        else
            msg(sc) = try
                val(sc, T[:, 1:1]); ""
            catch err
                err isa ArgumentError || rethrow()
                sprint(showerror, err)
            end
            m = msg(:all)
            @test occursin("proxy element", m)
            @test msg(:gl) == m && msg(:none) == m
            ua = val(:all, T[:, [2, 4]])
            @test val(:gl, T[:, [2, 4]]) == ua && val(:none, T[:, [2, 4]]) == ua
        end
    end
end

# ---- the wrappers ----

@testset "pot_planar_call_forms: planar_slp_potential and planar_slp_nodes on the builder" begin
    # The old call forms run: planar_slp_potential(itf, σ, T; q, far = :direct | :fmm, fmm_tol, chunk) (scope :none,
    # FMM3DFarField(fmm_tol) for :fmm, chunk the batch bound) and planar_slp_nodes(itf, σ; q, far = :direct | a FarField)
    # (scope :all at the nodes); the forms agree, chunk changes no bit, and they are the builder's (GCQPotential with
    # the planar configuration). Against nearbase: outside the suite (t42/pot_vs_old.jl)
    itf = pp_octahedron(nlev = 1, n_quad = 6, tol = 1e-10)
    ps = itf.panels; n = DB.num_points(itf)
    X, Nn = DB._interface_targets_normals(itf); X = Matrix{Float64}(X); Nn = Matrix{Float64}(Nn)
    σ = [1.0 + 0.3X[1, j] - 0.2X[2, j] * X[3, j] for j in 1:n]
    rng = MersenneTwister(4)
    ids = rand(rng, 1:n, 30)
    T = hcat(X[:, ids] .+ (10.0 .^ (-4 .* rand(rng, 30)) .* 0.05)' .* Nn[:, ids], [0.2, 0.1, 0.3], [2.0, -1.0, 0.5])
    u = planar_slp_potential(itf, σ, T)
    @test u == planar_slp_potential(itf, σ, T; far = :direct, chunk = 7)
    uf = planar_slp_potential(itf, σ, T; far = :fmm, fmm_tol = 1e-14)
    # (FMM3D's term of a node 5e-6 … 0.05 from a probe errs by ~3e-18 wσ / δ², L1: 2.2e-11 of max |u| measured, the
    # same before the migration, d1b1ad0)
    @test maximum(abs, uf .- u) <= 1e-10 * maximum(abs, u)
    @test_throws ArgumentError planar_slp_potential(itf, σ, T; far = :sctl)
    @test_throws ArgumentError planar_slp_potential(itf, σ, T; chunk = 0)
    q = PlanarProductNearQuad()
    ev = GCQPotential(gl = :product, far = :direct, scope = :none, admission = :planar, assume_flat = true)
    cf = DB._NearConfig(:planar, 1e-12, q.η, :max, :product, false, true, q.η_leaf, q.max_depth, false)
    p = DB._near_potential(itf, T, ev; cf)
    # (the materialized blocks contracted as the potentials contract them, each row alone: the wrapper streams its rows,
    # pot_stream, to the same bits)
    C = DB._block_correction(size(T, 2), n, p.tsl, panel_column_ranges(itf), p.blocks; rowwise = true)
    @test u == p.F * σ .+ C * σ
    @test u == DB._builder_potential_operator(itf, T; cf, scope = :none, far = :direct) * σ
    # at the nodes: the direct sum and SCTL's PVFMM far field; with and without reuse (symmetry)
    un = planar_slp_nodes(itf, σ)
    # the old composition: the direct node sum without the coincident node plus planar_slp_corrections (the same
    # builder's blocks at the nodes, as a CSC matrix), to the rounding of the two summations
    w = DB.all_weights(itf)
    uo = DB._pn_direct_slp(X, w .* σ, X) .+ planar_slp_corrections(itf; q = PlanarProductNearQuad()) * σ
    @test maximum(abs, un .- uo) <= 1e-13 * maximum(abs, un)
    us = planar_slp_nodes(itf, σ; far = SCTLFarField(tol = 1e-13))
    u0 = planar_slp_nodes(itf, σ; q = PlanarProductNearQuad(symmetry = false))
    @test maximum(abs, us .- un) <= 1e-11 * maximum(abs, un) && maximum(abs, u0 .- un) <= 1e-12 * maximum(abs, un)
    @test_throws ArgumentError planar_slp_nodes(itf, σ; far = :fmm)
end

@testset "pot_stream: the one-shot wrappers contract the rows as they come, to the materialized rows' values" begin
    # planar_slp_potential and potential_tensor keep no block (Codex P4 4(b): they held every near block of the whole
    # target set). In the order of a matched build (the targets snapped, the far operator and its policy at the snapped
    # coordinates) the builder contracts each batch's rows with σ as it produces them, minus the node rule under the
    # policy (potential_tensor: the exact rows), and SCTL's blocks as they come (_near_panel_blocks' `contract`): one
    # value per (panel, near target), the materialized row contracted alone (_row_dots), bit for bit, and its product
    # to rounding. The potential map contracts its stored blocks the same way (a row-wise BlockCorrection): streamed and
    # materialized potentials agree bit for bit
    itf = pp_box(4)
    X, Nn = DB._interface_targets_normals(itf); X = Matrix{Float64}(X); Nn = Matrix{Float64}(Nn)
    N = size(X, 2); m = 71
    rng = MersenneTwister(54)
    σ = randn(rng, N)
    ids = rand(rng, 1:N, 60)
    T = hcat(X[:, ids] .+ (0.5 .* 10.0 .^ (-1 .- 5 .* rand(rng, 60)))' .* Nn[:, ids], X[:, ids[1:10]], [0.2, 0.3, 2.0])
    cols = panel_column_ranges(itf)
    for (q, nr) in ((GCQPotential(far = :direct), true), (GCQPotential(far = :direct, scope = :gl), false))
        pm = DB._near_potential(itf, T, q; node_rule = nr)
        pc = DB._near_potential(itf, T, q; node_rule = nr, contract = σ)
        @test pc.Xs == pm.Xs && pc.owners == pm.owners && pc.tsl == pm.tsl
        @test all(k -> pc.vals[k] == DB._row_dots(pm.blocks[k], σ[cols[k]]), eachindex(cols))
        @test all(k -> norm(pc.vals[k] .- pm.blocks[k] * σ[cols[k]]) <=
                       1e-14 * norm(abs.(pm.blocks[k]) * abs.(σ[cols[k]])), eachindex(cols))
    end
    # GCQPotential's map from the materialized blocks and the streamed composition F σ + Σ (the pairs' values, summed
    # per target in panel order)
    pc = DB._near_potential(itf, T, GCQPotential(far = :direct); contract = σ)
    @test potential_operator(GCQPotential(far = :direct), itf, T) * σ == pc.F * σ .+ DB._sum_pairs(m, pc.tsl, pc.vals)
    # potential_tensor: its direct replacement sum and the streamed exact rows, against the materialized composition
    # (the same sum, then each panel's exact block times σ) to the rounding of the products and sums: 16 eps × the sum
    # of the terms' magnitudes (`floor`; near a node its node-rule and SCTL terms are far larger than the potential)
    ut = DB.potential_tensor(itf, σ, [Tuple(T[:, t]) for t in axes(T, 2)])
    pm = DB._near_potential(itf, T, GCQPotential(far = :direct, scope = :gl); node_rule = false)
    ps = itf.panels
    uref = zeros(m); floor = zeros(m)
    for t in 1:m, (k, P) in enumerate(ps)
        (is_gl_panel(P) || !insorted(t, pm.tsl[k])) || continue
        for (j, y) in enumerate(P.points)
            r2 = (pm.Xs[1, t] - y[1])^2 + (pm.Xs[2, t] - y[2])^2 + (pm.Xs[3, t] - y[3])^2
            r2 == 0 && continue
            uref[t] += P.weights[j] * σ[cols[k][j]] / (4π * sqrt(r2))
            floor[t] += abs(P.weights[j] * σ[cols[k][j]]) / (4π * sqrt(r2))
        end
    end
    for k in eachindex(ps)
        uref[pm.tsl[k]] .+= pm.blocks[k] * σ[cols[k]]
        floor[pm.tsl[k]] .+= abs.(pm.blocks[k]) * abs.(σ[cols[k]])
    end
    @test all(abs.(ut .- uref) .<= 16eps() .* floor)
    # the builder's contract option takes the single layer without reuse only
    pol = DB._NodeRulePolicy(0.0)
    Xn, Nrm = DB._node_coords(itf)
    @test_throws ArgumentError DB._near_panel_blocks(itf, :dt, Xn, Nrm, DB._node_owners(itf); q = GCQNearQuad(),
                                                     policy = pol, contract = σ)
    @test_throws ArgumentError DB._near_panel_blocks(itf, :sl, Xn, nothing, DB._node_owners(itf);
                                                     q = GCQNearQuad(reuse = true), policy = pol, contract = σ)
end

@testset "pot_vs_old: the baseline's GCQPotential and potential_tensor (reported, not asserted [R4-7])" begin
    # 500 off-surface probes (nodes moved along their normals by 10^(-6 … 0) × 0.05 of the box) and 200 snapped targets
    # (nodes ± 1e-15 of the box), on a box with GCQ edges and corners and SCTL elements: the new values against a
    # test-local copy of 2e740d4's TensorPanel GCQPotential (tensor_near_row's rows, unmatched FMM3D) and against
    # potential_tensor's (its direct replacement sum); the differences carry the old engine's quadrature error and L1
    itf = pp_box(4)
    X, Nn = DB._interface_targets_normals(itf); X = Matrix{Float64}(X); Nn = Matrix{Float64}(Nn)
    rng = MersenneTwister(110)
    σ = randn(rng, DB.num_points(itf))
    ioff = rand(rng, 1:size(X, 2), 500); isn = rand(rng, 1:size(X, 2), 200)
    Toff = X[:, ioff] .+ ((rand(rng, (-1, 1), 500) .* 10.0 .^ (-6 .* rand(rng, 500))) .* 0.05)' .* Nn[:, ioff]
    Tsn = X[:, isn] .+ 1e-15 .* randn(rng, 3, 200)
    ev = GCQPotential(far = FMM3DFarField(1e-13))
    rep = Dict{String, Float64}()
    for (name, T) in (("off", Toff), ("snapped", Tsn))
        new = potential_operator(ev, itf, T) * σ
        old = ref_gcq_potential_tensor(ev, itf, T) * σ
        pt = DB.potential_tensor(itf, σ, [Tuple(T[:, t]) for t in axes(T, 2)])
        @test all(isfinite, new) && all(isfinite, pt)
        rep["$(name)_vs_old_gcqpotential"] = maximum(abs, new .- old) / maximum(abs, old)
        rep["$(name)_potential_tensor_vs_new"] = maximum(abs, pt .- new) / maximum(abs, new)
    end
    @info "pot_vs_old: max |new - old| / max |old| (2e740d4's TensorPanel GCQPotential, test-local copy)" rep
end

# ---- absorbed from gcq_batched_potential.jl ----

@testset "GCQ: batched RHS refinement and GCQPotential" begin
    # batched refinement gives the same panels as the pointwise one
    boxes = [(center = (0.0, 0.0, 0.0), Lx = 1.0, Ly = 1.0, Lz = 1.0), (center = (1.0, 0.0, 0.0), Lx = 1.0, Ly = 1.0, Lz = 1.0)]
    src = DB.PointSource((0.3, 0.1, 0.62), 1.0)
    rhs(p, n) = -DB.laplace3d_grad(src.point, p, n)
    m1 = multi_dielectric_box3d_gcq(boxes, [4.0, 2.0], 1.0; nlev = 1, n_quad = 4, rhs = rhs, rhs_atol = 1e-5)
    nb = Ref(0)
    rhsb(P, N) = (nb[] += 1; [rhs(p, n) for (p, n) in zip(P, N)])
    m2 = multi_dielectric_box3d_gcq(boxes, [4.0, 2.0], 1.0; nlev = 1, n_quad = 4, rhs_batch = rhsb, rhs_atol = 1e-5)
    key(p) = (round.(p.anchor .+ p.o, digits = 12), round(p.Lu, digits = 12), round(p.Lv, digits = 12), p.kind)
    @test sort(key.(m1.interface.panels)) == sort(key.(m2.interface.panels))
    @test length(m1.interface.panels) > 96             # it refined
    @test nb[] < 30                                    # one call per level

    # GCQPotential == potential_tensor (direct), on and near edges and corners
    itf = pp_box(3)
    X, Nn = DB._interface_targets_normals(itf)
    rng = MersenneTwister(4)
    σ = randn(rng, DB.num_points(itf))
    T = hcat(rand(rng, 3, 40) .* 2 .- 1, [0.5 + 1e-3, 0.5 + 2e-4, 0.3], [0.501, 0.499, 0.4999], X[:, 1:47:end] .+ 1e-3 .* Nn[:, 1:47:end])
    uref = DB.potential_tensor(itf, σ, [Tuple(T[:, t]) for t in axes(T, 2)])
    P = potential_operator(GCQPotential(far = FMM3DFarField(1e-13)), itf, T)
    @test size(P) == (size(T, 2), DB.num_points(itf))
    @test maximum(abs, P * σ - uref) / maximum(abs, uref) < 1e-11

    # gcq_far = :direction: the near distance of edge panels against their GCQ direction; same results at the tolerance
    Pd = potential_operator(GCQPotential(far = FMM3DFarField(1e-13), gcq_far = :direction), itf, T)
    @test maximum(abs, Pd * σ - uref) / maximum(abs, uref) < 1e-9
    ud = DB.potential_tensor(itf, σ, [Tuple(T[:, t]) for t in axes(T, 2)]; gcq_far = :direction)
    @test maximum(abs, ud - uref) / maximum(abs, uref) < 1e-9
    Cm = DB.near_corrections(GCQNearQuad(), itf)
    Cd = DB.near_corrections(GCQNearQuad(gcq_far = :direction), itf)
    @test nnz(Cd) <= nnz(Cm)
    A = DB.laplace3d_DT(itf)                       # node rule, dense
    @test norm((A + Cd) * σ - (A + Cm) * σ) / norm((A + Cm) * σ) < 1e-9
    L1 = first(DB.lhs_dielectric_box3d_gcq_fmm3d(itf, 1e-13))
    L2 = first(DB.lhs_dielectric_box3d_gcq_fmm3d(itf, 1e-13; gcq_far = :direction))
    @test norm(L2 * σ - L1 * σ) / norm(L1 * σ) < 1e-9
    @test_throws ArgumentError DB.tensor_isfar(itf.panels[1], (5.0, 5.0, 5.0); gcq_far = :nearest)
end

@testset "GL panels: potential from SCTL" begin
    G(d) = 1 / (4π * sqrt(d[1]^2 + d[2]^2 + d[3]^2))
    rng = MersenneTwister(11)
    # GL panels as proxies of order 4 (n_quad 3) and as SCTL elements themselves (n_quad 4)
    boxes = Dict(nq => pp_box(nq) for nq in (3, 4))
    for nq in (3, 4)
        itf = boxes[nq]
        ps = itf.panels
        offs = cumsum([0; DB.num_points.(ps)])
        gl = findall(is_gl_panel, ps); gcqp = setdiff(eachindex(ps), gl)
        @test !isempty(gl) && !isempty(gcqp)
        X, Nn = DB._interface_targets_normals(itf)
        σ = randn(rng, DB.num_points(itf))
        # 50 targets within 1e-3 of GL panels: GL nodes moved by 5e-4 to 1e-3 along the normal, to either side
        glnodes = reduce(vcat, [collect(offs[k]+1:offs[k+1]) for k in gl])
        idx = glnodes[rand(rng, 1:length(glnodes), 50)]
        T = X[:, idx] .+ (rand(rng, (-1, 1), 50) .* (5e-4 .+ 5e-4 .* rand(rng, 50)))' .* Nn[:, idx]
        Tt = [Tuple(T[:, t]) for t in axes(T, 2)]
        nr(x, k) = sum(ps[k].weights[j] * σ[offs[k] + j] * G(x .- ps[k].points[j]) for j in eachindex(ps[k].points))
        # the GCQ panels: their node rule where tensor_isfar accepts the pair, else the product rows (the builder's,
        # against the reference row _near_row_ref)
        gcq_part(x, qt) = sum(gcqp) do k
            xl = x .- ps[k].anchor
            DB.tensor_isfar(ps[k], xl; quad_tol = qt) ? nr(x, k) : dot(_near_row_ref(G, ps[k], xl), σ[offs[k]+1:offs[k+1]])
        end
        for qt in (1e-12, 1e-6)
            u = DB.potential_tensor(itf, σ, Tt; quad_tol = qt)
            # the GL panels: their node rule plus SCTL's correction. The two cancel down to max|u| ~ 0.06 from terms of
            # up to max|Cσ| ~ 2: the rounding is measured against that
            Cσ = sctl_gl_potential_corrections(itf, gl, T; tol = qt) * σ
            ref = [sum(k -> nr(x, k), gl) for x in Tt] .+ Cσ .+ [gcq_part(x, qt) for x in Tt]
            @test maximum(abs, u - ref) < 1e-13 * maximum(abs, Cσ)
        end
        u = DB.potential_tensor(itf, σ, Tt; quad_tol = 1e-12)
        P = potential_operator(GCQPotential(quad_tol = 1e-12), itf, T)
        @test maximum(abs, P * σ - u) / maximum(abs, u) < 1e-10
    end

    # on the surface: a target on a GL node and the same node moved by 1e-15 of the panel's size are snapped to the node,
    # so the node rule (direct or by the FMM) and SCTL's correction skip the same pair (n_quad 4: SCTL's Duffy self row)
    itf = boxes[4]
    ps = itf.panels
    σ = randn(rng, DB.num_points(itf))
    gl = findall(is_gl_panel, ps)
    diam(p) = norm(maximum(reduce(hcat, collect.(p.points)); dims = 2) - minimum(reduce(hcat, collect.(p.points)); dims = 2))
    e = normalize([0.6, -0.48, 0.64])
    for k in gl[[1, end ÷ 2, end]], j in (1, 6, 16)
        y = collect(ps[k].points[j])
        Tn = [y y .+ 1e-15 * diam(ps[k]) .* e]
        @test Tn[:, 2] != Tn[:, 1]
        un = DB.potential_tensor(itf, σ, [Tuple(Tn[:, t]) for t in 1:2]; quad_tol = 1e-12)
        ug = potential_operator(GCQPotential(quad_tol = 1e-12, far = FMM3DFarField(1e-13)), itf, Tn) * σ
        @test all(isfinite, un) && all(isfinite, ug)
        @test abs(un[2] - un[1]) <= 1e-10 * abs(un[1])
        @test abs(ug[2] - ug[1]) <= 1e-10 * abs(ug[1])
        @test abs(ug[1] - un[1]) <= 1e-10 * abs(un[1])
    end
    # beside a far target (x = 1000: FMM3D's box ~1000, its own cutoff ~2^-51 × it = 4.4e-13) the snap radius stays the
    # mesh's, max(1e-13 × the panel's size, 2^-48 × the nodes' extent) = 2e-14 (R-ll; its floor was 2^-48 × the box of
    # nodes and targets, 3.6e-12: Codex P4 1(a)). A node moved by 1e-14 is snapped: the node's value. One moved by
    # 1e-13 or 1e-12 is not, alone or beside the far target: its value is the same bit for bit (the direct sums), the
    # matched FMM3D's is finite (FMM3D's band summed directly), and it differs from the node's by the cancellation of
    # the node's term w σ / (4π δ) between the node rule and SCTL's row (L1), never by a pair skipped on one side
    far = [1000.0, 0.1, 0.2]
    k = gl[end ÷ 2]
    y = collect(ps[k].points[6])
    term(δ) = abs(ps[k].weights[6] * σ[panel_column_ranges(itf)[k][6]]) / (4π * δ)
    @test 1e-14 < 1e-13 * diam(ps[k]) < 1e-13 < 2.0^-51 * 1000
    for δ in (1e-14, 1e-13, 1e-12)
        Tn = [y y .+ δ .* e far]
        @test Tn[:, 2] != Tn[:, 1]
        un = DB.potential_tensor(itf, σ, [Tuple(Tn[:, t]) for t in axes(Tn, 2)]; quad_tol = 1e-12)
        ug = potential_operator(GCQPotential(quad_tol = 1e-12, far = FMM3DFarField(1e-13)), itf, Tn) * σ
        ud = potential_operator(GCQPotential(quad_tol = 1e-12, far = :direct), itf, Tn) * σ
        @test all(isfinite, un) && all(isfinite, ug) && all(isfinite, ud)
        @test DB.potential_tensor(itf, σ, [Tuple(Tn[:, 2])]; quad_tol = 1e-12)[1] === un[2]
        @test (potential_operator(GCQPotential(quad_tol = 1e-12, far = :direct), itf, Tn[:, 2:2]) * σ)[1] === ud[2]
        if δ < 1e-13 * diam(ps[k])
            @test un[2] == un[1] && ud[2] == ud[1]
            @test abs(ug[2] - ug[1]) <= 1e-10 * abs(ug[1])
        else
            @test abs(un[2] - un[1]) <= 1e-10 * abs(un[1]) + 64eps() * term(δ)
            @test abs(ud[2] - un[1]) <= 1e-10 * abs(un[1]) + 64eps() * term(δ)
            @test abs(ug[2] - ud[2]) <= 1e-10 * abs(un[1]) + 64eps() * term(δ)
        end
        @test abs(ug[1] - un[1]) <= 1e-10 * abs(un[1])
    end
    # on a node of a proxied GL panel (n_quad 3: proxy elements of order 4) SCTL has no self row
    p3 = boxes[3].panels[findfirst(is_gl_panel, boxes[3].panels)]
    @test_throws ArgumentError DB.potential_tensor(boxes[3], randn(rng, DB.num_points(boxes[3])), [p3.points[1]])
end

@testset "GCQPotential on the box's surface nodes" begin
    # a target on a node of a GCQ edge or corner panel: its own panel's self row (the Duffy rectangle in its fine cell),
    # the node rule, the far field's and the correction's, skipping the pair at r = 0; potential_tensor, which snaps
    # onto GL nodes only, gives such a target the same Duffy row as an on-surface point of the panel. The GL nodes get
    # SCTL's Duffy self row (n_quad 4). All nodes of an edge, a corner and a GL panel, and every 23rd node
    itf = pp_box(4)
    ps = itf.panels
    X, _ = DB._interface_targets_normals(itf)
    cols = panel_column_ranges(itf)
    sel = sort(unique([reduce(vcat, [collect(cols[findfirst(p -> p.kind == kd, ps)]) for kd in (:edge, :corner, :gl)]);
                       1:23:size(X, 2)]))
    T = X[:, sel]
    σ = randn(MersenneTwister(12), DB.num_points(itf))
    uref = DB.potential_tensor(itf, σ, [Tuple(T[:, t]) for t in axes(T, 2)])
    u = potential_operator(GCQPotential(far = FMM3DFarField(1e-13)), itf, T) * σ
    @test all(isfinite, uref) && all(isfinite, u)
    @test maximum(abs, u - uref) / maximum(abs, uref) < 3e-13
end

@testset "GCQPotential: targets within the snap radius of GCQ nodes (box)" begin
    # a target within max(1e-13 × the panel's size, 2^-48 × the extent of the nodes) of a node of a GCQ edge or corner
    # panel is moved onto the node, as onto GL nodes, so that the far field and the node rule skip the same pair:
    # the node's own value. Left where it is, it would keep FMM3D's term of that node, off by ~3e-18 wσ / δ² (δ the
    # distance), against the node rule's exact one
    itf = pp_box(4)
    ps = itf.panels
    σ = randn(MersenneTwister(13), DB.num_points(itf))
    for kd in (:edge, :corner)
        P = ps[findfirst(p -> p.kind == kd, ps)]
        @test 1e-14 < 1e-13 * DB._gl_diam(P)
        y = collect(P.points[cld(DB.num_points(P), 2)])
        T = reduce(hcat, [[y]; [y .+ s * 1e-14 .* (1:3 .== i) for i in 1:3 for s in (-1, 1)]])
        @test all(t -> T[:, t] != y, 2:7)
        u = potential_operator(GCQPotential(far = FMM3DFarField(1e-13)), itf, T) * σ
        @test all(isfinite, u) && all(==(u[1]), u)
    end
end
