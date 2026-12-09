# Snapping (src/solver/near_blocks.jl: _snap_targets) [R2-4]: the node a potential target is moved onto, and the panel
# nodes it then lies on (its owners). Selection and ownership only: the integrated rows (one row per target and source
# panel, every coincident node term skipped, SCTL's element-local self rows) are product_near_potential.jl's (and Task
# 5.2's for curved panels). The old helpers,
# now forwarding adapters (_snap_to_gl_nodes, _snap_hbox), against test-local verbatim copies of 2e740d4's on that
# commit's test cases.
using DielectricBIE
import DielectricBIE as DB
using LinearAlgebra, Random
using Test
include("near_baseline_refs.jl")             # ref_snap_to_gl_nodes, ref_snap_hbox
include(joinpath(@__DIR__, "..", "shape", "lens_patches.jl"))

# a panel for the snapping alone: its stored nodes (no tensor rules: _owner_of's NaN parameters, local_x the node)
snap_panel(pts) = (points = [Float64.(p) for p in pts],)
okey(ow) = [(o.panel, o.node) for o in ow]

@testset "snap_shared_coordinate: two panels' nodes at one coordinate, both owners" begin
    # node 2 of panel 1 and node 1 of panel 2 at (0.5, 0.25, 0): a target on it and one 1e-15 off it (the snap radius
    # is max(1e-13 × the panel's size, 2^-48 × the extent) ≈ 6e-14) move onto it and own both nodes; one 1e-6 off stays
    P1 = snap_panel([(0.0, 0.0, 0.0), (0.5, 0.25, 0.0), (0.0, 0.5, 0.0)])
    P2 = snap_panel([(0.5, 0.25, 0.0), (1.0, 0.0, 0.0), (1.0, 0.5, 0.0)])
    ps = [P1, P2]
    y = [0.5, 0.25, 0.0]
    X = [y y .+ [1e-15, 0, 0] y .+ [0, 1e-6, 0]]
    Xs, owners = DB._snap_targets(ps, :all, X)
    @test Xs[:, 1] == y && Xs[:, 2] == y && Xs[:, 3] == X[:, 3]
    @test okey.(owners) == [[(1, 2), (2, 1)], [(1, 2), (2, 1)], NTuple{2, Int}[]]
    @test owners[1] == [DB._owner_of(P1, 1, 2, 1), DB._owner_of(P2, 2, 1, 1)]
    # the owners are exactly the pairs that the far sum and the node rule skip at Xs (_skip_pair, rcut = 0: r² = 0):
    # each owner's coincident pair once, as the far backend does [Review Focus 3]
    pol = DB._NodeRulePolicy(0.0)
    for t in axes(X, 2), (k, P) in enumerate(ps), (j, yj) in enumerate(P.points)
        r2 = (Xs[1, t] - yj[1])^2 + (Xs[2, t] - yj[2])^2 + (Xs[3, t] - yj[3])^2
        @test DB._skip_pair(r2, pol.rcut2) == ((k, j) in okey(owners[t]))
    end
    # the order and repeats of `eligible` do not matter; a panel left out owns nothing
    @test DB._snap_targets(ps, :all, X; eligible = [2, 1, 2]) == (Xs, owners)
    Xs2, ow2 = DB._snap_targets(ps, :all, X; eligible = [2])
    @test Xs2 == Xs && okey.(ow2) == [[(2, 1)], [(2, 1)], NTuple{2, Int}[]]

    # TensorPanels: two copies of one GL(4) × GL(4) panel (panels 1 and 3) around another (2): a target 1e-15 of the
    # panel's size off node 7 owns node 7 of both copies, each with its parameters and anchor-frame coordinates
    g = DB.gl_tensor_rule(4)
    P = TensorPanel((0.0, 0.0, 1.0), (0.3, 0.1, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.5, 0.4, g, g,
                    :gl, 1)
    Q = TensorPanel((0.0, 0.0, 1.0), (0.8, 0.1, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.5, 0.4, g, g,
                    :gl, 1)
    yt = collect(P.points[7])
    Xt = [yt yt .+ 1e-15 * DB._gl_diam(P) .* normalize([0.3, -0.5, 0.8])]
    Xst, owt = DB._snap_targets([P, Q, P], :all, Xt)
    @test Xst == [yt yt]
    @test all(ow -> ow == [DB._owner_of(P, 1, 7, 4), DB._owner_of(P, 3, 7, 4)], owt)
    @test owt[1][1].u == g.x[2] && owt[1][1].v == g.x[3] && owt[1][1].local_x == DB.tensor_lpoint(P, g.x[2], g.x[3])
end

@testset "snap_alias_one_panel: nodes of one panel rounded to one coordinate" begin
    # a GL(4) × GL(4) TensorPanel 1e-17 long in u at x = 1: its four u-nodes at each v round to one coordinate, while
    # their anchor-frame coordinates (u Lu, v Lv, 0) differ. A target on such a coordinate, or 1e-15 off it, owns all
    # four, in node order; the panel's row is integrated once, at the parameters of the lowest node index
    # (_placing_owner, the builder's choice), and every coincident node term is skipped (all four are at r = 0)
    g = DB.gl_tensor_rule(4)
    P = TensorPanel((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1e-17, 0.5,
                    g, g, :gl, 1)
    Q = TensorPanel((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.5, 0.5, g, g,
                    :gl, 2)
    al = (2, 6, 10, 14)                                  # (u-node iu, v-node 2) for iu = 1..4
    @test all(j -> P.points[j] == P.points[2], al)
    @test allunique([DB._owner_of(P, 2, j, 4).local_x for j in al])
    y = collect(P.points[2])
    X = [y y .+ [0.0, 1e-15, 0.0]]
    Xs, owners = DB._snap_targets([Q, P], :all, X)        # P is panel 2
    pol = DB._NodeRulePolicy(0.0)
    for t in 1:2
        @test Xs[:, t] == y
        @test owners[t] == [DB._owner_of(P, 2, j, 4) for j in al]
        o = DB._placing_owner(owners[t], 2)
        @test o.node == 2 && o.u == g.x[1] && o.v == g.x[2]
        @test count(yj -> DB._skip_pair(sum(abs2, Xs[:, t] .- yj), pol.rcut2), P.points) == length(al)
    end
end

@testset "snap_overlapping_balls: the nearest node, a tie to the lower (panel, node)" begin
    # a = node 2 of panel 1 at 0, b and c = nodes 1 and 2 of panel 2 at h and 2h on the x axis (h = 2^-45, 2.8e-14),
    # within each other's snap radius (1.4e-13); d = node 1 of panel 3 (a panel 1e-3 across: radius 2^-48 × extent,
    # 7e-15) at (0, 6e-14, 0). Targets: nearer a; nearer b; halfway between a and b, and between b and c (exact
    # dyadic ties); and one nearer d than a but outside d's own radius (a's)
    h = 2.0^-45
    P1 = snap_panel([(1.0, 1.0, 0.0), (0.0, 0.0, 0.0)])
    P2 = snap_panel([(h, 0.0, 0.0), (2h, 0.0, 0.0), (1.0, -1.0, 0.0)])
    P3 = snap_panel([(0.0, 6e-14, 0.0), (0.0, 6e-14 + 1e-3, 0.0)])
    ps = [P1, P2, P3]
    X = [h/4 9h/8 h/2 3h/2 0.0;
         0.0 0.0  0.0 0.0  4e-14;
         0.0 0.0  0.0 0.0  0.0]
    Xs, owners = DB._snap_targets(ps, :all, X)
    @test okey.(owners) == [[(1, 2)], [(2, 1)], [(1, 2)], [(2, 1)], [(1, 2)]]
    @test Xs == [0.0 h 0.0 h 0.0; zeros(2, 5)]
    # the tie goes to the lower (panel, node), not to a point: with the panels swapped, b (now panel 1) takes it
    _, ow = DB._snap_targets([P2, P1, P3], :all, X)
    @test okey(ow[3]) == [(1, 1)]
    # the baseline's helper let the last node in `gl` order win (c here, the farther one; a with the panels swapped):
    # the adapters differ from 2e740d4 only where snap balls overlap, which no test case of that commit has
    # (snap_adapters)
    @test ref_snap_to_gl_nodes(ps, 1:3, X)[:, 3] == [2h, 0.0, 0.0]
    @test ref_snap_to_gl_nodes([P2, P1, P3], 1:3, X)[:, 3] == [0.0, 0.0, 0.0]
    # deterministic: the same for every order of `eligible`, every order of the targets, a target alone, and the threads
    # (each target is decided alone, from its own candidates; the floor of the radius is the mesh's, _snap_floor: the
    # nodes' extent, whatever the other targets are)
    rng = MersenneTwister(3)
    Xr = hcat(X, [2.5h .* rand(rng, 1, 200); 1e-13 .* rand(rng, 1, 200); zeros(1, 200)])
    @test DB._snap_floor(ps) == 2.0^-48 * 2.0                # (the nodes span 2 in y)
    Xsr, owr = DB._snap_targets(ps, :all, Xr)
    @test DB._snap_targets(ps, :all, Xr; eligible = [3, 1, 2]) == (Xsr, owr)
    @test DB._snap_targets(ps, :all, Xr; hbox = DB._snap_floor(ps)) == (Xsr, owr)
    p = randperm(rng, size(Xr, 2))
    Xsp, owp = DB._snap_targets(ps, :all, Xr[:, p])
    @test Xsp == Xsr[:, p] && owp == owr[p]
    @test all(t -> DB._snap_targets(ps, :all, Xr[:, t:t]) == (Xsr[:, t:t], owr[t:t]), axes(Xr, 2))
    # a target far out (1e6) beside them changes none of them (the floor 2^-48 × the extent of nodes and targets, 3.6e-9
    # with it, snapped them all onto a: Codex P4 1(a))
    Xsf, owf = DB._snap_targets(ps, :all, hcat(Xr, [1e6, 0.0, 0.0]))
    @test Xsf[:, 1:end - 1] == Xsr && owf[1:end - 1] == owr && isempty(owf[end])
    @test all(!isempty, owr)                    # every target here is within a's ball at least
end

@testset "snap_exact_kept: a target on a node stays" begin
    # a target equal to node b's coordinate stays there, though node a of a lower (panel, node) lies within its snap
    # radius (h away); one on no node within any radius stays too, bit for bit, and owns nothing
    h = 2.0^-45
    P1 = snap_panel([(1.0, 1.0, 0.0), (0.0, 0.0, 0.0)])
    P2 = snap_panel([(h, 0.0, 0.0), (1.0, -1.0, 0.0)])
    ps = [P1, P2]
    X = [h 0.25; 0.0 -0.1; 0.0 1e-9]
    Xs, owners = DB._snap_targets(ps, :all, X)
    @test Xs == X && okey.(owners) == [[(2, 1)], NTuple{2, Int}[]]
    # An adjacent coordinate rounds onto the stored node.
    cp = (h + 2.0^-97, 2.0^-90, 0.0)
    Xc = hcat(X, collect(cp))
    Xs, owners = DB._snap_targets(ps, :all, Xc)
    @test Xs == [X [h, 0.0, 0.0]]
    @test okey.(owners) == [[(2, 1)], NTuple{2, Int}[], [(2, 1)]]
    @test owners[1][1].local_x == DB._owner_of(ps[2], 2, 1, 1).local_x
    # scope :none (planar probes): nothing moves; a target equal to a stored node owns it all the same, with the record
    # of :all (scope decides where targets move, not what they lie on: Codex P4 3(b)), the others own nothing
    Xn, own = DB._snap_targets(ps, :none, Xc)
    @test Xn == Xc && okey.(own) == [[(2, 1)], NTuple{2, Int}[], NTuple{2, Int}[]]
    @test own[1] == DB._snap_targets(ps, :all, Xc)[2][1]
    @test DB._snap_targets(ps, :all, zeros(3, 0)) == (zeros(3, 0), Vector{DB._Owner}[])
    @test_throws ArgumentError DB._snap_targets(ps, :some, X)
    @test_throws ArgumentError DB._snap_targets(ps, :all, X; eligible = [3])
    @test_throws DimensionMismatch DB._snap_targets(ps, :all, zeros(2, 1))

    # scope :gl (potential_tensor's): moved onto the GL×GL panels' nodes only; a target 1e-15 of its size off a GCQ edge
    # panel's node is neither moved onto it nor owns it, as under :all it does; one on that node owns it under both (and
    # under :none), the same record; the GL nodes under both
    itf = single_dielectric_box3d_gcq(1.0, 1.0, 1.0, 10.0, 1.0; nlev = 1, n_quad = 4,
                                      rule = edge_gcq_rule(10.0, 1.0; tol = 1e-4))
    bp = itf.panels
    ke = findfirst(p -> p.kind == :edge, bp); kg = findfirst(is_gl_panel, bp)
    ye = collect(bp[ke].points[5]); yg = collect(bp[kg].points[5])
    e = normalize([0.6, -0.48, 0.64])
    Xb = [ye ye .+ 1e-15 * DB._gl_diam(bp[ke]) .* e yg yg .+ 1e-15 * DB._gl_diam(bp[kg]) .* e]
    Xa, owa = DB._snap_targets(bp, :all, Xb)
    @test Xa == [ye ye yg yg] && okey.(owa) == [[(ke, 5)], [(ke, 5)], [(kg, 5)], [(kg, 5)]]
    @test owa[1][1] == DB._owner_of(bp[ke], ke, 5, length(bp[ke].rv.x))
    Xg, owg = DB._snap_targets(bp, :gl, Xb)
    @test Xg[:, 1:2] == Xb[:, 1:2] && owg[1] == owa[1] && isempty(owg[2])
    @test Xg[:, 3:4] == [yg yg] && owg[3:4] == owa[3:4]
    Xn, own = DB._snap_targets(bp, :none, Xb)
    @test Xn == Xb && own[1] == owa[1] && own[3] == owa[3] && isempty(own[2]) && isempty(own[4])
end

@testset "snap_shared_panel_nodes: stable order under an eligible-panel subset" begin
    P1 = snap_panel([(0.0, 0.0, 0.0), (0.5, 0.25, 0.0), (0.0, 0.5, 0.0)])
    P2 = snap_panel([(0.5, 0.25, 0.0), (1.0, 0.0, 0.0), (1.0, 0.5, 0.0)])
    ps = [P1, P2]
    c1 = (0.5 + 2.0^-53, 0.25, 0.0); c2 = (0.5, 0.25 - 2.0^-55, 2.0^-80)
    y = [0.5, 0.25, 0.0]
    X = [y collect(c1) collect(c2) y .+ [0.0, 1e-15, 0.0]]
    for el in (nothing, [2, 1])
        Xs, owners = DB._snap_targets(ps, :all, X; eligible = el)
        @test Xs == [y y y y]
        for ow in owners
            @test okey(ow) == [(1, 2), (2, 1)]
        end
    end
end

@testset "snap_adapters: _snap_to_gl_nodes and _snap_hbox unchanged on 2e740d4's test cases" begin
    # the targets of every 2e740d4 test that reached the old helpers (test/solver/gcq_batched_potential.jl,
    # test/ext/sctl_curved.jl, test/shape/polyhedron_mesh.jl's potential_tensor): the adapters' moved targets, `hit`
    # and hbox bit for bit equal to the baseline's verbatim copies, with gl = all panels (GCQPotential) and the GL×GL
    # ones (potential_tensor)
    nmoved = Ref(0); nhit = Ref(0)
    function same(ps, T; name)
        T = Matrix{Float64}(T)
        hb = DB._snap_hbox(ps, T)
        @test hb === ref_snap_hbox(ps, T)
        for gl in (eachindex(ps), findall(is_gl_panel, ps))
            hit = fill((0, 0), size(T, 2)); rhit = fill((0, 0), size(T, 2))
            Xs = DB._snap_to_gl_nodes(ps, gl, T; hit, hbox = hb)
            Xr = ref_snap_to_gl_nodes(ps, gl, T; hit = rhit, hbox = hb)
            ok = Xs == Xr && hit == rhit && DB._snap_to_gl_nodes(ps, gl, T) == ref_snap_to_gl_nodes(ps, gl, T)
            ok || @info "snap_adapters: $name differs" gl = length(gl)
            @test ok
            nmoved[] += count(t -> Xr[:, t] != T[:, t], axes(T, 2))
            nhit[] += count(!=((0, 0)), rhit)
        end
    end
    # gcq_batched_potential.jl: GCQPotential vs potential_tensor on and near edges and corners (n_quad 3)
    ε = 10.0
    itf = single_dielectric_box3d_gcq(1.0, 1.0, 1.0, ε, 1.0; nlev = 1, n_quad = 3,
                                      rule = edge_gcq_rule(ε, 1.0; tol = 1e-4))
    X, Nn = DB._interface_targets_normals(itf)
    rng = MersenneTwister(4)
    randn(rng, DB.num_points(itf))
    T = hcat(rand(rng, 3, 40) .* 2 .- 1, [0.5 + 1e-3, 0.5 + 2e-4, 0.3], [0.501, 0.499, 0.4999],
             X[:, 1:47:end] .+ 1e-3 .* Nn[:, 1:47:end])
    same(itf.panels, T; name = "edges and corners")
    # GL panels: off-surface near GL nodes (n_quad 3 and 4), on a GL node and 1e-15 of the panel's size off it, the same
    # beside a target 1000 away (the floor 2^-48 × box), on a proxied panel's node
    boxes = Dict(nq => single_dielectric_box3d_gcq(1.0, 1.0, 1.0, ε, 1.0; nlev = 1, n_quad = nq,
                                                   rule = edge_gcq_rule(ε, 1.0; tol = 1e-4)) for nq in (3, 4))
    rng = MersenneTwister(11)
    for nq in (3, 4)
        b = boxes[nq]; ps = b.panels
        offs = cumsum([0; DB.num_points.(ps)])
        gl = findall(is_gl_panel, ps)
        Xb, Nb = DB._interface_targets_normals(b)
        randn(rng, DB.num_points(b))
        glnodes = reduce(vcat, [collect(offs[k]+1:offs[k+1]) for k in gl])
        idx = glnodes[rand(rng, 1:length(glnodes), 50)]
        Tb = Xb[:, idx] .+ (rand(rng, (-1, 1), 50) .* (5e-4 .+ 5e-4 .* rand(rng, 50)))' .* Nb[:, idx]
        same(ps, Tb; name = "GL near, n_quad $nq")
    end
    ps = boxes[4].panels
    gl = findall(is_gl_panel, ps)
    e = normalize([0.6, -0.48, 0.64])
    for k in gl[[1, end ÷ 2, end]], j in (1, 6, 16)
        y = collect(ps[k].points[j])
        same(ps, [y y .+ 1e-15 * DB._gl_diam(ps[k]) .* e]; name = "GL node $k/$j")
    end
    y = collect(ps[gl[end ÷ 2]].points[6])
    for δ in (1e-13, 1e-12)
        same(ps, [y y .+ δ .* e [1000.0, 0.1, 0.2]]; name = "GL node, far target, δ = $δ")
    end
    p3 = boxes[3].panels
    same(p3, reshape(collect(p3[findfirst(is_gl_panel, p3)].points[1]), 3, 1); name = "proxied GL node")
    # GCQPotential on the box's surface nodes (n_quad 4): the nodes of an edge, a corner and a GL panel, every 23rd node
    Xb, _ = DB._interface_targets_normals(boxes[4])
    cols = panel_column_ranges(boxes[4])
    sel = sort(unique([reduce(vcat, [collect(cols[findfirst(p -> p.kind == kd, ps)]) for kd in (:edge, :corner, :gl)]);
                       1:23:size(Xb, 2)]))
    same(ps, Xb[:, sel]; name = "surface nodes")
    # targets within the snap radius of GCQ nodes: a node ± 1e-14 along each axis
    for kd in (:edge, :corner)
        P = ps[findfirst(p -> p.kind == kd, ps)]
        y = collect(P.points[cld(DB.num_points(P), 2)])
        same(ps, reduce(hcat, [[y]; [y .+ s * 1e-14 .* (1:3 .== i) for i in 1:3 for s in (-1, 1)]]); name = "GCQ $kd")
    end
    # sctl_curved.jl, GCQPotential (curved) on the split sphere: nodes, non-node surface points, shared boundaries,
    # interior points, ± 1e-12 along the normal; a node and 1e-14 off it
    g = CurvedGeometry(lens_patches(1.0, π / 2, π / 2, 2.0, 8.0, 1.0))
    m = curved_gcq_mesh(g; nlev = 0, n_quad = 8, tol = 1e-6)
    cps = m.interface.panels
    gcq = findall(!is_gl_panel, cps)
    pt(P, u, v) = P.anchor .+ DB.curved_lpoint(P, u, v)
    XN = reduce(vcat, [p.points for p in cps])[1:5:end]
    rng = MersenneTwister(6)
    s1 = cps[gcq[1]].ru.segs[1][2]
    S = [pt(cps[k], 2s1 + (1 - 2s1) * rand(rng), rand(rng)) for k in rand(rng, gcq, 10)]
    B = [pt(cps[k], c...) for k in gcq[[1, 10, 20]] for c in ((0.37, 0.0), (0.61, 1.0), (1.0, 0.43), (1.0, 1.0))]
    Xc, Nc = DB._interface_targets_normals(m.interface)
    Xc = Matrix{Float64}(Xc); Nc = Matrix{Float64}(Nc)
    same(cps, hcat(reduce(hcat, collect.([XN; S; B])), Xc[:, 2:37:end] .+ 1e-12 .* Nc[:, 2:37:end],
                   Xc[:, 2:37:end] .- 1e-12 .* Nc[:, 2:37:end]); name = "curved")
    y = cps[gcq[2]].points[20]; ny = cps[gcq[2]].normals[20]
    same(cps, [collect(y) collect(y .+ 1e-14 .* ny)]; name = "curved node")
    # polyhedron_mesh.jl: potential_tensor on one TensorPanel at its own nodes
    P = TensorPanel((0.0, 0.0, 1.0), (0.2, -0.1, 0.4), (0.0, 0.0, 0.0), Tuple(normalize([1.0, 0.2, 0.0])),
                    Tuple(normalize([-0.2, 1.0, 0.0])), 0.3, 0.2, DB.gl_tensor_rule(6), DB.gl_tensor_rule(5), :gl, 1)
    same([P], reduce(hcat, collect.(P.points)); name = "TensorPanel nodes")
    # the cases do snap targets: onto nodes they were off, and onto the nodes they are on (the counts printed only if not)
    ok = nmoved[] >= 30 && nhit[] >= 1000
    ok || @info "snap_adapters: targets moved $(nmoved[]), snapped $(nhit[]) (both gl sets)"
    @test ok
end
