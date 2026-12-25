using DielectricBIE
import DielectricBIE as DB
using LinearAlgebra, SparseArrays
using Test

# the regular octahedron conv(±e_i): 8 triangles, 12 edges with dihedral angle arccos(-1/3)
const OCT_V = [1.0 -1.0 0.0 0.0 0.0 0.0; 0.0 0.0 1.0 -1.0 0.0 0.0; 0.0 0.0 0.0 0.0 1.0 -1.0]
# outward: (i, j, k) is positively oriented when the signs of ±x, ±y, ±z multiply to +1
const OCT_F = reduce(hcat, [(i == 1 ? 1 : -1) * (j == 3 ? 1 : -1) * (k == 5 ? 1 : -1) > 0 ? [i, j, k] : [i, k, j]
                           for i in (1, 2), j in (3, 4), k in (5, 6)])

@testset "OBJ input and orientation" begin
    f = tempname() * ".obj"
    open(f, "w") do io
        for x in eachcol(OCT_V)
            println(io, "v ", join(x .* 0.618034, " "))         # six-digit golden ratio, snapped below
        end
        for t in eachcol(OCT_F)
            println(io, "f ", join(["$i/$i" for i in t], " "))
        end
    end
    V, F = read_obj(f; snap = [(sqrt(5) - 1) / 2])
    @test V == OCT_V .* ((sqrt(5) - 1) / 2)
    F2, vol = orient_outward(V, F)
    @test vol ≈ 4 / 3 * ((sqrt(5) - 1) / 2)^3
    @test orient_outward(V, F2[[1, 3, 2], :])[1] == F2
    @test_throws ArgumentError orient_outward(V, F[:, 1:7])            # not closed
end

@testset "polyhedron mesh: the GCQ rules' grid_tol" begin
    # the default grid_tol = :auto refines the fine grid until the family is resolved to tol (the study-73 pipeline);
    # nothing keeps the bare dyadic grid (no certificate); other values are refused
    F, _ = orient_outward(OCT_V, OCT_F)
    patches, quads = polyhedron_patches(OCT_V, F; eps_in = Inf)
    g = CurvedGeometry(patches)
    _, rules, _ = polyhedron_mesh(g, quads; nlev = 1, n_quad = 6, tol = 1e-10, corner = :gcq)
    for r in values(rules)
        c = DB.gcq_certificate(r)
        @test c["grid_tol"] == 1e-10 && c["component_resolution"] <= 1e-10
    end
    _, rules0, _ = polyhedron_mesh(g, quads; nlev = 1, n_quad = 6, tol = 1e-10, corner = :gcq, grid_tol = nothing)
    @test all(r -> isempty(DB.gcq_certificate(r)), values(rules0))
    @test_throws ArgumentError polyhedron_mesh(g, quads; nlev = 1, tol = 1e-10, grid_tol = :fine)
end

@testset "polyhedron mesh without the integer powers" begin
    # the octahedron's edges (arccos(-1/3), an irrational multiple of π) have no integer density power: the rule without
    # the chain s^n has the same panels and fewer (or as many) nodes
    F, _ = orient_outward(OCT_V, OCT_F)
    patches, quads = polyhedron_patches(OCT_V, F; eps_in = 2.0)
    g = CurvedGeometry(patches)
    kw = (; nlev = 1, n_quad = 5, tol = 1e-8, corner = :gcq)
    ii, ri, _ = polyhedron_mesh(g, quads; kw...)
    iN, rN, _ = polyhedron_mesh(g, quads; kw..., integers = false)
    rr, rn = only(values(ri)), only(values(rN))
    @test length(iN.panels) == length(ii.panels) && length(rn.x) <= length(rr.x) && DB.num_points(iN) <= DB.num_points(ii)
    @test !(0.0 in round.(DB.gcq_global_interp(rn).q .+ rn.pw, digits = 9))   # s^0 is not in its family
    @test 0.0 in round.(DB.gcq_global_interp(rr).q .+ rr.pw, digits = 9)
end

@testset "polyhedron mesh: the cut-off qmax of the GCQ families" begin
    F, _ = orient_outward(OCT_V, OCT_F)
    patches, quads = polyhedron_patches(OCT_V, F; eps_in = Inf)
    g = CurvedGeometry(patches)
    kw = (; nlev = 1, n_quad = 5, tol = 1e-10, corner = :gcq)
    top(rule) = maximum(DB.gcq_global_interp(rule).q .+ rule.pw)       # the largest exponent of its family
    i0, r0, _ = polyhedron_mesh(g, quads; kw...)
    iq, rq, _ = polyhedron_mesh(g, quads; kw..., qmax = 12.0)
    @test top(only(values(rq))) <= 12 + 1e-9 < top(only(values(r0)))
    @test length(iq.panels) == length(i0.panels) && DB.num_points(iq) < DB.num_points(i0)
    # a cut-off beyond gmax brings in the powers up to it, not only their integer shifts
    _, rh, ph = polyhedron_mesh(g, quads; kw..., gmax = 4.0, qmax = 12.0)
    @test maximum(maximum, filter(!isempty, ph)) > 11
    @test only(values(rh)).x == only(values(rq)).x
end

@testset "polyhedron mesh and planar near quadrature" begin
    F, _ = orient_outward(OCT_V, OCT_F)
    patches, quads = polyhedron_patches(OCT_V, F; eps_in = 2.0)
    g = CurvedGeometry(patches)
    @test length(polyhedron_quad_rects(2)) == 7
    itf, rules, powers = polyhedron_mesh(g, quads; nlev = 1, n_quad = 5, tol = 1e-6, corner = :gcq)
    @test length(itf.panels) == 8 * 3 * 4
    @test sum(DB.all_weights(itf)) ≈ 8 * sqrt(3) / 2 rtol = 1e-7         # area (8 triangles of side √2), to the rule's tol
    @test length(rules) == 1                                              # one junction for all 12 edges
    # rows reused between congruent panels agree with rows computed per panel: on the 6 corner panels of two
    # triangles sharing an edge (the three quadrilaterals of an equilateral triangle are congruent)
    m0, _, _ = polyhedron_mesh(g, quads; nlev = 0, tol = 1e-4, corner = :gcq)
    itf0 = DB.DielectricInterface{CurvedPanel, Float64}(m0.panels[1:6], m0.eps_in[1:6], m0.eps_out[1:6])
    C1 = DB.near_corrections(PlanarProductNearQuad(), itf0)
    C0 = DB.near_corrections(PlanarProductNearQuad(symmetry = false), itf0)
    @test norm(C1 - C0, Inf) < 1e-12 * norm(C0, Inf)
    # a charge inside: the total induced charge is 1 - 1/ε
    src = PointSource((0.1, 0.05, 0.02), 1.0)
    A = dielectric_operator(itf; far = SCTLFarField(tol = 1e-12), near = PlanarProductNearQuad())
    σ, st = solve_dielectric_box3d_gcq(A, rhs_dielectric_box3d(itf, src, 2.0), itf; rtol = 1e-12)
    @test st.solved
    @test abs(dot(DB.all_weights(itf), σ) / 0.5 - 1) < 1e-4
    # single-layer potential: continuous across a face, and the node rule far away
    c = sum(OCT_V[:, F[:, 1]]; dims = 2)[:] ./ 3; n = normalize(c)
    u = planar_slp_potential(itf, σ, hcat(c .+ 1e-8 .* n, c .- 1e-8 .* n, [0.0, 0.0, 20.0]))
    @test abs(u[1] - u[2]) < 1e-7 * abs(u[1])
    X = reduce(vcat, [p.points for p in itf.panels]); w = DB.all_weights(itf)
    @test u[3] ≈ sum(w[j] * σ[j] / (4π * norm(collect(X[j]) .- [0.0, 0.0, 20.0])) for j in eachindex(w)) rtol = 1e-13
end

# ∫ dA / (4π |x0 - y|) over the convex polygon c (vertices in order) for x0 in its plane (n its normal): signed triangles
# (x0, a, b), each h (asinh(t_b / h) - asinh(t_a / h)), h the distance of x0 to the line ab, t along it from the foot
function polygon_slp(c, x0, n)
    s = 0.0
    for k in eachindex(c)
        a = c[k]; b = c[mod1(k + 1, length(c))]
        e = (b - a) / norm(b - a)
        f = a + dot(x0 - a, e) * e
        h = norm(x0 - f)
        h == 0 && continue
        s += sign(dot(cross(a - x0, b - x0), n)) * h * (asinh(dot(b - f, e) / h) - asinh(dot(a - f, e) / h))
    end
    return abs(s) / (4π)
end

@testset "single layer on the surface" begin
    # a GL × GL panel, σ = 1: against the closed form at its own nodes
    F, _ = orient_outward(OCT_V, OCT_F)
    patches, quads = polyhedron_patches(OCT_V, F; eps_in = 2.0)
    itf, _, _ = polyhedron_mesh(CurvedGeometry(patches), quads; nlev = 1, n_quad = 5, tol = 1e-6, corner = :gcq)
    P = first(P for P in itf.panels if P.kind == :gl)
    one = DB.DielectricInterface{CurvedPanel, Float64}([P], [2.0], [1.0])
    u = planar_slp_nodes(one, ones(DB.num_points(P)))
    c = [collect(DB.curved_lpoint(P, s, t)) for (s, t) in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))]
    ue = [polygon_slp(c, collect(y .- P.anchor), collect(P.normals[1])) for y in P.points]
    @test maximum(abs.(u .- ue) ./ ue) < 1e-12
    # GCQ edge and corner panels (PEC rules of a cube, GCQ in one or both directions) as CurvedPanels of the same map
    # and rules, a random density: against potential_tensor's product integration on the TensorPanels
    rule = DB.edge_gcq_rule(DB.edge_density_powers(Inf, 1.0; gmax = 2.0); tol = 1e-6, qmax = 12.0)
    cube = single_dielectric_box3d_gcq(1.0, 1.0, 1.0, Inf, 1.0; nlev = 1, n_quad = 6, rule)
    for kind in (:edge, :corner)
        T = first(P for P in cube.panels if P.kind == kind)
        C = CurvedPanel(T.anchor, (u, v) -> T.o .+ (u * T.Lu) .* T.eu .+ (v * T.Lv) .* T.ev, T.ru, T.rv; kind,
                        dmap = (u, v) -> (T.Lu .* T.eu, T.Lv .* T.ev))
        @test maximum(norm(collect(x .- y)) for (x, y) in zip(C.points, T.points)) < 1e-14
        σ = randn(DB.num_points(T))
        ut = DB.potential_tensor(DB.DielectricInterface{typeof(T), Float64}([T], [Inf], [1.0]), σ, T.points; quad_tol = 1e-16)
        # (the one rule: own-cell self rows and the moment builder's clusters, exact for every density of the span)
        uc = planar_slp_nodes(DB.DielectricInterface{CurvedPanel, Float64}([C], [Inf], [1.0]), σ)
        @test maximum(abs.(uc .- ut)) < 1e-12 * maximum(abs.(ut))
    end
    # σ = 1 (in the GCQ span to the rule's tol) on GCQ × GL and GCQ × GCQ panels: the closed form at their own nodes
    itf12, _, _ = polyhedron_mesh(CurvedGeometry(patches), quads; nlev = 1, n_quad = 6, tol = 1e-12, corner = :gcq)
    for kind in (:edge, :corner)
        P = first(P for P in itf12.panels if P.kind == kind)
        u = planar_slp_nodes(DB.DielectricInterface{CurvedPanel, Float64}([P], [2.0], [1.0]), ones(DB.num_points(P)))
        c = [collect(DB.curved_lpoint(P, s, t)) for (s, t) in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))]
        ue = [polygon_slp(c, collect(y), collect(P.normals[1])) for y in P.lpoints]
        @test maximum(abs.(u .- ue) ./ ue) < 1e-11
    end
end

# The exact panel geometry of polyhedron_mesh in BigFloat: the point (u, v) of panel K (the bilinear quadrilaterals'
# Float64 data taken as exact, the panels in polyhedron_mesh's order)
function exact_point(quads, nlev, K, u, v)
    rects = polyhedron_quad_rects(nlev)
    k, r = divrem(K - 1, length(rects)) .+ 1
    q = quads[k]; U0, U1, V0, V1, s = big.(rects[r])
    U, V = s == 3 ? (U0 + big(v) * (U1 - U0), big(u) * V1) : s == 1 ? (big(u) * U1, V0 + big(v) * (V1 - V0)) :
                    (U0 + big(u) * (U1 - U0), V0 + big(v) * (V1 - V0))
    return big.(collect(q.c)) .+ U .* big.(collect(q.A)) .+ V .* big.(collect(q.B)) .+ (U * V) .* big.(collect(q.C))
end

# ∫_P (x - y) / |x - y|³ dA(y) over the planar polygon c (vertices in order, BigFloat): n Ω + Σ_e ν_e ln((R_a + R_b + L) /
# (R_a + R_b - L)), Ω = ∫ n·(x - y) / |x - y|³ dA the signed solid angle (fan of triangles, Van Oosterom-Strackee),
# ν_e the in-plane outward normal of side e (the in-plane part by the divergence theorem in the plane)
function polygon_field(c, x)
    n = cross(c[2] - c[1], c[3] - c[1]); n = n / norm(n)
    Ω = sum(2 * atan(dot(a, cross(b, d)), norm(a) * norm(b) * norm(d) + dot(a, b) * norm(d) + dot(a, d) * norm(b) +
                                          dot(b, d) * norm(a))
            for (a, b, d) in ((c[1] - x, c[k] - x, c[k + 1] - x) for k in 2:length(c) - 1))
    F = -Ω .* n
    for k in eachindex(c)
        a = c[k]; b = c[mod1(k + 1, length(c))]
        L = norm(b - a); Ra = norm(a - x); Rb = norm(b - x)
        F = F .+ (cross(b - a, n) / L) .* log((Ra + Rb + L) / (Ra + Rb - L))
    end
    return F
end

@testset "Dᵀ rows at nodes beside an edge" begin
    setprecision(BigFloat, 256) do
        # the field of a polygon against its far-field limit (the closed form's signs)
        c = [big.([0.0, 0.0, 0.0]), big.([1.0, 0.0, 0.0]), big.([1.0, 1.0, 0.0]), big.([0.0, 1.0, 0.0])]
        x = big.([0.5, 0.5, 1000.0]); F = polygon_field(c, x)
        @test Float64(norm(F .- (x .- big.([0.5, 0.5, 0.0])) ./ norm(x .- big.([0.5, 0.5, 0.0]))^3)) < 1e-5 * Float64(norm(F))
        # two faces of a perfect-conductor octahedron sharing an edge, as given and turned and moved away from the
        # origin (generic coordinates): σ = 1 (in the GCQ span, p1 < 0), the Dᵀ row sums at the nodes beside the edge on
        # the other face (down to 2.6e-7 of the panel from it) against the closed form. Differences of Float64 positions
        # left 1.2e-11 and 2.7e-11; the check itself is good to ~2e-12 (the node rule, up to ~2e4, added back to C). The
        # same panels with their maps as plain closures (`wrapped`: flat callable maps, whose shared sides are located
        # geometrically) are held to the same bound: placed by projection instead, they erred by 1.6e-11 and 4.1e-11
        F0, _ = orient_outward(OCT_V, OCT_F)
        ta = 1; tb = findfirst(t -> t != ta && length(intersect(F0[:, t], F0[:, ta])) == 2, axes(F0, 2))
        ax = normalize([0.3, -0.81, 0.47]); K = [0 -ax[3] ax[2]; ax[3] 0 -ax[1]; -ax[2] ax[1] 0]
        rot = I + sin(0.7310281) * K + (1 - cos(0.7310281)) * K^2
        wrap(P) = CurvedPanel(P.anchor, (u, v) -> P.lmap(u, v), P.ru, P.rv; kind = P.kind, flip = P.flip, dmap = P.dmap)
        for V in (OCT_V, rot * OCT_V .+ [37.3, -51.9, 93.1]), wrapped in (false, true)
            patches, quads = polyhedron_patches(V, F0; eps_in = Inf)
            nlev = 1; npq = length(polyhedron_quad_rects(nlev))
            itf, _, _ = polyhedron_mesh(CurvedGeometry(patches), quads; nlev, n_quad = 6, tol = 1e-14, corner = :gcq)
            sel = [K for t in (ta, tb) for k in 3(t - 1) + 1:3t for K in (k - 1) * npq + 1:k * npq]
            sub = DB.DielectricInterface{CurvedPanel, Float64}(wrapped ? wrap.(itf.panels[sel]) : itf.panels[sel],
                                                              itf.eps_in[sel], itf.eps_out[sel])
            @test all(P -> (P.lmap isa DB._BilinearMap) != wrapped, sub.panels)
            C = DB.near_corrections(PlanarProductNearQuad(), sub)
            X, N = DB._interface_targets_normals(sub); X = Matrix{Float64}(X); N = Matrix{Float64}(N)
            offs = cumsum([0; DB.num_points.(sub.panels)])
            owner(t) = searchsortedlast(offs, t - 1)
            worst = 0.0; count = 0
            for (k, P) in enumerate(sub.panels)
                P.kind == :gl && continue
                cols = offs[k] + 1:offs[k + 1]
                corners = [exact_point(quads, nlev, sel[k], s, t) for (s, t) in ((0, 0), (1, 0), (1, 1), (0, 1))]
                ts = unique(C[:, cols].rowval)
                # targets on the other triangle within 1e-4 of P's diameter of P
                diam = maximum(norm(collect(a .- b)) for a in P.points for b in P.points)
                ts = filter(ts) do t
                    (sel[owner(t)] - 1) ÷ (3npq) != (sel[k] - 1) ÷ (3npq) &&
                        minimum(norm(X[:, t] .- collect(y)) for y in P.points) < 1e-4 * diam
                end
                isempty(ts) && continue
                rows = Matrix(C[ts, cols]) .+ DB.dt_node_rule_block(sub, k, X[:, ts], N[:, ts])
                for (r, t) in enumerate(ts)
                    Pt = sub.panels[owner(t)]; j = t - offs[owner(t)]; nv = length(Pt.rv.x)
                    xe = exact_point(quads, nlev, sel[owner(t)], Pt.ru.x[(j - 1) ÷ nv + 1], Pt.rv.x[(j - 1) % nv + 1])
                    ref = Float64(dot(big.(N[:, t]), polygon_field(corners, xe)) / (4 * big(π)))
                    worst = max(worst, abs(sum(rows[r, :]) - ref) / max(1.0, abs(ref)))
                    count += 1
                end
            end
            @test count > 50
            @test worst < 5e-12
            @info "Dᵀ row sums beside an edge" wrapped worst count
        end
    end
end

@testset "Dᵀ near corrections: the in-plane nodes of small panels get the exact row 0" begin
    # Panels 3e-4 across (nlev = 12) at O(1) positions with non-dyadic coordinates: their nodes lie off the panel's
    # plane by the rounding of absolute positions (~3e-17, 1.1e-13 of the diameter). Dᵀ vanishes in the plane, so a
    # panel's own nodes and the other nodes in its plane get the exact row 0, not a product integral (an own node's
    # would hit r = 0: NaN); their correction is minus the node rule, which cancels the far field's term for the pair
    # (not 0, as the nodes lie off the plane).
    patches, quads = polyhedron_patches(OCT_V, OCT_F; eps_in = Inf)
    itf, _, _ = polyhedron_mesh(CurvedGeometry(patches), quads; nlev = 12, n_quad = 4, tol = 1e-4, corner = :gcq)
    k = findlast(P -> P.kind == :gl, itf.panels)               # a GL panel of the last level, at a vertex
    P = itf.panels[k]
    @test DB._pn_geom(P).diam < 1e-3
    X = reduce(hcat, [collect(y) for y in P.points])
    @test maximum(abs.(X' * collect(P.normals[1]) .- dot(collect(P.anchor), collect(P.normals[1])))) > 1e-13 * DB._pn_geom(P).diam
    one = DB.DielectricInterface{CurvedPanel, Float64}([P], [Inf], [1.0])
    C = near_corrections(PlanarProductNearQuad(), one)
    n = DB.num_points(P)
    @test nnz(C) == n^2                                        # every node is a target, all in the panel's plane
    @test all(isfinite, nonzeros(C))
    @test Matrix(C) == -DB.dt_node_rule_block(one, 1, collect(1:n))   # minus the node rule, bit for bit
end

@testset "Duffy corner panels" begin
    patches, quads = polyhedron_patches(OCT_V, OCT_F; eps_in = Inf)
    g = CurvedGeometry(patches)
    calls = NTuple{3, Float64}[]
    powers(c) = (push!(calls, c); [-0.58, 0.19])
    itf, rules, _ = polyhedron_mesh(g, quads; nlev = 1, corner = :vertex, vertex_powers = powers,
                                    vertex_floor = 1e-5, tol = 1e-9)
    @test length(calls) == length(unique(calls)) == 6
    @test length(itf.panels) == 5length(quads)
    @test sum(DB.all_weights(itf)) ≈ 4sqrt(3) rtol = 1e-8
    for (k, q) in enumerate(quads)
        p, t = itf.panels[5k - 1:5k]
        @test p.ru === t.ru === itf.panels[4].ru
        @test p.ru.pw == -0.58 && minimum(p.ru.x) >= 1e-5
        @test p.rv === t.rv === only(values(rules))
        for (P, side, edge) in ((p, 3, q.A), (t, 1, q.B))
            @test P.kind == :corner && P.lmap isa DB._BilinearMap
            @test P.lmap.side_curves == (0, g.side_curve[side, k], 0, 0)
            @test P.lmap(0.25, 0.0) == 0.125 .* edge
            @test collect(P.anchor .+ P.lmap(1.0, 1.0)) ≈ collect(q(0.5, 0.5))
            @test dot(P.normals[1], itf.panels[5k - 2].normals[1]) ≈ 1
        end
    end
end

@testset "Mellin exponents of polyhedron vertices" begin
    # Study 78, vertex_exponents.txt, λ = 1. Its last contour stops short of
    # 7, so include the last octahedron root from the same pencil centred at 7.
    cube = [0.4541737343014, 1.2308703076124, 1.7842661874605, 2.1176121883964, 2.5145002416219,
           3.0566911101252, 3.1680129347282, 3.3253756862345, 3.7918593846191, 4.0498569310170,
           4.1615275227753, 4.1941422415211, 4.4785494868756, 4.5649517996185, 5.0323438087516,
           5.2340699633615, 5.3655754955867, 5.3830265025625, 5.7867134216728, 5.7972697957239,
           6.0115607400787, 6.0214675587570, 6.1180252868941, 6.1976418042218, 6.5108228583394,
           6.5854543081255, 6.5915173126618]
    octa = [0.4172147982809, 1.1906571970925, 1.7146578687434, 2.0734860423614, 2.1059947162480,
           2.3235467660367, 2.4345197526233, 2.9971992408563, 3.0424086224908, 3.2228839200453,
           3.3018977695864, 3.6612904665619, 3.6899980934168, 4.0174991708707, 4.0190567403942,
           4.1581126777899, 4.2734277021925, 4.4154792120631, 4.5403625013845, 4.7999462045098,
           4.9408127310254, 5.0132487572979, 5.0566678004211, 5.0811588201553, 5.0942087381878,
           5.3339898227343, 5.5420534553222, 5.6295964515190, 5.7947425530766, 5.8339336773711,
           6.0039722461545, 6.0061623312242, 6.0416505141504, 6.1984924776938, 6.2047960704687,
           6.2321829232813, 6.5467886169304, 6.8042460698555, 6.8522990214299, 6.9950544776708]
    # Triangulating the six faces adds coplanar neighbours to the fans.
    V = reduce(hcat, [[x, y, z] for z in (0., 1.) for y in (0., 1.) for x in (0., 1.)])
    faces = [(1, 5, 7, 3), (2, 4, 8, 6), (1, 2, 6, 5), (3, 7, 8, 4), (1, 3, 4, 2), (5, 6, 8, 7)]
    F = reduce(hcat, [t for (a, b, c, d) in faces for t in ([a, b, c], [a, c, d])])
    for (v, f, ref) in ((V, F, cube), (OCT_V, OCT_F, octa))
        patches, quads = polyhedron_patches(v, f; eps_in = Inf)
        g = CurvedGeometry(patches)
        powers = DB._vertex_density_powers(g, quads)
        p = first(values(powers))
        @test all(q -> q === p, values(powers))
        @test p .+ 1 ≈ ref atol = 5e-11
        v === V && @test p[1] + 1 ≈ 0.454173734301360 atol = 1e-13
    end
    patches, quads = polyhedron_patches(OCT_V, OCT_F; eps_in = 10.0)
    itf, _, _ = polyhedron_mesh(CurvedGeometry(patches), quads; nlev = 0, corner = :vertex)
    @test length(itf.panels) == 48
    r = first(itf.panels).ru
    @test all(P -> P.ru === r, itf.panels)
    @test minimum(r.x) >= 1e-6
    @test 1 + r.pw ≈ 0.586308340830376 atol = 1e-12
    @test itf.panels[1].lmap.side_curves[3] != 0
    # qmax cuts the radial family too: fewer nodes, the same surface area.
    cut, _, _ = polyhedron_mesh(CurvedGeometry(patches), quads; nlev = 0, corner = :vertex, qmax = 12.0)
    @test length(first(cut.panels).ru.x) < length(r.x)
    @test sum(DB.all_weights(cut)) ≈ 4sqrt(3) rtol = 1e-9

    @testset "Self and diagonal seam on the two triangles of a slanted quad" begin
        pair = DielectricInterface{CurvedPanel, Float64}(itf.panels[1:2], itf.eps_in[1:2], itf.eps_out[1:2])
        X, N = DB._node_coords(pair)
        ts, B, _ = DB._near_panel_blocks(pair, :dt, X, N, DB._node_owners(pair); q = GCQNearQuad(),
                                          policy = DB.node_rule_policy(:direct, X), node_rule = false)
        @test all(t -> length(t) == size(X, 2), ts)
        @test all(iszero, B)
        # For σ = 1 the two single layers add to the closed form on the original quadrilateral.
        q = quads[1]
        c = [collect(x) for x in ((0.0, 0.0, 0.0), q.A, q.A .+ q.B .+ q.C, q.B)]
        u = potential_operator(GCQPotential(far = :direct, summation = :replace), pair, X) * ones(size(X, 2))
        ue = [polygon_slp(c, collect(y), collect(P.normals[1])) for P in pair.panels for y in P.lpoints]
        @test maximum(abs.(u .- ue) ./ ue) < 1e-10
    end
end

# Unit cubes in the given octants. Triangulate each interface once, on the
# side of higher permittivity, so the diagonal of a square is a smooth seam.
function octant_patches(boxes)
    patches, quads = SurfacePatch[], DB.BilinearQuad[]
    e = Matrix(1.0I, 3, 3)
    for (o, eps_in) in boxes, d in 1:3, s in (-1, 1)
        neighbour = Base.setindex(o, o[d] + 2s, d)
        eps_out = get(boxes, neighbour, 1.0)
        eps_in > eps_out || continue
        c = (collect(o) .+ s .* e[:, d]) ./ 2
        u, v = e[:, mod1(d + 1, 3)] / 2, s * e[:, mod1(d + 2, 3)] / 2
        V = [c-u-v c+u-v c+u+v c-u+v]
        p, q = polyhedron_patches(V, [1 1; 2 3; 3 4]; eps_in, eps_out)
        append!(patches, p)
        append!(quads, q)
    end
    return CurvedGeometry(patches), quads
end

@testset "Vertex networks" begin
    # The apex of the inverted square pyramid in study 78's dented cube.
    V = [-0.5 0.5 0.5 -0.5 0.0; -0.5 -0.5 0.5 0.5 0.0; 0.5 0.5 0.5 0.5 0.25]
    F = [1 2 3 4 1 1; 2 3 4 1 3 4; 5 5 5 5 2 3]
    patches, quads = polyhedron_patches(V, F; eps_in = Inf)
    C = DB._vertex_cone(CurvedGeometry(patches), quads, [3, 6, 9, 12])
    @test length(C) == 4 && all(a -> a.n[3] > 0, C)
    @test first(DB._cone_exponents(C)) ≈ 0.864739386634905 atol = 1e-11

    A = Dict((1, 1, 1) => 10.0, (1, 1, -1) => 2.0)
    B = Dict((1, 1, 1) => 10.0, (-1, 1, 1) => 2.0, (1, -1, 1) => 50.0)
    touching = Dict((1, 1, 1) => 10.0, (-1, -1, -1) => 10.0)
    origin(g, q) = DB._vertex_cone(g, q, findall(t -> t.c == (0., 0., 0.), q))
    for (boxes, m, ref) in (
        (A, 5, [0.658670218305, 1.110847924764, 1.206803452429, 1.796379947646, 2.037882025878]),
        (B, 7, [0.656558367699, 1.057679478264, 1.265245337966, 1.749636085555, 1.990159671459]),
        (touching, 6, [0.299784401901, 1.386105073331, 1.490197032075]))
        g, qs = octant_patches(boxes)
        arcs = origin(g, qs)
        @test length(arcs) == m
        @test DB._cone_exponents(arcs)[1:length(ref)] ≈ ref atol = 1e-11
        if boxes === B
            other = DB._vertex_cone(g, qs, findall(t -> t.c == (0., 0., 1.), qs))
            @test DB._congruent_cones(arcs, reverse(other))   # reflection, different arc order
        end
    end

    g, qs = octant_patches(A)
    itf, _, _ = polyhedron_mesh(g, qs; nlev = 0, corner = :vertex, tol = 1e-5)
    @test length(itf.panels) == 2length(qs)
    shared = [itf.panels[2k].ru for (k, q) in enumerate(qs) if q.c[3] == 0]
    @test all(r -> r === first(shared), shared)
    @test 1 + first(shared).pw ≈ 0.658670218305 atol = 1e-11
    override, _, _ = polyhedron_mesh(g, qs; nlev = 0, corner = :vertex, vertex_powers = c -> [-0.2], tol = 1e-5)
    @test all(p -> p.ru.pw == -0.2, override.panels)

    # Without the internal interface in A this is a straight wedge. Its
    # two noninteger edge exponents recur with every integer shift.
    wedge = origin(octant_patches(Dict(o => 10.0 for o in keys(A)))...)
    @test [a.length for a in wedge] ≈ [π, π]
    γ = 2acos((9/11) / 2) / π
    @test DB._cone_exponents(wedge) ≈ sort([γ .+ (0:6); (2 - γ) .+ (0:5)]) atol = 1e-11

    # Removing both internal interfaces in B leaves a flat reentrant face.
    reentrant = origin(octant_patches(Dict(o => 10.0 for o in keys(B)))...)
    @test sort([a.length for a in reentrant]) ≈ [π/2, π/2, 3π/2]
    r = DB._cone_exponents(reentrant)
    @test first(r) ≈ 0.759859994569505 atol = 1e-11
    @test last(r) ≈ 6.995606676438 atol = 1e-10

    # Weak contrast leaves two distinct roots very close to the pole at 1.
    weak = origin(octant_patches(Dict((1, 1, 1) => 1.000001))...)
    @test DB._cone_exponents(weak)[1:2] ≈ [0.999999840845099, 1.000000079577437] atol = 1e-12
end

@testset "Vertex corners with edge_powers need vertex_powers" begin
    patches, quads = polyhedron_patches(OCT_V, OCT_F; eps_in = 10.0)
    g = CurvedGeometry(patches)
    kw = (; nlev = 0, corner = :vertex, tol = 1e-6, edge_powers = c -> nothing)
    @test_throws "vertex_powers" polyhedron_mesh(g, quads; kw...)
    itf, _, _ = polyhedron_mesh(g, quads; kw..., vertex_powers = c -> [-0.4])
    @test length(itf.panels) == 48
end
