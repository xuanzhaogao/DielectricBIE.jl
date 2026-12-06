# Geometry types of the near traversal: _AffineGeom of TensorPanels and of polyhedron panels (their _BilinearMap),
# _CurvedGeom of any other CurvedPanel; the bilinear map against the closures it replaced.
using DielectricBIE
import DielectricBIE as DB
using LinearAlgebra, Random
using Test

include(joinpath(@__DIR__, "..", "shape", "lens_patches.jl"))

# polyhedra: the regular octahedron (triangles), the PEC cube (square faces, one bilinear quadrilateral per face corner,
# as study 73 builds it) and study 108's PEC tetrahedron with four ε = 2 caps (one quadrilateral per triangle corner)
const PNG_OCT_V = [1.0 -1.0 0.0 0.0 0.0 0.0; 0.0 0.0 1.0 -1.0 0.0 0.0; 0.0 0.0 0.0 0.0 1.0 -1.0]
const PNG_OCT_F = reduce(hcat, [[i, j, k] for i in (1, 2), j in (3, 4), k in (5, 6)])

# the triangles of a convex polyhedron turned to face away from its centroid, then the library's own check
function png_polyhedron_quads(V, F)
    cen = vec(sum(V, dims = 2)) ./ size(V, 2)
    F = reduce(hcat, [dot(cross(V[:, t[2]] .- V[:, t[1]], V[:, t[3]] .- V[:, t[1]]), V[:, t[1]] .- cen) > 0 ? t : [t[1], t[3], t[2]]
                      for t in eachcol(F)])
    F, _ = orient_outward(V, F)
    patches, quads = polyhedron_patches(V, F; eps_in = 2.0)
    return CurvedGeometry(patches), quads
end

function png_corner_quads!(quads, patches, P, eps_in, eps_out)
    m = size(P, 2); g = vec(sum(P, dims = 2)) ./ m
    for a in 1:m
        c = P[:, a]; A = (P[:, mod1(a + 1, m)] .- c) ./ 2; B = (P[:, mod1(a - 1, m)] .- c) ./ 2
        q = DB.BilinearQuad(Tuple(c), Tuple(A), Tuple(B), Tuple(g .- c .- A .- B))
        push!(quads, q); push!(patches, SurfacePatch(q; eps_in, eps_out))
    end
end

function png_cube()
    V = reduce(hcat, [[x, y, z] for z in (-0.5, 0.5) for y in (-0.5, 0.5) for x in (-0.5, 0.5)])
    quads = DB.BilinearQuad[]; patches = SurfacePatch[]
    for d in 1:3, s in (-1, 1)
        p, q = mod1(d + 1, 3), mod1(d + 2, 3)                  # e_p × e_q = e_d
        pt(a, b) = (x = zeros(3); x[d] = s / 2; x[p] = a / 2; x[q] = b / 2; V[:, findfirst(j -> V[:, j] == x, axes(V, 2))])
        f = [pt(-1, -1), pt(1, -1), pt(1, 1), pt(-1, 1)]       # counterclockwise about e_d
        png_corner_quads!(quads, patches, reduce(hcat, s > 0 ? f : reverse(f)), Inf, 1.0)
    end
    return CurvedGeometry(patches), quads
end

function png_capped_tetrahedron()
    outward(V, t, inside) = dot(cross(V[:, t[2]] .- V[:, t[1]], V[:, t[3]] .- V[:, t[1]]), V[:, t[1]] .- inside) > 0 ? t : [t[1], t[3], t[2]]
    c = sqrt(6) / 4
    core = c .* [1.0 1 -1 -1; 1 -1 1 -1; 1 -1 -1 1]
    V = hcat(core, -(5 / 3) .* core)
    quads = DB.BilinearQuad[]; patches = SurfacePatch[]
    for k in 1:4
        png_corner_quads!(quads, patches, V[:, outward(V, [j for j in 1:4 if j != k], zeros(3))], Inf, 2.0)
    end
    for k in 1:4
        f = [j for j in 1:4 if j != k]; gk = vec(sum(V[:, [f; 4 + k]], dims = 2)) ./ 4
        for (i, j) in ((f[1], f[2]), (f[2], f[3]), (f[3], f[1]))
            png_corner_quads!(quads, patches, V[:, outward(V, [i, j, 4 + k], gk)], 2.0, 1.0)
        end
    end
    return CurvedGeometry(patches), quads
end

# the closures polyhedron_mesh built before the bilinear map became a type (src/shape/polyhedron_mesh.jl at a9007dc)
function png_old_lmap(q, s, U0, V0, dU, dV)
    if s == 3
        return (u, v) -> DB._bilinear_offset(q, U0, 0.0, v * dU, u * dV)
    elseif s == 1
        return (u, v) -> DB._bilinear_offset(q, 0.0, V0, u * dU, v * dV)
    else
        return (u, v) -> DB._bilinear_offset(q, U0, V0, u * dU, v * dV)
    end
end

@testset "affine_tensor_matches_lpoint: affine geometry of a TensorPanel matches its local-point map" begin
    rng = MersenneTwister(12)
    itf = single_dielectric_box3d_gcq(1.0, 2.0, 0.5, 10.0, 1.0; nlev = 2, n_quad = 5, rule = edge_gcq_rule(10.0, 1.0; tol = 1e-8))
    panels = [p for p in itf.panels if p isa TensorPanel]
    @test !isempty(panels)
    for p in panels
        g = DB._near_geom(p)
        @test g isa DB._AffineGeom && g.c == (0.0, 0.0, 0.0) && g.diam == hypot(p.Lu, p.Lv)
        size_ = maximum(abs, p.o) + p.Lu + p.Lv        # the panel's coordinate scale: 1 ulp of it
        for _ in 1:100
            u, v = rand(rng), rand(rng)
            y = g.o .+ u .* g.a .+ v .* g.b
            @test maximum(abs.(y .- DB.tensor_lpoint(p, u, v))) <= eps(1.0) * size_
        end
    end
end

@testset "_step, _jac and _admit of _AffineGeom" begin
    g = DB._AffineGeom((0.3, -0.2, 0.1), (1.0, 0.2, -0.1), (-0.1, 0.9, 0.3), (0.05, -0.04, 0.2), 2.0)
    y(u, v) = g.o .+ u .* g.a .+ v .* g.b .+ (u * v) .* g.c
    for (u, v, du, dv) in ((0.1, 0.2, 0.3, 0.4), (0.9, 0.0, 1e-3, 0.05), (0.0, 0.5, 0.2, 1e-9))
        @test all(isapprox.(DB._step(g, u, v, du, dv), y(u + du, v + dv) .- y(u, v); atol = 1e-15, rtol = 1e-13))
        yu = g.a .+ v .* g.c; yv = g.b .+ u .* g.c
        @test DB._jac(g, u, v) ≈ norm(cross(collect(yu), collect(yv))) rtol = 1e-14
        # finite differences of the point map
        h = 1e-6
        fu = (y(u + h, v) .- y(u - h, v)) ./ 2h; fv = (y(u, v + h) .- y(u, v - h)) ./ 2h
        @test DB._jac(g, u, v) ≈ norm(cross(collect(fu), collect(fv))) rtol = 1e-8
    end
    # a flat unit square: the Jacobian is 1 everywhere and a step is exact
    sq = DB._AffineGeom((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0), sqrt(2))
    @test DB._jac(sq, 0.3, 0.7) == 1.0 && DB._step(sq, 0.3, 0.7, 0.1, 0.2) == (0.1, 0.2, 0.0)
    # admission of a box for a target: d ≥ (1 + 2 η_leaf) × the box's circumradius (the whole square: centre (0.5, 0.5, 0),
    # radius √2/2), the target x = y(ur, vr) + w (here the foot (0, 0) and w = x)
    box(u0, u1, v0, v1) = DB._NearBox(1, u0, u1, 1, v0, v1, DB._ORIGIN0, DB._ORIGIN0, 0, 0)
    T = DB._NearTargets(zeros(4), zeros(4), [0.5 0.5 0.5 0.5; 0.5 0.5 0.5 2.65; 10.0 1.0 0.0 0.0], nothing)
    @test DB._admit(sq, box(0.0, 1.0, 0.0, 1.0), T, 1)
    @test !DB._admit(sq, box(0.0, 1.0, 0.0, 1.0), T, 2)
    @test !DB._admit(sq, box(0.0, 1.0, 0.0, 1.0), T, 3)
    @test DB._admit(sq, box(0.0, 0.1, 0.0, 0.1), T, 2)                  # a small box of the same panel is far from it
    @test DB._admit(sq, box(0.0, 1.0, 0.0, 1.0), T, 4) && !DB._admit(sq, box(0.0, 1.0, 0.0, 1.0), T, 4; η_leaf = 1.5)
    @test DB._split_dirs(sq, box(0.0, 1.0, 0.0, 1.0), T, 1) == (true, true)
    @test DB._split_dirs(sq, box(0.0, 0.2, 0.0, 1.0), T, 1) == (false, true)   # more than twice as long in v
end

@testset "bilinear_map_bitwise: _BilinearMap reproduces the closures of polyhedron_mesh bit for bit" begin
    for (name, (g, quads)) in (("cube", png_cube()),
                               ("octahedron", png_polyhedron_quads(PNG_OCT_V, PNG_OCT_F)),
                               ("capped tetrahedron", png_capped_tetrahedron()))
        nlev = 2
        itf, _, _ = polyhedron_mesh(g, quads; nlev, n_quad = 5, tol = 1e-8, corner = :gcq)
        rects = polyhedron_quad_rects(nlev)
        @test length(itf.panels) == length(quads) * length(rects)
        i = 0
        for k in eachindex(quads), (U0, U1, V0, V1, s) in rects
            P = itf.panels[i += 1]
            @test P.lmap isa DB._BilinearMap
            q = quads[k]; dU = U1 - U0; dV = V1 - V0
            old = png_old_lmap(q, s, U0, V0, dU, dV)
            ref = DB.CurvedPanel(P.anchor, old, P.ru, P.rv; kind = P.kind, flip = P.flip, dmap = P.dmap)
            @test P.lpoints == ref.lpoints && P.points == ref.points && P.normals == ref.normals && P.weights == ref.weights
            @test all(P.lmap(u, v) == old(u, v) for (u, v) in ((0.0, 0.0), (1.0, 0.0), (0.3, 0.9), (1.0, 1.0)))
        end
    end
end

@testset "side_curves: _BilinearMap affine coefficients and side curves" begin
    for (g, quads) in (png_polyhedron_quads(PNG_OCT_V, PNG_OCT_F), png_cube())
        itf, _, _ = polyhedron_mesh(g, quads; nlev = 1, n_quad = 4, tol = 1e-6, corner = :gcq)
        for P in itf.panels
            m = P.lmap
            o, a, b, c = DB._affine_coeffs(m)
            @test o == (0.0, 0.0, 0.0)
            for (u, v) in ((0.2, 0.7), (1.0, 1.0), (0.9, 0.1))
                y = o .+ u .* a .+ v .* b .+ (u * v) .* c
                scale = maximum(abs, a) + maximum(abs, b) + maximum(abs, c)
                @test maximum(abs.(y .- m(u, v))) <= 4 * eps(1.0) * scale
            end
            @test m.geom_id == objectid(g)
            # a labelled side lies on its curve: the curve (a straight patch side) through the side's line
            for j in 1:4
                id = m.side_curves[j]; id == 0 && continue
                q0, d = j == 1 ? (o, b) : j == 2 ? (o, a) : j == 3 ? (o .+ a, b .+ c) : (o .+ b, a .+ c)
                x = collect(g.curves[id].midpoint) .- collect(P.anchor) .- collect(q0)
                @test norm(cross(x, collect(d))) <= 1e-12 * norm(collect(d))
            end
        end
        # one panel per kind at nlev 1 (rects: edge V = 0 (swapped), edge U = 0, GL × GL, corner); side order u = 0,
        # v = 0, u = 1, v = 1 in the panel's own (u, v), 0 inside a patch
        for k in eachindex(quads)
            sc = g.side_curve[:, k]
            Ps = itf.panels[4(k - 1) .+ (1:4)]
            # (g.side_curve's rows: the patch sides U = 0, U = 1, V = 0, V = 1)
            @test Ps[1].lmap.swap && Ps[1].lmap.side_curves == (sc[3], 0, 0, sc[2])
            @test !Ps[2].lmap.swap && Ps[2].lmap.side_curves == (sc[1], 0, 0, sc[4])
            @test !Ps[3].lmap.swap && Ps[3].lmap.side_curves == (0, 0, sc[2], sc[4])
            @test !Ps[4].lmap.swap && Ps[4].lmap.side_curves == (sc[1], sc[3], 0, 0)
        end
    end
end

@testset "near_geom_dispatch" begin
    box = single_dielectric_box3d_gcq(1.0, 1.0, 1.0, 10.0, 1.0; nlev = 1, n_quad = 4, rule = edge_gcq_rule(10.0, 1.0; tol = 1e-8))
    @test DB._near_geom(first(p for p in box.panels if p isa TensorPanel)) isa DB._AffineGeom
    g, quads = png_polyhedron_quads(PNG_OCT_V, PNG_OCT_F)
    itf, _, _ = polyhedron_mesh(g, quads; nlev = 1, n_quad = 4, tol = 1e-6, corner = :gcq)
    ga = DB._near_geom(itf.panels[3])
    @test ga isa DB._AffineGeom && ga.diam > 0
    @test (ga.o, ga.a, ga.b, ga.c) == DB._affine_coeffs(itf.panels[3].lmap)
    # a parallelogram has no bilinear term
    par = DB.BilinearQuad((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 0.0))
    rg = DB.gl_tensor_rule(3)
    Pp = DB.CurvedPanel(par((0.0), 0.0), DB._BilinearMap(par, 0.0, 0.0, 1.0, 1.0, false, (0, 0, 0, 0), UInt(0)), rg, rg)
    gp = DB._near_geom(Pp)
    @test gp isa DB._AffineGeom && gp.c == (0.0, 0.0, 0.0) && gp.a == (1.0, 0.0, 0.0) && gp.b == (0.0, 2.0, 0.0)
    # any other CurvedPanel: a lens patch panel
    lens = curved_gcq_mesh(CurvedGeometry(lens_patches(1.0, π / 3, π / 4, 4.0, 4.0, 1.0)); nlev = 1, n_quad = 4, tol = 1e-6)
    gc = DB._near_geom(first(lens.interface.panels))
    @test gc isa DB._CurvedGeom && gc.diam > 0 && gc.P === first(lens.interface.panels)
end
