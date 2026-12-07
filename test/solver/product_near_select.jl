# The one near predicate and its enclosure (src/solver/product_near.jl): gcq_near decides every (panel, target) pair
# of the GCQ builds (the Dᵀ corrections, GCQPotential, the target-driven refinement), near_enclosure bounds the targets
# it can call near, for a KD-tree search. On TensorPanels gcq_near must make exactly the decisions of the baseline's
# tensor_isfar (the near test) and _tensor_near_dirs (the refiner's directions); they are copied below from nearbase
# (2e740d4) as a test-local reference, since the package tests cannot load the baseline checkout. A script outside the
# suite compares gcq_near with the baseline's own functions on all nodes of the h = 64 triple junction and the
# orbital's points (the task report). On CurvedPanels: the planar builder's lists (polyhedron panels, η × diameter)
# and the curved builder's (curved panels, _gcq_curved_radius).
using DielectricBIE
import DielectricBIE as DB
using LinearAlgebra, Random
using Test

# ---- the reference: nearbase 2e740d4, verbatim but for the names (ref_ prefix) and the DB. of package functions ----

# src/kernel/laplace3d_tensor_near.jl:46-52
# distance from local point xl to the sub-rectangle [ua,ub]×[va,vb] of p
function ref_rect_dist(p::TensorPanel, xl, ua = 0.0, ub = 1.0, va = 0.0, vb = 1.0)
    r = xl .- p.o
    u = dot(r, p.eu) / p.Lu; v = dot(r, p.ev) / p.Lv
    uc = clamp(u, ua, ub); vc = clamp(v, va, vb)
    return norm(r .- (uc * p.Lu) .* p.eu .- (vc * p.Lv) .* p.ev)
end

# src/kernel/laplace3d_tensor_near.jl:344-350
# Bernstein-ellipse parameter of a target at reference coordinate t ∈ R and
# scaled perpendicular distance δ from the segment [-1, 1]
function ref_bernstein_rho(t, δ)
    z = complex(t, δ)
    w = abs(z + sqrt(z - 1) * sqrt(z + 1))
    return max(w, 1 / w)
end

# src/kernel/laplace3d_tensor_near.jl:368-382
function ref_tensor_isfar(p::TensorPanel, xl; quad_tol = 1e-12, η_gcq = 2.0, gcq_far::Symbol = :max)
    if DB.is_gcq(p.ru) || DB.is_gcq(p.rv)
        Lg = gcq_far === :max ? max(p.Lu, p.Lv) :
             gcq_far === :direction ? (DB.is_gcq(p.ru) && DB.is_gcq(p.rv) ? max(p.Lu, p.Lv) : DB.is_gcq(p.ru) ? p.Lu : p.Lv) :
             throw(ArgumentError("gcq_far must be :max or :direction, got :$gcq_far"))
        ref_rect_dist(p, xl) <= η_gcq * Lg && return false
    end
    r = xl .- p.o
    u = dot(r, p.eu) / p.Lu; v = dot(r, p.ev) / p.Lv; h = abs(dot(r, p.normal))
    du = max(0.0, -u, u - 1) * p.Lu; dv = max(0.0, -v, v - 1) * p.Lv
    est = 0.0
    DB.is_gcq(p.ru) || (est += ref_bernstein_rho(2u - 1, 2 * hypot(h, dv) / p.Lu)^(-2 * length(p.ru.x)))
    DB.is_gcq(p.rv) || (est += ref_bernstein_rho(2v - 1, 2 * hypot(h, du) / p.Lv)^(-2 * length(p.rv.x)))
    return est < quad_tol
end

# src/shape/box3d_gcq.jl:270-293
function ref_near_dirs(p::TensorPanel, xl; quad_tol, η_gcq, gcq_far)
    nu = nv = false
    if DB.is_gcq(p.ru) || DB.is_gcq(p.rv)
        both = DB.is_gcq(p.ru) && DB.is_gcq(p.rv)
        Lg = gcq_far === :max || both ? max(p.Lu, p.Lv) : DB.is_gcq(p.ru) ? p.Lu : p.Lv
        if ref_rect_dist(p, xl) <= η_gcq * Lg
            if gcq_far === :max || both
                nu = p.Lu >= p.Lv; nv = p.Lv >= p.Lu
            else
                nu = DB.is_gcq(p.ru); nv = DB.is_gcq(p.rv)
            end
        end
    end
    r = xl .- p.o
    u = dot(r, p.eu) / p.Lu; v = dot(r, p.ev) / p.Lv; h = abs(dot(r, p.normal))
    du = max(0.0, -u, u - 1) * p.Lu; dv = max(0.0, -v, v - 1) * p.Lv
    eu = DB.is_gcq(p.ru) ? 0.0 : ref_bernstein_rho(2u - 1, 2 * hypot(h, dv) / p.Lu)^(-2 * length(p.ru.x))
    ev = DB.is_gcq(p.rv) ? 0.0 : ref_bernstein_rho(2v - 1, 2 * hypot(h, du) / p.Lv)^(-2 * length(p.rv.x))
    if eu + ev >= quad_tol
        eu >= quad_tol / 2 && (nu = true)
        ev >= quad_tol / 2 && (nv = true)
    end
    return nu, nv
end

# src/shape/box3d_gcq.jl:297-312
function ref_target_dirs(p::TensorPanel, X, tree; quad_tol, η_gcq, gcq_far, min_size)
    L = max(p.Lu, p.Lv)
    cc = p.anchor .+ p.o .+ (p.Lu / 2) .* p.eu .+ (p.Lv / 2) .* p.ev
    n = min(length(p.ru.x), length(p.rv.x))
    ρs = quad_tol^(-1 / (2n)); As = (ρs + 1 / ρs) / 2; Bs = (ρs - 1 / ρs) / 2
    R = 1.05 * max(η_gcq * L + hypot(p.Lu, p.Lv) / 2, L / 2 * sqrt(As^2 + (1 + Bs)^2 + Bs^2))
    ok_u = p.Lu >= 2min_size; ok_v = p.Lv >= 2min_size
    nu = nv = false
    for t in DB.inrange(tree, collect(cc), R)
        xl = (X[1, t], X[2, t], X[3, t]) .- p.anchor
        a, b = ref_near_dirs(p, xl; quad_tol, η_gcq, gcq_far)
        nu |= a & ok_u; nv |= b & ok_v
        (nu || !ok_u) && (nv || !ok_v) && break
    end
    return nu, nv
end

# src/shape/box3d_gcq.jl:367-394 (the package's _target_skin, _panel_planes and _gcq_target_split: not the predicate)
function ref_target_refine(groups, X::AbstractMatrix; quad_tol::Real = 1e-10, η_gcq::Real = 2.0,
                           gcq_far::Symbol = :direction, max_depth::Int = 20, min_size::Real = 0.0, skin::Real = 0.0)
    T = Float64
    Xm = skin > 0 ? DB._target_skin(X, DB._panel_planes(p for (ps, _, _) in groups for p in ps), skin) : Matrix{Float64}(X)
    tree = DB.KDTree(Xm)
    out = [TensorPanel{T}[] for _ in groups]
    level = [(g, p) for (g, (ps, _, _)) in enumerate(groups) for p in ps]
    for depth in 0:max_depth
        isempty(level) && break
        dirs = Vector{Tuple{Bool, Bool}}(undef, length(level))
        Threads.@threads :dynamic for i in eachindex(level)
            dirs[i] = depth == max_depth ? (false, false) :
                ref_target_dirs(level[i][2], Xm, tree; quad_tol, η_gcq, gcq_far, min_size)
        end
        next = Tuple{Int, TensorPanel{T}}[]
        for (i, (g, p)) in enumerate(level)
            nu, nv = dirs[i]
            if !(nu || nv)
                push!(out[g], p)
            else
                _, gq, glc = groups[g]
                append!(next, [(g, k) for k in DB._gcq_target_split(p, nu, nv, gq, glc)])
            end
        end
        level = next
    end
    return out
end

# ---- the triple junction of studies 83/84/110 (ε irrelevant here), every vertex graded to h ----

sel_tj_boxes() = [(center = (-129.453, 10.318, -132.0), Lx = 270.0, Ly = 270.0, Lz = 270.0),
                  (center = (140.547, 10.318, -132.0), Lx = 270.0, Ly = 270.0, Lz = 270.0),
                  (center = (5.547, 10.318, 7.5), Lx = 42.95357656, Ly = 44.06001031, Lz = 9.0)]
sel_tj_mesh(h) = multi_dielectric_box3d_gcq(sel_tj_boxes(), [11.9, 3.9, 2.4], 1.0; n_quad = 12, tol = 1e-12,
                                            nlev = (v, a1, a2) -> max(0, ceil(Int, log2(max(a1, a2) / h) - 1e-12)))

# Stand-ins for the orbital's points (the package tests cannot read the study's campaign): a cloud in the slab around
# the junction (the orbital sits in the slab next to the junction plane x = 5.547), and points next to the faces and
# edges the slab and the two boxes share (z = 3, x = 5.547), 1e-2 to 1e-12 Å off them, near the four-material vertices
function sel_orbital_points(rng)
    xj, yc = 5.547, 10.318
    cloud = [xj, yc, 7.5] .+ [16.0, 16.0, 8.6] .* (rand(rng, 3, 3000) .- 0.5)
    probes = Vector{Float64}[]
    for δ in (1e-2, 1e-5, 1e-9, 1e-12), s in (-1.0, 1.0), y in (-11.71, -11.0, 0.0, yc, 32.0, 32.35)
        push!(probes, [xj + s * δ, y, 3.0 + 1.3], [xj - 3.1, y, 3.0 + s * δ], [xj + s * δ, y, 3.0 + δ],
              [-15.92 + s * δ, y, 3.0 + δ], [27.01, y, 3.0 + s * δ])
    end
    return hcat(cloud, reduce(hcat, probes))
end

# every (panel, target) pair of ps with targets X (absolute): the decisions of gcq_near and of the reference, the
# mismatches, and the near pairs that the panel's enclosure misses in a KD search of X
function sel_compare(ps, X, tree; quad_tol, η_gcq, gcq_far)
    near = zeros(Int, length(ps)); bad_near = zeros(Int, length(ps)); bad_dirs = zeros(Int, length(ps))
    missed = zeros(Int, length(ps)); cand = zeros(Int, length(ps))
    Threads.@threads :dynamic for k in eachindex(ps)
        p = ps[k]
        c, R = DB.near_enclosure(p, quad_tol, η_gcq, gcq_far)
        inside = falses(size(X, 2)); inside[DB.inrange(tree, collect(c), R)] .= true
        cand[k] = count(inside)
        for t in axes(X, 2)
            xl = (X[1, t], X[2, t], X[3, t]) .- p.anchor
            n, su, sv = DB.gcq_near(p, xl; quad_tol, η_gcq, gcq_far)
            n == !ref_tensor_isfar(p, xl; quad_tol, η_gcq, gcq_far) || (bad_near[k] += 1)
            (su, sv) == ref_near_dirs(p, xl; quad_tol, η_gcq, gcq_far) || (bad_dirs[k] += 1)
            n || continue
            near[k] += 1
            inside[t] || (missed[k] += 1)
        end
    end
    return (near = sum(near), bad_near = sum(bad_near), bad_dirs = sum(bad_dirs), missed = sum(missed), cand = sum(cand))
end

# the panels of a refinement, for comparing two of them
sel_key(p) = (p.anchor, p.o, p.eu, p.ev, p.Lu, p.Lv, p.kind, objectid(p.ru), objectid(p.rv))

@testset "gcq_near_consistency" begin
    m = sel_tj_mesh(64.0)
    itf = m.interface; ps = itf.panels
    X0, _ = DB._interface_targets_normals(itf)
    @test size(X0, 2) == 160_812 && length(ps) == 508
    rng = MersenneTwister(83)
    O = sel_orbital_points(rng)
    # the nodes, every 7th (all of them: the script outside the suite), and the orbital stand-ins
    X = hcat(Matrix{Float64}(X0[:, 1:7:end]), O)
    tree = DB.KDTree(X)
    for quad_tol in (1e-6, 1e-8, 1e-12), gcq_far in (:max, :direction)
        r = sel_compare(ps, X, tree; quad_tol, η_gcq = 2.0, gcq_far)
        @info("gcq_near vs the baseline's tensor_isfar/_tensor_near_dirs, h = 64 triple junction", quad_tol, gcq_far,
              targets = size(X, 2), panels = length(ps), near_pairs = r.near, candidates = r.cand, r.bad_near,
              r.bad_dirs, r.missed)
        @test r.near > 0
        @test r.bad_near == 0
        @test r.bad_dirs == 0
        @test r.missed == 0
    end

    # the refiner: its directions for every panel with the orbital stand-ins as targets, and a whole refinement, equal
    # to the baseline's
    Ot = DB.KDTree(O)
    for quad_tol in (1e-6, 1e-8, 1e-12), gcq_far in (:max, :direction), min_size in (0.0, 1.0)
        kw = (; quad_tol, η_gcq = 2.0, gcq_far, min_size)
        new = [DB._tensor_target_dirs(p, O, Ot; kw...) for p in ps]
        @test new == [ref_target_dirs(p, O, Ot; kw...) for p in ps]
        @test any(d -> d[1] || d[2], new)
    end
    glc = first(p.ru for p in ps if p.kind == :gl)
    cl = O[:, 1:3000]
    for (quad_tol, gcq_far) in ((1e-6, :max), (1e-8, :direction), (1e-12, :direction))
        kw = (; quad_tol, η_gcq = 2.0, gcq_far, max_depth = 6, min_size = 0.5)
        new = only(DB._gcq_target_refine([(ps, glc, glc)], cl; kw...))
        ref = only(ref_target_refine([(ps, glc, glc)], cl; kw...))
        @info "target refinement vs the baseline's" quad_tol gcq_far panels = length(ps) refined = length(new)
        @test length(new) > length(ps)
        @test sel_key.(new) == sel_key.(ref)
    end
end

@testset "gcq_near: TensorPanel API" begin
    m = sel_tj_mesh(128.0)
    ps = m.interface.panels
    p_gl = first(p for p in ps if DB.is_gl_panel(p)); p_e = first(p for p in ps if p.kind == :edge)
    xl = p_e.o .+ (0.5 * p_e.Lu) .* p_e.eu .+ (0.3 * p_e.Lv) .* p_e.ev .+ (0.1 * p_e.Lu) .* p_e.normal
    # tensor_isfar: the thin wrapper, its defaults kept; module-qualified, not exported
    @test DB.tensor_isfar(p_e, xl) == !DB.gcq_near(p_e, xl; quad_tol = 1e-12, η_gcq = 2.0, gcq_far = :max)[1]
    @test !DB.tensor_isfar(p_e, xl; quad_tol = 1e-6, gcq_far = :direction)
    @test :tensor_isfar ∉ names(DielectricBIE) && :gcq_near ∉ names(DielectricBIE) && :near_enclosure ∉ names(DielectricBIE)
    @test !isdefined(DB, :_tensor_near_dirs)
    # gcq_far: :max or :direction, on every panel (the GL×GL ones too), and in the enclosure
    for p in (p_gl, p_e)
        @test_throws ArgumentError DB.gcq_near(p, xl; quad_tol = 1e-12, η_gcq = 2.0, gcq_far = :nearest)
        @test_throws ArgumentError DB.near_enclosure(p, 1e-12, 2.0, :nearest)
        @test_throws ArgumentError DB.tensor_isfar(p, xl; gcq_far = :nearest)
    end
    # near is su || sv; a far target has no direction
    for p in ps[1:7:end], s in (0.01, 0.5, 3.0, 40.0)
        x = p.o .+ (0.3 * p.Lu) .* p.eu .+ (1.2 * p.Lv) .* p.ev .+ (s * max(p.Lu, p.Lv)) .* p.normal
        n, su, sv = DB.gcq_near(p, x; quad_tol = 1e-8, η_gcq = 2.0, gcq_far = :direction)
        @test n == (su || sv)
    end
    # the enclosure: the panel's centre, its centre; a target just past its radius, in any direction, far; the radius at
    # most the baseline's search radius (ref_target_dirs; GCQPotential had the same), on every kind of panel
    @test issubset((:gl, :edge, :corner), unique(p.kind for p in ps))
    for p in ps, quad_tol in (1e-6, 1e-8, 1e-12), gcq_far in (:max, :direction)
        c, R = DB.near_enclosure(p, quad_tol, 2.0, gcq_far)
        @test c isa NTuple{3, Float64} && R isa Float64
        @test c == p.anchor .+ p.o .+ (p.Lu / 2) .* p.eu .+ (p.Lv / 2) .* p.ev
        L = max(p.Lu, p.Lv); n = min(length(p.ru.x), length(p.rv.x))
        ρs = quad_tol^(-1 / (2n)); As = (ρs + 1 / ρs) / 2; Bs = (ρs - 1 / ρs) / 2
        @test hypot(p.Lu, p.Lv) / 2 < R <= 1.05 * max(2.0 * L + hypot(p.Lu, p.Lv) / 2, L / 2 * sqrt(As^2 + (1 + Bs)^2 + Bs^2))
        @test DB.gcq_near(p, c .- p.anchor; quad_tol, η_gcq = 2.0, gcq_far)[1]
        for d in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), Tuple(normalize([1.0, -2.0, 0.5])))
            x = c .+ (1.0001 * R) .* d
            @test !DB.gcq_near(p, x .- p.anchor; quad_tol, η_gcq = 2.0, gcq_far)[1]
        end
    end
end

# ---- CurvedPanels ----

include(joinpath(@__DIR__, "..", "shape", "lens_patches.jl"))

# the regular octahedron's polyhedron mesh (tilted faces; its panels' maps are _BilinearMap data)
function sel_octahedron(; nlev = 1, n_quad = 6)
    V = [1.0 -1.0 0.0 0.0 0.0 0.0; 0.0 0.0 1.0 -1.0 0.0 0.0; 0.0 0.0 0.0 0.0 1.0 -1.0]
    F0 = reduce(hcat, [(i == 1 ? 1 : -1) * (j == 3 ? 1 : -1) * (k == 5 ? 1 : -1) > 0 ? [i, j, k] : [i, k, j]
                       for i in (1, 2), j in (3, 4), k in (5, 6)])
    F, _ = orient_outward(V, F0)
    patches, quads = polyhedron_patches(V, F; eps_in = Inf)
    itf, _, _ = polyhedron_mesh(CurvedGeometry(patches), quads; nlev, n_quad, tol = 1e-6, corner = :gcq)
    return itf
end

@testset "gcq_near: CurvedPanels (polyhedron and curved)" begin
    rng = MersenneTwister(31)
    # polyhedron panels: the flat rule, a node within η × the panel's diameter; the lists of the planar builder (η = 1.5,
    # its default) and of η = 2.5, at the nodes and at points off the surface
    itf = sel_octahedron()
    ps = itf.panels
    @test all(P -> P.lmap isa DB._BilinearMap, ps)
    X0, N0 = DB._interface_targets_normals(itf)
    X = Matrix{Float64}(X0); Nrm = Matrix{Float64}(N0)
    frames = DB._pn_frame.(ps); diams = [DB._pn_geom(P).diam for P in ps]
    Y = hcat(X, 2.4 .* (rand(rng, 3, 400) .- 0.5), X[:, 1:5:end] .+ 1e-6 .* Nrm[:, 1:5:end])
    tree = DB.KDTree(Y)
    for η in (1.5, 2.5), gcq_far in (:max, :direction)
        tsl, _ = DB._pn_lists(ps, X, Nrm, frames, diams, η, :slp)
        @test [findall(t -> DB.gcq_near(P, Tuple(X[:, t]); η_gcq = η, gcq_far)[1], axes(X, 2)) for P in ps] == tsl
        for P in ps
            c, R = DB.near_enclosure(P, 1e-12, η, gcq_far)
            near = findall(t -> DB.gcq_near(P, Tuple(Y[:, t]); η_gcq = η, gcq_far)[1], axes(Y, 2))
            @test issubset(near, DB.inrange(tree, collect(c), R))
        end
    end
    @test_throws ArgumentError DB.gcq_near(ps[1], Tuple(X[:, 1]); η_gcq = 1.5, gcq_far = :nearest)
    @test_throws ArgumentError DB.near_enclosure(ps[1], 1e-12, 1.5, :nearest)

    # curved panels (the lens): a node within _gcq_curved_radius, the curved builder's test (_gcq_curved_nearest), for
    # the GCQ and the GL×GL panels alike
    g = CurvedGeometry(lens_patches(1.0, π / 3, π / 3, 4.0, 4.0, 1.0))
    cm = curved_gcq_mesh(g; nlev = 0, n_quad = 8, tol = 1e-6)
    cps = cm.interface.panels
    @test !any(P -> P.lmap isa DB._BilinearMap, cps) && any(DB.is_gl_panel, cps) && !all(DB.is_gl_panel, cps)
    Xc0, Nc0 = DB._interface_targets_normals(cm.interface)
    Xc = hcat(Matrix{Float64}(Xc0), 3.0 .* (rand(rng, 3, 400) .- 0.5), Xc0[:, 1:3:end] .+ 1e-7 .* Nc0[:, 1:3:end])
    ctree = DB.KDTree(Xc)
    for η_gcq in (1.0, 2.0), gcq_far in (:max, :direction), P in cps
        R0 = DB._gcq_curved_radius(P, η_gcq, gcq_far)
        cand, dmin = DB._gcq_curved_nearest(P, Xc, ctree, R0)
        near = findall(t -> DB.gcq_near(P, Tuple(Xc[:, t]); η_gcq, gcq_far)[1], axes(Xc, 2))
        @test near == sort(cand[dmin .<= R0])
        c, R = DB.near_enclosure(P, 1e-12, η_gcq, gcq_far)
        @test issubset(near, DB.inrange(ctree, collect(c), R))
        @test DB.gcq_near(P, Tuple(Xc[:, near[1]]); η_gcq, gcq_far) == (true, true, true)
    end
end
