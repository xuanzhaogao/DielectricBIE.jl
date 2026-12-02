# Single dielectric box with GCQ edge panels.
#
# Each face is split into four quadrants, one per box vertex. Each quadrant
# [0,a1]×[0,a2] (local axes along the two edges leaving the vertex) is split
# 2×2 toward the vertex `nlev` times; at each level the two children touching
# one edge are edge panels (weighted GCQ across the edge × Gauss-Legendre along
# it), the fourth child is Gauss-Legendre × Gauss-Legendre, and the final
# vertex child is the corner panel: GCQ × GCQ (`corner = :gcq`, the edge rule in
# both directions) or GL × GL (`corner = :gl`). There is no refinement along
# the edges: the GCQ rule resolves the edge singularity on panels of any length.
#
# With `rhs` given, panels are then split until their tensor rule interpolates
# rhs(point, normal) to `rhs_atol` (absolute, on a 10 × 10 grid of interior test
# points, as in `single_dielectric_box3d_rhs_adaptive`; across an edge whose rule's
# family does not hold the constant, i.e. a positive density power, e.g. between two
# perfect conductors, or a family without the integer powers, by Gauss-Legendre
# interpolation instead, see `_rhs_test_rule`): GL panels split
# 2×2; an edge panel splits along the edge (two edge panels) and/or across it (an edge
# panel next to the edge and a GL panel beyond it), in the direction that is
# unresolved; a corner panel splits like one more vertex level.
#
# Last, Gauss-Legendre × Gauss-Legendre panels above the aspect ratio GL_MAX_ASPECT (e.g. on the long faces of
# an elongated box) are cut along their longer side (`_split_gl_aspect`).
#
# Each edge may have its own rule (`edge_rule`), e.g. when several boxes meet along
# an edge; a GCQ × GCQ corner panel then takes, in each direction, the rule of the
# edge it is measured from. Plane ids are geometric (axis, coordinate), so faces of
# different boxes lying in one plane are recognised as coplanar (D^T vanishes).

"""
    single_dielectric_box3d_gcq(Lx, Ly, Lz, eps_in, eps_out; nlev=2, n_quad=8,
                                corner=:gcq, tol=1e-10, rule=nothing, corner_rule=nothing,
                                edge_rule=nothing, center=(0,0,0),
                                rhs=nothing, rhs_atol=1e-10, max_depth=30, integers=true)

Box [-Lx/2, Lx/2] × [-Ly/2, Ly/2] × [-Lz/2, Lz/2] with permittivity `eps_in`
in a medium `eps_out`, discretized with `TensorPanel`s (see the file header).
`n_quad` is the Gauss-Legendre order: an Int, or a function `level -> order`
for the panels created at refinement level 1..nlev (the corner panel has level
nlev). `rule` may pass a prebuilt `EdgeGCQRule`; by default one is built for
the right-angle edge with `edge_gcq_rule(eps_in, eps_out; tol, integers)`. A GCQ × GCQ
corner panel uses `corner_rule` if given, else `rule`. `edge_rule(m, axis)`, if
given, returns the `EdgeGCQRule` for the edge with midpoint `m` along coordinate
`axis` (or `nothing` for the default); the box is centred at `center`. `rhs(p, n)`
switches on the RHS-adaptive splitting to `rhs_atol`. Gauss-Legendre × Gauss-Legendre panels are
then cut along their longer side to aspect ratio ≤ `GL_MAX_ASPECT`.
"""
function single_dielectric_box3d_gcq(Lx::T, Ly::T, Lz::T, eps_in::T, eps_out::T;
                                     nlev::Int = 2, n_quad = 8, corner::Symbol = :gcq,
                                     tol::Real = 1e-10, rule = nothing, corner_rule = nothing,
                                     edge_rule = nothing, center = (zero(T), zero(T), zero(T)),
                                     rhs = nothing, rhs_atol::Real = 1e-10,
                                     max_depth::Int = 30, integers::Bool = true) where T
    corner in (:gcq, :gl) || throw(ArgumentError("corner must be :gcq or :gl"))
    er = rule === nothing ? edge_gcq_rule(eps_in, eps_out; tol, integers) : rule
    gq = gcq_tensor_rule(er)
    glcache = Dict{Int, TensorRule1D}()
    glk(k) = (n = n_quad isa Integer ? n_quad : n_quad(k); get!(() -> gl_tensor_rule(n), glcache, n))
    rc = corner == :gl ? glk(max(nlev, 1)) : corner_rule === nothing ? gq : gcq_tensor_rule(corner_rule)
    h = (Lx / 2, Ly / 2, Lz / 2)
    unit(k) = ntuple(i -> i == k ? one(T) : zero(T), 3)
    # tensor rule of the edge leaving vertex c along d (one TensorRule1D per EdgeGCQRule,
    # so near rows of equal rules are shared)
    trules = IdDict{Any, TensorRule1D}()
    erule(c, d) = begin
        edge_rule === nothing && return gq
        ax = findfirst(!=(0), d)
        r = edge_rule(c .+ h[ax] .* d, ax)
        r === nothing ? gq : get!(() -> gcq_tensor_rule(r), trules, r)
    end
    faces = [(3, +1), (3, -1), (1, +1), (1, -1), (2, +1), (2, -1)]    # (axis, sign)
    planeid(ax, x) = Int(hash((ax, round(x, digits = 12))) >> 2)
    panels = TensorPanel{T}[]
    for (ax, sg) in faces
        nrm = sg .* unit(ax)
        fid = planeid(ax, center[ax] + sg * h[ax])
        t1, t2 = [k for k in 1:3 if k != ax]
        for s1 in (-1, 1), s2 in (-1, 1)
            c = ntuple(i -> center[i] + (i == ax ? sg * h[ax] : (i == t1 ? s1 * h[t1] : s2 * h[t2])), 3)
            d1 = (-s1) .* unit(t1)            # along the edge leaving c, into the face
            d2 = (-s2) .* unit(t2)
            g1, g2 = erule(c, d1), erule(c, d2)   # rules across the edges along d1, d2
            quad = TensorPanel{T}[]
            a1, a2 = h[t1], h[t2]
            for k in 1:nlev
                b1, b2 = a1 / 2, a2 / 2
                gl = glk(k)
                # child touching the edge along d1 (β = 0): GCQ across = d2
                push!(quad, TensorPanel(nrm, c, b1 .* d1, d2, d1, b2, b1, g1, gl, :edge, fid))
                # child touching the edge along d2 (α = 0): GCQ across = d1
                push!(quad, TensorPanel(nrm, c, b2 .* d2, d1, d2, b1, b2, g2, gl, :edge, fid))
                # interior child
                push!(quad, TensorPanel(nrm, c, b1 .* d1 .+ b2 .* d2, d1, d2, b1, b2, gl, gl, :gl, fid))
                a1, a2 = b1, b2
            end
            # corner: u along d1 is measured from the edge along d2, v from the edge along d1
            cu, cv = corner == :gl ? (rc, rc) : (corner_rule === nothing ? (g2, g1) : (rc, rc))
            push!(quad, TensorPanel(nrm, c, (zero(T), zero(T), zero(T)), d1, d2, a1, a2, cu, cv, :corner, fid))
            append!(panels, rhs === nothing ? quad :
                    _gcq_rhs_refine(quad, rhs, T(rhs_atol), max_depth, gq, rc, glk(max(nlev, 1))))
        end
    end
    panels = _split_gl_aspect(panels)        # after all refinement
    return DielectricInterface(panels, fill(eps_in, length(panels)), fill(eps_out, length(panels)))
end

const _GCQ_TEST_PTS = collect(((1:10) .- 0.5) ./ 10)

# The rule that tests the RHS in one direction of a panel: the panel's own rule, unless it is a GCQ rule whose family
# does not hold the constant s^0. Such a span leaves an error of a fixed fraction of |rhs| at the edge on panels of any
# size, and the panel would split across the edge down to max_depth:
# - a positive power pw: s^pw × smooth vanishes at the edge, as the density does at the bottom of a wedge narrower
#   than π between perfect conductors (pw = 1 in a π/2 groove: two conductors touching along an edge, or a
#   re-entrant conductor edge);
# - a family without the integer chain (`edge_gcq_rule(...; integers = false)`): the density at an edge holds no
#   integer power unless some p_k is one, but the RHS does.
# In such a direction the RHS, smooth up to the edge, is tested by Gauss-Legendre interpolation on the same interval
# with Q points. With D the degree of the smooth factor of the rule's leading power in its family (the largest n with
# s^(pw + n) in it: nsmooth = 20 for edge_gcq_rule's default family, more where other powers differ from pw by
# integers, as at right-angle junctions; floor(qmax - pw) with qmax) and r the rule's number of nodes:
# - pw > 0: Q = min(r, D), as validated in study 107;
# - pw ≤ 0: Q = min(r, D, 20), 20 the default nsmooth and the order validated in study 109. The span of an r-node rule
#   holds polynomials of a degree well below r - 1: at tol 1e-12 the 29-node rule with the integer powers interpolates
#   the RHS about as 16-point Gauss-Legendre does.
# A panel on which degree-(Q-1) polynomials resolve the RHS is one on which they resolve the smooth factors of the
# density's powers (their analyticity is set by the same sources). Study 109 of dielectric_edge_singularity (a regular
# tetrahedron, ε = 10 or 2, a charge 0.02 from an edge, tol 1e-12: r = 28, D = 20): on the meshes of this test the
# family without the integer powers gives the potentials of the family with them to ~1e-12, and the meshes are those of
# the test in the latter's span at rhs_atol 1e-2 ... 1e-8. A rule without global interpolation data (built outside
# this session, `gcq_global_interp`): its own span, or for pw > 0 Gauss-Legendre with as many points as it has nodes.
function _rhs_test_rule(r::TensorRule1D)
    is_gcq(r) || return r
    fam = _gcq_family_smooth(r)
    fam === nothing && return r.pw > 0 ? gl_tensor_rule(length(r.x)) : r
    holds_one, D = fam
    holds_one && return r
    return gl_tensor_rule(max(2, r.pw > 0 ? min(length(r.x), D) : min(length(r.x), D, 20)))
end

# For the GCQ rule r: whether its family holds s^0 (the regularized exponent q = -pw), and the largest n with
# s^(pw + n) in it (the integer regularized exponents); nothing for a rule without global interpolation data.
function _gcq_family_smooth(r::TensorRule1D)
    g = try
        gcq_global_interp(r)
    catch e
        e isa ArgumentError || rethrow()
        return nothing
    end
    return any(q -> abs(q + g.pw) < 1e-9, g.q), round(Int, maximum(q for q in g.q if abs(q - round(q)) < 1e-9))
end

# max interpolation error of rhs on panel p: total, in u only, in v only
function _gcq_rhs_errors(p::TensorPanel, rhs)
    ru, rv = _rhs_test_rule(p.ru), _rhs_test_rule(p.rv)
    lp(u, v) = p.anchor .+ tensor_lpoint(p, u, v)
    F = [rhs(lp(u, v), p.normal) for u in ru.x, v in rv.x]
    Eu = tensor_rule_interp(ru, _GCQ_TEST_PTS); Ev = tensor_rule_interp(rv, _GCQ_TEST_PTS)
    Ftu = [rhs(lp(u, v), p.normal) for u in _GCQ_TEST_PTS, v in rv.x]      # exact in v (nodes)
    Ftv = [rhs(lp(u, v), p.normal) for u in ru.x, v in _GCQ_TEST_PTS]      # exact in u (nodes)
    Ft = [rhs(lp(u, v), p.normal) for u in _GCQ_TEST_PTS, v in _GCQ_TEST_PTS]
    eu = maximum(abs, Eu * F .- Ftu)
    ev = maximum(abs, F * Ev' .- Ftv)
    e = maximum(abs, Eu * F * Ev' .- Ft)
    return e, eu, ev
end

function _gcq_rhs_refine(panels::Vector{TensorPanel{T}}, rhs, atol::T, max_depth::Int,
                         gq::TensorRule1D, rc::TensorRule1D, glc::TensorRule1D) where T
    out = TensorPanel{T}[]
    stack = [(p, 0) for p in panels]
    while !isempty(stack)
        p, depth = pop!(stack)
        e, eu, ev = _gcq_rhs_errors(p, rhs)
        if e <= atol || depth >= max_depth
            push!(out, p); continue
        end
        append!(stack, [(k, depth + 1) for k in _gcq_rhs_split(p, eu, ev, atol, gq, glc)])
    end
    return out
end

# the points at which _gcq_rhs_errors samples rhs: the nodes (of the test rules), then (test, node v), (node u, test),
# (test, test)
function _gcq_rhs_points(p::TensorPanel)
    ru, rv = _rhs_test_rule(p.ru), _rhs_test_rule(p.rv)
    lp(u, v) = p.anchor .+ tensor_lpoint(p, u, v)
    return vcat(vec([lp(u, v) for u in ru.x, v in rv.x]), vec([lp(u, v) for u in _GCQ_TEST_PTS, v in rv.x]),
                vec([lp(u, v) for u in ru.x, v in _GCQ_TEST_PTS]), vec([lp(u, v) for u in _GCQ_TEST_PTS, v in _GCQ_TEST_PTS]))
end

# _gcq_rhs_errors from the values of rhs at _gcq_rhs_points(p)
function _gcq_rhs_errors_from(p::TensorPanel, vals::AbstractVector)
    ru, rv = _rhs_test_rule(p.ru), _rhs_test_rule(p.rv)
    nu, nv, nt = length(ru.x), length(rv.x), length(_GCQ_TEST_PTS)
    o = 0
    F = reshape(vals[o+1:o+nu*nv], nu, nv); o += nu * nv
    Ftu = reshape(vals[o+1:o+nt*nv], nt, nv); o += nt * nv
    Ftv = reshape(vals[o+1:o+nu*nt], nu, nt); o += nu * nt
    Ft = reshape(vals[o+1:o+nt*nt], nt, nt)
    Eu = tensor_rule_interp(ru, _GCQ_TEST_PTS); Ev = tensor_rule_interp(rv, _GCQ_TEST_PTS)
    return maximum(abs, Eu * F * Ev' .- Ft), maximum(abs, Eu * F .- Ftu), maximum(abs, F * Ev' .- Ftv)
end

# _gcq_rhs_refine for many groups of panels at once, level by level, with `rhs_batch(points, normals)` evaluating
# the right-hand side at all sample points of a level in one call (e.g. an FMM). groups: (panels, gq, glc) each;
# returns the refined panels of each group.
function _gcq_rhs_refine_batched(groups, rhs_batch, atol::T, max_depth::Int) where T
    out = [TensorPanel{T}[] for _ in groups]
    level = [(g, p) for (g, (ps, _, _)) in enumerate(groups) for p in ps]
    for depth in 0:max_depth
        isempty(level) && break
        pts = [_gcq_rhs_points(p) for (_, p) in level]
        allp = reduce(vcat, pts)
        alln = reduce(vcat, [fill(p.normal, length(pts[i])) for (i, (_, p)) in enumerate(level)])
        vals = rhs_batch(allp, alln)
        offs = cumsum([0; length.(pts)])
        next = Tuple{Int, TensorPanel{T}}[]
        for (i, (g, p)) in enumerate(level)
            e, eu, ev = _gcq_rhs_errors_from(p, view(vals, offs[i]+1:offs[i+1]))
            if e <= atol || depth >= max_depth
                push!(out[g], p)
            else
                _, gq, glc = groups[g]
                append!(next, [(g, k) for k in _gcq_rhs_split(p, eu, ev, atol, gq, glc)])
            end
        end
        level = next
    end
    return out
end

# children of panel p for the RHS refinement (see the file header)
function _gcq_rhs_split(p::TensorPanel{T}, eu, ev, atol, gq::TensorRule1D, glc::TensorRule1D) where T
        hu, hv = p.Lu / 2, p.Lv / 2
        mk(o, eu, ev, Lu, Lv, ru, rv, kind) = TensorPanel(p.normal, p.anchor, o, eu, ev, Lu, Lv, ru, rv, kind, p.plane)
        kids = TensorPanel{T}[]
        if p.kind == :gl
            for (du, dv) in ((0, 0), (1, 0), (0, 1), (1, 1))
                push!(kids, mk(p.o .+ (du * hu) .* p.eu .+ (dv * hv) .* p.ev, p.eu, p.ev, hu, hv, p.ru, p.rv, :gl))
            end
        elseif p.kind == :edge
            # u = across the edge (GCQ, edge at u = 0), v = along it (GL)
            split_u = eu > atol / 2; split_v = ev > atol / 2 || !split_u
            vs = split_v ? ((0, hv), (1, hv)) : ((0, p.Lv),)
            for (dv, Lv) in vs
                ov = p.o .+ (dv * hv) .* p.ev
                if split_u
                    push!(kids, mk(ov, p.eu, p.ev, hu, Lv, p.ru, p.rv, :edge))
                    push!(kids, mk(ov .+ hu .* p.eu, p.eu, p.ev, hu, Lv, p.rv, p.rv, :gl))
                else
                    push!(kids, mk(ov, p.eu, p.ev, p.Lu, Lv, p.ru, p.rv, :edge))
                end
            end
        else
            # corner: one more vertex level (axes d1 = eu, d2 = ev from the vertex)
            # the child along eu touches the edge along eu (rule p.rv), the child along
            # ev the edge along ev (rule p.ru); a GL × GL corner falls back to gq
            push!(kids, mk(p.o .+ hu .* p.eu, p.ev, p.eu, hv, hu, is_gcq(p.rv) ? p.rv : gq, glc, :edge))
            push!(kids, mk(p.o .+ hv .* p.ev, p.eu, p.ev, hu, hv, is_gcq(p.ru) ? p.ru : gq, glc, :edge))
            push!(kids, mk(p.o .+ hu .* p.eu .+ hv .* p.ev, p.eu, p.ev, hu, hv, glc, glc, :gl))
            push!(kids, mk(p.o, p.eu, p.ev, hu, hv, p.ru, p.rv, :corner))
        end
        return kids
end

# Target-driven refinement: split every panel that some target is near (`tensor_isfar` false) in the direction(s)
# that make it near, until each target is far from every panel, so that the off-surface potential needs no near
# corrections. A Gauss-Legendre direction is near when its Bernstein estimate is ≥ quad_tol / 2; a GCQ direction
# when the target is within η_gcq lengths (`gcq_far` as in `tensor_isfar`; with `:max`, the panel's longer side).
function _tensor_near_dirs(p::TensorPanel, xl; quad_tol, η_gcq, gcq_far)
    nu = nv = false
    if is_gcq(p.ru) || is_gcq(p.rv)
        both = is_gcq(p.ru) && is_gcq(p.rv)
        Lg = gcq_far === :max || both ? max(p.Lu, p.Lv) : is_gcq(p.ru) ? p.Lu : p.Lv
        if _tensor_rect_dist(p, xl) <= η_gcq * Lg
            if gcq_far === :max || both
                nu = p.Lu >= p.Lv; nv = p.Lv >= p.Lu
            else
                nu = is_gcq(p.ru); nv = is_gcq(p.rv)
            end
        end
    end
    r = xl .- p.o
    u = dot(r, p.eu) / p.Lu; v = dot(r, p.ev) / p.Lv; h = abs(dot(r, p.normal))
    du = max(0.0, -u, u - 1) * p.Lu; dv = max(0.0, -v, v - 1) * p.Lv
    eu = is_gcq(p.ru) ? 0.0 : _bernstein_rho(2u - 1, 2 * hypot(h, dv) / p.Lu)^(-2 * length(p.ru.x))
    ev = is_gcq(p.rv) ? 0.0 : _bernstein_rho(2v - 1, 2 * hypot(h, du) / p.Lv)^(-2 * length(p.rv.x))
    if eu + ev >= quad_tol
        eu >= quad_tol / 2 && (nu = true)
        ev >= quad_tol / 2 && (nv = true)
    end
    return nu, nv
end

# the directions of p to split for the targets in `tree` (columns of X): every candidate within the radius that
# tensor_isfar can reject (as in GCQPotential) is tested; directions shorter than min_size are not split
function _tensor_target_dirs(p::TensorPanel, X, tree; quad_tol, η_gcq, gcq_far, min_size)
    L = max(p.Lu, p.Lv)
    cc = p.anchor .+ p.o .+ (p.Lu / 2) .* p.eu .+ (p.Lv / 2) .* p.ev
    n = min(length(p.ru.x), length(p.rv.x))
    ρs = quad_tol^(-1 / (2n)); As = (ρs + 1 / ρs) / 2; Bs = (ρs - 1 / ρs) / 2
    R = 1.05 * max(η_gcq * L + hypot(p.Lu, p.Lv) / 2, L / 2 * sqrt(As^2 + (1 + Bs)^2 + Bs^2))
    ok_u = p.Lu >= 2min_size; ok_v = p.Lv >= 2min_size
    nu = nv = false
    for t in inrange(tree, collect(cc), R)
        xl = (X[1, t], X[2, t], X[3, t]) .- p.anchor
        a, b = _tensor_near_dirs(p, xl; quad_tol, η_gcq, gcq_far)
        nu |= a & ok_u; nv |= b & ok_v
        (nu || !ok_u) && (nv || !ok_v) && break
    end
    return nu, nv
end

# children of p splitting the flagged directions: a GL panel in halves along u and/or v, an edge panel as in the
# RHS refinement (across: an edge panel and a GL panel; along: two edge panels), a corner panel by a vertex level
function _gcq_target_split(p::TensorPanel{T}, nu::Bool, nv::Bool, gq::TensorRule1D, glc::TensorRule1D) where T
    p.kind == :gl || return _gcq_rhs_split(p, nu ? one(T) : zero(T), nv ? one(T) : zero(T), one(T), gq, glc)
    us = nu ? ((0, p.Lu / 2), (1, p.Lu / 2)) : ((0, p.Lu),)
    vs = nv ? ((0, p.Lv / 2), (1, p.Lv / 2)) : ((0, p.Lv),)
    return [TensorPanel(p.normal, p.anchor, p.o .+ (iu * Lu) .* p.eu .+ (iv * Lv) .* p.ev, p.eu, p.ev, Lu, Lv,
                        p.ru, p.rv, :gl, p.plane) for (iu, Lu) in us for (iv, Lv) in vs]
end

# The targets that decide the refinement for an interface of axis-aligned planes: for each axis, each cell of side δ
# in the other two coordinates, and the nearest plane of `planes[a]` on each side of the target, the target closest to
# that plane. A panel's near test grows stricter as the target approaches its plane at a fixed lateral position, so
# these targets (within δ laterally) stand for the others; a target that stays near after the refinement is still
# corrected exactly by the evaluator.
function _target_skin(X::AbstractMatrix, planes::NTuple{3, Vector{Float64}}, δ::Real)
    n = size(X, 2)
    keep = falses(n)
    for a in 1:3
        isempty(planes[a]) && continue
        pl = planes[a]; b, c = mod1(a + 1, 3), mod1(a + 2, 3)
        best = Dict{NTuple{4, Int}, Tuple{Float64, Int}}()
        for t in 1:n
            x = X[a, t]
            ib = floor(Int, X[b, t] / δ); ic = floor(Int, X[c, t] / δ)
            j = searchsortedlast(pl, x)                       # pl[j] <= x < pl[j+1]
            for (k, side) in ((j, 1), (j + 1, 0))
                1 <= k <= length(pl) || continue
                d = abs(x - pl[k])
                key = (k, side, ib, ic)
                e = get(best, key, (Inf, 0))
                d < e[1] && (best[key] = (d, t))
            end
        end
        for (_, (_, t)) in best
            keep[t] = true
        end
    end
    return X[:, keep]
end

# the plane coordinates of the panels, per normal axis
function _panel_planes(panels)
    planes = (Float64[], Float64[], Float64[])
    for p in panels
        a = argmax(abs.(p.normal))
        push!(planes[a], (p.anchor .+ p.o)[a])
    end
    return map(v -> sort!(unique!(round.(v; digits = 10))), planes)
end

# refine groups (panels, gq, glc) for the targets X (3 × M), level by level (threaded over the panels of a level);
# returns the refined panels of each group. `skin > 0` first reduces the targets with _target_skin(·, skin).
function _gcq_target_refine(groups, X::AbstractMatrix; quad_tol::Real = 1e-10, η_gcq::Real = 2.0,
                            gcq_far::Symbol = :direction, max_depth::Int = 20, min_size::Real = 0.0, skin::Real = 0.0)
    T = Float64
    Xm = skin > 0 ? _target_skin(X, _panel_planes(p for (ps, _, _) in groups for p in ps), skin) : Matrix{Float64}(X)
    tree = KDTree(Xm)
    out = [TensorPanel{T}[] for _ in groups]
    level = [(g, p) for (g, (ps, _, _)) in enumerate(groups) for p in ps]
    for depth in 0:max_depth
        isempty(level) && break
        dirs = Vector{Tuple{Bool, Bool}}(undef, length(level))
        Threads.@threads :dynamic for i in eachindex(level)
            dirs[i] = depth == max_depth ? (false, false) :
                _tensor_target_dirs(level[i][2], Xm, tree; quad_tol, η_gcq, gcq_far, min_size)
        end
        next = Tuple{Int, TensorPanel{T}}[]
        for (i, (g, p)) in enumerate(level)
            nu, nv = dirs[i]
            if !(nu || nv)
                push!(out[g], p)
            else
                _, gq, glc = groups[g]
                append!(next, [(g, k) for k in _gcq_target_split(p, nu, nv, gq, glc)])
            end
        end
        level = next
    end
    return out
end
