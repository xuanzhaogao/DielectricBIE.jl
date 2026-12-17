# The one near builder: for every source panel of a build its sorted near targets and its block, (exact row) - (node
# rule) under the far sum's policy, for the Dᵀ corrections at the nodes (square: the targets are the interface's
# nodes) and the single layer at the nodes or at any targets (rectangular). Every entry point of the planar quadrature
# and GCQNearQuad's box Dᵀ build through it; the blocks become a BlockCorrection directly (dielectric_operator) or one
# CSC matrix by the one writer (_blocks_to_csc, the near-correction APIs).
#
# The targets come with their owners, the panel nodes each lies on: in a square build each node is its own
# (_node_owners); a potential target is snapped first onto the node it lies on to rounding, if any, and owns every node
# at that coordinate (_snap_targets [R2-4]).
#
# Stages, each on the threads panel by panel (deterministic: a panel's list is sorted, its rows come in batches fixed
# by the targets alone, its block is written by one task):
# - geometry and selection: a geometry per panel, affine (TensorPanels; polyhedron panels; other flat panels with
#   `assume_flat`) or, for any other CurvedPanel under admission :tensor, curved (_CurvedGeom), the near rule of the
#   admission (gcq_near's: the tensor rule of a TensorPanel, _CurvedNearSel of a CurvedPanel, formed once) and its
#   enclosure, a KD search of the targets in it, each candidate decided by the rule;
# - the analytic zero Dᵀ rows [R3-3]: for a TensorPanel or flat CurvedPanel, certify the plane by the panel-local
#   height (within the mesh floor hb) and a parallel target normal [R-jj, R-nn, R-rr]. A TensorPanel can omit the
#   row when all its node terms are zero. A retained zero row contributes -(node rule), which cancels the far
#   sum's term. A target at a resolved gap gets a product row.
# - placement: a target on a panel node (its owner) as a node, its own panel's at its parameters (a self row for the
#   single layer, and on a curved panel for Dᵀ too), another panel's through the side they share (_near_target; by its
#   closest point on a curved panel), any other point by its foot (_near_point);
# - rows: guarded reuse (_reuse_plan) and the traversal's rows (_near_pair_rows!), written into the blocks batch by
#   batch, then the shared rows copied from their representatives' blocks;
# - assembly: the zero rows, then the node rule subtracted under the policy (_sub_node_rule!, the decision of the far
#   sum the blocks are added to). Every source panel, GCQ or Gauss-Legendre × Gauss-Legendre alike, goes this way.

"""
    _Owner(panel, node, u, v, local_x)

A panel node that a target lies on: the panel and node indices, the node's parameters
and its coordinates in the panel's anchor frame. A panel without tensor rules has NaN
parameters and uses its stored node as `local_x`. In a square build node t is target t
and its own owner. For potential targets, _snap_targets finds all owners at the common
far coordinate.
"""
struct _Owner
    panel::Int
    node::Int
    u::Float64
    v::Float64
    local_x::NTuple{3, Float64}
end

_owner_of(P::TensorPanel, k::Int, i::Int, nv::Int) =
    (u = P.ru.x[(i - 1) ÷ nv + 1]; v = P.rv.x[(i - 1) % nv + 1];
     _Owner(k, i, u, v, NTuple{3, Float64}(tensor_lpoint(P, u, v))))
_owner_of(P::CurvedPanel, k::Int, i::Int, nv::Int) =
    _Owner(k, i, P.ru.x[(i - 1) ÷ nv + 1], P.rv.x[(i - 1) % nv + 1], P.lpoints[i])
_owner_of(P, k::Int, i::Int, nv::Int) =
    (y = NTuple{3, Float64}(P.points[i]); _Owner(k, i, NaN, NaN, y))
_nv(P::Union{TensorPanel, CurvedPanel}) = length(P.rv.x)
_nv(P) = 1

# each node of the interface as its own owner (a square build's owners), panel by panel on the threads
function _node_owners(itf::DielectricInterface)
    ps = itf.panels
    offs = cumsum([0; [num_points(P) for P in ps]])
    owners = Vector{Vector{_Owner}}(undef, offs[end])
    _tforeach(length(ps)) do k
        _node_owners!(owners, ps[k], k, offs[k])
    end
    return owners
end
function _node_owners!(owners, P, k::Int, off::Int)
    nv = _nv(P)
    for i in 1:num_points(P)
        owners[off + i] = [_owner_of(P, k, i, nv)]
    end
    return nothing
end

# ---- snapping: potential targets onto the nodes they lie on [R2-4] ----

"""
    _snap_targets(panels, scope, X; eligible = nothing, hbox = nothing) -> (Xs, owners)

The targets X (3 × m) of a potential moved onto the panel nodes they lie on to rounding, and the nodes each then lies
on. The far sum and the node rule skip a target's pair with a node only at r = 0, and SCTL gives its Duffy self row
only to a target equal to its element's node: a target a rounding error off a node would keep the node rule's
uncancelled ~1/r in one of them. Moved onto the node, all of them skip the same pairs, and its rows are the node's.

The panels whose nodes count are all of them, or `eligible` (panel ids, any order, repeats ignored).
`scope` decides only onto which of their nodes a
target may be moved: :all every panel's, :gl the GL×GL ones' (`is_gl_panel`; the legacy potential_tensor), :none none
(the planar probes, evaluated where they are). A target equal to a node's stored coordinate (`points[j]`) is kept
there, whatever the scope; otherwise it moves onto the nearest node of the scope within that node's snap radius,
max(1e-13 × its panel's size (_gl_diam), `hbox`), `hbox` the mesh's floor (_snap_floor: 2^-48 × the extent or the
magnitude of all panels' nodes' coordinates) unless the caller passes it; two equally near nodes go to the lower
(panel, node). Xs[:, t] is the common far coordinate: the node's stored coordinate, or the target's own if it lies
within no radius.

`owners[t]`: every (panel, node) whose stored coordinate equals Xs[:, t] exactly, ordered by (panel, node), under every
scope (the scope moves coordinates; what a coordinate lies on is its own [Codex P4 3(b)]): the pairs the far sum skips.
A node shared by panels has an owner on each; nodes of one panel that round to one coordinate are all owners, and that
panel's row is integrated once, at the parameters of the lowest node index (_placing_owner), every coincident node term
skipped; a target on no node owns none. Each owner is _owner_of's record (parameters, coordinates in the panel's anchor
frame). A target's result depends only on its coordinate, the panels, `scope`,
`eligible` and `hbox` (by default the mesh's): not on the other targets, their order or that of `eligible`, nor on the
threads [Codex P4 1(a)].
"""
function _snap_targets(panels, scope::Symbol, X::AbstractMatrix; eligible = nothing,
                       hbox::Union{Nothing, Real} = nothing)
    scope in (:all, :gl, :none) || throw(ArgumentError("_snap_targets: scope must be :all, :gl or :none, got :$scope"))
    size(X, 1) == 3 || throw(DimensionMismatch("_snap_targets: the targets must be 3 × m, got $(size(X))"))
    np = length(panels)
    ks = collect(1:np)
    if eligible !== nothing
        el = Int[k for k in eligible]
        all(k -> 1 <= k <= np, el) || throw(ArgumentError("_snap_targets: eligible must hold panel ids in 1:$np"))
        ks = sort!(unique!(el))
    end
    Xs = Matrix{Float64}(X); m = size(Xs, 2)
    owners = [_Owner[] for _ in 1:m]
    (isempty(ks) || m == 0) && return Xs, owners
    hb = hbox === nothing ? _snap_floor(panels) : Float64(hbox)
    # the nodes in (panel, node) order, each with its panel's snap radius and whether the scope moves targets onto it
    nn = sum(k -> length(panels[k].points), ks)
    Y = Matrix{Float64}(undef, 3, nn); id = Vector{NTuple{2, Int}}(undef, nn); h = Vector{Float64}(undef, nn)
    mv = falses(nn)
    i = 0
    for k in ks
        i0 = i
        i = _snap_nodes!(Y, id, h, i, panels[k], k, hb)
        mv[i0 + 1:i] .= scope === :all || (scope === :gl && is_gl_panel(panels[k]))
    end
    tree = KDTree(Y)
    # the KD search reaches twice the largest radius, so that its rounding never decides: each candidate's own test does
    # (a node's coordinate itself is found whatever the radius)
    reach = 2 * maximum(h)
    _tforeach(cld(m, SNAP_CHUNK)) do c
        for t in SNAP_CHUNK * (c - 1) + 1:min(SNAP_CHUNK * c, m)
            _snap_one!(Xs, owners, t, tree, Y, id, h, mv, reach, panels)
        end
    end
    return Xs, owners
end

# targets per task of _snap_targets (each decided alone: the chunks only spread the KD queries over the threads)
const SNAP_CHUNK = 256

# panel k's nodes (from column i + 1 of Y), with its snap radius (a function barrier: the panels of a polyhedron mesh
# differ in their closures' types). Returns the last column written.
function _snap_nodes!(Y::Matrix{Float64}, id::Vector{NTuple{2, Int}}, h::Vector{Float64}, i::Int, P, k::Int,
                      hb::Float64)
    hk = max(1e-13 * _gl_diam(P), hb)
    for (j, y) in enumerate(P.points)
        i += 1
        Y[1, i], Y[2, i], Y[3, i] = y[1], y[2], y[3]
        id[i] = (k, j); h[i] = hk
    end
    return i
end

# target t of _snap_targets: kept on a node it equals (the first in (panel, node) order; any node, whatever the scope),
# else moved onto the nearest candidate the scope moves onto (`mv`) within its own radius (strictly nearer replaces: a
# tie stays with the lower (panel, node)); then every candidate at that coordinate an owner (all are candidates: their
# distance is the chosen one's, within reach)
function _snap_one!(Xs::Matrix{Float64}, owners::Vector{Vector{_Owner}}, t::Int, tree, Y::Matrix{Float64},
                    id::Vector{NTuple{2, Int}}, h::Vector{Float64}, mv::BitVector, reach::Float64, panels)
    x1, x2, x3 = Xs[1, t], Xs[2, t], Xs[3, t]
    cand = sort!(inrange(tree, SVector(x1, x2, x3), reach))
    best = 0
    for c in cand
        if Y[1, c] == x1 && Y[2, c] == x2 && Y[3, c] == x3
            best = c
            break
        end
    end
    if best == 0
        d2best = Inf
        for c in cand
            mv[c] || continue
            d2 = (x1 - Y[1, c])^2 + (x2 - Y[2, c])^2 + (x3 - Y[3, c])^2
            if d2 <= h[c]^2 && d2 < d2best
                best = c; d2best = d2
            end
        end
        best == 0 && return nothing
        Xs[1, t], Xs[2, t], Xs[3, t] = Y[1, best], Y[2, best], Y[3, best]
    end
    y1, y2, y3 = Y[1, best], Y[2, best], Y[3, best]
    for c in cand
        (Y[1, c] == y1 && Y[2, c] == y2 && Y[3, c] == y3) || continue
        k, j = id[c]
        P = panels[k]
        push!(owners[t], _owner_of(P, k, j, _nv(P)))
    end
    return nothing
end

# The floor of the snap radius, the builder's on-surface tolerance and its coplanarity certificate [R-mm, R-nn, R-rr]:
# 2^-48 × the larger of the largest coordinate extent of all panels' nodes and their largest coordinate magnitude, the
# rounding scale of the mesh's coordinates, 16 ulps of them (above 1e-13 × the size of the panels smaller than ~0.035
# of the mesh): the magnitude counts for a mesh away from the origin, whose coplanar nodes lie ~eps × |x| off each
# other's planes (2^-48 × 2e3 = 7e-12 for an octahedron 1e3 diameters out, against 3.6e-15 × its extent alone; a
# 1e-9-diameter gap, the smallest the scope's meshes have, stays far above it). The mesh's alone [Codex P4 1(a),
# ruling R-ll]: a target's snapping and its on-surface test depend on its own coordinate and the mesh, never on the
# other targets of a batch (a floor of the nodes' and the targets' extent let a far target move every other one onto
# the surface). (The curved engine keeps its old floor, _snap_hbox, until it goes: Task 5.3.)
function _snap_floor(panels)
    box = (Inf, Inf, Inf, -Inf, -Inf, -Inf)
    for P in panels
        box = _points_box(P.points, box)
    end
    box[1] <= box[4] || return 0.0
    return 2.0^-48 * max(box[4] - box[1], box[5] - box[2], box[6] - box[3], maximum(abs, box))
end
# the box (lo..., hi...) widened by the points (a function barrier: the panels' types differ)
function _points_box(pts, (l1, l2, l3, h1, h2, h3))
    for y in pts
        l1 = min(l1, y[1]); l2 = min(l2, y[2]); l3 = min(l3, y[3])
        h1 = max(h1, y[1]); h2 = max(h2, y[2]); h3 = max(h3, y[3])
    end
    return (l1, l2, l3, h1, h2, h3)
end

# the nodes and their normals (3 × N each), panel by panel on the threads (behind _node_coords! the panel's type is
# concrete: a polyhedron mesh's panels differ in their closures' types)
function _node_coords(itf::DielectricInterface)
    ps = itf.panels
    offs = cumsum([0; [num_points(P) for P in ps]])
    X = Matrix{Float64}(undef, 3, offs[end]); Nrm = Matrix{Float64}(undef, 3, offs[end])
    _tforeach(length(ps)) do k
        _node_coords!(X, Nrm, ps[k], offs[k])
    end
    return X, Nrm
end
function _node_coords!(X::Matrix{Float64}, Nrm::Matrix{Float64}, P, off::Int)
    for i in 1:num_points(P)
        y = P.points[i]; n = _node_normal(P, i)
        @inbounds for d in 1:3
            X[d, off + i] = y[d]; Nrm[d, off + i] = n[d]
        end
    end
    return nothing
end
_node_normal(P::TensorPanel, i::Int) = P.normal
_node_normal(P::CurvedPanel, i::Int) = P.normals[i]
_node_normal(P, i::Int) = P.normal

# ---- configuration ----

"""
    _NearConfig

What the builder reads of a near quadrature: the admission (:tensor: gcq_near's tensor rule on TensorPanels,
_gcq_curved_radius on CurvedPanels; :planar: η × the panel's diameter), quad_tol, η (η_gcq, or the planar η),
gcq_far, reuse, assume_flat (a flat CurvedPanel with a callable map is taken as affine, probed as _pn_geom does), the
traversal's η_leaf and max_depth, and verbose.
"""
struct _NearConfig
    admission::Symbol
    quad_tol::Float64
    η::Float64
    gcq_far::Symbol
    reuse::Bool
    assume_flat::Bool
    η_leaf::Float64
    max_depth::Int
    verbose::Bool
end
function _near_config(q::Union{GCQNearQuad, GCQPotential}, admission::Symbol)
    auto_planar = q.admission === :auto && admission === :planar
    η = auto_planar && q.default_η_gcq ? 1.5 : q.η_gcq
    depth = auto_planar && q.default_max_depth ? 80 : q.max_depth
    return _NearConfig(admission, q.quad_tol, η, q.gcq_far, q.reuse, q.assume_flat, q.η_leaf, depth, q.verbose)
end
_near_config(q::GCQNearQuad) = _near_config(q, q.admission === :auto ? :tensor : q.admission)
_near_config(q::Union{GCQNearQuad, GCQPotential}, itf::DielectricInterface) =
    _near_config(q, _resolve_admission(q.admission, itf))
_near_config(c::_NearConfig) = c
_near_config(c::_NearConfig, ::DielectricInterface) = c

# ---- geometry and selection ----

# the builder's geometry of a source panel: affine (a TensorPanel, a polyhedron panel, a flat CurvedPanel with
# `assume_flat`, whose normals must agree), or for any other CurvedPanel under admission :tensor its exact map
# (_CurvedGeom; the public entry points route such interfaces to the curved engine until Task 5.3); an ArgumentError
# under :planar
_builder_geom(P::TensorPanel, c::_NearConfig) = _near_geom(P)
function _builder_geom(P::CurvedPanel, c::_NearConfig)
    if !(P.lmap isa _BilinearMap || c.assume_flat)
        c.admission === :tensor && return _CurvedGeom(P)
        throw(ArgumentError("near builder: a CurvedPanel with a callable map is affine only with assume_flat = true " *
                            "(admission :planar; under :tensor it is curved)"))
    end
    g = _pn_geom(P)
    n1 = P.normals[1]
    maximum(n -> _norm3(n .- n1), P.normals) < 1e-12 ||
        throw(ArgumentError("near builder: the panel is not flat (its normals differ by more than 1e-12)"))
    return g
end
_builder_geom(P, c::_NearConfig) =
    throw(ArgumentError("near builder: TensorPanels and CurvedPanels only, got a $(typeof(P).name.name)"))

# The near rule of a source panel and its enclosure: a TensorPanel's gcq_near (admission :tensor; :planar is the rule
# of flat CurvedPanels), a CurvedPanel's _CurvedNearSel of the admission
function _builder_sel(P::TensorPanel, c::_NearConfig)
    c.admission === :tensor ||
        throw(ArgumentError("near builder: admission = :$(c.admission) on TensorPanels (their rule is :tensor)"))
    return nothing, near_enclosure(P, c.quad_tol, c.η, c.gcq_far)
end
function _builder_sel(P::CurvedPanel, c::_NearConfig)
    s = _curved_near_sel(P, c.η, c.gcq_far, c.admission)
    return s, near_enclosure(s)
end

# target t (column of X, its owners `ow`) in P's anchor frame: through its first owner, (anchor_t - anchor_P) + the
# owner's local coordinates, never by subtracting absolute positions; else x - anchor_P
@inline function _target_local(ps, P, X::AbstractMatrix{Float64}, ow::Vector{_Owner}, t::Int)
    isempty(ow) && return (X[1, t] - P.anchor[1], X[2, t] - P.anchor[2], X[3, t] - P.anchor[3])
    o = ow[1]
    return (ps[o.panel].anchor .- P.anchor) .+ o.local_x
end

_owns(ow::Vector{_Owner}, k::Int) = any(o -> o.panel == k, ow)

# The near targets of source panel k (sorted) and which are analytic zero Dᵀ rows (`zero`), among the candidates of
# the KD tree in the enclosure (c, R). Certify TensorPanel coplanarity from the panel-local height and parallel
# normals, as for a flat CurvedPanel. The mesher's rounded plane ID can be shared by distinct planes. Omit a
# certified zero row only if its node terms vanish too. Otherwise keep the row so it cancels the far sum's
# rounded node terms [Codex P3 item 2, R-rr].
function _panel_list(ps, P::TensorPanel, _, _, (c, R), tree, X::Matrix{Float64}, Nrm, owners, kernel::Symbol,
                     cf::_NearConfig, _, hb::Float64, _ = nothing, _placement = nothing, _audit = nothing, _iterations = _CURVED_CLOSEST_ITERATIONS, _far_cache = nothing)
    cand = sort!(inrange(tree, collect(c), R))
    if kernel === :dl
        near = (t, xl) -> _gcq_isnear(P, xl; quad_tol = cf.quad_tol, η_gcq = cf.η, gcq_far = cf.gcq_far)
        return _dl_panel_list(near, ps, P, P.o, cand, X, owners, hb)
    end
    ts = Int[]; zero = falses(0)
    ax = kernel === :dt ? _axis_plane(P) : 0
    for t in cand
        xl = _target_local(ps, P, X, owners[t], t)
        inplane = false
        if kernel === :dt && abs(_dot3(P.normal, xl .- P.o)) <= hb
            m = (Nrm[1, t], Nrm[2, t], Nrm[3, t])
            cross = _cross3(P.normal, m)
            inplane = _dot3(cross, cross) <= 1e-24
            inplane && _dt_node_terms_zero(P, ax, X, Nrm, t) && continue
        end
        _gcq_isnear(P, xl; quad_tol = cf.quad_tol, η_gcq = cf.η, gcq_far = cf.gcq_far) &&
            (push!(ts, t); push!(zero, inplane))
    end
    return ts, zero
end

# the axis k of a TensorPanel whose normal is ±e_k exactly and whose nodes share their k-th coordinate bit for bit (a
# box's panel), else 0
function _axis_plane(P::TensorPanel)
    k = findfirst(i -> abs(P.normal[i]) == 1, 1:3)
    (k === nothing || any(i -> i != k && P.normal[i] != 0, 1:3)) && return 0
    yk = P.points[1][k]
    return all(y -> y[k] == yk, P.points) ? k : 0
end

# Whether target t's Dᵀ node-rule terms over P's nodes are all exactly zero: their numerators n_t·(x_t - y_j) in
# _sub_node_rule!'s arithmetic (any policy: a skipped term is zero too). On an axis-aligned P (ax ≠ 0, _axis_plane)
# with n_t = ±e_ax, iff x_t's coordinate ax is the nodes'
function _dt_node_terms_zero(P, ax::Int, X::Matrix{Float64}, Nrm::Matrix{Float64}, t::Int)
    n1, n2, n3 = Nrm[1, t], Nrm[2, t], Nrm[3, t]
    if ax != 0 && count(!iszero, (n1, n2, n3)) == 1 && (n1, n2, n3)[ax] != 0
        return X[ax, t] == P.points[1][ax]
    end
    x1, x2, x3 = X[1, t], X[2, t], X[3, t]
    @inbounds for y in P.points
        n1 * (x1 - y[1]) + n2 * (x2 - y[2]) + n3 * (x3 - y[3]) == 0 || return false
    end
    return true
end

function _curved_node_cover(x)
    # Distance in parameter space to the nearest node. At an endpoint the
    # gap is one-sided, while gaps between nodes contribute half their width.
    reach = max(first(x), 1 - last(x))
    for j in 2:length(x)
        reach = max(reach, (x[j] - x[j - 1]) / 2)
    end
    return reach
end

function _curved_contact_reach(P, g::_CurvedGeom, center, cloud_radius)
    s = g.surrogate
    if s !== nothing
        # On the parameter square, each Chebyshev basis function is bounded
        # by one. Integrate the tangent bounds from the nearest nodal pair.
        fit_atol = 1e-15 * s.diameter + 2eps(Float64) * _norm3(s.anchor)
        return cloud_radius + _curved_node_cover(P.ru.x) * sum(_norm3, s.cu) +
               _curved_node_cover(P.rv.x) * sum(_norm3, s.cv) + 2fit_atol
    end
    # The exact chart fallback samples the center and edge midpoints for
    # bulges that extend beyond the corner diameter.
    reach = cloud_radius
    for u in (0.0, 0.5, 1.0), v in (0.0, 0.5, 1.0)
        reach = max(reach, _norm3(curved_lpoint(P, u, v) .- center))
    end
    return reach + g.diam
end

# Test contacts only in a panel-sized neighborhood of the node cloud.
function _panel_list(ps, P::CurvedPanel, k::Int, sel::Union{_CurvedNearSel, _CurvedBernsteinSel}, (c, R), tree,
                     X::Matrix{Float64}, Nrm, owners,
                     kernel::Symbol, cf::_NearConfig, g::_CurvedGeom, hb::Float64, unowned = any(isempty, owners),
                     placement = nothing, audit = nothing, iterations = _CURVED_CLOSEST_ITERATIONS, far_cache = nothing)
    legacy = sel isa _CurvedBernsteinSel ? sel.legacy : sel
    if isinf(legacy.R)
        return collect(axes(X, 2)), falses(size(X, 2))
    end
    cand = sort!(inrange(tree, collect(c), R))
    ts = filter!(t -> @inbounds(_isnear(legacy, (X[1, t], X[2, t], X[3, t]))), cand)
    cl = c .- P.anchor
    if sel isa _CurvedBernsteinSel
        cache = _curved_bernstein_cache()
        filter!(ts) do t
            _owns(owners[t], k) && return true
            xl = _target_local(ps, P, X, owners[t], t)
            x = (X[1, t], X[2, t], X[3, t])
            n = kernel === :dt ? _near_nrm(Nrm, t) : nothing
            return _bernstein_keep(cache, P, sel, cl, g.diam, xl, x, n, kernel)
        end
    end
    unowned || return ts, falses(length(ts))
    reach = _curved_contact_reach(P, g, cl, R - legacy.R)
    on = Int[]
    for t in inrange(tree, collect(c), reach + hb)
        (!isempty(owners[t]) || insorted(t, ts)) && continue
        x = _target_local(ps, P, X, owners[t], t)
        far_cache !== nothing && _curved_batch_far(g, far_cache, x, hb) && continue
        _, _, w, capped = placement === nothing ? (_near_point(P, g, x)..., false) :
                           _recorded_curved_point(P, x, placement, audit, iterations)
        (capped || _norm3(w) <= hb) && push!(on, t)
    end
    isempty(on) || sort!(append!(ts, on))
    return ts, falses(length(ts))
end
# A flat CurvedPanel's targets in its plane, certified (Codex P3 item 2, rulings R-jj, R-nn): the height above the plane
# through y(0, 0) = anchor + o in the panel's own frame, from the target's owner ((anchor_t - anchor_P) + its local
# coordinates, _target_local: never absolute positions, whose rounding grows with the distance from the origin; a Dᵀ
# target always has an owner), within the mesh's rounding floor hb (_snap_floor: in the plane by design, R-nn), with a
# parallel normal. A target a resolved gap above hb keeps its product row wherever the mesh lies (the old test, at
# 1e-13 × (diam + |anchor|), took a pair 1e-6 apart at x = 1e8 for coplanar)
function _panel_list(ps, P::CurvedPanel, k::Int, sel::_CurvedNearSel, (c, R), tree, X::Matrix{Float64}, Nrm, owners,
                     kernel::Symbol, cf::_NearConfig, g::_AffineGeom, hb::Float64, _ = nothing,
                     _placement = nothing, _audit = nothing, _iterations = _CURVED_CLOSEST_ITERATIONS, _far_cache = nothing)
    ts = if isinf(sel.R)
        collect(axes(X, 2))
    else
        cand = sort!(inrange(tree, collect(c), R))
        filter!(t -> @inbounds(_isnear(sel, (X[1, t], X[2, t], X[3, t]))), cand)
    end
    kernel === :dl && return _dl_panel_list((t, xl) -> true, ps, P, g.o, ts, X, owners, hb)
    zero = falses(length(ts))
    kernel === :dt || return ts, zero
    nP = P.normals[1]
    @inbounds for (r, t) in enumerate(ts)
        xl = _target_local(ps, P, X, owners[t], t) .- g.o
        m1, m2, m3 = Nrm[1, t], Nrm[2, t], Nrm[3, t]
        c2 = (nP[2] * m3 - nP[3] * m2)^2 + (nP[3] * m1 - nP[1] * m3)^2 + (nP[1] * m2 - nP[2] * m1)^2
        zero[r] = abs(_dot3(nP, xl)) <= hb && c2 <= 1e-24
    end
    return ts, zero
end

_dl_panel_normal(P::TensorPanel) = P.normal
_dl_panel_normal(P::CurvedPanel) = P.normals[1]

# The row and its plane certificate use the same source normal. Targets need neither a normal nor a node owner.
# A rounding-scale height gives an analytic zero; retain the row if the far sum has a rounded node term to cancel.
function _dl_panel_list(near, ps, P, o, candidates, X, owners, hb)
    n = _dl_panel_normal(P)
    ax = P isa TensorPanel ? _axis_plane(P) : 0
    ts = Int[]; zero = falses(0)
    for t in candidates
        xl = _target_local(ps, P, X, owners[t], t)
        inplane = abs(_dot3(n, xl .- o)) <= hb
        inplane && _dl_node_terms_zero(P, ax, X, t) && continue
        near(t, xl) && (push!(ts, t); push!(zero, inplane))
    end
    return ts, zero
end

function _dl_node_terms_zero(P, ax, X, t)
    ax != 0 && return X[ax, t] == P.points[1][ax]
    x = (X[1, t], X[2, t], X[3, t])
    return all(j -> _dot3(_node_normal(P, j), x .- P.points[j]) == 0, eachindex(P.points))
end

"""
    _panel_targets(ps, gs, k, ts, X, Nrm, owners, kernel; hon = -1) -> _NearTargets

The targets ts (columns of X, their owners) of source panel k placed on it (gs: the panels' geometries, affine or
curved): a target that P owns at its node's parameters (w = 0), in its owned cell for the single layer and, on a
curved panel, for Dᵀ (_self_cell: an ArgumentError in the weighted edge segment of a polyhedron or curved panel's GCQ
rule); one on another panel's node through the side they share (_near_target; by its closest point on a curved
panel); any other point by its foot (_near_point), on a TensorPanel or a curved panel in a single-layer build
(`hon` ≥ 0, the on-surface tolerance) at its foot on the panel when it lies on it (_place_points!). The normals
Nrm[:, ts] for Dᵀ. The targets go by runs of one owner panel through _place!, a function barrier: the panels of a
polyhedron mesh differ in their closures' types, so a vector of them is abstract, and placing each target through it
dispatched dynamically. A caller that hands the targets to `_sub_targets` can use `compact_exclusions` to defer
allocating the writable exclusion buffer.
"""
function _panel_targets(ps, gs, k::Int, ts::Vector{Int}, X::Matrix{Float64}, Nrm, owners, kernel::Symbol;
                        hon::Float64 = -1.0, deferred_curved::Bool = false,
                        placement = nothing, placement_audit = nothing, placement_iterations = _CURVED_CLOSEST_ITERATIONS,
                        far_cache = nothing, share_normals::Bool = false, compact_exclusions::Bool = false)
    nt = length(ts)
    ur = zeros(nt); vr = zeros(nt); W = zeros(3, nt); cell = fill((0, 0), nt)
    P = ps[k]; g = gs[k]
    routes = g isa _CurvedGeom && (placement !== nothing || far_cache !== nothing) ? zeros(UInt8, nt) : UInt8[]
    a = 1
    while a <= nt
        ka = _placing_panel(owners[ts[a]], k); b = a
        while b < nt && _placing_panel(owners[ts[b + 1]], k) == ka
            b += 1
        end
        if ka == 0
            _place_points!(ur, vr, W, cell, a:b, P, g, X, ts, kernel === :dl ? -1.0 : hon,
                           placement, placement_audit, placement_iterations, far_cache, routes)
        else
            _place!(ur, vr, W, cell, a:b, P, g, ps[ka], gs[ka], ka == k, kernel === :sl, ts, owners, k,
                    deferred_curved, placement, placement_audit, placement_iterations, far_cache, routes)
        end
        a = b + 1
    end
    normals = kernel === :dl ? repeat(collect(_dl_panel_normal(P)), 1, nt) :
              kernel !== :dt ? nothing : share_normals ? view(Nrm, :, ts) : Nrm[:, ts]
    excl = compact_exclusions ? NTuple{4, Float64}[] : fill(_NO_EXCL, nt)
    return _NearTargets(ur, vr, W, normals, cell, excl, Float64[], deferred_curved, routes)
end

# the panel whose node places a target on panel k: k when k owns it (its self row), else its first owner's; 0 for none
_placing_panel(ow::Vector{_Owner}, k::Int) = isempty(ow) ? 0 : _owns(ow, k) ? k : ow[1].panel
# and that node: the owner on panel k, else the first
_placing_owner(ow::Vector{_Owner}, k::Int) = (i = findfirst(o -> o.panel == k, ow); ow[i === nothing ? 1 : i])

# targets rr (owned; the placing owner, _placing_owner, on panel Pt of geometry gt) placed on P (geometry g); own
# (P === Pt): a target of P's own node at its parameters, in its cell for the single layer and on a curved panel for
# Dᵀ (an affine panel's own Dᵀ rows are zero: its nodes are no Dᵀ targets of it, the lists' analytic zero rows)
function _place!(ur::Vector{Float64}, vr::Vector{Float64}, W::Matrix{Float64}, cell::Vector{NTuple{2, Int}},
                 rr::UnitRange{Int}, P, g, Pt, gt, own::Bool, sl::Bool, ts::Vector{Int}, owners, k::Int,
                 deferred_curved::Bool = false, placement = nothing, placement_audit = nothing,
                 placement_iterations::Int = _CURVED_CLOSEST_ITERATIONS, far_cache = nothing, routes = UInt8[])
    at = Pt.anchor .- P.anchor
    own && g isa _CurvedGeom && _gcq_check_vrule(P, "near builder")
    @inbounds for r in rr
        o = _placing_owner(owners[ts[r]], k)
        if own
            sl || g isa _CurvedGeom ||
                throw(ArgumentError("near builder: target $(ts[r]), a node of panel $k, off its own plane in a Dᵀ " *
                                    "build (its row would be on the panel)"))
            ur[r], vr[r] = o.u, o.v
            cell[r] = _self_cell(P, o.u, o.v)
        elseif deferred_curved
            W[1, r], W[2, r], W[3, r] = at .+ o.local_x
        elseif far_cache !== nothing && _curved_batch_far(g, far_cache, at .+ o.local_x)
            routes[r] = _CURVED_ANCHOR_ROUTE
            W[1, r], W[2, r], W[3, r] = at .+ o.local_x
        elseif placement !== nothing && g isa _CurvedGeom && P !== Pt
            x = at .+ o.local_x
            u, v, w, capped = _recorded_curved_point(P, x, placement, placement_audit, placement_iterations)
            if capped && !isempty(routes)
                routes[r] = _CURVED_CAP_ROUTE
                if _curved_exact_kind(P) === :walk
                    u, v, w = 0.5, 0.5, x .- curved_lpoint(P, 0.5, 0.5)
                end
            end
            ur[r], vr[r] = u, v
            W[1, r], W[2, r], W[3, r] = w
        else
            # Only this panel's owners define its owned self rows. Another
            # panel's node can have a small resolved gap at a weighted edge.
            ur[r], vr[r], w = _near_target(P, g, Pt, gt, at, o.u, o.v, at .+ o.local_x)
            W[1, r], W[2, r], W[3, r] = w
        end
    end
    return nothing
end

# Validate contact normals against the curvature over the rounding floor.
# The quadratic form of the second fundamental form bounds the normal change
# per unit physical distance. det(JᵀJ) / tr(JᵀJ) bounds σmin(J)² from below.
function _contact_normal(P, u, v, n, hb, t)
    yu, yv = _tangents(P, u, v)
    a = _cross3(yu, yv)
    area = _norm3(a)
    scale = _norm3(n)
    isfinite(scale) && scale > 0 && isfinite(area) && area > 0 ||
        throw(ArgumentError("near builder: invalid normal or chart tangents for Dᵀ target $t at ($u, $v)"))
    ν = a ./ area
    P.flip && (ν = .-ν)
    orientation = _dot3(n, ν) < 0 ? Int8(-1) : Int8(1)
    tilt = _norm3(n ./ scale .- orientation .* ν)
    rounding = 64eps(Float64)
    if tilt > rounding && hb > 0
        c = (u, v)
        h11 = _curved_nd2(P, c, (1.0, 0.0), ν, 0.0)
        h22 = _curved_nd2(P, c, (0.0, 1.0), ν, 0.0)
        h12 = (_curved_nd2(P, c, (1.0, 1.0), ν, 0.0) - h11 - h22) / 2
        κ = sqrt(h11^2 + h22^2 + 2h12^2) * (sum(abs2, yu) + sum(abs2, yv)) / area^2
        # A seam parameter can be rounded once more when selecting its cell.
        isfinite(κ) && (rounding += 2hb * κ)
    end
    return scale .* ν, tilt <= rounding ? orientation : Int8(0)
end

# A smooth contact uses its placed foot normal for the source row. At a crease
# the input normal must identify a participating side. Its sign selects the
# one-sided normal trace on each incident source, assuming consistent
# orientation across the incident charts at junctions. Node-rule subtraction
# still uses the input normals, matching the far sum at the original coordinates.
function _place_contact_normals!(Ts, ps, prod, tsl, rpos, owners, hb)
    seam_sign = zeros(Int8, length(owners))
    unmatched = Tuple{Int, Int, Int, NTuple{3, Float64}}[]
    for (i, k) in enumerate(prod)
        T = Ts[i]
        for r in eachindex(T.ur)
            t = tsl[k][rpos[i][r]]
            (T.cell[r] == (0, 0) || !isempty(owners[t])) && continue
            u, v = T.ur[r], T.vr[r]
            n, sign = _contact_normal(ps[k], u, v, _near_nrm(T.nrm, r), hb, t)
            seam = u == 0 || u == 1 || v == 0 || v == 1
            if sign != 0
                T.nrm[:, r] .= sign .* n
                seam && seam_sign[t] == 0 && (seam_sign[t] = sign)
            elseif seam
                push!(unmatched, (i, r, t, n))
            else
                throw(ArgumentError("near builder: Dᵀ target $t normal disagrees with its chart at ($u, $v)"))
            end
        end
    end
    for (i, r, t, n) in unmatched
        sign = seam_sign[t]
        sign != 0 || throw(ArgumentError("near builder: Dᵀ target $t normal disagrees with all incident chart normals"))
        Ts[i].nrm[:, r] .= sign .* n
    end
    return nothing
end

# targets rr without owners placed on P by their feet (a curved panel's: closest points)
function _place_points!(ur, vr, W, cell, rr::UnitRange{Int}, P, g, X::Matrix{Float64}, ts::Vector{Int},
                        hon::Float64, placement = nothing, placement_audit = nothing,
                        placement_iterations::Int = _CURVED_CLOSEST_ITERATIONS, far_cache = nothing, routes = UInt8[])
    @inbounds for r in rr
        t = ts[r]
        ur[r], vr[r], w = _near_point(P, g, (X[1, t] - P.anchor[1], X[2, t] - P.anchor[2], X[3, t] - P.anchor[3]))
        W[1, r], W[2, r], W[3, r] = w
    end
    return nothing
end

# A target within the mesh floor lies on the chart. Off-surface targets retain
# their resolved displacement, which matters near an edge with weight u^pw.
function _place_points!(ur, vr, W, cell, rr::UnitRange{Int}, P::CurvedPanel, g::_CurvedGeom, X::Matrix{Float64},
                        ts::Vector{Int}, hon::Float64, placement = nothing, placement_audit = nothing,
                        placement_iterations::Int = _CURVED_CLOSEST_ITERATIONS, far_cache = nothing, routes = UInt8[])
    @inbounds for r in rr
        t = ts[r]
        x = (X[1, t] - P.anchor[1], X[2, t] - P.anchor[2], X[3, t] - P.anchor[3])
        if far_cache !== nothing && _curved_batch_far(g, far_cache, x, hon)
            routes[r] = _CURVED_ANCHOR_ROUTE
            W[1, r], W[2, r], W[3, r] = x
            continue
        end
        u, v, w, capped = placement === nothing ? (_near_point(P, g, x)..., false) :
                          _recorded_curved_point(P, x, placement, placement_audit, placement_iterations)
        if capped && !isempty(routes)
            routes[r] = _CURVED_CAP_ROUTE
            if _curved_exact_kind(P) === :walk
                u, v, w = 0.5, 0.5, x .- curved_lpoint(P, 0.5, 0.5)
            end
        elseif hon >= 0 && _norm3(w) <= hon
            u, v, cell[r] = _curved_surface_cell(P, u, v, hon, t)
            w = (0.0, 0.0, 0.0)
        end
        ur[r], vr[r] = u, v
        W[1, r], W[2, r], W[3, r] = w
    end
    return nothing
end

# Round a seam foot to its side within the same physical floor. A near-zero
# width at the side creates a needle Duffy triangle.
function _curved_surface_cell(P, u, v, hon, t)
    _gcq_check_vrule(P, "curved self row")
    yu, yv = _tangents(P, u, v)
    u = _snap_foot(P.ru, u, hon / _norm3(yu))
    v = _snap_foot(P.rv, v, hon / _norm3(yv))
    cell = try
        _self_cell(P, u, v)
    catch e
        e isa ArgumentError || rethrow()
        throw(ArgumentError("curved self row: target $t at ($u, $v): " * e.msg))
    end
    return u, v, cell
end

function _snap_foot(r::TensorRule1D, x::Real, tol::Real)
    x <= tol && r.pw == 0 && return 0.0
    return x >= 1 - tol ? 1.0 : x
end

# On a TensorPanel in a single-layer build (hon ≥ 0), a target on the panel: its projection inside [0, 1]² and its
# height within hon, the mesh's rounding floor (_snap_floor: coplanar to the rounding of coordinates), is placed at its
# foot with w = 0, its row the panel's integral at that point of the panel [R-mm]. Not within the curved engine's
# max(1e-13 × the panel's diameter, floor) (_gcq_on_tol): at a weighted edge the single layer changes like δ^(1 + p)
# with the height δ (2e-9 of the potential at δ = 8e-14 by a u^-1/3 edge: Codex P4 verify 1, item 1), so a target any
# farther off keeps its height, its row the off-surface one (_near_point's foot and w). Inside the panel it gets its
# fine cell (_self_cell), so that its row is Task 1.5's self row: the Duffy rectangle around it plus the walk of the
# rest (inside a weighted edge segment too, at a positive parameter: the rectangle's u-extent in [u0/2, 3u0/2]). At a
# weighted rule's endpoint (u = 0 of a GCQ rule with pw ≠ 0, or v = 0; a GCQ × GCQ vertex: both), where the density's
# factor is singular and no rectangle fits, and where the rectangle would be narrower than its parameters carry
# (_self_rect_wide: a target far closer to such an edge than any node), the walk alone, to the depth cap, as the box
# engine integrated such targets: finite only where the density's factor is integrable around the target
# (_endpoint_check, an ArgumentError otherwise), its tail below the last box limitation L3.
function _place_points!(ur, vr, W, cell, rr::UnitRange{Int}, P::TensorPanel, g::_AffineGeom, X::Matrix{Float64},
                        ts::Vector{Int}, hon::Float64, _placement = nothing, _placement_audit = nothing,
                        _placement_iterations::Int = _CURVED_CLOSEST_ITERATIONS, _far_cache = nothing, _routes = UInt8[])
    @inbounds for r in rr
        t = ts[r]
        x = (X[1, t] - P.anchor[1], X[2, t] - P.anchor[2], X[3, t] - P.anchor[3])
        ur[r], vr[r], w = _near_point(P, g, x)
        W[1, r], W[2, r], W[3, r] = w
        hon >= 0 || continue
        on, u0, v0 = _tensor_on_panel(P, x, hon)
        on || continue
        ur[r], vr[r] = u0, v0
        W[1, r] = W[2, r] = W[3, r] = 0.0
        eu = P.ru.pw != 0 && u0 == 0; ev = P.rv.pw != 0 && v0 == 0
        if eu || ev
            _endpoint_check(P, eu, ev, t)
            continue
        end
        c = _self_cell(P, u0, v0)
        _self_rect_wide(first(_self_rect(g, P.ru, P.rv, c[1], c[2], u0, v0))) && (cell[r] = c)
    end
    return nothing
end

# whether x (P's anchor frame) lies on the TensorPanel P: its projection's parameters (as _near_point forms them) in
# [0, 1]² and its height within hon; and those parameters
function _tensor_on_panel(P::TensorPanel, x, hon::Float64)
    r0 = x .- P.o
    ut = dot(r0, P.eu) / P.Lu; vt = dot(r0, P.ev) / P.Lv; h = dot(r0, P.normal)
    return (0 <= ut <= 1 && 0 <= vt <= 1 && abs(h) <= hon), ut, vt
end

# The single layer at a target on a TensorPanel at a weighted rule's endpoint (eu: u = 0 with ru's pw ≠ 0; ev: v = 0
# with rv's): the density's factor u^pu (v^pv) around it is integrable against 1/r iff the sum of the exponents of the
# endpoints it sits on exceeds -1 (an edge: pu > -1; a GCQ × GCQ vertex: pu + pv > -1). An ArgumentError otherwise
# [R3-4]: the potential there diverges
function _endpoint_check(P::TensorPanel, eu::Bool, ev::Bool, t::Int)
    p = (eu ? P.ru.pw : 0.0) + (ev ? P.rv.pw : 0.0)
    p > -1 && return nothing
    where_ = eu && ev ? "the vertex u = v = 0" : eu ? "the edge u = 0" : "the edge v = 0"
    throw(ArgumentError("single layer: target $t lies on $where_ of a TensorPanel, where the density's factor " *
                        (eu ? "u^$(P.ru.pw)" : "") * (eu && ev ? " " : "") * (ev ? "v^$(P.rv.pw)" : "") *
                        " is singular: its single layer there diverges (the exponents sum to $p ≤ -1)"))
end

# B[rows[ix[b]], (i_u - 1) n_v + j_v] = R[i_u, b, j_v]: a batch's rows (R as _near_rows! writes them) into the block
function _put_rows!(B::AbstractMatrix{Float64}, rows::AbstractVector{Int}, ix::AbstractVector{Int},
                    R::AbstractArray{Float64, 3})
    nbu, m, nbv = size(R)
    @inbounds for iu in 1:nbu, jv in 1:nbv
        c = (iu - 1) * nbv + jv
        for b in 1:m
            B[rows[ix[b]], c] = R[iu, b, jv]
        end
    end
    return B
end

# Cached quadrature emits contiguous cardinal coefficients per target column.
function _put_rows!(B::AbstractMatrix{Float64}, rows::AbstractVector{Int}, ix::AbstractVector{Int},
                    R::AbstractMatrix{Float64})
    @inbounds for c in axes(R, 1), b in axes(R, 2)
        B[rows[ix[b]], c] = R[c, b]
    end
    return B
end

# Per-call selections for studies and tests of the exact curved builder.
struct _ExactCurvedNear <: NearQuadrature
    quad::GCQNearQuad
end

struct _SurrogateCurvedNear <: NearQuadrature
    quad::GCQNearQuad
    gcq::Bool
    bernstein::Bool
end
_SurrogateCurvedNear(q::GCQNearQuad; gcq::Bool = false, bernstein::Bool = false) =
    _SurrogateCurvedNear(q, gcq, bernstein)
_uses_bernstein(q::_SurrogateCurvedNear) = q.bernstein
_strict_curved_walk(::_SurrogateCurvedNear) = true

struct _GLCurvedNear <: NearQuadrature
    quad::GCQNearQuad
    bernstein::Bool
end
_GLCurvedNear(q::GCQNearQuad; bernstein::Bool = false) = _GLCurvedNear(q, bernstein)
_uses_bernstein(q::_GLCurvedNear) = q.bernstein
_strict_curved_walk(::_GLCurvedNear) = true

"""
    _CurvedOmissionList(; gl = (), gcq = ())

The builder uses the legacy near list by default. Supply this calibrated
option-A list explicitly for the fixtures used in the calibration. Radii are
measured in corner diameters around the source nodes and given as
`order => radius` pairs. GCQ radii calibrated on a solved density are
specific to that density and carry no certified omission bound. An unlisted
order or an infinite radius uses the legacy selector for that source.
GL × GL uses the larger axis order. GCQ × GL uses the tangential GL order independently of the number
of fine radial nodes per segment.
"""
struct _CurvedOmissionList{G <: Tuple, C <: Tuple}
    gl::G
    gcq::C
end

function _curved_omission_radii(radii)
    orders = Set{Int}()
    return map(Tuple(radii)) do entry
        entry isa Pair || throw(ArgumentError("curved omission radii need order => radius pairs"))
        order, radius = entry
        order isa Integer && 0 < order <= typemax(Int) || throw(ArgumentError("invalid curved omission order"))
        radius isa Real && radius >= 0 || throw(ArgumentError("invalid curved omission radius"))
        order in orders && throw(ArgumentError("duplicate curved omission order $order"))
        push!(orders, order)
        Int(order) => Float64(radius)
    end
end

_CurvedOmissionList(; gl = (), gcq = ()) =
    _CurvedOmissionList(_curved_omission_radii(gl), _curved_omission_radii(gcq))

function _curved_omission_radius(list::_CurvedOmissionList, P::CurvedPanel)
    if is_gl_panel(P) && P.ru.pw == P.rv.pw == 0
        order, radii = max(length(P.ru.x), length(P.rv.x)), list.gl
    elseif is_gcq(P.ru) && !is_gcq(P.rv) && P.rv.pw == 0
        order, radii = length(P.rv.x), list.gcq
    else
        return Inf
    end
    for (p, radius) in radii
        p == order && return radius
    end
    return Inf
end

struct _BatchCurvedNear{L <: Union{Nothing, _CurvedOmissionList}} <: NearQuadrature
    quad::GCQNearQuad
    bernstein::Bool
    stream_rows::Int
    list::L
end
function _BatchCurvedNear(q::GCQNearQuad; bernstein::Bool = false, stream_rows::Int = _CURVED_BATCH_STREAM_ROWS,
                         list::Union{Nothing, _CurvedOmissionList} = nothing)
    stream_rows > 0 || throw(ArgumentError("curved batch stream size must be positive"))
    bernstein && list !== nothing && throw(ArgumentError("curved omission radii and Bernstein lists require separate builds"))
    return _BatchCurvedNear(q, bernstein, stream_rows, list)
end
_BatchCurvedNear(q::GCQNearQuad, bernstein::Bool, stream_rows::Int) =
    _BatchCurvedNear(q; bernstein, stream_rows)
_uses_bernstein(q::_BatchCurvedNear) = q.bernstein
_strict_curved_walk(::_BatchCurvedNear) = true

_builder_sel(P, c, g, q) = _builder_sel(P, c)
function _builder_sel(P::CurvedPanel, c::_NearConfig, g, q::_BatchCurvedNear{<:_CurvedOmissionList})
    cutoff = _curved_omission_radius(q.list, P)
    isinf(cutoff) && return _builder_sel(P, c)
    diameter = g isa _CurvedGeom ? g.diam : _planar_diam(P)
    radius = cutoff * diameter
    sel = _CurvedNearSel(P.points, radius, radius, false)
    return sel, near_enclosure(sel)
end

struct _ExactCurvedPotential{F} <: PotentialEvaluator
    quad::GCQPotential{F}
end

const _FittedCurvedNear = Union{_SurrogateCurvedNear, _GLCurvedNear, _BatchCurvedNear}
const _PrivateCurvedNear = Union{_ExactCurvedNear, _BernsteinCurvedNear, _FittedCurvedNear}
_near_config(q::_PrivateCurvedNear, itf::DielectricInterface) = _near_config(q.quad, itf)

function _fit_builder_surrogate(g::_CurvedGeom, q::_FittedCurvedNear)
    (is_gl_panel(g.P) || q isa _BatchCurvedNear || (q isa _SurrogateCurvedNear && q.gcq)) || return g
    s = _fit_curved_surrogate(g.P)
    return s === nothing ? g : _CurvedGeom(g.P, g.diam, g.η, g.strict, s)
end
_fit_builder_surrogate(g::_AffineGeom, ::_FittedCurvedNear) = g
_has_surrogate(g::_CurvedGeom) = g.surrogate !== nothing
_has_surrogate(g::_AffineGeom) = false

# ---- the builder ----

"""
    _near_panel_blocks(itf, kernel, X, Nrm, owners; sources = eachindex(itf.panels), q, policy, hbox = nothing,
                       node_rule = true, batch = NEAR_BATCH, contract = nothing) -> (tsl, blocks, stats)

The one near builder [R3-7]: for every panel k of `sources` (indices; repeats and order ignored) its near targets
tsl[k] (sorted columns of X) and its block (tsl[k] × the panel's nodes) = exact row - node rule under `policy` (the
decision of the far sum the blocks pair with, `node_rule_policy`); the panels not in `sources` empty. `kernel` :dt
(Dᵀ with target normals `Nrm`), `:sl` (single layer), or `:dl`
(source-normal double layer on affine panels). Both `:sl` and `:dl` take arbitrary targets with `Nrm = nothing`.
`owners[t]` holds the panel nodes target t lies on, from _node_owners at the nodes or _snap_targets for potentials.
The builder uses their local_x in the anchor frame. Dᵀ normally takes targets at owned nodes.
`_ExactCurvedNear` accepts unowned targets with normals against curved source charts.
`q` can also be a `GCQNearQuad`, a `GCQPotential` or a resolved `_NearConfig`. For the single layer, a
target within `hbox` of a TensorPanel or curved chart is placed on the surface (_place_points!).
`hbox = nothing` uses the mesh rounding floor, as in the potential builder.
`node_rule = false`: the blocks are the exact rows alone (potential_tensor's direct replacement sum). `batch`: the
most targets of a panel's walk (≤ NEAR_BATCH; the rows do not depend on it). `contract = σ` (the one-shot potentials:
the single layer without reuse): no block is kept, each batch
of rows is contracted with σ (the interface's nodal values) as the traversal produces it, minus the node rule under
`policy` unless `node_rule` is false (_contract_rows!); `blocks` is then `vals`, vals[k][r] the value of the pair
(k, tsl[k][r]): the materialized block's row contracted alone (_row_dots), bit for bit. Peak memory: the near lists and
one batch's block per task, not every near block of the target set. See the file's header for the stages. `stats`:
targets, near rows (all of tsl), analytic zero rows, eligible rows, rows computed, shared exactly or by the gated
tier, uncertified gated shares, keys, self rows (targets with a Duffy rectangle), entries, and the stages' times
(lists, keys, rows, assembly; `t_targets`, the caller's time to gather the targets and owners, counts in the lists).
The blocks are the same on any number of threads; an ArgumentError of a stage on the threads is thrown as it is.
"""
function _near_panel_blocks(itf::DielectricInterface, kernel::Symbol, X::AbstractMatrix, Nrm,
                            owners::AbstractVector{Vector{_Owner}}; sources::AbstractVector{<:Integer} = eachindex(itf.panels),
                            q, policy::_NodeRulePolicy, t_targets::Float64 = 0.0, hbox::Union{Nothing, Real} = nothing,
                            node_rule::Bool = true, batch::Int = NEAR_BATCH,
                            contract::Union{Nothing, AbstractVector{<:Real}} = nothing,
                            listed_targets::Union{Nothing, AbstractVector{Vector{Int}}} = nothing,
                            placement_audit = nothing, placement_iterations::Int = _CURVED_CLOSEST_ITERATIONS)
    cf = _near_config(q, itf)
    _check_admission(cf.admission); _check_gcq_far(cf.gcq_far)
    kernel in (:dt, :sl, :dl) || throw(ArgumentError("near builder: kernel must be :dt, :sl or :dl, got :$kernel"))
    ps = itf.panels; np = length(ps)
    dd_start = (_CURVED_DD_PLACEMENTS[], _CURVED_DD_PLACEMENT_FALLBACKS[])
    X = Matrix{Float64}(X); m = size(X, 2)
    size(X, 1) == 3 || throw(DimensionMismatch("near builder: the targets must be 3 × m, got $(size(X))"))
    length(owners) == m || throw(DimensionMismatch("near builder: $(length(owners)) owner lists for $m targets"))
    unowned_targets = any(isempty, owners)
    unowned_dt = kernel === :dt && unowned_targets
    if kernel === :dt
        (Nrm === nothing || size(Nrm) != size(X)) && throw(DimensionMismatch("near builder: Dᵀ needs a normal per target"))
        unowned_dt && !(q isa _PrivateCurvedNear) &&
            throw(ArgumentError("near builder: every Dᵀ target must have a panel node owner"))
        Nrm = Matrix{Float64}(Nrm)
    end
    srcs = sort!(unique(Int.(collect(sources))))
    isempty(srcs) || (1 <= first(srcs) && last(srcs) <= np) ||
        throw(ArgumentError("near builder: sources must be panel indices in 1:$np"))
    1 <= batch <= NEAR_BATCH || throw(ArgumentError("near builder: batch must be in 1:$NEAR_BATCH, got $batch"))
    hbox === nothing || hbox >= 0 || throw(ArgumentError("near builder: hbox must be ≥ 0, got $hbox"))
    cols = contract === nothing ? UnitRange{Int}[] : panel_column_ranges(itf)         # (contract's only)
    if contract !== nothing
        kernel === :sl || throw(ArgumentError("near builder: contract is the single layer's (the one-shot potentials)"))
        cf.reuse && throw(ArgumentError("near builder: contract keeps no row to share: it needs reuse = false"))
        nn = last(cols[end])
        length(contract) == nn ||
            throw(DimensionMismatch("near builder: contract has $(length(contract)) values for the $nn nodes"))
    end
    σ = contract === nothing ? Float64[] : Vector{Float64}(contract)
    placement_iterations >= 1 || throw(ArgumentError("closest-point iterations must be positive"))
    tstart = time()
    tsl = [Int[] for _ in ps]; blocks = [zeros(0, num_points(P)) for P in ps]     # (the panels not in `sources`)
    vals = [Float64[] for _ in 1:np]
    prod = srcs                                                  # every source panel by the traversal
    # geometry: every panel (an owner's geometry places its node on the others), on the threads
    t1 = time()
    gs = Vector{Union{_AffineGeom, _CurvedGeom}}(undef, np)
    _tforeach_checked(1:np) do k
        g = _builder_geom(ps[k], cf)
        gs[k] = g isa _CurvedGeom && _strict_curved_walk(q) ? _CurvedGeom(g.P, g.diam, g.η, true) : g
    end
    t_fit = 0.0
    # Fit once per source. Its immutable coefficients also serve every
    # scheduled stream of that source and the unowned contact search.
    if q isa _FittedCurvedNear
        tfit = time()
        _tforeach_checked(prod) do k
            gs[k] = _fit_builder_surrogate(gs[k], q)
        end
        t_fit = time() - tfit
    end
    unowned_dt && any(k -> !(gs[k] isa _CurvedGeom), prod) &&
        throw(ArgumentError("near builder: Dᵀ targets without owners require curved source charts"))
    if kernel === :dl && any(k -> !(gs[k] isa _AffineGeom), prod)
        throw(ArgumentError("near builder: :dl needs affine source panels"))
    end
    if listed_targets !== nothing
        q isa _BatchCurvedNear && q.list === nothing && !q.bernstein && !unowned_targets &&
            all(k -> gs[k] isa _CurvedGeom, prod) ||
            throw(ArgumentError("frozen lists require owned targets and the curved batch builder"))
        length(listed_targets) == np || throw(DimensionMismatch("frozen lists need one vector per source panel"))
        for k in prod
            rs = listed_targets[k]
            isempty(rs) || (1 <= first(rs) && last(rs) <= m && issorted(rs; lt = <=)) ||
                throw(ArgumentError("frozen target indices must increase in 1:$m for panel $k"))
        end
    end
    sels = Vector{Any}(undef, np); encl = Vector{Tuple{NTuple{3, Float64}, Float64}}(undef, np)
    listed_targets === nothing && _tforeach_checked(prod) do k
        sels[k], encl[k] = _builder_sel(ps[k], cf, gs[k], q)
        if _uses_bernstein(q) && iszero(policy.rcut) && gs[k] isa _CurvedGeom && is_gl_panel(ps[k])
            sels[k] = _curved_bernstein_selector(ps[k], sels[k], cf.quad_tol)
        end
    end
    # the lists and the placed targets of each product panel, the largest enclosure first; hb the mesh's rounding floor
    # (the analytic zero rows' certificate)
    zero = Vector{BitVector}(undef, np)
    hb = kernel in (:dt, :dl) || hbox === nothing ? _snap_floor(ps) : Float64(hbox)
    hon = kernel === :sl || unowned_dt ? hb : -1.0
    unowned = hon >= 0 && unowned_targets
    share_normals = kernel === :dt && !unowned_targets && q isa _BatchCurvedNear
    TT = share_normals ? _NearTargets{typeof(view(Nrm, :, Int[]))} :
         kernel in (:dt, :dl) ? _NearTargets{Matrix{Float64}} : _NearTargets{Nothing}
    Ts = Vector{TT}(undef, length(prod))
    rpos = Vector{Union{Base.OneTo{Int}, Vector{Int}}}(undef, length(prod))
    placement_counts = if q isa Union{_BatchCurvedNear, _ExactCurvedNear} || placement_audit !== nothing
        [(; anchor = _CurvedPlacementCounts(), exact_band = _CurvedPlacementCounts(),
          nondeferred = _CurvedPlacementCounts(), contact = _CurvedPlacementCounts()) for _ in prod]
    else
        nothing
    end
    if m == 0                                                   # (no targets: empty lists, no KD tree)
        for (i, k) in enumerate(prod)
            tsl[k] = Int[]; zero[k] = falses(0)
            rpos[i] = Base.OneTo(0)
            Ts[i] = _panel_targets(ps, gs, k, Int[], X, Nrm, owners, kernel; share_normals)
        end
    else
        tree = listed_targets === nothing ? KDTree(X) : nothing
        priority = listed_targets === nothing ? [encl[k][2] for k in prod] : [length(listed_targets[k]) for k in prod]
        _tforeach_checked(sortperm(priority; rev = true)) do i
            k = prod[i]
            kind = q isa _BatchCurvedNear ? _curved_batch_kind(gs[k]) : :walk
            can_anchor = kind in (:gl, :gcq)
            deferred_curved = can_anchor && !unowned_targets
            far_cache = if can_anchor && unowned_targets
                g = gs[k]
                kind === :gl ? _curved_gl_near_cache(g.P, g.surrogate) : _curved_gcq_near_cache(g.P, g.surrogate)
            else
                nothing
            end
            ts, z = if listed_targets === nothing
                contact = placement_counts === nothing ? nothing : placement_counts[i].contact
                _panel_list(ps, ps[k], k, sels[k], encl[k], tree, X, Nrm, owners, kernel, cf, gs[k], hb, unowned,
                            contact, placement_audit, placement_iterations, far_cache)
            else
                rows = listed_targets[k]
                copy(rows), falses(length(rows))
            end
            tsl[k] = ts; zero[k] = z
            has_zero = any(z)
            rows = has_zero ? findall(!, z) : eachindex(ts)
            rpos[i] = rows
            placement = placement_counts === nothing ? nothing : placement_counts[i].nondeferred
            Ts[i] = _panel_targets(ps, gs, k, has_zero ? ts[rows] : ts, X, Nrm, owners, kernel;
                                   hon, deferred_curved, placement, placement_audit, placement_iterations,
                                   far_cache, share_normals, compact_exclusions = true)
        end
    end
    unowned_dt && _place_contact_normals!(Ts, ps, prod, tsl, rpos, owners, hb)
    t_lists = time() - t1 + t_targets                           # (with the caller's gathering of the targets)
    # the reuse plan
    t2 = time()
    psub = ps[prod]; gsub = gs[prod]
    plan = isempty(prod) ? nothing :
           _reuse_plan(psub, gsub, Ts, kernel; reuse = cf.reuse, η_leaf = cf.η_leaf, max_depth = cf.max_depth,
                       compact_unshared = q isa _BatchCurvedNear)
    t_keys = time() - t2
    # Allocate independent blocks in parallel. Row writers first touch
    # the payload as they fill it.
    t3 = time_ns()
    _tforeach(prod) do k
        if contract === nothing
            blocks[k] = Matrix{Float64}(undef, length(tsl[k]), num_points(ps[k]))
        else
            vals[k] = Vector{Float64}(undef, length(tsl[k]))
        end
    end
    after_alloc = time_ns()
    # BLAS at one thread while the rows run on Julia's tasks: several tasks calling a threaded BLAS at once oversubscribe
    # the cores, and the leaf maps' products (mul!) are then the same whatever BLAS thread count the caller set
    gl_near_rows = 0
    batch_state = if q isa _BatchCurvedNear
        kinds = map(_curved_batch_kind, gsub)
        # Large pools keep axis moments in their existing private leases.
        # A shared store otherwise puts all GCQ own jobs behind one lock.
        own_rule_store = _tforeach_nthreads() < 32 ? _CurvedGCQOwnRuleStore() : nothing
        (; kinds, q.stream_rows, counts = fill(_EMPTY_CURVED_BATCH, length(prod)),
           streams = zeros(Int, length(prod)), max_stream_rows = zeros(Int, length(prod)),
           max_stream_points = zeros(Int, length(prod)), placement_audit, placement_iterations, placement_counts,
           planning_ns = Ref(UInt64(0)), self_rule_store = _CurvedGLSelfRuleStore(),
           own_rule_store)
    else
        nothing
    end
    exact_inputs = if q isa Union{_BatchCurvedNear, _ExactCurvedNear} && kernel !== :dl
        (; anchors = map(p -> p.anchor, ps), sources = prod, targets = tsl, row_positions = rpos, coordinates = X, owners,
           counts = Ref(_EMPTY_CURVED_EXACT), elapsed_ns = Threads.Atomic{UInt64}(0),
           gl_composite = Threads.Atomic{Int}(0), gcq_composite = Threads.Atomic{Int}(0),
           foot_repairs = Threads.Atomic{Int}(0), foot_repair_failures = Threads.Atomic{Int}(0),
           foot_free_rows = Threads.Atomic{Int}(0),
           foot_free_cells = Threads.Atomic{Int}(0), foot_free_ns = Threads.Atomic{UInt64}(0),
           interval_exceptions = _CurvedIntervalExceptions())
    else
        nothing
    end
    strip_start = exact_inputs === nothing ? nothing : _curved_gl_strip_stats()
    work_start = exact_inputs === nothing ? nothing : _curved_kernel_certificate_work()
    gcq_fallback_start = exact_inputs === nothing ? UInt64(0) : _curved_gcq_own_fallback_ns()
    before_dispatch = time_ns()
    if plan !== nothing
        try
            warning = kernel === :dt && any(k -> ps[k] isa CurvedPanel,prod) ? Threads.Atomic{Bool}(false) : nothing
            gl_near_rows = _with_curved_normal_warning(warning) do
                _blas_single() do
                    _near_pair_rows!(psub, gsub, Ts, plan, kernel; η_leaf = cf.η_leaf, max_depth = cf.max_depth, batch,
                                     gl_near = q isa _GLCurvedNear, batch_state, exact_inputs) do i, ix, R
                        k = prod[i]
                        contract === nothing ? _put_rows!(blocks[k], rpos[i], ix, R) :
                            _contract_rows!(vals[k], ps[k], view(rpos[i], ix), tsl[k], R, X, policy, node_rule,
                                            view(σ, cols[k]))
                    end
                end
            end
        finally
            exact_inputs === nothing || _warn_curved_interval_exceptions(exact_inputs.interval_exceptions)
        end
    end
    after_dispatch = time_ns()
    # All curved pairs compute their own rows. Only visit blocks whose
    # reuse plan can contain a representative after the redo pass.
    if plan !== nothing && contract === nothing && (plan.exact > 0 || plan.gated > 0)
        _tforeach(length(prod)) do i
            _copy_shared!(blocks, prod, rpos, plan.src[i], i)
        end
    end
    after_copy = time_ns()
    t_rows = (after_copy - t3) * 1e-9
    t_block_alloc = (after_alloc - t3) * 1e-9
    t_row_setup = (before_dispatch - after_alloc) * 1e-9
    t_stream_plan = batch_state === nothing ? 0.0 : batch_state.planning_ns[] * 1e-9
    t_row_dispatch = (after_dispatch - before_dispatch) * 1e-9 - t_stream_plan
    t_shared_copy = (after_copy - after_dispatch) * 1e-9
    # assembly: the analytic zero rows, then the node rule subtracted under the policy (contract: done batch by batch)
    t4 = time()
    if contract === nothing
        order = sortperm([length(blocks[k]) for k in prod]; rev = true)
        _tforeach(order, () -> Float64[]) do i, scratch
            k = prod[i]
            _assemble_block!(blocks[k], zero[k], ps[k], tsl[k], X, Nrm, kernel, policy, node_rule; scratch)
        end
    end
    t_asm = time() - t4
    nzero = sum(k -> count(zero[k]), prod; init = 0)
    nrows = sum(length, tsl)
    pc = plan === nothing ? (eligible = 0, computed = 0, exact = 0, gated = 0, uncertified = 0, keys = 0) :
         (eligible = plan.eligible, computed = plan.computed, exact = plan.exact, gated = plan.gated,
          uncertified = plan.uncertified, keys = plan.keys)
    stats = (targets = m, near_rows = nrows, analytic_zero = nzero,
             eligible = pc.eligible, computed = pc.computed, exact = pc.exact, gated = pc.gated,
             uncertified = pc.uncertified, keys = pc.keys,
             self_rows = sum(T -> count(!=((0, 0)), T.cell), Ts; init = 0),
             entries = sum(k -> length(tsl[k]) * num_points(ps[k]), eachindex(ps); init = 0),
             t_lists = t_lists, t_keys = t_keys, t_rows = t_rows, t_assembly = t_asm,
             t_total = time() - tstart + t_targets,
             t_block_alloc, t_row_setup, t_stream_plan, t_row_dispatch, t_shared_copy)
    if q isa _FittedCurvedNear
        fitted = findall(_has_surrogate, gsub)
        stencil_rows = sum(eachindex(Ts); init = 0) do i
            k = prod[i]; T = Ts[i]
            _supports_curved_stencils(gsub[i]) || return 0
            count(t -> T.cell[t] != (0, 0) && _gl_self_node(ps[k], T, t) != 0, eachindex(T.cell))
        end
        stats = merge(stats, (; t_fit, surrogate_panels = length(fitted),
            surrogate_rows = sum(i -> length(tsl[prod[i]]), fitted; init = 0),
            surrogate_bytes = sum(i -> Base.summarysize(gsub[i].surrogate), fitted; init = 0),
            stencil_rows))
    end
    q isa _GLCurvedNear && (stats = merge(stats, (; gl_near_rows)))
    batch_state === nothing || (stats = merge(stats, _curved_batch_summary(batch_state, plan, Ts)))
    if placement_counts !== nothing
        batch_placement = (;
            anchor = _curved_placement_summary(placement_counts, :anchor),
            exact_band = _curved_placement_summary(placement_counts, :exact_band),
            nondeferred = _curved_placement_summary(placement_counts, :nondeferred),
            contact = _curved_placement_summary(placement_counts, :contact))
        curved_placement_fallbacks = sum(T -> count(==(_CURVED_CAP_ROUTE), T.curved_routes), Ts; init = 0)
        curved_reanchored_caps = sum(c -> c.exact_band.reanchored_caps, placement_counts; init = 0)
        stats = merge(stats, (; batch_placement, curved_placement_fallbacks, curved_reanchored_caps))
    end
    if exact_inputs !== nothing
        # Strip and standalone kernel telemetry are process-global deltas.
        # Exact composite exits, recovery counts and timers belong to this build.
        curved_certificate_exits = (; gl_composite = exact_inputs.gl_composite[],
            gcq_composite = exact_inputs.gcq_composite[], map(-, _curved_gl_strip_stats(), strip_start)...)
        curved_certificate_work = map(-, _curved_kernel_certificate_work(), work_start)
        curved_certificate_work = merge(curved_certificate_work,
            (; exact_foot_free_rows = exact_inputs.foot_free_rows[], exact_foot_repairs = exact_inputs.foot_repairs[],
               exact_foot_repair_failures = exact_inputs.foot_repair_failures[],
               exact_foot_free_cells = exact_inputs.foot_free_cells[],
               interval_exceptions = exact_inputs.interval_exceptions.counts))
        cf.verbose && @info "curved interval recovery" interval_exceptions=curved_certificate_work.interval_exceptions
        t_curved_exact_rows = exact_inputs.elapsed_ns[] * 1e-9
        t_curved_exact_foot_free = exact_inputs.foot_free_ns[] * 1e-9
        t_curved_gcq_own_fallbacks = (_curved_gcq_own_fallback_ns() - gcq_fallback_start) * 1e-9
        stats = merge(stats, (; curved_exact_rows = exact_inputs.counts[], curved_certificate_exits,
                              curved_certificate_work, t_curved_exact_rows, t_curved_exact_foot_free, t_curved_gcq_own_fallbacks))
    elseif any(k -> ps[k] isa CurvedPanel, prod)
        curved_certificate_work = (; dd_placed_feet = _CURVED_DD_PLACEMENTS[] - dd_start[1],
                                   dd_placement_fallbacks = _CURVED_DD_PLACEMENT_FALLBACKS[] - dd_start[2])
        stats = merge(stats, (; curved_certificate_work))
    end
    # (the planar quadrature's log keys, which the study harness reads: near_rows, in_plane, distinct, ...)
    cf.verbose && @info "near builder" kernel near_rows = nrows in_plane = nzero distinct = pc.computed exact = pc.exact gated = pc.gated uncertified = pc.uncertified keys = pc.keys entries = stats.entries t_lists t_keys t_rows t_assembly = t_asm t_total = stats.t_total
    return tsl, contract === nothing ? blocks : vals, stats
end

# The sink of a contracting build (_near_panel_blocks' `contract`): a batch's rows of panel P (R as _near_rows! writes
# them; rr their rows in the panel's block, ts = tsl[k] the panel's targets) into a block of their own, minus the node
# rule under the policy unless node_rule is false (_sub_node_rule!: each entry as the materialized block's assembly
# forms it), each row then contracted alone with the panel's nodal values σk (_row_dots!) into vals[rr]: every pair is
# written by one batch, so the tasks never share an entry
function _contract_rows!(vals::Vector{Float64}, P, rr::AbstractVector{Int}, ts::Vector{Int},
                         R::Union{AbstractMatrix{Float64}, AbstractArray{Float64, 3}},
                         X::Matrix{Float64}, policy::_NodeRulePolicy, node_rule::Bool,
                         σk::AbstractVector{Float64})
    nb = length(rr)
    B = Matrix{Float64}(undef, nb, num_points(P))
    _put_rows!(B, Base.OneTo(nb), Base.OneTo(nb), R)
    node_rule && _sub_node_rule!(B, P.points, P.weights, view(ts, rr), X, nothing, :sl, policy)
    _row_dots!(view(vals, rr), B, σk)
    return nothing
end

# the rows of product panel i (prod[i]) that the plan shares (src: (representative's index in prod, its pair)), copied
# from the representatives' blocks
function _copy_shared!(blocks, prod::Vector{Int}, rpos, src::Vector{NTuple{2, Int}}, i::Int)
    B = blocks[prod[i]]; rk = rpos[i]
    for (t, (i2, t2)) in enumerate(src)
        i2 == 0 && continue
        B2 = blocks[prod[i2]]; r = rk[t]; r2 = rpos[i2][t2]
        @inbounds for c in axes(B, 2)
            B[r, c] = B2[r2, c]
        end
    end
    return nothing
end

# panel P's block: its analytic zero rows 0, then minus the node rule (unless `node_rule` is false: the exact rows; behind
# this barrier P is concrete)
function _assemble_block!(B::Matrix{Float64}, zero::BitVector, P, ts::Vector{Int}, X::Matrix{Float64}, Nrm,
                          kernel::Symbol, policy::_NodeRulePolicy, node_rule::Bool = true;
                          scratch::Vector{Float64} = Float64[])
    @inbounds for r in axes(B, 1)
        zero[r] || continue
        for c in axes(B, 2)
            B[r, c] = 0.0
        end
    end
    node_rule || return B
    if kernel === :dl
        # The existing :d subtraction uses y - x. Reverse its normals to match Laplace3D_DxU.
        normals = [.-_node_normal(P, j) for j in eachindex(P.points)]
        return _sub_node_rule!(B, P.points, P.weights, ts, X, nothing, :d, policy; normals, scratch)
    end
    return _sub_node_rule!(B, P.points, P.weights, ts, X, Nrm, kernel, policy; scratch)
end

# _tforeach for the builder's stages whose work checks its arguments (a panel's geometry, rule, a target's placement):
# an ArgumentError of f is thrown as it is, the first in the order of `order` (after every task has finished), rather
# than wrapped by the tasks (any other exception is rethrown by them, wrapped)
_tforeach_checked(f, order) = _tforeach_checked((k, _) -> f(k), order, () -> nothing)

function _tforeach_checked(f::F, order, make_workspace::G) where {F, G}
    errs = Vector{Union{Nothing, ArgumentError}}(nothing, length(order))
    _tforeach(eachindex(order), make_workspace) do j, work
        try
            f(order[j], work)
        catch e
            e isa ArgumentError || rethrow()
            errs[j] = e
        end
    end
    j = findfirst(!isnothing, errs)
    j === nothing || throw(errs[j])
    return nothing
end

# ---- entry points ----

"""
    _near_block_correction(q, itf, kernel; policy, sources = eachindex(itf.panels)) -> (BlockCorrection, stats)

The near correction of `kernel` (:dt or :sl) at the nodes as a BlockCorrection, built from the blocks directly (no
sparse matrix: half the memory, no copy): the near part of the operator path, from the target lists to the finished
BlockCorrection, without the far operator (the harness's timed boundary of G1 and G3). `policy` is the far sum's.
"""
function _near_block_correction(q, itf::DielectricInterface, kernel::Symbol; policy::_NodeRulePolicy,
                                sources::AbstractVector{<:Integer} = eachindex(itf.panels), listed_targets = nothing)
    tsl, blocks, stats = _node_blocks(q, itf, kernel; policy, sources, listed_targets)
    t0 = time()
    n = num_points(itf)
    C = _block_correction(n, n, tsl, panel_column_ranges(itf), blocks)
    return C, merge(stats, (t_blockcorr = time() - t0,))
end

# the near correction of `kernel` at the nodes as one CSC matrix (the near-correction APIs: every block entry stored)
function _near_csc(q, itf::DielectricInterface, kernel::Symbol; policy::_NodeRulePolicy,
                   sources::AbstractVector{<:Integer} = eachindex(itf.panels))
    return first(_near_csc_stats(q, itf, kernel; policy, sources))
end

function _near_csc_stats(q, itf::DielectricInterface, kernel::Symbol; policy::_NodeRulePolicy, sources)
    tsl, blocks, stats = _node_blocks(q, itf, kernel; policy, sources)
    n = num_points(itf)
    return _blocks_to_csc(n, n, tsl, panel_column_ranges(itf), blocks; keep_zeros = true), stats
end

# the blocks of a square build: the nodes as the targets, each its own owner, gathered first (their time counted in the
# lists)
function _node_blocks(q, itf::DielectricInterface, kernel::Symbol; policy::_NodeRulePolicy, sources, listed_targets = nothing)
    t0 = time()
    X, Nrm = _node_coords(itf); owners = _node_owners(itf)
    return _near_panel_blocks(itf, kernel, X, kernel === :dt ? Nrm : nothing, owners; sources, q, policy,
                              t_targets = time() - t0, listed_targets)
end

# The far operator a matched build adds its blocks to, built for the same nodes: the backend's own (every built-in far
# field skips the coincident pairs only, so no build needs a far operator of its own)
_matched_far(far::FarField, itf::DielectricInterface) = far_field_operator(far, itf)

# A matched build's parts from the builder [R3-3]: the targets (the nodes), the far operator for them, its policy, then
# the blocks as a BlockCorrection, and the builder's stats (dielectric_operator)
function _builder_dt_parts(far::FarField, q, itf::DielectricInterface)
    F = _matched_far(far, itf)
    C, st = _near_block_correction(q, itf, :dt; policy = node_rule_policy(F))
    return F, C, st
end

"""
    near_corrections(q::GCQNearQuad, interface, sources = eachindex(interface.panels); kernel = :dt, policy = nothing)

The near correction of Dᵀ (`kernel = :dt`) or the single layer (`kernel = :sl`) at the nodes as an `N × N`
sparse matrix, nonzero only in the columns of the panels `sources` (positional; repeats ignored; full dimensions): the one builder (`_near_panel_blocks`) for `TensorPanel`
interfaces and for `CurvedPanel` ones under `admission = :planar`, every block entry stored (`_blocks_to_csc`). The
node rule is subtracted under `policy`, by default that of `default_far_field()` on the nodes
(`node_rule_policy(default_far_field(), X)`: rcut = 0, the coincident pairs only): the far
sum this correction is meant for. `CurvedPanel` interfaces under `admission = :tensor`: the curved engine
(`gcq_curved_row`) and SCTL's GL×GL blocks, the node rule subtracted under the same `policy`.
"""
function near_corrections(q::Union{GCQNearQuad, _PrivateCurvedNear}, interface::DielectricInterface,
                          sources::AbstractVector{<:Integer} = eachindex(interface.panels);
                          kernel::Symbol = :dt, policy::Union{Nothing, _NodeRulePolicy} = nothing)
    kernel in (:dt, :sl) || throw(ArgumentError("near_corrections: kernel must be :dt or :sl, got :$kernel"))
    pol = policy === nothing ? node_rule_policy(default_far_field(), first(_node_coords(interface))) : policy
    if !(q isa GCQNearQuad) || _on_builder(q, interface)
        return _near_csc(q, interface, kernel; policy = pol, sources)
    end
    kernel === :dt || throw(ArgumentError("near_corrections: for curved single-layer evaluation, use GCQPotential"))
    return _gcq_curved_near_corrections(q, interface, sources; policy = pol)
end

# dielectric_operator's parts: the builder's (matched far, BlockCorrection), or for the curved branch the same far
# operator and its policy with the curved engine's CSC
function _dt_parts(far::FarField, near::Union{GCQNearQuad, _PrivateCurvedNear}, interface::DielectricInterface)
    (!(near isa GCQNearQuad) || _on_builder(near, interface)) &&
        return _builder_dt_parts(far, near, interface)[1:2]
    F = _matched_far(far, interface)
    return F, _gcq_curved_near_corrections(near, interface, eachindex(interface.panels); policy = node_rule_policy(F))
end

# ---- potentials [R2-4] ----

"""
    near_potential_blocks(itf, X; q::GCQPotential) -> (Xs, owners, tsl, blocks)

The near part of GCQPotential `q`'s single layer at the targets X (3 × m) on the interfaces whose potential is the one
builder's (TensorPanels; flat CurvedPanels under `admission = :planar`: an ArgumentError for CurvedPanels under
`admission = :tensor`, the curved engine's, as potential_operator routes them), built in the order of a matched build [R3-3,
R5-2]: the targets snapped onto the nodes they lie on (_snap_targets, `q.scope`'s panels: Xs, the one coordinate the
far sum and the node rule see, and each target's owners), the far operator at Xs (`q.far`: _matched_pottrg_far), its
pair decision, then the blocks (_near_panel_blocks, :sl): per source panel its near targets tsl[k] (sorted columns of
Xs) and its block = exact row − node rule under that decision. With `summation = :replace`, the block contains
the exact row and the evaluator skips the node sum for that near panel. An owned target gets its owner panel's self row (the
Duffy rectangle in its fine cell, one row per panel at the parameters of its lowest owned node); every other source
panel its near row with the coincident pairs skipped; a target on a TensorPanel but on no node, the panel's row at its
foot (_place_points!).
"""
function near_potential_blocks(itf::DielectricInterface, X::AbstractMatrix;
                               q::Union{GCQPotential, _ExactCurvedPotential})
    if q isa GCQPotential && !_on_builder(q, itf)
        throw(ArgumentError("near_potential_blocks: GCQPotential's potential of CurvedPanels under admission = :tensor " *
                            "is the curved engine's (gcq_curved_row; potential_operator routes it there), not the one " *
                            "builder's: pass admission = :planar for flat panels"))
    end
    p = _near_potential(itf, X, q isa _ExactCurvedPotential ? q.quad : q)
    return p.Xs, p.owners, p.tsl, p.blocks
end

# A potential build's parts [R3-3]: the targets snapped (scope), the far operator at the snapped coordinates and its
# policy (built together, _matched_pottrg_far), and the blocks under that policy. With node_rule = false the
# blocks contain the exact rows, and F is nothing. With contract = σ the builder returns the contracted values
# as it produces the rows, without retaining the blocks. Snapping and ownership use the mesh floor (_snap_floor)
# and are independent of the other targets. Reuse can change a row within its certified bound if the target set changes.
_near_potential(itf::DielectricInterface, X::AbstractMatrix, q::GCQPotential;
                node_rule::Bool = q.summation === :correction, kw...) =
    _near_potential(itf, X; cf = _near_config(q, itf), scope = q.scope, far = q.far, node_rule, kw...)

function _near_potential(itf::DielectricInterface, X::AbstractMatrix; cf::_NearConfig, scope::Symbol, far,
                         node_rule::Bool = true, batch::Int = NEAR_BATCH,
                         contract::Union{Nothing, AbstractVector{<:Real}} = nothing)
    size(X, 1) == 3 || throw(DimensionMismatch("potential: the targets must be 3 × m, got $(size(X))"))
    t0 = time()
    X0 = Matrix{Float64}(X)
    hb = _snap_floor(itf.panels)                     # (the snapping's floor, also the on-surface tolerance)
    Xs, owners = _snap_targets(itf.panels, scope, X0; hbox = hb)
    t_targets = time() - t0
    F, policy = node_rule ? _matched_pottrg_far(far, itf, Xs) : (nothing, _NodeRulePolicy(0.0))
    tsl, out, stats = _near_panel_blocks(itf, :sl, Xs, nothing, owners; q = cf, policy, hbox = hb, node_rule, batch,
                                         t_targets, contract)
    return contract === nothing ? (; F, policy, Xs, owners, tsl, blocks = out, stats) :
                                  (; F, policy, Xs, owners, tsl, vals = out, stats)
end

function potential_operator(ev::_ExactCurvedPotential, itf::DielectricInterface, targets::AbstractMatrix)
    q = ev.quad
    return _builder_potential_operator(itf, targets; cf = _near_config(q, itf), scope = q.scope,
                                       far = q.far, summation = q.summation)
end

# Reuse the stored near rows across applications. Contract each row in node order, as the streamed wrappers do.
function _builder_potential_operator(itf::DielectricInterface, X::AbstractMatrix; summation::Symbol = :correction, kw...)
    p = _near_potential(itf, X; node_rule = summation === :correction, kw...)
    n = num_points(itf); nt = size(p.Xs, 2)
    if summation === :replace
        return _serial_map(nt, n) do σ
            σ_near = σ isa AbstractVector{Float64} ? σ : Vector{Float64}(σ)
            _sum_replaced_potential(itf, p.Xs, p.tsl, σ) do k, cols
                _row_dots(p.blocks[k], view(σ_near, cols))
            end
        end
    end
    C = _block_correction(nt, n, p.tsl, panel_column_ranges(itf), p.blocks; rowwise = true)
    F = p.F
    return _serial_map(σ -> F * σ .+ C * σ, nt, n)
end

# The study gate harness times the legacy planar builder boundary.
function _pn_corrections(q::GCQNearQuad, itf::DielectricInterface, kernel::Symbol; blocks::Bool = false)
    kernel in (:dt, :slp) || throw(ArgumentError("kernel must be :dt or :slp"))
    k = kernel === :dt ? :dt : :sl
    policy = _NodeRulePolicy(0.0)
    return blocks ? first(_near_block_correction(q, itf, k; policy)) : near_corrections(q, itf; kernel = k, policy)
end
