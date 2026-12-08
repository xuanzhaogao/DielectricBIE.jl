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
# - the analytic zero Dᵀ rows [R3-3]: a TensorPanel's targets on its plane (by the `plane` id of the target's panel)
#   are no rows at all where their node-rule terms are exactly zero, as the box builder never had them (an axis-aligned
#   panel's: the coordinate across the plane is the same for every node of it), and zero rows where not (a turned
#   panel's, its nodes' rounding; R-rr); a flat CurvedPanel's targets certified in its plane (Codex P3 item 2, rulings
#   R-jj, R-nn, R-rr: the height above it in its own frame, from the target's owner, within the mesh's rounding floor
#   hb, with a parallel normal) are zero rows too. A zero row's exact value is 0 and its block -(node rule), so that it
#   cancels the far sum's node-rule term of the pair (~1e-17 / r³ for a pair r apart; study 80). Any other near target,
#   a resolved gap above hb included, gets a product row;
# - placement: a target on a panel node (its owner) as a node, its own panel's at its parameters (a self row for the
#   single layer, and on a curved panel for Dᵀ too), another panel's through the side they share (_near_target; by its
#   closest point on a curved panel), any other point by its foot (_near_point);
# - rows: guarded reuse (_reuse_plan) and the traversal's rows (_near_pair_rows!), written into the blocks batch by
#   batch, then the shared rows copied from their representatives' blocks;
# - assembly: the zero rows, then the node rule subtracted under the policy (_sub_node_rule!, the decision of the far
#   sum the blocks are added to). GL×GL source panels with gl = :sctl: SCTL's blocks (_sctl_gl_blocks).

"""
    _Owner(panel, node, u, v, local_x, elem_x)

A panel node that a target lies on: the panel, the node's index in it, the node's parameters, its coordinates in the
panel's anchor frame (`local_x`: the exact local coordinates the builder's placement starts from; NaN parameters for a
panel without tensor rules, whose local_x is the stored node, _owner_of), and its absolute coordinates as the target's
evaluator sees the node (`elem_x`: an element-local copy, SCTLPotential's SCTL element node from a snapping's `node`
lookup, which may differ from the stored node by rounding; else the stored node). The two frames are two fields: the
builder reads local_x only, a monolithic evaluator elem_x only (_owner_elem_coords). In a square build node t is target
t, its own owner; _snap_targets gives potential targets theirs. The target's common far coordinate, which the far sum
and the node rule see, is kept apart (a column of the targets): the owners of one target may hold different copies of
it.
"""
struct _Owner
    panel::Int
    node::Int
    u::Float64
    v::Float64
    local_x::NTuple{3, Float64}
    elem_x::NTuple{3, Float64}
end

_owner_of(P::TensorPanel, k::Int, i::Int, nv::Int) =
    (u = P.ru.x[(i - 1) ÷ nv + 1]; v = P.rv.x[(i - 1) % nv + 1];
     _Owner(k, i, u, v, NTuple{3, Float64}(tensor_lpoint(P, u, v)), NTuple{3, Float64}(P.points[i])))
_owner_of(P::CurvedPanel, k::Int, i::Int, nv::Int) =
    _Owner(k, i, P.ru.x[(i - 1) ÷ nv + 1], P.rv.x[(i - 1) % nv + 1], P.lpoints[i], NTuple{3, Float64}(P.points[i]))
_owner_of(P, k::Int, i::Int, nv::Int) =
    (y = NTuple{3, Float64}(P.points[i]); _Owner(k, i, NaN, NaN, y, y))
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
    _snap_targets(panels, scope, X; eligible = nothing, node = nothing, hbox = nothing) -> (Xs, owners)

The targets X (3 × m) of a potential moved onto the panel nodes they lie on to rounding, and the nodes each then lies
on. The far sum and the node rule skip a target's pair with a node only at r = 0, and SCTL gives its Duffy self row
only to a target equal to its element's node: a target a rounding error off a node would keep the node rule's
uncancelled ~1/r in one of them. Moved onto the node, all of them skip the same pairs, and its rows are the node's.

The panels whose nodes count are all of them, or `eligible` (panel ids, any order, repeats ignored; SCTLPotential: its
own SCTL elements, never a proxy, whose nodes are not the panel's). `scope` decides only onto which of their nodes a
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
frame), with elem_x = `node(k, j)` when `node` is given: an element-local copy of the node, which may differ from the
stored one by rounding (SCTLPotential: SCTL's element nodes), passed to a monolithic evaluator by _owner_elem_coords;
local_x stays the anchor frame's, the builder's. A target's result depends only on its coordinate, the panels, `scope`,
`eligible` and `hbox` (by default the mesh's): not on the other targets, their order or that of `eligible`, nor on the
threads [Codex P4 1(a)].
"""
function _snap_targets(panels, scope::Symbol, X::AbstractMatrix; eligible = nothing, node = nothing,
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
            _snap_one!(Xs, owners, t, tree, Y, id, h, mv, reach, panels, node)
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
                    id::Vector{NTuple{2, Int}}, h::Vector{Float64}, mv::BitVector, reach::Float64, panels, node)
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
        push!(owners[t], _snap_owner(panels[k], k, j, node))
    end
    return nothing
end

# an owner of _snap_targets: _owner_of's record, its element copy node(k, j) when the caller has a lookup (local_x stays
# in the anchor frame: the builder reads it)
function _snap_owner(P, k::Int, j::Int, node)
    o = _owner_of(P, k, j, _nv(P))
    node === nothing && return o
    y = node(k, j)
    return _Owner(k, j, o.u, o.v, o.local_x, (Float64(y[1]), Float64(y[2]), Float64(y[3])))
end

# The floor of the snap radius, the builder's on-surface tolerance and its coplanarity certificate [R-mm, R-nn, R-rr]:
# 2^-48 × the larger of the largest coordinate extent of all panels' nodes and their largest coordinate magnitude, the
# rounding scale of the mesh's coordinates, 16 ulps of them (above 1e-13 × the size of the panels smaller than ~0.035
# of the mesh): the magnitude counts for a mesh away from the origin, whose coplanar nodes lie ~eps × |x| off each
# other's planes (2^-48 × 2e3 = 7e-12 for an octahedron 1e3 diameters out, against 3.6e-15 × its extent alone; a
# 1e-9-diameter gap, the smallest the scope's meshes have, stays far above it). The mesh's alone [Codex P4 1(a),
# ruling R-ll]: a target's snapping and its on-surface test depend on its own coordinate and the mesh, never on the
# other targets of a batch (a floor of the nodes' and the targets' extent let a far target move every other one onto
# the surface). FMM3D skips the pairs closer than ~2^-51 × its box, which holds the targets too: that band is the
# matched far operator's to settle (_matched_pottrg_far sums its sources directly), not the snapping's. (The curved
# engine's unmatched FMM3D keeps the old floor: _snap_hbox.)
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

# the targets of an evaluator that matches a target to its element's node by equality (SCTLPotential's monolithic
# one): an owned target at its first owner's elem_x (from a snapping with `node`: that element's copy of the node; the
# first, the lowest (panel, node), stands for all, as one coordinate per target is all such an evaluator takes; a split
# build gives each element its own copy instead, _sctl_gl_blocks), the others at Xs
function _owner_elem_coords(Xs::AbstractMatrix, owners::AbstractVector{Vector{_Owner}})
    Xe = Matrix{Float64}(Xs)
    for (t, ow) in enumerate(owners)
        isempty(ow) && continue
        Xe[1, t], Xe[2, t], Xe[3, t] = ow[1].elem_x
    end
    return Xe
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
gcq_far, gl (:sctl: GL×GL source panels by SCTL; :product: the traversal), reuse, assume_flat (a flat CurvedPanel
with a callable map is taken as affine, probed as _pn_geom does), the traversal's η_leaf and max_depth, and verbose.
`GCQNearQuad` gives its fields; `PlanarProductNearQuad` the planar configuration (admission :planar, gl :product,
reuse = symmetry, assume_flat), Task 6.1's wrapper translation.
"""
struct _NearConfig
    admission::Symbol
    quad_tol::Float64
    η::Float64
    gcq_far::Symbol
    gl::Symbol
    reuse::Bool
    assume_flat::Bool
    η_leaf::Float64
    max_depth::Int
    verbose::Bool
end
_near_config(q::GCQNearQuad) =
    _NearConfig(q.admission, q.quad_tol, q.η_gcq, q.gcq_far, q.gl, q.reuse, q.assume_flat, q.η_leaf, q.max_depth, false)
_near_config(q::PlanarProductNearQuad) =
    _NearConfig(:planar, 1e-12, q.η, :max, :product, q.symmetry, true, q.η_leaf, q.max_depth, q.verbose)
_near_config(c::_NearConfig) = c
# GCQPotential: its fields, no reuse (every row of arbitrary targets computed, as the potentials always did), the
# traversal's parameters GCQNearQuad's defaults (η_leaf, max_depth: read from them, not copied)
_near_config(q::GCQPotential) =
    _with(_near_config(GCQNearQuad()); admission = q.admission, quad_tol = q.quad_tol, η = q.η_gcq, gcq_far = q.gcq_far,
          gl = q.gl, reuse = false, assume_flat = q.assume_flat)
# a configuration with the given fields replaced, the others kept
_with(c::_NearConfig; kw...) = _NearConfig((get(kw, f, getfield(c, f)) for f in fieldnames(_NearConfig))...)
_with_reuse(c::_NearConfig, reuse::Bool) = _with(c; reuse)

# ---- geometry and selection ----

# the builder's geometry of a source panel: affine (a TensorPanel, a polyhedron panel, a flat CurvedPanel with
# `assume_flat`, whose normals must agree), or for any other CurvedPanel under admission :tensor its exact map
# (_CurvedGeom; the public entry points route such interfaces to the curved engine until Task 5.2); an ArgumentError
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
# the KD tree in the enclosure (c, R): see the file's header. Behind this function barrier P is concrete. (A TensorPanel
# needs neither k, its selector (gcq_near decides) nor its geometry.) A TensorPanel's Dᵀ targets on its plane (the
# mesher's plane id: the box builder's) have zero rows; they are left out where their node-rule terms are zero too (an
# axis-aligned panel's: the coordinate across the plane is the same for every node, _dt_node_terms_zero), else (a turned
# panel's, whose node terms are the coordinates' rounding) kept as zero rows when near, -(node rule) in the block, so
# that they cancel the far sum's terms of the pairs [Codex P3 item 2, R-rr]
function _panel_list(ps, P::TensorPanel, _, _, (c, R), tree, X::Matrix{Float64}, Nrm, owners, kernel::Symbol,
                     cf::_NearConfig, _, _)
    cand = sort!(inrange(tree, collect(c), R))
    ts = Int[]; zero = falses(0)
    ax = kernel === :dt ? _axis_plane(P) : 0
    for t in cand
        ow = owners[t]
        inplane = false
        if kernel === :dt
            o = ow[1]
            Pt = ps[o.panel]
            inplane = Pt isa TensorPanel && Pt.plane == P.plane
            inplane && _dt_node_terms_zero(P, ax, X, Nrm, t) && continue
        end
        _gcq_isnear(P, _target_local(ps, P, X, ow, t); quad_tol = cf.quad_tol, η_gcq = cf.η, gcq_far = cf.gcq_far) &&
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

# a curved panel: the candidates near it by the admission's rule, its own nodes among them (within its radius of a
# node); no analytic zero row (a curved panel's own and coplanar Dᵀ rows are not zero)
function _panel_list(ps, P::CurvedPanel, k::Int, sel::_CurvedNearSel, (c, R), tree, X::Matrix{Float64}, Nrm, owners,
                     kernel::Symbol, cf::_NearConfig, g::_CurvedGeom, _)
    cand = sort!(inrange(tree, collect(c), R))
    ts = filter(t -> @inbounds(_isnear(sel, (X[1, t], X[2, t], X[3, t]))), cand)
    return ts, falses(length(ts))
end
# A flat CurvedPanel's targets in its plane, certified (Codex P3 item 2, rulings R-jj, R-nn): the height above the plane
# through y(0, 0) = anchor + o in the panel's own frame, from the target's owner ((anchor_t - anchor_P) + its local
# coordinates, _target_local: never absolute positions, whose rounding grows with the distance from the origin; a Dᵀ
# target always has an owner), within the mesh's rounding floor hb (_snap_floor: in the plane by design, R-nn), with a
# parallel normal. A target a resolved gap above hb keeps its product row wherever the mesh lies (the old test, at
# 1e-13 × (diam + |anchor|), took a pair 1e-6 apart at x = 1e8 for coplanar)
function _panel_list(ps, P::CurvedPanel, k::Int, sel::_CurvedNearSel, (c, R), tree, X::Matrix{Float64}, Nrm, owners,
                     kernel::Symbol, cf::_NearConfig, g::_AffineGeom, hb::Float64)
    cand = sort!(inrange(tree, collect(c), R))
    ts = filter(t -> @inbounds(_isnear(sel, (X[1, t], X[2, t], X[3, t]))), cand)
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

"""
    _panel_targets(ps, gs, k, ts, X, Nrm, owners, kernel; hon = -1) -> _NearTargets

The targets ts (columns of X, their owners) of source panel k placed on it (gs: the panels' geometries, affine or
curved): a target that P owns at its node's parameters (w = 0), in its owned cell for the single layer and, on a
curved panel, for Dᵀ (_self_cell: an ArgumentError in the weighted edge segment of a polyhedron or curved panel's GCQ
rule); one on another panel's node through the side they share (_near_target; by its closest point on a curved
panel); any other point by its foot (_near_point), on a TensorPanel in a single-layer build
(`hon` ≥ 0, the on-surface tolerance) at its foot on the panel when it lies on it (_place_points!). The normals
Nrm[:, ts] for Dᵀ. The targets go by runs of one owner panel through _place!, a function barrier: the panels of a
polyhedron mesh differ in their closures' types, so a vector of them is abstract, and placing each target through it
dispatched dynamically.
"""
function _panel_targets(ps, gs, k::Int, ts::Vector{Int}, X::Matrix{Float64}, Nrm, owners, kernel::Symbol;
                        hon::Float64 = -1.0)
    nt = length(ts)
    ur = zeros(nt); vr = zeros(nt); W = zeros(3, nt); cell = fill((0, 0), nt)
    P = ps[k]; g = gs[k]
    a = 1
    while a <= nt
        ka = _placing_panel(owners[ts[a]], k); b = a
        while b < nt && _placing_panel(owners[ts[b + 1]], k) == ka
            b += 1
        end
        if ka == 0
            _place_points!(ur, vr, W, cell, a:b, P, g, X, ts, kernel === :sl ? hon : -1.0)
        else
            _place!(ur, vr, W, cell, a:b, P, g, ps[ka], gs[ka], ka == k, kernel === :sl, ts, owners, k)
        end
        a = b + 1
    end
    return _NearTargets(ur, vr, W, kernel === :dt ? Nrm[:, ts] : nothing, cell, fill(_NO_EXCL, nt))
end

# the panel whose node places a target on panel k: k when k owns it (its self row), else its first owner's; 0 for none
_placing_panel(ow::Vector{_Owner}, k::Int) = isempty(ow) ? 0 : _owns(ow, k) ? k : ow[1].panel
# and that node: the owner on panel k, else the first
_placing_owner(ow::Vector{_Owner}, k::Int) = (i = findfirst(o -> o.panel == k, ow); ow[i === nothing ? 1 : i])

# targets rr (owned; the placing owner, _placing_owner, on panel Pt of geometry gt) placed on P (geometry g); own
# (P === Pt): a target of P's own node at its parameters, in its cell for the single layer and on a curved panel for
# Dᵀ (an affine panel's own Dᵀ rows are zero: its nodes are no Dᵀ targets of it, the lists' analytic zero rows)
function _place!(ur::Vector{Float64}, vr::Vector{Float64}, W::Matrix{Float64}, cell::Vector{NTuple{2, Int}},
                 rr::UnitRange{Int}, P, g, Pt, gt, own::Bool, sl::Bool, ts::Vector{Int}, owners, k::Int)
    at = Pt.anchor .- P.anchor
    @inbounds for r in rr
        o = _placing_owner(owners[ts[r]], k)
        if own
            sl || g isa _CurvedGeom ||
                throw(ArgumentError("near builder: target $(ts[r]), a node of panel $k, off its own plane in a Dᵀ " *
                                    "build (its row would be on the panel)"))
            ur[r], vr[r] = o.u, o.v
            cell[r] = _self_cell(P, o.u, o.v)
        else
            ur[r], vr[r], w = _near_target(P, g, Pt, gt, at, o.u, o.v, at .+ o.local_x)
            W[1, r], W[2, r], W[3, r] = w
        end
    end
    return nothing
end

# targets rr without owners placed on P by their feet (a curved panel's: closest points)
function _place_points!(ur, vr, W, cell, rr::UnitRange{Int}, P, g, X::Matrix{Float64}, ts::Vector{Int},
                        hon::Float64)
    @inbounds for r in rr
        t = ts[r]
        ur[r], vr[r], w = _near_point(P, g, (X[1, t] - P.anchor[1], X[2, t] - P.anchor[2], X[3, t] - P.anchor[3]))
        W[1, r], W[2, r], W[3, r] = w
    end
    return nothing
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
                        ts::Vector{Int}, hon::Float64)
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

# ---- the builder ----

"""
    _sctl_gl_blocks(itf, gl, kernel, X, Nrm, owners; tol, policy) -> (tsl, blocks)

SCTL's near and Duffy self rows of the GL×GL panels `gl` for the targets X (their normals Nrm for Dᵀ, their owners),
minus the node rule under `policy`, as per-panel blocks (needs `using SCTL`: DielectricBIESCTLExt).
"""
function _sctl_gl_blocks end
_sctl_gl_blocks(itf, gl, kernel, X, Nrm, owners; kw...) = isempty(gl) ?
    ([Int[] for _ in itf.panels], [zeros(0, num_points(P)) for P in itf.panels]) :
    error("the GL×GL panels' near rows are SCTL's (gl = :sctl): run `using SCTL` (it loads DielectricBIESCTLExt), " *
          "or pass gl = :product")

"""
    _near_panel_blocks(itf, kernel, X, Nrm, owners; sources = eachindex(itf.panels), q, policy, hbox = 0,
                       node_rule = true, batch = NEAR_BATCH, contract = nothing) -> (tsl, blocks, stats)

The one near builder [R3-7]: for every panel k of `sources` (indices; repeats and order ignored) its near targets
tsl[k] (sorted columns of X) and its block (tsl[k] × the panel's nodes) = exact row - node rule under `policy` (the
decision of the far sum the blocks pair with, `node_rule_policy`); the panels not in `sources` empty. `kernel` :dt
(Dᵀ at targets with the normals Nrm, on panel nodes: every target needs an owner) or :sl (the single layer, Nrm
`nothing`); `owners[t]` the panel nodes target t lies on (_node_owners for a square build: the nodes; _snap_targets'
for potentials: their local_x in the anchor frame is all the builder reads). `q` a `GCQNearQuad`,
`PlanarProductNearQuad` or `GCQPotential` (or its _NearConfig). Single layer: a target without owners that lies on a
TensorPanel to rounding (its height above the panel's plane within `hbox`: for potentials the mesh's rounding floor,
_snap_floor; 0 by default) is placed on it (_place_points!), any other keeps its height [R-mm].
`node_rule = false`: the product panels' blocks are the exact rows alone (potential_tensor's direct replacement sum;
SCTL's are always (exact) − (node rule)). `batch`: the most targets of a panel's walk (≤ NEAR_BATCH; the rows do not
depend on it). `contract = σ` (the one-shot potentials: the single layer without reuse): no block is kept, each batch
of rows is contracted with σ (the interface's nodal values) as the traversal produces it, minus the node rule under
`policy` unless `node_rule` is false (_contract_rows!), SCTL's blocks as they come; `blocks` is then `vals`, vals[k][r]
the value of the pair (k, tsl[k][r]): the materialized block's row contracted alone (_row_dots), bit for bit. Peak
memory: SCTL's blocks (as before the builder), the near lists and one batch's block per task, not every near block of
the target set. See the file's header for the stages. `stats`: targets, near rows (all of tsl), analytic zero rows,
delegated rows (SCTL's), eligible rows (the rest), rows computed, shared exactly or by the gated tier, uncertified
gated shares, keys, self rows (targets with a Duffy rectangle), entries, and the stages' times (lists, keys, rows, sctl,
assembly; `t_targets`, the caller's time to gather the targets and owners, counts in the lists). The blocks are the
same on any number of threads; an ArgumentError of a stage on the threads is thrown as it is.
"""
function _near_panel_blocks(itf::DielectricInterface, kernel::Symbol, X::AbstractMatrix, Nrm,
                            owners::AbstractVector{Vector{_Owner}}; sources::AbstractVector{<:Integer} = eachindex(itf.panels),
                            q, policy::_NodeRulePolicy, t_targets::Float64 = 0.0, hbox::Real = 0.0,
                            node_rule::Bool = true, batch::Int = NEAR_BATCH,
                            contract::Union{Nothing, AbstractVector{<:Real}} = nothing)
    cf = _near_config(q)
    _check_admission(cf.admission); _check_gcq_far(cf.gcq_far)
    kernel in (:dt, :sl) || throw(ArgumentError("near builder: kernel must be :dt or :sl, got :$kernel"))
    ps = itf.panels; np = length(ps)
    X = Matrix{Float64}(X); m = size(X, 2)
    size(X, 1) == 3 || throw(DimensionMismatch("near builder: the targets must be 3 × m, got $(size(X))"))
    length(owners) == m || throw(DimensionMismatch("near builder: $(length(owners)) owner lists for $m targets"))
    if kernel === :dt
        (Nrm === nothing || size(Nrm) != size(X)) && throw(DimensionMismatch("near builder: Dᵀ needs a normal per target"))
        any(isempty, owners) &&
            throw(ArgumentError("near builder: Dᵀ rows at targets that lie on no panel node (Task 4.x); every Dᵀ " *
                                "target must have an owner"))
        Nrm = Matrix{Float64}(Nrm)
    end
    srcs = sort!(unique(Int.(collect(sources))))
    isempty(srcs) || (1 <= first(srcs) && last(srcs) <= np) ||
        throw(ArgumentError("near builder: sources must be panel indices in 1:$np"))
    1 <= batch <= NEAR_BATCH || throw(ArgumentError("near builder: batch must be in 1:$NEAR_BATCH, got $batch"))
    hbox >= 0 || throw(ArgumentError("near builder: hbox must be ≥ 0, got $hbox"))
    cols = contract === nothing ? UnitRange{Int}[] : panel_column_ranges(itf)         # (contract's only)
    if contract !== nothing
        kernel === :sl || throw(ArgumentError("near builder: contract is the single layer's (the one-shot potentials)"))
        cf.reuse && throw(ArgumentError("near builder: contract keeps no row to share: it needs reuse = false"))
        nn = last(cols[end])
        length(contract) == nn ||
            throw(DimensionMismatch("near builder: contract has $(length(contract)) values for the $nn nodes"))
    end
    σ = contract === nothing ? Float64[] : Vector{Float64}(contract)
    tstart = time()
    # the GL×GL source panels by SCTL first, so that a missing SCTL fails before any product row
    cf.gl in (:sctl, :product) || throw(ArgumentError("near builder: gl must be :sctl or :product, got :$(cf.gl)"))
    glp = cf.gl === :sctl ? filter(k -> is_gl_panel(ps[k]), srcs) : Int[]
    tsl, blocks = _sctl_gl_blocks(itf, glp, kernel, X, Nrm, owners; tol = cf.quad_tol, policy)
    # contract: SCTL's blocks contracted as they come, then released
    vals = [Float64[] for _ in 1:np]
    if contract !== nothing
        for k in glp
            vals[k] = _row_dots(blocks[k], view(σ, cols[k]))
            blocks[k] = Matrix{Float64}(undef, 0, 0)
        end
    end
    t_sctl = time() - tstart
    prod = setdiff(srcs, glp)
    stats0 = (delegated = sum(k -> length(tsl[k]), glp; init = 0),)
    # geometry: every panel (an owner's geometry places its node on the others), on the threads
    t1 = time()
    gs = Vector{Union{_AffineGeom, _CurvedGeom}}(undef, np)
    _tforeach_checked(1:np) do k
        gs[k] = _builder_geom(ps[k], cf)
    end
    sels = Vector{Any}(undef, np); encl = Vector{Tuple{NTuple{3, Float64}, Float64}}(undef, np)
    _tforeach_checked(prod) do k
        sels[k], encl[k] = _builder_sel(ps[k], cf)
    end
    # the lists and the placed targets of each product panel, the largest enclosure first; hb the mesh's rounding floor
    # (the analytic zero rows' certificate)
    zero = Vector{BitVector}(undef, np)
    hb = kernel === :dt ? _snap_floor(ps) : 0.0
    TT = kernel === :dt ? _NearTargets{Matrix{Float64}} : _NearTargets{Nothing}
    Ts = Vector{TT}(undef, length(prod))
    if m == 0                                                   # (no targets: empty lists, no KD tree)
        for (i, k) in enumerate(prod)
            tsl[k] = Int[]; zero[k] = falses(0)
            Ts[i] = _panel_targets(ps, gs, k, Int[], X, Nrm, owners, kernel)
        end
    else
        tree = KDTree(X)
        _tforeach_checked(sortperm([encl[k][2] for k in prod]; rev = true)) do i
            k = prod[i]
            ts, z = _panel_list(ps, ps[k], k, sels[k], encl[k], tree, X, Nrm, owners, kernel, cf, gs[k], hb)
            tsl[k] = ts; zero[k] = z
            Ts[i] = _panel_targets(ps, gs, k, ts[.!z], X, Nrm, owners, kernel; hon = Float64(hbox))
        end
    end
    t_lists = time() - t1 + t_targets                           # (with the caller's gathering of the targets)
    # the reuse plan
    t2 = time()
    psub = ps[prod]; gsub = gs[prod]
    plan = isempty(prod) ? nothing :
           _reuse_plan(psub, gsub, Ts, kernel; reuse = cf.reuse, η_leaf = cf.η_leaf, max_depth = cf.max_depth)
    t_keys = time() - t2
    # the blocks (contract: the pairs' values): allocated here, then filled on the threads (hundreds of large
    # allocations from all threads at once set off one stop-the-world collection after another)
    t3 = time()
    for k in prod
        if contract === nothing
            blocks[k] = Matrix{Float64}(undef, length(tsl[k]), num_points(ps[k]))
        else
            vals[k] = Vector{Float64}(undef, length(tsl[k]))
        end
    end
    rpos = [findall(.!zero[k]) for k in prod]                   # the block row of each pair
    # BLAS at one thread while the rows run on Julia's tasks: several tasks calling a threaded BLAS at once oversubscribe
    # the cores, and the leaf maps' products (mul!) are then the same whatever BLAS thread count the caller set
    if plan !== nothing
        _blas_single() do
            _near_pair_rows!(psub, gsub, Ts, plan, kernel; η_leaf = cf.η_leaf, max_depth = cf.max_depth, batch) do i, ix, R
                k = prod[i]
                contract === nothing ? _put_rows!(blocks[k], rpos[i], ix, R) :
                    _contract_rows!(vals[k], ps[k], view(rpos[i], ix), tsl[k], R, X, policy, node_rule,
                                    view(σ, cols[k]))
            end
        end
        # the shared rows from their representatives' blocks, once every computed row is in place (contract: no reuse)
        contract === nothing && _tforeach(length(prod)) do i
            _copy_shared!(blocks, prod, rpos, plan.src[i], i)
        end
    end
    t_rows = time() - t3
    # assembly: the analytic zero rows, then the node rule subtracted under the policy (contract: done batch by batch)
    t4 = time()
    contract === nothing && _tforeach(sortperm([length(blocks[k]) for k in prod]; rev = true)) do i
        k = prod[i]
        _assemble_block!(blocks[k], zero[k], ps[k], tsl[k], X, Nrm, kernel, policy, node_rule)
    end
    t_asm = time() - t4
    nzero = sum(k -> count(zero[k]), prod; init = 0)
    nrows = sum(length, tsl)
    pc = plan === nothing ? (eligible = 0, computed = 0, exact = 0, gated = 0, uncertified = 0, keys = 0) :
         (eligible = plan.eligible, computed = plan.computed, exact = plan.exact, gated = plan.gated,
          uncertified = plan.uncertified, keys = plan.keys)
    stats = (targets = m, near_rows = nrows, analytic_zero = nzero, delegated = stats0.delegated,
             eligible = pc.eligible, computed = pc.computed, exact = pc.exact, gated = pc.gated,
             uncertified = pc.uncertified, keys = pc.keys,
             self_rows = sum(T -> count(!=((0, 0)), T.cell), Ts; init = 0),
             entries = sum(k -> length(tsl[k]) * num_points(ps[k]), eachindex(ps); init = 0),
             t_lists = t_lists, t_keys = t_keys, t_rows = t_rows, t_sctl = t_sctl, t_assembly = t_asm,
             t_total = time() - tstart + t_targets)
    # (the planar quadrature's log keys, which the study harness reads: near_rows, in_plane, distinct, ...)
    cf.verbose && @info "near builder" kernel near_rows = nrows in_plane = nzero distinct = pc.computed exact = pc.exact gated = pc.gated uncertified = pc.uncertified keys = pc.keys entries = stats.entries delegated = stats.delegated t_lists t_keys t_rows t_sctl t_assembly = t_asm t_total = stats.t_total
    return tsl, contract === nothing ? blocks : vals, stats
end

# The sink of a contracting build (_near_panel_blocks' `contract`): a batch's rows of panel P (R as _near_rows! writes
# them; rr their rows in the panel's block, ts = tsl[k] the panel's targets) into a block of their own, minus the node
# rule under the policy unless node_rule is false (_sub_node_rule!: each entry as the materialized block's assembly
# forms it), each row then contracted alone with the panel's nodal values σk (_row_dots!) into vals[rr]: every pair is
# written by one batch, so the tasks never share an entry
function _contract_rows!(vals::Vector{Float64}, P, rr::AbstractVector{Int}, ts::Vector{Int},
                         R::AbstractArray{Float64, 3}, X::Matrix{Float64}, policy::_NodeRulePolicy, node_rule::Bool,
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
function _copy_shared!(blocks, prod::Vector{Int}, rpos::Vector{Vector{Int}}, src::Vector{NTuple{2, Int}}, i::Int)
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
                          kernel::Symbol, policy::_NodeRulePolicy, node_rule::Bool = true)
    @inbounds for r in axes(B, 1)
        zero[r] || continue
        for c in axes(B, 2)
            B[r, c] = 0.0
        end
    end
    node_rule || return B
    return _sub_node_rule!(B, P.points, P.weights, ts, X, Nrm, kernel, policy)
end

# _tforeach for the builder's stages whose work checks its arguments (a panel's geometry, rule, a target's placement):
# an ArgumentError of f is thrown as it is, the first in the order of `order` (after every task has finished), rather
# than wrapped by the tasks (any other exception is rethrown by them, wrapped)
function _tforeach_checked(f, order)
    errs = Vector{Union{Nothing, ArgumentError}}(nothing, length(order))
    _tforeach(eachindex(order)) do j
        try
            f(order[j])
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

# whether the builder serves GCQNearQuad on this interface: TensorPanels, and CurvedPanels under the planar admission
# (its curved panels with admission :tensor are the curved engine's until Task 5.2)
_on_builder(q::GCQNearQuad, itf::DielectricInterface{<:TensorPanel}) = true
_on_builder(q::GCQNearQuad, itf::DielectricInterface) = q.admission === :planar

"""
    _near_block_correction(q, itf, kernel; policy, sources = eachindex(itf.panels)) -> (BlockCorrection, stats)

The near correction of `kernel` (:dt or :sl) at the nodes as a BlockCorrection, built from the blocks directly (no
sparse matrix: half the memory, no copy): the near part of the operator path, from the target lists to the finished
BlockCorrection, without the far operator (the harness's timed boundary of G1 and G3). `policy` is the far sum's.
"""
function _near_block_correction(q, itf::DielectricInterface, kernel::Symbol; policy::_NodeRulePolicy,
                                sources::AbstractVector{<:Integer} = eachindex(itf.panels))
    tsl, blocks, stats = _node_blocks(q, itf, kernel; policy, sources)
    t0 = time()
    n = num_points(itf)
    C = _block_correction(n, n, tsl, panel_column_ranges(itf), blocks)
    return C, merge(stats, (t_blockcorr = time() - t0,))
end

# the near correction of `kernel` at the nodes as one CSC matrix (the near-correction APIs: every block entry stored)
function _near_csc(q, itf::DielectricInterface, kernel::Symbol; policy::_NodeRulePolicy,
                   sources::AbstractVector{<:Integer} = eachindex(itf.panels))
    tsl, blocks, _ = _node_blocks(q, itf, kernel; policy, sources)
    n = num_points(itf)
    return _blocks_to_csc(n, n, tsl, panel_column_ranges(itf), blocks; keep_zeros = true)
end

# the blocks of a square build: the nodes as the targets, each its own owner, gathered first (their time counted in the
# lists)
function _node_blocks(q, itf::DielectricInterface, kernel::Symbol; policy::_NodeRulePolicy, sources)
    t0 = time()
    X, Nrm = _node_coords(itf); owners = _node_owners(itf)
    return _near_panel_blocks(itf, kernel, X, kernel === :dt ? Nrm : nothing, owners; sources, q, policy,
                              t_targets = time() - t0)
end

# The far operator a matched build adds its blocks to, built for the same nodes: FMM3D matched (_matched_fmm3d_far),
# any other backend's own
_matched_far(far::FMM3DFarField, itf::DielectricInterface) = _matched_fmm3d_far(itf, far)
_matched_far(far::FarField, itf::DielectricInterface) = far_field_operator(far, itf)

# A matched build's parts from the builder [R3-3]: the targets (the nodes), the far operator for them, its policy, then
# the blocks as a BlockCorrection, and the builder's stats (dielectric_operator, lhs_dielectric_box3d_gcq_fmm3d)
function _builder_dt_parts(far::FarField, q, itf::DielectricInterface)
    F = _matched_far(far, itf)
    C, st = _near_block_correction(q, itf, :dt; policy = node_rule_policy(F))
    return F, C, st
end

"""
    near_corrections(q::GCQNearQuad, interface, sources = eachindex(interface.panels); policy = nothing)

The near correction of Dᵀ at the nodes as an `N × N` sparse matrix, nonzero only in the columns of the panels
`sources` (positional; repeats ignored; full dimensions): the one builder (`_near_panel_blocks`) for `TensorPanel`
interfaces and for `CurvedPanel` ones under `admission = :planar`, every block entry stored (`_blocks_to_csc`). The
node rule is subtracted under `policy`, by default that of `default_far_field()` on the nodes
(`node_rule_policy(default_far_field(), X)`: rcut = 0 with SCTL loaded, 2^-54 × the nodes' extent for FMM3D): the far
sum this correction is meant for. `CurvedPanel` interfaces under `admission = :tensor`: the curved engine
(`gcq_curved_row`) and SCTL's GL×GL blocks, until Task 5.2, the node rule subtracted under the same `policy`.
"""
function near_corrections(q::GCQNearQuad, interface::DielectricInterface,
                          sources::AbstractVector{<:Integer} = eachindex(interface.panels);
                          policy::Union{Nothing, _NodeRulePolicy} = nothing)
    pol = policy === nothing ? node_rule_policy(default_far_field(), first(_node_coords(interface))) : policy
    _on_builder(q, interface) || return _gcq_curved_near_corrections(q, interface, sources; policy = pol)
    return _near_csc(q, interface, :dt; policy = pol, sources)
end

# dielectric_operator's parts: the builder's (matched far, BlockCorrection), or for the curved branch the same far
# operator and its policy with the curved engine's CSC
function _dt_parts(far::FarField, near::GCQNearQuad, interface::DielectricInterface)
    _on_builder(near, interface) && return _builder_dt_parts(far, near, interface)[1:2]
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
Xs) and its block = exact row − node rule under that decision. An owned target gets its owner panel's self row (the
Duffy rectangle in its fine cell, one row per panel at the parameters of its lowest owned node) and SCTL's Duffy self
row at its own element's copy of the node; every other source panel its near row with the coincident pairs skipped; a
target on a TensorPanel but on no node, the panel's row at its foot (_place_points!).
"""
function near_potential_blocks(itf::DielectricInterface, X::AbstractMatrix; q::GCQPotential)
    _on_builder(q, itf) ||
        throw(ArgumentError("near_potential_blocks: GCQPotential's potential of CurvedPanels under admission = :tensor " *
                            "is the curved engine's (gcq_curved_row; potential_operator routes it there), not the one " *
                            "builder's: pass admission = :planar for flat panels"))
    p = _near_potential(itf, X, q)
    return p.Xs, p.owners, p.tsl, p.blocks
end

# A potential build's parts [R3-3]: the targets snapped (scope), the far operator at the snapped coordinates and its
# policy (built together, _matched_pottrg_far), the blocks under that policy. Returns (F, policy, Xs, owners, tsl, blocks,
# stats), or with `contract = σ` (the one-shot wrappers) (F, policy, Xs, owners, tsl, vals, stats): the rows contracted
# with σ as the builder produces them, no block kept (_near_panel_blocks). GCQPotential's, or a wrapper's configuration
# (cf, scope, far: the planar potentials); node_rule = false for potential_tensor's exact rows, batch the wrappers'
# chunk. The snapping's floor, also the on-surface tolerance (R-mm), is the mesh's (_snap_floor): a target's coordinate,
# its owners and its rows depend on it and the mesh alone, not on the other targets [Codex P4 1(a)].
_near_potential(itf::DielectricInterface, X::AbstractMatrix, q::GCQPotential; kw...) =
    _near_potential(itf, X; cf = _near_config(q), scope = q.scope, far = q.far, kw...)

function _near_potential(itf::DielectricInterface, X::AbstractMatrix; cf::_NearConfig, scope::Symbol, far,
                         node_rule::Bool = true, batch::Int = NEAR_BATCH,
                         contract::Union{Nothing, AbstractVector{<:Real}} = nothing)
    size(X, 1) == 3 || throw(DimensionMismatch("potential: the targets must be 3 × m, got $(size(X))"))
    t0 = time()
    X0 = Matrix{Float64}(X)
    hb = _snap_floor(itf.panels)                     # (the snapping's floor, also the on-surface tolerance)
    Xs, owners = _snap_targets(itf.panels, scope, X0; hbox = hb)
    t_targets = time() - t0
    F, policy = _matched_pottrg_far(far, itf, Xs)
    tsl, out, stats = _near_panel_blocks(itf, :sl, Xs, nothing, owners; q = cf, policy, hbox = hb, node_rule, batch,
                                         t_targets, contract)
    return contract === nothing ? (; F, policy, Xs, owners, tsl, blocks = out, stats) :
                                  (; F, policy, Xs, owners, tsl, vals = out, stats)
end

# The potential operator of a build on the builder: the far operator plus the blocks as a BlockCorrection (targets ×
# the interface's nodes), applied to one density at a time, one application at a time (_serial_map). The
# BlockCorrection contracts each row alone (rowwise): a target's value is its own row's whatever other targets the map
# holds, and the one-shot wrappers' streamed rows (_near_potential's `contract`) give the same bits
function _builder_potential_operator(itf::DielectricInterface, X::AbstractMatrix; kw...)
    p = _near_potential(itf, X; kw...)
    n = num_points(itf); nt = size(p.Xs, 2)
    C = _block_correction(nt, n, p.tsl, panel_column_ranges(itf), p.blocks; rowwise = true)
    F = p.F
    return _serial_map(σ -> F * σ .+ C * σ, nt, n)
end
