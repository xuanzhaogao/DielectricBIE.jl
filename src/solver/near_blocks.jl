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
# - geometry and selection: an affine geometry per panel (TensorPanels; polyhedron panels; other flat panels with
#   `assume_flat`), the near rule of the admission (gcq_near's: the tensor rule of a TensorPanel, _CurvedNearSel of a
#   CurvedPanel, formed once) and its enclosure, a KD search of the targets in it, each candidate decided by the rule;
# - the analytic zero Dᵀ rows [R3-3]: a TensorPanel's targets on its plane (by the `plane` id of the target's panel)
#   are no rows at all, as the box builder never had them (their node-rule terms are exactly zero: the coordinate
#   across the plane is the same for every node of it); a flat CurvedPanel's targets in its plane with a parallel
#   normal (to the rounding of absolute positions as well as of the panel's size: a node of a panel 3e-4 across at an
#   O(1) position with non-dyadic coordinates lies ~3e-17 off its own plane) are rows whose exact value is 0, so that
#   their correction cancels the far sum's node-rule term (~1e-17 / r³ for a pair r apart; study 80). Any other near
#   target gets a product row;
# - placement: a target on a panel node (its owner) as a node, its own panel's at its parameters (a self row for the
#   single layer), another panel's through the side they share (_near_target), any other point by its foot
#   (_near_point);
# - rows: guarded reuse (_reuse_plan) and the traversal's rows (_near_pair_rows!), written into the blocks batch by
#   batch, then the shared rows copied from their representatives' blocks;
# - assembly: the zero rows, then the node rule subtracted under the policy (_sub_node_rule!, the decision of the far
#   sum the blocks are added to). GL×GL source panels with gl = :sctl: SCTL's blocks (_sctl_gl_blocks).

"""
    _Owner(panel, node, u, v, local_x)

A panel node that a target lies on: the panel, the node's index in it, the node's parameters and its coordinates in
the panel's anchor frame (the exact local coordinates the placement and SCTL's self rows start from; NaN parameters
for a panel without tensor rules, whose local_x is the stored node, _owner_of). In a square build node t is target t,
its own owner; _snap_targets gives potential targets theirs. The target's common far coordinate, which the far sum and
the node rule see, is kept apart (a column of the targets): the owners of one target may hold different local copies
of it. A snapping with an element-local lookup (`node` of _snap_targets: SCTLPotential's SCTL element nodes, absolute)
puts that copy in local_x instead, for its own caller only; the builder takes _owner_of's.
"""
struct _Owner
    panel::Int
    node::Int
    u::Float64
    v::Float64
    local_x::NTuple{3, Float64}
end

_owner_of(P::TensorPanel, k::Int, i::Int, nv::Int) =
    (u = P.ru.x[(i - 1) ÷ nv + 1]; v = P.rv.x[(i - 1) % nv + 1]; _Owner(k, i, u, v, NTuple{3, Float64}(tensor_lpoint(P, u, v))))
_owner_of(P::CurvedPanel, k::Int, i::Int, nv::Int) =
    _Owner(k, i, P.ru.x[(i - 1) ÷ nv + 1], P.rv.x[(i - 1) % nv + 1], P.lpoints[i])
_owner_of(P, k::Int, i::Int, nv::Int) = _Owner(k, i, NaN, NaN, NTuple{3, Float64}(P.points[i]))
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

A node may be snapped to when its panel is eligible: `scope` :all every panel, :gl the GL×GL ones (`is_gl_panel`;
the legacy potential_tensor), :none none (the planar probes, evaluated where they are); `eligible` (panel ids, any
order, repeats ignored) restricts that further (SCTLPotential: its own SCTL elements, never a proxy, whose nodes are
not the panel's). A target equal to an eligible node's stored coordinate (`points[j]`) is kept; otherwise it moves
onto the nearest eligible node within that node's snap radius, max(1e-13 × its panel's size (_gl_diam), `hbox`),
`hbox` = 2^-48 × the extent of all panels' nodes and the targets (_snap_floor; FMM3D's skip band is ~2^-51 × its box)
unless the caller passes it; two equally near nodes go to the lower (panel, node). Xs[:, t] is the common far
coordinate: the node's stored coordinate, or the target's own if it lies within no radius.

`owners[t]`: every eligible (panel, node) whose stored coordinate equals Xs[:, t] exactly, ordered by (panel, node):
the pairs the far sum skips. A node shared by panels has an owner on each; nodes of one panel that round to one
coordinate are all owners, and that panel's row is integrated once, at the parameters of the lowest node index
(_placing_owner), every coincident node term skipped; a target on no node owns none. Each owner is _owner_of's record
(parameters, coordinates in the panel's anchor frame), with local_x = `node(k, j)` when `node` is given: an
element-local copy of the node, which may differ from the stored one by rounding (SCTLPotential: SCTL's element
nodes), passed to a monolithic evaluator by _owner_local_coords. A target's result depends only on its coordinate, the
eligible nodes and `hbox`: not on the order of `eligible` or of the targets, nor on the threads.
"""
function _snap_targets(panels, scope::Symbol, X::AbstractMatrix; eligible = nothing, node = nothing,
                       hbox::Union{Nothing, Real} = nothing)
    scope in (:all, :gl, :none) || throw(ArgumentError("_snap_targets: scope must be :all, :gl or :none, got :$scope"))
    size(X, 1) == 3 || throw(DimensionMismatch("_snap_targets: the targets must be 3 × m, got $(size(X))"))
    np = length(panels)
    ks = scope === :all ? collect(1:np) : scope === :gl ? findall(is_gl_panel, panels) : Int[]
    if eligible !== nothing
        el = Int[k for k in eligible]
        all(k -> 1 <= k <= np, el) || throw(ArgumentError("_snap_targets: eligible must hold panel ids in 1:$np"))
        ks = sort!(intersect(ks, el))
    end
    Xs = Matrix{Float64}(X); m = size(Xs, 2)
    owners = [_Owner[] for _ in 1:m]
    (isempty(ks) || m == 0) && return Xs, owners
    hb = hbox === nothing ? _snap_floor(panels, Xs) : Float64(hbox)
    # the eligible nodes in (panel, node) order, each with its panel's snap radius
    nn = sum(k -> length(panels[k].points), ks)
    Y = Matrix{Float64}(undef, 3, nn); id = Vector{NTuple{2, Int}}(undef, nn); h = Vector{Float64}(undef, nn)
    i = 0
    for k in ks
        i = _snap_nodes!(Y, id, h, i, panels[k], k, hb)
    end
    tree = KDTree(Y)
    # the KD search reaches twice the largest radius, so that its rounding never decides: each candidate's own test does
    reach = 2 * maximum(h)
    _tforeach(cld(m, 256)) do c
        for t in 256 * (c - 1) + 1:min(256 * c, m)
            _snap_one!(Xs, owners, t, tree, Y, id, h, reach, panels, node)
        end
    end
    return Xs, owners
end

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

# target t of _snap_targets: kept on an eligible node it equals (the first in (panel, node) order), else moved onto the
# nearest candidate within its own radius (strictly nearer replaces: a tie stays with the lower (panel, node)); then
# every candidate at that coordinate an owner (all are candidates: their distance is the chosen one's, within reach)
function _snap_one!(Xs::Matrix{Float64}, owners::Vector{Vector{_Owner}}, t::Int, tree, Y::Matrix{Float64},
                    id::Vector{NTuple{2, Int}}, h::Vector{Float64}, reach::Float64, panels, node)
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

function _snap_owner(P, k::Int, j::Int, node)
    o = _owner_of(P, k, j, _nv(P))
    node === nothing && return o
    y = node(k, j)
    return _Owner(k, j, o.u, o.v, (Float64(y[1]), Float64(y[2]), Float64(y[3])))
end

# the snap radius's floor: 2^-48 × the largest coordinate extent of all panels' nodes and the targets X (3 × m). FMM3D
# skips the pairs closer than ~2^-51 × its box: the floor covers that band on panels smaller than ~4e-3 × box, where
# 1e-13 × the panel's size would not
function _snap_floor(panels, X::AbstractMatrix)
    size(X, 2) == 0 && return 0.0
    lo = vec(minimum(X; dims = 2)); hi = vec(maximum(X; dims = 2))
    for P in panels, y in P.points
        lo .= min.(lo, y); hi .= max.(hi, y)
    end
    return 2.0^-48 * maximum(hi .- lo)
end

# the targets of an evaluator that matches a target to its element's node by equality (SCTLPotential's monolithic
# one): an owned target at its first owner's local_x (from a snapping with `node`: that element's copy of the node; the
# first, the lowest (panel, node), stands for all, as one coordinate per target is all such an evaluator takes), the
# others at Xs
function _owner_local_coords(Xs::AbstractMatrix, owners::AbstractVector{Vector{_Owner}})
    Xe = Matrix{Float64}(Xs)
    for (t, ow) in enumerate(owners)
        isempty(ow) && continue
        Xe[1, t], Xe[2, t], Xe[3, t] = ow[1].local_x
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

# ---- geometry and selection ----

# the builder's geometry of a source panel: affine, or an ArgumentError (a curved panel: the curved engine's until
# Task 5.x). A flat CurvedPanel's normals must agree.
_builder_geom(P::TensorPanel, c::_NearConfig) = _near_geom(P)
function _builder_geom(P::CurvedPanel, c::_NearConfig)
    P.lmap isa _BilinearMap || c.assume_flat ||
        throw(ArgumentError("near builder: a CurvedPanel with a callable map is affine only with assume_flat = true " *
                            "(its rows are the curved engine's otherwise)"))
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
# needs neither k, its selector (gcq_near decides), the normals (its zero rows are no rows) nor its geometry.)
function _panel_list(ps, P::TensorPanel, _, _, (c, R), tree, X::Matrix{Float64}, _, owners, kernel::Symbol,
                     cf::_NearConfig, _)
    cand = sort!(inrange(tree, collect(c), R))
    ts = Int[]
    for t in cand
        ow = owners[t]
        if kernel === :dt                              # a target on P's plane: no row (the box builder's)
            o = ow[1]
            Pt = ps[o.panel]
            Pt isa TensorPanel && Pt.plane == P.plane && continue
        end
        _gcq_isnear(P, _target_local(ps, P, X, ow, t); quad_tol = cf.quad_tol, η_gcq = cf.η, gcq_far = cf.gcq_far) &&
            push!(ts, t)
    end
    return ts, falses(length(ts))
end
function _panel_list(ps, P::CurvedPanel, k::Int, sel::_CurvedNearSel, (c, R), tree, X::Matrix{Float64}, Nrm, owners,
                     kernel::Symbol, cf::_NearConfig, g::_AffineGeom)
    cand = sort!(inrange(tree, collect(c), R))
    ts = filter(t -> @inbounds(_isnear(sel, (X[1, t], X[2, t], X[3, t]))), cand)
    zero = falses(length(ts))
    kernel === :dt || return ts, zero
    # the offset from the panel's own origin y(0, 0) = anchor + o (o = 0 for a polyhedron panel, whose anchor is its
    # corner: the planar lists' test bit for bit; a callable map need not pass through its anchor)
    nP = P.normals[1]; a0 = P.anchor .+ g.o; tol = 1e-13 * (g.diam + _norm3(a0))
    @inbounds for (r, t) in enumerate(ts)
        x1, x2, x3 = X[1, t], X[2, t], X[3, t]
        m1, m2, m3 = Nrm[1, t], Nrm[2, t], Nrm[3, t]
        off = nP[1] * (x1 - a0[1]) + nP[2] * (x2 - a0[2]) + nP[3] * (x3 - a0[3])
        c2 = (nP[2] * m3 - nP[3] * m2)^2 + (nP[3] * m1 - nP[1] * m3)^2 + (nP[1] * m2 - nP[2] * m1)^2
        zero[r] = abs(off) <= tol && c2 <= 1e-24
    end
    return ts, zero
end

"""
    _panel_targets(ps, gs, k, ts, X, Nrm, owners, kernel) -> _NearTargets

The targets ts (columns of X, their owners) of source panel k placed on it (gs: the panels' affine geometries): a
target that P owns at its node's parameters (w = 0), in its owned cell for the single layer (_self_cell: an
ArgumentError in the weighted edge segment of a polyhedron panel's GCQ rule); one on another panel's node through the
side they share (_near_target); any other point by its foot (_near_point). The normals Nrm[:, ts] for Dᵀ. The targets
go by runs of one owner panel through _place!, a function barrier: the panels of a polyhedron mesh differ in their
closures' types, so a vector of them is abstract, and placing each target through it dispatched dynamically.
"""
function _panel_targets(ps, gs, k::Int, ts::Vector{Int}, X::Matrix{Float64}, Nrm, owners, kernel::Symbol)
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
            _place_points!(ur, vr, W, a:b, P, g, X, ts)
        else
            _place!(ur, vr, W, cell, a:b, P, g, ps[ka], gs[ka]::_AffineGeom, ka == k, kernel === :sl, ts, owners, k)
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
# (P === Pt): a target of P's own node at its parameters, in its cell for the single layer
function _place!(ur::Vector{Float64}, vr::Vector{Float64}, W::Matrix{Float64}, cell::Vector{NTuple{2, Int}},
                 rr::UnitRange{Int}, P, g::_AffineGeom, Pt, gt::_AffineGeom, own::Bool, sl::Bool, ts::Vector{Int},
                 owners, k::Int)
    at = Pt.anchor .- P.anchor
    @inbounds for r in rr
        o = _placing_owner(owners[ts[r]], k)
        if own
            sl || throw(ArgumentError("near builder: target $(ts[r]), a node of panel $k, off its own plane in a Dᵀ " *
                                      "build (its row would be on the panel)"))
            ur[r], vr[r] = o.u, o.v
            sl && (cell[r] = _self_cell(P, o.u, o.v))
        else
            ur[r], vr[r], w = _near_target(P, g, Pt, gt, at, o.u, o.v, at .+ o.local_x)
            W[1, r], W[2, r], W[3, r] = w
        end
    end
    return nothing
end

# targets rr without owners placed on P by their feet
function _place_points!(ur, vr, W, rr::UnitRange{Int}, P, g::_AffineGeom, X::Matrix{Float64}, ts::Vector{Int})
    @inbounds for r in rr
        t = ts[r]
        ur[r], vr[r], w = _near_point(P, g, (X[1, t] - P.anchor[1], X[2, t] - P.anchor[2], X[3, t] - P.anchor[3]))
        W[1, r], W[2, r], W[3, r] = w
    end
    return nothing
end

# B[rows[ix[b]], (i_u - 1) n_v + j_v] = R[i_u, b, j_v]: a batch's rows (R as _near_rows! writes them) into the block
function _put_rows!(B::AbstractMatrix{Float64}, rows::Vector{Int}, ix::Vector{Int}, R::AbstractArray{Float64, 3})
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
    _near_panel_blocks(itf, kernel, X, Nrm, owners; sources = eachindex(itf.panels), q, policy) -> (tsl, blocks, stats)

The one near builder [R3-7]: for every panel k of `sources` (indices; repeats and order ignored) its near targets
tsl[k] (sorted columns of X) and its block (tsl[k] × the panel's nodes) = exact row - node rule under `policy` (the
decision of the far sum the blocks pair with, `node_rule_policy`); the panels not in `sources` empty. `kernel` :dt
(Dᵀ at targets with the normals Nrm, on panel nodes: every target needs an owner) or :sl (the single layer, Nrm
`nothing`); `owners[t]` the panel nodes target t lies on (_node_owners for a square build: the nodes). `q` a
`GCQNearQuad` or `PlanarProductNearQuad` (or its _NearConfig). See the file's header for the stages. `stats`: targets,
near rows (all of tsl), analytic zero rows, delegated rows (SCTL's), eligible rows (the rest), rows computed, shared
exactly or by the gated tier, uncertified gated shares, keys, entries, and the stages' times (lists, keys, rows, sctl,
assembly; `t_targets`, the caller's time to gather the targets and owners, counts in the lists). The blocks are the
same on any number of threads.
"""
function _near_panel_blocks(itf::DielectricInterface, kernel::Symbol, X::AbstractMatrix, Nrm,
                            owners::AbstractVector{Vector{_Owner}}; sources::AbstractVector{<:Integer} = eachindex(itf.panels),
                            q, policy::_NodeRulePolicy, t_targets::Float64 = 0.0)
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
    tstart = time()
    # the GL×GL source panels by SCTL first, so that a missing SCTL fails before any product row
    cf.gl in (:sctl, :product) || throw(ArgumentError("near builder: gl must be :sctl or :product, got :$(cf.gl)"))
    glp = cf.gl === :sctl ? filter(k -> is_gl_panel(ps[k]), srcs) : Int[]
    tsl, blocks = _sctl_gl_blocks(itf, glp, kernel, X, Nrm, owners; tol = cf.quad_tol, policy)
    t_sctl = time() - tstart
    prod = setdiff(srcs, glp)
    stats0 = (delegated = sum(k -> length(tsl[k]), glp; init = 0),)
    # geometry: every panel (an owner's geometry places its node on the others), on the threads
    t1 = time()
    gs = Vector{_AffineGeom}(undef, np)
    _tforeach(np) do k
        gs[k] = _builder_geom(ps[k], cf)
    end
    sels = Vector{Any}(undef, np); encl = Vector{Tuple{NTuple{3, Float64}, Float64}}(undef, np)
    _tforeach(prod) do k
        sels[k], encl[k] = _builder_sel(ps[k], cf)
    end
    # the lists and the placed targets of each product panel, the largest enclosure first
    tree = KDTree(X)
    zero = Vector{BitVector}(undef, np)
    TT = kernel === :dt ? _NearTargets{Matrix{Float64}} : _NearTargets{Nothing}
    Ts = Vector{TT}(undef, length(prod))
    _tforeach(sortperm([encl[k][2] for k in prod]; rev = true)) do i
        k = prod[i]
        ts, z = _panel_list(ps, ps[k], k, sels[k], encl[k], tree, X, Nrm, owners, kernel, cf, gs[k])
        tsl[k] = ts; zero[k] = z
        Ts[i] = _panel_targets(ps, gs, k, ts[.!z], X, Nrm, owners, kernel)
    end
    t_lists = time() - t1 + t_targets                           # (with the caller's gathering of the targets)
    # the reuse plan
    t2 = time()
    psub = ps[prod]; gsub = gs[prod]
    plan = isempty(prod) ? nothing :
           _reuse_plan(psub, gsub, Ts, kernel; reuse = cf.reuse, η_leaf = cf.η_leaf, max_depth = cf.max_depth)
    t_keys = time() - t2
    # the blocks: allocated here, then filled on the threads (hundreds of large allocations from all threads at once set
    # off one stop-the-world collection after another)
    t3 = time()
    for k in prod
        blocks[k] = Matrix{Float64}(undef, length(tsl[k]), num_points(ps[k]))
    end
    rpos = [findall(.!zero[k]) for k in prod]                   # the block row of each pair
    # BLAS at one thread while the rows run on Julia's tasks: several tasks calling a threaded BLAS at once oversubscribe
    # the cores, and the leaf maps' products (mul!) are then the same whatever BLAS thread count the caller set
    if plan !== nothing
        _blas_single() do
            _near_pair_rows!(psub, gsub, Ts, plan, kernel; η_leaf = cf.η_leaf, max_depth = cf.max_depth) do i, ix, R
                _put_rows!(blocks[prod[i]], rpos[i], ix, R)
            end
        end
        # the shared rows from their representatives' blocks, once every computed row is in place
        _tforeach(length(prod)) do i
            _copy_shared!(blocks, prod, rpos, plan.src[i], i)
        end
    end
    t_rows = time() - t3
    # assembly: the analytic zero rows, then the node rule subtracted under the policy
    t4 = time()
    _tforeach(sortperm([length(blocks[k]) for k in prod]; rev = true)) do i
        k = prod[i]
        _assemble_block!(blocks[k], zero[k], ps[k], tsl[k], X, Nrm, kernel, policy)
    end
    t_asm = time() - t4
    nzero = sum(k -> count(zero[k]), prod; init = 0)
    nrows = sum(length, tsl)
    pc = plan === nothing ? (eligible = 0, computed = 0, exact = 0, gated = 0, uncertified = 0, keys = 0) :
         (eligible = plan.eligible, computed = plan.computed, exact = plan.exact, gated = plan.gated,
          uncertified = plan.uncertified, keys = plan.keys)
    stats = (targets = m, near_rows = nrows, analytic_zero = nzero, delegated = stats0.delegated,
             eligible = pc.eligible, computed = pc.computed, exact = pc.exact, gated = pc.gated,
             uncertified = pc.uncertified, keys = pc.keys, entries = sum(length, blocks; init = 0),
             t_lists = t_lists, t_keys = t_keys, t_rows = t_rows, t_sctl = t_sctl, t_assembly = t_asm,
             t_total = time() - tstart + t_targets)
    # (the planar quadrature's log keys, which the study harness reads: near_rows, in_plane, distinct, ...)
    cf.verbose && @info "near builder" kernel near_rows = nrows in_plane = nzero distinct = pc.computed exact = pc.exact gated = pc.gated uncertified = pc.uncertified keys = pc.keys entries = stats.entries delegated = stats.delegated t_lists t_keys t_rows t_sctl t_assembly = t_asm t_total = stats.t_total
    return tsl, blocks, stats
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

# panel P's block: its analytic zero rows 0, then minus the node rule (behind this barrier P is concrete)
function _assemble_block!(B::Matrix{Float64}, zero::BitVector, P, ts::Vector{Int}, X::Matrix{Float64}, Nrm,
                          kernel::Symbol, policy::_NodeRulePolicy)
    @inbounds for r in axes(B, 1)
        zero[r] || continue
        for c in axes(B, 2)
            B[r, c] = 0.0
        end
    end
    return _sub_node_rule!(B, P.points, P.weights, ts, X, Nrm, kernel, policy)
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
