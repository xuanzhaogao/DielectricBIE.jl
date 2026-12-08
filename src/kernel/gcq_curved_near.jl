# Near rows of curved GCQ panels (`CurvedPanel`s with a GCQ rule in u, the edge at u = 0), one target at a time: the
# near traversal (near_walk.jl, near_leaf.jl, near_self.jl) on the panel's exact map (_CurvedGeom), in pure Julia.
#
# The curved geometry's rules (near_walk.jl's header, _CurvedGeom): the target's foot is its closest point (u*, v*) of
# the panel, w = x - y(u*, v*) formed from the panel's nearest node and the tangents (_curved_target); the target walks
# alone from its own roots; a box is a leaf once the distance of its point p̂ nearest the foot exceeds η × its longer
# physical side there (η = 1.5 by default), and the whole weighted edge segment [0, sb] (u^pw, pw ≠ 0) of a direction
# always splits (its own rule's product weights for u^pw are interpolatory, exact to degree nz - 1 only, and left up to
# 2.3e-7 of max|row| for targets within a few segment widths of the edge: lens, across the rim, 6.9e-8 from the panel).
# The leaves are the traversal's (the moment builder's clusters and intervals, a part of one segment by its Lagrange
# basis at the leaf order's Gauss points), the Jacobian at every leaf point, x - y from the tangents' path integral or,
# at least GCQ_CURVED_PLAIN × the diameter away, the plain difference of positions (curved_geometry_ops.jl, with the
# floors of the mesh's rounding there).
#
# Targets on the panel (`on`, the target's parameters (u0, v0); for example a node of P in the operator's self block)
# take the weakly singular integral in two parts (_self_rows!): around the target the Duffy region R, its fine
# u-segment [sa, sb] (physical width h) × a v-interval of physical length h centred on it, clipped to [0, 1], by the
# sinh-mapped polar rule (duffy_rule's, kernel/duffy.jl), where the density is smooth (the segment's Lagrange basis
# times u^pw, the edge singularity at least a segment away); the rest of the panel, [0, 1]² minus R, by the traversal
# with R as the target's exclusion (its boxes inside R dropped, those overlapping it split for it, whatever their
# distance). Dᵀ's n·(x - y) ~ κ|x - y|²/2 comes from the map's second derivatives in R and at the leaf points within
# GCQ_CURVED_HESS × the diameter of the target (_curved_nd_hess). A target in the weighted edge segment [0, 2^-K]
# throws: the density's u^pw is singular in R.

# P's diameter, the largest distance between its corners: the scale of the on-panel test and of the leaves' cutoffs
_gcq_curved_diam(P::CurvedPanel) = _curved_diam(P, 0.0, 1.0, 0.0, 1.0)
# the distance from P (of diameter `diam`) within which a target lies on P: GCQ_CURVED_ON × diam, or `hbox` when larger
# (the curved GCQPotential classifies its targets with the floor of its snap radius, 2^-48 × the extent of nodes and
# targets, _snap_hbox, at least the rows' own test; the one builder uses the mesh's floor alone, _snap_floor [R-mm])
_gcq_on_tol(diam::Real, hbox::Real = 0.0) = max(GCQ_CURVED_ON * diam, hbox)

# the per-panel part of a row: the panel's curved geometry (_CurvedGeom: its diameter) and one task's traversal
# workspace (its buffers and leaf-map store). The rows of one panel can share it (gcq_curved_row's `ws`, which must
# have been built for the row's panel; _gcq_curved_rows builds one per panel and task): it is not thread-safe
struct _GCQCurvedWS{G <: _CurvedGeom}
    g::G
    ws::_NearWS
end
_GCQCurvedWS(P::CurvedPanel; map_cache::Integer = NEAR_MAP_CACHE) = _GCQCurvedWS(_CurvedGeom(P), _NearWS(; map_cache))

"""
    DielectricBIE.gcq_curved_row(kind, P, x; n = nothing, on = nothing, η = 1.5, maxdepth = 120, ws = nothing)
        -> Vector{Float64}

Row r over the nodes of the `CurvedPanel` P (P's node order, (i_u, j_v) -> (i_u - 1) n_v + j_v) with
Σ_j r_j σ_j ≈ ∫_P K(x, y) σ(y) dA(y) for σ in P's interpolation space (`tensor_rule_interp`). `kind = :dt` is
K = n·(x - y) / (4π |x - y|³), with `n` the target normal; `kind = :sl` is K = 1 / (4π |x - y|). `x` is the target in
P's anchor frame (x - P.anchor, formed by the caller without cancellation).

A target off the panel: product integration by the near traversal (`_near_rows!`) on the exact map (`_CurvedGeom`),
boxes split while their distance from the target is at most η × their larger side, up to `maxdepth` halvings. A target
within 1e-13 × P's diameter of P's interior throws an `ArgumentError`.

A target on the panel: `on = (u0, v0)`, its parameters, with `x = curved_lpoint(P, u0, v0)` (for P's own node (a, b),
`(P.ru.x[a], P.rv.x[b])` and `P.lpoints[(a - 1) n_v + b]`) and, for `:dt`, `n` P's normal there, exact to rounding
(n·(x - y) comes from the map's second derivatives, which assume n·y_u = n·y_v = 0). The sinh-mapped polar rule on
the Duffy region around the target (its fine u-segment × a v-interval as long physically, clipped to [0, 1]) and the
traversal on the rest of the panel (`_self_rows!`). A target in the weighted edge segment [0, 2^-K] (`ru.pw ≠ 0`) throws an
`ArgumentError`, and so do `x` farther than 1e-13 × P's diameter from `curved_lpoint(P, u0, v0)` (which is then used
in its place), an `n` with |n·y_u| or |n·y_v| above 1e-14 × |n| |y_u| or |n| |y_v| at `on`, and a v-rule other than
one unweighted segment. `ws` (`_GCQCurvedWS(P)`) a workspace reused by rows of the panel it was built for (an
`ArgumentError` for another); without it each call has its own.
"""
function gcq_curved_row(kind::Symbol, P::CurvedPanel, x::NTuple{3, Float64}; n = nothing, on = nothing,
                        η::Real = GCQ_CURVED_ETA, maxdepth::Int = 120, ws::Union{Nothing, _GCQCurvedWS} = nothing)
    kind === :dt || kind === :sl || throw(ArgumentError("gcq_curved_row: kind must be :dt or :sl, got :$kind"))
    kind === :dt && n === nothing && throw(ArgumentError("gcq_curved_row: kind = :dt needs the target normal `n`"))
    ws === nothing || ws.g.P === P || throw(ArgumentError("gcq_curved_row: `ws` was built for another panel"))
    pws = ws === nothing ? _GCQCurvedWS(P; map_cache = 0) : ws
    g = Float64(η) == pws.g.η ? pws.g : _CurvedGeom(P, pws.g.diam, Float64(η))
    nrm = kind === :dt ? reshape(collect(Float64, NTuple{3, Float64}(n)), 3, 1) : nothing
    on === nothing || return _gcq_curved_row_on(Val(kind), nrm, P, g, x, NTuple{2, Float64}(on), maxdepth, pws.ws)
    us, vs, dist, w = _curved_target(P, x)
    dist <= _gcq_on_tol(g.diam) && 0 < us < 1 && 0 < vs < 1 &&
        throw(ArgumentError("gcq_curved_row: the target lies on the panel; pass its parameters as `on`"))
    T = _NearTargets([us], [vs], reshape(collect(w), 3, 1), nrm)
    R = zeros(size(P.ru.P, 2), 1, size(P.rv.P, 2))
    _near_rows!(R, g, P.ru, P.rv, T, pws.ws, Val(kind); max_depth = maxdepth)
    return vec(permutedims(R[:, 1, :]))
end

# The conditions of a target on the panel, checked by the on-panel rows and, before their threaded rows, by GCQNearQuad
# and GCQPotential (`who`, the caller named in the ArgumentError). The panel's rule in v must have one segment and no
# weight (the Duffy region's v-basis; its GCQ rule is in u)
_gcq_check_vrule(P::CurvedPanel, who::AbstractString) =
    length(P.rv.segs) == 1 && P.rv.pw == 0 ||
    throw(ArgumentError("$who: a CurvedPanel's GCQ rule must be in u, its rule in v of one unweighted segment (GCQ " *
                        "rules in v are not supported)"))
# and the target's parameter u0 must lie past the weighted edge segment [0, 2^-K] (ru.pw ≠ 0), where the density's u^pw
# is singular in the Duffy region: the target's fine u-segment k, taken from u0, never from x (a target at u0 = 0 is in
# the edge segment); `what` names the target
function _gcq_check_edge_segment(ru::TensorRule1D, u0, who::AbstractString, what::AbstractString)
    k = clamp(searchsortedlast(ru.segs, (u0, Inf)), 1, length(ru.segs))
    ru.segs[k][1] == 0 && ru.pw != 0 &&
        throw(ArgumentError("$who: $what lies on a GCQ panel at u = $u0, within its weighted edge segment " *
                            "[0, 2^-K] = [0, $(ru.segs[k][2])], where the density's factor u^pw is singular: no " *
                            "on-surface rule there"))
    return k
end

function _gcq_curved_row_on(K::Val, nrm, P::CurvedPanel, g::_CurvedGeom, x, c, maxdepth, ws::_NearWS)
    u0, v0 = c
    (0 <= u0 <= 1 && 0 <= v0 <= 1) || throw(ArgumentError("gcq_curved_row: `on` must lie in [0, 1]², got $c"))
    _gcq_check_vrule(P, "gcq_curved_row")
    _gcq_check_edge_segment(P.ru, u0, "gcq_curved_row", "the target")
    _norm3(x .- curved_lpoint(P, u0, v0)) <= _gcq_on_tol(g.diam) ||
        throw(ArgumentError("gcq_curved_row: x is not the point of the panel at `on`"))
    # the target at the point of the panel at `on` (w = 0), in its fine cell: its self row (the Duffy region and the
    # traversal of the rest); the normal is checked there (_near_rows!)
    T = _NearTargets([u0], [v0], zeros(3, 1), nrm, [_self_cell(P, u0, v0)], [_NO_EXCL])
    R = zeros(size(P.ru.P, 2), 1, size(P.rv.P, 2))
    _self_rows!(R, g, P.ru, P.rv, T, ws; kern = K, max_depth = maxdepth)
    return vec(permutedims(R[:, 1, :]))
end
