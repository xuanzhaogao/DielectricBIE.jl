# The largest distance between the panel's corners sets the scale of the on-panel test.
_gcq_curved_diam(P::CurvedPanel) = _curved_diam(P, 0.0, 1.0, 0.0, 1.0)
# On-panel classification also allows for the curved potential's snapping floor.
_gcq_on_tol(diam::Real, hbox::Real = 0.0) = max(GCQ_CURVED_ON * diam, hbox)

"""
    DielectricBIE.gcq_curved_row(kind, P, x; n = nothing, on = nothing, η = nothing, maxdepth = nothing, ws = nothing)
        -> Vector{Float64}

Row r over the nodes of the `CurvedPanel` P (P's node order, (i_u, j_v) -> (i_u - 1) n_v + j_v) with
Σ_j r_j σ_j ≈ ∫_P K(x, y) σ(y) dA(y) for σ in P's interpolation space (`tensor_rule_interp`). `kind = :dt` is
K = n·(x - y) / (4π |x - y|³), with `n` the target normal; `kind = :sl` is K = 1 / (4π |x - y|). `x` is the target in
P's anchor frame (x - P.anchor, formed by the caller without cancellation).

For an off-panel target, a shared box tree integrates the kernel using the supplied target
position, a polynomial copy of the chart for box geometry, and cached density moments.
A box is accepted when the distance to its centre is at least `η` times its radius, or at the
depth or parameter resolution limit. Reuse a `_CurvedNearWS(P)` to share the box cache across
calls. The workspace supplies the defaults for `η` and `maxdepth`.

For a target on the panel, supply its parameters `on = (u0, v0)` and
`x = curved_lpoint(P, u0, v0)`. The row uses a polar rule around the target and
the box tree over the remaining rectangles. The chart copy supplies the same-panel
separations and the Dᵀ normal. A target in the weighted edge segment, a v-rule other
than one unweighted segment, or a target farther than 1e-13 × P's diameter
from the given on-panel point raises an `ArgumentError`.

The quadrature works throughout in Float64. Relative row accuracy is about 1e-12,
including for self rows. For nearly grazing targets, the relative error can grow roughly
as the input rounding error divided by the gap. Accuracy is judged by the retained digits
in the solved densities, polarizabilities, capacitances and potentials on the standard fixtures.
"""
function gcq_curved_row(kind::Symbol, P::CurvedPanel, x::NTuple{3, Float64}; n = nothing, on = nothing,
                        η::Union{Nothing, Real} = nothing, maxdepth::Union{Nothing, Int} = nothing,
                        ws::Union{Nothing, _CurvedNearWS} = nothing)
    kind === :dt || kind === :sl || throw(ArgumentError("gcq_curved_row: kind must be :dt or :sl, got :$kind"))
    kind === :dt && n === nothing && throw(ArgumentError("gcq_curved_row: kind = :dt needs the target normal `n`"))
    ws !== nothing && ws.P !== P && throw(ArgumentError("gcq_curved_row: `ws` was built for another panel"))
    pws = ws === nothing ? _CurvedNearWS(P) : ws
    normal = kind === :dt ? [NTuple{3, Float64}(n)] : nothing
    uv = on === nothing ? (NaN, NaN) : NTuple{2, Float64}(on)
    on !== nothing && all(isnan, uv) &&
        throw(ArgumentError("gcq_curved_row: `on` must lie in [0, 1]², got $uv"))
    return vec(_curved_panel_rows(pws, kind, [x], normal, [uv];
                                  η = something(η, pws.η), maxdepth = something(maxdepth, pws.maxdepth)))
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
