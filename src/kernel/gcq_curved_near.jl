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
separations and the Dᵀ normal. Either rule may be segmented and weighted. In each
weighted coordinate the target must lie at or beyond the first break. An earlier target
or a mismatch in `x` larger than 1e-13 × P's diameter raises an `ArgumentError`.

The quadrature works throughout in Float64. Relative row accuracy is typically about 1e-12.
Dᵀ self rows can lose digits very close to the tip or edge of a Duffy triangle. For nearly
grazing targets the relative error can grow roughly as the input rounding error divided
by the gap. Accuracy is judged by the retained digits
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

# The first break itself is admissible. The polar region then spans both segments.
function _gcq_check_segments(P, uv, who, what)
    for (r, x, axis) in ((P.ru, uv[1], "u"), (P.rv, uv[2], "v"))
        b = first(r.segs)[2]
        if !iszero(r.pw) && x < b
            throw(ArgumentError("$who: $what lies on a GCQ panel at $axis = $x, within its weighted edge segment " *
                                "[0, $b). The on-surface rule requires $axis ≥ $b"))
        end
    end
end
