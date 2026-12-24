# The bilinear quadrilaterals of the polyhedron mesher and the panel maps cut from them. A polyhedron panel carries its
# map as data (`_BilinearMap`), not as an anonymous closure, so the near-field traversal can read its affine
# coefficients and which of its sides lie on which geometry curve.

# bilinear quadrilateral c, c + A, c + A + B + C, c + B (A, B, C as tuples), in plain coordinates
struct BilinearQuad
    c::NTuple{3, Float64}
    A::NTuple{3, Float64}
    B::NTuple{3, Float64}
    C::NTuple{3, Float64}
end
(q::BilinearQuad)(U, V) = q.c .+ U .* q.A .+ V .* q.B .+ (U * V) .* q.C
# Q(U, V) - Q(Ua, Va) from the parameter differences
_bilinear_offset(q::BilinearQuad, Ua, Va, dU, dV) = dU .* (q.A .+ (Va + dV) .* q.C) .+ dV .* (q.B .+ Ua .* q.C)

# The `lmap` of a polyhedron panel: the offset from the anchor Q(U0, V0) of the point (u, v) of a sub-rectangle of
# the quadrilateral, with parameter differences dU u, dV v (u along U), or dV u, dU v when `swap` (edge panels at V = 0
# have their GCQ direction u along V). `side_curves` are the geometry's curve ids of the panel's sides u = 0, v = 0,
# u = 1, v = 1 (0 for a side inside a patch), in the panel's own (u, v); `geom_id` is the `objectid` of the
# `CurvedGeometry`. Two sides with equal nonzero ids of equal geom_id lie on one curve: candidates for shared sides only.
struct _BilinearMap
    q::BilinearQuad
    U0::Float64
    V0::Float64
    dU::Float64
    dV::Float64
    swap::Bool
    side_curves::NTuple{4, Int}
    geom_id::UInt
end

(m::_BilinearMap)(u, v) =
    m.swap ? _bilinear_offset(m.q, m.U0, m.V0, v * m.dU, u * m.dV) : _bilinear_offset(m.q, m.U0, m.V0, u * m.dU, v * m.dV)

# (o, a, b, c) with lmap(u, v) = o + u a + v b + u v c, o = 0 (the frame is the anchor's). Expanding _bilinear_offset:
# dU' (A + (V0 + dV') C) + dV' (B + U0 C) with (dU', dV') = (u dU, v dV), or (v dU, u dV) when swapped.
function _affine_coeffs(m::_BilinearMap)
    q = m.q
    aU = m.dU .* (q.A .+ m.V0 .* q.C)           # d lmap / d(parameter difference along U), times dU
    bV = m.dV .* (q.B .+ m.U0 .* q.C)
    c = (m.dU * m.dV) .* q.C
    return m.swap ? ((0.0, 0.0, 0.0), bV, aU, c) : ((0.0, 0.0, 0.0), aU, bV, c)
end
