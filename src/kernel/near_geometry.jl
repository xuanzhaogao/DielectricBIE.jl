# Panel geometry of the near traversal (an affine or curved point map in the anchor frame) and the targets it walks for
# (a node of a panel as a target of another). Included after product_near.jl and before near_walk.jl, whose
# `_NearTargets` batches the targets built here and whose walk reads the geometry.

# ---- Panel geometry of the near traversal ----
# A panel's point map in its anchor frame, read by the traversal through `_step`, `_jac` and `_admit`.

# y(u, v) = o + u a + v b + u v c, (u, v) in [0, 1]^2; `diam` bounds the panel's diameter. A TensorPanel has c = 0 and
# o = its local origin; a bilinear polyhedron panel has o = 0 (the anchor) and the c of its quadrilateral.
struct _AffineGeom
    o::NTuple{3, Float64}
    a::NTuple{3, Float64}
    b::NTuple{3, Float64}
    c::NTuple{3, Float64}
    diam::Float64
end

# any other CurvedPanel: its methods (point map, frame, admissibility by sampling) come with the curved rows, Task 5.1
struct _CurvedGeom{P <: CurvedPanel}
    P::P
    diam::Float64
end

# y(u + du, v + dv) - y(u, v), formed from the differences so that a small step near the edge keeps its relative precision
_step(g::_AffineGeom, u, v, du, dv) = du .* g.a .+ dv .* g.b .+ (u * dv + v * du + du * dv) .* g.c

# |y_u × y_v| at (u, v)
function _jac(g::_AffineGeom, u, v)
    yu = g.a .+ v .* g.c
    yv = g.b .+ u .* g.c
    return hypot(yu[2] * yv[3] - yu[3] * yv[2], yu[3] * yv[1] - yu[1] * yv[3], yu[1] * yv[2] - yu[2] * yv[1])
end

# y(u, v) in the anchor frame
_point(g::_AffineGeom, u, v) = g.o .+ u .* g.a .+ v .* g.b .+ (u * v) .* g.c

_corner_diam(f) = maximum(norm(f(u1, v1) .- f(u2, v2)) for (u1, v1) in ((0, 0), (1, 0), (0, 1), (1, 1)),
                                                          (u2, v2) in ((0, 0), (1, 0), (0, 1), (1, 1)))

_near_geom(p::TensorPanel) = _AffineGeom(NTuple{3, Float64}(p.o), NTuple{3, Float64}(p.Lu .* p.eu), NTuple{3, Float64}(p.Lv .* p.ev),
                                         (0.0, 0.0, 0.0), hypot(p.Lu, p.Lv))

function _near_geom(P::CurvedPanel{<:_BilinearMap})
    o, a, b, c = _affine_coeffs(P.lmap)
    return _AffineGeom(o, a, b, c, _corner_diam(P.lmap))
end

# the diameter is that of the panel's four corners (a lower bound of the panel's, refined with the curved rows)
_near_geom(P::CurvedPanel) = _CurvedGeom(P, _corner_diam(P.lmap))

# ---- Targets of the near traversal ----
# A node of panel Pt as a target of P: x = y_P(ur, vr) + w. A node near a GCQ side of its own panel (u = 0 or v = 0,
# where the rule's nodes crowd the edge) that lies on a side of P is placed through that side: its foot on Pt's side,
# moved to P's side line (λ, by projection), and w its own step from the foot by Pt's map, so that its distance from the
# shared edge is exact however small (the planar `_flat_target` construction). The two panels' versions of the side
# differ by a residual r (rounding, or more if the sides only look alike); it is dropped (w = the step) only where the
# geometry supplies one exact line [R5-3]: TensorPanel sides axis-aligned along the same axis, with the same two fixed
# coordinates (==) and overlapping running intervals (a coarse side and a fine piece of it alike; equal endpoints are
# the shortcut for one segment). Polyhedron panels keep it (w = step + r): their sides come from two faces' maps. A
# geometry-scoped side id only locates the candidate side: (geom_id, curve id) for polyhedron panels, the sides of a
# TensorPanel within the old line tolerance otherwise. Everything is formed in the panels' affine representations
# (_AffineGeom), never from `lmap` (which _affine_coeffs reproduces to ~4 eps only), so an own node lies exactly on y.

# side j of an affine panel as the line q0 + λ d, λ ∈ [0, 1] (j = 1..4: u = 0, v = 0, u = 1, v = 1, the order of
# side_curves), and the parameters of its point λ
_affine_side_line(g::_AffineGeom, j::Int) =
    j == 1 ? (g.o, g.b) : j == 2 ? (g.o, g.a) : j == 3 ? (g.o .+ g.a, g.b .+ g.c) : (g.o .+ g.b, g.a .+ g.c)
_affine_side_uv(j::Int, λ::Float64) = j == 1 ? (0.0, λ) : j == 2 ? (λ, 0.0) : j == 3 ? (1.0, λ) : (λ, 1.0)

# a TensorPanel's side j as its two corners (absolute)
_tensor_side(p::TensorPanel, j::Int) =
    j == 1 ? (p.corners[1], p.corners[4]) : j == 2 ? (p.corners[1], p.corners[2]) :
    j == 3 ? (p.corners[2], p.corners[3]) : (p.corners[4], p.corners[3])

# whether two TensorPanel sides (pairs of absolute corners) lie on one exact line: equal endpoints, or axis-aligned
# along the same axis with the same two fixed coordinates and overlapping running intervals
function _tensor_common_line(s1, s2)
    (s1 == s2 || s1 == (s2[2], s2[1])) && return true
    ax(s) = (d = findall(i -> s[1][i] != s[2][i], 1:3); length(d) == 1 ? d[1] : 0)
    a = ax(s1)
    (a != 0 && ax(s2) == a) || return false
    all(i -> i == a || s1[1][i] == s2[1][i], 1:3) || return false
    lo1, hi1 = minmax(s1[1][a], s1[2][a]); lo2, hi2 = minmax(s2[1][a], s2[2][a])
    return max(lo1, lo2) < min(hi1, hi2)
end

# P's side holding Pt's side jt (1: u = 0, 2: v = 0), and whether the two are one exact line; (0, false) for none.
# Polyhedron panels: the side with the same curve of the same geometry
function _shared_side(P::CurvedPanel{<:_BilinearMap}, g, Pt::CurvedPanel{<:_BilinearMap}, gt, at, jt, tol)
    c = Pt.lmap.side_curves[jt]
    (c == 0 || P.lmap.geom_id != Pt.lmap.geom_id) && return 0, false
    j = findfirst(==(c), P.lmap.side_curves)
    return j === nothing ? 0 : j, false
end

# TensorPanels: a side of P parallel to Pt's side (to 1e-10) and through its line (within tol) locates it
function _shared_side(P::TensorPanel, g, Pt::TensorPanel, gt, at, jt, tol)
    p0, e = _affine_side_line(gt, jt); p0 = at .+ p0
    for j in 1:4
        q0, d = _affine_side_line(g, j)
        dd = _dot3(d, d)
        dd > 0 && _norm3(_cross3(e, d)) <= 1e-10 * _norm3(e) * sqrt(dd) && _norm3(_cross3(p0 .- q0, d)) <= tol * sqrt(dd) ||
            continue
        return j, _tensor_common_line(_tensor_side(P, j), _tensor_side(Pt, jt))
    end
    return 0, false
end
_shared_side(P, g, Pt, gt, at, jt, tol) = 0, false

"""
    _near_target(P, g, Pt, gt, at, ut, vt, x; tol) -> (ur, vr, w)

The node (ut, vt) of panel Pt (affine geometry gt, its anchor at `at` in P's anchor frame, its position `x` in that
frame) as a target of P (geometry g): P's own node at its parameters (w = 0); through a shared side (see the section's
header; `tol` the line tolerance that locates a TensorPanel's side); else _near_point.
"""
function _near_target(P, g::_AffineGeom, Pt, gt::_AffineGeom, at, ut::Float64, vt::Float64, x;
                      tol::Real = 1e-12 * (g.diam + _norm3(P.anchor)))
    P === Pt && return ut, vt, (0.0, 0.0, 0.0)
    wu = _step(gt, 0.0, vt, ut, 0.0)                 # the node from its foot on Pt's side u = 0
    wv = _step(gt, ut, 0.0, 0.0, vt)                 # and on its side v = 0
    order = _norm3(wu) <= _norm3(wv) ? ((1, is_gcq(Pt.ru), wu), (2, is_gcq(Pt.rv), wv)) :
                                       ((2, is_gcq(Pt.rv), wv), (1, is_gcq(Pt.ru), wu))
    for (jt, gcq, w) in order
        gcq || continue
        j, exact = _shared_side(P, g, Pt, gt, at, jt, tol)
        j == 0 && continue
        f = jt == 1 ? at .+ gt.o .+ vt .* gt.b : at .+ gt.o .+ ut .* gt.a     # the foot, in P's frame
        q0, d = _affine_side_line(g, j)
        ur, vr = _affine_side_uv(j, _dot3(f .- q0, d) / _dot3(d, d))
        exact && return ur, vr, w
        return ur, vr, w .+ (f .- _point(g, ur, vr))
    end
    return _near_point(P, g, x)
end

"""
    _near_point(P, g, x) -> (ur, vr, w)

Any other point x (P's anchor frame) as a target of P: on a TensorPanel its projection on the panel's plane clamped to
the panel, w the rest (tensor_near_row's), keeping a target's height above the panel to relative precision; on a
polyhedron panel the foot (0, 0) and w = x - y(0, 0) (the planar walk's).
"""
function _near_point(P::TensorPanel, g::_AffineGeom, x)
    r0 = x .- P.o
    ut = dot(r0, P.eu) / P.Lu; vt = dot(r0, P.ev) / P.Lv; h = dot(r0, P.normal)
    cu = clamp(ut, 0.0, 1.0); cv = clamp(vt, 0.0, 1.0)
    return cu, cv, ((ut - cu) * P.Lu) .* P.eu .+ ((vt - cv) * P.Lv) .* P.ev .+ h .* P.normal
end
_near_point(P, g::_AffineGeom, x) = 0.0, 0.0, NTuple{3, Float64}(x) .- g.o
