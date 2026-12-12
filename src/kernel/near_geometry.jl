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

# Any other CurvedPanel, its exact map y(u, v) = lmap(u, v): steps, tangents and Jacobians through the curved geometry
# operations (curved_geometry_ops.jl). `diam` is its corners' largest distance (_curved_diam), the scale of the curved
# rows' cutoffs (GCQ_CURVED_*); `η` the curved admission factor (GCQ_CURVED_ETA; gcq_curved_row's η), which takes the
# place of the walk's (1 + 2 η_leaf) on this geometry (near_walk.jl)
struct _CurvedGeom{P <: CurvedPanel, S}
    P::P
    diam::Float64
    η::Float64
    strict::Bool
    surrogate::S
end
_CurvedGeom(P::CurvedPanel, diam::Float64, η::Float64, strict::Bool = false) =
    _CurvedGeom(P, diam, η, strict, nothing)
_CurvedGeom(P::CurvedPanel; η::Real = GCQ_CURVED_ETA, strict::Bool = false) =
    _CurvedGeom(P, _curved_diam(P, 0.0, 1.0, 0.0, 1.0), Float64(η), strict)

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

# the same three of a curved panel: the step from the tangents' path integral (_curved_step), |y_u × y_v| from the
# tangents, the point from its map
@inline _geom_tangents(g::_CurvedGeom, u, v) = g.surrogate === nothing ? _tangents(g.P, u, v) :
    _curved_surrogate_tangents(g.surrogate, (u, v))
@inline function _step(g::_CurvedGeom, u, v, du, dv)
    du == 0 && dv == 0 && return (0.0, 0.0, 0.0)
    g.surrogate === nothing && return _curved_step(g.P, (u, v), (du, dv))
    return first(_curved_surrogate_step(g.surrogate, (u, v), (du, dv)))
end
@inline _jac(g::_CurvedGeom, u, v) = (t = _geom_tangents(g, u, v); _norm3(_cross3(t[1], t[2])))
@inline _point(g::_CurvedGeom, u, v) = g.surrogate === nothing ? curved_lpoint(g.P, u, v) :
    _curved_surrogate_value(g.surrogate, (u, v))

@inline function _geom_step_nd(g::_CurvedGeom, c, Δ, n)
    g.surrogate === nothing && return _curved_step_nd(g.P, c, Δ, n)
    d, nd = _curved_surrogate_target_step(g.surrogate, c, Δ, (0.0, 0.0, 0.0), n, Val(true))
    return .-d, -nd
end

@inline function _geom_nd_hess(g::_CurvedGeom, c, Δ, n)
    g.surrogate === nothing && return _curved_nd_hess(g.P, c, Δ, n)
    return last(_geom_step_nd(g, c, Δ, n))
end

_corner_diam(f) = maximum(norm(f(u1, v1) .- f(u2, v2)) for (u1, v1) in ((0, 0), (1, 0), (0, 1), (1, 1)),
                                                          (u2, v2) in ((0, 0), (1, 0), (0, 1), (1, 1)))

_near_geom(p::TensorPanel) = _AffineGeom(NTuple{3, Float64}(p.o), NTuple{3, Float64}(p.Lu .* p.eu), NTuple{3, Float64}(p.Lv .* p.ev),
                                         (0.0, 0.0, 0.0), hypot(p.Lu, p.Lv))

function _near_geom(P::CurvedPanel{<:_BilinearMap})
    o, a, b, c = _affine_coeffs(P.lmap)
    return _AffineGeom(o, a, b, c, _corner_diam(P.lmap))
end

_near_geom(P::CurvedPanel) = _CurvedGeom(P)

# ---- Targets of the near traversal ----
# A target of panel P is x = y_P(ur, vr) + w in P's anchor frame: a foot (ur, vr) beside it and its offset w, so that
# the walk forms every separation x - y as w - (y(u, v) - y(ur, vr)) from parameter differences from the foot, which
# cancel nothing of the frame's size (near_walk.jl). w is formed error-free from the foot (_point_dd: y(ur, vr) in
# double-double): y(ur, vr) + w is the target to rounding of w's own size (and ~eps² of the frame's), so that a target
# 1e-20 from P keeps that distance to relative precision wherever it lies in the frame.
#
# A node of panel Pt near a GCQ side of its own panel (u = 0 or v = 0, where the rule's nodes crowd the edge) that lies
# on a side of P is placed through that side: its foot on Pt's side (at + o_t + s d_t, error-free), moved to P's side
# line (λ, by projection; not clamped, so a node past P's corner gets the point of the line beside it), and w its own
# step from the foot by Pt's map plus the foot's residual from P's point y(ur, vr) (the retired planar engine placed it
# through the side too, but dropped the residual), so that its distance from the shared edge is exact however small.
# The residual's part along the line is kept: the rounding of λ, and a node's offset from a shared corner below the
# ulp of λ (Pt's side starting at P's far corner). Its part across the line, the two panels' versions of the side
# differing by rounding (or more if the sides only look alike), is dropped only where the geometry supplies one exact
# line [R5-3]: TensorPanel sides axis-aligned along the same axis, with the same two fixed coordinates (==) and
# overlapping running intervals (a coarse side and a fine piece of it alike; equal endpoints are the shortcut for one
# segment). Polyhedron panels, and any other flat CurvedPanel, keep it all: their sides come from two maps. A
# geometry-scoped side id only locates the candidate side: (geom_id, curve id) for polyhedron panels, the sides of a
# TensorPanel or of any other flat CurvedPanel (a callable map) within the old line tolerance otherwise. Everything is
# formed in the panels' affine representations (_AffineGeom), never from `lmap` (which _affine_coeffs reproduces to ~4
# eps only), so an own node lies exactly on y.

# (s, e) with s = fl(a + b) and s + e == a + b exactly (Knuth's two-sum)
@inline function _two_sum(a::Float64, b::Float64)
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)
end

# (p, e) with p = fl(a b) and p + e == a b exactly (by fma)
@inline _two_prod(a::Float64, b::Float64) = (p = a * b; (p, fma(a, b, -p)))

# y(u, v) = o + u a + v b + (u v) c of an affine panel as hi + lo per component, |hi + lo - y| ~ eps² |y|: the products
# and the sum error-free, their errors summed (the error of u v enters as em c: eps² |u v c|)
function _point_dd(g::_AffineGeom, u::Float64, v::Float64)
    m, em = _two_prod(u, v)
    hl = ntuple(Val(3)) do k
        pa, ea = _two_prod(u, g.a[k]); pb, eb = _two_prod(v, g.b[k]); pc, ec = _two_prod(m, g.c[k])
        s, e1 = _two_sum(g.o[k], pa); s, e2 = _two_sum(s, pb); s, e3 = _two_sum(s, pc)
        _two_sum(s, ((e1 + e2) + e3) + ((ea + eb) + (ec + em * g.c[k])))
    end
    return map(first, hl), map(last, hl)
end

# p + q + s d per component as hi + lo, as _point_dd (a node's foot at + o_t + s d_t on its panel's side)
function _side_point_dd(p, q, s::Float64, d)
    hl = ntuple(Val(3)) do k
        sd, e0 = _two_prod(s, Float64(d[k]))
        h, e1 = _two_sum(Float64(p[k]), Float64(q[k])); h, e2 = _two_sum(h, sd)
        _two_sum(h, (e1 + e2) + e0)
    end
    return map(first, hl), map(last, hl)
end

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

# the side of P (affine geometry g) on the line of Pt's side jt (geometry gt, its anchor at `at` in P's frame): parallel
# to it (to 1e-10) and through it (within tol), the first of P's sides in side_curves' order; 0 for none
function _side_on_line(g::_AffineGeom, gt::_AffineGeom, at, jt::Int, tol)
    p0, e = _affine_side_line(gt, jt); p0 = at .+ p0
    for j in 1:4
        q0, d = _affine_side_line(g, j)
        dd = _dot3(d, d)
        dd > 0 && _norm3(_cross3(e, d)) <= 1e-10 * _norm3(e) * sqrt(dd) && _norm3(_cross3(p0 .- q0, d)) <= tol * sqrt(dd) ||
            continue
        return j
    end
    return 0
end

# TensorPanels: the side located geometrically (_side_on_line)
function _shared_side(P::TensorPanel, g, Pt::TensorPanel, gt, at, jt, tol)
    j = _side_on_line(g, gt, at, jt, tol)
    return j, j != 0 && _tensor_common_line(_tensor_side(P, j), _tensor_side(Pt, jt))
end

# Any other pair of flat CurvedPanels (a callable map on either side; a polyhedron panel's own pairs go by curve id
# above): the side located geometrically, as the retired planar engine located it, and its residual kept (two maps'
# versions of a side agree only to rounding). Without it a callable map's node beside a shared GCQ edge went by
# projection, and its Dᵀ row sums beside the octahedron's edge erred by up to 4.1e-11 against ≤ 4e-12 through the side.
_shared_side(P::CurvedPanel, g, Pt::CurvedPanel, gt, at, jt, tol) = (_side_on_line(g, gt, at, jt, tol), false)
_shared_side(P, g, Pt, gt, at, jt, tol) = 0, false

"""
    _near_target(P, g, Pt, gt, at, ut, vt, x; tol) -> (ur, vr, w)

The node (ut, vt) of panel Pt (affine geometry gt, its anchor at `at` in P's anchor frame, its position `x` in that
frame) as a target of P (geometry g): P's own node at its parameters (w = 0); through a shared side (see the section's
header; `tol` the line tolerance that locates a TensorPanel's side): the node by Pt's map, to rounding of w; else
_near_point.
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
        fh, fl = jt == 1 ? _side_point_dd(at, gt.o, vt, gt.b) : _side_point_dd(at, gt.o, ut, gt.a)   # the foot, in P's frame
        q0, d = _affine_side_line(g, j)
        dd = _dot3(d, d)
        ur, vr = _affine_side_uv(j, _dot3((fh .- q0) .+ fl, d) / dd)
        yh, yl = _point_dd(g, ur, vr)
        r = (fh .- yh) .+ (fl .- yl)                 # the foot less P's point there, to rounding of its own size
        exact && (r = (_dot3(r, d) / dd) .* d)       # one exact line: nothing across it
        return ur, vr, w .+ r
    end
    return _near_point(P, g, x)
end

# A curved panel's targets: its own node at its parameters (w = 0), any other point by its closest point
# (_curved_target: w from P's nearest node and the tangents, as the curved rows always formed it); no shared-side
# placement (a side of a curved map is no line). An affine P's target on a curved Pt's node: by its foot (_near_point)
_near_target(P, g::_CurvedGeom, Pt, gt, at, ut::Float64, vt::Float64, x; kw...) =
    P === Pt ? (ut, vt, (0.0, 0.0, 0.0)) : _near_point(P, g, x)
_near_target(P, g::_AffineGeom, Pt, gt::_CurvedGeom, at, ut::Float64, vt::Float64, x; kw...) =
    P === Pt ? (ut, vt, (0.0, 0.0, 0.0)) : _near_point(P, g, x)

"""
    _near_point(P, g, x) -> (ur, vr, w)

Any other point x (P's anchor frame) as a target of P. On a TensorPanel its projection on the panel's plane clamped to
the panel, w the rest (tensor_near_row's, which the test reference copies: x to rounding of x's size, the height above
the panel to relative precision in the panel's frame). On a polyhedron (affine) panel the foot by projection
(_affine_foot: Gauss-Newton, clamped to the panel) and w = x - y(foot) error-free: x to rounding of w's size. On a
curved panel its closest point and w from the nearest node (_curved_target).
"""
function _near_point(P::TensorPanel, g::_AffineGeom, x)
    r0 = x .- P.o
    ut = dot(r0, P.eu) / P.Lu; vt = dot(r0, P.ev) / P.Lv; h = dot(r0, P.normal)
    cu = clamp(ut, 0.0, 1.0); cv = clamp(vt, 0.0, 1.0)
    return cu, cv, ((ut - cu) * P.Lu) .* P.eu .+ ((vt - cv) * P.Lv) .* P.ev .+ h .* P.normal
end

function _near_point(P, g::_AffineGeom, x)
    xt = NTuple{3, Float64}(x)
    u, v = _affine_foot(g, xt)
    yh, yl = _point_dd(g, u, v)
    return u, v, (xt .- yh) .- yl
end

function _near_point(P::CurvedPanel, g::_CurvedGeom, x)
    us, vs, _, w = _curved_target(P, NTuple{3, Float64}(x))
    return us, vs, w
end

# The foot of x on an affine panel: Gauss-Newton on |x - y(u, v)|² from the centre (exact after one step on a
# parallelogram, a few on a bilinear panel; kept within [-1, 2]² for a far target), clamped to [0, 1]²: the projection
# on P, or for x beside P the point of P's boundary beside it
function _affine_foot(g::_AffineGeom, x::NTuple{3, Float64})
    u = 0.5; v = 0.5
    for _ in 1:8
        yu = g.a .+ v .* g.c; yv = g.b .+ u .* g.c
        r = x .- _point(g, u, v)
        E = _dot3(yu, yu); F = _dot3(yu, yv); G = _dot3(yv, yv)
        p = _dot3(yu, r); q = _dot3(yv, r); D = E * G - F * F
        du = (G * p - F * q) / D; dv = (E * q - F * p) / D
        isfinite(du) && isfinite(dv) || break
        u = clamp(u + du, -1.0, 2.0); v = clamp(v + dv, -1.0, 2.0)
        abs(du) + abs(dv) <= 1e-14 && break
    end
    return clamp(u, 0.0, 1.0), clamp(v, 0.0, 1.0)
end
