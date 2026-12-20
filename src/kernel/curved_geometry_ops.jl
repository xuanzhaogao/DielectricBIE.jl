# Geometry helpers for curved panels. The potential route uses the closest point to classify on-panel targets.
# GCQ_CURVED_ON sets the on-panel tolerance relative to the panel diameter.
const GCQ_CURVED_ON = 1e-13

_curved_diam(P, ua, ub, va, vb) = (c = [collect(curved_lpoint(P, u, v)) for (u, v) in
                                         ((ua, va), (ub, va), (ub, vb), (ua, vb))];
                                   maximum(norm(c[i] - c[j]) for i in 1:4 for j in 1:4))

# The largest distance between the panel's corners sets the scale of the on-panel test.
_gcq_curved_diam(P::CurvedPanel) = _curved_diam(P, 0.0, 1.0, 0.0, 1.0)
# On-panel classification also allows for the curved potential's snapping floor.
_gcq_on_tol(diam::Real, hbox::Real = 0.0) = max(GCQ_CURVED_ON * diam, hbox)

_dot3(a, b) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
_cross3(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
_norm3(a) = sqrt(_dot3(a, a))

_tangents(P, u, v) = P.dmap === nothing ? curved_frame(P, u, v)[1:2] : P.dmap(u, v)

# the parameters (u, v) of the point of panel P closest to x (panel frame), and the distance: Gauss-Newton from the
# nearest node, clamped to the parameter square (stopped where a map is singular, e.g. a polar chart's pole at a corner)
function _curved_closest(P, x)
    nv = length(P.rv.x)
    i = argmin(k -> sum(abs2, x .- P.lpoints[k]), eachindex(P.lpoints))
    u, v = P.ru.x[(i - 1) ÷ nv + 1], P.rv.x[(i - 1) % nv + 1]
    for _ in 1:50
        yu, yv = _tangents(P, u, v)
        d = x .- curved_lpoint(P, u, v)
        a, b, c = _dot3(yu, yu), _dot3(yu, yv), _dot3(yv, yv)
        gu, gv = _dot3(yu, d), _dot3(yv, d)
        det = a * c - b^2
        un = clamp(u + (c * gu - b * gv) / det, 0.0, 1.0); vn = clamp(v + (a * gv - b * gu) / det, 0.0, 1.0)
        (isfinite(un) && isfinite(vn) && all(isfinite, _tangents(P, un, vn)[1])) || break
        (un, vn) == (u, v) && break
        u, v = un, vn
    end
    return u, v, sqrt(sum(abs2, x .- curved_lpoint(P, u, v)))
end
