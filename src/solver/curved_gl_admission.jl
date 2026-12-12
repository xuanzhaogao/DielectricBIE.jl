# A secondary filter inside the legacy GL near list. The near sphere still
# encloses every pair retained by the metric and Bernstein tests.
struct _CurvedBernsteinSel
    legacy::_CurvedNearSel
    tol::Float64
end

struct _BernsteinCurvedNear <: NearQuadrature
    quad::GCQNearQuad
end

_uses_bernstein(q) = false
_uses_bernstein(::_BernsteinCurvedNear) = true
_strict_curved_walk(q) = false
_strict_curved_walk(::_BernsteinCurvedNear) = true

# Project each sampled tangent length and Jacobian onto its one-dimensional
# Legendre modes. The slowest tail across all lines controls chart resolution.
function _curved_map_rho(P::CurvedPanel)
    T = [_tangents(P, u, v) for u in P.ru.x, v in P.rv.x]
    Lu = [_norm3(t[1]) for t in T]; Lv = [_norm3(t[2]) for t in T]
    J = [_norm3(_cross3(t[1], t[2])) for t in T]
    ρu = minimum(min(_metric_rho(view(Lu, :, j), P.ru), _metric_rho(view(J, :, j), P.ru)) for j in axes(T, 2))
    ρv = minimum(min(_metric_rho(view(Lv, i, :), P.rv), _metric_rho(view(J, i, :), P.rv)) for i in axes(T, 1))
    return ρu, ρv
end

function _metric_rho(values, rule)
    n = length(values)
    all(isfinite, values) && minimum(values) > 0 || return 1.0
    coefficients = zeros(n)
    for i in eachindex(values)
        z = rule.z0[i]
        weight = rule.wz[i] * values[i]
        p0, p1 = 1.0, z
        coefficients[1] += weight
        coefficients[2] += weight * p1
        for k in 1:n-2
            p2 = ((2k + 1) * z * p1 - k * p0) / (k + 1)
            coefficients[k + 2] += weight * p2
            p0, p1 = p1, p2
        end
    end
    for k in 1:n
        coefficients[k] *= (2k - 1) / 2
    end
    # Use a descending envelope to cover even/odd symmetry and use only the
    # part of the degree tail above the projection's floating-point floor.
    floor = 1e3eps(Float64) * maximum(abs, coefficients)
    e = reverse(accumulate(max, reverse(abs.(coefficients))))
    ks = [k for k in n÷2:n-1 if e[k + 1] > floor]
    isempty(ks) && return Inf
    length(ks) >= 2 || return 1.0
    center = sum(ks) / length(ks)
    slope = sum(k -> (k - center) * log(e[k + 1]), ks) / sum(k -> (k - center)^2, ks)
    return exp(-slope)
end

function _curved_bernstein_selector(P::CurvedPanel, legacy::_CurvedNearSel, q)
    n, m = length(P.ru.x), length(P.rv.x)
    min(n, m) >= 6 || return legacy
    ρu, ρv = _curved_map_rho(P)
    max(ρu^(-(n + 1)), ρv^(-(m + 1))) <= q / 10 || return legacy
    # The local quadratic root is an estimate. Keep a margin for the
    # coupling of the chart directions and the Dᵀ numerator.
    return _CurvedBernsteinSel(legacy, q / 4)
end

# Along a chart coordinate through the foot, the second-order model of the
# squared separation is |w|² - 2(w·y')s + (|y'|² - w·y'')s².
# The larger of the flat and curved quadratic coefficients keeps the shorter
# predicted complex distance when curvature moves the root toward the line.
function _curved_bernstein_term(P, c, w, tangent, dir, at, n)
    planar = _dot3(tangent, tangent)
    curvature = _curved_nd2(P, c, dir, w, 0.0)
    l2 = max(planar, planar - curvature)
    isfinite(l2) && l2 > 0 || return Inf
    a = _dot3(w, tangent)
    disc = _dot3(w, w) * l2 - a^2
    disc > 0 || return Inf
    ρ = _bernstein_rho(2 * (at + a / l2) - 1, 2sqrt(disc) / l2)
    # A degree-(n-1) cardinal leaves fewer exact degrees for the kernel than
    # a constant density. Use the corresponding n+1 decay, instead of 2n.
    return ρ^(-(n + 1))
end

function _bernstein_keep(P, sel::_CurvedBernsteinSel, center, diam, x)
    _norm3(x .- center) <= diam && return true
    u, v, dist = _curved_closest(P, x)
    isfinite(dist) && dist > diam / 2 || return true
    w = x .- curved_lpoint(P, u, v)
    yu, yv = _tangents(P, u, v)
    eu = _curved_bernstein_term(P, (u, v), w, yu, (1.0, 0.0), u, length(P.ru.x))
    ev = _curved_bernstein_term(P, (u, v), w, yv, (0.0, 1.0), v, length(P.rv.x))
    return !(eu + ev < sel.tol)
end
