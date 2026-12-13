# Identify candidates for a cardinal-row check inside the legacy GL near list.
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
    # This estimate only selects pairs for the subsequent quadrature check.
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

struct _CurvedBernsteinRule
    points::Matrix{NTuple{3, Float64}}
    weights::Matrix{Float64}
    roundoff_weights::Matrix{Float64}
    u_basis::Matrix{Float64}
    v_basis::Matrix{Float64}
    values::Matrix{Float64}
    moment::Matrix{Float64}
    row::Matrix{Float64}
end

function _curved_bernstein_rule(P, extra_order)
    p, q = length(P.ru.x), length(P.rv.x)
    u, wu = gausslegendre(2p + extra_order)
    v, wv = gausslegendre(2q + extra_order)
    u .= (1 .+ u) ./ 2
    v .= (1 .+ v) ./ 2
    u_basis, v_basis = zeros(length(u), p), zeros(length(v), q)
    global_interp!(u_basis, P.ru, u, nothing)
    global_interp!(v_basis, P.rv, v, nothing)
    u_lebesgue, v_lebesgue = sum(abs, u_basis; dims = 2), sum(abs, v_basis; dims = 2)
    points = Matrix{NTuple{3, Float64}}(undef, length(v), length(u))
    weights, roundoff_weights = zeros(size(points)), zeros(size(points))
    for i in eachindex(u), j in eachindex(v)
        points[j, i] = curved_lpoint(P, u[i], v[j])
        yu, yv = _tangents(P, u[i], v[j])
        weights[j, i] = wu[i] * wv[j] * _norm3(_cross3(yu, yv)) / (16π)
        roundoff_weights[j, i] = weights[j, i] * u_lebesgue[i] * v_lebesgue[j]
    end
    return _CurvedBernsteinRule(points, weights, roundoff_weights, u_basis, v_basis,
                                zeros(size(points)), zeros(q, length(u)), zeros(q, p))
end

struct _CurvedBernsteinCheck
    coarse::_CurvedBernsteinRule
    fine::_CurvedBernsteinRule
    node_row::Matrix{Float64}
    target::Matrix{Float64}
    normal::Matrix{Float64}
end

_curved_bernstein_cache() = Ref{Union{Nothing, _CurvedBernsteinCheck}}(nothing)

function _curved_bernstein_row!(rule::_CurvedBernsteinRule, x, n, minimum_distance2)
    magnitude = 0.0
    normal_norm = n === nothing ? 0.0 : _norm3(n)
    @inbounds for j in eachindex(rule.points)
        d = x .- rule.points[j]
        r2 = _dot3(d, d)
        isfinite(r2) && r2 > minimum_distance2 || return Inf
        weight = rule.weights[j] / sqrt(r2)
        if n === nothing
            rule.values[j] = weight
        else
            rule.values[j] = weight * _dot3(n, d) / r2
            # A transverse normal can make the row small. Budget roundoff
            # using the uncancelled kernel magnitude and cardinal weights.
            magnitude += rule.roundoff_weights[j] * normal_norm / r2
        end
    end
    mul!(rule.moment, transpose(rule.v_basis), rule.values)
    mul!(rule.row, rule.moment, rule.u_basis)
    return 8eps(Float64) * magnitude
end

# The cache belongs to a single panel's list task. Only a tentative omission
# needs the two upsampled rules. Integrate from the local target offset and
# compare with the original far node sum, which uses the stored global nodes.
function _bernstein_keep(cache, P, sel::_CurvedBernsteinSel, center, diam, x, x_abs, n, kernel)
    _bernstein_keep(P, sel, center, diam, x) && return true
    (kernel === :sl || kernel === :dt && n !== nothing) || return true
    check = cache[]
    if check === nothing
        check = _CurvedBernsteinCheck(_curved_bernstein_rule(P, 0), _curved_bernstein_rule(P, 8),
                                     zeros(1, num_points(P)), zeros(3, 1), zeros(3, 1))
        cache[] = check
    end
    minimum_distance2 = (diam / 4)^2
    coarse_roundoff = _curved_bernstein_row!(check.coarse, x, n, minimum_distance2)
    fine_roundoff = _curved_bernstein_row!(check.fine, x, n, minimum_distance2)
    isfinite(coarse_roundoff + fine_roundoff) || return true
    check.target[:, 1] .= x_abs
    n === nothing || (check.normal[:, 1] .= n)
    fill!(check.node_row, 0.0)
    _sub_node_rule!(check.node_row, P.points, P.weights, [1], check.target,
                    n === nothing ? nothing : check.normal, kernel, _NodeRulePolicy(0.0))
    scale, node_error, refinement = 0.0, 0.0, 0.0
    @inbounds for j in eachindex(check.fine.row)
        value = check.fine.row[j]
        scale += abs(value)
        node_error += abs(value + check.node_row[j])
        refinement += abs(value - check.coarse.row[j])
    end
    # sel.tol is the requested tolerance divided by four. Spend at most
    # one eighth on the node discrepancy and one sixteenth on refinement.
    return !(0 < scale < Inf &&
             node_error + fine_roundoff <= (sel.tol / 2) * scale &&
             refinement + coarse_roundoff + fine_roundoff <= (sel.tol / 4) * scale)
end
