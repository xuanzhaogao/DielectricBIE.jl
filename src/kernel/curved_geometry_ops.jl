# Geometry of curved GCQ panels in pure Julia: differences y(b) - y(a) of panel points that stay accurate however close
# the points are (the tangents integrated along the parameter segment), the point of a panel closest to a target, its
# tangents and diameter, and n·(y(b) - y(a)) from the map's second derivatives. Used by the near traversal's curved
# geometry (_CurvedGeom: near_geometry.jl, near_walk.jl, near_leaf.jl, near_self.jl) and the curved rows' callers.

# The curved rows' scales, × the panel's diameter (_curved_diam of its corners):
# - GCQ_CURVED_PLAIN: leaves at least this far from the target take the plain difference x - y(u, v) of positions,
#   which is cheaper and rounds below 1e-13 of |x - y| there; nearer ones x - y = w - (y(u, v) - y(foot)), the tangents
#   integrated over the parameter step (_curved_step). Dᵀ rows of targets on neighbouring panels of the same smooth
#   surface, where n·(x - y) ~ |x - y|², have a floor whatever this cutoff: the mesh data's rounding (~1e-16 × the
#   diameter, in anchors and node positions) amplified by the near-tangent n·(x - y), measured against a
#   128-bit-geometry reference at 1.7e-11 of max|row| on the lens at nlev 4 with n_quad 8 (7.1e-11 at nlev 5) and
#   1.7e-10 at nlev 4 with n_quad 12 (a cutoff of 1e-2 is no better). Rows of targets across the rim, on the other cap
#   ~5e-7 × the diameter from P's edge, have a floor of about 1.9e-9 from the Float64 node positions their separations
#   are formed from: the quadrature itself, with exact separations, is at the 1e-12 level there (1.3e-12 against an
#   exact reference no more accurate than that; study results/curved3d/54_gcq_julia_near).
# - GCQ_CURVED_ON: a target this close to the panel's interior lies on it (gcq_curved_row's test of an `x` without `on`,
#   and of `x` against the point at `on`).
# - GCQ_CURVED_HESS: a target on the panel (w = 0) takes Dᵀ's n·(x - y) from the map's second derivatives
#   (_curved_nd_hess) at points this close: the path integral of x - y gives n·(x - y) ~ κ|x - y|²/2 only to
#   ~1e-16 |x - y| (the innermost rows floor at 1e-12 … 1e-11) and plain differences of positions only to ~1e-16 × the
#   diameter. At 1e-2, leaf points between 1e-2 and ~1e-1 × the diameter (past GCQ_CURVED_PLAIN) took n·(x - y) from
#   plain differences, which left 8.2e-13 of max|row| on the lens's innermost Dᵀ self rows and 4.6e-13 … 6.6e-13 on the
#   split sphere's (4.9e-14 and 3.3e-15 at 1e-1, for 11-36 % more time per Dᵀ row).
# - GCQ_CURVED_ETA (no diameter): the curved admission factor, a box a leaf for its target once the distance of its
#   point nearest the target's foot exceeds η × its longer physical side there (near_walk.jl).
const GCQ_CURVED_PLAIN = 1e-3
const GCQ_CURVED_ON = 1e-13
const GCQ_CURVED_HESS = 1e-1
const GCQ_CURVED_ETA = 1.5

_curved_diam(P, ua, ub, va, vb) = (c = [collect(curved_lpoint(P, u, v)) for (u, v) in
                                         ((ua, va), (ub, va), (ub, vb), (ua, vb))];
                                   maximum(norm(c[i] - c[j]) for i in 1:4 for j in 1:4))

_dot3(a, b) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
_cross3(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
_norm3(a) = sqrt(_dot3(a, a))

# The tangents y_u, y_v of panel P at (u, v): P.dmap's, or by dual numbers of lmap. A chart singular at an isolated
# point (a polar chart's pole, where the map is smooth but its tangents by dual numbers are NaN: hypot at 0 in
# lens_patches' top charts) gives them at a point 2^-40 beside it, toward the square's centre: the tangents are
# continuous there, so a point of the traversal that falls on it (an odd leaf rule's midpoint, a dyadic box corner as
# a box's point nearest the foot) moves only its own term, by ~1e-12 of it. NaN tangents there made NaN rows (the
# midpoint of a 17-point leaf rule) and NaN box sides, never admitted, split toward the pole to the depth cap
# (near_builder_curved.jl, curved_chart_pole)
function _tangents(P, u, v)
    t = _tangents_at(P, u, v)
    all(isfinite, t[1]) && all(isfinite, t[2]) && return t
    return _tangents_at(P, u + _pole_offset(u), v + _pole_offset(v))
end
_pole_offset(x) = x < 0.5 ? 2.0^-40 : -2.0^-40
_tangents_at(P, u, v) = P.dmap === nothing ? _map_tangents(P.lmap, u, v) : P.dmap(u, v)

# the parameters (u, v) of the point of panel P closest to x (panel frame), and the distance: Gauss-Newton from the
# nearest node, constrained to the parameter square (stopped where a map is singular, e.g. a polar chart's pole).
function _curved_nearest_node(P::Panel, x::Point) where {Panel, Point}
    indices = eachindex(P.lpoints)
    idx = first(indices)
    distance2 = sum(abs2, x .- P.lpoints[idx])
    for k in Iterators.drop(indices, 1)
        next = sum(abs2, x .- P.lpoints[k])
        if isless(next, distance2)
            idx, distance2 = k, next
        end
    end
    return idx
end

function _curved_closest(P::Panel, x::Point, i = _curved_nearest_node(P, x)) where {Panel, Point}
    u, v, distance, _ = _curved_closest_status(P, x, i)
    return u, v, distance
end

# Work in physical coordinates: the tangent metric can magnify a small
# coordinate rounding into many parameter ulps on an elongated panel.
function _curved_placement_rounding2(anchor, y, trial)
    absolute = anchor .+ y
    next_absolute = anchor .+ trial
    # Each endpoint can be rounded when represented in both frames.
    radius = map(absolute, next_absolute, y, trial) do a, b, p, q
        (eps(a) + eps(b) + eps(p) + eps(q)) / 2
    end
    return _dot3(radius, radius)
end

# At a residual plateau, a chart that supports BigFloat can resolve a
# correction smaller than the Float64 map evaluation. Bound the work
# even when the projected iteration does not converge.
_curved_placement_refine(P, x, u, v) = _curved_placement_refine_lifted(P, x, (u, v), BigFloat)

function _curved_placement_refine_lifted(P, x, seed, ::Type{R}) where R
    c = R.(seed)
    target = R.(x)
    seed_distance2 = R === _DD ? zero(_DD) : 0.0
    try
        for iteration in 1:12
            y = P.lmap(c...)
            yu, yv = _tangents_at(P, c...)
            all(isfinite, y) && all(isfinite, yu) && all(isfinite, yv) || return nothing
            w = target .- y
            if R === _DD && iteration == 1
                any(t -> t isa R, y) || return nothing
                seed_distance2 = _dot3(w, w)
            end
            trial = _curved_gl_near_foot_step(c, w, yu, yv)
            rounded = Float64.(c)
            # A step inside the half-spacing leaves no resolved update
            # in the returned parameter type. Use the smaller spacing
            # at a power-of-two boundary.
            radius = map(t -> min(t - prevfloat(t), nextfloat(t) - t), rounded)
            if 2abs(trial[1] - c[1]) <= radius[1] && 2abs(trial[2] - c[2]) <= radius[2]
                return _curved_recovery_accept(P, target, rounded, seed_distance2, R)
            end
            c = R.(trial)
        end
    catch err
        # A valid Float64 chart may not implement higher precision.
        if R === _DD
            _surrogate_chart_error(err) || rethrow()
        else
            err isa MethodError || err isa InexactError || rethrow()
        end
    end
    return nothing
end

# At the iteration limit, use the curvature of the physical squared
# distance to resolve a slowly contracting projected Gauss–Newton step.
# The lifted objective permits a descent test even when its represented
# Float64 residual ties. Keep a cap when recovery cannot certify a stop.
const _CURVED_DD_PLACEMENTS = Threads.Atomic{Int}(0)
const _CURVED_DD_PLACEMENT_FALLBACKS = Threads.Atomic{Int}(0)

_curved_placement_recover(P, x, c) = _curved_placement_recover_lifted(P, x, c, BigFloat)

function _curved_recovery_accept(P, target, foot, distance2, ::Type{BigFloat})
    return foot
end

function _curved_recovery_accept(P, target, foot, distance2, ::Type{_DD})
    c = _DD.(foot)
    y = P.lmap(c...)
    yu, yv = _tangents_at(P, c...)
    all(isfinite, y) && all(isfinite, yu) && all(isfinite, yv) || return nothing
    a, d = _dot3(yu, yu), _dot3(yv, yv)
    area = _cross3(yu, yv)
    # A degenerate tangent metric can make a tiny chart arithmetic error
    # look stationary. Resolve those cases with variable precision.
    _dot3(area, area) > 64eps(Float64) * a * d || return nothing
    w = target .- y
    rounded_y = curved_lpoint(P, foot...)
    rounding2 = _curved_placement_rounding2(P.anchor, rounded_y, rounded_y)
    # Check the squared distance against the seed, with slack for the
    # physical rounding of the returned foot.
    current2 = _dot3(w, w)
    slack = _DD(rounding2) + 2sqrt(_DD(rounding2) * current2)
    current2 <= distance2 + slack || return nothing
    next = _curved_gl_near_foot_step(c, w, yu, yv)
    du, dv = next .- c
    motion = du .* yu .+ dv .* yv
    return 16 * _dot3(motion, motion) <= rounding2 ? foot : nothing
end

@noinline function _curved_placement_recover_lifted(P, x, seed, ::Type{R})::Union{Nothing,NTuple{2,Float64}} where R
    target = R.(x)
    c = R.(seed)
    try
        y = P.lmap(c...)
        any(t -> t isa R, y) && all(isfinite, y) || return nothing
        w = target .- y
        seed_distance2 = _dot3(w, w)
        if R === _DD
            foot = _curved_recovery_accept(P, target, seed, seed_distance2, R)
            foot === nothing || return foot
        end
        # A constrained corner can be approached by a strictly decreasing
        # sequence. Test its normal cone directly.
        for u in (zero(c[1]), one(c[1])), v in (zero(c[2]), one(c[2]))
            q = (u, v)
            r = target .- P.lmap(q...)
            _dot3(r, r) <= _dot3(w, w) || continue
            yu, yv = _tangents_at(P, q...)
            e, f = _dot3(yu, r), _dot3(yv, r)
            (iszero(u) ? e <= 0 : e >= 0) && (iszero(v) ? f <= 0 : f >= 0) &&
                return _curved_recovery_accept(P, target, Float64.(q), seed_distance2, R)
        end
        for _ in 1:16
            yu, yv = _tangents_at(P, c...)
            all(isfinite, yu) && all(isfinite, yv) || return nothing
            next = _curved_gl_near_foot_step(c, w, yu, yv)
            rounded = Float64.(c)
            radius = map(t -> min(t - prevfloat(t), nextfloat(t) - t), rounded)
            2abs(next[1] - c[1]) <= radius[1] && 2abs(next[2] - c[2]) <= radius[2] &&
                return _curved_recovery_accept(P, target, rounded, seed_distance2, R)
            z, o = zero(c[1]), one(c[1])
            e, f = _dot3(yu, w), _dot3(yv, w)
            fixed_u = iszero(c[1]) ? e <= 0 : isone(c[1]) && e >= 0
            fixed_v = iszero(c[2]) ? f <= 0 : isone(c[2]) && f >= 0
            if fixed_u
                # At a KKT-active side, only the tangential curvature
                # matters. The unconstrained Hessian can be indefinite.
                d = _dot3(yv, yv) - _curved_nd2(P, c, (z, o), w, z)
                d > 0 && (next = (c[1], clamp(c[2] + f/d, z, o)))
            elseif fixed_v
                a = _dot3(yu, yu) - _curved_nd2(P, c, (o, z), w, z)
                a > 0 && (next = (clamp(c[1] + e/a, z, o), c[2]))
            else
                uu = _curved_nd2(P, c, (o, z), w, z)
                vv = _curved_nd2(P, c, (z, o), w, z)
                uv = (_curved_nd2(P, c, (o, o), w, z) - uu - vv) / 2
                a, b, d = _dot3(yu, yu) - uu, _dot3(yu, yv) - uv, _dot3(yv, yv) - vv
                det = a*d - b*b
                if a > 0 && det > 0
                    next = _curved_gl_near_quadratic_step(c, a, b, d, e, f, det)
                end
            end
            step = next .- c
            moved = false
            for _ in 1:12
                trial = c .+ step
                r = target .- P.lmap(trial...)
                if _dot3(r, r) <= _dot3(w, w)
                    c, w = trial, r
                    moved = true
                    break
                end
                step = step ./ 2
            end
            moved || break
        end
        # Close to a chart endpoint, a correction can fit within the
        # physical rounding floor while spanning many parameter ulps.
        # Check the actual rounded foot after the bounded lifted search.
        foot = Float64.(c)
        R === _DD && return _curved_recovery_accept(P, target, foot, seed_distance2, R)
        lifted = BigFloat.(foot)
        y = P.lmap(lifted...)
        yu, yv = _tangents_at(P, lifted...)
        all(isfinite, y) && all(isfinite, yu) && all(isfinite, yv) || return nothing
        next = _curved_gl_near_foot_step(lifted, target .- y, yu, yv)
        du, dv = next .- lifted
        motion = du .* yu .+ dv .* yv
        rounded_y = curved_lpoint(P, foot...)
        rounded_next = curved_lpoint(P, Float64.(next)...)
        _dot3(motion, motion) <= _curved_placement_rounding2(P.anchor, rounded_y, rounded_next) && return foot
    catch err
        _surrogate_chart_error(err) || rethrow()
    end
    return nothing
end

const _CURVED_CLOSEST_ITERATIONS = 50

# Preserve the historical objective comparisons for the legacy walk and
# potential contact classification. Checked placement uses the signed
# change in the residual norm from the active-set line search.
@inline function _curved_placement_descent(::Val{false}, P, foot, trial, point, next, residual, x, distance2)
    next_distance2 = sum(abs2, x .- next)
    return next_distance2 > distance2, next_distance2 >= distance2, next_distance2 <= distance2
end

@inline function _curved_placement_descent(::Val{true}, P, foot, trial, point, next, residual, x, distance2)
    step = next .- point
    change = _dot3(step, step .- 2 .* residual)
    if change > 0
        step = _curved_diff(P, foot, trial)
        change = _dot3(step, step .- 2 .* residual)
    end
    return change > 0, change >= 0, change <= 0
end

function _curved_closest_status(P::Panel, x::Point, i, iterations::Int = _CURVED_CLOSEST_ITERATIONS) where {Panel, Point}
    return _curved_placement_status(P, x, i, iterations, Val(true))
end

function _curved_legacy_closest(P, x, i = _curved_nearest_node(P, x))
    u, v, distance, _, _ = _curved_placement_status(P, x, i, _CURVED_CLOSEST_ITERATIONS, Val(false))
    return u, v, distance
end

function _curved_placement_status(P::Panel, x::Point, i, iterations, checked::Mode)::Tuple{Float64, Float64, Float64, Bool, Bool} where {Panel, Point, Mode}
    nv = length(P.rv.x)
    u, v = P.ru.x[(i - 1) ÷ nv + 1], P.rv.x[(i - 1) % nv + 1]
    yu, yv = _tangents(P, u, v)
    y = curved_lpoint(P, u, v)
    all(isfinite, yu) && all(isfinite, yv) || return u, v, sqrt(sum(abs2, x .- y)), true, false
    for iteration in 1:iterations
        d = x .- y
        un, vn = _curved_gl_near_foot_step((u, v), d, yu, yv)
        (un, vn) == (u, v) && return u, v, sqrt(sum(abs2, d)), false, false
        du, dv = un - u, vn - v
        motion = du .* yu .+ dv .* yv
        # Only inspect the rounding floor when the linearized change in
        # squared distance is at the resolution of the residual.
        distance2 = _dot3(d, d)
        full_motion2 = _dot3(motion, motion)
        small = full_motion2 <= eps(distance2)
        yn = curved_lpoint(P, un, vn)
        uphill, no_descent, accepted = _curved_placement_descent(checked, P, (u, v), (un, vn), y, yn, d, x, distance2)
        if (small || iterations == _CURVED_CLOSEST_ITERATIONS) && no_descent &&
                full_motion2 <= _curved_placement_rounding2(P.anchor, y, yn)
            return u, v, sqrt(distance2), false, true
        end
        if !small && uphill
            # A tie on a halved step does not certify the full
            # projected step. Resolve the tie on the lifted chart.
            for _ in 1:12
                du, dv = du / 2, dv / 2
                un, vn = u + du, v + dv
                yn = curved_lpoint(P, un, vn)
                uphill, no_descent, accepted = _curved_placement_descent(checked, P, (u, v), (un, vn), y, yn, d, x, distance2)
                accepted && break
            end
            motion = du .* yu .+ dv .* yv
            small = _dot3(motion, motion) <= eps(distance2)
            if no_descent || (un, vn) == (u, v)
                foot = iterations == _CURVED_CLOSEST_ITERATIONS ? _curved_placement_recover(P, x, (u, v)) : nothing
                foot === nothing && return u, v, sqrt(distance2), true, false
                return foot..., sqrt(sum(abs2, x .- curved_lpoint(P, foot...))), false, true
            end
        end
        yun, yvn = _tangents(P, un, vn)
        # An unresolved chart derivative cannot certify a stationary foot.
        all(isfinite, yun) && all(isfinite, yvn) || return u, v, sqrt(distance2), true, false
        if iteration == iterations
            foot = small ? _curved_placement_refine(P, x, un, vn) : nothing
            if foot === nothing && iterations == _CURVED_CLOSEST_ITERATIONS
                # A near-zero residual can resolve a descent direction
                # below the coordinate rounding floor.
                if full_motion2 <= _curved_placement_rounding2(P.anchor, y, yn) && no_descent
                    return u, v, sqrt(distance2), false, true
                end
                foot = _curved_placement_recover(P, x, (un, vn))
            end
            if foot !== nothing
                return foot..., sqrt(sum(abs2, x .- curved_lpoint(P, foot...))), false, true
            end
            return un, vn, sqrt(sum(abs2, x .- yn)), true, false
        end
        u, v, y = un, vn, yn
        yu, yv = yun, yvn
    end
    throw(ArgumentError("closest-point iterations must be positive"))
end

# A point x (P's anchor frame) as a target of the curved panel P: its closest point (u*, v*) of P (the foot), its
# distance, and w = x - y(u*, v*). Integrate the tangents from a nearby reference point to the foot. For a GL foot
# within the radius of the first node about an exact chart anchor, start at the anchor to avoid the rounding in that
# node's chart evaluation. Else use the nearest node, whose local position is especially useful at a graded edge.
function _curved_target(P::Panel, x::NTuple{3, Float64}) where Panel
    i = _curved_nearest_node(P, x)
    u, v, distance, capped, _ = _curved_placement_status(P, x, i, _CURVED_CLOSEST_ITERATIONS, Val(false))
    return u, v, distance, _curved_target_displacement(P, x, i, u, v, capped)
end

function _curved_target_status(P::Panel, x::NTuple{3, Float64}, iterations::Int = _CURVED_CLOSEST_ITERATIONS) where Panel
    i = _curved_nearest_node(P, x)
    u, v, distance, capped, stagnated = _curved_closest_status(P, x, i, iterations)
    w = _curved_target_displacement(P, x, i, u, v, capped)
    return u, v, distance, w, capped, !capped && stagnated
end

function _curved_target_displacement(P, x, i, us, vs, capped)
    capped && return x .- curved_lpoint(P, us, vs)
    nv = length(P.rv.x)
    ui, vi = P.ru.x[(i - 1) ÷ nv + 1], P.rv.x[(i - 1) % nv + 1]
    if i == 1 && is_gl_panel(P) && us^2 + vs^2 <= ui^2 + vi^2 && all(iszero, curved_lpoint(P, 0.0, 0.0))
        step = _curved_step(P, (0.0, 0.0), (us, vs))
        return x .- step
    end
    step = _curved_step(P, (us, vs), (ui - us, vi - vs))
    return (x .- P.lpoints[i]) .+ step
end

# y(b) - y(a) for parameter points a, b of panel P: ∫ of the tangents along the straight segment, so accurate
# relative to its own size however small. The map is analytic over the parameter square: Gauss with n points is
# exact to rounding for a segment of parameter length λ once λ^(2n) ≲ 1e-16 (2 points below 1e-4, 16 up to 1)
const _DIFF_GL = Dict(n => gausslegendre(n) for n in (2, 4, 8, 16))
_curved_diff(P, a, b) = _curved_step(P, a, (b[1] - a[1], b[2] - a[2]))

# y(a + Δ) - y(a), the same integral for the parameter step Δ as given (a quadrature point's offset from a reference
# point, which (a + Δ) - a would round to the spacing of the numbers at a)
function _curved_step(P::Panel, a::Foot, Δ::Step) where {Panel, Foot, Step}
    du, dv = Δ
    s1 = s2 = s3 = 0.0
    (du == 0 && dv == 0) && return (s1, s2, s3)
    λ = hypot(du, dv)
    t, w = _DIFF_GL[λ < 1e-4 ? 2 : λ < 1e-2 ? 4 : λ < 0.1 ? 8 : 16]
    for (ti, wi) in zip(t, w)
        σ = (1 + ti) / 2
        yu, yv = _tangents(P, a[1] + σ * du, a[2] + σ * dv)
        s1 += wi / 2 * (yu[1] * du + yv[1] * dv); s2 += wi / 2 * (yu[2] * du + yv[2] * dv); s3 += wi / 2 * (yu[3] * du + yv[3] * dv)
    end
    return (s1, s2, s3)
end

# n·(y(c + Δ) - y(c)) for n normal to P at c, from the second derivatives of the map along the parameter segment:
# Taylor's remainder ∫₀¹ (1 - σ) n·y''(σ) dσ of y(σ) = y(c + σΔ), whose first-order term n·y'(0) vanishes. It is
# accurate relative to itself (~κ|Δy|²/2), where differences of positions or of the tangents' path integral are
# accurate only relative to |Δy|. Gauss-Legendre in σ with 2/4/8/16 points by the parameter length λ = |Δ|, as
# _curved_step (8 points at λ = 0.9√2 were 6e-11 … 4e-8 off); y'' from ForwardDiff of P.dmap, or of lmap twice
function _curved_nd_hess(P, c::NTuple{2, Float64}, Δ::NTuple{2, Float64}, n)
    λ = hypot(Δ[1], Δ[2])
    t, w = _DIFF_GL[λ < 1e-4 ? 2 : λ < 1e-2 ? 4 : λ < 0.1 ? 8 : 16]
    s = 0.0
    for q in eachindex(t)
        σ = (1 + t[q]) / 2
        nd = _curved_nd2(P, c, Δ, n, σ)
        if !isfinite(nd)
            shift = (_pole_offset(c[1] + σ * Δ[1]), _pole_offset(c[2] + σ * Δ[2]))
            nd = _curved_nd2(P, c .+ shift, Δ, n, σ)
        end
        s += w[q] / 2 * (1 - σ) * nd
    end
    return s
end
# y(c + Δ) - y(c) and n·(y(c + Δ) - y(c)) (n normal to P at c) from one path integral: at each of _curved_step's Gauss
# points σ the tangents in dual numbers, their values the step's integrand (yu Δu + yv Δv: _curved_step's sum, the
# same terms in the same order) and their σ-derivatives n·y''(σ) (_curved_nd_hess's), so that a point of an on-surface
# Dᵀ row within the second-derivative band costs one integral of the map's tangents, not two and a position (without
# P.dmap: the two integrals apart). The dual numbers' tag is the closure's, whose type holds P's, as
# ForwardDiff.derivative makes it: a dmap that differentiates the patch map itself nests its own tags inside ours, and
# ForwardDiff orders tags by the count they get when first compiled, so ours must be compiled with P's type, before
# those (a tag of _curved_step_nd alone was compiled into the package image by the precompile workload, its count fixed
# there, and a fresh session's first nested tag then got a smaller count: "Cannot determine ordering of Dual tags").
# The normal is plain Float64 and the values and partials are taken with our tag (ForwardDiff.value/partials(Tg, ·)):
# a dual of another tag in them is a MethodError or ForwardDiff's DualMismatchError, never a silent zero or another
# perturbation's derivative (Task 5.1 review)
function _curved_step_nd(P, c::NTuple{2, Float64}, Δ::NTuple{2, Float64}, n::NTuple{3, Float64})
    P.dmap === nothing && return _curved_step(P, c, Δ), _curved_nd_hess(P, c, Δ, n)
    du, dv = Δ
    s1 = s2 = s3 = s = 0.0
    (du == 0 && dv == 0) && return (s1, s2, s3), s
    λ = hypot(du, dv)
    t, w = _DIFF_GL[λ < 1e-4 ? 2 : λ < 1e-2 ? 4 : λ < 0.1 ? 8 : 16]
    tangents = τ -> P.dmap(c[1] + τ * du, c[2] + τ * dv)
    Tg = typeof(ForwardDiff.Tag(tangents, Float64))
    for q in eachindex(t)
        σ = (1 + t[q]) / 2
        seed = ForwardDiff.Dual{Tg}(σ, 1.0)
        yu, yv = tangents(seed)
        nd = ForwardDiff.partials(Tg, _dot3(n, yu) * du + _dot3(n, yv) * dv, 1)
        if !isfinite(nd)
            # Apply the same pole recovery to a path sample, preserving its AD seed.
            u = c[1] + seed * du + _pole_offset(c[1] + σ * du)
            v = c[2] + seed * dv + _pole_offset(c[2] + σ * dv)
            yu, yv = P.dmap(u, v)
            nd = ForwardDiff.partials(Tg, _dot3(n, yu) * du + _dot3(n, yv) * dv, 1)
        end
        g1 = yu[1] * du + yv[1] * dv; g2 = yu[2] * du + yv[2] * dv; g3 = yu[3] * du + yv[3] * dv
        wq = w[q] / 2
        s1 += wq * ForwardDiff.value(Tg, g1); s2 += wq * ForwardDiff.value(Tg, g2); s3 += wq * ForwardDiff.value(Tg, g3)
        s += wq * (1 - σ) * nd
    end
    return (s1, s2, s3), s
end

# n·y''(σ) for y(σ) = y(c + σΔ)
function _curved_nd2(P, c, Δ, n, σ)
    if P.dmap === nothing
        ny = t -> _dot3(n, P.lmap(c[1] + t * Δ[1], c[2] + t * Δ[2]))
        return ForwardDiff.derivative(s -> ForwardDiff.derivative(ny, s), σ)
    end
    return ForwardDiff.derivative(σ) do t
        yu, yv = P.dmap(c[1] + t * Δ[1], c[2] + t * Δ[2])
        _dot3(n, yu) * Δ[1] + _dot3(n, yv) * Δ[2]
    end
end

# The second-derivative n·(x - y) drops n·y'(0): a Dᵀ target on the panel at c must have its normal n there to
# rounding (a tilt of 1e-13 moves the innermost lens Dᵀ self row by 1.6e-12 of max|row|). An ArgumentError (`who`
# names the caller) when |n·y_u| or |n·y_v| exceeds 1e-14 × |n| |y_u| or |n| |y_v|
function _curved_check_normal(P, c::NTuple{2, Float64}, n, who::AbstractString; target::Union{Nothing, Int} = nothing)
    yu, yv = _tangents(P, c[1], c[2])
    abs(_dot3(n, yu)) <= 1e-14 * _norm3(n) * _norm3(yu) && abs(_dot3(n, yv)) <= 1e-14 * _norm3(n) * _norm3(yv) ||
        _curved_normal_error(who, target, c)
    return nothing
end

@noinline function _curved_normal_error(who, target, c)
    context = target === nothing ? who : "$who (target $target on the panel)"
    throw(ArgumentError("$context: n is not the normal of the panel at $c"))
end
