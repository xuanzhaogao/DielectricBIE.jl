# Aspect 1.5 resolved the stretched-panel rows at modest build cost.
const CURVED_SELF_ASPECT = 1.5
# Refine until corner tangent lengths are within a factor of two of the target lengths.
const CURVED_SELF_METRIC = 2.0
# Rays crossing a whole curved segment need the higher radial order.
const CURVED_SELF_NRHO = 24
# Sides spanning a whole curved segment need the higher angular order.
const CURVED_SELF_NSIDE = 32
# The eighth-power map smooths the weighted density at the first segment endpoint.
const CURVED_SELF_WEIGHTED_POWER = 8

_curved_self_weighted(ua, pw) = iszero(ua) && !iszero(pw)

struct _CurvedSelfWS
    rects::Vector{NTuple{4, Float64}}
    du::Vector{Float64}
    dv::Vector{Float64}
    w::Vector{Float64}
    counts::Vector{Int}
    radial::Matrix{Float64}
    center::Vector{Float64}
    along::_CopyPointBasis
    tmp::Matrix{Float64}
    D::Matrix{Float64}
    Yu::Matrix{Float64}
    Yv::Matrix{Float64}
    Lu::Matrix{Float64}
    Lv::Matrix{Float64}
    basis_points::Vector{Float64}
    basis_denom::Vector{Float64}
    fine_row::Matrix{Float64}
    basis_tmp::Matrix{Float64}
    grid_work::_CopyGridDiffWS
    grid_diff::Array{Float64, 3}
end

function _CurvedSelfWS(ws, nρ)
    P = ws.P
    n, m, _ = size(ws.copy.A)
    degree_size = max(n, m)
    nz, mz = length(P.ru.z0), length(P.rv.z0)
    nside = CURVED_SELF_NSIDE
    N = 8 * nρ * nside
    du, dv, w = ntuple(_ -> sizehint!(Float64[], N), 3)
    return _CurvedSelfWS(sizehint!(NTuple{4, Float64}[], 2), du, dv, w, zeros(Int, 4),
                         zeros(3nρ + 1, degree_size), zeros(degree_size),
                         _CopyPointBasis(2nρ * nside, degree_size), zeros(3nρ + 1, degree_size),
                         zeros(N, 3), zeros(N, 3), zeros(N, 3), zeros(N, nz), zeros(N, mz), zeros(N), zeros(N),
                         zeros(nz, mz), zeros(nz, length(P.rv.x)),
                         _CopyGridDiffWS(ws.copy, ws.Q, ws.Q), zeros(3, ws.Q, ws.Q))
end

# Use both sides of an internal segment break, with a common v-interval.
function _curved_self_segments(ru, u)
    k = clamp(searchsortedlast(ru.segs, (u, Inf)), 1, length(ru.segs))
    a, b = ru.segs[k]
    # Four machine epsilons absorb rounding when locating a target at a segment break.
    k > 1 && abs(u - a) <= 4eps() && return a, (k - 1):k
    k < length(ru.segs) && abs(u - b) <= 4eps() && return b, k:(k + 1)
    return u, k:k
end

# Take the cell and its neighbours inside each segment, using the same midpoint cuts as the walk.
# Halve the longer physical cell side for aspect, then halve both sides if the corner tangents vary too much.
function _curved_self_rects!(rects, ru, chart, u, v, cells, Lu, Lv)
    bounds(a, b, x, h) = begin
        j = min(floor((x - a) / (b - a) / h), inv(h) - 1)
        (_curved_dyadic_cut(a, b, max(0.0, (j - 1) * h)),
         _curved_dyadic_cut(a, b, min(1.0, (j + 2) * h)))
    end
    segments = length(cells) == 1 ? (first(cells),) : (first(cells), last(cells))
    widths = map(segments) do k
        a, b = ru.segs[k]
        (b - a) * Lu
    end
    hu, hv = map(_ -> 1.0, widths), 1.0
    while min(hu..., hv) >= eps()
        U, V = hu .* widths, hv * Lv
        if maximum(U) > CURVED_SELF_ASPECT * V
            hu = map((h, w) -> w > CURVED_SELF_ASPECT * V ? h / 2 : h, hu, U)
        elseif V > CURVED_SELF_ASPECT * minimum(U)
            hv /= 2
        else
            a, b = bounds(0.0, 1.0, v, hv)
            empty!(rects)
            for (i, k) in enumerate(cells)
                s, t = bounds(ru.segs[k]..., u, hu[i])
                push!(rects, (s, t, a, b))
            end
            affine = all(Iterators.product((first(rects)[1], last(rects)[2]), (a, b))) do (s, t)
                A, B = map(_norm3, _copy_tangents(chart, s, t))
                Lu / CURVED_SELF_METRIC <= A <= Lu * CURVED_SELF_METRIC &&
                    Lv / CURVED_SELF_METRIC <= B <= Lv * CURVED_SELF_METRIC
            end
            affine && return rects
            hu = hu ./ 2
            hv /= 2
        end
    end
    error("Self region exceeds Float64 resolution")
end

function _curved_self_basis!(L, τ, denom, r, k, u0, offsets, pw)
    a, b = r.segs[k]
    @inbounds @simd for j in eachindex(offsets)
        τ[j] = 2 * ((u0 - a) + offsets[j]) / (b - a) - 1
        denom[j] = 0.0
    end
    @inbounds for i in axes(L, 2)
        zi, bw = r.z0[i], r.bw[i]
        @simd ivdep for j in eachindex(offsets)
            term = bw / (τ[j] - zi)
            L[j, i] = term
            denom[j] += term
        end
    end
    # Reuse τ to hold the weights after forming the barycentric terms.
    @inbounds for j in eachindex(offsets)
        weight = iszero(pw) ? 1.0 : (u0 + offsets[j])^pw
        τ[j] = weight
        denom[j] = weight / denom[j]
    end
    # At an exact node, only that node's term is infinite. Its normalized value is one.
    @inbounds for i in axes(L, 2)
        @simd ivdep for j in eachindex(offsets)
            term = L[j, i]
            L[j, i] = ifelse(isinf(term), τ[j], term * denom[j])
        end
    end
    return nothing
end

function _curved_radial_basis!(L, work, r, k, u0, offsets, pw, nρ)
    _curved_self_basis!(view(L, 1:nρ, :), work.basis_points, work.basis_denom,
                        r, k, u0, view(offsets, 1:nρ), pw)
    @inbounds for i in axes(L, 2), base in nρ:nρ:size(L, 1)-1
        @simd for j in 1:nρ
            L[base + j, i] = L[j, i]
        end
    end
    return nothing
end

function _curved_polar_rule!(work, c, G, rect, nρ, pw, weighted)
    nside = CURVED_SELF_NSIDE
    if weighted
        # At the first break, parameterize the weighted segment by u = b*s^8.
        # The polar rule then integrates a density with factor s^(8(1+pw)-1).
        power = CURVED_SELF_WEIGHTED_POWER
        metric = (power^2 * G[1], power * G[2], G[3])
        du, dv, w = _duffy_rule!(work.du, work.dv, work.w, c, rect, metric, nρ, nside, work.counts)
        b = rect[2]
        weight = power * b^pw
        exponent = power * (1 + pw) - 1
        @inbounds for j in eachindex(du)
            s = 1 + du[j] / b
            s2 = s * s
            du[j] *= (1 + s) * (1 + s2) * (1 + s2 * s2)
            w[j] *= weight * s^exponent
        end
        return du, dv, w, 0.0
    end
    du, dv, w = _duffy_rule!(work.du, work.dv, work.w, c, rect, G, nρ, nside, work.counts)
    return du, dv, w, pw
end

function _curved_polar_row!(row, ws, work, kind, n, c, G, rect, ku, nρ, weighted)
    du, dv, w, pw = _curved_polar_rule!(work, c, G, rect, nρ, ws.P.ru.pw, weighted)
    copy, P = ws.copy, ws.P
    radial = view(work.radial, 1:3nρ+1, :)
    tmp = view(work.tmp, 1:3nρ+1, :)
    first = 1
    for (i, count) in enumerate(work.counts)
        count == 0 && continue
        I = first:(first + count - 1)
        D, Yu, Yv = view(work.D, I, :), view(work.Yu, I, :), view(work.Yv, I, :)
        Lu, Lv = view(work.Lu, I, :), view(work.Lv, I, :)
        u, v = view(du, I), view(dv, I)
        if isodd(i)
            _copy_polar_triangle!(D, Yv, Yu, copy, c[2], c[1], v, u, nρ, radial, work.center, work.along, tmp, true)
            _curved_radial_basis!(Lv, work, P.rv, 1, c[2], v, 0.0, nρ)
            _curved_self_basis!(Lu, work.basis_points, work.basis_denom, P.ru, ku, c[1], u, pw)
        else
            _copy_polar_triangle!(D, Yu, Yv, copy, c[1], c[2], u, v, nρ, radial, work.center, work.along, tmp, false)
            _curved_radial_basis!(Lu, work, P.ru, ku, c[1], u, pw, nρ)
            _curved_self_basis!(Lv, work.basis_points, work.basis_denom, P.rv, 1, c[2], v, 0.0)
        end
        first += count
    end
    I = eachindex(w)
    Lu, Lv = view(work.Lu, I, :), view(work.Lv, I, :)
    @inbounds @simd for j in I
        yu = ntuple(k -> copy.du[k] + work.Yu[j, k], Val(3))
        yv = ntuple(k -> copy.dv[k] + work.Yv[j, k], Val(3))
        d = ntuple(k -> -((du[j] * copy.du[k] + dv[j] * copy.dv[k]) + work.D[j, k]), Val(3))
        w[j] *= _curved_kernel(kind, d..., _norm3(_cross3(yu, yv)), n)
    end
    @inbounds for i in axes(Lu, 2)
        @simd for j in I
            Lu[j, i] *= w[j]
        end
    end
    # Contract at the segment's fine nodes, then map to the panel's density basis.
    mul!(work.fine_row, transpose(Lu), Lv)
    nz = size(Lu, 2)
    block = view(P.ru.P, ((ku - 1) * nz + 1):(ku * nz), :)
    mul!(work.basis_tmp, work.fine_row, P.rv.P)
    mul!(row, transpose(block), work.basis_tmp)
    return nothing
end

function _curved_self_row!(rows, ws, kind, x, on, η, maxdepth)
    P = ws.P
    u0, v = on
    (0 <= u0 <= 1 && 0 <= v <= 1) || throw(ArgumentError("gcq_curved_row: `on` must lie in [0, 1]², got $on"))
    _gcq_check_vrule(P, "gcq_curved_row")
    _gcq_check_edge_segment(P.ru, u0, "gcq_curved_row", "the target")
    _norm3(x .- curved_lpoint(P, u0, v)) <= _gcq_on_tol(ws.diam) ||
        throw(ArgumentError("gcq_curved_row: x is not the point of the panel at `on`"))

    u, cells = _curved_self_segments(P.ru, u0)
    yu, yv = _copy_tangents(ws.copy, u, v)
    G = (_dot3(yu, yu), _dot3(yu, yv), _dot3(yv, yv))
    normal = _cross3(yu, yv)
    normal = ((P.flip ? -1.0 : 1.0) / _norm3(normal)) .* normal
    nz_u, nz_v = length(P.ru.z0), length(P.rv.z0)
    nρ = if is_gl_panel(P)
        # Along a ray the tensor basis has degree nz_u + nz_v − 2, and GL with nρ points is exact to 2nρ − 1.
        max(CURVED_SELF_NRHO, cld(nz_u + nz_v, 2) + 12)
    else
        # Keep the established order on GCQ panels, where each polar rectangle lies inside one fine segment.
        max(CURVED_SELF_NRHO, max(nz_u, nz_v) + 4)
    end
    work = ws.self
    if work === nothing
        work = ws.self = _CurvedSelfWS(ws, nρ)
    end
    rects = _curved_self_rects!(work.rects, P.ru, ws.copy, u, v, cells, sqrt(G[1]), sqrt(G[3]))
    for (k, rect) in zip(cells, rects)
        weighted = _curved_self_weighted(rect[1], P.ru.pw)
        _curved_polar_row!(ws.row, ws, work, kind, normal, (u, v), G, rect, k, nρ, weighted)
        _curved_add_row!(rows, 1, ws.row)
    end
    exclusion = (first(rects)[1], last(rects)[2], first(rects)[3], first(rects)[4])
    exclusion == (0.0, 1.0, 0.0, 1.0) ||
        _curved_walk!(rows, ws, kind, (x,), (normal,), η, maxdepth; self_target = (u, v), exclusion)
    return nothing
end
