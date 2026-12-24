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

# Use both sides of an internal segment break, in either parameter.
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
function _curved_self_rects!(rects, P, chart, u, v, ucells, vcells, Lu, Lv)
    bounds(a, b, x, h) = begin
        j = min(floor((x - a) / (b - a) / h), inv(h) - 1)
        (_curved_dyadic_cut(a, b, max(0.0, (j - 1) * h)),
         _curved_dyadic_cut(a, b, min(1.0, (j + 2) * h)))
    end
    widths(rule, cells, L) = map(length(cells) == 1 ? (first(cells),) : (first(cells), last(cells))) do k
        a, b = rule.segs[k]
        (b - a) * L
    end
    wu, wv = widths(P.ru, ucells, Lu), widths(P.rv, vcells, Lv)
    hu, hv = map(one, wu), map(one, wv)
    while min(hu..., hv...) >= eps()
        U, V = hu .* wu, hv .* wv
        if maximum(U) > CURVED_SELF_ASPECT * minimum(V)
            hu = map((h, w) -> w > CURVED_SELF_ASPECT * minimum(V) ? h / 2 : h, hu, U)
        elseif maximum(V) > CURVED_SELF_ASPECT * minimum(U)
            hv = map((h, w) -> w > CURVED_SELF_ASPECT * minimum(U) ? h / 2 : h, hv, V)
        else
            empty!(rects)
            for (j, l) in enumerate(vcells), (i, k) in enumerate(ucells)
                s, t = bounds(P.ru.segs[k]..., u, hu[i])
                a, b = bounds(P.rv.segs[l]..., v, hv[j])
                push!(rects, (s, t, a, b))
            end
            a, b = first(rects)[3], last(rects)[4]
            affine = all(Iterators.product((first(rects)[1], last(rects)[2]), (a, b))) do (s, t)
                A, B = map(_norm3, _copy_tangents(chart, s, t))
                Lu / CURVED_SELF_METRIC <= A <= Lu * CURVED_SELF_METRIC &&
                    Lv / CURVED_SELF_METRIC <= B <= Lv * CURVED_SELF_METRIC
            end
            affine && return rects
            hu = hu ./ 2
            hv = hv ./ 2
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

# At the upper endpoint of the weighted segment, map x = b*s^8. The
# weights absorb the Jacobian and x^pw. Keep offsets from b factored.
function _curved_stretch!(offsets, w, b, pw)
    power = CURVED_SELF_WEIGHTED_POWER
    weight = power * b^pw
    exponent = power * (1 + pw) - 1
    @inbounds for j in eachindex(offsets)
        s = 1 + offsets[j] / b
        s2 = s * s
        offsets[j] *= (1 + s) * (1 + s2) * (1 + s2 * s2)
        w[j] *= weight * s^exponent
    end
end

function _curved_polar_row!(row, ws, work, kind, n, c, G, rect, ku, kv, nρ)
    pu, pv = ws.P.ru.pw, ws.P.rv.pw
    a = _curved_self_weighted(rect[1], pu) ? CURVED_SELF_WEIGHTED_POWER : 1
    b = _curved_self_weighted(rect[3], pv) ? CURVED_SELF_WEIGHTED_POWER : 1
    metric = (a^2 * G[1], a * b * G[2], b^2 * G[3])
    du, dv, w = _duffy_rule!(work.du, work.dv, work.w, c, rect, metric, nρ, CURVED_SELF_NSIDE, work.counts)
    if a > 1
        _curved_stretch!(du, w, rect[2], pu)
        pu = 0.0
    end
    if b > 1
        _curved_stretch!(dv, w, rect[4], pv)
        pv = 0.0
    end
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
            _curved_radial_basis!(Lv, work, P.rv, kv, c[2], v, pv, nρ)
            _curved_self_basis!(Lu, work.basis_points, work.basis_denom, P.ru, ku, c[1], u, pu)
        else
            _copy_polar_triangle!(D, Yu, Yv, copy, c[1], c[2], u, v, nρ, radial, work.center, work.along, tmp, false)
            _curved_radial_basis!(Lu, work, P.ru, ku, c[1], u, pu, nρ)
            _curved_self_basis!(Lv, work.basis_points, work.basis_denom, P.rv, kv, c[2], v, pv)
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
    mz = size(Lv, 2)
    vblock = view(P.rv.P, ((kv - 1) * mz + 1):(kv * mz), :)
    mul!(work.basis_tmp, work.fine_row, vblock)
    mul!(row, transpose(block), work.basis_tmp)
    return nothing
end

function _curved_self_row!(rows, ws, kind, x, on, η, maxdepth)
    P = ws.P
    u0, v0 = on
    (0 <= u0 <= 1 && 0 <= v0 <= 1) || throw(ArgumentError("gcq_curved_row: `on` must lie in [0, 1]², got $on"))
    _gcq_check_segments(P, on, "gcq_curved_row", "the target")
    _norm3(x .- curved_lpoint(P, u0, v0)) <= _gcq_on_tol(ws.diam) ||
        throw(ArgumentError("gcq_curved_row: x is not the point of the panel at `on`"))

    u, ucells = _curved_self_segments(P.ru, u0)
    v, vcells = _curved_self_segments(P.rv, v0)
    yu, yv = _copy_tangents(ws.copy, u, v)
    G = (_dot3(yu, yu), _dot3(yu, yv), _dot3(yv, yv))
    normal = _cross3(yu, yv)
    normal = ((P.flip ? -1.0 : 1.0) / _norm3(normal)) .* normal
    nz_u, nz_v = length(P.ru.z0), length(P.rv.z0)
    # Along a ray the tensor basis has degree at most nz_u + nz_v − 2, and nρ GL points are exact to degree 2nρ − 1.
    # The +11 keeps p12 at 24 radial points for both 12×12 GL and 14×12 GCQ edge panels.
    nρ = max(CURVED_SELF_NRHO, cld(nz_u + nz_v, 2) + 11)
    work = ws.self
    if work === nothing
        work = ws.self = _CurvedSelfWS(ws, nρ)
    end
    rects = _curved_self_rects!(work.rects, P, ws.copy, u, v, ucells, vcells, sqrt(G[1]), sqrt(G[3]))
    for ((k, l), rect) in zip(Iterators.product(ucells, vcells), rects)
        _curved_polar_row!(ws.row, ws, work, kind, normal, (u, v), G, rect, k, l, nρ)
        _curved_add_row!(rows, 1, ws.row)
    end
    exclusion = (first(rects)[1], last(rects)[2], first(rects)[3], last(rects)[4])
    exclusion == (0.0, 1.0, 0.0, 1.0) ||
        _curved_walk!(rows, ws, kind, (x,), (normal,), η, maxdepth; self_target = (u, v), exclusion)
    return nothing
end
