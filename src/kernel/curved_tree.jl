# This box order and admission ratio resolved the measured cross rows at the lowest tested build cost.
const CURVED_NEAR_Q = 24
# This separation ratio balances box count against quadrature error at order 24.
const CURVED_NEAR_ETA = 1.5
# Sixty levels cover dyadic refinement down to the resolution of Float64 panel coordinates.
const CURVED_NEAR_MAXDEPTH = 60
# Enlarge the sampled ball to allow for chart curvature between samples.
const CURVED_BALL_MARGIN = 0.05

struct _CurvedBox
    rect::NTuple{4, Float64}
    u::Vector{Float64}
    v::Vector{Float64}
    Y::Array{Float64, 3}
    JW::Matrix{Float64}
    center::NTuple{3, Float64}
    radius::Float64
    lengths::NTuple{2, Float64}
    Mu::Matrix{Float64}
    Mv::Matrix{Float64}
end

struct _CurvedVisit
    rect::NTuple{4, Float64}
    targets::UnitRange{Int}
end

# Include the two endpoints and midpoint in each direction for the ball and split.
struct _CurvedBoxGrid
    u::Vector{Float64}
    v::Vector{Float64}
    Y::Array{Float64, 3}
    Yu::Array{Float64, 3}
    Yv::Array{Float64, 3}
    work::_CopyGridWS
end

function _CurvedBoxGrid(copy, Q)
    n = Q + 3
    return _CurvedBoxGrid(zeros(n), zeros(n), zeros(3, n, n), zeros(3, n, n),
                          zeros(3, n, n), _CopyGridWS(copy, n, n))
end

# A workspace belongs to one source panel and one task. Each level uses a flat
# target buffer: siblings read the same range of indices rejected by their parent.
mutable struct _CurvedNearWS{P <: CurvedPanel}
    P::P
    copy::_ChartCopy
    Q::Int
    η::Float64
    maxdepth::Int
    diam::Float64
    boxes::Dict{NTuple{4, Float64}, _CurvedBox}
    spare::Vector{_CurvedBox}
    moments::Dict{Tuple{Int, Float64, Float64}, Matrix{Float64}}
    caps::Int
    nboxes::Int
    nodes::Vector{Float64}
    grid::_CurvedBoxGrid
    moment_work::NTuple{2, _CurvedMomentWS}
    visits::NTuple{2, Vector{_CurvedVisit}}
    targets::NTuple{2, Vector{Int}}
    G::Matrix{Float64}
    tmp::Matrix{Float64}
    row::Matrix{Float64}
    self::Union{Nothing, _CurvedSelfWS}
end

function _CurvedNearWS(P::CurvedPanel, copy::_ChartCopy = _chart_copy(P);
                       Q = CURVED_NEAR_Q, η = CURVED_NEAR_ETA, maxdepth = CURVED_NEAR_MAXDEPTH,
                       previous = nothing)
    nodes, weights = gausslegendre(Q)
    bw = gl_barycentric_weights(nodes, weights)
    nu, nv = length(P.ru.x), length(P.rv.x)
    # Take over the retired workspace's buffers to avoid reallocating them across panels.
    spare = if previous === nothing || previous.Q != Q
        _CurvedBox[]
    else
        append!(previous.spare, values(previous.boxes))
    end
    return _CurvedNearWS(P, copy, Q, Float64(η), maxdepth, _gcq_curved_diam(P),
                         Dict{NTuple{4, Float64}, _CurvedBox}(), spare,
                         Dict{Tuple{Int, Float64, Float64}, Matrix{Float64}}(), 0, 0, nodes,
                         _CurvedBoxGrid(copy, Q), (_CurvedMomentWS(P.ru, nodes, bw), _CurvedMomentWS(P.rv, nodes, bw)),
                         (_CurvedVisit[], _CurvedVisit[]), (Int[], Int[]),
                         zeros(Q, Q), zeros(Q, nv), zeros(nu, nv), nothing)
end

@inline _curved_grid_point(Y, i, j) = @inbounds (Y[1, i, j], Y[2, i, j], Y[3, i, j])

function _curved_box_geometry!(Y, JW, grid, copy, u, v, rect)
    ua, ub, va, vb = rect
    Q = length(u)
    a, m, b = Q + 1, Q + 2, Q + 3
    copyto!(grid.u, u)
    copyto!(grid.v, v)
    grid.u[a], grid.u[m], grid.u[b] = ua, (ua + ub) / 2, ub
    grid.v[a], grid.v[m], grid.v[b] = va, (va + vb) / 2, vb
    _copy_grid!(grid.Y, grid.Yu, grid.Yv, copy, grid.u, grid.v, grid.work)
    center = _curved_grid_point(grid.Y, m, m)
    yu, yv = _curved_grid_point(grid.Yu, m, m), _curved_grid_point(grid.Yv, m, m)
    lengths = (_norm3(yu) * (ub - ua), _norm3(yv) * (vb - va))
    radius2 = 0.0
    @inbounds for j in eachindex(v), i in eachindex(u)
        y = _curved_grid_point(grid.Y, i, j)
        Y[1, i, j], Y[2, i, j], Y[3, i, j] = y
        yu, yv = _curved_grid_point(grid.Yu, i, j), _curved_grid_point(grid.Yv, i, j)
        JW[i, j] = _norm3(_cross3(yu, yv))
        d = y .- center
        radius2 = max(radius2, _dot3(d, d))
    end
    for j in a:b, i in a:b
        d = _curved_grid_point(grid.Y, i, j) .- center
        radius2 = max(radius2, _dot3(d, d))
    end
    return center, (1 + CURVED_BALL_MARGIN) * sqrt(radius2), lengths
end

function _curved_box!(ws, rect)
    return get!(ws.boxes, rect) do
        P = ws.P
        ua, ub, va, vb = rect
        if isempty(ws.spare)
            u = Vector{Float64}(undef, ws.Q)
            v = similar(u)
            Y = Array{Float64}(undef, 3, ws.Q, ws.Q)
            JW = Matrix{Float64}(undef, ws.Q, ws.Q)
        else
            (; u, v, Y, JW) = pop!(ws.spare)
        end
        u .= ua .+ ((ub - ua) / 2) .* (1 .+ ws.nodes)
        v .= va .+ ((vb - va) / 2) .* (1 .+ ws.nodes)
        center, radius, lengths = _curved_box_geometry!(Y, JW, ws.grid, ws.copy, u, v, rect)
        Mu = get!(() -> _curved_moments(P.ru, ua, ub, ws.moment_work[1]), ws.moments, (1, ua, ub))
        Mv = get!(() -> _curved_moments(P.rv, va, vb, ws.moment_work[2]), ws.moments, (2, va, vb))
        _CurvedBox(rect, u, v, Y, JW, center, radius, lengths, Mu, Mv)
    end
end

# Prefer the fine-segment break closest to the midpoint, strictly inside the box.
function _curved_cut(rule, a, b)
    mid = _curved_midpoint(a, b)
    cut, dist = mid, Inf
    for (s, _) in rule.segs
        d = abs(s - mid)
        if a < s < b && d < dist
            cut, dist = s, d
        end
    end
    return cut
end

# The walk and the self region must form identical midpoints for their cuts to align.
_curved_midpoint(a, b) = (a + b) / 2

function _curved_dyadic_cut(a, b, t)
    t == 0 && return a
    t == 1 && return b
    mid = _curved_midpoint(a, b)
    t == 0.5 && return mid
    return t < 0.5 ? _curved_dyadic_cut(a, mid, 2t) : _curved_dyadic_cut(mid, b, 2t - 1)
end

# Leave eight ulps of room so rounded cuts can still make progress.
_curved_can_halve(a, b) = b - a > 8 * max(eps(a), eps(b))

function _curved_split!(visits, P, box, targets)
    ua, ub, va, vb = box.rect
    Lu, Lv = box.lengths
    um = Lu < Lv / 2 ? ub : _curved_cut(P.ru, ua, ub)
    vm = Lv < Lu / 2 ? vb : _curved_cut(P.rv, va, vb)
    us = um == ub ? ((ua, ub),) : ((ua, um), (um, ub))
    vs = vm == vb ? ((va, vb),) : ((va, vm), (vm, vb))
    for (a, b) in us, (c, d) in vs
        push!(visits, _CurvedVisit((a, b, c, d), targets))
    end
    return nothing
end

function _curved_panel_rows(ws::_CurvedNearWS, kind::Symbol, X::AbstractVector{NTuple{3, Float64}},
                            N::Union{Nothing, AbstractVector{NTuple{3, Float64}}},
                            on::AbstractVector{NTuple{2, Float64}}; η = ws.η, maxdepth = ws.maxdepth)
    rows = Matrix{Float64}(undef, length(X), num_points(ws.P))
    return _curved_panel_rows!(rows, ws, kind, X, N, on; η, maxdepth)
end

function _curved_panel_rows!(rows::AbstractMatrix{Float64}, ws::_CurvedNearWS, kind::Symbol,
                             X::AbstractVector{NTuple{3, Float64}},
                             N::Union{Nothing, AbstractVector{NTuple{3, Float64}}},
                             on::AbstractVector{NTuple{2, Float64}}; η = ws.η, maxdepth = ws.maxdepth)
    kind === :dt || kind === :sl || throw(ArgumentError("kind must be :dt or :sl, got :$kind"))
    kind === :dt && (N === nothing || length(N) != length(X)) &&
        throw(ArgumentError("Dᵀ needs one normal per target"))
    length(on) == length(X) || throw(DimensionMismatch("expected one `on` entry per target"))
    size(rows) == (length(X), num_points(ws.P)) ||
        throw(DimensionMismatch("expected one output row per target and one column per panel node"))
    fill!(rows, 0.0)
    ws.caps = ws.nboxes = 0
    _curved_walk!(rows, ws, Val(kind), X, N, Float64(η), maxdepth; on)
    for (t, (x, uv)) in enumerate(zip(X, on))
        all(isnan, uv) && continue
        _curved_self_row!(view(rows, t:t, :), ws, Val(kind), x, uv, Float64(η), maxdepth)
    end
    return rows
end

function _curved_walk!(rows, ws, kind, X, N, η, maxdepth;
                       on = nothing, self_target = nothing, exclusion = nothing)
    current, next = ws.visits
    targets, rejected = ws.targets
    empty!(current)
    empty!(targets)
    for t in 1:length(X)
        (on === nothing || all(isnan, on[firstindex(on) + t - 1])) && push!(targets, t)
    end
    isempty(targets) && return nothing
    push!(current, _CurvedVisit((0.0, 1.0, 0.0, 1.0), 1:length(targets)))

    depth = 0
    while !isempty(current)
        empty!(next)
        empty!(rejected)
        for visit in current
            ua, ub, va, vb = visit.rect
            overlap = false
            if exclusion !== nothing
                a, b, c, d = exclusion
                a <= ua && ub <= b && c <= va && vb <= d && continue
                overlap = ua < b && a < ub && va < d && c < vb
            end
            box = _curved_box!(ws, visit.rect)
            if overlap
                # These cuts also define the exclusion, which must align even with a smaller user depth cap.
                depth >= CURVED_NEAR_MAXDEPTH && error("Curved box still overlaps the self region at depth $depth")
                start = length(rejected) + 1
                for j in visit.targets
                    push!(rejected, targets[j])
                end
                ws.nboxes += length(visit.targets)
                _curved_split!(next, ws.P, box, start:length(rejected))
                continue
            end
            cap = depth >= maxdepth || !_curved_can_halve(ua, ub) || !_curved_can_halve(va, vb)
            cap && (ws.caps += length(visit.targets))
            # Count a box visit for each target that reaches it.
            ws.nboxes += length(visit.targets)
            limit = (η * box.radius)^2
            first_rejected = length(rejected) + 1
            @inbounds for j in visit.targets
                t = targets[j]
                x = X[firstindex(X) + t - 1]
                d = x .- box.center
                if cap || _dot3(d, d) >= limit
                    n = kind isa Val{:dt} ? N[firstindex(N) + t - 1] : nothing
                    if self_target === nothing
                        _curved_kernel!(ws.G, box.Y, box.JW, kind, x, n)
                    else
                        work = ws.self::_CurvedSelfWS
                        _copy_grid_diff!(work.grid_diff, ws.copy, self_target..., box.u, box.v, work.grid_work)
                        _curved_kernel!(ws.G, work.grid_diff, box.JW, kind, (0.0, 0.0, 0.0), n)
                    end
                    _curved_add_box!(rows, t, ws, box)
                else
                    push!(rejected, t)
                end
            end
            if first_rejected <= length(rejected)
                _curved_split!(next, ws.P, box, first_rejected:length(rejected))
            end
        end
        current, next = next, current
        targets, rejected = rejected, targets
        depth += 1
    end
    return nothing
end

function _curved_kernel!(G, Y, JW, kind, x, n)
    @inbounds @simd for j in eachindex(G)
        dx = x[1] - Y[3j - 2]
        dy = x[2] - Y[3j - 1]
        dz = x[3] - Y[3j]
        G[j] = _curved_kernel(kind, dx, dy, dz, JW[j], n)
    end
    return G
end

@inline function _curved_kernel(::Val{kind}, dx, dy, dz, J, n) where {kind}
    r2 = dx * dx + dy * dy + dz * dz
    # A capped box can sample the target itself. Omit that singular sample.
    invr = ifelse(iszero(r2), 0.0, inv(sqrt(r2)))
    g = inv(4π) * J * invr
    if kind === :dt
        g *= (n[1] * dx + n[2] * dy + n[3] * dz) * (invr * invr)
    end
    return g
end

function _curved_add_box!(rows, t, ws, box)
    mul!(ws.tmp, ws.G, box.Mv)
    mul!(ws.row, transpose(box.Mu), ws.tmp)
    _curved_add_row!(rows, t, ws.row)
end

function _curved_add_row!(rows, t, row)
    # Panel nodes run fastest in v, whereas the contraction runs fastest in u.
    j = 0
    @inbounds for u in axes(row, 1), v in axes(row, 2)
        j += 1
        rows[t, j] += row[u, v]
    end
    return nothing
end
