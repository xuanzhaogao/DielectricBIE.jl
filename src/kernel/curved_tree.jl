const CURVED_NEAR_Q = 16
const CURVED_NEAR_ETA = 3.0
const CURVED_NEAR_MAXDEPTH = 60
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
end

function _CurvedNearWS(P::CurvedPanel; Q = CURVED_NEAR_Q, η = CURVED_NEAR_ETA, maxdepth = CURVED_NEAR_MAXDEPTH)
    copy = _chart_copy(P)
    if copy.err > 1e-13
        @warn "Curved panel chart copy exceeds the relative error budget" err = copy.err maxlog = 1
    end
    nodes, weights = gausslegendre(Q)
    bw = gl_barycentric_weights(nodes, weights)
    nu, nv = length(P.ru.x), length(P.rv.x)
    return _CurvedNearWS(P, copy, Q, Float64(η), maxdepth, _gcq_curved_diam(P),
                         Dict{NTuple{4, Float64}, _CurvedBox}(),
                         Dict{Tuple{Int, Float64, Float64}, Matrix{Float64}}(), 0, 0, nodes,
                         _CurvedBoxGrid(copy, Q), (_CurvedMomentWS(P.ru, nodes, bw), _CurvedMomentWS(P.rv, nodes, bw)),
                         (_CurvedVisit[], _CurvedVisit[]), (Int[], Int[]),
                         zeros(Q, Q), zeros(Q, nv), zeros(nu, nv))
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
        u = ua .+ ((ub - ua) / 2) .* (1 .+ ws.nodes)
        v = va .+ ((vb - va) / 2) .* (1 .+ ws.nodes)
        Y = Array{Float64}(undef, 3, ws.Q, ws.Q)
        JW = Matrix{Float64}(undef, ws.Q, ws.Q)
        center, radius, lengths = _curved_box_geometry!(Y, JW, ws.grid, ws.copy, u, v, rect)
        Mu = get!(() -> _curved_moments(P.ru, ua, ub, ws.moment_work[1]), ws.moments, (1, ua, ub))
        Mv = get!(() -> _curved_moments(P.rv, va, vb, ws.moment_work[2]), ws.moments, (2, va, vb))
        _CurvedBox(rect, u, v, Y, JW, center, radius, lengths, Mu, Mv)
    end
end

# Prefer the fine-segment break closest to the midpoint, strictly inside the box.
function _curved_cut(rule, a, b)
    mid = (a + b) / 2
    cut, dist = mid, Inf
    for (s, _) in rule.segs
        d = abs(s - mid)
        if a < s < b && d < dist
            cut, dist = s, d
        end
    end
    return cut
end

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
    kind === :dt || kind === :sl || throw(ArgumentError("kind must be :dt or :sl, got :$kind"))
    kind === :dt && (N === nothing || length(N) != length(X)) &&
        throw(ArgumentError("Dᵀ needs one normal per target"))
    length(on) == length(X) || throw(DimensionMismatch("expected one `on` entry per target"))
    all(uv -> all(isnan, uv), on) || throw(ArgumentError("on-panel rows: Task 5"))
    rows = zeros(length(X), num_points(ws.P))
    ws.caps = ws.nboxes = 0
    isempty(X) || _curved_walk!(rows, ws, Val(kind), X, N, Float64(η), maxdepth)
    return rows
end

function _curved_walk!(rows, ws, kind, X, N, η, maxdepth)
    current, next = ws.visits
    targets, rejected = ws.targets
    empty!(current)
    resize!(targets, length(X))
    for i in eachindex(targets)
        targets[i] = i
    end
    push!(current, _CurvedVisit((0.0, 1.0, 0.0, 1.0), 1:length(X)))

    depth = 0
    while !isempty(current)
        empty!(next)
        empty!(rejected)
        for visit in current
            box = _curved_box!(ws, visit.rect)
            ua, ub, va, vb = box.rect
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
                    _curved_add_row!(rows, t, ws, box, kind, x, n)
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
    return rows
end

function _curved_kernel!(G, box, ::Val{kind}, x, n) where {kind}
    Y, JW = box.Y, box.JW
    @inbounds @simd for j in eachindex(G)
        dx = x[1] - Y[3j - 2]
        dy = x[2] - Y[3j - 1]
        dz = x[3] - Y[3j]
        r2 = dx * dx + dy * dy + dz * dz
        # A capped box can sample the target itself. Omit that singular sample.
        invr = ifelse(iszero(r2), 0.0, inv(sqrt(r2)))
        g = inv(4π) * JW[j] * invr
        if kind === :dt
            g *= (n[1] * dx + n[2] * dy + n[3] * dz) * (invr * invr)
        end
        G[j] = g
    end
    return G
end

function _curved_add_row!(rows, t, ws, box, kind, x, n)
    _curved_kernel!(ws.G, box, kind, x, n)
    mul!(ws.tmp, ws.G, box.Mv)
    mul!(ws.row, transpose(box.Mu), ws.tmp)
    # Panel nodes run fastest in v, whereas the contraction runs fastest in u.
    j = 0
    @inbounds for u in axes(ws.row, 1), v in axes(ws.row, 2)
        j += 1
        rows[t, j] += ws.row[u, v]
    end
    return nothing
end
