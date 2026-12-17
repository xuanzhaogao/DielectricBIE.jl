# Streams own mutable workspaces and share read-only quadrature rules from
# their source. The builder still selects the lists, places chart contacts
# and subtracts the node rule.
const _CURVED_BATCH_STREAM_ROWS = 8192
const _CURVED_GL_STREAM_POINTS = 12_000_000
const _CURVED_GCQ_STREAM_POINTS = 24_000_000
const _CURVED_GCQ_OWN_STREAM_POINTS = 12_000_000
const _CurvedStreamView = SubArray{Int, 1, Vector{Int}, Tuple{UnitRange{Int}}, true}
const _CurvedBatchItem = Tuple{Int, Union{Vector{Int}, _CurvedStreamView}, Bool, Symbol, Int}

const _CurvedBatchCounts = NamedTuple{
    (:gl_near_rows, :gcq_near_rows, :unresolved_offset, :unplaced_foot), NTuple{4, Int}}
const _EMPTY_CURVED_BATCH = _CurvedBatchCounts((0, 0, 0, 0))

function _push_curved_streams!(cost::F, items, k, indices, kind, own, width, budget) where F
    isempty(indices) && return nothing
    indices = indices isa Vector{Int} ? indices : collect(Int, indices)
    start = firstindex(indices)
    points = 0
    for i in eachindex(indices)
        next = cost(indices[i])
        if i > start && (i - start == width || points + next > budget)
            push!(items, (k, view(indices, start:i-1), own, kind, points))
            start = i
            points = 0
        end
        points += next
    end
    rows = start == firstindex(indices) ? indices : view(indices, start:lastindex(indices))
    push!(items, (k, rows, own, kind, points))
    return nothing
end

_curved_batch_kind(::_AffineGeom) = :noncurved
function _curved_batch_kind(g::_CurvedGeom)
    s = g.surrogate
    s === nothing && return :unresolved_fit
    _curved_surrogate_has_collapsed_edge(s) && return :collapsed_edge
    _supports_curved_stencils(g) && return :gl
    P = g.P
    is_gcq(P.ru) && length(P.rv.segs) == 1 && P.rv.pw == 0 && return :gcq
    return :unsupported_rule
end

mutable struct _CurvedPlacementCounts
    rows::Int
    cap_hits::Int
    stagnations::Int
    audited::Int
    non_global::Int
    reanchored_caps::Int
end

_CurvedPlacementCounts() = _CurvedPlacementCounts(0, 0, 0, 0, 0, 0)

@inline function _recorded_curved_point(P, x, placement, audit, iterations)
    u, v, distance, w, capped, stagnated = _curved_target_status(P, NTuple{3, Float64}(x), iterations)
    if placement !== nothing
        placement.rows += 1
        placement.cap_hits += capped
        placement.stagnations += stagnated
        if audit !== nothing
            status = capped ? :cap : stagnated ? :stagnated : :converged
            args = (P, x, (u, v), distance)
            result = applicable(audit, args..., status) ? audit(args..., status) : audit(args...)
            if result !== nothing
                placement.audited += 1
                placement.non_global += !result
            end
        end
    end
    return u, v, w, capped
end

function _curved_placement_summary(counts, tier)
    return (;
        rows = sum(c -> getproperty(c, tier).rows, counts; init = 0),
        cap_hits = sum(c -> getproperty(c, tier).cap_hits, counts; init = 0),
        stagnations = sum(c -> getproperty(c, tier).stagnations, counts; init = 0),
        audited = sum(c -> getproperty(c, tier).audited, counts; init = 0),
        non_global = sum(c -> getproperty(c, tier).non_global, counts; init = 0))
end

function _curved_batch_summary(state, plan, targets)
    gl = gcq = unresolved_offset = unplaced_foot = 0
    noncurved = unresolved_fit = collapsed_edge = unsupported_rule = 0
    for (k, kind) in enumerate(state.kinds)
        if kind === :gl || kind === :gcq
            c = state.counts[k]
            gl += c.gl_near_rows
            gcq += c.gcq_near_rows
            unresolved_offset += c.unresolved_offset
            unplaced_foot += c.unplaced_foot
        else
            n = plan.exact == plan.gated == 0 ? length(targets[k].cell) : count(==((0, 0)), plan.src[k])
            kind === :noncurved && (noncurved += n)
            kind === :unresolved_fit && (unresolved_fit += n)
            kind === :collapsed_edge && (collapsed_edge += n)
            kind === :unsupported_rule && (unsupported_rule += n)
        end
    end
    batch_walk = (; noncurved, unresolved_fit, collapsed_edge, unsupported_rule, unresolved_offset, unplaced_foot)
    return (; gl_near_rows = gl, gcq_near_rows = gcq, batch_walk,
            batch_streams = sum(state.streams), batch_max_stream_rows = maximum(state.max_stream_rows; init = 0),
            batch_max_stream_points = maximum(state.max_stream_points; init = 0))
end

@enum _CurvedBatchPlacement::UInt8 begin
    _BATCH_PLACED
    _BATCH_UNRESOLVED_OFFSET
    _BATCH_UNPLACED_FOOT
end

@inline function _curved_batch_target(g::G, T::Targets, t::Int, kernel::Val{K}) where {G <: _CurvedGeom, Targets <: _NearTargets, K}
    s, P = g.surrogate, g.P
    c = (T.ur[t], T.vr[t])
    w = _curved_gl_offset(T, t)
    n = K === :dt ? _near_nrm(T.nrm, t) : (0.0, 0.0, 0.0)
    on_chart = T.cell[t] != (0, 0)
    if on_chart
        if K === :dt
            _curved_check_normal(P, c, n, "curved batch rows"; target = t)
        end
        return _curved_gl_prepared_target(c, w, n, true), _BATCH_PLACED
    end
    gap = _norm3(w)
    if iszero(gap) || (K === :dt && gap <= 64eps(Float64) * max(_norm3(s.anchor), s.diameter))
        return _CurvedGLNearTarget(c, w, n), _BATCH_UNRESOLVED_OFFSET
    end
    _, shift = _curved_gl_near_projected_step(s, c, w)
    if shift <= _curved_gl_near_foot_tolerance(s, gap)
        return _CurvedGLNearTarget(c, w, n), _BATCH_PLACED
    end

    # Repair an exact-chart foot that does not meet the surrogate's step
    # bound from the same placed point, keeping the small offset
    # through the conversion to the surrogate's anchor frame.
    parts = map(_two_sum, Tuple(_curved_surrogate_value(s, c)), w)
    foot = _curved_gl_near_physical_target(s, map(first, parts), map(last, parts), n).c
    # Use the search's parameters and transport the original offset by a
    # stable displacement. Subtracting two absolute chart values can lose
    # the normal component in a grazing Dᵀ row.
    step, _ = _curved_surrogate_step(s, c, foot .- c)
    target = _CurvedGLNearTarget(foot, w .- step, n)
    gap = _norm3(target.w)
    if iszero(gap) || (K === :dt && gap <= 64eps(Float64) * max(_norm3(s.anchor), s.diameter))
        return target, _BATCH_UNRESOLVED_OFFSET
    end
    _, shift = _curved_gl_near_projected_step(s, target.c, target.w)
    status = shift <= _curved_gl_near_foot_tolerance(s, gap) ? _BATCH_PLACED : _BATCH_UNPLACED_FOOT
    return target, status
end

_curved_batch_root_limit(cache::_CurvedGLNearCache) = cache.root, cache.placement_limit2
function _curved_batch_root_limit(cache::_CurvedGCQNearCache)
    root = cache.boxes[1]::_CurvedGLBatchBox
    depth_scale = ldexp(cache.global_scale, -cache.max_depth)
    return root, max(cache.cutoff2 * depth_scale^2, cache.min_gap^2)
end

@inline function _curved_batch_anchor(cache, T, t, ::Val{K}, position = nothing) where K
    n = K === :dt ? _near_nrm(T.nrm, t) : (0.0, 0.0, 0.0)
    if position !== nothing && _curved_target_route(T, t) == _CURVED_CAP_ROUTE
        # After a cap, T.w is the residual at the last iterate. B's
        # deferred input needs the position relative to the cache origin.
        high, low = position
        w = (_CurvedCoeff(high) - cache.origin) + _CurvedCoeff(low)
        return _curved_gl_near_unplaced_target(w, n, high, low)
    end
    w = _curved_gl_offset(T, t) .- Tuple(cache.origin)
    parts = position === nothing ? _CURVED_GL_NO_PHYSICAL_POSITION : _CurvedGLPhysicalPosition(position...)
    return _CurvedGLNearTarget((0.0, 0.0), w, n; check_foot = false, deferred_placement = true, position = parts)
end

@noinline function _curved_batch_capped_target(g, cache, T, t, kernel, position)
    pending = _curved_batch_anchor(cache, T, t, kernel, position)
    position === nothing && return pending, _BATCH_UNPLACED_FOOT
    try
        anchored = _curved_gl_near_anchor_target(g.P, cache.geometry, pending)
        anchored.check_foot || return pending, _BATCH_UNPLACED_FOOT
        _curved_gl_near_validate_target(cache.geometry, anchored, kernel)
        high, low = position
        exact = _curved_exact_target(g.P, anchored.c, high, anchored.n, Val(false); xlow = low)
        _curved_exact_foot_stationary(g.P, exact) || return pending, _BATCH_UNPLACED_FOOT
        return anchored, _BATCH_PLACED
    catch err
        err isa Union{ArgumentError, DomainError} || rethrow()
        return pending, _BATCH_UNPLACED_FOOT
    end
end

@inline function _curved_batch_far(g::_CurvedGeom, cache, x::NTuple{3, Float64}, minimum_gap = 0.0)
    root, limit2 = _curved_batch_root_limit(cache)
    # The enclosure bounds distance to every child. Inside the guard a
    # small normal error can dominate a grazing Dᵀ row.
    guard = max(0.05 * g.diam, minimum_gap)
    return _curved_gl_batch_distance2(root, _CurvedCoeff(x)) > max(limit2, guard^2)
end

@inline _curved_batch_far(g, cache, T::_NearTargets, t) =
    _curved_batch_far(g, cache, _curved_gl_offset(T, t))

@inline _curved_batch_anchor_route(g, cache, T, t) =
    _curved_target_route(T, t) == _CURVED_ANCHOR_ROUTE ||
    (T.deferred_curved && T.cell[t] == (0, 0) && _curved_batch_far(g, cache, T, t))

@inline function _curved_batch_target(g::G, cache::C, T::Targets, t::Int, kernel::Val{K};
                                      placement = nothing, placement_audit = nothing,
                                      placement_iterations = _CURVED_CLOSEST_ITERATIONS, position = nothing
                                      )::Tuple{_CurvedGLNearTarget, _CurvedBatchPlacement} where {G <: _CurvedGeom, C, Targets <: _NearTargets, K}
    _curved_batch_anchor_route(g, cache, T, t) &&
        return _curved_batch_anchor(cache, T, t, kernel, position), _BATCH_PLACED
    return _curved_batch_close_target(g, cache, T, t, kernel, placement, placement_audit,
                                      placement_iterations, position)
end

@inline function _curved_batch_close_target(g::G, cache::C, T::Targets, t::Int, kernel::Val{K},
                                             placement, placement_audit::F, placement_iterations::Int,
                                             position::S)::Tuple{_CurvedGLNearTarget, _CurvedBatchPlacement} where {G, C, Targets, K, F, S}
    if T.deferred_curved && T.cell[t] == (0, 0)
        x = position === nothing ? _curved_gl_offset(T, t) : position[1]
        u, v, w, capped = _recorded_curved_point(g.P, x, placement, placement_audit, placement_iterations)
        if capped
            isempty(T.curved_routes) && fill!(resize!(T.curved_routes, length(T.ur)), 0)
            T.curved_routes[t] = _CURVED_CAP_ROUTE
        end
        if !capped || _curved_exact_kind(g.P) !== :walk
            T.ur[t], T.vr[t] = u, v
            T.w[1, t], T.w[2, t], T.w[3, t] = w
        end
    end
    if _curved_target_route(T, t) == _CURVED_CAP_ROUTE
        target, status = _curved_batch_capped_target(g, cache, T, t, kernel, position)
        if placement !== nothing && status === _BATCH_PLACED
            placement.reanchored_caps += 1
        end
        return target, status
    end
    target, status = _curved_batch_target(g, T, t, kernel)
    if status === _BATCH_PLACED && position !== nothing && T.cell[t] == (0, 0)
        target = _curved_gl_near_reanchor_target(g.P, g.surrogate, target, position...)
        # Re-anchoring changes the displacement used by the foot certificate.
        if !_curved_gl_near_validate_target(g.surrogate, target, kernel; allow_unplaced_foot = true)
            return target, _BATCH_UNPLACED_FOOT
        end
    end
    return target, status
end

struct _CurvedBatchPositions
    close::Vector{Int}
    values::Vector{Tuple{_CurvedGLNearTarget, _CurvedBatchPlacement}}
end

_CurvedBatchPositions(n::Int) = _CurvedBatchPositions(zeros(Int, n), Tuple{_CurvedGLNearTarget, _CurvedBatchPlacement}[])

function _curved_batch_record_target!(positions, g::G, cache::C, T::Targets, t, kernel, budget;
                                      placement = nothing, placement_audit = nothing,
                                      placement_iterations = _CURVED_CLOSEST_ITERATIONS,
                                      exact_inputs = nothing, k = 0) where {G <: _CurvedGeom, C, Targets <: _NearTargets}
    if _curved_batch_anchor_route(g, cache, T, t)
        placement === nothing || (placement.anchor.rows += 1)
        w = _curved_gl_offset(T, t) .- Tuple(cache.origin)
        return _curved_near_cost_hint(cache, (0.0, 0.0), w, false, kernel).points
    else
        exact_band = placement === nothing ? nothing : placement.exact_band
        position = exact_inputs === nothing || T.cell[t] != (0, 0) ? nothing :
                   _curved_exact_offset(g.P, exact_inputs, k, t)
        target, status = _curved_batch_close_target(g, cache, T, t, kernel, exact_band,
                                                      placement_audit, placement_iterations, position)
        push!(positions.values, (target, status))
        positions.close[t] = length(positions.values)
        status === _BATCH_PLACED || return budget ÷ 4
    end
    return _curved_near_cost_hint(cache, target, kernel).points
end

@inline function _curved_batch_planned_target(positions, cache, T, t, kernel, P, exact_inputs, k)
    slot = positions.close[t]
    slot != 0 && return positions.values[slot]
    position = exact_inputs === nothing ? nothing : _curved_exact_offset(P, exact_inputs, k, t)
    return _curved_batch_anchor(cache, T, t, kernel, position), _BATCH_PLACED
end

_curved_batch_fill!(rows, s, cache::_CurvedGLNearCache, targets, kernel) =
    _curved_gl_near_rows!(rows, s, cache, targets, kernel)
_curved_batch_fill!(rows, s, cache::_CurvedGCQNearCache, targets, kernel) =
    _curved_gcq_near_rows!(rows, s, cache, targets, kernel)

mutable struct _CurvedBatchWorkspace
    rows::Vector{Float64}
    targets::Vector{_CurvedGLNearTarget}
    prepared::Vector{Int}
    walk::Vector{Int}
    perm::Vector{UInt8}
    self::Union{Nothing, _CurvedGLSelfScratch}
    gl::Union{Nothing, _CurvedGLNearScratch}
    gcq::Union{Nothing, _CurvedGCQNearScratch}
    near::Union{Nothing, _NearWS}
    walk_rows::Vector{Float64}
end

_CurvedBatchWorkspace() =
    _CurvedBatchWorkspace(Float64[], _CurvedGLNearTarget[], Int[], Int[], UInt8[], nothing, nothing, nothing,
                          nothing, Float64[])

function _curved_batch_walk_workspace!(work::_CurvedBatchWorkspace)
    near = work.near
    if near === nothing
        near = _NearWS()
        work.near = near
    end
    return near
end

function _curved_batch_nonself_rows!(sink!::F, g::G, cache::C, T::Targets, k, ix, kernel::Val{K},
                                     work::_CurvedBatchWorkspace, positions::_CurvedBatchPositions;
                                     η_leaf, max_depth, batch, exact_inputs = nothing) where {F, G <: _CurvedGeom, C, Targets <: _NearTargets, K}
    P, s = g.P, g.surrogate
    nbu, nbv = size(P.ru.P, 2), size(P.rv.P, 2)
    nrow = min(batch, length(ix))
    output = _near_buf(work.rows, nbu * nbv, nrow)
    (; targets, prepared, walk, perm) = work
    nprepared = unresolved_offset = unplaced_foot = 0
    for ids in Iterators.partition(ix, batch)
        empty!(targets); empty!(prepared); empty!(walk)
        for t in ids
            target, status = _curved_batch_planned_target(positions, cache, T, t, kernel, P, exact_inputs, k)
            if status !== _BATCH_PLACED
                push!(walk, t)
                unresolved_offset += status === _BATCH_UNRESOLVED_OFFSET
                unplaced_foot += status === _BATCH_UNPLACED_FOOT
            else
                push!(prepared, t)
                push!(targets, target)
            end
        end
        n = length(prepared)
        if n > 0
            rows = n == nrow ? output : view(output, :, 1:n)
            _curved_batch_fill!(rows, s, cache, targets, kernel)
            sink!(k, prepared, rows)
            nprepared += n
        end
        if !isempty(walk)
            exact_kind = _curved_exact_kind(P)
            if exact_inputs === nothing || exact_kind === :walk
                ws = _curved_batch_walk_workspace!(work)
                _pair_batch!(sink!, P, g, nothing, perm, T, k, walk, false, K, ws, work.walk_rows, nothing;
                             η_leaf, max_depth)
            else
                _curved_exact_batch!(sink!, P, T, k, walk, kernel, work.rows, exact_inputs, exact_kind, false)
            end
        end
    end
    return nprepared, unresolved_offset, unplaced_foot
end

function _curved_batch_self_radials(gs, items)
    tables = Dict{Tuple{Int, Int}, _CurvedGLSelfRadial}()
    shared = Vector{Union{Nothing, _CurvedGLSelfRadial}}(nothing, length(gs))
    for (k, _, _, kind) in items
        kind === :gl_self && shared[k] === nothing || continue
        g = gs[k]
        p = length(g.P.ru.x)
        order = _curved_gl_self_batch_radial_order(g.P, g.surrogate)
        shared[k] = get!(tables, (p, order)) do
            _curved_gl_self_radial(p, order)
        end
    end
    return shared
end

function _curved_batch_gl_self!(sink!::F, g, T, k, ix, nodes, kernel::Val{K},
                                work::_CurvedBatchWorkspace, radial = nothing, rule_store = nothing;
                                exact_inputs = nothing) where {F, K}
    P, s = g.P, g.surrogate
    p = length(P.ru.x)
    K === :dt && _curved_check_normals(g, T, ix; who = "curved GL self batch")
    rows = _near_buf(work.rows, p^2, length(ix))
    scratch = work.self
    if scratch === nothing
        scratch = _CurvedGLSelfScratch(; rule_store)
        exact_inputs === nothing || (scratch.local_frame.composite_exits = exact_inputs.gl_composite)
        work.self = scratch
    end
    if radial === nothing
        radial = _curved_gl_self_radial(p, _curved_gl_self_batch_radial_order(P, s))
    end
    _curved_gl_self_rows!(rows, P, s, radial, scratch, nodes, kernel)
    if K === :dt
        @inbounds for (b, t) in enumerate(ix)
            _curved_exact_scale!(view(rows, :, b), _near_nrm(T.nrm, t), P.normals[nodes[b]], kernel)
        end
    end
    sink!(k, ix, rows)
    return nothing
end

struct _CurvedBatchSourcePlan
    source::Union{Nothing, _CurvedGLRuleStore, _CurvedGCQRuleStore}
    items::Vector{_CurvedBatchItem}
    positions::_CurvedBatchPositions
end

_curved_batch_stream_cache(P, s, rule_store::_CurvedGLRuleStore; scratch = nothing, exact_inputs = nothing) =
    _curved_gl_near_cache(P, s; rule_store, scratch)
function _curved_batch_stream_cache(P, s, rule_store::_CurvedGCQRuleStore; scratch = nothing, exact_inputs = nothing)
    exits = exact_inputs === nothing ? _CURVED_GCQ_EXACT_COMPOSITE_EXITS : exact_inputs.gcq_composite
    return _curved_gcq_near_cache(P, s; rule_store, scratch, composite_exits = exits)
end

function _curved_batch_lease!(work::_CurvedBatchWorkspace, ::_CurvedGLRuleStore, own_rule_store)
    scratch = work.gl
    if scratch === nothing
        scratch = _CurvedGLNearScratch()
        work.gl = scratch
    end
    return scratch
end

function _curved_batch_lease!(work::_CurvedBatchWorkspace, ::_CurvedGCQRuleStore, own_rule_store)
    scratch = work.gcq
    if scratch === nothing
        scratch = _CurvedGCQNearScratch(; own_rule_store)
        work.gcq = scratch
    end
    return scratch
end

function _curved_batch_count_streams!(state, k, items)
    state.streams[k] += length(items)
    for (_, rows, _, _, points) in items
        state.max_stream_rows[k] = max(state.max_stream_rows[k], length(rows))
        state.max_stream_points[k] = max(state.max_stream_points[k], points)
    end
    return nothing
end

function _curved_batch_source_plan(g::G, T::Targets, ix, k, kind, kernel, state, exact_inputs = nothing;
                                   work = nothing) where {G <: _CurvedGeom, Targets <: _NearTargets}
    P, s = g.P, g.surrogate
    items = _CurvedBatchItem[]
    if kind === :gl
        own, near = _curved_gl_stream_targets(P, T, ix)
        if !isempty(own)
            q = _curved_gl_self_batch_radial_order(P, s)
            points = 4q * (2q + 8)
            _push_curved_streams!(_ -> points, items, k, own, :gl_self, true, state.stream_rows,
                                  _CURVED_GL_STREAM_POINTS)
        end
        if isempty(near)
            _curved_batch_count_streams!(state, k, items)
            return _CurvedBatchSourcePlan(nothing, items, _CurvedBatchPositions(0))
        end
        source = _curved_gl_rule_store(P, s)
    else
        own = [t for t in ix if T.cell[t] != (0, 0)]
        near = isempty(own) ? ix : [t for t in ix if T.cell[t] == (0, 0)]
        source = _curved_gcq_rule_store(P, s)
    end
    # Scheduling needs the admission parameters. Working streams use
    # the same published source rules and their own scratch leases.
    scratch = work === nothing ? nothing : _curved_batch_lease!(work, source, state.own_rule_store)
    cache = _curved_batch_stream_cache(P, s, source; scratch)
    budget = kind === :gl ? _CURVED_GL_STREAM_POINTS : _CURVED_GCQ_STREAM_POINTS
    positions = _CurvedBatchPositions(length(T.cell))
    placement_counts = get(state, :placement_counts, nothing)
    placement = placement_counts === nothing ? nothing : placement_counts[k]
    placement_audit = get(state, :placement_audit, nothing)
    placement_iterations = get(state, :placement_iterations, _CURVED_CLOSEST_ITERATIONS)
    if kind === :gcq
        # Own targets spend more time per estimated point in the weighted
        # local rules. Keep eager row storage bounded even for low orders.
        own_budget = _CURVED_GCQ_OWN_STREAM_POINTS
        own_width = min(state.stream_rows, 2 * SELF_BATCH)
        _push_curved_streams!(items, k, own, kind, true, own_width, own_budget) do t
            _curved_batch_record_target!(positions, g, cache, T, t, kernel, own_budget;
                                         placement, placement_audit, placement_iterations, exact_inputs, k)
        end
    end
    _push_curved_streams!(items, k, near, kind, false, state.stream_rows, budget) do t
        _curved_batch_record_target!(positions, g, cache, T, t, kernel, budget;
                                         placement, placement_audit, placement_iterations, exact_inputs, k)
    end
    _curved_batch_count_streams!(state, k, items)
    return _CurvedBatchSourcePlan(source, items, positions)
end

function _curved_batch_stream_rows!(sink!::F, g::_CurvedGeom, T, k, ix, kind, kernel,
                                    work::_CurvedBatchWorkspace, plan::_CurvedBatchSourcePlan;
                                    η_leaf, max_depth, batch, exact_inputs, own_rule_store = nothing) where F
    P, s = g.P, g.surrogate
    scratch = _curved_batch_lease!(work, plan.source, own_rule_store)
    cache = _curved_batch_stream_cache(P, s, plan.source; scratch, exact_inputs)
    n, offset, foot = _curved_batch_nonself_rows!(sink!, g, cache, T, k, ix, kernel, work,
                                                  plan.positions; η_leaf, max_depth, batch, exact_inputs)
    return _CurvedBatchCounts(kind === :gcq ? (0, n, offset, foot) : (n, 0, offset, foot))
end

function _curved_gl_stream_targets(P, T, ix)
    own = Int[]
    rest = sizehint!(Int[], length(ix))
    for t in ix
        node = T.cell[t] == (0, 0) ? 0 : _gl_self_node(P, T, t)
        if node == 0
            push!(rest, t)
        else
            all(iszero, _curved_gl_offset(T, t)) || throw(ArgumentError("GL self node has a nonzero target offset"))
            push!(own, t)
        end
    end
    return own, rest
end
