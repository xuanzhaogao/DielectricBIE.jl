# Recovery for the rare target whose usual closest-point search capped.
# All bounds evaluate the original chart. A fitted polynomial without
# a bound on its remainder cannot exclude part of that chart.
const _CurvedRecoveryCell = NTuple{4, Float64}

struct _CurvedIntervalExceptions
    lock::ReentrantLock
    counts::Dict{DataType, Int}
end

_CurvedIntervalExceptions() = _CurvedIntervalExceptions(ReentrantLock(), Dict{DataType, Int}())

function _curved_recovery_interval(f, exceptions = nothing)
    try
        f()
    catch err
        # The enclosure is optional. Chart evaluation can fail on a
        # particular interval even when all pointwise evaluations work.
        type = typeof(err)
        (err isa Union{IA.InconclusiveBooleanOperation, MethodError, DomainError, ArgumentError} ||
         parentmodule(type) === IA) || rethrow()
        if exceptions !== nothing
            lock(exceptions.lock) do
                counts = exceptions.counts
                counts[type] = get(counts, type, 0) + 1
            end
        end
        return nothing
    end
end

function _curved_recovery_image(P, (a, b, c, d)::_CurvedRecoveryCell, exceptions = nothing)
    return _curved_recovery_interval(exceptions) do
        values = P.lmap(IA.interval(a, b), IA.interval(c, d))
        image = map(IA.interval, values)
        return all(z -> isfinite(IA.inf(z)) && isfinite(IA.sup(z)), image) ? image : nothing
    end
end

function _curved_recovery_split((a, b, c, d)::_CurvedRecoveryCell, first_axis)
    if first_axis
        m = (a + b) / 2
        return ((a, m, c, d), (m, b, c, d))
    end
    m = (c + d) / 2
    return ((a, b, c, m), (a, b, m, d))
end

function _curved_recovery_convex(P, position, (a, b, c, d)::_CurvedRecoveryCell, exceptions = nothing)
    verified = _curved_recovery_interval(exceptions) do
        distance2(z) = sum(abs2, P.lmap(z...) .- position)
        H = ForwardDiff.hessian(distance2, SVector(IA.interval(a, b), IA.interval(c, d)))
        return IA.inf(H[1, 1]) > 0 && IA.inf(H[2, 2]) > 0 &&
               IA.inf(H[1, 1] * H[2, 2] - abs2(H[1, 2])) > 0
    end
    return verified === true
end

function _curved_recovery_local_cell(P, position, foot, exceptions)
    u, v = foot
    for r in (1/8, 1/16, 1/32, 1/64, 1/128)
        cell = (max(0.0, u - r), min(1.0, u + r), max(0.0, v - r), min(1.0, v + r))
        _curved_recovery_convex(P, position, cell, exceptions) && return cell
    end
    return nothing
end

function _curved_recovery_verified(P, target, position, exceptions = nothing)
    _curved_exact_foot_stationary(P, target) || return false
    foot = Tuple(Float64.(target.c))
    local_cell = _curved_recovery_local_cell(P, position, foot, exceptions)
    local_cell === nothing && return false
    point = _curved_recovery_image(P, (foot[1], foot[1], foot[2], foot[2]), exceptions)
    point === nothing && return false
    upper = IA.sup(sum(abs2, point .- position))
    a, b, c, d = local_cell
    pending = [(u0, u1, v0, v1) for (u0, u1) in ((0.0, a), (a, b), (b, 1.0))
               for (v0, v1) in ((0.0, c), (c, d), (d, 1.0)) if u0 < u1 && v0 < v1 &&
               (u0, u1, v0, v1) != local_cell]
    for _ in 1:2048
        isempty(pending) && return true
        cell = pop!(pending)
        image = _curved_recovery_image(P, cell, exceptions)
        image !== nothing && IA.inf(sum(abs2, image .- position)) >= upper && continue
        u0, u1, v0, v1 = cell
        width_u, width_v = u1 - u0, v1 - v0
        max(width_u, width_v) > 32eps(Float64) || return false
        append!(pending, _curved_recovery_split(cell, width_u >= width_v))
    end
    return false
end

function _curved_recovery_cell_test!(fine, work, P, target, c, segment, cell, kernel, order)
    compare = work.comparison
    rectangles = [(segment, cell)]
    _curved_gcq_exact_product!(compare, work, P, target, c, rectangles, kernel, order, 1)
    _curved_gcq_exact_product!(fine, work, P, target, c, rectangles, kernel, order + 8, 1)
    error = _curved_gcq_exact_difference(fine, compare)
    for along_u in (true, false)
        first, second = _curved_recovery_split(cell, along_u)
        halves = [(segment, first), (segment, second)]
        _curved_gcq_exact_product!(compare, work, P, target, c, halves, kernel, order + 8, 1)
        error += _curved_gcq_exact_difference(fine, compare)
    end
    return error
end

function _curved_recovery_sample_distance(P, (a, b, c, d), center, x, xlow, uwidth, vwidth)
    # The nine samples guide when to try an order and width comparison.
    # A quarter of the cell diagonal leaves room between sample points.
    distance = minimum(_norm3((x .- curved_lpoint(P, u, v)) .+ xlow)
                       for u in (a, center[1], b), v in (c, center[2], d))
    return max(0.0, distance - hypot(uwidth, vwidth) / 4)^2
end

function _curved_exact_foot_free_pass!(row, fine, compensation, work, P, position, x, xlow, n, kernel, order,
                                       exceptions = nothing)
    fill!(row, 0.0)
    fill!(compensation, 0.0)
    pending = [(i, (a, b, 0.0, 1.0)) for (i, (a, b)) in enumerate(P.ru.segs)]
    error = 0.0
    tested = 0
    for _ in 1:1024
        isempty(pending) && break
        segment, cell = pop!(pending)
        a, b, c, d = cell
        center = ((a + b) / 2, (c + d) / 2)
        yu, yv = _surrogate_fit_tangents(P, center...)
        uwidth, vwidth = (b - a) * _norm3(yu), (d - c) * _norm3(yv)
        image = _curved_recovery_image(P, cell, exceptions)
        distance2 = if image === nothing
            _curved_recovery_sample_distance(P, cell, center, x, xlow, uwidth, vwidth)
        else
            IA.inf(sum(abs2, image .- position))
        end
        if distance2 >= max(uwidth, vwidth)^2 / 4
            # The cell center is a numerical origin for this integral.
            # Refinement depends on distance to the cell and agreement
            # in both orders and widths across its whole density row.
            target = _curved_exact_target(P, center, x, n, Val(false); xlow)
            tested += 1
            estimate = _curved_recovery_cell_test!(fine, work, P, target, center, segment, cell, kernel, order)
            scale = sum(abs, fine)
            if isfinite(scale) && estimate <= 1.25e-13 * scale
                error += estimate
                @inbounds for i in eachindex(row, fine, compensation)
                    value = fine[i] - compensation[i]
                    updated = row[i] + value
                    compensation[i] = (updated - row[i]) - value
                    row[i] = updated
                end
                continue
            end
        end
        max(b - a, d - c) > 32eps(Float64) || return (false, false, tested)
        for half in _curved_recovery_split(cell, uwidth >= vwidth)
            half != cell || return (false, false, tested)
            push!(pending, (segment, half))
        end
    end
    complete = isempty(pending)
    scale = sum(abs, row)
    certified = complete && isfinite(error) && isfinite(scale) && error <= 5e-13 * scale
    return certified, complete, tested
end

function _curved_exact_foot_free!(row, P, x, xlow, n, kernel; cell_count = nothing, exceptions = nothing)
    position = map((high, low) -> IA.interval(high) + IA.interval(low), x, xlow)
    work = _CurvedGCQExactWork(P)
    fine = similar(row)
    compensation = zero(row)
    order = max(16, length(P.rv.x) + 4)
    certified, complete, tested =
        _curved_exact_foot_free_pass!(row, fine, compensation, work, P, position, x, xlow, n, kernel, order, exceptions)
    if !certified && complete
        # Cancellation can make the assembled row stricter than any cell.
        # Recheck with a higher base order before reporting an unresolved row.
        certified, _, extra =
            _curved_exact_foot_free_pass!(row, fine, compensation, work, P, position, x, xlow, n, kernel, order + 8,
                                           exceptions)
        tested += extra
    end
    cell_count === nothing || Threads.atomic_add!(cell_count, tested)
    return certified
end
