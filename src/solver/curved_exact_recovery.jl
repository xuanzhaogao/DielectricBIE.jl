# Recovery for the rare target whose usual closest-point search capped.
# All bounds evaluate the original chart. A fitted polynomial without
# a bound on its remainder cannot exclude part of that chart.
const _CurvedRecoveryCell = NTuple{4, Float64}

function _curved_recovery_interval(f)
    try
        f()
    catch err
        _surrogate_chart_error(err) || rethrow()
        nothing
    end
end

function _curved_recovery_image(P, (a, b, c, d)::_CurvedRecoveryCell)
    return _curved_recovery_interval() do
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

function _curved_recovery_convex(P, position, (a, b, c, d)::_CurvedRecoveryCell)
    verified = _curved_recovery_interval() do
        distance2(z) = sum(abs2, P.lmap(z...) .- position)
        H = ForwardDiff.hessian(distance2, SVector(IA.interval(a, b), IA.interval(c, d)))
        return IA.inf(H[1, 1]) > 0 && IA.inf(H[2, 2]) > 0 &&
               IA.inf(H[1, 1] * H[2, 2] - abs2(H[1, 2])) > 0
    end
    return verified === true
end

function _curved_recovery_local_cell(P, position, foot)
    u, v = foot
    for r in (1/8, 1/16, 1/32, 1/64, 1/128)
        cell = (max(0.0, u - r), min(1.0, u + r), max(0.0, v - r), min(1.0, v + r))
        _curved_recovery_convex(P, position, cell) && return cell
    end
    return nothing
end

function _curved_recovery_verified(P, target, position)
    _curved_exact_foot_stationary(P, target) || return false
    foot = Tuple(Float64.(target.c))
    local_cell = _curved_recovery_local_cell(P, position, foot)
    local_cell === nothing && return false
    point = _curved_recovery_image(P, (foot[1], foot[1], foot[2], foot[2]))
    point === nothing && return false
    upper = IA.sup(sum(abs2, point .- position))
    a, b, c, d = local_cell
    pending = [(u0, u1, v0, v1) for (u0, u1) in ((0.0, a), (a, b), (b, 1.0))
               for (v0, v1) in ((0.0, c), (c, d), (d, 1.0)) if u0 < u1 && v0 < v1 &&
               (u0, u1, v0, v1) != local_cell]
    for _ in 1:2048
        isempty(pending) && return true
        cell = pop!(pending)
        image = _curved_recovery_image(P, cell)
        image === nothing && return false
        IA.inf(sum(abs2, image .- position)) >= upper && continue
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

function _curved_exact_foot_free!(row, P, x, xlow, n, kernel)
    position = map((high, low) -> IA.interval(high) + IA.interval(low), x, xlow)
    work = _CurvedGCQExactWork(P)
    fine = similar(row)
    compensation = zero(row)
    fill!(row, 0.0)
    pending = [(i, (a, b, 0.0, 1.0)) for (i, (a, b)) in enumerate(P.ru.segs)]
    order = max(16, length(P.rv.x) + 4)
    error = 0.0
    for _ in 1:1024
        if isempty(pending)
            return isfinite(error) && error <= 5e-13 * sum(abs, row)
        end
        segment, cell = pop!(pending)
        a, b, c, d = cell
        center = ((a + b) / 2, (c + d) / 2)
        yu, yv = _surrogate_fit_tangents(P, center...)
        uwidth, vwidth = (b - a) * _norm3(yu), (d - c) * _norm3(yv)
        image = _curved_recovery_image(P, cell)
        image === nothing && return false
        distance2 = IA.inf(sum(abs2, image .- position))
        if distance2 >= max(uwidth, vwidth)^2 / 4
            # The cell center is a numerical origin for this integral.
            # Refinement depends on distance to the cell and agreement
            # in both orders and widths across its whole density row.
            target = _curved_exact_target(P, center, x, n, Val(false); xlow)
            estimate = _curved_recovery_cell_test!(fine, work, P, target, center, segment, cell, kernel, order)
            if estimate <= 1.25e-13 * sum(abs, fine)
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
        max(b - a, d - c) > 32eps(Float64) || return false
        for half in _curved_recovery_split(cell, uwidth >= vwidth)
            half != cell || return false
            push!(pending, (segment, half))
        end
    end
    return false
end
