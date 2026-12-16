# The exact entries take the original chart and the source-local target.
# Keep the inputs to that subtraction until a pair actually needs it.
const _CurvedExactCounts = NamedTuple{
    (:gl_self, :gl_near, :gcq_self, :gcq_near), NTuple{4, Int}}
const _EMPTY_CURVED_EXACT = _CurvedExactCounts((0, 0, 0, 0))
const _CURVED_EXACT_FOOT_FREE_ROWS = Threads.Atomic{Int}(0)

_exact_gl_rule(r) = !is_gcq(r) && iszero(r.pw) && isone(r.P)
_curved_exact_kind(P) = :walk
function _curved_exact_kind(P::CurvedPanel)
    _exact_gl_rule(P.rv) || return :walk
    _exact_gl_rule(P.ru) && return :exact_gl
    return is_gcq(P.ru) ? :exact_gcq : :walk
end

function _curved_certificate_exits()
    return (; gl_composite = _curved_gl_exact_composite_exits(),
            gcq_composite = _curved_gcq_exact_composite_exits(), _curved_gl_strip_stats()...)
end

function _curved_certificate_work()
    retries = _curved_gl_self_rule_retries()
    original = _curved_gl_self_original_chart_rows()
    local_frame = _curved_gl_self_local_frame_rows()
    weak = _curved_gl_self_weak_routes()
    return (; gcq_own_fallbacks = _curved_gcq_own_fallbacks(),
            gl_self_interpolated_retries = retries.interpolated,
            gl_self_embedded_retries = retries.embedded,
            gl_close_window_retries = _curved_gl_close_window_retries(),
            gl_unanchored_rejections = _curved_gl_unanchored_rejections(),
            gl_near_lease_rejections = _curved_gl_near_lease_rejections(),
            gcq_near_lease_rejections = _curved_gcq_near_lease_rejections(),
            gl_float64_anchors = _curved_gl_float64_anchors(),
            gcq_dd_anchor_fallbacks = _curved_gcq_dd_anchor_fallbacks(),
            dd_placed_feet = _CURVED_DD_PLACEMENTS[],
            dd_placement_fallbacks = _CURVED_DD_PLACEMENT_FALLBACKS[],
            gl_self_input_limited = weak.input_limited,
            gl_self_absolute_zero = weak.absolute_zero,
            admission_angle_fallbacks = _curved_admission_angle_fallbacks(),
            gl_self_local_frame_rows = local_frame.rows,
            gl_self_local_frame_rejections = local_frame.rejected,
            gl_self_planar_rows = local_frame.planar,
            gl_self_original_chart_rows = original.rows,
            gl_self_original_chart_failures = original.failures,
            exact_foot_free_rows = _CURVED_EXACT_FOOT_FREE_ROWS[],
            exact_foot_repairs = _curved_exact_foot_repairs(),
            exact_foot_repair_failures = _curved_exact_foot_repair_failures())
end

function _curved_exact_offset(P, inputs, k, row)
    source = inputs.sources[k]
    t = inputs.targets[source][inputs.row_positions[k][row]]
    owners = inputs.owners[t]
    if isempty(owners)
        parts = ntuple(i -> _two_sum(inputs.coordinates[i, t], -P.anchor[i]), Val(3))
    else
        o = _placing_owner(owners, source)
        anchor = inputs.anchors[o.panel]
        parts = ntuple(Val(3)) do i
            hi, lo = _two_sum(anchor[i], -P.anchor[i])
            x, xlo = _two_sum(hi, o.local_x[i])
            _two_sum(x, lo + xlo)
        end
    end
    return map(first, parts), map(last, parts)
end

_curved_exact_normal(T, t, ::Val{:sl}) = (0.0, 0.0, 0.0)
_curved_exact_normal(T, t, ::Val{:dt}) = _near_nrm(T.nrm, t)

_curved_exact_scale!(row, n, n0, ::Val{:sl}) = nothing
function _curved_exact_scale!(row, n, n0, ::Val{:dt})
    if n != n0
        row .*= _dot3(n, n0) / _dot3(n0, n0)
    end
    return nothing
end

# The B self interface uses node indices. For an explicit GL contact off
# the nodes use the same certified rule, centered at the already placed foot.
function _curved_exact_gl_contact!(row, P, c, n, kernel::Val{K}) where K
    target = _curved_exact_target(P, c, nothing, n, Val(true))
    _curved_gl_exact_row!(row, P, target, kernel, _CurvedGLExactWork(P))
    K === :dt && (row .*= _norm3(n))
    return nothing
end

# A contact away from the GCQ nodes uses the same exact-chart subdivision
# as an own node, with the contact's parameters in the regular Duffy cell.
function _curved_exact_gcq_contact!(row, P, c, n, cell, kernel::Val{K}) where K
    target = _curved_exact_target(P, c, nothing, n, Val(true))
    work = _CurvedGCQExactWork(P)
    regular = similar(row)
    segment = (cell[1], first(P.ru.segs[cell[1]]))
    rectangles = _curved_gcq_exact_rectangles(P, c, 0.0, segment)
    p = length(P.rv.x)
    for relative in (1.25e-13, 3e-14)
        _curved_gcq_exact_fan!(row, work, P, target, c, segment, kernel, p + 12, p + 12, 1, 1)
        product_error = _curved_gcq_exact_products!(regular, work, P, target, c, rectangles, kernel, relative, row)
        fan_error = _curved_gcq_exact_fan_rows!(row, work, P, target, c, segment, kernel, relative, regular)
        row .+= regular
        error = fan_error + product_error
        if error <= 2.5e-13sum(abs, row)
            K === :dt && (row .*= _norm3(n))
            return nothing
        end
        isfinite(error) || break
    end
    Threads.atomic_add!(_CURVED_GCQ_EXACT_COMPOSITE_EXITS, 1)
    K === :dt && (row .*= _norm3(n))
    return nothing
end

# Recover from the capped iterate without repeating the original search.
# Before grading a rule at a foot, exclude every cell outside its convex
# neighborhood using the original chart's interval bounds.
function _curved_exact_retry_target(P, x, xlow, n, foot)
    Threads.atomic_add!(_CURVED_EXACT_FOOT_REPAIRS, 1)
    lifted_x = map((hi, lo) -> BigFloat(hi) + BigFloat(lo), x, xlow)
    position = map((hi, lo) -> IA.interval(hi) + IA.interval(lo), x, xlow)
    function verified(c)
        c === nothing && return nothing
        trial = _curved_exact_target(P, c, x, n, Val(false); xlow)
        return _curved_recovery_verified(P, trial, position) ? trial : nothing
    end
    trial = verified(_curved_placement_recover_lifted(P, lifted_x, foot, BigFloat))
    trial === nothing || return trial
    local_x = x .+ xlow
    seed = _curved_nearest_node(P, local_x)
    nu, nv = length(P.ru.x), length(P.rv.x)
    center = (cld(nu, 2) - 1) * nv + cld(nv, 2)
    alternate = center == seed ? nu * nv : center
    if alternate != seed
        u, v, _, _, _ = _curved_closest_status(P, local_x, alternate)
        trial = verified((u, v))
        trial === nothing || return trial
    end
    grid = 0.0:0.25:1.0
    seeds = [(u, v) for u in grid for v in grid if (u, v) != foot]
    sort!(seeds; by = c -> sum(abs2, local_x .- curved_lpoint(P, c...)))
    for c in Iterators.take(seeds, 4)
        trial = verified(_curved_placement_recover_lifted(P, lifted_x, c, BigFloat))
        trial === nothing || return trial
    end
    Threads.atomic_add!(_CURVED_EXACT_FOOT_REPAIR_FAILURES, 1)
    return nothing
end

_curved_exact_cap_exits(::_CurvedGLExactWork) = _curved_gl_exact_composite_exits()
_curved_exact_cap_exits(::_CurvedGCQExactWork) = _curved_gcq_exact_composite_exits()

function _curved_exact_capped_row!(row, P, work::_CurvedGLExactWork, target, kernel)
    if all(iszero, target.w)
        c = Tuple(Float64.(target.c))
        target = _curved_exact_target(P, c, nothing, target.n, Val(true))
    end
    return _curved_gl_exact_row!(row, P, target, kernel, work)
end

function _curved_exact_capped_row!(row, P, work::_CurvedGCQExactWork, target, kernel)
    _curved_gcq_exact_check(row, P, kernel)
    return _curved_gcq_exact_target_row!(row, P, work, target, kernel)
end

function _curved_exact_batch!(sink!::F, P::CurvedPanel, T, k, ix, kernel::Val{K},
                              row_buffer, inputs, kind, own) where {F, K}
    started = time_ns()
    rows = _near_buf(row_buffer, length(P.points), length(ix))
    nodes = own ? [_gl_self_node(P, T, t) for t in ix] : Int[]
    # The exact work is source-specific and shared by this batch's rows.
    # Near targets already carry an original-chart foot in T, including
    # the targets refused after their surrogate placement check.
    near_work = own ? nothing : kind === :exact_gl ? _CurvedGLExactWork(P) : _CurvedGCQExactWork(P)
    self_rows = 0
    if kind === :exact_gl && own && all(!iszero, nodes)
        if K === :dt
            for t in ix
                _curved_check_normal(P, (T.ur[t], T.vr[t]), _curved_exact_normal(T, t, kernel),
                                     "curved exact GL self rows"; target = t)
            end
        end
        _curved_gl_exact_self_rows!(rows, P, nodes, kernel)
        for (b, t) in enumerate(ix)
            _curved_exact_scale!(view(rows, :, b), _curved_exact_normal(T, t, kernel), P.normals[nodes[b]], kernel)
        end
        self_rows = length(ix)
    else
        for (b, t) in enumerate(ix)
            row = view(rows, :, b)
            n = _curved_exact_normal(T, t, kernel)
            if own
                c, node = (T.ur[t], T.vr[t]), nodes[b]
                K === :dt && _curved_check_normal(P, c, n, "curved exact self row"; target = t)
                if iszero(node)
                    if kind === :exact_gl
                        _curved_exact_gl_contact!(row, P, c, n, kernel)
                    else
                        _curved_exact_gcq_contact!(row, P, c, n, T.cell[t], kernel)
                    end
                else
                    if kind === :exact_gl
                        _curved_gl_exact_self_rows!(view(rows, :, b:b), P, view(nodes, b:b), kernel)
                    else
                        _curved_gcq_exact_self_row!(row, P, node, kernel)
                    end
                    _curved_exact_scale!(row, n, P.normals[node], kernel)
                end
                self_rows += 1
            else
                x, xlow = _curved_exact_offset(P, inputs, k, t)
                foot = (T.ur[t], T.vr[t])
                if _curved_target_route(T, t) == _CURVED_CAP_ROUTE
                    target = _curved_exact_retry_target(P, x, xlow, n, foot)
                    exits = _curved_exact_cap_exits(near_work)
                    if target !== nothing
                        _curved_exact_capped_row!(row, P, near_work, target, kernel)
                    end
                    if target === nothing || _curved_exact_cap_exits(near_work) != exits
                        Threads.atomic_add!(_CURVED_EXACT_FOOT_FREE_ROWS, 1)
                        recovery_start = time_ns()
                        certified = _curved_exact_foot_free!(row, P, x, xlow, n, kernel; cell_count = inputs.foot_free_cells)
                        Threads.atomic_add!(inputs.foot_free_ns, time_ns() - recovery_start)
                        if !certified
                            source = inputs.sources[k]
                            id = inputs.targets[source][inputs.row_positions[k][t]]
                            throw(ArgumentError("could not certify curved near row for source panel $source and target $id"))
                        end
                    end
                elseif kind === :exact_gl
                    _curved_gl_exact_near_row!(row, P, near_work::_CurvedGLExactWork, foot, x, n, kernel; xlow)
                else
                    _curved_gcq_exact_near_row!(row, P, near_work::_CurvedGCQExactWork, foot, x, n, kernel; xlow)
                end
            end
        end
    end
    Threads.atomic_add!(inputs.elapsed_ns, time_ns() - started)
    sink!(k, ix, rows)
    near_rows = length(ix) - self_rows
    return _CurvedExactCounts(kind === :exact_gl ? (self_rows, near_rows, 0, 0) :
                                                    (0, 0, self_rows, near_rows))
end
