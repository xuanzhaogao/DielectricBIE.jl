# One stream owns a source's mutable caches. The existing builder still
# selects the lists, places the chart contacts and subtracts the node rule.
const _CurvedBatchCounts = NamedTuple{
    (:gl_near_rows, :gcq_near_rows, :unresolved_offset, :unplaced_foot), NTuple{4, Int}}
const _EMPTY_CURVED_BATCH = _CurvedBatchCounts((0, 0, 0, 0))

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

function _curved_batch_summary(state, plan)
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
            n = count(==((0, 0)), plan.src[k])
            kind === :noncurved && (noncurved += n)
            kind === :unresolved_fit && (unresolved_fit += n)
            kind === :collapsed_edge && (collapsed_edge += n)
            kind === :unsupported_rule && (unsupported_rule += n)
        end
    end
    batch_walk = (; noncurved, unresolved_fit, collapsed_edge, unsupported_rule, unresolved_offset, unplaced_foot)
    # Per-panel work, which overlaps across workers and sits inside t_rows.
    return (; gl_near_rows = gl, gcq_near_rows = gcq, batch_walk, t_batch_fit_work = sum(state.fit_work))
end

@enum _CurvedBatchPlacement::UInt8 begin
    _BATCH_PLACED
    _BATCH_UNRESOLVED_OFFSET
    _BATCH_UNPLACED_FOOT
end

function _curved_batch_target(g, T, t, kernel::Val{K}) where K
    s, P = g.surrogate, g.P
    c = (T.ur[t], T.vr[t])
    w = _curved_gl_offset(T, t)
    n = K === :dt ? _near_nrm(T.nrm, t) : (0.0, 0.0, 0.0)
    on_chart = T.cell[t] != (0, 0)
    if on_chart
        if K === :dt
            _curved_check_normal(P, c, n, "curved batch rows")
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

    # The exact chart's closest-point search can stop on a clamped step.
    # Repair the foot from the same placed point, keeping the small offset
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

_curved_batch_fill!(rows, s, cache::_CurvedGLNearCache, targets, kernel) =
    _curved_gl_near_rows!(rows, s, cache, targets, kernel)
_curved_batch_fill!(rows, s, cache::_CurvedGCQNearCache, targets, kernel) =
    _curved_gcq_near_rows!(rows, s, cache, targets, kernel)

function _curved_batch_nonself_rows!(sink!::F, g, cache, T, k, ix, kernel::Val{K}, ws, buf;
                                     η_leaf, max_depth, batch) where {F, K}
    P, s = g.P, g.surrogate
    nbu, nbv = size(P.ru.P, 2), size(P.rv.P, 2)
    nrow = min(batch, length(ix))
    output = Matrix{Float64}(undef, nbu * nbv, nrow)
    targets = sizehint!(_CurvedGLNearTarget[], nrow)
    prepared = sizehint!(Int[], nrow)
    walk = sizehint!(Int[], nrow)
    perm = UInt8[]
    nprepared = unresolved_offset = unplaced_foot = 0
    for ids in Iterators.partition(ix, batch)
        empty!(targets); empty!(prepared); empty!(walk)
        for t in ids
            target, status = _curved_batch_target(g, T, t, kernel)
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
        isempty(walk) || _pair_batch!(sink!, P, g, nothing, perm, T, k, walk, false, K, ws, buf, nothing;
                                      η_leaf, max_depth)
    end
    return nprepared, unresolved_offset, unplaced_foot
end

function _curved_batch_gl_self!(sink!::F, g, T, k, ix, nodes, kernel::Val{K}, buf) where {F, K}
    P, s = g.P, g.surrogate
    p = length(P.ru.x)
    K === :dt && _curved_check_normals(g, T, ix; who = "curved GL self batch")
    rows = Matrix{Float64}(undef, p^2, p^2)
    cache = _curved_gl_self_batch_cache(P, s)
    _curved_gl_self_rows!(rows, cache, kernel)
    R = _near_buf(buf, p, length(ix), p)
    @inbounds for (b, t) in enumerate(ix)
        node = nodes[b]
        scale = 1.0
        if K === :dt
            n, n0 = _near_nrm(T.nrm, t), P.normals[node]
            n == n0 || (scale = _dot3(n, n0) / _dot3(n0, n0))
        end
        for u in 1:p, v in 1:p
            R[u, b, v] = scale * rows[(u - 1) * p + v, node]
        end
    end
    sink!(k, ix, R)
    return nothing
end

function _curved_batch_source_rows!(sink!::F, g::_CurvedGeom, T, k, ix, kind, kernel, ws, buf;
                                    η_leaf, max_depth, batch) where F
    P, s = g.P, g.surrogate
    if kind === :gcq
        cache = _curved_gcq_near_cache(P, s)
        n, offset, foot = _curved_batch_nonself_rows!(sink!, g, cache, T, k, ix, kernel, ws, buf;
                                                      η_leaf, max_depth, batch)
        return _CurvedBatchCounts((0, n, offset, foot))
    end

    own, nodes = Int[], Int[]
    rest = sizehint!(Int[], length(ix))
    for t in ix
        node = T.cell[t] == (0, 0) ? 0 : _gl_self_node(P, T, t)
        if node == 0
            push!(rest, t)
        else
            all(iszero, _curved_gl_offset(T, t)) || throw(ArgumentError("GL self node has a nonzero target offset"))
            push!(own, t)
            push!(nodes, node)
        end
    end
    isempty(own) || _curved_batch_gl_self!(sink!, g, T, k, own, nodes, kernel, buf)
    isempty(rest) && return _CurvedBatchCounts((length(own), 0, 0, 0))
    cache = _curved_gl_near_cache(P, s)
    n, offset, foot = _curved_batch_nonself_rows!(sink!, g, cache, T, k, rest, kernel, ws, buf;
                                                  η_leaf, max_depth, batch)
    return _CurvedBatchCounts((n + length(own), 0, offset, foot))
end

# A deferred fit that the batch kernels cannot use finishes this source with
# the same two kinds of walk batches as an unfitted panel.
function _curved_batch_walk_source_rows!(sink!::F, g, T, k, ix, kernel, ws, buf;
                                         η_leaf, max_depth, batch) where F
    own = [t for t in ix if T.cell[t] != (0, 0)]
    other = [t for t in ix if T.cell[t] == (0, 0)]
    perm = UInt8[]
    for (rows, width, self) in ((own, SELF_BATCH, true), (other, batch, false))
        for ids in Iterators.partition(rows, width)
            _pair_batch!(sink!, g.P, g, nothing, perm, T, k, collect(ids), self, kernel, ws, buf, nothing;
                         η_leaf, max_depth)
        end
    end
    return nothing
end
