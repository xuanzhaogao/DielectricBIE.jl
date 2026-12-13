struct _CurvedGLSelfEmbeddedCache
    stencils::_CurvedGLSelfStencils
    work::_CurvedGLSelfWorkspace
    jacobians::Union{Nothing,NTuple{2,_CurvedGLSelfJacobianSlices}}
    radial_weights::Vector{Float64}
    angular_weights::Matrix{Vector{Float64}}
    radial_error::Vector{Float64}
    angular_error::Vector{Float64}
    edge_error::Vector{Float64}
    along_error::Vector{Float64}
    rejected::BitVector
end

function _curved_gl_self_embedded_weights(high, low)
    difference = ones(length(high))
    difference[2:2:end] .-= low ./ high[2:2:end]
    return difference
end

function _curved_gl_self_embedded_radial(p, order, scratch)
    return get!(scratch.embedded_radial, (p, order)) do
        x, w, coarse = kronrod(order, 0.0, 1.0)
        return _curved_gl_self_radial(p, x, w), _curved_gl_self_embedded_weights(w, coarse)
    end
end

function _curved_gl_self_embedded_angular!(triangles, weights, rule, g, margin, rules)
    p = length(rule.x)
    L = Vector{Float64}(undef, p)
    for (i, u) in enumerate(rule.x), (j, v) in enumerate(rule.x)
        node = (i - 1)*p + j
        yu, yv = _curved_surrogate_tangents(g, (u, v))
        for (edge, alpha, beta, ya, yb) in ((1, u, -v, yu, yv),
                                            (2, v, -u, yv, yu),
                                            (3, u, 1-v, yu, yv),
                                            (4, v, 1-u, yv, yu))
            metric = _curved_gl_self_angular_metric(alpha, beta, ya, yb)
            # This metric chooses the starting rule. The embedded row
            # differences still determine whether to accept it.
            span = metric.hi - metric.lo
            order = max(p + 2, _curved_gl_self_angular_order(_CurvedGLSelfAngularEstimate(), p, span) + margin)
            nodes, high, difference = get!(rules, order) do
                x, w, coarse = kronrod(order, -1.0, 1.0)
                delta = _curved_gl_self_embedded_weights(w, coarse)
                pad = mod(-length(x), _CURVED_SELF_LANES)
                return append!(x, fill(first(x), pad)), append!(w, zeros(pad)), append!(delta, zeros(pad))
            end
            previous = isassigned(triangles, edge, node) ? triangles[edge, node] : nothing
            triangles[edge, node] = _curved_gl_self_angular_values(rule, nodes, high, alpha, beta,
                                                                metric, previous, L)
            weights[edge, node] = difference
        end
    end
    return nothing
end

function _curved_gl_self_uses_embedded(panel, g, radial)
    p = length(panel.ru.x)
    # The tested even orders use odd embedded grids and even fallback
    # grids, so their scratch slice tables cannot alias within a batch.
    return p in (8, 12, 16) && maximum(size(g.coeffs)) <= 26 &&
           radial.gaussian && length(radial.nodes) == p + _CURVED_GL_SELF_RADIAL_PADDING &&
           _curved_gl_self_matches_rules(panel, radial)
end

function _curved_gl_self_embedded_cache(panel, g, scratch::_CurvedGLSelfScratch,
                                        measure=maximum(size(g.coeffs)) <= 20 ?
                                            _curved_gl_self_measure_coefficients(g) : nothing)
    p = length(panel.ru.x)
    m = maximum(size(g.coeffs))
    order = p + (m <= 15 ? 4 : m <= 20 ? 8 : 10)
    margin = m <= 20 ? -4 : -2
    radial, radial_weights = _curved_gl_self_embedded_radial(p, order, scratch)
    angular = get!(scratch.angular, (p, -1)) do
        Matrix{_CurvedGLSelfTriangle}(undef, 4, p^2)
    end
    angular_weights = Matrix{Vector{Float64}}(undef, 4, p^2)
    _curved_gl_self_embedded_angular!(angular, angular_weights, panel.ru, g, margin, scratch.embedded_angular)
    slices = _curved_gl_self_panel_slices(g, radial, scratch)
    stencils = _CurvedGLSelfStencils(radial, angular, slices, panel.normals,
                                     maximum(t -> length(t.weights), angular))
    work = _CurvedGLSelfWorkspace(stencils)
    jacobians = _curved_gl_self_jacobians(measure, radial, scratch)
    return _CurvedGLSelfEmbeddedCache(stencils, work, jacobians, radial_weights, angular_weights,
                                     zeros(p^2), zeros(p^2), zeros(p), zeros(p), falses(p^2))
end

@inline function _curved_gl_self_embedded_triangle!(row, cache, n, c, ia, ib, edge, node,
                                                    side, swap::Val{Swap}, kernel, jacobian) where Swap
    stencils, work = cache.stencils, cache.work
    radial = stencils.radial
    p = length(work.along)
    tri = stencils.angular[edge, node]
    angular_difference = cache.angular_weights[edge, node]
    @inbounds for q in eachindex(radial.nodes)
        _curved_gl_self_point_weights!(stencils, work, n, c, ib, tri, side, swap, kernel, jacobian, q)
        for j in 1:p
            high, delta = 0.0, 0.0
            @simd for k in eachindex(tri.weights)
                term = work.kernel[k] * tri.basis[k, j]
                high += term
                delta = muladd(term, angular_difference[k], delta)
            end
            work.edge[j] = high
            cache.edge_error[j] = delta
        end
        fill!(work.along, 0.0)
        fill!(cache.along_error, 0.0)
        for j in 1:p
            @simd for i in 1:p
                basis = radial.along[i, j, q, ia]
                work.along[i] = muladd(basis, work.edge[j], work.along[i])
                cache.along_error[i] = muladd(basis, cache.edge_error[j], cache.along_error[i])
            end
        end
        radial_difference = cache.radial_weights[q]
        for i in 1:p
            @simd for j in 1:p
                a, b = Swap ? (j, i) : (i, j)
                k = (i - 1)*p + j
                basis = radial.across[b, q, ib, side]
                high = work.along[a]
                row[k] = muladd(high, basis, row[k])
                cache.radial_error[k] = muladd(high, basis*radial_difference, cache.radial_error[k])
                cache.angular_error[k] = muladd(cache.along_error[a], basis, cache.angular_error[k])
            end
        end
    end
    return nothing
end

function _curved_gl_self_embedded_rows!(rows, cache, kernel::Val{K},
                                        nodes=Base.OneTo(length(cache.stencils.normals))) where K
    K in (:sl, :dt) || throw(ArgumentError("kernel must be :sl or :dt"))
    _curved_gl_self_check_rows(rows, length(cache.stencils.normals), length(nodes))
    jacobians = cache.jacobians
    if jacobians === nothing
        return _curved_gl_self_embedded_rows!(rows, cache, kernel, nodes, nothing, nothing)
    end
    return _curved_gl_self_embedded_rows!(rows, cache, kernel, nodes, jacobians...)
end

function _curved_gl_self_embedded_rows!(rows, cache, kernel::Val{K}, nodes, jac_u::J, jac_v::J) where {K,J}
    stencils = cache.stencils
    x = stencils.radial.density_nodes
    p = length(x)
    fill!(cache.rejected, false)
    for (column, index) in enumerate(nodes)
        node = Int(index)
        i, j = cld(node, p), mod1(node, p)
        c = (x[i], x[j])
        n = stencils.normals[node]
        row = view(rows, :, column)
        fill!(row, 0.0)
        fill!(cache.radial_error, 0.0)
        fill!(cache.angular_error, 0.0)
        for side in 1:2
            _curved_gl_self_embedded_triangle!(row, cache, n, c, i, j, 2side-1, node,
                                              side, Val(false), kernel, jac_u)
            _curved_gl_self_embedded_triangle!(row, cache, n, c, j, i, 2side, node,
                                              side, Val(true), kernel, jac_v)
        end
        scale = sum(abs, row)
        allowed = _CURVED_GL_SELF_AGREEMENT * scale
        # The high product grid shares every kernel sample with both
        # embedded comparisons. Each difference holds the other axis at
        # its high order. Weak normal actions use the roundoff recovery
        # in the Gaussian fallback.
        cache.rejected[node] = !(isfinite(scale) && (K !== :dt || scale > 64eps(Float64)) &&
                                 sum(abs, cache.radial_error) <= allowed &&
                                 sum(abs, cache.angular_error) <= allowed)
    end
    return cache.rejected
end
