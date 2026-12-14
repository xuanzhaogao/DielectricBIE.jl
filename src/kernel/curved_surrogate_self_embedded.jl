struct _CurvedGLSelfRadialInterpWork
    plan::_CurvedGLSelfRadialTransfer
    samples::Matrix{Float64}
    angular_samples::Matrix{Float64}
    high::Matrix{Float64}
    radial::Matrix{Float64}
    angular::Matrix{Float64}
    radial_along::Vector{Float64}
end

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
    interpolation::Union{Nothing,_CurvedGLSelfRadialInterpWork}
    diameter::Float64
    noise::Ref{Union{Nothing,NTuple{3,Vector{Float64}}}}
end

function _curved_gl_self_embedded_weights(high, low)
    difference = ones(length(high))
    difference[2:2:end] .-= low ./ high[2:2:end]
    return difference
end

function _curved_gl_self_embedded_radial(p, order, scratch)
    return _curved_gl_self_radial_table!(scratch,scratch.embedded_radial,(p,order)) do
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

function _curved_gl_self_radial_cardinals(nodes, targets)
    bary = _curved_gcq_own_bary(nodes)
    coefficients = Matrix{Float64}(undef,length(nodes),length(targets))
    for (column,x) in enumerate(targets)
        basis = view(coefficients,:,column)
        basis ./= _barycentric!(basis,nodes,bary,x)
    end
    return coefficients
end

function _curved_gl_self_radial_transfer(p, order, coarse, scratch)
    return _curved_gl_self_radial_table!(scratch,scratch.radial_transfer,(p,order,coarse)) do
        z,_ = _curved_gl_near_gauss01(order)
        samples = _curved_gl_self_radial(p,z,ones(length(z)))
        # The product of the two density cardinals is degree 2p-2
        # in r. Integrate the high radial interpolant times that
        # product exactly in the projection (up to roundoff).
        q = cld(order+2p-2,2)
        projection = _curved_gl_self_radial(p,q)
        kept = round.(Int,range(1,order;length=coarse))
        high = _curved_gl_self_radial_cardinals(z,projection.nodes)
        difference = copy(high)
        difference[kept,:] .-= _curved_gl_self_radial_cardinals(z[kept],projection.nodes)
        weighted = projection.across .* reshape(projection.weights,1,q,1,1)
        return _CurvedGLSelfRadialTransfer(samples,projection,high,difference,weighted)
    end
end

function _CurvedGLSelfRadialInterpWork(transfer,p)
    ns = length(transfer.samples.nodes)
    nq = length(transfer.projection.nodes)
    return _CurvedGLSelfRadialInterpWork(transfer,zeros(p,ns),zeros(p,ns),zeros(p,nq),
                                       zeros(p,nq),zeros(p,nq),zeros(p))
end

_curved_gl_self_try_interpolation(panel,g) =
    length(panel.ru.x) == 12 && maximum(size(g.coeffs)) <= 26

function _curved_gl_self_embedded_cache(panel, g, scratch::_CurvedGLSelfScratch,
                                        measure=maximum(size(g.coeffs)) <= 20 ?
                                            _curved_gl_self_measure_coefficients(g) : nothing;
                                       interpolate=false,angular_source=nothing)
    p = length(panel.ru.x)
    m = maximum(size(g.coeffs))
    order = p + (m <= 15 ? 4 : m <= 20 ? 8 : 10)
    margin = m <= 20 ? -4 : -2
    sample_order = p + (m <= 15 ? 5 : m <= 20 ? 9 : 13)
    transfer = interpolate ? _curved_gl_self_radial_transfer(p,sample_order,sample_order-4,scratch) : nothing
    radial, radial_weights = transfer === nothing ? _curved_gl_self_embedded_radial(p,order,scratch) :
                                                    (transfer.samples,Float64[])
    angular,angular_weights = if angular_source === nothing
        triangles = get!(scratch.angular, (p, -1)) do
            Matrix{_CurvedGLSelfTriangle}(undef, 4, p^2)
        end
        weights = Matrix{Vector{Float64}}(undef, 4, p^2)
        _curved_gl_self_embedded_angular!(triangles, weights, panel.ru, g, margin, scratch.embedded_angular)
        triangles,weights
    else
        # The companion for this panel changes only the radial rule.
        angular_source.stencils.angular,angular_source.angular_weights
    end
    slices = _curved_gl_self_panel_slices(g, radial, scratch)
    stencils = _CurvedGLSelfStencils(radial, angular, slices, panel.normals,
                                     maximum(t -> length(t.weights), angular))
    work = _CurvedGLSelfWorkspace(stencils)
    jacobians = _curved_gl_self_jacobians(measure, radial, scratch)
    interp = transfer === nothing ? nothing : _CurvedGLSelfRadialInterpWork(transfer,p)
    return _CurvedGLSelfEmbeddedCache(stencils, work, jacobians, radial_weights, angular_weights,
                                     zeros(p^2), zeros(p^2), zeros(p), zeros(p), falses(p^2),interp,
                                     g.diameter,Ref{Union{Nothing,NTuple{3,Vector{Float64}}}}(nothing))
end

@inline function _curved_gl_self_angular_moments(weights, basis, difference, p)
    high, delta = 0.0, 0.0
    @inbounds @simd for k in eachindex(difference)
        term = weights[k]*basis[k,p]
        high += term
        delta = muladd(term,difference[k],delta)
    end
    return high,delta
end

@inline function _curved_gl_self_embedded_triangle!(row, cache, n, c, ia, ib, edge, node,
                                                    side, swap::Val{Swap}, kernel, jacobian, ::Nothing) where Swap
    stencils, work = cache.stencils, cache.work
    radial = stencils.radial
    p = length(work.along)
    tri = stencils.angular[edge, node]
    angular_difference = cache.angular_weights[edge, node]
    @inbounds for q in eachindex(radial.nodes)
        _curved_gl_self_point_weights!(stencils, work, n, c, ib, tri, side, swap, kernel, jacobian, q)
        for j in 1:p
            work.edge[j],cache.edge_error[j] =
                _curved_gl_self_angular_moments(work.kernel,tri.basis,angular_difference,j)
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

function _curved_gl_self_embedded_triangle!(row,cache,n,c,ia,ib,edge,node,side,swap::Val{Swap},
                                            kernel,jacobian,interp::_CurvedGLSelfRadialInterpWork) where Swap
    stencils,work = cache.stencils,cache.work
    p = length(work.along)
    tri = stencils.angular[edge,node]
    difference = cache.angular_weights[edge,node]
    @inbounds for q in eachindex(stencils.radial.nodes)
        _curved_gl_self_point_weights!(stencils,work,n,c,ib,tri,side,swap,kernel,jacobian,q)
        for j in 1:p
            interp.samples[j,q],interp.angular_samples[j,q] =
                _curved_gl_self_angular_moments(work.kernel,tri.basis,difference,j)
        end
    end
    plan = interp.plan
    mul!(interp.high,interp.samples,plan.high)
    mul!(interp.radial,interp.samples,plan.difference)
    mul!(interp.angular,interp.angular_samples,plan.high)
    radial = plan.projection
    @inbounds for q in eachindex(radial.nodes)
        fill!(work.along,0.0)
        fill!(interp.radial_along,0.0)
        fill!(cache.along_error,0.0)
        for j in 1:p
            @simd for i in 1:p
                basis = radial.along[i,j,q,ia]
                work.along[i] = muladd(basis,interp.high[j,q],work.along[i])
                interp.radial_along[i] = muladd(basis,interp.radial[j,q],interp.radial_along[i])
                cache.along_error[i] = muladd(basis,interp.angular[j,q],cache.along_error[i])
            end
        end
        for i in 1:p
            @simd for j in 1:p
                a,b = Swap ? (j,i) : (i,j)
                k = (i-1)*p+j
                scale = plan.weighted_across[b,q,ib,side]
                row[k] = muladd(work.along[a],scale,row[k])
                cache.radial_error[k] = muladd(interp.radial_along[a],scale,cache.radial_error[k])
                cache.angular_error[k] = muladd(cache.along_error[a],scale,cache.angular_error[k])
            end
        end
    end
    return nothing
end

function _curved_gl_self_embedded_rows!(rows, cache, kernel::Val{K},
                                        nodes=Base.OneTo(length(cache.stencils.normals)), pending=nothing) where K
    K in (:sl, :dt) || throw(ArgumentError("kernel must be :sl or :dt"))
    _curved_gl_self_check_rows(rows, length(cache.stencils.normals), length(nodes))
    jacobians = cache.jacobians
    if jacobians === nothing
        return _curved_gl_self_embedded_rows!(rows,cache,kernel,nodes,pending,cache.interpolation,nothing,nothing)
    end
    return _curved_gl_self_embedded_rows!(rows,cache,kernel,nodes,pending,cache.interpolation,jacobians...)
end

@inline function _curved_gl_self_embedded_node!(row,cache,node,kernel::Val{K},
                                               interp::I,jac_u::J,jac_v::J) where {K,I,J}
    stencils = cache.stencils
    x = stencils.radial.density_nodes
    p = length(x)
    i,j = cld(node,p),mod1(node,p)
    c = (x[i],x[j])
    n = stencils.normals[node]
    fill!(row,0.0)
    fill!(cache.radial_error,0.0)
    fill!(cache.angular_error,0.0)
    for side in 1:2
        _curved_gl_self_embedded_triangle!(row,cache,n,c,i,j,2side-1,node,
                                           side,Val(false),kernel,jac_u,interp)
        _curved_gl_self_embedded_triangle!(row,cache,n,c,j,i,2side,node,
                                           side,Val(true),kernel,jac_v,interp)
    end
    return nothing
end

@noinline function _curved_gl_self_embedded_noise_accepts!(cache,node,interp,jac_u,jac_v)
    error = max(sum(abs,cache.radial_error),sum(abs,cache.angular_error))
    workspace = cache.noise[]
    if workspace === nothing
        workspace = ntuple(_ -> similar(cache.radial_error),Val(3))
        cache.noise[] = workspace
    end
    sl,radial,angular = workspace
    copyto!(radial,cache.radial_error)
    copyto!(angular,cache.angular_error)
    _curved_gl_self_embedded_node!(sl,cache,node,Val(:sl),interp,jac_u,jac_v)
    copyto!(cache.radial_error,radial)
    copyto!(cache.angular_error,angular)
    floor = (eps(Float64)/4)*(sum(abs,sl)/cache.diameter)
    return isfinite(floor) && error <= floor
end

function _curved_gl_self_embedded_rows!(rows,cache,kernel::Val{K},nodes,pending,interp::I,jac_u::J,jac_v::J) where {K,I,J}
    fill!(cache.rejected,false)
    for (column,index) in enumerate(nodes)
        node = Int(index)
        pending === nothing || pending[node] || continue
        row = view(rows,:,column)
        _curved_gl_self_embedded_node!(row,cache,node,kernel,interp,jac_u,jac_v)
        scale = sum(abs,row)
        allowed = _CURVED_GL_SELF_AGREEMENT*scale
        cache.rejected[node] = !(isfinite(scale) && (K !== :dt || scale > 64eps(Float64)) &&
                                 sum(abs,cache.radial_error) <= allowed &&
                                 sum(abs,cache.angular_error) <= allowed)
        # An additional SL evaluation sets the roundoff floor when the
        # ordinary budget rejects a weak normal action. Nearly zero rows
        # still take the Gaussian path's original-chart roundoff check.
        if K === :dt && cache.rejected[node] && 64eps(Float64) < scale <= 1e-3
            cache.rejected[node] = !_curved_gl_self_embedded_noise_accepts!(cache,node,interp,jac_u,jac_v)
        end
    end
    return cache.rejected
end
