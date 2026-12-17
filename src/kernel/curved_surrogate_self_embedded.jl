struct _CurvedGLSelfRadialInterpWork
    plan::_CurvedGLSelfRadialTransfer
    high::Matrix{Float64}
    radial::Matrix{Float64}
    angular::Matrix{Float64}
end

struct _CurvedGLSelfEmbeddedAngular
    geometry::_CurvedSurrogate
    rule::TensorRule1D
    margin::Int
    rules::Dict{Int,NTuple{3,Vector{Float64}}}
    rule_store::Union{Nothing,_CurvedGLSelfRuleStore}
    basis::Vector{Float64}
    node::Base.RefValue{Int}
    compact::Union{Nothing,_CurvedGLSelfAngularScratch}
end

struct _CurvedGLSelfEmbeddedCache
    stencils::_CurvedGLSelfStencils
    work::_CurvedGLSelfWorkspace
    jacobians::Union{Nothing,NTuple{2,_CurvedGLSelfJacobianSlices}}
    radial_weights::Vector{Float64}
    angular_weights::Matrix{Vector{Float64}}
    radial_error::Vector{Float64}
    angular_error::Vector{Float64}
    along_error::Vector{Float64}
    rejected::BitVector
    interpolation::Union{Nothing,_CurvedGLSelfRadialInterpWork}
    panel::CurvedPanel
    surrogate::_CurvedSurrogate
    local_frame::_CurvedGLSelfLocalCache
    stream_angular::Union{Nothing,_CurvedGLSelfEmbeddedAngular}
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

function _curved_gl_self_embedded_angular!(triangles,weights,rule,g,margin,rules,rule_store=nothing,compact=nothing)
    p = length(rule.x)
    L = Vector{Float64}(undef, p)
    for (i, u) in enumerate(rule.x), (j, v) in enumerate(rule.x)
        node = (i - 1)*p + j
        _curved_gl_self_embedded_angular_node!(triangles,weights,rule,g,margin,rules,L,node,(u,v),rule_store,compact)
    end
    return nothing
end

function _curved_gl_self_embedded_angular_rule(order)
    x,w,coarse = kronrod(order,-1.0,1.0)
    delta = _curved_gl_self_embedded_weights(w,coarse)
    pad = mod(-length(x),_CURVED_SELF_LANES)
    return append!(x,fill(first(x),pad)),append!(w,zeros(pad)),append!(delta,zeros(pad))
end

_curved_gl_self_embedded_angular_rule(order,::Nothing) = _curved_gl_self_embedded_angular_rule(order)

function _curved_gl_self_embedded_angular_rule(order,store::_CurvedGLSelfRuleStore)
    return lock(store.lock) do
        get!(() -> _curved_gl_self_embedded_angular_rule(order),store.embedded_angular,order)
    end
end

function _curved_gl_self_angular_transfer(order)
    reference,weights,_ = kronrod(order,-1.0,1.0)
    count = max(17,length(reference)-13)
    samples,_ = gausslegendre(count)
    kept = round.(Int,range(1,count;length=count-2))
    omitted = setdiff(1:count,kept)
    high = _curved_gl_self_radial_cardinals(samples,reference)
    predict = _curved_gl_self_radial_cardinals(samples[kept],samples[omitted])
    padded = _CURVED_SELF_LANES*cld(count,_CURVED_SELF_LANES)
    # The two interpolants agree at the kept nodes. Only the two
    # omitted-node residuals contribute to their difference.
    residual = zeros(2,padded)
    residual[:,kept] .= -transpose(predict)
    residual[1,omitted[1]] = residual[2,omitted[2]] = 1.0
    projection = zeros(padded+2,length(reference))
    projection[1:count,:] .= high .* transpose(weights)
    projection[padded+1:end,:] .= high[omitted,:] .* transpose(weights)
    append!(samples,fill(first(samples),padded-count))
    return _CurvedGLSelfAngularTransfer(samples,count,reference,projection,vec(residual))
end

_curved_gl_self_shared_angular_transfer(::Nothing,order) = _curved_gl_self_angular_transfer(order)

function _curved_gl_self_shared_angular_transfer(store::_CurvedGLSelfRuleStore,order)
    return lock(store.lock) do
        plan = store.compact_angular[order]
        if plan === nothing
            plan = _curved_gl_self_angular_transfer(order)
            store.compact_angular[order] = plan
        end
        return plan
    end
end

function _curved_gl_self_angular_transfer!(work,store,order)
    plan = work.plans[order]
    if plan === nothing
        plan = _curved_gl_self_shared_angular_transfer(store,order)
        work.plans[order] = plan
    end
    return plan
end

function _curved_gl_self_compact_angular!(previous,rule,alpha,beta,metric,L,work,store,order)
    plan = _curved_gl_self_angular_transfer!(work,store,order)
    p,n,q = length(rule.x),length(plan.reference),length(plan.samples)
    mapped = resize!(work.coordinate,n)
    denominator = resize!(work.denominator,n)
    fill!(denominator,0.0)
    basis_at_reference = _curved_tensor_matrix!(work.basis,n,p)
    (;center,scale,lo,hi) = metric
    half = (hi-lo)/2
    @inbounds for i in 1:n
        mapped[i] = center+scale*sinh(lo+(1+plan.reference[i])*half)
    end
    # Evaluate a contiguous column of the unnormalized density
    # cardinal basis at a time. The denominator still sums in cardinal order.
    @inbounds for j in 1:p
        node,weight = rule.x[j],rule.bw[j]
        @simd for i in 1:n
            entry = weight/(mapped[i]-node)
            basis_at_reference[i,j] = entry
            denominator[i] += entry
        end
    end
    @inbounds for i in 1:n
        if !isfinite(denominator[i])
            denominator[i] = _barycentric!(L,rule.x,rule.bw,mapped[i])
            for j in 1:p
                basis_at_reference[i,j] = L[j]
            end
        end
        denominator[i] = inv(denominator[i])
    end
    @inbounds for j in 1:p
        @simd for i in 1:n
            basis_at_reference[i,j] *= denominator[i]
        end
    end
    offsets,weights = previous === nothing ?
        (Vector{Float64}(undef,q),Vector{Float64}(undef,q)) :
        (resize!(previous.angular,q),resize!(previous.weights,q))
    basis = previous === nothing || size(previous.basis,1)<q+2 ?
        Matrix{Float64}(undef,q+2,p) : previous.basis
    mul!(view(basis,1:q+2,:),plan.projection,basis_at_reference)
    # The interpolation acts on the kernel times the Jacobian of the
    # sinh coordinate. The transfer carries the original Kronrod weights.
    jac = abs(beta)*scale*half
    @inbounds for i in eachindex(offsets)
        t = lo+(1+plan.samples[i])*half
        offsets[i] = center+scale*sinh(t)-alpha
        weights[i] = i <= plan.count ? jac*cosh(t) : 0.0
    end
    return _CurvedGLSelfTriangle(offsets,weights,basis),plan.residual
end

function _curved_gl_self_embedded_angular_node!(triangles,weights,rule,g,margin,rules,L,column,(u,v),
                                                 rule_store=nothing,compact=nothing)
    p = length(rule.x)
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
        previous = isassigned(triangles, edge, column) ? triangles[edge, column] : nothing
        if compact !== nothing && order <= _CURVED_GL_SELF_COMPACT_MAX_ORDER
            triangles[edge,column],weights[edge,column] =
                _curved_gl_self_compact_angular!(previous,rule,alpha,beta,metric,L,compact,rule_store,order)
            continue
        end
        # The order depends on the actual target metric. Only the
        # untransformed Kronrod rule can be shared by other leases.
        nodes,high,difference = get!(rules,order) do
            _curved_gl_self_embedded_angular_rule(order,rule_store)
        end
        triangles[edge, column] = _curved_gl_self_angular_values(rule,nodes,high,alpha,beta,metric,previous,L)
        weights[edge, column] = difference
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
    nq = length(transfer.projection.nodes)
    return _CurvedGLSelfRadialInterpWork(transfer,zeros(p,nq),zeros(p,nq),zeros(p,nq))
end

_curved_gl_self_try_interpolation(panel,g) =
    length(panel.ru.x) == 12 && maximum(size(g.coeffs)) <= 26

function _curved_gl_self_embedded_cache(panel, g, scratch::_CurvedGLSelfScratch,
                                        measure=maximum(size(g.coeffs)) <= 20 ?
                                            _curved_gl_self_measure_coefficients(g) : nothing;
                                       interpolate=false,angular_source=nothing,stream=false,reduced=false)
    p = length(panel.ru.x)
    m = maximum(size(g.coeffs))
    order = p + (m <= 15 ? 4 : m <= 20 ? 8 : 10)
    margin = m <= 20 ? -4 : -2
    sample_order = p + (m <= 15 ? 5 : m <= 20 ? 9 : 13)
    reduced && (sample_order -= 5)
    lower_order = sample_order-(reduced ? 2 : 4)
    transfer = interpolate ? _curved_gl_self_radial_transfer(p,sample_order,lower_order,scratch) : nothing
    radial, radial_weights = transfer === nothing ? _curved_gl_self_embedded_radial(p,order,scratch) :
                                                    (transfer.samples,Float64[])
    compact = reduced ? scratch.compact_angular : nothing
    borrowed = angular_source === nothing ? nothing : angular_source.stream_angular
    share_angles = angular_source !== nothing && !reduced && (borrowed === nothing || borrowed.compact === nothing)
    angular,angular_weights,angular_state = if share_angles
        # A companion with the same angular rule changes only the radial rule.
        angular_source.stencils.angular,angular_source.angular_weights,borrowed
    elseif stream || borrowed !== nothing
        # A stream consumes a single target's four triangles at a time.
        triangles = get!(scratch.angular, (p, reduced ? -3 : -2)) do
            Matrix{_CurvedGLSelfTriangle}(undef, 4, 1)
        end
        state = _CurvedGLSelfEmbeddedAngular(g,panel.ru,margin,scratch.embedded_angular,
                                             scratch.rule_store,zeros(p),Ref(0),compact)
        triangles,Matrix{Vector{Float64}}(undef,4,1),state
    else
        triangles = get!(scratch.angular, (p, reduced ? -4 : -1)) do
            Matrix{_CurvedGLSelfTriangle}(undef, 4, p^2)
        end
        weights = Matrix{Vector{Float64}}(undef, 4, p^2)
        _curved_gl_self_embedded_angular!(triangles,weights,panel.ru,g,margin,
                                           scratch.embedded_angular,scratch.rule_store,compact)
        triangles,weights,nothing
    end
    # Owned passes can stay live together. A stream finishes the
    # current pass before a retry builds a different radial rule.
    slot = angular_state === nothing ? (reduced ? 3 : interpolate ? 2 : 1) : 4
    jacobians = measure === nothing ? nothing : _curved_gl_self_jacobians(measure,radial,scratch;slot)
    slices = _curved_gl_self_panel_slices(g,radial,scratch,jacobians;contract=true,slot)
    stencils = _CurvedGLSelfStencils(radial, angular, slices, panel.normals,
                                     angular_state === nothing ? maximum(t -> length(t.weights),angular) : 0,
                                     (panel.anchor,first(panel.points)))
    work = _CurvedGLSelfWorkspace(stencils,scratch.tensor.angular_weights,scratch.tensor.angular_moments)
    interp = transfer === nothing ? nothing : _CurvedGLSelfRadialInterpWork(transfer,p)
    return _CurvedGLSelfEmbeddedCache(stencils, work, jacobians, radial_weights, angular_weights,
                                     zeros(p^2), zeros(p^2), zeros(p), falses(p^2),interp,
                                     panel,g,scratch.local_frame,angular_state)
end

@inline function _curved_gl_self_embedded_angular_column!(cache,node,c)
    angular = cache.stream_angular
    angular === nothing && return node
    if angular.node[] != node
        _curved_gl_self_embedded_angular_node!(cache.stencils.angular,cache.angular_weights,angular.rule,
            angular.geometry,angular.margin,angular.rules,angular.basis,1,c,angular.rule_store,angular.compact)
        angular.node[] = node
    end
    needed = maximum(t -> length(t.weights), cache.stencils.angular)
    needed > length(cache.work.kernel) && resize!(cache.work.kernel,needed)
    return 1
end

function _curved_gl_self_angular_samples!(dest,s,work,n,c,ib,tri,difference,side,swap,kernel,jacobian)
    nr = length(s.radial.nodes)
    q = length(tri.angular)
    if length(difference) == 2q
        return _curved_gl_self_compact_samples!(dest,s,work,n,c,ib,tri,difference,side,swap,kernel,jacobian,nr,q)
    end
    weights = _curved_tensor_matrix!(work.angular_weights,q,2nr)
    for q in 1:nr
        _curved_gl_self_point_weights!(s,work,n,c,ib,tri,side,swap,kernel,jacobian,q)
        @inbounds @simd for k in eachindex(difference)
            value = work.kernel[k]
            weights[k,q] = value
            weights[k,q+nr] = value*difference[k]
        end
    end
    mul!(dest,transpose(view(tri.basis,1:length(difference),:)),weights)
    return nothing
end

function _curved_gl_self_compact_samples!(dest,s,work,n,c,ib,tri,residual,side,swap,kernel,jacobian,nr,q)
    weights = _curved_tensor_matrix!(work.angular_weights,q,nr)
    p = size(dest,1)
    for i in 1:nr
        _curved_gl_self_point_weights!(s,work,n,c,ib,tri,side,swap,kernel,jacobian,i)
        copyto!(weights,(i-1)*q+1,work.kernel,1,q)
        first = second = 0.0
        @inbounds @simd for j in 1:q
            first += residual[2j-1]*work.kernel[j]
            second += residual[2j]*work.kernel[j]
        end
        @inbounds for j in 1:p
            dest[j,i+nr] = muladd(first,tri.basis[q+1,j],second*tri.basis[q+2,j])
        end
    end
    mul!(view(dest,:,1:nr),transpose(view(tri.basis,1:q,:)),weights)
    return nothing
end

@inline function _curved_gl_self_embedded_triangle!(row, cache, n, c, ia, ib, edge, node,
                                                    side, swap::Val{Swap}, kernel, jacobian, ::Nothing) where Swap
    stencils, work = cache.stencils, cache.work
    radial = stencils.radial
    p = length(work.along)
    tri = stencils.angular[edge, node]
    angular_difference = cache.angular_weights[edge, node]
    nr = length(radial.nodes)
    samples = _curved_tensor_matrix!(work.angular_moments,p,2nr)
    _curved_gl_self_angular_samples!(samples,stencils,work,n,c,ib,tri,angular_difference,side,swap,kernel,jacobian)
    @inbounds for q in 1:nr
        fill!(work.along, 0.0)
        fill!(cache.along_error, 0.0)
        for j in 1:p
            @simd for i in 1:p
                basis = radial.along[i, j, q, ia]
                work.along[i] = muladd(basis,samples[j,q],work.along[i])
                cache.along_error[i] = muladd(basis,samples[j,q+nr],cache.along_error[i])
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
    nr = length(stencils.radial.nodes)
    samples = _curved_tensor_matrix!(work.angular_moments,p,2nr)
    _curved_gl_self_angular_samples!(samples,stencils,work,n,c,ib,tri,difference,side,swap,kernel,jacobian)
    plan = interp.plan
    high = view(samples,:,1:nr)
    mul!(interp.high,high,plan.high)
    mul!(interp.radial,high,plan.difference)
    mul!(interp.angular,view(samples,:,nr+1:2nr),plan.high)
    radial = plan.projection
    nq = length(radial.nodes)
    along = _curved_tensor_matrix!(work.angular_weights,3p,nq)
    fill!(along,0.0)
    @inbounds for q in 1:nq
        for j in 1:p
            high,radial_error,angular_error = interp.high[j,q],interp.radial[j,q],interp.angular[j,q]
            @simd for i in 1:p
                basis = radial.along[i,j,q,ia]
                along[i,q] = muladd(basis,high,along[i,q])
                along[i+p,q] = muladd(basis,radial_error,along[i+p,q])
                along[i+2p,q] = muladd(basis,angular_error,along[i+2p,q])
            end
        end
    end
    # All three angular moments share the across-edge density map.
    projected = _curved_tensor_matrix!(work.angular_moments,3p,p)
    mul!(projected,along,transpose(view(plan.weighted_across,:,:,ib,side)))
    @inbounds for i in 1:p
        @simd for j in 1:p
            a,b = Swap ? (j,i) : (i,j)
            k = (i-1)*p+j
            row[k] += projected[a,b]
            cache.radial_error[k] += projected[a+p,b]
            cache.angular_error[k] += projected[a+2p,b]
        end
    end
    return nothing
end

function _curved_gl_self_embedded_rows!(rows, cache, kernel::Val{K},
                                        nodes=Base.OneTo(length(cache.stencils.normals)), pending=nothing;
                                        preliminary=false,local_attempted=false) where K
    K in (:sl, :dt) || throw(ArgumentError("kernel must be :sl or :dt"))
    _curved_gl_self_check_rows(rows, length(cache.stencils.normals), length(nodes))
    jacobians = cache.jacobians
    if jacobians === nothing
        return _curved_gl_self_embedded_rows!(rows,cache,kernel,nodes,pending,cache.interpolation,nothing,nothing,
                                             preliminary,local_attempted)
    end
    return _curved_gl_self_embedded_rows!(rows,cache,kernel,nodes,pending,cache.interpolation,jacobians...,
                                         preliminary,local_attempted)
end

@inline function _curved_gl_self_embedded_node!(row,cache,node,kernel::Val{K},
                                               interp::I,jac_u::J,jac_v::J) where {K,I,J}
    stencils = cache.stencils
    x = stencils.radial.density_nodes
    p = length(x)
    i,j = cld(node,p),mod1(node,p)
    c = (x[i],x[j])
    n = stencils.normals[node]
    angular_column = _curved_gl_self_embedded_angular_column!(cache,node,c)
    fill!(row,0.0)
    fill!(cache.radial_error,0.0)
    fill!(cache.angular_error,0.0)
    for side in 1:2
        _curved_gl_self_embedded_triangle!(row,cache,n,c,i,j,2side-1,angular_column,
                                           side,Val(false),kernel,jac_u,interp)
        _curved_gl_self_embedded_triangle!(row,cache,n,c,j,i,2side,angular_column,
                                           side,Val(true),kernel,jac_v,interp)
    end
    return nothing
end

function _curved_gl_self_embedded_rows!(rows,cache,kernel::Val{K},nodes,pending,interp::I,jac_u::J,jac_v::J,
                                        preliminary,local_attempted) where {K,I,J}
    fill!(cache.rejected,false)
    local_first = K === :dt && _curved_gl_self_local_first(cache.surrogate)
    try_zero = local_first || (K === :dt && _curved_gl_self_try_zero_first(cache.surrogate))
    for (column,index) in enumerate(nodes)
        node = Int(index)
        pending === nothing || pending[node] || continue
        row = view(rows,:,column)
        # The interpolated pass has already tried the relative local rule
        # at pending local-first nodes.
        if !preliminary && try_zero &&
           _curved_gl_self_recover_weak!(row,cache.panel,cache.surrogate,node,cache.local_frame,false,false,
                                         local_first && !local_attempted)
            continue
        end
        _curved_gl_self_embedded_node!(row,cache,node,kernel,interp,jac_u,jac_v)
        scale = sum(abs,row)
        allowed = _CURVED_GL_SELF_AGREEMENT*scale
        checked = isfinite(scale) && (K !== :dt || scale > 64eps(Float64)) &&
                  sum(abs,cache.radial_error) <= allowed && sum(abs,cache.angular_error) <= allowed
        if K === :dt && _curved_gl_self_weak(scale)
            if preliminary
                cache.rejected[node] = true
                continue
            end
            if !checked && scale > 64eps(Float64)
                _curved_gl_self_local_frame!(cache.local_frame,cache.panel,cache.surrogate)
                rules = cache.local_frame.rules
                if rules isa _CurvedGLSelfInputLimited
                    checked = _curved_gl_self_input_noise_accepts!(cache,node,interp,jac_u,jac_v,rules.noise)
                end
            end
            recovered = _curved_gl_self_recover_weak!(row,cache.panel,cache.surrogate,node,
                                                       cache.local_frame,checked,true,!local_first)
            recovered && continue
        end
        cache.rejected[node] = !checked
    end
    return cache.rejected
end

@noinline function _curved_gl_self_input_noise_accepts!(cache,node,interp,jac_u,jac_v,noise)
    error = max(sum(abs,cache.radial_error),sum(abs,cache.angular_error))
    sl,radial,angular = noise
    copyto!(radial,cache.radial_error)
    copyto!(angular,cache.angular_error)
    _curved_gl_self_embedded_node!(sl,cache,node,Val(:sl),interp,jac_u,jac_v)
    copyto!(cache.radial_error,radial)
    copyto!(cache.angular_error,angular)
    # Both quadrature differences must fit the original world rule's
    # roundoff floor, in units of SL action over the panel diameter.
    floor = (eps(Float64)/4)*(sum(abs,sl)/cache.surrogate.diameter)
    return isfinite(floor) && error <= floor
end
