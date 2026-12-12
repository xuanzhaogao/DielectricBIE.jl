# Cached tensor quadrature on one source panel. Rules and quadrature geometry
# live for the panel; the target buffers can be reused across batches.

struct _CurvedBatchRule
    points::Matrix{Float64}
    jac::Vector{Float64}
    u::Matrix{Float64}
    v::Matrix{Float64}
end

struct _CurvedGLBatchScratch
    values::Matrix{Float64}
    moment::Matrix{Float64}
end

mutable struct _CurvedGLBatchBox
    bounds::NTuple{4,Float64}
    center::_CurvedCoeff
    axes::NTuple{3,_CurvedCoeff}
    extent::_CurvedCoeff
    scale::Float64
    rule::Union{Nothing,_CurvedBatchRule}
end

struct _CurvedGLNearCache
    geometry::_CurvedSurrogate
    origin::_CurvedCoeff
    work::_CurvedGLNearWorkspace
    root::_CurvedGLBatchBox
    smooth::_CurvedBatchRule
    fine::_CurvedBatchRule
    limits::NTuple{2,Float64}
    box_limits::Vector{Float64}
    hessian::NTuple{3,Float64}
    gradient::NTuple{2,Float64}
    boxes::Vector{Union{Nothing,_CurvedGLBatchBox}}
    box_nodes::Vector{Float64}
    box_weights::Vector{Float64}
    max_depth::Int
    placement_limit2::Float64
    targets::Vector{Tuple{Int,_CurvedCoeff,_CurvedCoeff}}
    smooth_scratch::_CurvedGLBatchScratch
    fine_scratch::_CurvedGLBatchScratch
    projection::Array{Float64,3}
    values::Vector{Float64}
    moment::Matrix{Float64}
end

function _curved_gl_batch_box(g, hessian, bounds, gradient=(Inf,Inf))
    u0, u1, v0, v1 = bounds
    hu, hv = (u1-u0)/2, (v1-v0)/2
    c = (u0+hu, v0+hv)
    center = _CurvedCoeff(_curved_surrogate_value(g,c))
    yu, yv = map(_CurvedCoeff,_curved_surrogate_tangents(g,c))
    normal = cross(yu,yv)
    a, n = norm(yu), norm(normal)
    axes = if a > 0 && n > 0
        unit_u, unit_n = yu/a, normal/n
        (unit_u, cross(unit_n,unit_u), unit_n)
    else
        (_CurvedCoeff(1,0,0), _CurvedCoeff(0,1,0), _CurvedCoeff(0,0,1))
    end
    uu, uv, vv = hessian
    # A real enclosure from Taylor's formula and Chebyshev coefficient
    # norms. The same bounds on first derivatives scale the ellipse test.
    remainder = (uu*hu^2 + vv*hv^2)/2 + uv*hu*hv
    extent = _CurvedCoeff(map(e -> hu*abs(dot(e,yu)) + hv*abs(dot(e,yv)) + remainder,axes))
    if bounds == (0.0,1.0,0.0,1.0)
        # Every real Chebyshev basis function has magnitude at most one.
        # Intersect the Taylor enclosure with that independent bound.
        offset = g.coeffs[1]-center
        spectral = map(axes) do e
            abs(dot(e,offset)) + sum(k -> abs(dot(e,g.coeffs[k])),2:length(g.coeffs); init=0.0)
        end
        extent = min.(extent,_CurvedCoeff(spectral))
    end
    scale = max(hu*min(a+uu*hu+uv*hv,gradient[1]), hv*min(norm(yv)+uv*hu+vv*hv,gradient[2]))
    return _CurvedGLBatchBox(bounds,center,axes,extent,scale,nothing)
end

@inline function _curved_gl_batch_distance2(box, x)
    d = x-box.center
    δ = map((e,r) -> max(0.0,abs(dot(e,d))-r),box.axes,Tuple(box.extent))
    return _dot3(δ,δ)
end

function _curved_gl_batch_axis(rule, z, w, a, b)
    q, p = length(z), length(rule.x)
    x = muladd.(b-a, z, a)
    basis = Matrix{Float64}(undef,q,p)
    cardinals = zeros(p)
    for i in 1:q
        s = _barycentric!(cardinals,rule.x,rule.bw,x[i])
        weight = (b-a)*w[i]/s
        for j in 1:p
            basis[i,j] = weight*cardinals[j]
        end
    end
    return x, basis
end

function _curved_batch_geometry(g, u, v)
    q = length(v)
    points = Matrix{Float64}(undef,length(u)*q,3)
    jac = Vector{Float64}(undef,size(points,1))
    coeffs = (g.coeffs,g.cu,g.cv)
    slices = map(C -> Vector{_CurvedCoeff}(undef,size(C,2)),coeffs)
    vy = _surrogate_coordinate.(v)
    @inbounds for i in eachindex(u)
        ux = _surrogate_coordinate(u[i])
        for (slice,C) in zip(slices,coeffs), j in eachindex(slice)
            slice[j] = _surrogate_cheb_column(C,ux,j)
        end
        for j in 1:q
            l = (i-1)*q+j
            y, yu, yv = map(slice -> _curved_gl_near_slice(slice,vy[j],length(slice)),slices)
            points[l,1], points[l,2], points[l,3] = y
            jac[l] = _norm3(_cross3(yu,yv))/(4π)
        end
    end
    return points,jac
end

function _curved_gl_batch_rule(g, ru, rv, z, w, box)
    u0, u1, v0, v1 = box.bounds
    u, bu = _curved_gl_batch_axis(ru,z,w,u0,u1)
    v, bv = _curved_gl_batch_axis(rv,z,w,v0,v1)
    points, jac = _curved_batch_geometry(g,u,v)
    return _CurvedBatchRule(points,jac,bu,bv)
end

_curved_gl_batch_scratch(p, q, batch) = _CurvedGLBatchScratch(zeros(q,q*batch),zeros(p,q*batch))

function _curved_gl_batch_area(rule)
    q = size(rule.v,1)
    return transpose(rule.v)*reshape(rule.jac,q,q)*rule.u
end

function _curved_gl_batch_box_limit(logtol, p, q, depth)
    # A cell ellipse scaled back to the panel has a smaller density growth
    # factor. Use the ellipse of a cell abutting a panel endpoint.
    ratio = exp2(-depth/2)
    lo, hi = 0.0, logtol/(2q-p+1)
    for _ in 1:32
        θ = (hi+lo)/2
        density = 2asinh(ratio*sinh(θ/2))
        if 2q*θ-(p-1)*density >= logtol
            hi = θ
        else
            lo = θ
        end
    end
    return (1.2sinh(hi))^2
end

"""
    _curved_gl_near_cache(panel, g; smooth_order, fine_order, box_order,
                         estimate_tol=1e-11, max_depth=5, block_size=64)

Prepare two whole-panel tensor rules on the GL source and reserve batch
buffers. Build panel-aligned child rules on demand. Use one cache for one
source and one concurrent row stream.
"""
function _curved_gl_near_cache(panel::CurvedPanel, g::_CurvedSurrogate;
                               smooth_order::Int=max(length(panel.ru.x)+2,12),
                               fine_order::Int=max(length(panel.ru.x)+8,18),
                               box_order::Int=max(cld(length(panel.ru.x),2)+4,10),
                               estimate_tol::Real=1e-11, max_depth::Int=5, block_size::Int=64)
    p = length(panel.ru.x)
    p <= smooth_order <= fine_order && 2box_order >= p ||
        throw(ArgumentError("cached quadrature orders must cover the density order"))
    0 < estimate_tol < 1 && 0 <= max_depth <= 8 && block_size > 0 ||
        throw(ArgumentError("invalid cached quadrature tolerance, depth or block size"))
    yu, yv = _curved_surrogate_tangents(g,(0.5,0.5))
    skewed = abs(_dot3(yu,yv)) > 0.45*_norm3(yu)*_norm3(yv)
    strip_order = skewed ? max(24,p+18) : max(18,p+10)
    work = _CurvedGLNearWorkspace(panel; order=strip_order, max_degree=max(size(g.coeffs)...)-1)
    hessian = map(C -> sum(norm,C), (g.cuu,g.cuv,g.cvv))
    gradient = map(C -> sum(norm,C), (g.cu,g.cv))
    root = _curved_gl_batch_box(g,hessian,(0.0,1.0,0.0,1.0),gradient)
    ru, rv = panel.ru, panel.rv
    small = _curved_gl_batch_rule(g,ru,rv,_curved_gl_near_gauss01(smooth_order)...,root)
    fine = _curved_gl_batch_rule(g,ru,rv,_curved_gl_near_gauss01(fine_order)...,root)
    z, w = _curved_gl_near_gauss01(box_order)
    # The cardinal factor spends p-1 degrees. Require a margin on the
    # remaining 2q-(p-1) Gauss exponent and inflate the derivative scale.
    logtol = -Float64(log(estimate_tol))
    limits = map(q -> (1.2sinh(logtol/(2q-p+1)))^2,(smooth_order,fine_order))
    # The singularity estimate controls the kernel. Independently check
    # that the coarse rule resolves the chart Jacobian times the cardinals.
    areas = _curved_gl_batch_area(fine)
    sum(abs,_curved_gl_batch_area(small)-areas) > 2e-14sum(abs,areas) &&
        (limits = (Inf,limits[2]))
    box_limits = [_curved_gl_batch_box_limit(logtol,p,box_order,k) for k in 0:max_depth]
    boxes = Vector{Union{Nothing,_CurvedGLBatchBox}}(nothing,(4^(max_depth+1)-1)÷3)
    boxes[1] = root
    origin = _CurvedCoeff(_curved_surrogate_value(g,(0.0,0.0)))
    targets = Vector{Tuple{Int,_CurvedCoeff,_CurvedCoeff}}(undef,2block_size)
    min_gap = 0.06g.diameter
    deepest = box_limits[end]*(ldexp(root.scale,-max_depth))^2
    placement_limit2 = min(limits[2]*root.scale^2,max(deepest,min_gap^2))
    return _CurvedGLNearCache(g,origin,work,root,small,fine,limits,box_limits,hessian,gradient,boxes,z,w,max_depth,
                              placement_limit2,targets,_curved_gl_batch_scratch(p,smooth_order,block_size),
                              _curved_gl_batch_scratch(p,fine_order,block_size),
                              zeros(p,p,block_size),zeros(box_order^2),zeros(p,box_order))
end

@inline function _curved_gl_batch_root_tier(cache, d2)
    scale2 = cache.root.scale^2
    return d2 > cache.limits[1]*scale2 ? :smooth : d2 > cache.limits[2]*scale2 ? :fine : :boxes
end

"""
    _CurvedGLNearTarget(g, cache, x, n; owner=nothing)

Place a physical target for the cached batch. A bound certifying the whole
panel or the deepest boxes lets the batch use the source-local point.
The remaining targets use the B2 foot.
"""
function _CurvedGLNearTarget(g::_CurvedSurrogate, cache::_CurvedGLNearCache, x,
                             n=(0.0,0.0,0.0); owner=nothing)
    g === cache.geometry || throw(ArgumentError("near cache belongs to a different surrogate"))
    hi, lo = if owner === nothing
        parts = _two_sum.(NTuple{3,Float64}(x), .-g.anchor)
        map(first,parts), map(last,parts)
    else
        Q, j = owner
        _side_point_dd(Q.anchor,Q.lpoints[j],-1.0,g.anchor)
    end
    w = (_CurvedCoeff(hi)-cache.origin)+_CurvedCoeff(lo)
    if _curved_gl_batch_distance2(cache.root,cache.origin+w) > cache.placement_limit2
        return _CurvedGLNearTarget((0.0,0.0),Tuple(w),n)
    end
    return _CurvedGLNearTarget(g,x,n; owner)
end

@inline function _curved_gl_batch_values!(dest, points, x, n, ::Val{K}, jac=nothing) where K
    @inbounds @simd for i in axes(points,1)
        a, b, c = x[1]-points[i,1], x[2]-points[i,2], x[3]-points[i,3]
        r2 = muladd(a,a,muladd(b,b,c*c))
        # Admission separates this rule from the target, so every r² is
        # positive. The unchecked square root lets LLVM vectorize the loop.
        r = Core.Intrinsics.sqrt_llvm(r2)
        value = K === :dt ? muladd(n[1],a,muladd(n[2],b,n[3]*c))/(r2*r) : inv(r)
        dest[i] = jac === nothing ? value : jac[i]*value
    end
    return nothing
end

function _curved_gl_batch_flush!(rows, cache, rule, scratch, offset, count, kernel)
    count == 0 && return nothing
    q = size(rule.v,1)
    packed = vec(scratch.values)
    @inbounds for j in 1:count
        _, x, n = cache.targets[offset+j]
        values = view(packed,(j-1)*q^2+1:j*q^2)
        _curved_gl_batch_values!(values,rule.points,x,n,kernel,rule.jac)
    end
    moments = view(scratch.moment,:,1:q*count)
    mul!(moments,transpose(rule.v),view(scratch.values,:,1:q*count))
    @inbounds for j in 1:count
        k = first(cache.targets[offset+j])
        projected = view(cache.projection,:,:,j)
        mul!(projected,view(moments,:,(j-1)*q+1:j*q),rule.u)
        copyto!(view(rows,:,k),projected)
    end
    return nothing
end

function _curved_gl_batch_add!(row, cache, rule, x, n, kernel)
    q, p = size(rule.u)
    values = cache.values
    _curved_gl_batch_values!(values,rule.points,x,n,kernel,rule.jac)
    moment = cache.moment
    @inbounds for i in 1:q, b in 1:p
        v = 0.0
        @simd for j in 1:q
            v += values[(i-1)*q+j]*rule.v[j,b]
        end
        moment[b,i] = v
    end
    @inbounds for a in 1:p, i in 1:q
        u = rule.u[i,a]
        @simd for b in 1:p
            row[(a-1)*p+b] += u*moment[b,i]
        end
    end
    return nothing
end

function _curved_gl_batch_local!(row, cache, box, target, kernel)
    u0, u1, v0, v1 = box.bounds
    c = (clamp(target.c[1],u0,u1),clamp(target.c[2],v0,v1))
    t = if c == target.c
        target
    else
        step, _ = _curved_surrogate_step(cache.geometry,target.c,c .- target.c)
        _CurvedGLNearTarget(c,target.w .- step,target.n)
    end
    all(iszero,t.w) && return :fallback
    normal = t.normal_at_foot ? Val(true) : Val(false)
    _curved_gl_near_strips!(row,cache.geometry,cache.work,t,kernel,normal,box.bounds)
    return :local
end

function _curved_gl_batch_walk!(row, cache, box, index, depth, x, n, target, kernel, lower2)
    # The parent's enclosure also bounds this patch, including when the
    # child's differently oriented enclosure extends outside the parent.
    distance2 = max(lower2,_curved_gl_batch_distance2(box,x))
    if distance2 > cache.box_limits[depth+1]*box.scale^2
        rule = box.rule
        if rule === nothing
            w = cache.work
            rule = _curved_gl_batch_rule(cache.geometry,w.ru,w.rv,cache.box_nodes,cache.box_weights,box)
            box.rule = rule
        end
        _curved_gl_batch_add!(row,cache,rule,x,n,kernel)
        return :boxes
    end
    depth == cache.max_depth && return _curved_gl_batch_local!(row,cache,box,target,kernel)
    u0, u1, v0, v1 = box.bounds
    u, v = (u0+u1)/2, (v0+v1)/2
    regions = ((u0,u,v0,v),(u,u1,v0,v),(u0,u,v,v1),(u,u1,v,v1))
    tier = :boxes
    for k in 1:4
        i = 4(index-1)+k+1
        child = cache.boxes[i]
        if child === nothing
            child = _curved_gl_batch_box(cache.geometry,cache.hessian,regions[k],cache.gradient)
            cache.boxes[i] = child
        end
        child_tier = _curved_gl_batch_walk!(row,cache,child,i,depth+1,x,n,target,kernel,distance2)
        child_tier === :fallback && return :fallback
        child_tier === :local && (tier = :local)
    end
    return tier
end

"""
    _curved_gl_near_rows!(rows, g, cache, targets, Val(kernel); tiers=nothing)

Write one raw cardinal row per column. A whole-panel estimate selects a
two factored matrix products for smooth targets. Nearer targets share dyadic tile
rules, with stable strips inside unresolved tiles. An on-chart target uses
the B2 Duffy row.
"""
function _curved_gl_near_rows!(rows::AbstractMatrix{Float64}, g::_CurvedSurrogate,
                               cache::_CurvedGLNearCache, targets::AbstractVector{_CurvedGLNearTarget},
                               kernel::Union{Val{:sl},Val{:dt}}; tiers=nothing)
    Base.require_one_based_indexing(rows,targets)
    g === cache.geometry || throw(ArgumentError("near cache belongs to a different surrogate"))
    size(rows) == (size(cache.projection,1)^2,length(targets)) || throw(DimensionMismatch("cached near rows"))
    if tiers !== nothing
        Base.require_one_based_indexing(tiers)
        length(tiers) == length(targets) || throw(DimensionMismatch("cached near tiers"))
    end
    batch = size(cache.projection,3)
    ns = nf = 0
    @inbounds for j in eachindex(targets)
        t = targets[j]
        kernel isa Val{:dt} && all(iszero,t.n) && throw(ArgumentError("curved near Dᵀ requires a target normal"))
        base = t.c == (0.0,0.0) ? cache.origin : _CurvedCoeff(_curved_surrogate_value(g,t.c))
        x, n = base+_CurvedCoeff(t.w), _CurvedCoeff(t.n)
        distance2 = _curved_gl_batch_distance2(cache.root,x)
        tier = _curved_gl_batch_root_tier(cache,distance2)
        if tier === :smooth
            ns += 1
            cache.targets[ns] = (j,x,n)
            if ns == batch
                _curved_gl_batch_flush!(rows,cache,cache.smooth,cache.smooth_scratch,0,ns,kernel)
                ns = 0
            end
        elseif tier === :fine
            nf += 1
            cache.targets[batch+nf] = (j,x,n)
            if nf == batch
                _curved_gl_batch_flush!(rows,cache,cache.fine,cache.fine_scratch,batch,nf,kernel)
                nf = 0
            end
        else
            row = view(rows,:,j)
            fill!(row,0.0)
            # A close interior singularity reaches several leaf boxes.
            # A single target-centered rule avoids integrating each tail.
            interior = all(c -> 0 < c < 1,t.c)
            close = _dot3(t.w,t.w) < (0.02g.diameter)^2
            tier = all(iszero,t.w) || (interior && close) ? :fallback :
                _curved_gl_batch_walk!(row,cache,cache.root,1,0,x,n,t,kernel,distance2)
            tier === :fallback && _curved_gl_near_row!(row,g,cache.work,t,kernel)
        end
        tiers === nothing || (tiers[j] = tier)
    end
    _curved_gl_batch_flush!(rows,cache,cache.smooth,cache.smooth_scratch,0,ns,kernel)
    _curved_gl_batch_flush!(rows,cache,cache.fine,cache.fine_scratch,batch,nf,kernel)
    return rows
end
