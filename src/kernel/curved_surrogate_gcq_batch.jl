# The weighted u cardinal on each fine strip is u^pw times the strip's
# polynomial interpolant. Compose its map to the GCQ nodes at cache setup.
struct _CurvedGCQNearCache{G<:_CurvedGeom}
    geometry::_CurvedSurrogate
    origin::_CurvedCoeff
    exact::G
    work::_NearWS
    exact_target::_NearTargets{Matrix{Float64}}
    exact_rows::Array{Float64,3}
    exact_index::Vector{Int}
    exact_roots::Vector{_NearBox}
    tail::Vector{_NearBox}
    legendre::Tuple{Vector{Float64},Vector{Float64}}
    jacobi::Tuple{Vector{Float64},Vector{Float64}}
    boxes::Vector{Union{Nothing,_CurvedGLBatchBox}}
    rules::Vector{Union{Nothing,_CurvedBatchRule}}
    hessian::NTuple{3,Float64}
    global_scale::Float64
    cutoff2::Float64
    max_depth::Int
    min_gap::Float64
    values::Matrix{Float64}
    moment::Matrix{Float64}
    projected::Matrix{Float64}
end

function _curved_gcq_batch_u(rule, legendre, jacobi, ua, ub)
    z, w = legendre
    zj, wj = jacobi
    q, nz = length(z), length(rule.z0)
    parts = Tuple{Int,Float64,Float64}[]
    for (k,(a,b)) in enumerate(rule.segs)
        l, r = max(a,ua), min(b,ub)
        l < r || continue
        # Bound the distance to u=0 relative to each non-edge interval.
        # Ordinary dyadic GCQ segments already have r ≤ 2l.
        while rule.pw != 0 && 0 < l < r/2
            push!(parts,(k,l,2l))
            l *= 2
        end
        push!(parts,(k,l,r))
    end
    x = Vector{Float64}(undef,q*length(parts))
    basis = Matrix{Float64}(undef,length(x),length(rule.x))
    local_basis = Matrix{Float64}(undef,q,nz)
    L = zeros(nz)
    for (i,(k,a,b)) in enumerate(parts)
        parent_a, parent_b = rule.segs[k]
        edge = a == 0 && rule.pw != 0
        nodes, weights = edge ? (zj,wj) : (z,w)
        scale = edge ? b^(rule.pw+1) : b-a
        offset = (i-1)*q
        for j in 1:q
            t = muladd(b-a,nodes[j],a)
            x[offset+j] = t
            s = _barycentric!(L,rule.z0,rule.bw,2(t-parent_a)/(parent_b-parent_a)-1)
            weight = scale*weights[j]/s
            edge || (weight *= t^rule.pw)
            @inbounds for l in 1:nz
                local_basis[j,l] = weight*L[l]
            end
        end
        segrows = (k-1)*nz+1:k*nz
        mul!(view(basis,offset+1:offset+q,:),local_basis,view(rule.P,segrows,:))
    end
    length(parts) == 1 && return x, basis
    # Integrate the cardinal polynomials of one box-wide interpolation
    # grid against the piecewise GCQ basis. This keeps every fine strip
    # in the weight integral and uses only q geometric points per axis.
    z0 = 2 .* z .- 1
    bw = gl_barycentric_weights(z0,2 .* w)
    transfer = Matrix{Float64}(undef,q,length(x))
    @inbounds for j in eachindex(x)
        column = view(transfer,:,j)
        s = _barycentric!(column,z0,bw,2(x[j]-ua)/(ub-ua)-1)
        column ./= s
    end
    return muladd.(ub-ua,z,ua), transfer*basis
end

function _curved_gcq_batch_rule(g, panel, legendre, jacobi, box)
    ua, ub, va, vb = box.bounds
    u, bu = _curved_gcq_batch_u(panel.ru,legendre,jacobi,ua,ub)
    v, bv = _curved_gl_batch_axis(panel.rv,legendre...,va,vb)
    points, jac = _curved_batch_geometry(g,u,v)
    return _CurvedBatchRule(points,jac,bu,bv)
end

function _curved_gcq_batch_root(g,hessian)
    box = _curved_gl_batch_box(g,hessian,(0.0,1.0,0.0,1.0))
    mean = g.coeffs[1,1]
    higher = view(vec(g.coeffs),2:length(g.coeffs))
    spans = map(box.axes,Tuple(box.extent)) do e, radius
        d = dot(e,mean-box.center)
        r = sum(c -> abs(dot(e,c)),higher;init=0.0)
        minmax(max(-radius,d-r),min(radius,d+r))
    end
    shifts = map(interval -> sum(interval)/2,spans)
    box.center += sum(shifts .* box.axes)
    box.extent = _CurvedCoeff(map(interval -> (interval[2]-interval[1])/2,spans))
    box.scale = min(box.scale,max(sum(norm,g.cu),sum(norm,g.cv))/2)
    return box
end

"""
    _curved_gcq_near_cache(panel, g; order, estimate_tol=4e-14, max_depth=5)

Cache tensor-product rules on one curved panel with a GCQ u rule and
an unweighted GL v rule. The u quadrature respects fine segment boundaries
and uses a Jacobi rule for any box that touches the weighted edge.
"""
function _curved_gcq_near_cache(panel::CurvedPanel, g::_CurvedSurrogate;
                                order::Int=max(length(panel.ru.z0)+10,length(panel.rv.x)+12,24),
                                estimate_tol::Real=4e-14,max_depth::Int=5)
    is_gcq(panel.ru) && length(panel.rv.segs) == 1 && panel.rv.pw == 0 ||
        throw(ArgumentError("cached GCQ rows require a weighted or graded u rule and a GL v rule"))
    g.anchor == panel.anchor || throw(ArgumentError("GCQ cache needs a surrogate of the source panel"))
    p = max(length(panel.ru.z0),length(panel.rv.x))
    order >= p && 0 < estimate_tol < 1 && 0 <= max_depth <= 8 ||
        throw(ArgumentError("invalid cached GCQ quadrature order, tolerance or depth"))
    legendre = _curved_gl_near_gauss01(order)
    t, w = gaussjacobi(order,0.0,panel.ru.pw)
    jacobi = ((1 .+ t)./2, w./2^(1+panel.ru.pw))
    hessian = map(C -> sum(norm,C),(g.cuu,g.cuv,g.cvv))
    boxes = Vector{Union{Nothing,_CurvedGLBatchBox}}(nothing,(4^(max_depth+1)-1)÷3)
    rules = Vector{Union{Nothing,_CurvedBatchRule}}(nothing,length(boxes))
    root = _curved_gcq_batch_root(g,hessian)
    boxes[1] = root
    rule = _curved_gcq_batch_rule(g,panel,legendre,jacobi,root)
    rules[1] = rule
    # The composed u rule interpolates the kernel, spending q degrees.
    # A v Gauss rule uses 2q-(p-1) degrees after the v cardinal basis.
    cutoff2 = (1.2sinh(-log(estimate_tol)/order))^2
    index = [1]
    exact = _CurvedGeom(panel)
    pu, pv = length(panel.ru.x), length(panel.rv.x)
    exact_target = _NearTargets([0.0],[0.0],zeros(3,1),zeros(3,1))
    origin = _CurvedCoeff(_curved_surrogate_value(g,(0.0,0.0)))
    global_scale = max(sum(norm,g.cu),sum(norm,g.cv))/2
    return _CurvedGCQNearCache(g,origin,exact,_NearWS(),exact_target,zeros(pu,1,pv),index,
        _near_roots(exact,panel.ru,panel.rv,index),sizehint!(_NearBox[],64),legendre,jacobi,boxes,rules,hessian,global_scale,
        cutoff2,max_depth,0.04g.diameter,zeros(order,order),zeros(pv,order),zeros(pv,pu))
end

function _CurvedGLNearTarget(g::_CurvedSurrogate,cache::_CurvedGCQNearCache,x,
                             n=(0.0,0.0,0.0);owner=nothing)
    g === cache.geometry || throw(ArgumentError("GCQ target needs the cache's surrogate"))
    hi, lo = if owner === nothing
        parts = _two_sum.(NTuple{3,Float64}(x),.-g.anchor)
        map(first,parts), map(last,parts)
    else
        Q, j = owner
        _side_point_dd(Q.anchor,Q.lpoints[j],-1.0,g.anchor)
    end
    w = (_CurvedCoeff(hi)-cache.origin)+_CurvedCoeff(lo)
    root = cache.boxes[1]::_CurvedGLBatchBox
    # The panel distance lower bound applies to every child. If it clears
    # the largest threshold at maximum depth, no exact tail needs a foot.
    depth_scale = ldexp(cache.global_scale,-cache.max_depth)
    if _curved_gl_batch_distance2(root,cache.origin+w) > max(cache.cutoff2*depth_scale^2,cache.min_gap^2)
        return _CurvedGLNearTarget((0.0,0.0),Tuple(w),n)
    end
    return _CurvedGLNearTarget(g,x,n;owner)
end

function _curved_gcq_batch_add!(row, cache, rule, x, n, kernel)
    nu = size(rule.u,1)
    values = view(cache.values,:,1:nu)
    moment = view(cache.moment,:,1:nu)
    _curved_gl_batch_values!(values,rule.points,x,n,kernel,rule.jac)
    mul!(moment,transpose(rule.v),values)
    mul!(cache.projected,moment,rule.u)
    @inbounds @simd for i in eachindex(row)
        row[i] += cache.projected[i]
    end
    return nothing
end

function _curved_gcq_batch_walk!(row, cache, box, index, depth, x, n, kernel, root_distance2)
    distance2 = max(root_distance2,_curved_gl_batch_distance2(box,x))
    scale = min(box.scale,ldexp(cache.global_scale,-depth))
    if distance2 > max(cache.cutoff2*scale^2,cache.min_gap^2)
        rule = cache.rules[index]
        if rule === nothing
            rule = _curved_gcq_batch_rule(cache.geometry,cache.exact.P,cache.legendre,cache.jacobi,box)
            cache.rules[index] = rule
        end
        _curved_gcq_batch_add!(row,cache,rule,x,n,kernel)
        return nothing
    end
    u0, u1, v0, v1 = box.bounds
    if depth == cache.max_depth || norm(x-box.center)+norm(box.extent) < cache.min_gap
        # Keep near boxes in the exact weighted traversal. The retained
        # shell uses a gap floor for the cached absolute positions.
        k = first(_near_piece(cache.exact.P.ru,u0,u1))
        push!(cache.tail,_NearBox(k,u0,u1,1,v0,v1,_ORIGIN0,_ORIGIN0,0,1))
        return nothing
    end
    u, v = (u0+u1)/2, (v0+v1)/2
    regions = ((u0,u,v0,v),(u,u1,v0,v),(u0,u,v,v1),(u,u1,v,v1))
    for k in 1:4
        i = 4(index-1)+k+1
        child = cache.boxes[i]
        if child === nothing
            child = _curved_gl_batch_box(cache.geometry,cache.hessian,regions[k])
            cache.boxes[i] = child
        end
        _curved_gcq_batch_walk!(row,cache,child,i,depth+1,x,n,kernel,root_distance2)
    end
    return nothing
end

@inline function _curved_gcq_dot(n,x)
    a, ea = _two_prod(n[1],x[1])
    b, eb = _two_prod(n[2],x[2])
    c, ec = _two_prod(n[3],x[3])
    s, eab = _two_sum(a,b)
    h, eabc = _two_sum(s,c)
    return h + (((ea+eb)+ec)+(eab+eabc))
end

struct _CurvedGCQTangentDT
    geometry::_CurvedSurrogate
    w::NTuple{3,Float64}
    w_normal::Float64
    u_normal::Float64
    v_normal::Float64
    radius2::Float64
end

# Near a tangential target, use the linear terms at the exact foot and a
# divided-difference remainder. The walk supplies a stable distance.
@inline function _curved_kval(kernel::_CurvedGCQTangentDT,P,c,Δ,n,d,r2,J,hess)
    diam = kernel.geometry.diameter
    if (GCQ_CURVED_PLAIN*diam)^2 <= r2 < (0.02diam)^2
        d = kernel.w .- _curved_step(P,c,Δ)
        r2 = _dot3(d,d)
    end
    nd = if r2 < kernel.radius2
        rem = _surrogate_jet(kernel.geometry,c,Δ).remainder
        muladd(-Δ[1],kernel.u_normal,muladd(-Δ[2],kernel.v_normal,kernel.w_normal))-_curved_gcq_dot(n,rem)
    else
        _curved_gcq_dot(n,d)
    end
    return J*nd/(4π*r2*sqrt(r2))
end

function _curved_gcq_tail_kernel(cache,t,kernel)
    kernel isa Val{:dt} || return kernel
    gap = _norm3(t.w)
    wn = _curved_gcq_dot(t.n,t.w)
    abs(wn) < 0.1gap*_norm3(t.n) && gap < 0.01cache.geometry.diameter || return kernel
    yu, yv = _tangents(cache.exact.P,t.c...)
    nu = t.normal_at_foot ? 0.0 : _curved_gcq_dot(t.n,yu)
    nv = t.normal_at_foot ? 0.0 : _curved_gcq_dot(t.n,yv)
    return _CurvedGCQTangentDT(cache.geometry,t.w,wn,nu,nv,(16gap)^2)
end

function _curved_gcq_batch_exact!(row,cache,t,kernel,roots)
    P = cache.exact.P
    T = cache.exact_target
    T.ur[1], T.vr[1] = t.c
    T.w[:,1] .= t.w
    T.nrm[:,1] .= t.n
    fill!(cache.exact_rows,0.0)
    if all(iszero,t.w)
        kernel isa Val{:dt} && !t.normal_at_foot &&
            throw(ArgumentError("on-chart GCQ Dᵀ requires a certified normal"))
        T.cell[1] = _self_cell(P,t.c...)
        try
            _self_rows!(cache.exact_rows,cache.exact,P.ru,P.rv,T,cache.work;tix=cache.exact_index,kern=kernel)
        finally
            T.cell[1] = (0,0)
        end
    else
        tail_kernel = _curved_gcq_tail_kernel(cache,t,kernel)
        _near_rows!(cache.exact_rows,cache.exact,P.ru,P.rv,T,cache.work,tail_kernel;
                    tix=cache.exact_index,roots)
    end
    pu, _, pv = size(cache.exact_rows)
    @inbounds for i in 1:pu, j in 1:pv
        row[(i-1)*pv+j] += cache.exact_rows[i,1,j]
    end
    return nothing
end

"""
    _curved_gcq_near_rows!(rows, g, cache, targets, Val(kernel); tiers=nothing)

Write raw GCQ cardinal rows in panel node order. Prepared targets use
the same foot and displacement convention as the GL near-row API.
Close offsets use cached rules away from the target and the exact-chart
walk on the unresolved boxes. Certified self targets use weighted Duffy.
"""
function _curved_gcq_near_rows!(rows::AbstractMatrix{Float64}, g::_CurvedSurrogate,
                               cache::_CurvedGCQNearCache, targets::AbstractVector{_CurvedGLNearTarget},
                               kernel::Union{Val{:sl},Val{:dt}};tiers=nothing)
    Base.require_one_based_indexing(rows,targets)
    g === cache.geometry || throw(ArgumentError("cached GCQ rows need the cache's surrogate"))
    size(rows) == (length(cache.projected),length(targets)) ||
        throw(DimensionMismatch("cached GCQ rows"))
    if tiers !== nothing
        Base.require_one_based_indexing(tiers)
        length(tiers) == length(targets) || throw(DimensionMismatch("cached GCQ tiers"))
    end
    root = cache.boxes[1]::_CurvedGLBatchBox
    rule = cache.rules[1]::_CurvedBatchRule
    for j in eachindex(targets)
        t = targets[j]
        kernel isa Val{:dt} && all(iszero,t.n) && throw(ArgumentError("GCQ Dᵀ requires a target normal"))
        row = view(rows,:,j)
        fill!(row,0.0)
        tier = if all(iszero,t.w)
            _curved_gcq_batch_exact!(row,cache,t,kernel,cache.exact_roots)
            :fallback
        else
            origin = t.c == (0.0,0.0) ? cache.origin : _CurvedCoeff(_curved_surrogate_value(g,t.c))
            x = origin+_CurvedCoeff(t.w)
            n = _CurvedCoeff(t.n)
            root_distance2 = _curved_gl_batch_distance2(root,x)
            if root_distance2 > max(cache.cutoff2*root.scale^2,cache.min_gap^2)
                _curved_gcq_batch_add!(row,cache,rule,x,n,kernel)
                :smooth
            else
                empty!(cache.tail)
                _curved_gcq_batch_walk!(row,cache,root,1,0,x,n,kernel,root_distance2)
                if isempty(cache.tail)
                    :boxes
                else
                    _curved_gcq_batch_exact!(row,cache,t,kernel,cache.tail)
                    :mixed
                end
            end
        end
        tiers === nothing || (tiers[j] = tier)
    end
    return rows
end
