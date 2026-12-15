struct _CurvedGCQSeries
    coeffs::Matrix{_CurvedCoeff}
    cu::Matrix{_CurvedCoeff}
    cv::Matrix{_CurvedCoeff}
end

_CurvedGCQSeries(g::_CurvedSurrogate) = _CurvedGCQSeries(g.coeffs,g.cu,g.cv)

_curved_gcq_swap(g::_CurvedGCQSeries) =
    _CurvedGCQSeries(permutedims(g.coeffs),permutedims(g.cv),permutedims(g.cu))

struct _CurvedGCQPatch
    bounds::NTuple{4,Float64}
    geometry::_CurvedGCQSeries
    reversed::_CurvedGCQSeries
end

const _CURVED_GCQ_PATCH_SLOTS = 64

struct _CurvedGCQPatchStore
    lock::ReentrantLock
    slots::Vector{Union{Nothing,_CurvedGCQPatch}}
end

_CurvedGCQPatchStore() = _CurvedGCQPatchStore(ReentrantLock(),
    Vector{Union{Nothing,_CurvedGCQPatch}}(nothing,_CURVED_GCQ_PATCH_SLOTS))

function _curved_gcq_exact_patch!(store,g,bounds,workspace)
    slot = Int(hash(bounds) & (_CURVED_GCQ_PATCH_SLOTS-1))+1
    return lock(store.lock) do
        patch = store.slots[slot]
        if patch === nothing || patch.bounds != bounds
            patch = _curved_gcq_restrict(g,bounds,workspace)
            store.slots[slot] = patch
        end
        return patch
    end
end

function _curved_gcq_restrict(g,bounds,workspace=_CurvedGLBoxWorkspace(g))
    a,b,c,d = bounds
    u,v = b-a,d-c
    C = _curved_gl_box_coefficients!(workspace,g,bounds)
    m,n = size(C)
    # Bound discarded second derivatives as well as positions so the
    # on-chart double layer retains its divided-difference remainder.
    limit = 4eps(Float64)*g.diameter*min(u,v)^2
    error = 0.0
    loss(i,j) = max(i-1,j-1)^4*norm(C[i,j])
    for k in m:-1:3
        tail = sum(j -> loss(k,j),1:n)
        error+tail <= limit || break
        error += tail
        m = k-1
    end
    for k in n:-1:3
        tail = sum(i -> loss(i,k),1:m)
        error+tail <= limit || break
        error += tail
        n = k-1
    end
    coefficients = C[1:m,1:n]
    geometry = _CurvedGCQSeries(coefficients,_surrogate_cheb_derivative(coefficients),
                                _surrogate_v_derivative(coefficients))
    return _CurvedGCQPatch(bounds,geometry,_curved_gcq_swap(geometry))
end

# Work in the fine-segment basis inside the close tiles. Apply the GCQ
# interpolation matrix once at the end, outside the kernel loop.
mutable struct _CurvedGCQLocalWork
    ru::TensorRule1D
    rv::TensorRule1D
    nodes::Vector{Float64}
    weights::Vector{Float64}
    jacobi::Tuple{Vector{Float64},Vector{Float64}}
    radial::Tuple{Vector{Float64},Vector{Float64}}
    edge_radial::Tuple{Vector{Float64},Vector{Float64}}
    du::Vector{Float64}
    dv::Vector{Float64}
    bu::Matrix{Float64}
    bv::Matrix{Float64}
    kernel::Vector{Float64}
    moment::Matrix{Float64}
    lu::Vector{Float64}
    lv::Vector{Float64}
    fine::Matrix{Float64}
    grouped::Matrix{Float64}
    prefixes::Vector{Union{Nothing,Tuple{Vector{Float64},Matrix{Float64}}}}
    thin_rules::Dict{NTuple{2,Float64},Tuple{Vector{Float64},Matrix{Float64}}}
    patches::Dict{NTuple{4,Float64},_CurvedGCQPatch}
    exact_patches::Union{Nothing,_CurvedGCQPatchStore}
    restriction::Union{Nothing,_CurvedGLBoxWorkspace}
    geometry::_CurvedGCQSeries
    reversed::_CurvedGCQSeries
    local_geometry::Bool
    clustered::Bool
    last_u::Tuple{Int,Float64,Float64}
    last_v::NTuple{2,Float64}
    angles::Vector{Float64}
    angle_weights::Vector{Float64}
    fan_moment::Vector{Float64}
    fan_denominator::Vector{Float64}
    pos::Matrix{_CurvedCoeff}
    step::Matrix{_CurvedCoeff}
    second::Matrix{Float64}
    tu::Matrix{_CurvedCoeff}
    tv::Matrix{_CurvedCoeff}
    first::Vector{_CurvedCoeff}
    normal_second::Vector{Float64}
end

function _curved_gcq_jacobi01(order,power)
    x, w = gaussjacobi(order,0.0,power)
    return (1 .+ x)./2, w./2^(1+power)
end

function _CurvedGCQLocalWork(ru,rv,g,order,radial_order,local_geometry,restriction=nothing;
                             exact_patches=nothing)
    n, p = length(ru.z0), length(rv.x)
    nodes, weights = _curved_gl_near_gauss01(order)
    lanes = _CURVED_SELF_LANES
    q = lanes*cld(order,lanes)
    m = max(size(g.coeffs)...,size(g.cu,2),size(g.cv,2))
    geometry = _CurvedGCQSeries(g)
    return _CurvedGCQLocalWork(ru,rv,nodes,weights,_curved_gcq_jacobi01(order,ru.pw),
        _curved_gl_near_gauss01(radial_order),_curved_gcq_jacobi01(radial_order,ru.pw),
        zeros(q),zeros(q),zeros(order,n),zeros(q,p),zeros(q),zeros(p,order),
        zeros(n),zeros(p),zeros(p,size(ru.P,1)),zeros(p,length(ru.x)),
        Vector{Union{Nothing,Tuple{Vector{Float64},Matrix{Float64}}}}(nothing,length(ru.segs)),
        Dict{NTuple{2,Float64},Tuple{Vector{Float64},Matrix{Float64}}}(),
        Dict{NTuple{4,Float64},_CurvedGCQPatch}(),exact_patches,restriction,geometry,_curved_gcq_swap(geometry),local_geometry,
        _has_clusters(ru),(0,NaN,NaN),(NaN,NaN),Float64[],Float64[],zeros(max(n,p)),zeros(order),
        zeros(_CurvedCoeff,m,q),zeros(_CurvedCoeff,m,q),zeros(m,q),
        zeros(_CurvedCoeff,m,q),zeros(_CurvedCoeff,m,q),zeros(_CurvedCoeff,m+1),zeros(m+1))
end

struct _CurvedGCQEval
    geometry::_CurvedGCQSeries
    reversed::_CurvedGCQSeries
    t::_CurvedGLNearTarget
    xy::NTuple{2,Float64}
    normal::NTuple{3,Float64}
    inverse_widths::NTuple{2,Float64}
    inverse_area::Float64
end

_CurvedGCQEval(w::_CurvedGCQLocalWork,t) =
    _CurvedGCQEval(w.geometry,w.reversed,t.t,t.xy,t.normal,(1.0,1.0),1.0)

function _CurvedGCQEval(p::_CurvedGCQPatch,target)
    a,b,c,d = p.bounds
    u,v = b-a,d-c
    c0 = target.t.c
    uv = ((c0[1]-a)/u,(c0[2]-c)/v)
    t = _CurvedGLNearTarget(uv,target.t.w,target.t.n;normal_at_foot=target.t.normal_at_foot)
    wn,nu,nv = target.normal
    return _CurvedGCQEval(p.geometry,p.reversed,t,_surrogate_coordinate.(uv),
                          (wn,u*nu,v*nv),(inv(u),inv(v)),inv(u*v))
end

struct _CurvedGCQLocalTarget
    t::_CurvedGLNearTarget
    metric::NTuple{7,Float64}
    xy::NTuple{2,Float64}
    normal::NTuple{3,Float64}
    separation2::Float64
end

_curved_gcq_normal_dot(n,a) = Float64(_dot3(_DD.(n),_DD.(Float64.(a))))

_curved_gcq_surrogate_normal(g,t) = (_dot3(t.n,_surrogate_jet(g,t.c,(1.0,0.0)).linear),
                                    _dot3(t.n,_surrogate_jet(g,t.c,(0.0,1.0)).linear))

function _curved_gcq_normal_linear(panel,g,t)
    # An affine surrogate already has constant tangents. Keep prepared
    # affine rows independent of the chart callbacks.
    if panel === nothing || all(C -> all(iszero,C),(g.cuu,g.cuv,g.cvv))
        return _curved_gcq_surrogate_normal(g,t)
    end
    # A graded panel can differentiate its patch directly. The anchor
    # shift in its local position has zero derivative.
    direct = _curved_gl_self_direct_lift(panel.lmap)
    chart = direct === nothing ? panel.lmap : direct
    u,v = BigFloat.(t.c)
    lifted = try
        _map_derivative(s -> chart(s,v),u),_map_derivative(s -> chart(u,s),v)
    catch err
        _surrogate_chart_error(err) || rethrow()
        nothing
    end
    if lifted !== nothing && all(tangent -> all(isfinite,tangent) &&
                                           any(x -> x isa BigFloat && !iszero(x),tangent),lifted)
        n = BigFloat.(t.n)
        return map(tangent -> Float64(_dot3(n,tangent)),lifted)
    end
    tangents = try
        _surrogate_fit_tangents(panel,t.c...)
    catch err
        _surrogate_chart_error(err) || rethrow()
        return _curved_gcq_surrogate_normal(g,t)
    end
    return map(tangent -> _curved_gcq_normal_dot(t.n,tangent),tangents)
end

_CurvedGCQLocalTarget(g::_CurvedSurrogate,t,kernel::Val,separation2=0.16) =
    _CurvedGCQLocalTarget(nothing,g,t,kernel,separation2)

function _CurvedGCQLocalTarget(panel::Union{Nothing,CurvedPanel},g::_CurvedSurrogate,
                              t::_CurvedGLNearTarget,kernel::Val,separation2=0.16)
    yu,yv = _curved_surrogate_tangents(g,t.c)
    a,b,d = _dot3(yu,yu),_dot3(yu,yv),_dot3(yv,yv)
    e,f = _dot3(yu,t.w),_dot3(yv,t.w)
    n = _cross3(yu,yv)
    det = _dot3(n,n)
    det > 0 || throw(ArgumentError("singular chart metric at curved GCQ target"))
    metric = (a,b,d,det,(d*e-b*f)/det,(a*f-b*e)/det,_dot3(n,t.w)^2/det)
    # A tangent error of the surrogate can dominate a grazing Dᵀ
    # numerator. Form the first-order normal terms on the original
    # chart and let the surrogate supply the quadratic remainder.
    linear = if kernel isa Val{:dt} && !(t.normal_at_foot && all(iszero,t.w))
        _curved_gcq_normal_linear(panel,g,t)
    else
        (0.0,0.0)
    end
    wn = kernel isa Val{:dt} ? _curved_gcq_normal_dot(t.n,t.w) : 0.0
    return _CurvedGCQLocalTarget(t,metric,_surrogate_coordinate.(t.c),(wn,linear...),separation2)
end

function _curved_gcq_fine_axis!(work,c,u,k)
    a,b = u
    u0, u1 = work.ru.segs[k]
    power = work.ru.pw
    edge = power != 0 && a == -c
    z, w = edge ? work.jacobi : (work.nodes,work.weights)
    width = b-a
    scale = edge ? width^(1+power) : width
    for i in eachindex(z)
        h = muladd(width,z[i],a)
        work.du[i] = h
        p = muladd(width,z[i],(c-u0)+a)
        s = _barycentric!(work.lu,work.ru.z0,work.ru.bw,2p/(u1-u0)-1)
        weight = scale*w[i]/s
        power != 0 && !edge && (weight *= muladd(width,z[i],c+a)^power)
        @inbounds for j in eachindex(work.lu)
            work.bu[i,j] = weight*work.lu[j]
        end
    end
    @inbounds for i in length(z)+1:length(work.du)
        work.du[i] = work.du[length(z)]
    end
    return nothing
end

function _curved_gcq_local_rectangle!(work,eval,target,u,v,k,kernel,mapped)
    t = target.t
    x,y = eval.xy
    wn,nu,nv = eval.normal
    if (k,u...) != work.last_u
        if mapped !== nothing
            nodes,_ = mapped
            for i in eachindex(nodes)
                work.du[i] = nodes[i]-t.c[1]
            end
            @inbounds for i in length(nodes)+1:length(work.du)
                work.du[i] = work.du[length(nodes)]
            end
        else
            _curved_gcq_fine_axis!(work,t.c[1],u,k)
        end
        work.du .*= eval.inverse_widths[1]
        _curved_gl_near_slices_u!(work,eval.geometry,eval.t,x,kernel)
        work.last_u = (k,u...)
    end
    if v != work.last_v
        _curved_gl_near_axis!(work.dv,work.bv,work.lv,work.rv,work,t.c[2],v)
        work.dv .*= eval.inverse_widths[2]
        work.last_v = v
    end
    p = length(work.lv)
    @inbounds for i in eachindex(work.nodes)
        _curved_gl_near_kernel_column!(work,eval.geometry,eval.t,i,y,wn,nu,nv,kernel)
        for b in 1:p
            z = 0.0
            @simd for j in eachindex(work.dv)
                z += work.kernel[j]*work.bv[j,b]
            end
            work.moment[b,i] = eval.inverse_area*z
        end
    end
    if mapped !== nothing
        _,basis = mapped
        mul!(work.grouped,work.moment,basis,1.0,1.0)
        return nothing
    end
    offset = (k-1)*length(work.lu)
    @inbounds for a in eachindex(work.lu), i in eachindex(work.nodes)
        z = work.bu[i,a]
        @simd for b in 1:p
            work.fine[b,offset+a] += z*work.moment[b,i]
        end
    end
    return nothing
end

function _curved_gcq_prefix_rule(work,k)
    rule = work.prefixes[k]
    if rule === nothing
        legendre = (work.nodes,work.weights)
        rule = _curved_gcq_batch_u(work.ru,legendre,work.jacobi,0.0,work.ru.segs[k][2])
        work.prefixes[k] = rule
    end
    return rule
end

function _curved_gcq_local_partition!(work,eval,target,u,v,k,kernel,mapped=nothing)
    a,b,d = target.metric
    du,dv = u[2]-u[1],v[2]-v[1]
    usq,vsq = a*du^2,d*dv^2
    diameter2 = usq + vsq + 2abs(b)*du*dv
    if _curved_gl_strip_distance2(target.metric,u,v) >= target.separation2*diameter2
        # A regular rule integrates the weight on intervals bounded away
        # from zero. Split an unbalanced remaining interval geometrically.
        c = target.t.c[1]
        if mapped === nothing && work.ru.pw != 0 && -c < u[1]
            l = u[1]
            while c+l < (c+u[2])/2
                m = l+(c+l)
                _curved_gcq_local_rectangle!(work,eval,target,(l,m),v,k,kernel,mapped)
                l = m
            end
            return _curved_gcq_local_rectangle!(work,eval,target,(l,u[2]),v,k,kernel,mapped)
        end
        return _curved_gcq_local_rectangle!(work,eval,target,u,v,k,kernel,mapped)
    end
    if mapped === nothing && usq >= vsq
        m = (u[1]+u[2])/2
        u[1] < m < u[2] || throw(ArgumentError("unresolved curved GCQ target strip"))
        _curved_gcq_local_partition!(work,eval,target,(u[1],m),v,k,kernel,mapped)
        return _curved_gcq_local_partition!(work,eval,target,(m,u[2]),v,k,kernel,mapped)
    end
    m = (v[1]+v[2])/2
    v[1] < m < v[2] || throw(ArgumentError("unresolved curved GCQ target strip"))
    _curved_gcq_local_partition!(work,eval,target,u,(v[1],m),k,kernel,mapped)
    return _curved_gcq_local_partition!(work,eval,target,u,(m,v[2]),k,kernel,mapped)
end

function _curved_gcq_fan_angles!(work,metric,interval,side,across_u,edge)
    eu,b,ev,det = metric
    aa = across_u ? ev : eu
    center = clamp(-side*b/aa,interval...)
    scale = hypot(center+side*b/aa,side*sqrt(det)/aa)
    lo,hi = asinh.((interval .- center)./scale)
    pieces = max(1,ceil(Int,(hi-lo)/1.5))
    span = (hi-lo)/pieces
    q = length(work.nodes)
    resize!(work.angles,q*pieces)
    resize!(work.angle_weights,q*pieces)
    weighted = edge && !across_u
    power = work.ru.pw
    for k in 1:pieces
        at_edge = weighted && k == 1
        z,w = at_edge ? work.jacobi : (work.nodes,work.weights)
        for j in 1:q
            h = span*(k-1+z[j])
            theta = lo+h
            alpha = if weighted
                # The side starts at u=0. Form sinh(lo+h)-sinh(lo)
                # without canceling the small positive angular step.
                2scale*cosh(lo+h/2)*sinh(h/2)
            else
                center+scale*sinh(theta)
            end
            measure = abs(side)*scale*span*cosh(theta)*w[j]
            weighted && (measure *= (at_edge ? alpha/z[j] : alpha)^power)
            i = (k-1)*q+j
            work.angles[i] = alpha
            work.angle_weights[i] = measure
        end
    end
    return nothing
end

function _curved_gcq_fan_stencil!(out,nodes,first,last,scale)
    for i in first:last
        out[i-first+1] = nodes[i]*scale
    end
    @inbounds for i in last-first+2:length(out)
        out[i] = out[last-first+1]
    end
    return nothing
end

function _curved_gcq_fan_moment!(work,r,ja,na,t,across_u,edge,local_u,width,power)
    nodes,bary = across_u ? (work.rv.x,work.rv.bw) : (work.ru.z0,work.ru.bw)
    basis = across_u ? work.bv : work.bu
    cardinals = across_u ? work.lv : work.lu
    count = na-ja+1
    denominator = view(work.fan_denominator,1:count)
    fill!(denominator,0.0)
    @inbounds for j in 1:count
        da = r*work.angles[ja+j-1]
        work.dv[j] = across_u ? t.c[2]+da : 2(local_u+da)/width-1
    end
    # The divisions for one cardinal are independent across fan angles.
    @inbounds for a in eachindex(nodes)
        node,weight = nodes[a],bary[a]
        @simd for j in 1:count
            entry = weight/(work.dv[j]-node)
            basis[j,a] = entry
            denominator[j] += entry
        end
    end
    @inbounds for j in 1:count
        if !isfinite(denominator[j])
            denominator[j] = _barycentric!(cardinals,nodes,bary,work.dv[j])
            for a in eachindex(nodes)
                basis[j,a] = cardinals[a]
            end
        end
        index = ja+j-1
        density = across_u || power == 0 || edge ? 1.0 : (t.c[1]+r*work.angles[index])^power
        work.kernel[j] = work.angle_weights[index]*work.kernel[j]*density/denominator[j]
    end
    @inbounds for a in eachindex(nodes)
        moment = work.fan_moment[a]
        for j in 1:count
            moment += work.kernel[j]*basis[j,a]
        end
        work.fan_moment[a] = moment
    end
    return nothing
end

function _curved_gcq_local_fan!(work,eval,target,u,v,k,kernel)
    t = target.t
    n,p = length(work.lu),length(work.lv)
    power = work.ru.pw
    u0,u1 = work.ru.segs[k]
    width = u1-u0
    local_u = t.c[1]-u0
    offset = (k-1)*n
    edge = iszero(t.c[1]) && power != 0
    radial,weights = edge ? work.edge_radial : work.radial
    order = length(work.nodes)
    # Group radial offsets into the same vectorized surrogate slices
    # used by strips. For the other two sides interchange the axes.
    work.last_u = (0,NaN,NaN)
    work.last_v = (NaN,NaN)
    for across_u in (true,false)
        along,across = across_u ? (v,u) : (u,v)
        g = across_u ? eval.geometry : eval.reversed
        xy = across_u ? eval.xy : reverse(eval.xy)
        inv_r,inv_a = across_u ? eval.inverse_widths : reverse(eval.inverse_widths)
        et = across_u ? eval.t :
            _CurvedGLNearTarget(reverse(eval.t.c),eval.t.w,eval.t.n;normal_at_foot=true)
        for side in across
            iszero(side) && continue
            _curved_gcq_fan_angles!(work,target.metric,along,side,across_u,edge)
            for ir in 1:order:length(radial)
                nr = min(ir+order-1,length(radial))
                _curved_gcq_fan_stencil!(work.du,radial,ir,nr,side*inv_r)
                _curved_gl_near_slices_u!(work,g,et,xy[1],kernel)
                for i in ir:nr
                    r = radial[i]
                    db = r*side
                    if across_u
                        s = _barycentric!(work.lu,work.ru.z0,work.ru.bw,2(local_u+db)/width-1)
                        factor = power == 0 ? 1.0 : (edge ? side : t.c[1]+db)^power
                    else
                        s = _barycentric!(work.lv,work.rv.x,work.rv.bw,t.c[2]+db)
                        factor = 1.0
                    end
                    outer_weight = weights[i]*r*factor*eval.inverse_area/s
                    fill!(work.fan_moment,0.0)
                    for ja in 1:order:length(work.angles)
                        na = min(ja+order-1,length(work.angles))
                        _curved_gcq_fan_stencil!(work.dv,work.angles,ja,na,r*inv_a)
                        _curved_gl_near_kernel_column!(work,g,et,i-ir+1,xy[2],0.0,0.0,0.0,kernel)
                        _curved_gcq_fan_moment!(work,r,ja,na,t,across_u,edge,local_u,width,power)
                    end
                    if across_u
                        @inbounds for a in 1:n
                            w = outer_weight*work.lu[a]
                            @simd for b in 1:p
                                work.fine[b,offset+a] += w*work.fan_moment[b]
                            end
                        end
                    else
                        @inbounds for a in 1:n
                            w = outer_weight*work.fan_moment[a]
                            @simd for b in 1:p
                                work.fine[b,offset+a] += w*work.lv[b]
                            end
                        end
                    end
                end
            end
        end
    end
    return nothing
end

function _curved_gcq_monotone_projection(g)
    yu,yv = _curved_surrogate_tangents(g,(0.5,0.5))
    a,b,d = _dot3(yu,yu),_dot3(yu,yv),_dot3(yv,yv)
    det = _dot3(_cross3(yu,yv),_cross3(yu,yv))
    det > 0 || return false
    u = ((d .* yu) .- (b .* yv))./det
    v = ((a .* yv) .- (b .* yu))./det
    tail(q,C) = sum(i -> abs(_dot3(q,C[i])),2:length(C);init=0.0)
    a = _dot3(u,g.cu[1])-tail(u,g.cu)
    d = _dot3(v,g.cv[1])-tail(v,g.cv)
    b = abs(_dot3(u,g.cv[1]))+tail(u,g.cv)
    c = abs(_dot3(v,g.cu[1]))+tail(v,g.cu)
    # These bounds also enclose the Jacobian averaged along any chart
    # segment. The product test gives strict diagonal dominance after
    # scaling the two axes, even when one cross derivative is large.
    return min(a,d) > 0.25 && b*c < 0.5a*d
end

function _curved_gl_near_dd_position(g,c,w)
    x,ex = _two_sum(2c[1],-1.0)
    y,ey = _two_sum(2c[2],-1.0)
    zero_coeff = zero(_CurvedCoeff)
    # A dyadic tile midpoint has no rounding residual in the map to
    # Chebyshev coordinates. Generic target feet can need the correction.
    correction = if iszero(ex) && iszero(ey)
        zero_coeff
    else
        yu,yv = _curved_surrogate_tangents(g,c)
        (ex*_CurvedCoeff(yu)+ey*_CurvedCoeff(yv))/2
    end
    C = g.coeffs
    a = b = (zero_coeff,zero_coeff)
    for j in size(C,2):-1:2
        a,b = _curved_gl_near_dd_step(2y,a,b,_curved_gl_near_dd_column(C,x,j)),a
    end
    hi,lo = _curved_gl_near_dd_step(y,a,b,_curved_gl_near_dd_column(C,x,1))
    s,e = _two_sum(hi,_CurvedCoeff(w))
    high,low = _two_sum(s,e+lo+correction)
    return Tuple(high),Tuple(low)
end

_curved_gl_near_dd_target(g,t) = _curved_gl_near_dd_position(g,t.c,t.w)

_curved_gcq_dd_target(g,t) = _curved_gl_near_dd_target(g,t)

function _curved_gcq_box_foot(g,t,xh,xl,bounds)
    a,b,c,d = bounds
    widths = (b-a,d-c)
    lo = (a,c)
    uv = clamp.((t.c .- lo)./widths,0.0,1.0)
    point = muladd.(widths,uv,lo)
    w = _curved_gl_near_offset(g,point,xh,xl)
    for _ in 1:16
        yu,yv = _curved_surrogate_tangents(g,point)
        trial = _curved_gl_near_foot_step(uv,w,widths[1] .* yu,widths[2] .* yv)
        next = muladd.(widths,trial,lo)
        next == point && break
        updated = _curved_gl_near_offset(g,next,xh,xl)
        # This is a small regular tile. Dampen a step if the curvature
        # makes it increase the physical distance.
        for _ in 1:6
            _dot3(updated,updated) <= (1+8eps(Float64))*_dot3(w,w) && break
            trial = (uv .+ trial)./2
            next = muladd.(widths,trial,lo)
            updated = _curved_gl_near_offset(g,next,xh,xl)
        end
        _dot3(updated,updated) <= (1+8eps(Float64))*_dot3(w,w) || break
        point,uv,w = next,trial,updated
    end
    return _CurvedGLNearTarget(point,w,t.n)
end

function _curved_gcq_nonmonotone_box!(work,panel,g,t,xh,xl,bounds,hessian,kernel,on_chart,own=nothing)
    a,b,c,d = bounds
    hu,hv = (b-a)/2,(d-c)/2
    u,v = a+hu,c+hv
    yu,yv = _curved_surrogate_tangents(g,(u,v))
    sigma = _norm3(_cross3(yu,yv))/hypot(_norm3(yu),_norm3(yv))
    huu,huv,hvv = hessian
    du,dv = (huu+huv)*hu,(huv+hvv)*hv
    # A regular tile has a locally reliable metric. Its foot must be
    # found in that tile even when it lies across a fold from the target.
    if hypot(du,dv) > 0.25sigma
        if du >= dv
            if !(a < u < b)
                own === nothing && throw(ArgumentError("unresolved curved GCQ chart tile"))
                return false
            end
            first = _curved_gcq_nonmonotone_box!(work,panel,g,t,xh,xl,(a,u,c,d),hessian,kernel,on_chart,own)
            first === false && return false
            return _curved_gcq_nonmonotone_box!(work,panel,g,t,xh,xl,(u,b,c,d),hessian,kernel,on_chart,own)
        end
        if !(c < v < d)
            own === nothing && throw(ArgumentError("unresolved curved GCQ chart tile"))
            return false
        end
        first = _curved_gcq_nonmonotone_box!(work,panel,g,t,xh,xl,(a,b,c,v),hessian,kernel,on_chart,own)
        first === false && return false
        return _curved_gcq_nonmonotone_box!(work,panel,g,t,xh,xl,(a,b,v,d),hessian,kernel,on_chart,own)
    end
    same_foot = a <= t.c[1] <= b && c <= t.c[2] <= d
    placed = same_foot ? t : _curved_gcq_box_foot(g,t,xh,xl,bounds)
    !same_foot && all(iszero,placed.w) &&
        throw(ArgumentError("curved GCQ target has coincident chart branches"))
    target = _CurvedGCQLocalTarget(panel,g,placed,kernel)
    return _curved_gcq_local_box!(work,g,target,bounds,kernel,on_chart && same_foot,own)
end

function _curved_gcq_local_box!(work,g,target,bounds,kernel,on_chart,own=nothing)
    if work.local_geometry && max(size(g.coeffs)...) > 8
        a,b,c,d = bounds
        u0,v0 = target.t.c
        hu,hv = b-a,d-c
        width = max(hu,hv)
        compact = width <= 0.125
        if compact && !on_chart && work.exact_patches !== nothing && a <= u0 <= b && c <= v0 <= d
            # Use the same rectangle for every stream of this source.
            # The stable displacement remains relative to this target's
            # own foot, which must lie in the restricted polynomial's
            # domain. The enclosing tree still admits each target.
            patch = _curved_gcq_exact_patch!(work.exact_patches,g,bounds,work.restriction)
            return _curved_gcq_local_box!(work,_CurvedGCQEval(patch,target),target,bounds,kernel,on_chart,own)
        end
        if compact || (on_chart && min(hu,hv) <= 0.125)
            # An elongated tile can still use the series of its short
            # axis when the actual target lies in that extended interval.
            du,dv = compact ? (width,width) : (2hu,2hv)
            ua,ub = max(0.0,a-du),min(1.0,b+du)
            va,vb = max(0.0,c-dv),min(1.0,d+dv)
            local_u = (compact || hu <= 0.125 && size(g.coeffs,1) > 8) && ua <= u0 <= ub
            local_v = (compact || hv <= 0.125 && size(g.coeffs,2) > 8) && va <= v0 <= vb
            if local_u || local_v
                u = local_u ? (ua,ub) : (0.0,1.0)
                v = local_v ? (va,vb) : (0.0,1.0)
                expanded = (u...,v...)
                patch = get!(work.patches,expanded) do
                    work.restriction === nothing && (work.restriction = _CurvedGLBoxWorkspace(g))
                    _curved_gcq_restrict(g,expanded,work.restriction)
                end
                return _curved_gcq_local_box!(work,_CurvedGCQEval(patch,target),target,bounds,kernel,on_chart,own)
            end
        end
    end
    return _curved_gcq_local_box!(work,_CurvedGCQEval(work,target),target,bounds,kernel,on_chart,own)
end

function _curved_gcq_local_box!(work,eval::_CurvedGCQEval,target,bounds,kernel,on_chart,::Nothing=nothing)
    a,b,c,d = bounds
    work.last_u = (0,NaN,NaN)
    work.last_v = (NaN,NaN)
    u0,v0 = target.t.c
    v = (c-v0,d-v0)
    segs = work.ru.segs
    prefix = 0
    if iszero(a) && work.clustered
        # The small segments next to the edge can share a smooth u
        # interpolation grid when the cluster is narrow compared with
        # the target's distance. Only v then needs metric subdivision.
        separation = sqrt(_curved_gl_strip_distance2(target.metric,(-u0,-u0),v))
        span = min(b,0.20separation/sqrt(target.metric[1]))
        prefix = searchsortedlast(segs,(0.0,span);by=last)
        if prefix > 0
            mapped = _curved_gcq_prefix_rule(work,prefix)
            _curved_gcq_local_partition!(work,eval,target,(-u0,segs[prefix][2]-u0),v,-prefix,kernel,mapped)
        end
    end
    for k in prefix+1:length(segs)
        sa,sb = segs[k]
        ua,ub = max(sa,a),min(sb,b)
        ua < ub || continue
        l,r = ua-u0,ub-u0
        width = ub-ua
        # An absolute fine interval can be narrower than the ulp of its
        # displacement. Preserve its measure and density in a mapped rule.
        loss = abs((r-l)-width)
        thin = l == r || (loss > 32eps(Float64)*width &&
            target.metric[1]*width^2 <= 0.04*_curved_gl_strip_distance2(target.metric,(l,r),v))
        if thin
            mapped = get!(work.thin_rules,(ua,ub)) do
                _curved_gcq_batch_u(work.ru,(work.nodes,work.weights),work.jacobi,ua,ub)
            end
            _curved_gcq_local_partition!(work,eval,target,(l,r),v,k,kernel,mapped)
        elseif on_chart && l <= 0 <= r && v[1] <= 0 <= v[2]
            # Around a positive apex in the weighted edge segment,
            # bound the radial step by half the distance to u=0 on both
            # sides. An extended right ray puts the weight singularity
            # close to r=0 even though the ray points away from the edge.
            left = work.ru.pw == 0 ? l : max(l,-u0/2)
            right = work.ru.pw != 0 && iszero(sa) && u0 > 0 ? min(r,u0/2) : r
            l < left && _curved_gcq_local_partition!(work,eval,target,(l,left),v,k,kernel)
            _curved_gcq_local_fan!(work,eval,target,(left,right),v,k,kernel)
            right < r && _curved_gcq_local_partition!(work,eval,target,(right,r),v,k,kernel)
        else
            _curved_gcq_local_partition!(work,eval,target,(l,r),v,k,kernel)
        end
    end
    return nothing
end
