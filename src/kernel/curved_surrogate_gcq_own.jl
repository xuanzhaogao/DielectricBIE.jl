# Regular, on-chart GCQ tails. The fine and lower rules use the same
# kernel points. Integrate the interpolating polynomials against every
# intersected density segment, then compare the projected cardinal rows
# with each quadrature direction lowered separately and both lowered.
struct _CurvedGCQOwnProfile
    nodes::Vector{Float64}
    weights::Vector{Float64}
    bary::Vector{Float64}
    lower::Vector{Int}
    added::Vector{Int}
    transfer::Matrix{Float64}
end

function _curved_gcq_own_bary(nodes)
    weights = similar(nodes)
    @inbounds for i in eachindex(nodes)
        product = 1.0
        for j in eachindex(nodes)
            i == j || (product *= nodes[i]-nodes[j])
        end
        weights[i] = inv(product)
    end
    weights ./= maximum(abs,weights)
    return weights
end

function _CurvedGCQOwnProfile(q::Int)
    nodes,weights = _curved_gl_near_gauss01(q)
    lower = round.(Int,range(1,q;length=q-4))
    added = setdiff(1:q,lower)
    lower_nodes = nodes[lower]
    lower_bary = _curved_gcq_own_bary(lower_nodes)
    transfer = zeros(length(lower),length(added))
    for (i,j) in enumerate(added)
        col = view(transfer,:,i)
        s = _barycentric!(col,lower_nodes,lower_bary,nodes[j])
        col ./= s
    end
    return _CurvedGCQOwnProfile(nodes,weights,_curved_gcq_own_bary(nodes),lower,added,transfer)
end

struct _CurvedGCQOwnAxis
    fine::Matrix{Float64}
    lower::Matrix{Float64}
end

_CurvedGCQOwnAxis(n::Integer,p::Integer) = _CurvedGCQOwnAxis(zeros(n,p),zeros(n,p))

const _CurvedGCQOwnAxisKey = Tuple{Int,NTuple{2,Float64}}

struct _CurvedGCQOwnAxisStore
    lock::ReentrantLock
    weighted::Dict{_CurvedGCQOwnAxisKey,_CurvedGCQOwnAxis}
    unweighted::Dict{_CurvedGCQOwnAxisKey,_CurvedGCQOwnAxis}
end

_CurvedGCQOwnAxisStore() = _CurvedGCQOwnAxisStore(ReentrantLock(),Dict(),Dict())

struct _CurvedGCQOwnMoments
    u::Vector{_CurvedGCQOwnAxis}
    v::Vector{_CurvedGCQOwnAxis}
    weighted::Dict{_CurvedGCQOwnAxisKey,_CurvedGCQOwnAxis}
    unweighted::Dict{_CurvedGCQOwnAxisKey,_CurvedGCQOwnAxis}
    gl::Tuple{Vector{Float64},Vector{Float64}}
    gj::Tuple{Vector{Float64},Vector{Float64}}
    basis::Matrix{Float64}
    transfer::Matrix{Float64}
    product::Matrix{Float64}
    cardinals::Vector{Float64}
    shared::Union{Nothing,_CurvedGCQOwnAxisStore}
end

function _CurvedGCQOwnMoments(profiles,ru,rv,shared=nothing)
    q = length(last(profiles).nodes)
    m = max(length(ru.z0),length(rv.x))
    qmoment = cld(q+m-1,2)+20
    u = [_CurvedGCQOwnAxis(length(s.nodes),length(ru.x)) for s in profiles]
    v = [_CurvedGCQOwnAxis(length(s.nodes),length(rv.x)) for s in profiles]
    return _CurvedGCQOwnMoments(u,v,Dict{_CurvedGCQOwnAxisKey,_CurvedGCQOwnAxis}(),
        Dict{_CurvedGCQOwnAxisKey,_CurvedGCQOwnAxis}(),_curved_gl_near_gauss01(qmoment),
        _curved_gcq_jacobi01(qmoment,ru.pw),zeros(qmoment,m),zeros(q,qmoment),zeros(q,m),zeros(m),shared)
end

struct _CurvedGCQOwnTables
    ru::TensorRule1D
    rv::TensorRule1D
    profiles::Vector{_CurvedGCQOwnProfile}
    moments::_CurvedGCQOwnMoments
end

function _CurvedGCQOwnTables(ru,rv,q::Int,shared=nothing)
    profiles = [_CurvedGCQOwnProfile(n) for n in 8:4:q-1]
    push!(profiles,_CurvedGCQOwnProfile(q))
    return _CurvedGCQOwnTables(ru,rv,profiles,_CurvedGCQOwnMoments(profiles,ru,rv,shared))
end

struct _CurvedGCQOwnRuleStore
    lock::ReentrantLock
    axes::Dict{Int,Vector{Tuple{TensorRule1D,TensorRule1D,_CurvedGCQOwnAxisStore}}}
end

_CurvedGCQOwnRuleStore() = _CurvedGCQOwnRuleStore(ReentrantLock(),Dict())

function _curved_gcq_own_same_rules(ru,rv,su,sv)
    return length(ru.x) == length(su.x) && isequal(ru.pw,su.pw) &&
           isequal(ru.segs,su.segs) && isequal(ru.z0,su.z0) && isequal(ru.bw,su.bw) &&
           isequal(ru.P,su.P) && isequal(rv.x,sv.x) && isequal(rv.bw,sv.bw)
end

_curved_gcq_own_shared_axes(::Nothing,ru,rv,q) = nothing

function _curved_gcq_own_shared_axes(store::_CurvedGCQOwnRuleStore,ru,rv,q)
    return lock(store.lock) do
        entries = get!(() -> Tuple{TensorRule1D,TensorRule1D,_CurvedGCQOwnAxisStore}[],store.axes,q)
        for (su,sv,axes) in entries
            _curved_gcq_own_same_rules(ru,rv,su,sv) && return axes
        end
        axes = _CurvedGCQOwnAxisStore()
        push!(entries,(ru,rv,axes))
        return axes
    end
end

struct _CurvedGCQOwnScratch
    by_order::Dict{Int,_CurvedGCQOwnTables}
    rule_store::Union{Nothing,_CurvedGCQOwnRuleStore}
end

_CurvedGCQOwnScratch(;rule_store=nothing) = _CurvedGCQOwnScratch(Dict{Int,_CurvedGCQOwnTables}(),rule_store)
_CurvedGCQOwnScratch(by_order) = _CurvedGCQOwnScratch(by_order,nothing)

_curved_gcq_own_tables!(::Nothing,ru,rv,q) = _CurvedGCQOwnTables(ru,rv,q)

function _curved_gcq_own_tables!(scratch::_CurvedGCQOwnScratch,ru,rv,q)
    old = get(scratch.by_order,q,nothing)
    old !== nothing && _curved_gcq_own_same_rules(ru,rv,old.ru,old.rv) && return old
    tables = _CurvedGCQOwnTables(ru,rv,q,_curved_gcq_own_shared_axes(scratch.rule_store,ru,rv,q))
    scratch.by_order[q] = tables
    return tables
end

# The midpoint tangent projection can be inconclusive on a graded
# chart. Chords give a second projection that spans the entire chart.
function _curved_gcq_own_projection_min(g,q,axis,du,dv,margin,bounds,depth)
    a,b,c,d = bounds
    u,v = (a+b)/2,(c+d)/2
    value = _dot3(q,_curved_surrogate_tangents(g,(u,v))[axis])
    eu,ev = (b-a)*du/2,(d-c)*dv/2
    lower = value-eu-ev-margin
    lower >= 0.02 && return lower
    depth > 0 && value > 0.02 || return lower
    boxes = eu >= ev ? ((a,u,c,d),(u,b,c,d)) : ((a,b,c,v),(a,b,v,d))
    first = _curved_gcq_own_projection_min(g,q,axis,du,dv,margin,boxes[1],depth-1)
    first >= 0.02 || return first
    return min(first,_curved_gcq_own_projection_min(g,q,axis,du,dv,margin,boxes[2],depth-1))
end

function _curved_gcq_own_chord_projection(g)
    a = _CurvedCoeff(_curved_surrogate_value(g,(1.0,0.5))) -
        _CurvedCoeff(_curved_surrogate_value(g,(0.0,0.5)))
    b = _CurvedCoeff(_curved_surrogate_value(g,(0.5,1.0))) -
        _CurvedCoeff(_curved_surrogate_value(g,(0.5,0.0)))
    aa,ab,bb = dot(a,a),dot(a,b),dot(b,b)
    det = sum(abs2,cross(a,b))
    isfinite(det) && det > 0 || return false
    q,r = (bb*a-ab*b)/det,(aa*b-ab*a)/det

    # Each Chebyshev polynomial has magnitude <= 1. The projected
    # coefficient mass therefore bounds cross derivatives and Hessians.
    # Allow for rounding in the stored derivatives and midpoint evaluation.
    # Two derivatives amplify coefficient mass by at most 4n^4; each
    # derivative recurrence and Clenshaw pass uses O(n) operations.
    n = max(size(g.coeffs)...)
    scale = 128eps(Float64)*n^5*sum(_norm3,g.coeffs)
    mq,mr = norm(q)*scale,norm(r)*scale
    upper(p,C,m) = sum(c -> abs(_dot3(p,c)),C)+m
    cross_product = upper(q,g.cv,mq)*upper(r,g.cu,mr)
    isfinite(cross_product) || return false
    bounds = (0.0,1.0,0.0,1.0)
    min_u = _curved_gcq_own_projection_min(g,q,1,upper(q,g.cuu,mq),upper(q,g.cuv,mq),mq,bounds,10)
    min_u >= 0.02 || return false
    min_v = _curved_gcq_own_projection_min(g,r,2,upper(r,g.cuv,mr),upper(r,g.cvv,mr),mr,bounds,10)
    # The same bounds apply to the Jacobian averaged over any segment,
    # so its projected 2×2 matrix is nonsingular for every pair of points.
    return min_v >= 0.02 && cross_product < 0.5min_u*min_v
end

mutable struct _CurvedGCQOwnStrips
    profiles::Vector{_CurvedGCQOwnProfile}
    slices::_CurvedGCQLocalWork
    moments::_CurvedGCQOwnMoments
    values::Matrix{Float64}
    fine_v::Matrix{Float64}
    lower_v::Matrix{Float64}
    fine::Matrix{Float64}
    lower::Matrix{Float64}
    local_tol::Float64
    local_floor::Float64
    remaining::Float64
    estimate::Float64
    strip_norm::Float64
    accepted::Int
    chord_projection::Bool
end

function _CurvedGCQOwnStrips(cache)
    panel,g = cache.panel,cache.geometry
    q = max(24,length(cache.self_work.nodes))
    tables = _curved_gcq_own_tables!(cache.own_scratch,panel.ru,panel.rv,q)
    slices = _CurvedGCQLocalWork(panel.ru,panel.rv,g,q,length(cache.self_work.radial[1]),true)
    pv,pu = size(cache.projected)
    return _CurvedGCQOwnStrips(tables.profiles,slices,tables.moments,
        zeros(q,q),zeros(pv,q),zeros(pv,q),zeros(pv,pu),zeros(pv,pu),0.0,0.0,0.0,0.0,0.0,0,
        !cache.monotone && _curved_gcq_own_chord_projection(g))
end

function _curved_gcq_own_transfer!(dest,profile,nodes,scale,shift)
    @inbounds for j in eachindex(nodes)
        col = view(dest,:,j)
        s = _barycentric!(col,profile.nodes,profile.bary,muladd(scale,nodes[j],shift))
        col ./= s
    end
    return nothing
end

function _curved_gcq_own_weighted!(fine,work,profile,rule,a,b)
    nu,nz = length(profile.nodes),length(rule.z0)
    power = rule.pw
    ratio = power > 2 ? 1+inv(power) : 2.0
    basis = view(work.basis,:,1:nz)
    transfer = view(work.transfer,1:nu,:)
    product = view(work.product,1:nu,1:nz)
    cardinals = view(work.cardinals,1:nz)
    fill!(fine,0)
    for (k,(sa,sb)) in enumerate(rule.segs)
        l,r = max(a,sa),min(b,sb)
        l < r || continue
        segment = view(rule.P,(k-1)*nz+1:k*nz,:)
        while l < r
            edge = iszero(l) && !iszero(power)
            # The moment rule has 40 spare polynomial degrees. For
            # -1 < pw <= 2 and r/l <= 2, the midpoint binomial tail
            # is bounded by sum(3^-k,k >= 41). At larger powers, keep
            # the midpoint-relative half-width below 2/(3pw). The
            # second weighted coefficient is then <= 2/9 and later
            # coefficients decay at least geometrically by 1/3.
            # The piece starting at zero is exactly Jacobi weighted.
            upper = !iszero(power) && 0 < l < r/ratio ? ratio*l : r
            if power > 2 && !edge
                upper > l && power*((upper-l)/(upper+l)) <= 2/3 || return false
            end
            width = upper-l
            z,w = edge ? work.gj : work.gl
            weight_scale = edge ? width^(1+power) : width
            @inbounds for i in eachindex(z)
                local_u = muladd(width,z[i],l-sa)
                s = _barycentric!(cardinals,rule.z0,rule.bw,2local_u/(sb-sa)-1)
                weight = weight_scale*w[i]/s
                edge || iszero(power) || (weight *= muladd(width,z[i],l)^power)
                for j in 1:nz
                    basis[i,j] = weight*cardinals[j]
                end
            end
            _curved_gcq_own_transfer!(transfer,profile,z,width/(b-a),(l-a)/(b-a))
            mul!(product,transfer,basis)
            mul!(fine,product,segment,1.0,1.0)
            l = upper
        end
    end
    return true
end

function _curved_gcq_own_unweighted!(fine,work,profile,rule,a,b)
    q,p = length(profile.nodes),length(rule.x)
    # A q-point Gauss rule integrates the product of the two cardinal
    # polynomials directly once the density order fits its exactness.
    direct = q >= p
    z,w = direct ? (profile.nodes,profile.weights) : work.gl
    basis = direct ? fine : view(work.basis,:,1:p)
    cardinals = view(work.cardinals,1:p)
    @inbounds for i in eachindex(z)
        x = muladd(b-a,z[i],a)
        s = _barycentric!(cardinals,rule.x,rule.bw,x)
        weight = (b-a)*w[i]/s
        for j in 1:p
            basis[i,j] = weight*cardinals[j]
        end
    end
    if !direct
        transfer = view(work.transfer,1:q,:)
        _curved_gcq_own_transfer!(transfer,profile,z,1.0,0.0)
        mul!(fine,transfer,basis)
    end
    return nothing
end

function _curved_gcq_own_embed!(lower,profile,fine)
    fill!(lower,0)
    # The lower cardinal's values at the added nodes are its fine-grid
    # coefficients. The representation is an exact polynomial identity.
    @inbounds for j in axes(fine,2), (index,i) in enumerate(profile.lower)
        value = fine[i,j]
        for (k,added) in enumerate(profile.added)
            value = muladd(profile.transfer[index,k],fine[added,j],value)
        end
        lower[i,j] = value
    end
    return nothing
end

function _curved_gcq_own_axis(work,profile,index,rule,interval,weighted)
    cache,buffer,keep = weighted ? (work.weighted,work.u,1400) : (work.unweighted,work.v,256)
    key = (index,interval)
    saved = get(cache,key,nothing)
    saved === nothing || return saved
    shared = work.shared
    if shared !== nothing
        published = weighted ? shared.weighted : shared.unweighted
        # Low-thread streams revisit the same unweighted intervals.
        # Keep those moments once per shared density rule.
        shared_limit = weighted ? keep : 4608
        axis,can_publish = lock(shared.lock) do
            get(published,key,nothing),length(published) < shared_limit
        end
        if axis === nothing
            candidate = buffer[index]
            _curved_gcq_own_fill_axis!(candidate,work,profile,rule,interval,weighted) || return nothing
            can_publish || return candidate
            # Moment construction uses only this stream's scratch. Hold the
            # source lock for publication, never for the quadrature.
            axis = lock(shared.lock) do
                stored = get(published,key,nothing)
                stored === nothing || return stored
                length(published) < shared_limit || return candidate
                stored = _CurvedGCQOwnAxis(copy(candidate.fine),copy(candidate.lower))
                published[key] = stored
                return stored
            end
        end
        # The overflow case borrows the current stream's work buffer.
        axis === buffer[index] || (cache[key] = axis)
        return axis
    end
    return _curved_gcq_own_axis!(cache,key,keep,buffer[index],work,profile,rule,interval,weighted)
end

function _curved_gcq_own_axis!(cache,key,keep,axis,work,profile,rule,interval,weighted)
    saved = get(cache,key,nothing)
    saved === nothing || return saved
    _curved_gcq_own_fill_axis!(axis,work,profile,rule,interval,weighted) || return nothing
    if length(cache) < keep
        axis = _CurvedGCQOwnAxis(copy(axis.fine),copy(axis.lower))
        cache[key] = axis
    end
    return axis
end

function _curved_gcq_own_fill_axis!(axis,work,profile,rule,interval,weighted)
    if weighted
        _curved_gcq_own_weighted!(axis.fine,work,profile,rule,interval...) || return false
    else
        _curved_gcq_own_unweighted!(axis.fine,work,profile,rule,interval...)
    end
    _curved_gcq_own_embed!(axis.lower,profile,axis.fine)
    return true
end

function _curved_gcq_own_offsets!(dest,nodes,interval,foot,inverse_width)
    a,b = interval
    @inbounds for i in eachindex(nodes)
        dest[i] = muladd(b-a,nodes[i],a-foot)*inverse_width
    end
    @inbounds for i in length(nodes)+1:length(dest)
        dest[i] = dest[length(nodes)]
    end
    return nothing
end

function _curved_gcq_own_values!(strips,up,vp,eval,target,u,v,kernel)
    work = strips.slices
    x,y = eval.xy
    wn,normal_u,normal_v = eval.normal
    nu,nv = length(up.nodes),length(vp.nodes)
    lanes = _CURVED_SELF_LANES
    key = (nu,u...)
    if key != work.last_u
        resize!(work.du,lanes*cld(nu,lanes))
        _curved_gcq_own_offsets!(work.du,up.nodes,u,target.t.c[1],eval.inverse_widths[1])
        _curved_gl_near_slices_u!(work,eval.geometry,eval.t,x,kernel)
        work.last_u = key
    end
    resize!(work.dv,lanes*cld(nv,lanes))
    _curved_gcq_own_offsets!(work.dv,vp.nodes,v,target.t.c[2],eval.inverse_widths[2])
    @inbounds for i in 1:nu
        _curved_gl_near_kernel_column!(work,eval.geometry,eval.t,i,y,wn,normal_u,normal_v,kernel)
        for j in 1:nv
            strips.values[j,i] = eval.inverse_area*work.kernel[j]
        end
    end
    return nothing
end

function _curved_gcq_own_profile(strips,ratio)
    log_rho = asinh(2sqrt(ratio))
    for (i,profile) in enumerate(strips.profiles)
        (length(profile.lower)-1)*log_rho >= 24 && return i
    end
    return lastindex(strips.profiles)
end

function _curved_gcq_own_rectangle!(work,strips,eval,target,u,v,kernel,ratios)
    ui,vi = map(ratio -> _curved_gcq_own_profile(strips,ratio),ratios)
    up,vp = strips.profiles[ui],strips.profiles[vi]
    bu = _curved_gcq_own_axis(strips.moments,up,ui,work.ru,u,true)
    bu === nothing && return false,true
    bv = _curved_gcq_own_axis(strips.moments,vp,vi,work.rv,v,false)
    _curved_gcq_own_values!(strips,up,vp,eval,target,u,v,kernel)
    nu,nv = length(up.nodes),length(vp.nodes)
    values = view(strips.values,1:nv,1:nu)
    fine_v = view(strips.fine_v,:,1:nu)
    lower_v = view(strips.lower_v,:,1:nu)
    fine,lower = strips.fine,strips.lower
    mul!(fine_v,transpose(bv.fine),values)
    mul!(fine,fine_v,bu.fine)
    scale = sum(abs,fine)
    mul!(lower_v,transpose(bv.lower),values)
    mul!(lower,fine_v,bu.lower)
    du = sum(i -> abs(fine[i]-lower[i]),eachindex(fine))
    mul!(lower,lower_v,bu.fine)
    dv = sum(i -> abs(fine[i]-lower[i]),eachindex(fine))
    mul!(lower,lower_v,bu.lower)
    joint = sum(i -> abs(fine[i]-lower[i]),eachindex(fine))
    error = max(du+dv,joint)
    debit = max(0.0,error-strips.local_tol*scale-strips.local_floor)
    if isfinite(scale) && debit <= strips.remaining
        work.grouped .+= fine
        strips.remaining -= debit
        strips.estimate += error
        strips.strip_norm += scale
        strips.accepted += 1
        return true,false
    end
    return false,du>dv
end

function _curved_gcq_own_split(interval,center,gap)
    a,b = interval
    width = b-a
    if a < center < b
        return clamp(center,a+width/32,b-width/32)
    end
    # Seed subdivisions geometrically near a weighted edge. Accepting
    # a rectangle always requires the projected directional checks.
    ratio = sqrt(gap/(gap+width))
    fraction = ratio/(1+ratio)
    fraction > 0 && (fraction = ldexp(1.0,exponent(fraction)))
    step = width*fraction
    m = center <= a ? a+step : b-step
    return a < m < b ? m : a+width/2
end

function _curved_gcq_own_partition!(work,strips,eval,target,u,v,kernel,depth)
    a,b,d = target.metric
    du,dv = u[2]-u[1],v[2]-v[1]
    usq,vsq = a*du^2,d*dv^2
    size2 = usq+vsq+2abs(b)*du*dv
    c = target.t.c
    ur,vr = (u[1]-c[1],u[2]-c[1]),(v[1]-c[2],v[2]-c[2])
    gap2 = _curved_gl_strip_distance2(target.metric,ur,vr)
    split_u = usq > vsq
    sampled = gap2 >= 0.17size2
    if sampled
        pass,split_u = _curved_gcq_own_rectangle!(work,strips,eval,target,u,v,kernel,(gap2/usq,gap2/vsq))
        pass && return true
    end
    depth > 0 || return false
    if split_u
        m = sampled ? u[1]+du/2 : _curved_gcq_own_split(u,c[1]+target.metric[5],sqrt(gap2/a))
        u[1] < m < u[2] || return false
        return _curved_gcq_own_partition!(work,strips,eval,target,(u[1],m),v,kernel,depth-1) &&
            _curved_gcq_own_partition!(work,strips,eval,target,(m,u[2]),v,kernel,depth-1)
    end
    m = sampled ? v[1]+dv/2 : _curved_gcq_own_split(v,c[2]+target.metric[6],sqrt(gap2/d))
    v[1] < m < v[2] || return false
    return _curved_gcq_own_partition!(work,strips,eval,target,u,(v[1],m),kernel,depth-1) &&
        _curved_gcq_own_partition!(work,strips,eval,target,u,(m,v[2]),kernel,depth-1)
end

struct _CurvedGCQOwnBoxes
    strips::_CurvedGCQOwnStrips
    max_depth::Int
end

function _curved_gcq_local_box!(work,eval::_CurvedGCQEval,target,bounds,kernel,on_chart,own::_CurvedGCQOwnBoxes)
    strips = own.strips
    strips.slices.last_u = (0,NaN,NaN)
    a,b,c,d = bounds
    u0,v0 = target.t.c
    v = (c,d)
    cursor = a
    if on_chart && a <= u0 <= b && c <= v0 <= d
        for (k,(sa,sb)) in enumerate(work.ru.segs)
            left,right = max(sa,a),min(sb,b)
            left < right && left <= u0 <= right || continue
            if work.ru.pw != 0
                left = max(left,u0/2)
                iszero(sa) && u0 > 0 && (right = min(right,1.5u0))
            end
            if cursor < left
                _curved_gcq_own_partition!(work,strips,eval,target,(cursor,left),v,kernel,own.max_depth) || return false
            end
            _curved_gcq_local_fan!(work,eval,target,(left-u0,right-u0),(c-v0,d-v0),k,kernel)
            cursor = right
        end
    end
    return cursor >= b || _curved_gcq_own_partition!(work,strips,eval,target,(cursor,b),v,kernel,own.max_depth)
end

function _curved_gcq_own_pass!(row,cache,t,kernel,own,remaining,tol,floor)
    strips = own.strips
    strips.remaining = remaining
    strips.local_tol = tol
    strips.local_floor = floor
    strips.estimate = strips.strip_norm = 0.0
    strips.accepted = 0
    work = cache.self_work
    fill!(work.fine,0.0)
    fill!(work.grouped,0.0)
    g = cache.geometry
    if cache.monotone
        target = _CurvedGCQLocalTarget(cache.panel,g,t,kernel)
        for bounds in cache.tail
            _curved_gcq_local_box!(work,g,target,bounds,kernel,true,own) || return false
        end
    else
        xh,xl = _curved_gcq_dd_target(g,t)
        target = strips.chord_projection ? _CurvedGCQLocalTarget(cache.panel,g,t,kernel) : nothing
        u,v = t.c
        for bounds in cache.tail
            a,b,c,d = bounds
            if target !== nothing && !(a <= u <= b && c <= v <= d)
                # Only the regular rectangles use the alternate projection.
                # The singular fan keeps the original locally graded tiles.
                _curved_gcq_local_box!(work,g,target,bounds,kernel,false,own) || return false
            else
                _curved_gcq_nonmonotone_box!(work,cache.panel,g,t,xh,xl,bounds,cache.hessian,kernel,true,own) || return false
            end
        end
    end
    mul!(cache.projected,work.fine,work.ru.P)
    @inbounds @simd for i in eachindex(row)
        strips.fine[i] = row[i]+(cache.projected[i]+work.grouped[i])
    end
    return true
end

function _curved_gcq_own_certified!(row,cache,t,kernel,own)
    strips = own.strips
    norm = sum(abs,row)
    budget = 1.2e-13
    _curved_gcq_own_pass!(row,cache,t,kernel,own,budget*norm,4e-14,eps(Float64)*norm) || return false
    limit = budget*sum(abs,strips.fine)
    for _ in 1:3
        strips.estimate <= limit && break
        tightened = min(strips.local_tol/2,limit/(4strips.strip_norm))
        floor = limit/(4max(1,strips.accepted))
        _curved_gcq_own_pass!(row,cache,t,kernel,own,0.0,tightened,floor) || return false
        limit = budget*sum(abs,strips.fine)
    end
    isfinite(limit) && strips.estimate <= limit || return false
    copyto!(row,strips.fine)
    return true
end

const _CURVED_GCQ_OWN_FALLBACKS = Threads.Atomic{Int}(0)
const _CURVED_GCQ_OWN_FALLBACK_NS = Threads.Atomic{UInt64}(0)

"""Number of GCQ own rows sent to checked original-chart quadrature."""
_curved_gcq_own_fallbacks() = _CURVED_GCQ_OWN_FALLBACKS[]

_curved_gcq_own_fallbacks(cache) = cache.own_fallbacks[]

_curved_gcq_own_fallback_ns() = _CURVED_GCQ_OWN_FALLBACK_NS[]

function _curved_gcq_own_local!(row,cache,t,kernel;max_depth=32)
    isempty(cache.tail) && return true
    if isfinite(cache.panel.ru.pw) && cache.panel.ru.pw > -1
        strips = cache.own_strips[]
        if strips === nothing
            strips = _CurvedGCQOwnStrips(cache)
            cache.own_strips[] = strips
        end
        own = _CurvedGCQOwnBoxes(strips,max_depth)
        _curved_gcq_own_certified!(row,cache,t,kernel,own) && return true
    end
    # The exact-chart checks cover the complete row. Replace the
    # existing boxes as well as the unresolved local contribution.
    cache.own_fallbacks[] += 1
    Threads.atomic_add!(_CURVED_GCQ_OWN_FALLBACKS,1)
    started = time_ns()
    _curved_gcq_exact_self_row!(row,cache.panel,t.c,t.n,kernel,cache.composite_exits)
    Threads.atomic_add!(_CURVED_GCQ_OWN_FALLBACK_NS, time_ns() - started)
    return false
end
