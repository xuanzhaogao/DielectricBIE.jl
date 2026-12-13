# The weighted u cardinal on each fine strip is u^pw times the strip's
# polynomial interpolant. Compose its map to the GCQ nodes at cache setup.
struct _CurvedGCQNearRules{P<:CurvedPanel}
    geometry::_CurvedSurrogate
    origin::_CurvedCoeff
    panel::P
    root::_CurvedGLBatchBox
    root_rule::_CurvedBatchRule
    monotone::Bool
    legendre::Tuple{Vector{Float64},Vector{Float64}}
    jacobi::Tuple{Vector{Float64},Vector{Float64}}
    transverse::Tuple{Vector{Float64},Vector{Float64}}
    transverse_reference::Tuple{Vector{Float64},Vector{Float64}}
    hessian::NTuple{3,Float64}
    global_scale::Float64
    cutoff2::Float64
    root_admission::_CurvedAdmissionEllipse
    admission_theta::NTuple{2,Float64}
    admission_ref::NTuple{4,NTuple{2,Vector{Float64}}}
    max_depth::Int
    min_gap::Float64
    local_order::Int
    self_order::Int
    radial_order::Int
    local_geometry::Bool
    shared::Union{Nothing,_CurvedBatchSharedRules}
end

struct _CurvedGCQNearCache{P<:CurvedPanel}
    source::_CurvedGCQNearRules{P}
    work::_CurvedGCQLocalWork
    self_work::_CurvedGCQLocalWork
    tail::Vector{NTuple{4,Float64}}
    boxes::Vector{Union{Nothing,_CurvedGLBatchBox}}
    rules::Vector{Union{Nothing,_CurvedBatchRule}}
    box_admission::Dict{Int,_CurvedAdmissionEllipse}
    admission_workspace::_CurvedGLBoxWorkspace
    admission_measure::Dict{Int,Bool}
    values::NTuple{2,Matrix{Float64}}
    moment::Matrix{Float64}
    projected::Matrix{Float64}
end

@inline function Base.getproperty(cache::_CurvedGCQNearCache, field::Symbol)
    return field in fieldnames(typeof(cache)) ? getfield(cache, field) :
           getfield(getfield(cache, :source), field)
end

Base.propertynames(cache::_CurvedGCQNearCache, private::Bool=false) =
    (fieldnames(typeof(cache))..., fieldnames(typeof(getfield(cache, :source)))...)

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

function _curved_gcq_batch_rule(g, panel, legendre, jacobi, box, transverse=legendre)
    ua, ub, va, vb = box.bounds
    u, bu = _curved_gcq_batch_u(panel.ru,legendre,jacobi,ua,ub)
    v, bv = _curved_gl_batch_axis(panel.rv,transverse...,va,vb)
    points, jac = _curved_batch_geometry(g,u,v)
    return _CurvedBatchRule(points,jac,bu,bv)
end

function _curved_gcq_batch_checked_rule(g,panel,legendre,jacobi,box,transverse,refined)
    transverse === refined && return _curved_gcq_batch_rule(g,panel,legendre,jacobi,box,transverse)
    ua,ub,va,vb = box.bounds
    u,bu = _curved_gcq_batch_u(panel.ru,legendre,jacobi,ua,ub)
    v,bv = _curved_gl_batch_axis(panel.rv,transverse...,va,vb)
    vr,br = _curved_gl_batch_axis(panel.rv,refined...,va,vb)
    points,jac = _curved_batch_geometry(g,u,v)
    reference,measure = _curved_batch_geometry(g,u,vr)
    area = transpose(bv)*reshape(jac,length(v),length(u))
    area_ref = transpose(br)*reshape(measure,length(vr),length(u))
    # Test each u slice before applying the weighted density transfer.
    # Cancellation in the projected area could hide a v quadrature error.
    for j in axes(area,2)
        a,b = view(area,:,j),view(area_ref,:,j)
        sum(i -> abs(a[i]-b[i]),eachindex(a)) <= 2e-14sum(abs,b) ||
            return _CurvedBatchRule(reference,measure,bu,br)
    end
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

function _curved_gcq_admission_measure(g,P,box,rule,refs,candidate_v_order)
    # The checked rule can already have substituted a finer transverse
    # rule. Raise both axes from the actual rule before comparison.
    ref_v = size(rule.v,1) == candidate_v_order ? refs[3] : refs[4]
    high = _curved_gl_batch_area(_curved_gcq_batch_rule(g,P,refs[1],refs[2],box,ref_v))
    return sum(abs,_curved_gl_batch_area(rule)-high) <= 2e-14sum(abs,high)
end

function _curved_gcq_self_order(panel,g,local_order)
    length(panel.rv.x) == 12 || return local_order
    # Skewed charts need more resolution in the weighted strips next
    # to the graded corners. Keep the shorter rule on aligned charts.
    for c in ((0.0,0.0),(0.0,0.5),(0.0,1.0),(0.5,0.5),(1.0,0.0),(1.0,1.0))
        yu,yv = _curved_surrogate_tangents(g,c)
        abs(_dot3(yu,yv)) > 0.125*_norm3(yu)*_norm3(yv) &&
            return max(length(panel.ru.z0),24)
    end
    return max(length(panel.ru.z0),16)
end

"""
    _curved_gcq_near_cache(panel, g; order, estimate_tol=4e-14, max_depth=5)

Cache tensor-product rules on one curved panel with a GCQ u rule and
an unweighted GL v rule. The u quadrature respects fine segment boundaries
and uses a Jacobi rule for any box that touches the weighted edge.
For concurrent streams, give each cache the descriptor from
`_curved_gcq_near_rules(panel, g; shared=true)`. The streams retain their
local geometry and workspaces and share the published box rules.
"""
function _curved_gcq_near_cache(panel::CurvedPanel, g::_CurvedSurrogate; kwargs...)
    return _curved_gcq_near_cache(panel, _curved_gcq_near_rules(panel, g; kwargs...))
end

function _curved_gcq_near_rules(panel::CurvedPanel, g::_CurvedSurrogate;
                                order::Int=max(length(panel.ru.z0)+10,length(panel.rv.x)+12,
                                               length(panel.rv.x)==12 ? 32 : 24),
                                estimate_tol::Real=4e-14,max_depth::Int=5,
                                local_order::Int=max(length(panel.ru.z0)+6,length(panel.rv.x)+6,18),
                                self_order::Int=_curved_gcq_self_order(panel,g,local_order),
                                radial_order::Int=max(length(panel.ru.z0),length(panel.rv.x),
                                                      cld(length(panel.ru.z0)+length(panel.rv.x),2)+10,22),
                                local_geometry::Bool=true,
                                min_gap_ratio::Real=length(panel.rv.x)==12 ? 0.015 : 0.04,
                                shared::Bool=false)
    _curved_surrogate_has_collapsed_edge(g) &&
        throw(ArgumentError("curved near quadrature does not support collapsed chart edges"))
    is_gcq(panel.ru) && length(panel.rv.segs) == 1 && panel.rv.pw == 0 ||
        throw(ArgumentError("cached GCQ rows require a weighted or graded u rule and a GL v rule"))
    g.anchor == panel.anchor || throw(ArgumentError("GCQ cache needs a surrogate of the source panel"))
    p = max(length(panel.ru.z0),length(panel.rv.x))
    min(order,local_order,self_order,radial_order) >= p &&
        0 < estimate_tol < 1 && 0 <= max_depth <= 8 &&
        0 < min_gap_ratio < 1 ||
        throw(ArgumentError("invalid cached GCQ quadrature order, tolerance or depth"))
    legendre = _curved_gl_near_gauss01(order)
    jacobi = _curved_gcq_jacobi01(order,panel.ru.pw)
    # The composed u rule interpolates the kernel, spending q degrees.
    # The transverse Gauss rule needs the same exponent after the v
    # cardinal basis uses p_v-1 degrees. Verify its chart measure before
    # using that shorter rule on a curved interval.
    v_order = cld(order+length(panel.rv.x)-1,2)
    transverse = v_order == order ? legendre : _curved_gl_near_gauss01(v_order)
    refined_order = v_order == order ? order : max(order,v_order+10)
    transverse_reference = refined_order == order ? legendre : _curved_gl_near_gauss01(refined_order)
    hessian = map(C -> sum(norm,C),(g.cuu,g.cuv,g.cvv))
    root = _curved_gcq_batch_root(g,hessian)
    rule = _curved_gcq_batch_checked_rule(g,panel,legendre,jacobi,root,transverse,transverse_reference)
    logtol = -Float64(log(estimate_tol))
    cutoff2 = (1.2sinh(logtol/order))^2
    pv = length(panel.rv.x)
    directional_logtol = max(logtol,32.0)
    admission_theta = (directional_logtol/order,directional_logtol/(2v_order-pv+1))
    refs = (_curved_gl_near_gauss01(order+10),_curved_gcq_jacobi01(order+10,panel.ru.pw),
            _curved_gl_near_gauss01(v_order+10),
            _curved_gl_near_gauss01(length(transverse_reference[1])+10))
    root_admission = _curved_gcq_admission_measure(g,panel,root,rule,refs,v_order) ?
        _curved_admission_ellipse(g.coeffs,admission_theta) : _CURVED_ADMISSION_DISABLED
    origin = _CurvedCoeff(_curved_surrogate_value(g,(0.0,0.0)))
    global_scale = max(sum(norm,g.cu),sum(norm,g.cv))/2
    monotone = _curved_gcq_monotone_projection(g)
    return _CurvedGCQNearRules(g,origin,panel,root,rule,monotone,legendre,jacobi,transverse,
        transverse_reference,hessian,global_scale,cutoff2,root_admission,admission_theta,refs,
        max_depth,Float64(min_gap_ratio)*g.diameter,local_order,self_order,radial_order,local_geometry,
        shared ? _CurvedBatchSharedRules() : nothing)
end

function _curved_gcq_near_cache(panel::CurvedPanel, source::_CurvedGCQNearRules)
    g, depth = source.geometry, source.max_depth
    local_order, self_order, radial_order = source.local_order, source.self_order, source.radial_order
    local_geometry = source.local_geometry
    work = _CurvedGCQLocalWork(panel.ru,panel.rv,g,local_order,radial_order,local_geometry)
    self_work = self_order == local_order ? work :
        _CurvedGCQLocalWork(panel.ru,panel.rv,g,self_order,radial_order,local_geometry)
    self_work.patches = work.patches
    boxes = Vector{Union{Nothing,_CurvedGLBatchBox}}(nothing,(4^(depth+1)-1)÷3)
    rules = Vector{Union{Nothing,_CurvedBatchRule}}(nothing,length(boxes))
    boxes[1], rules[1] = _curved_batch_copy_box(source.root), source.root_rule
    order = length(source.legendre[1])
    v_order, ref_order = length(source.transverse[1]), length(source.transverse_reference[1])
    pu, pv = length(panel.ru.x), length(panel.rv.x)
    return _CurvedGCQNearCache(source,work,self_work,sizehint!(NTuple{4,Float64}[],64),boxes,rules,
        Dict{Int,_CurvedAdmissionEllipse}(),_CurvedGLBoxWorkspace(g),Dict{Int,Bool}(),
        (zeros(v_order,order),zeros(ref_order,order)),zeros(pv,order),zeros(pv,pu))
end

function _CurvedGLNearTarget(g::_CurvedSurrogate,cache::_CurvedGCQNearCache,x,
                             n=(0.0,0.0,0.0);owner=nothing)
    g === cache.geometry || throw(ArgumentError("GCQ target needs the cache's surrogate"))
    hi, lo = _curved_gl_near_local_position(g,x,owner)
    w = (_CurvedCoeff(hi)-cache.origin)+_CurvedCoeff(lo)
    root = cache.boxes[1]::_CurvedGLBatchBox
    # The panel distance lower bound applies to every child. If it clears
    # the largest threshold at maximum depth, no local tile needs a foot.
    depth_scale = ldexp(cache.global_scale,-cache.max_depth)
    if _curved_gl_batch_distance2(root,cache.origin+w) > max(cache.cutoff2*depth_scale^2,cache.min_gap^2)
        return _CurvedGLNearTarget((0.0,0.0),Tuple(w),n;check_foot=false)
    end
    return _curved_gl_near_physical_target(g,hi,lo,n)
end

function _curved_gcq_batch_add!(row, cache, rule, x, n, kernel)
    nu = size(rule.u,1)
    values = view(cache.values[size(rule.v,1)==length(cache.transverse[1]) ? 1 : 2],:,1:nu)
    moment = view(cache.moment,:,1:nu)
    _curved_gl_batch_values!(values,rule.points,x,n,kernel,rule.jac)
    mul!(moment,transpose(rule.v),values)
    mul!(cache.projected,moment,rule.u)
    @inbounds @simd for i in eachindex(row)
        row[i] += cache.projected[i]
    end
    return nothing
end

@inline function _curved_gcq_batch_get_rule!(cache, box, index)
    rule = cache.rules[index]
    if rule === nothing
        shared = cache.shared
        shards = shared === nothing ? nothing : shared.rules
        rule = _curved_batch_shared_get!(shards, index) do
            _curved_gcq_batch_checked_rule(cache.geometry,cache.panel,cache.legendre,cache.jacobi,
                                          box,cache.transverse,cache.transverse_reference)
        end::_CurvedBatchRule
        cache.rules[index] = rule
    end
    return rule
end

function _curved_gcq_batch_child_admit!(cache, box, index, x, distance2)
    distance2 > cache.min_gap^2 || return false
    measured = get(cache.admission_measure, index, nothing)
    measured === false && return false
    shared = cache.shared
    ellipse = _curved_batch_child_ellipse!(cache.box_admission, cache.admission_workspace, cache.geometry,
                                          box, index, cache.admission_theta, shared)
    _curved_admission_outside(ellipse, x) || return false
    measured === true && return true
    return _curved_gcq_batch_check_measure!(cache, box, index, shared)
end

@noinline function _curved_gcq_batch_check_measure!(cache, box, index, shared)
    # Obtain the rule before acquiring the separate measure shard.
    rule = _curved_gcq_batch_get_rule!(cache, box, index)
    shards = shared === nothing ? nothing : shared.measure
    measured = _curved_batch_shared_get!(shards, index) do
        _curved_gcq_admission_measure(cache.geometry, cache.panel, box, rule, cache.admission_ref,
                                      length(cache.transverse[1]))
    end
    cache.admission_measure[index] = measured
    return measured
end

function _curved_gcq_batch_walk!(row, cache, box, index, depth, x, n, kernel, root_distance2)
    distance2 = max(root_distance2,_curved_gl_batch_distance2(box,x))
    scale = min(box.scale,ldexp(cache.global_scale,-depth))
    if distance2 > max(cache.cutoff2*scale^2,cache.min_gap^2) ||
       (index > 1 && _curved_gcq_batch_child_admit!(cache,box,index,x,distance2))
        rule = _curved_gcq_batch_get_rule!(cache,box,index)
        _curved_gcq_batch_add!(row,cache,rule,x,n,kernel)
        return nothing
    end
    u0, u1, v0, v1 = box.bounds
    if depth == cache.max_depth || norm(x-box.center)+norm(box.extent) < cache.min_gap
        # Inside the gap floor, the weighted strips use stable relative
        # displacements from the target foot.
        push!(cache.tail,box.bounds)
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

function _curved_gcq_grouped_tile!(work,target,bounds,kernel)
    length(work.nodes) >= 12 || return false
    a,b,c,d = bounds
    u0,v0 = target.t.c
    u,v = (a-u0,b-u0),(c-v0,d-v0)
    # The interpolated kernel is already used over narrow graded prefixes.
    # A narrow box interval can use the same rule away from u=0 and
    # share it across targets because its physical endpoints are fixed.
    target.metric[1]*(b-a)^2 <= 0.04*_curved_gl_strip_distance2(target.metric,u,v) || return false
    segs = work.ru.segs
    left = searchsortedlast(segs,(0.0,a);by=last)+1
    right = searchsortedfirst(segs,(b,0.0);by=first)-1
    left < right || return false
    rule = get!(work.thin_rules,(a,b)) do
        _curved_gcq_batch_u(work.ru,(work.nodes,work.weights),work.jacobi,a,b)
    end
    work.last_u = (0,NaN,NaN)
    work.last_v = (NaN,NaN)
    _curved_gcq_local_partition!(work,_CurvedGCQEval(work,target),target,u,v,-left,kernel,rule)
    return true
end

function _curved_gcq_batch_local!(row,cache,t,kernel,on_chart)
    work = on_chart ? cache.self_work : cache.work
    fill!(work.fine,0.0)
    fill!(work.grouped,0.0)
    work.last_u = (0,NaN,NaN)
    work.last_v = (NaN,NaN)
    g = cache.geometry
    if cache.monotone
        target = _CurvedGCQLocalTarget(g,t,kernel)
        for bounds in cache.tail
            if on_chart || !_curved_gcq_grouped_tile!(work,target,bounds,kernel)
                _curved_gcq_local_box!(work,g,target,bounds,kernel,on_chart)
            end
        end
    else
        xh,xl = _curved_gcq_dd_target(g,t)
        for bounds in cache.tail
            _curved_gcq_nonmonotone_box!(work,g,t,xh,xl,bounds,cache.hessian,kernel,on_chart)
        end
    end
    mul!(cache.projected,work.fine,work.ru.P)
    @inbounds @simd for i in eachindex(row)
        row[i] += cache.projected[i]+work.grouped[i]
    end
    return nothing
end

"""
    _curved_gcq_near_rows!(rows, g, cache, targets, Val(kernel); tiers=nothing)

Write raw GCQ cardinal rows in panel node order. Prepared targets use
the same foot and displacement convention as the GL near-row API.
Close offsets use cached rules away from the target and metric-aware
weighted strips on the unresolved boxes. Certified self targets use local
weighted Duffy fans.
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
        _curved_gl_near_validate_target(g,t,kernel)
        row = view(rows,:,j)
        fill!(row,0.0)
        on_chart = all(iszero,t.w)
        origin = t.c == (0.0,0.0) ? cache.origin : _CurvedCoeff(_curved_surrogate_value(g,t.c))
        x = origin+_CurvedCoeff(t.w)
        n = _CurvedCoeff(t.n)
        root_distance2 = _curved_gl_batch_distance2(root,x)
        tier = if !on_chart && root_distance2 > cache.min_gap^2 &&
                  (root_distance2 > cache.cutoff2*root.scale^2 ||
                   _curved_admission_outside(cache.root_admission,x))
            _curved_gcq_batch_add!(row,cache,rule,x,n,kernel)
            :smooth
        else
            empty!(cache.tail)
            _curved_gcq_batch_walk!(row,cache,root,1,0,x,n,kernel,root_distance2)
            if isempty(cache.tail)
                :boxes
            else
                _curved_gcq_batch_local!(row,cache,t,kernel,on_chart)
                on_chart ? :self : :mixed
            end
        end
        tiers === nothing || (tiers[j] = tier)
    end
    return rows
end
