# Cached tensor quadrature on one source panel. Rules and quadrature geometry
# live for the panel; the target buffers can be reused across batches.

struct _CurvedBatchRule
    points::Matrix{Float64}
    jac::Vector{Float64}
    u::Matrix{Float64}
    v::Matrix{Float64}
end

mutable struct _CurvedGLTileRule
    const u::Matrix{Float64}
    const v::Matrix{Float64}
    const center::_CurvedCoeff
    const center_low::_CurvedCoeff
end

# Quad-tree indices stay sparse near panel edges. Allocate pages only
# when a stream visits them.
struct _CurvedNearPages{T} <: AbstractVector{Union{Nothing,T}}
    pages::Vector{Union{Nothing,Vector{Union{Nothing,T}}}}
    n::Int
end

function _CurvedNearPages{T}(n::Int) where T
    return _CurvedNearPages{T}(Vector{Union{Nothing,Vector{Union{Nothing,T}}}}(nothing,cld(n,64)),n)
end

Base.size(tree::_CurvedNearPages) = (tree.n,)
Base.IndexStyle(::Type{<:_CurvedNearPages}) = IndexLinear()

@inline function Base.getindex(tree::_CurvedNearPages,index::Int)
    @boundscheck checkbounds(tree,index)
    page = @inbounds tree.pages[((index-1)>>6)+1]
    return page === nothing ? nothing : @inbounds page[((index-1)&63)+1]
end

@inline function Base.setindex!(tree::_CurvedNearPages{T},value::Union{Nothing,T},index::Int) where T
    @boundscheck checkbounds(tree,index)
    slot = ((index-1)>>6)+1
    page = @inbounds tree.pages[slot]
    if page === nothing
        value === nothing && return value
        page = Vector{Union{Nothing,T}}(nothing,64)
        @inbounds tree.pages[slot] = page
    end
    @inbounds page[((index-1)&63)+1] = value
    return value
end

const _CURVED_GL_TILE_SLOTS = 64
const _CurvedGLTileGeometry = Tuple{Matrix{Float64},Vector{Float64}}

struct _CurvedGLTileBuffers
    bounds::Vector{NTuple{4,Float64}}
    geometry::Vector{_CurvedGLTileGeometry}
    recent_second::BitVector
    owner::Base.RefValue{Union{Nothing,_CurvedSurrogate}}
end

_CurvedGLTileBuffers() = _CurvedGLTileBuffers(fill((NaN,NaN,NaN,NaN),_CURVED_GL_TILE_SLOTS),
    Vector{_CurvedGLTileGeometry}(undef,_CURVED_GL_TILE_SLOTS),falses(_CURVED_GL_TILE_SLOTS÷2),
    Ref{Union{Nothing,_CurvedSurrogate}}(nothing))

# Share a pointer to the prepared ellipse between stream-local tiles.
mutable struct _CurvedGLChildAdmission
    const cutoff::Float64
    const ellipse::_CurvedAdmissionEllipse
end

struct _CurvedGLRuleStore
    geometry::_CurvedSurrogate
    ru::TensorRule1D
    rv::TensorRule1D
    lock::ReentrantLock
    boxes::Dict{Tuple{NTuple{4,Float64},Int},Union{Nothing,_CurvedGLTileRule}}
    admission::Dict{Tuple{NTuple{4,Float64},Int,Int,Float64},_CurvedGLChildAdmission}
    whole::Base.RefValue{Union{Nothing,Tuple{NTuple{2,Int},_CurvedBatchRule,_CurvedBatchRule}}}
end

function _curved_gl_rule_store(panel,g)
    return _CurvedGLRuleStore(g,panel.ru,panel.rv,ReentrantLock(),
        Dict{Tuple{NTuple{4,Float64},Int},Union{Nothing,_CurvedGLTileRule}}(),
        Dict{Tuple{NTuple{4,Float64},Int,Int,Float64},_CurvedGLChildAdmission}(),
        Ref{Union{Nothing,Tuple{NTuple{2,Int},_CurvedBatchRule,_CurvedBatchRule}}}(nothing))
end

struct _CurvedGLBatchScratch
    values::Matrix{Float64}
    moment::Matrix{Float64}
end

struct _CurvedGLNearScratch
    tiles::Dict{Int,_CurvedGLTileBuffers}
    batches::Dict{NTuple{4,Int},_CurvedGLBatchScratch}
    projections::Dict{NTuple{2,Int},Array{Float64,3}}
    axes::Dict{Tuple{Vector{Float64},Vector{Float64}},Dict{_CurvedBoxRuleInterval,Matrix{Float64}}}
    box_lease::_CurvedGLBoxLease
    near_work::Vector{_CurvedGLNearWorkspace}
    in_use::Threads.Atomic{Bool}
end

_CurvedGLNearScratch() = _CurvedGLNearScratch(Dict(),Dict(),Dict(),Dict())
_CurvedGLNearScratch(tiles,batches,projections,axes) =
    _CurvedGLNearScratch(tiles,batches,projections,axes,_CurvedGLBoxLease(),
                         _CurvedGLNearWorkspace[],Threads.Atomic{Bool}(false))

_curved_gl_same_axis(ru,rv) = ru === rv || (ru.x == rv.x && ru.bw == rv.bw)

function _curved_gl_near_box_workspace(::Nothing,g,ru,rv)
    _curved_gl_same_axis(ru,rv) || return _CurvedGLBoxWorkspace(g)
    basis = Dict{_CurvedBoxRuleInterval,Matrix{Float64}}()
    return _CurvedGLBoxWorkspace(g;u_basis=basis,v_basis=basis)
end

function _curved_gl_near_box_workspace(scratch::_CurvedGLNearScratch,g,ru,rv)
    # The axis maps depend on the cardinal rule and the dyadic interval.
    # The right restriction matrix depends on the polynomial dimension.
    bases(rule) = get!(() -> Dict{_CurvedBoxRuleInterval,Matrix{Float64}}(),scratch.axes,(rule.x,rule.bw))
    return _CurvedGLBoxWorkspace(g;u_basis=bases(ru),v_basis=bases(rv),lease=scratch.box_lease)
end

_curved_gl_stream_workspace(::Nothing,panel,order,max_degree) =
    _CurvedGLNearWorkspace(panel;order,max_degree)

function _curved_gl_stream_workspace(scratch::_CurvedGLNearScratch,panel,order,max_degree)
    pool = scratch.near_work
    index = findfirst(w -> length(w.nodes) == order && _curved_gl_same_axis(w.ru,panel.ru) &&
                                                    _curved_gl_same_axis(w.rv,panel.rv),pool)
    if index === nothing
        work = _CurvedGLNearWorkspace(panel;order,max_degree)
        length(pool) == 4 && popfirst!(pool)
        push!(pool,work)
    elseif size(pool[index].pos,1) <= max_degree
        work = _CurvedGLNearWorkspace(panel;order,max_degree)
        pool[index] = work
    else
        work = pool[index]
    end
    # The buffers belong to the lease. Each cache retains its own chart
    # pointer and counters even when the same lease serves another source.
    return _curved_gl_workspace_for_panel(work,panel)
end

mutable struct _CurvedGLBatchBox
    bounds::NTuple{4,Float64}
    center::_CurvedCoeff
    axes::NTuple{3,_CurvedCoeff}
    extent::_CurvedCoeff
    scale::Float64
    rule::Union{Nothing,_CurvedGLTileRule}
    admission::Union{Nothing,_CurvedGLChildAdmission}
    split_axis::UInt8
end

mutable struct _CurvedGLHigherWhole
    const orders::NTuple{2,Int}
    const admission::_CurvedAdmissionEllipse
    rule::Union{Nothing,_CurvedBatchRule}
    scratch::Union{Nothing,_CurvedGLBatchScratch}
    rejected::Bool
end

struct _CurvedGLBoxBatch
    targets::Vector{Tuple{Int,_CurvedCoeff,_CurvedCoeff,_CurvedCoeff}}
    windows::Vector{Union{Nothing,NTuple{4,Float64}}}
    distance2::Matrix{Float64}
    pending::Vector{Vector{Int}}
    accepted::Vector{Int}
    tiers::Vector{Symbol}
    scratch::_CurvedGLBatchScratch
end

struct _CurvedGLNearCache
    geometry::_CurvedSurrogate
    panel::CurvedPanel
    origin::_CurvedCoeff
    origin_shift::_CurvedCoeff
    work::_CurvedGLNearWorkspace
    close_work::_CurvedGLNearWorkspace
    root::_CurvedGLBatchBox
    smooth::_CurvedBatchRule
    fine::_CurvedBatchRule
    limits::NTuple{2,Float64}
    whole_admission::NTuple{2,_CurvedAdmissionEllipse}
    higher_whole::Vector{_CurvedGLHigherWhole}
    higher_area::Base.RefValue{Matrix{Float64}}
    box_limits::Vector{Float64}
    box_logtol::Float64
    box_theta::Vector{Float64}
    hessian::NTuple{3,Float64}
    gradient::NTuple{2,Float64}
    boxes::_CurvedNearPages{_CurvedGLBatchBox}
    box_nodes::Vector{Float64}
    box_weights::Vector{Float64}
    box_workspace::_CurvedGLBoxWorkspace
    tile_buffers::Base.RefValue{Union{Nothing,_CurvedGLTileBuffers}}
    scratch::Union{Nothing,_CurvedGLNearScratch}
    rule_store::Union{Nothing,_CurvedGLRuleStore}
    box_measure_rule::Union{Nothing,NTuple{2,Vector{Float64}}}
    box_measure_weights::Union{Nothing,NTuple{2,Vector{Float64}}}
    rejected_boxes::BitVector
    min_box_depth::Int
    max_depth::Int
    placement_limit2::Float64
    targets::Vector{Tuple{Int,_CurvedCoeff,_CurvedCoeff,_CurvedCoeff}}
    smooth_scratch::_CurvedGLBatchScratch
    fine_scratch::_CurvedGLBatchScratch
    projection::Array{Float64,3}
    values::Matrix{Float64}
    moment::Matrix{Float64}
    box_projection::Matrix{Float64}
    close_trial::Vector{Float64}
    close_retries::Base.RefValue{Int}
    group_boxes::Bool
    box_batch::Base.RefValue{Union{Nothing,_CurvedGLBoxBatch}}
    in_use::Threads.Atomic{Bool}
end

function _curved_gl_batch_box(g, hessian, bounds, gradient=(Inf,Inf))
    u0, u1, v0, v1 = bounds
    hu, hv = (u1-u0)/2, (v1-v0)/2
    c = (u0+hu, v0+hv)
    center = _CurvedCoeff(_curved_surrogate_value(g,c))
    yu, yv = map(_CurvedCoeff,_curved_surrogate_tangents(g,c))
    normal = cross(yu,yv)
    a, b, n = norm(yu), norm(yv), norm(normal)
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
    scale = max(hu*min(a+uu*hu+uv*hv,gradient[1]), hv*min(b+uv*hu+vv*hv,gradient[2]))
    lu,lv = (u1-u0)*_norm3(yu),(v1-v0)*_norm3(yv)
    split_axis = lu > 2lv ? 0x01 : lv > 2lu ? 0x02 : 0x00
    return _CurvedGLBatchBox(bounds,center,axes,extent,scale,nothing,nothing,split_axis)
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
    _curved_gl_batch_axis_basis!(basis,cardinals,rule,x,w,b-a)
    return x, basis
end

function _curved_gl_batch_axis_basis!(basis,cardinals,rule,x,w,width)
    q,p = size(basis)
    @inbounds for i in 1:q
        s = _barycentric!(cardinals,rule.x,rule.bw,x[i])
        weight = width*w[i]/s
        for j in 1:p
            basis[i,j] = weight*cardinals[j]
        end
    end
    return basis
end

function _curved_gl_box_axis_basis!(work,rule,z,w,a,b)
    q,p = length(z),length(rule.x)
    x = resize!(work.geometry_u,q)
    x .= muladd.(b-a,z,a)
    cardinals = resize!(work.cardinals,p)
    basis = Matrix{Float64}(undef,q,p)
    return _curved_gl_batch_axis_basis!(basis,cardinals,rule,x,w,b-a)
end

function _curved_batch_geometry(g,u,v,workspace=nothing)
    points = Matrix{Float64}(undef,length(u)*length(v),3)
    jac = Vector{Float64}(undef,size(points,1))
    _curved_batch_geometry!(points,jac,g,u,v,workspace)
    return points,jac
end

function _curved_batch_geometry!(points,jac,g,u,v,workspace)
    work = workspace === nothing ? _CurvedTensorGeometry() : workspace.lease.geometry
    return _curved_tensor_geometry!(points,jac,work,g,u,v)
end

function _curved_gl_batch_rule(g,ru,rv,z,w,box,zv=z,wv=w;workspace=nothing)
    u0, u1, v0, v1 = box.bounds
    u, bu = _curved_gl_batch_axis(ru,z,w,u0,u1)
    v,bv = (u0,u1) == (v0,v1) && z === zv && w === wv && _curved_gl_same_axis(ru,rv) ?
        (u,bu) : _curved_gl_batch_axis(rv,zv,wv,v0,v1)
    points, jac = _curved_batch_geometry(g,u,v,workspace)
    return _CurvedBatchRule(points,jac,bu,bv)
end

_curved_gl_batch_scratch(p, q, batch) = _curved_gl_batch_scratch(p,q,q,batch)
_curved_gl_batch_scratch(p, qu, qv, batch) = _CurvedGLBatchScratch(zeros(qv,qu*batch),zeros(p,qu*batch))
_curved_gl_batch_scratch(::Nothing,p,qu,qv,block) = _curved_gl_batch_scratch(p,qu,qv,block)

function _curved_gl_batch_scratch(scratch::_CurvedGLNearScratch,p,qu,qv,block)
    return get!(() -> _curved_gl_batch_scratch(p,qu,qv,block),scratch.batches,(p,qu,qv,block))
end

function _curved_gl_whole_scratch(scratch,p,smooth_order,fine_order,block)
    # A cache finishes each batch before it processes the other order.
    # Pad the fine slab so the smooth view can use ordinary matrices
    # with the same BLAS strides and share both backing buffers.
    multiple = smooth_order ÷ gcd(smooth_order,fine_order)
    columns = multiple*cld(fine_order*block,multiple)
    fine = _curved_gl_batch_scratch(scratch,p,columns,fine_order,1)
    smooth = _CurvedGLBatchScratch(reshape(fine.values,smooth_order,:),fine.moment)
    return smooth,fine
end

function _curved_gl_higher_whole(g, p, q, box_order, logtol)
    groups = _CurvedGLHigherWhole[]
    # A whole rule must cost less point work than splitting an unresolved
    # root into four lower-order tiles. Raise one axis at a time.
    q*(q+4) <= 4box_order^2 || return groups
    b = _curved_admission_ellipse(g.coeffs,logtol/(2q-p+1))
    for raise in (4,8,12)
        high = q+raise
        q*high <= 4box_order^2 || break
        theta = logtol/(2high-p+1)
        for direction in (2,1)
            d = _curved_admission_direction(g.coeffs,theta,direction)
            orders = direction == 1 ? (high,q) : (q,high)
            axes = direction == 1 ? (d,b.directions[2]) : (b.directions[1],d)
            admission = _CurvedAdmissionEllipse(b.center,axes)
            push!(groups,_CurvedGLHigherWhole(orders,admission,nothing,nothing,false))
        end
    end
    return groups
end

_curved_gl_batch_area(rule) = _curved_gl_batch_area(rule.u,rule.v,rule.jac)

function _curved_gl_batch_area(u,v,jac)
    return transpose(v)*reshape(jac,size(v,1),size(u,1))*u
end

function _curved_gl_batch_whole_rules(g,ru,rv,root,orders,workspace,::Nothing)
    small,fine = map(orders) do order
        _curved_gl_batch_rule(g,ru,rv,_curved_gl_near_gauss01(order)...,root;workspace)
    end
    return small,fine
end

function _curved_gl_batch_whole_rules(g,ru,rv,root,orders,workspace,store::_CurvedGLRuleStore)
    lock(store.lock) do
        cached = store.whole[]
        if cached === nothing || cached[1] != orders
            small,fine = _curved_gl_batch_whole_rules(g,ru,rv,root,orders,workspace,nothing)
            cached = (orders,small,fine)
            store.whole[] = cached
        end
        return cached[2],cached[3]
    end
end

function _curved_gl_batch_area_reference(g,ru,rv,root,z,w,workspace)
    a,b,c,d = root.bounds
    u,bu = _curved_gl_batch_axis(ru,z,w,a,b)
    v,bv = (a,b) == (c,d) && _curved_gl_same_axis(ru,rv) ?
        (u,bu) : _curved_gl_batch_axis(rv,z,w,c,d)
    work = workspace === nothing ? _CurvedGLBoxWorkspace(g) : workspace
    jac = _curved_box_measure!(work,g,root.bounds,u,v)
    return _curved_gl_batch_area(bu,bv,jac)
end

function _curved_gl_batch_whole_limits(g,panel,root,small,fine,logtol,directional_logtol,hessian,yu,yv,
                                       workspace=nothing)
    uu,uv,vv = hessian
    variation = max((uu+uv)/(2*_norm3(yu)),(uv+vv)/(2*_norm3(yv)))
    p = length(panel.ru.x)
    orders = (size(small.u,1),size(fine.u,1))

    # Verify the measure independently on every panel, including charts
    # whose old geometry-only cutoff had rejected both whole tiers.
    z,w = _curved_gl_near_gauss01(orders[2]+10)
    reference = _curved_gl_batch_area_reference(g,panel.ru,panel.rv,root,z,w,workspace)
    tolerance = 2e-14sum(abs,reference)
    sum(abs,_curved_gl_batch_area(fine)-reference) <= tolerance ||
        return (Inf,Inf),(_CURVED_ADMISSION_DISABLED,_CURVED_ADMISSION_DISABLED)
    small_resolved = sum(abs,_curved_gl_batch_area(small)-reference) <= tolerance

    # The directional certificate controls the exponential factor. The
    # additional log margin leaves room for the kernel and density factors.
    fine_ellipse = _curved_admission_ellipse(g.coeffs,directional_logtol/(2orders[2]-p+1))
    small_ellipse = small_resolved ?
        _curved_admission_ellipse(g.coeffs,directional_logtol/(2orders[1]-p+1)) : _CURVED_ADMISSION_DISABLED
    ellipses = (small_ellipse,fine_ellipse)
    # A mild real-axis Hessian and resolved measure alone cannot detect
    # a high-frequency arclength ripple. Check the complex coefficient
    # remainder before permitting the geometry-independent shortcut.
    limits = map(orders,ellipses) do q,ellipse
        variation <= 0.3 && _curved_admission_legacy_remainder(ellipse) ?
            (1.2sinh(logtol/(2q-p+1)))^2 : Inf
    end
    return limits,ellipses
end

function _curved_gl_batch_box_limit(logtol, p, q, depth)
    # A cell ellipse scaled back to the panel has a smaller density growth
    # factor. Use the ellipse of a cell abutting a panel endpoint.
    theta = _curved_admission_gl_theta(logtol,p,q,exp2(-depth))
    return (1.2sinh(theta))^2
end

const _CURVED_GL_LIFTED_P8_BOX_ORDER = 20
const _CURVED_GL_LIFTED_P8_DEPTH = 6
const _CURVED_GL_LIFTED_P8_WINDOW_DEPTH = 4

_curved_gl_lifted_p8(p,g) = p == 8 && g.lifted_curvature

"""
    _curved_gl_near_cache(panel, g; smooth_order, fine_order, box_order,
                         estimate_tol=1e-11, max_depth, block_size=64)

Prepare whole-panel tensor rules on the GL source and reserve batch
buffers. Separated targets can use a certified higher rule with more nodes
in one direction if it costs less point work than subdividing the panel.
Whole-panel rules require resolved cardinal-weighted area. Build
panel-aligned child rules on demand. Use one cache for one source and one
concurrent row stream. Streams on the same source can pass a common
`rule_store` to share read-only child rules. An optional `scratch`
lease supplies geometry and contraction buffers for one active cache at a time. Reuse
it after the preceding stream has finished. The p12 defaults use order 20 and eight dyadic levels
for adjacent targets.
"""
function _curved_gl_near_cache(panel::CurvedPanel, g::_CurvedSurrogate;
                               smooth_order::Int=max(length(panel.ru.x)+2,12),
                               fine_order::Int=max(length(panel.ru.x)+8,18),
                               box_order::Int=length(panel.ru.x) == 12 ? 20 :
                                             _curved_gl_lifted_p8(length(panel.ru.x),g) ? _CURVED_GL_LIFTED_P8_BOX_ORDER :
                                             max(cld(length(panel.ru.x),2)+4,10),
                               estimate_tol::Real=1e-11,
                               max_depth::Int=length(panel.ru.x) == 12 ? 8 :
                                             _curved_gl_lifted_p8(length(panel.ru.x),g) ? _CURVED_GL_LIFTED_P8_DEPTH : 5,
                               block_size::Int=64,group_boxes::Bool=length(panel.ru.x)==12,
                               rule_store::Union{Nothing,_CurvedGLRuleStore}=nothing,
                               scratch::Union{Nothing,_CurvedGLNearScratch}=nothing)
    p = length(panel.ru.x)
    _curved_surrogate_has_collapsed_edge(g) &&
        throw(ArgumentError("curved near quadrature does not support collapsed chart edges"))
    p <= smooth_order <= fine_order && 2box_order >= p ||
        throw(ArgumentError("cached quadrature orders must cover the density order"))
    0 < estimate_tol < 1 && 0 <= max_depth <= 8 && block_size > 0 ||
        throw(ArgumentError("invalid cached quadrature tolerance, depth or block size"))
    if rule_store !== nothing
        (rule_store.geometry === g && rule_store.ru === panel.ru && rule_store.rv === panel.rv) ||
            throw(ArgumentError("shared GL rules need the same source geometry and density rules"))
    end
    yu, yv = _curved_surrogate_tangents(g,(0.5,0.5))
    skewed = abs(_dot3(yu,yv)) > 0.45*_norm3(yu)*_norm3(yv)
    hessian = map(C -> sum(norm,C), (g.cuu,g.cuv,g.cvv))
    gradient = map(C -> sum(norm,C), (g.cu,g.cv))
    root = _curved_gl_batch_box(g,hessian,(0.0,1.0,0.0,1.0),gradient)
    ru, rv = panel.ru, panel.rv
    box_workspace = _curved_gl_near_box_workspace(scratch,g,ru,rv)
    small,fine = _curved_gl_batch_whole_rules(g,ru,rv,root,(smooth_order,fine_order),box_workspace,rule_store)
    z, w = _curved_gl_near_gauss01(box_order)
    whole_logtol = -Float64(log(min(estimate_tol,4e-14)))
    aspect_margin = _curved_admission_aspect_margin(g)
    directional_logtol = max(whole_logtol,32.0)+aspect_margin
    limits, whole_admission = _curved_gl_batch_whole_limits(g,panel,root,small,fine,
        whole_logtol+aspect_margin,directional_logtol,hessian,yu,yv,box_workspace)
    # A rejected whole-panel rule must not re-enter through the root box.
    # When even the fine rule fails, split off another level before using
    # the lower-order box rule on the smaller chart intervals.
    min_box_depth = isinf(limits[2]) ? 2 : isinf(limits[1]) ? 1 : 0
    strip_order = skewed ? max(24,p+18) : max(18,p+10)
    # The stable strips on a p8 saddle can need the same order as p12.
    p == 8 && (strip_order = max(strip_order,22))
    # With insufficient box levels, strips also cover the coarse chart
    # intervals whose measure required the higher-order reference.
    max_depth < min_box_depth && (strip_order = max(strip_order,fine_order+10))
    max_degree = max(size(g.coeffs)...)-1
    work = _curved_gl_stream_workspace(scratch,panel,strip_order,max_degree)
    close_work = p == 12 && !skewed && max_depth > _CURVED_GL_CLOSE_DEPTH ?
                 _curved_gl_stream_workspace(scratch,panel,16,max_degree) : work
    # A curved child has its own weighted area integral. For an affine
    # chart the constant Jacobian makes that integral polynomial.
    box_measure_rule = _curved_gl_self_batch_affine(g) ? nothing : _curved_gl_near_gauss01(box_order+10)
    box_measure_weights = box_measure_rule === nothing ? nothing :
        _curved_gl_box_measure_weights(size(g.coeffs),p,p,box_order)
    # The real-distance shortcut must retain the same error exponent as
    # directional admission, even after the ripple resolves on a child.
    box_logtol = max(whole_logtol,32.0)
    # The root box also integrates over the entire chart.
    box_limits = [_curved_gl_batch_box_limit(k == 0 ? whole_logtol+aspect_margin : box_logtol,p,box_order,k)
                  for k in 0:max_depth]
    box_theta = [_curved_admission_gl_theta(k == 0 ? directional_logtol : box_logtol,p,box_order,exp2(-k))
                 for k in 0:max_depth]
    if min_box_depth == 0 && !_curved_admission_legacy_remainder(_curved_admission_ellipse(g.coeffs,box_theta[1]))
        box_limits[1] = Inf
    end
    tree_size = (4^(max_depth+1)-1)÷3
    boxes = _CurvedNearPages{_CurvedGLBatchBox}(tree_size)
    rejected_boxes = falses(tree_size)
    boxes[1] = root
    origin = _CurvedCoeff(_curved_surrogate_value(g,(0.0,0.0)))
    origin_shift = _curved_near_origin_shift(panel,g)
    targets = Vector{Tuple{Int,_CurvedCoeff,_CurvedCoeff,_CurvedCoeff}}(undef,2block_size)
    # Preserve accurate physical placement for close offsets. A distant
    # anchor target only needs to recover its foot if it reaches strips.
    min_gap = 0.02g.diameter
    placement_logtol = max_depth == 0 ? whole_logtol+aspect_margin : -Float64(log(estimate_tol))
    placement_cutoff = _curved_gl_batch_box_limit(placement_logtol,p,box_order,max_depth)
    deepest = placement_cutoff*(ldexp(root.scale,-max_depth))^2
    box_place_limit2 = max_depth >= min_box_depth ? max(deepest,min_gap^2) : min_gap^2
    placement_limit2 = min(limits[2]*root.scale^2,box_place_limit2)
    tile_buffers = if scratch === nothing
        nothing
    else
        get!(_CurvedGLTileBuffers,scratch.tiles,box_order)
    end
    projected = scratch === nothing ? zeros(p,p,block_size) :
        get!(() -> zeros(p,p,block_size),scratch.projections,(p,block_size))
    higher_whole = _curved_gl_higher_whole(g,p,fine_order,box_order,directional_logtol)
    smooth_scratch,fine_scratch = _curved_gl_whole_scratch(scratch,p,smooth_order,fine_order,block_size)
    return _CurvedGLNearCache(g,panel,origin,origin_shift,work,close_work,root,small,fine,limits,whole_admission,
                              higher_whole,Ref(zeros(0,0)),box_limits,
                              box_logtol,box_theta,hessian,gradient,boxes,z,w,box_workspace,
                              Ref{Union{Nothing,_CurvedGLTileBuffers}}(tile_buffers),scratch,rule_store,
                              box_measure_rule,box_measure_weights,rejected_boxes,min_box_depth,max_depth,placement_limit2,
                              targets,smooth_scratch,fine_scratch,
                              projected,zeros(box_order,box_order),
                              zeros(p,box_order),zeros(p,p),zeros(p^2),Ref(0),group_boxes,
                              Ref{Union{Nothing,_CurvedGLBoxBatch}}(nothing),
                              scratch === nothing ? Threads.Atomic{Bool}(false) : scratch.in_use)
end

@inline function _curved_gl_batch_root_tier(cache, d2)
    scale2 = cache.root.scale^2
    return d2 > cache.limits[1]*scale2 ? :smooth : d2 > cache.limits[2]*scale2 ? :fine : :boxes
end

@inline function _curved_gl_batch_root_tier(cache, d2, x)
    scale2 = cache.root.scale^2
    small,fine = cache.whole_admission
    if d2 > cache.limits[1]*scale2 || _curved_admission_outside(small,x)
        return :smooth
    elseif d2 > cache.limits[2]*scale2 || _curved_admission_outside(fine,x)
        return :fine
    end
    return :boxes
end

"""
    _CurvedGLNearTarget(g, cache, x, n; owner=nothing)

Place a physical target for the cached batch. The enclosure bound lets
distant targets use the source-local point and defer their foot to strips
when necessary. The remaining targets use the B2 foot.
"""
function _CurvedGLNearTarget(g::_CurvedSurrogate, cache::_CurvedGLNearCache, x,
                             n=(0.0,0.0,0.0); owner=nothing)
    g === cache.geometry || throw(ArgumentError("near cache belongs to a different surrogate"))
    hi, lo = _curved_gl_near_local_position(g,x,owner)
    w = (_CurvedCoeff(hi)-cache.origin)+_CurvedCoeff(lo)
    if !_curved_near_inside_placement_limit(cache,cache.origin+w)
        return _curved_gl_near_unplaced_target(w,n,hi,lo)
    end
    target = _curved_gl_near_physical_target(g,hi,lo,n;remember_position=false)
    return _curved_gl_near_reanchor_target(cache.panel,g,target,hi,lo)
end

@inline _curved_near_inside_placement_limit(cache::_CurvedGLNearCache,x) =
    _curved_gl_batch_distance2(cache.root,x) <= cache.placement_limit2

_curved_near_checked_deferred!(row,cache::_CurvedGLNearCache,target,kernel) =
    _curved_gl_exact_row!(row,cache.panel,target,kernel,_CurvedGLExactWork(cache.panel),Val(true))

@inline function _curved_gl_batch_values!(dest, points, x, n, ::Val{K}, jac=nothing, low=nothing) where K
    @inbounds @simd for i in axes(points,1)
        a, b, c = x[1]-points[i,1], x[2]-points[i,2], x[3]-points[i,3]
        if low !== nothing
            a += low[1]
            b += low[2]
            c += low[3]
        end
        r2 = muladd(a,a,muladd(b,b,c*c))
        # Admission separates this rule from the target, so every r² is
        # positive. The unchecked square root lets LLVM vectorize the loop.
        r = Core.Intrinsics.sqrt_llvm(r2)
        value = K === :dt ? muladd(n[1],a,muladd(n[2],b,n[3]*c))/(r2*r) : inv(r)
        dest[i] = jac === nothing ? value : jac[i]*value
    end
    return nothing
end

function _curved_gl_batch_flush!(rows, cache, rule, scratch, offset, count, kernel, targets=cache.targets)
    count == 0 && return nothing
    qv,qu = size(rule.v,1),size(rule.u,1)
    packed = vec(scratch.values)
    @inbounds for j in 1:count
        _, x, n, low = targets[offset+j]
        values = view(packed,(j-1)*qv*qu+1:j*qv*qu)
        _curved_gl_batch_values!(values,rule.points,x,n,kernel,rule.jac,low)
    end
    moments = view(scratch.moment,:,1:qu*count)
    mul!(moments,transpose(rule.v),view(scratch.values,:,1:qu*count))
    @inbounds for j in 1:count
        k = first(targets[offset+j])
        projected = view(cache.projection,:,:,j)
        mul!(projected,view(moments,:,(j-1)*qu+1:j*qu),rule.u)
        copyto!(view(rows,:,k),projected)
    end
    return nothing
end

function _curved_gl_batch_add!(row, cache, rule, x, n, kernel, points=rule.points, jac=rule.jac)
    values = cache.values
    _curved_gl_batch_values!(values,points,x,n,kernel,jac)
    mul!(cache.moment,transpose(rule.v),values)
    mul!(cache.box_projection,cache.moment,rule.u)
    @inbounds @simd for i in 1:length(row)
        row[i] += cache.box_projection[i]
    end
    return nothing
end

function _curved_gl_prepare_higher_whole!(cache, group)
    ru,rv = cache.work.ru,cache.work.rv
    qu,qv = group.orders
    rule = _curved_gl_batch_rule(cache.geometry,ru,rv,_curved_gl_near_gauss01(qu)...,
                                 cache.root,_curved_gl_near_gauss01(qv)...;workspace=cache.box_workspace)
    area = cache.higher_area[]
    if isempty(area)
        qref = maximum(last(cache.higher_whole).orders)+10
        area = _curved_gl_batch_area_reference(cache.geometry,ru,rv,cache.root,
                                               _curved_gl_near_gauss01(qref)...,cache.box_workspace)
        cache.higher_area[] = area
    end
    if !(sum(abs,_curved_gl_batch_area(rule)-area) <= 2e-14sum(abs,area))
        group.rejected = true
        return nothing
    end
    group.rule = rule
    group.scratch = _curved_gl_batch_scratch(length(ru.x),qu,qv,1)
    return rule
end

function _curved_gl_add_higher_whole!(rows, cache, x, n, target, j, distance2, kernel)
    isempty(cache.higher_whole) && return false
    distance2 > (0.02cache.geometry.diameter)^2 || return false
    # A target already suitable for a single root tile does not need the
    # larger tensor rule. The expanded orders compete with subdivision.
    if cache.min_box_depth == 0 && !cache.rejected_boxes[1] &&
       distance2 > cache.box_limits[1]*cache.root.scale^2
        return false
    end
    for group in cache.higher_whole
        group.rejected && continue
        _curved_admission_outside(group.admission,x) || continue
        rule = group.rule
        rule === nothing && (rule = _curved_gl_prepare_higher_whole!(cache,group))
        rule === nothing && continue
        # Keep the contraction dimensions independent of callers' target chunks.
        low = _curved_near_batch_target_low(cache,x,target,kernel)
        _curved_gl_batch_flush!(rows,cache,rule,group.scratch,0,1,kernel,((j,x,n,low),))
        return true
    end
    return false
end

function _curved_gl_batch_local!(row, cache, box, target, kernel)
    # A box whose measure fails may still reach strips.
    target = _curved_gl_near_recover_anchor(cache,target)
    u0, u1, v0, v1 = box.bounds
    c = (clamp(target.c[1],u0,u1),clamp(target.c[2],v0,v1))
    t = if c == target.c
        target
    else
        step, _ = _curved_surrogate_step(cache.geometry,target.c,c .- target.c)
        _CurvedGLNearTarget(c,target.w .- step,target.n)
    end
    all(iszero,t.w) && return :fallback
    _curved_gl_near_strips!(row,cache.geometry,cache.work,t,kernel,box.bounds)
    return :local
end

function _curved_gl_box_rule_bases(cache, bounds, z, weights)
    w = cache.work
    a,b,c,d = bounds
    q = length(z)
    workspace = cache.box_workspace
    u = get!(() -> _curved_gl_box_axis_basis!(workspace,w.ru,z,weights,a,b),workspace.u_basis,(a,b,q))
    v = get!(() -> _curved_gl_box_axis_basis!(workspace,w.rv,z,weights,c,d),workspace.v_basis,(c,d,q))
    return u,v
end

function _curved_gl_batch_build_box(cache,box,index)
    g = cache.geometry
    z,weights = cache.box_nodes,cache.box_weights
    workspace = cache.box_workspace
    u,v = _curved_gl_box_rule_bases(cache,box.bounds,z,weights)
    measure_rule = cache.box_measure_rule
    if measure_rule !== nothing
        series = _curved_gl_box_series!(workspace,g,box.bounds,zero(_CurvedCoeff))
        _,jac = _curved_gl_batch_tile_geometry!(cache,box,index,series)
        if !_curved_gl_box_measure_resolved(series,size(u,2),size(v,2),cache.box_measure_weights)
            high_nodes,high_weights = measure_rule
            high_u,high_v = _curved_gl_box_rule_bases(cache,box.bounds,high_nodes,high_weights)
            high_jac = _curved_gl_box_direct_measure!(workspace,g,box.bounds,high_nodes)
            reference = _curved_gl_batch_area(high_u,high_v,high_jac)
            if sum(abs,_curved_gl_batch_area(u,v,jac)-reference) > 2e-14sum(abs,reference)
                return nothing
            end
        end
    end
    a,b,c,d = box.bounds
    center,low = _curved_gl_near_dd_position(g,((a+b)/2,(c+d)/2),zero(_CurvedCoeff))
    return _CurvedGLTileRule(u,v,_CurvedCoeff(center),_CurvedCoeff(low))
end

function _curved_gl_batch_tile_geometry!(cache,box,index,series=nothing)
    buffers = cache.tile_buffers[]
    if buffers === nothing
        buffers = _CurvedGLTileBuffers()
        cache.tile_buffers[] = buffers
    end
    if buffers.owner[] !== cache.geometry
        fill!(buffers.bounds,(NaN,NaN,NaN,NaN))
        buffers.owner[] = cache.geometry
    end
    # Close rows revisit neighboring tiles. Keep the two most recent
    # tiles in each set without increasing the stream's geometry budget.
    sets = _CURVED_GL_TILE_SLOTS÷2
    first_slot = Int(hash(index) & (sets-1))+1
    second_slot = first_slot+sets
    slot = if buffers.bounds[first_slot] == box.bounds
        first_slot
    elseif buffers.bounds[second_slot] == box.bounds || !buffers.recent_second[first_slot]
        second_slot
    else
        first_slot
    end
    buffers.recent_second[first_slot] = slot == second_slot
    if buffers.bounds[slot] != box.bounds
        workspace,g,z = cache.box_workspace,cache.geometry,cache.box_nodes
        if !isassigned(buffers.geometry,slot)
            q2 = length(z)^2
            buffers.geometry[slot] = (Matrix{Float64}(undef,q2,3),Vector{Float64}(undef,q2))
        end
        points,jac = buffers.geometry[slot]
        # Store positions relative to the box midpoint. Rounding absolute
        # positions separately loses the small Dᵀ numerator at a grazing edge.
        series === nothing && (series = _curved_gl_box_series!(workspace,g,box.bounds,zero(_CurvedCoeff)))
        _curved_batch_geometry!(points,jac,series,z,z,workspace)
        buffers.bounds[slot] = box.bounds
    end
    return buffers.geometry[slot]
end

function _curved_gl_batch_shared_box!(cache,box,index,store)
    key = (box.bounds,length(cache.box_nodes))
    saved = lock(store.lock) do
        get(store.boxes,key,missing)
    end
    saved === missing || return saved
    # Build privately so rule construction for different tiles can overlap.
    candidate = _curved_gl_batch_build_box(cache,box,index)
    return lock(store.lock) do
        get!(store.boxes,key,candidate)
    end
end

function _curved_gl_batch_prepare_box!(cache,box,index)
    store = cache.rule_store
    rule = store === nothing ? _curved_gl_batch_build_box(cache,box,index) :
        _curved_gl_batch_shared_box!(cache,box,index,store)
    if rule === nothing
        cache.rejected_boxes[index] = true
    end
    box.rule = rule
    return rule
end

@inline _curved_gl_window_relation(box, ::Nothing) = :outside

@inline function _curved_gl_window_relation(box, window)
    u0,u1,v0,v1 = box
    a,b,c,d = window
    (u0 >= b || u1 <= a || v0 >= d || v1 <= c) && return :outside
    return a <= u0 <= u1 <= b && c <= v0 <= v1 <= d ? :inside : :partial
end

function _curved_gl_batch_child_certificate(cache,box,depth)
    work = cache.box_workspace
    C = _curved_gl_box_coefficients!(work,cache.geometry,box.bounds)
    margin = _curved_admission_aspect_margin(C)
    a,b,c,d = box.bounds
    wu,wv = b-a,d-c
    if margin == 0 && wu == wv == exp2(-depth)
        theta = cache.box_theta[depth+1]
        return _CurvedGLChildAdmission(cache.box_limits[depth+1]*box.scale^2,
                                       _curved_admission_ellipse(C,theta,work.admission_weights))
    end
    p,q = length(cache.work.ru.x),length(cache.box_nodes)
    logtol = cache.box_logtol+margin
    # Bisection can leave different widths in the two parameter axes.
    # The affine aspect and density growth are for this actual box.
    theta_u = _curved_admission_gl_theta(logtol,p,q,wu)
    theta_v = wu == wv ? theta_u : _curved_admission_gl_theta(logtol,p,q,wv)
    theta = (theta_u,theta_v)
    cutoff = (1.2box.scale*sinh(maximum(theta)))^2
    return _CurvedGLChildAdmission(cutoff,_curved_admission_ellipse(C,theta,work.admission_weights))
end

function _curved_gl_batch_child_certificate(cache,box,depth,store::_CurvedGLRuleStore)
    key = (box.bounds,length(cache.box_nodes),depth,cache.box_logtol)
    return lock(store.lock) do
        get!(store.admission,key) do
            _curved_gl_batch_child_certificate(cache,box,depth)
        end
    end
end

@inline function _curved_gl_batch_child_admit!(cache, box, index, depth, x, distance2)
    # Cache setup already checks the whole-panel remainder at depth zero.
    depth == 0 && return distance2 > cache.box_limits[1]*box.scale^2
    distance2 > 0 || return false
    certificate = box.admission
    if certificate === nothing
        store = cache.rule_store
        certificate = store === nothing ? _curved_gl_batch_child_certificate(cache,box,depth) :
                                          _curved_gl_batch_child_certificate(cache,box,depth,store)
        box.admission = certificate
    end
    ellipse = certificate.ellipse
    return (distance2 > certificate.cutoff && _curved_admission_legacy_remainder(ellipse)) ||
           _curved_admission_outside(ellipse,x)
end

function _curved_gl_batch_children!(cache,box,index)
    first = 4(index-1)+2
    if cache.boxes[first] === nothing
        a,b,c,d = box.bounds
        u,v = (a+b)/2,(c+d)/2
        # Bisect the long physical direction of an elongated tile.
        regions = if box.split_axis == 0x01
            ((a,u,c,d),(u,b,c,d))
        elseif box.split_axis == 0x02
            ((a,b,c,v),(a,b,v,d))
        else
            ((a,u,c,v),(u,b,c,v),(a,u,v,d),(u,b,v,d))
        end
        for (k,bounds) in enumerate(regions)
            cache.boxes[first+k-1] = _curved_gl_batch_box(cache.geometry,cache.hessian,bounds,cache.gradient)
        end
    end
    return first:(cache.boxes[first+2] === nothing ? first+1 : first+3)
end

@inline function _curved_near_batch_target_low(cache,x,t,kernel)
    if !t.chart_anchored && _curved_gl_near_unplaced(t) && !all(iszero,t.w)
        residual = if _curved_gl_near_has_position(t)
            (_CurvedCoeff(t.position.high)-x)+_CurvedCoeff(t.position.low)
        else
            last(_two_sum(cache.origin,_CurvedCoeff(t.w)))
        end
        return residual+cache.origin_shift
    end
    kernel isa Val{:dt} || return zero(_CurvedCoeff)
    high,low = _curved_gl_near_dd_target(cache.geometry,t)
    return (_CurvedCoeff(high)-x)+_CurvedCoeff(low)
end

@inline _curved_gl_batch_tile_target(rule,x,low) = (x-rule.center)+(low-rule.center_low)

function _curved_gl_batch_walk!(row, cache, box, index, depth, x, n, target, kernel, lower2,
                                window=nothing, low=_curved_near_batch_target_low(cache,x,target,kernel))
    relation = _curved_gl_window_relation(box.bounds,window)
    relation === :inside && return :boxes
    # The parent's enclosure also bounds this patch, including when the
    # child's differently oriented enclosure extends outside the parent.
    distance2 = max(lower2,_curved_gl_batch_distance2(box,x))
    if relation === :outside && depth >= cache.min_box_depth && !cache.rejected_boxes[index] &&
       _curved_gl_batch_child_admit!(cache,box,index,depth,x,distance2)
        rule = box.rule
        rule === nothing && (rule = _curved_gl_batch_prepare_box!(cache,box,index))
        if rule !== nothing
            points,jac = _curved_gl_batch_tile_geometry!(cache,box,index)
            _curved_gl_batch_add!(row,cache,rule,_curved_gl_batch_tile_target(rule,x,low),n,kernel,points,jac)
            return :boxes
        end
    end
    if depth == cache.max_depth
        # An elongated leaf can straddle the close window. A full stable
        # row covers the window and its complement exactly once.
        relation === :partial && return :fallback
        return _curved_gl_batch_local!(row,cache,box,target,kernel)
    end
    tier = :boxes
    for i in _curved_gl_batch_children!(cache,box,index)
        child = cache.boxes[i]::_CurvedGLBatchBox
        child_tier = _curved_gl_batch_walk!(row,cache,child,i,depth+1,x,n,target,kernel,
                                           distance2,window,low)
        child_tier === :fallback && return :fallback
        child_tier === :local && (tier = :local)
    end
    return tier
end

const _CURVED_GL_BOX_BLOCK = 32

function _CurvedGLBoxBatch(cache)
    block = _CURVED_GL_BOX_BLOCK
    q = length(cache.box_nodes)
    p = size(cache.box_projection,1)
    depth = cache.max_depth
    return _CurvedGLBoxBatch(sizehint!(Tuple{Int,_CurvedCoeff,_CurvedCoeff,_CurvedCoeff}[],block),
        sizehint!(Union{Nothing,NTuple{4,Float64}}[],block),
        zeros(block,depth+2),[sizehint!(Int[],block) for _ in 1:depth+2],
        sizehint!(Int[],block),fill(:boxes,block),_curved_gl_batch_scratch(cache.scratch,p,q,q,block))
end

function _curved_gl_box_group_add!(rows,cache,work,rule,kernel,points,jac)
    ids = work.accepted
    count = length(ids)
    count == 0 && return nothing
    if count < 3
        @inbounds for i in ids
            j,x,n,low = work.targets[i]
            _curved_gl_batch_add!(view(rows,:,j),cache,rule,_curved_gl_batch_tile_target(rule,x,low),n,kernel,points,jac)
        end
        return nothing
    end
    q = size(rule.u,1)
    packed = vec(work.scratch.values)
    @inbounds for (k,i) in enumerate(ids)
        _,x,n,low = work.targets[i]
        values = view(packed,(k-1)*q*q+1:k*q*q)
        _curved_gl_batch_values!(values,points,_curved_gl_batch_tile_target(rule,x,low),n,kernel,jac)
    end
    moments = view(work.scratch.moment,:,1:q*count)
    mul!(moments,transpose(rule.v),view(work.scratch.values,:,1:q*count))
    projected = cache.box_projection
    @inbounds for (k,i) in enumerate(ids)
        j = first(work.targets[i])
        mul!(projected,view(moments,:,(k-1)*q+1:k*q),rule.u)
        @simd for h in eachindex(projected)
            rows[h,j] += projected[h]
        end
    end
    return nothing
end

function _curved_gl_box_group_walk!(rows,cache,work,box,index,depth,targets,kernel,windows=nothing)
    source = work.pending[depth+1]
    pending = empty!(work.pending[depth+2])
    accepted = empty!(work.accepted)
    rule = box.rule
    @inbounds for i in source
        work.tiers[i] === :fallback && continue
        j,x,_ = work.targets[i]
        window = windows === nothing ? nothing : windows[i]
        relation = _curved_gl_window_relation(box.bounds,window)
        relation === :inside && continue
        d2 = max(work.distance2[i,depth+1],_curved_gl_batch_distance2(box,x))
        if relation === :outside && depth >= cache.min_box_depth && !cache.rejected_boxes[index] &&
           _curved_gl_batch_child_admit!(cache,box,index,depth,x,d2)
            rule === nothing && (rule = _curved_gl_batch_prepare_box!(cache,box,index))
            if rule !== nothing
                push!(accepted,i)
                continue
            end
        end
        if depth == cache.max_depth
            work.tiers[i] = relation === :partial ? :fallback :
                _curved_gl_batch_local!(view(rows,:,j),cache,box,targets[j],kernel)
        else
            push!(pending,i)
            work.distance2[i,depth+2] = d2
        end
    end
    if !isempty(accepted)
        points,jac = _curved_gl_batch_tile_geometry!(cache,box,index)
        _curved_gl_box_group_add!(rows,cache,work,rule,kernel,points,jac)
    end
    isempty(pending) && return nothing
    for i in _curved_gl_batch_children!(cache,box,index)
        child = cache.boxes[i]::_CurvedGLBatchBox
        _curved_gl_box_group_walk!(rows,cache,work,child,i,depth+1,targets,kernel,windows)
    end
    return nothing
end

function _curved_gl_box_group_flush!(rows,cache,work,targets,kernel,tiers)
    isempty(work.targets) && return nothing
    list = empty!(work.pending[1])
    for (i,(j,_,_)) in enumerate(work.targets)
        push!(list,i)
        work.distance2[i,1] = 0.0
        work.tiers[i] = :boxes
    end
    windows = all(isnothing,work.windows) ? nothing : work.windows
    _curved_gl_box_group_walk!(rows,cache,work,cache.root,1,0,targets,kernel,windows)
    for (i,(j,x,n)) in enumerate(work.targets)
        tier = work.tiers[i]
        window = work.windows[i]
        if window !== nothing
            tier = _curved_gl_finish_group_close!(view(rows,:,j),cache,x,n,targets[j],kernel,window,tier)
        end
        if tier === :fallback
            t = _curved_gl_near_recover_anchor(cache,targets[j])
            _curved_gl_near_row!(view(rows,:,j),cache.geometry,cache.work,t,kernel)
        end
        tiers === nothing || (tiers[j] = tier)
    end
    empty!(work.targets)
    empty!(work.windows)
    return nothing
end

const _CURVED_GL_CLOSE_DEPTH = 5

@inline function _curved_gl_close_interval(c,splits)
    cell = min(floor(Int,splits*c),splits-1)
    fraction = splits*c-cell
    first = max(0,cell-(fraction < 0.25))
    last = min(splits,cell+1+(fraction > 0.75))
    return first/splits,last/splits
end

function _curved_gl_close_bounds(t,kernel,depth=_CURVED_GL_CLOSE_DEPTH)
    splits = 1 << depth
    if kernel isa Val{:dt}
        # Extend the strip window across nearby cell boundaries. The
        # complement still requires the same per-target box admission.
        u,v = _curved_gl_close_interval.(t.c,splits)
        return (u...,v...)
    end
    u,v = floor.(Int,splits .* t.c)
    return (max(0,u-1)/splits,min(splits,u+2)/splits,
            max(0,v-1)/splits,min(splits,v+2)/splits)
end

function _curved_gl_strip_stats(cache::_CurvedGLNearCache)
    stats = _curved_gl_strip_stats(cache.work)
    cache.close_work === cache.work && return stats
    close = _curved_gl_strip_stats(cache.close_work)
    return (whole_strip_caps=stats.whole_strip_caps+close.whole_strip_caps,
            close_strip_caps=stats.close_strip_caps+close.close_strip_caps)
end

const _CURVED_GL_CLOSE_WINDOW_RETRIES = Threads.Atomic{Int}(0)

_curved_gl_close_window_retries() = _CURVED_GL_CLOSE_WINDOW_RETRIES[]
_curved_gl_close_window_retries(cache::_CurvedGLNearCache) = cache.close_retries[]

_curved_gl_try_narrow_window(cache,t,kernel) =
    kernel isa Val{:dt} && cache.max_depth >= _CURVED_GL_CLOSE_DEPTH+2 &&
    any(u -> u == 0.0 || u == 1.0,t.c)

function _curved_gl_close_retry!(cache)
    cache.close_retries[] += 1
    Threads.atomic_add!(_CURVED_GL_CLOSE_WINDOW_RETRIES,1)
    return nothing
end

function _curved_gl_batch_close!(row,cache,x,n,t,kernel,distance2;max_levels=3,trial_levels=max_levels)
    depth = _CURVED_GL_CLOSE_DEPTH
    if max_levels > 0 && _curved_gl_try_narrow_window(cache,t,kernel)
        # Try leaving more of the adjacent row to the shared boxes.
        # A failed exterior walk or strip check keeps the original row
        # intact for the wider window.
        trial = copyto!(cache.close_trial,row)
        window = _curved_gl_close_bounds(t,kernel,depth+1)
        if _curved_gl_batch_close!(trial,cache,x,n,t,kernel,distance2,window;
                                   max_levels=trial_levels,count_cap=false) === :close
            copyto!(row,trial)
            return :close
        end
        _curved_gl_close_retry!(cache)
    end
    return _curved_gl_batch_close!(row,cache,x,n,t,kernel,distance2,
                                  _curved_gl_close_bounds(t,kernel);max_levels)
end

function _curved_gl_batch_close!(row,cache,x,n,t,kernel,distance2,window;max_levels=3,count_cap=true)
    tier = _curved_gl_batch_walk!(row,cache,cache.root,1,0,x,n,t,kernel,distance2,window)
    tier === :fallback && return :fallback
    return _curved_gl_batch_close_strips!(row,cache,t,kernel,window,max_levels,count_cap)
end

function _curved_gl_batch_close_strips!(row,cache,t,kernel,window,max_levels,count_cap)
    work = cache.close_work
    if work.nodes !== cache.work.nodes
        yu,yv = _curved_surrogate_tangents(cache.geometry,t.c)
        abs(_dot3(yu,yv)) > 0.45*_norm3(yu)*_norm3(yv) && (work = cache.work)
    end
    accepted = _curved_gl_near_certified_window!(row,cache.geometry,work,t,kernel,window,max_levels;count_cap)
    return accepted ? :close : :fallback
end

function _curved_gl_finish_group_close!(row,cache,x,n,t,kernel,window,tier)
    narrow = _curved_gl_try_narrow_window(cache,t,kernel)
    if tier !== :fallback
        tier = _curved_gl_batch_close_strips!(row,cache,t,kernel,window,3,!narrow)
    end
    if tier === :fallback && narrow
        _curved_gl_close_retry!(cache)
        fill!(row,0.0)
        return _curved_gl_batch_close!(row,cache,x,n,t,kernel,_curved_gl_batch_distance2(cache.root,x),
                                      _curved_gl_close_bounds(t,kernel))
    end
    return tier
end

const _CURVED_GL_NEAR_LEASE_REJECTIONS = Threads.Atomic{Int}(0)
_curved_gl_near_lease_rejections() = _CURVED_GL_NEAR_LEASE_REJECTIONS[]

"""
    _curved_gl_near_rows!(rows, g, cache, targets, Val(kernel); tiers=nothing)

Write one raw cardinal row per column. The whole-panel rules use two
factored matrix products for smooth targets. Nearer targets share dyadic tile
rules, with stable strips inside unresolved tiles. Very close interior targets
and close boundary double-layer targets use stable strips in a cached
dyadic window (`:close`).
An on-chart target uses the B2 Duffy row.

Use a cache and its optional scratch in one active row call at a time.
Overlapping calls that share either object throw `ArgumentError`.
For a non-affine boundary strip, Dᵀ needs a chart with verifiable
BigFloat normal tangents.
"""
function _curved_gl_near_rows!(rows::AbstractMatrix{Float64}, g::_CurvedSurrogate,
                               cache::_CurvedGLNearCache, targets::AbstractVector{_CurvedGLNearTarget},
                               kernel::Union{Val{:sl},Val{:dt}}; tiers=nothing)
    if Threads.atomic_cas!(cache.in_use,false,true)
        Threads.atomic_add!(_CURVED_GL_NEAR_LEASE_REJECTIONS,1)
        throw(ArgumentError("GL near cache or scratch lease is already in use"))
    end
    try
        _curved_gl_near_leased_rows!(rows,g,cache,targets,kernel,tiers)
        return _curved_near_check_rows(rows,cache.panel,targets)
    finally
        cache.in_use[] = false
    end
end

function _curved_gl_near_leased_rows!(rows,g,cache,targets,kernel,tiers)
    Base.require_one_based_indexing(rows,targets)
    g === cache.geometry || throw(ArgumentError("near cache belongs to a different surrogate"))
    size(rows) == (size(cache.projection,1)^2,length(targets)) || throw(DimensionMismatch("cached near rows"))
    if tiers !== nothing
        Base.require_one_based_indexing(tiers)
        length(tiers) == length(targets) || throw(DimensionMismatch("cached near tiers"))
    end
    targets = _curved_gl_near_anchor_targets(_curved_gl_near_leased_rows!,rows,cache,targets,kernel,tiers)
    targets === nothing && return rows
    batch = size(cache.projection,3)
    ns = nf = 0
    grouped = cache.group_boxes && length(targets) >= _CURVED_GL_BOX_BLOCK
    checked_p8 = _curved_gl_lifted_p8(size(cache.projection,1),g) && cache.max_depth == _CURVED_GL_LIFTED_P8_DEPTH &&
                 length(cache.box_nodes) == _CURVED_GL_LIFTED_P8_BOX_ORDER
    box_batch = grouped ? cache.box_batch[] : nothing
    if box_batch !== nothing
        empty!(box_batch.targets)
        empty!(box_batch.windows)
    end
    @inbounds for j in eachindex(targets)
        t = targets[j]
        _curved_gl_near_validate_target(g,t,kernel)
        base = t.c == (0.0,0.0) ? cache.origin : _CurvedCoeff(_curved_surrogate_value(g,t.c))
        x, n = base+_CurvedCoeff(t.w), _CurvedCoeff(t.n)
        distance2 = _curved_gl_batch_distance2(cache.root,x)
        tier = _curved_gl_batch_root_tier(cache,distance2,x)
        if tier === :smooth
            ns += 1
            cache.targets[ns] = (j,x,n,_curved_near_batch_target_low(cache,x,t,kernel))
            if ns == batch
                _curved_gl_batch_flush!(rows,cache,cache.smooth,cache.smooth_scratch,0,ns,kernel)
                ns = 0
            end
        elseif tier === :fine
            nf += 1
            cache.targets[batch+nf] = (j,x,n,_curved_near_batch_target_low(cache,x,t,kernel))
            if nf == batch
                _curved_gl_batch_flush!(rows,cache,cache.fine,cache.fine_scratch,batch,nf,kernel)
                nf = 0
            end
        elseif _curved_gl_add_higher_whole!(rows,cache,x,n,t,j,distance2,kernel)
            tier = :higher_whole
        else
            row = view(rows,:,j)
            fill!(row,0.0)
            # A close interior singularity reaches several leaf boxes.
            # A single target-centered rule avoids integrating each tail.
            interior = all(c -> 0 < c < 1,t.c)
            gap2 = _dot3(t.w,t.w)
            can_window = !checked_p8 && cache.max_depth > _CURVED_GL_CLOSE_DEPTH && sum(size(g.coeffs)) >= 8
            # At grazing incidence even a well-resolved box can lose the
            # small normal numerator when it subtracts cached positions.
            close_edge_dt = can_window && t.chart_anchored && !interior && kernel isa Val{:dt} &&
                            gap2 < (0.008g.diameter)^2
            close = iszero(gap2) || close_edge_dt || (interior && gap2 < (0.02g.diameter)^2)
            use_window = close && can_window && !iszero(gap2) &&
                         (close_edge_dt || gap2 < (2e-3g.diameter)^2)
            if checked_p8 && t.chart_anchored && interior && 0 < gap2 < (2e-3g.diameter)^2
                # Every exterior tile must pass its box checks before the
                # window's order and width witnesses can certify the row.
                window = _curved_gl_close_bounds(t,kernel,_CURVED_GL_LIFTED_P8_WINDOW_DEPTH)
                exterior = _curved_gl_batch_walk!(row,cache,cache.root,1,0,x,n,t,kernel,distance2,window)
                tier = exterior === :boxes ?
                       _curved_gl_batch_close_strips!(row,cache,t,kernel,window,3,false) : :fallback
                tier === :fallback && _curved_gl_close_retry!(cache)
            elseif grouped && (!close || use_window)
                if box_batch === nothing
                    box_batch = _CurvedGLBoxBatch(cache)
                    cache.box_batch[] = box_batch
                end
                window = use_window ? _curved_gl_close_bounds(t,kernel,
                    _CURVED_GL_CLOSE_DEPTH + _curved_gl_try_narrow_window(cache,t,kernel)) : nothing
                push!(box_batch.targets,(j,x,n,_curved_near_batch_target_low(cache,x,t,kernel)))
                push!(box_batch.windows,window)
                if length(box_batch.targets) == _CURVED_GL_BOX_BLOCK
                    _curved_gl_box_group_flush!(rows,cache,box_batch,targets,kernel,tiers)
                end
                continue
            elseif close
                tier = use_window ? _curved_gl_batch_close!(row,cache,x,n,t,kernel,distance2) : :fallback
            else
                tier = _curved_gl_batch_walk!(row,cache,cache.root,1,0,x,n,t,kernel,distance2)
            end
            if tier === :fallback
                t = _curved_gl_near_recover_anchor(cache,t)
                _curved_gl_near_row!(row,g,cache.work,t,kernel)
            end
        end
        tiers === nothing || (tiers[j] = tier)
    end
    _curved_gl_batch_flush!(rows,cache,cache.smooth,cache.smooth_scratch,0,ns,kernel)
    _curved_gl_batch_flush!(rows,cache,cache.fine,cache.fine_scratch,batch,nf,kernel)
    box_batch === nothing || _curved_gl_box_group_flush!(rows,cache,box_batch,targets,kernel,tiers)
    return rows
end

# The scheduler may request this estimate before any lazy rule is built.
# It is deliberately separate from the per-target admission tests.
@inline function _curved_near_cost_levels(scale,distance2,depth)
    distance = max(sqrt(distance2),ldexp(scale,-depth))
    return 1+ceil(Int,log2(max(1.0,scale/distance)))
end

_curved_near_cost_hint(cache::_CurvedGLNearCache,t::_CurvedGLNearTarget,kernel) =
    _curved_near_cost_hint(cache,t.c,t.w,t.check_foot,kernel)

function _curved_near_cost_hint(cache::_CurvedGLNearCache,c,w,check_foot,kernel)
    local_points = length(cache.work.nodes)^2
    gap2 = _dot3(w,w)
    iszero(gap2) && return (tier=:self,points=32local_points)
    g = cache.geometry
    x = (c == (0.0,0.0) ? cache.origin : _CurvedCoeff(_curved_surrogate_value(g,c)))+_CurvedCoeff(w)
    distance2 = _curved_gl_batch_distance2(cache.root,x)
    tier = _curved_gl_batch_root_tier(cache,distance2,x)
    tier === :smooth && return (tier,points=length(cache.smooth.jac))
    tier === :fine && return (tier,points=length(cache.fine.jac))
    levels = _curved_near_cost_levels(cache.root.scale,max(distance2,check_foot ? gap2 : 0.0),cache.max_depth)
    n = (1+3levels)*length(cache.values)
    interior = all(c -> 0 < c < 1,c)
    close_edge = kernel isa Val{:dt} && !interior && gap2 < (0.008g.diameter)^2
    if close_edge || (interior && gap2 < (0.02g.diameter)^2)
        return (tier=:close,points=n+8local_points)
    elseif distance2 == 0
        return (tier=:local,points=n+8local_points)
    end
    return (tier=:boxes,points=n)
end
