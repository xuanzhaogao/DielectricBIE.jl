struct _CurvedGCQAxisScratch
    parts::Vector{Tuple{Int,Float64,Float64}}
    nodes::Vector{Float64}
    basis::Vector{Float64}
    local_basis::Vector{Float64}
    transfer::Vector{Float64}
    cardinals::Vector{Float64}
end

_CurvedGCQAxisScratch() = _CurvedGCQAxisScratch(Tuple{Int,Float64,Float64}[],
    Float64[],Float64[],Float64[],Float64[],Float64[])

struct _CurvedGCQAxisRules
    lock::ReentrantLock
    weighted::Dict{_CurvedBoxRuleInterval,Tuple{Vector{Float64},Matrix{Float64}}}
    scratch::_CurvedGCQAxisScratch
end

_CurvedGCQAxisRules() = _CurvedGCQAxisRules(ReentrantLock(),
    Dict{_CurvedBoxRuleInterval,Tuple{Vector{Float64},Matrix{Float64}}}(),_CurvedGCQAxisScratch())

const _CurvedGCQRuleKey = Tuple{NTuple{4,Float64},Int,Int,Int}

mutable struct _CurvedGCQBoxRule
    const bounds::NTuple{4,Float64}
    const axes::Tuple{Vector{Float64},Vector{Float64}}
    const jac::Vector{Float64}
    const u::Matrix{Float64}
    const v::Matrix{Float64}
    const center::_CurvedCoeff
    const center_low::_CurvedCoeff
end

function _CurvedGCQBoxRule(g,bounds,axes,jac,u,v)
    a,b,c,d = bounds
    center,low = _curved_gl_near_dd_position(g,((a+b)/2,(c+d)/2),zero(_CurvedCoeff))
    return _CurvedGCQBoxRule(bounds,axes,jac,u,v,_CurvedCoeff(center),_CurvedCoeff(low))
end

const _CURVED_GCQ_POINT_SLOTS = 32

struct _CurvedGCQPointBuffers
    rules::Vector{Union{Nothing,_CurvedGCQBoxRule}}
    points::Vector{Matrix{Float64}}
end

_CurvedGCQPointBuffers() = _CurvedGCQPointBuffers(
    Vector{Union{Nothing,_CurvedGCQBoxRule}}(nothing,_CURVED_GCQ_POINT_SLOTS),
    Vector{Matrix{Float64}}(undef,_CURVED_GCQ_POINT_SLOTS))

struct _CurvedGCQNearScratch
    own::_CurvedGCQOwnScratch
    points::Dict{Int,_CurvedGCQPointBuffers}
    box_lease::_CurvedGLBoxLease
    in_use::Threads.Atomic{Bool}
end

_CurvedGCQNearScratch(own,points) =
    _CurvedGCQNearScratch(own,points,_CurvedGLBoxLease(),Threads.Atomic{Bool}(false))

_CurvedGCQNearScratch(;own_rule_store=nothing) =
    _CurvedGCQNearScratch(_CurvedGCQOwnScratch(;rule_store=own_rule_store),Dict{Int,_CurvedGCQPointBuffers}())

struct _CurvedGCQRuleStore
    geometry::_CurvedSurrogate
    ru::TensorRule1D
    rv::TensorRule1D
    axes::_CurvedGCQAxisRules
    lock::ReentrantLock
    rules::Dict{_CurvedGCQRuleKey,_CurvedGCQBoxRule}
    measures::Dict{_CurvedGCQRuleKey,Bool}
    local_patches::_CurvedGCQPatchStore
end

function _curved_gcq_rule_store(panel,g)
    return _CurvedGCQRuleStore(g,panel.ru,panel.rv,_CurvedGCQAxisRules(),ReentrantLock(),
                               Dict{_CurvedGCQRuleKey,_CurvedGCQBoxRule}(),Dict{_CurvedGCQRuleKey,Bool}(),
                               _CurvedGCQPatchStore())
end

_curved_gcq_rule_key(box,order,transverse,refined) =
    (box.bounds,length(order[1]),length(transverse[1]),length(refined[1]))

function _curved_gcq_published_rule!(build,store,box,order,transverse,refined)
    key = _curved_gcq_rule_key(box,order,transverse,refined)
    rule = lock(store.lock) do
        get(store.rules,key,nothing)
    end
    rule === nothing || return rule
    # Each stream constructs with its private geometry workspace. Publish
    # the complete rule atomically and share its arrays read-only.
    candidate = build()
    return lock(store.lock) do
        get!(store.rules,key,candidate)
    end
end

function _curved_gcq_published_measure!(check,store,box,order,transverse,refined)
    key = _curved_gcq_rule_key(box,order,transverse,refined)
    accepted = lock(store.lock) do
        get(store.measures,key,nothing)
    end
    accepted === nothing || return accepted
    # The reference is fixed by the source rule and these orders.
    # Scratch belongs to the checking stream. Publish only its verdict.
    candidate = check()
    return lock(store.lock) do
        get!(store.measures,key,candidate)
    end
end

mutable struct _CurvedGCQBoxBatch
    block::Int
    point::Vector{_CurvedCoeff}
    point_low::Vector{_CurvedCoeff}
    normal::Vector{_CurvedCoeff}
    rootdist::Vector{Float64}
    tails::Vector{Vector{NTuple{4,Float64}}}
    pending::Vector{Vector{Int}}
    accepted::Vector{Int}
    values::NTuple{2,Matrix{Float64}}
    moment::Matrix{Float64}
end

function _CurvedGCQBoxBatch(cache,block,depth=cache.tree_depth)
    q = length(cache.legendre[1])
    pv = size(cache.projected,1)
    vals = (zeros(size(cache.values[1],1),q*block),zeros(0,0))
    pending = [sizehint!(Int[],block) for _ in 1:(depth+2)]
    return _CurvedGCQBoxBatch(block,zeros(_CurvedCoeff,block),zeros(_CurvedCoeff,block),
                         zeros(_CurvedCoeff,block),zeros(block),
                         [NTuple{4,Float64}[] for _ in 1:block],pending,sizehint!(Int[],block),
                         vals,zeros(pv,q*block))
end

# Own-node targets use one rectangular hierarchy per source. All
# shared rules still pass the same directional and measure certificates.
const _CURVED_GCQ_OWN_DEPTH = 8

struct _CurvedGCQOwnTree
    boxes::Vector{Union{Nothing,_CurvedGLBatchBox}}
    rules::Vector{Union{Nothing,_CurvedGCQBoxRule}}
    admission::Dict{Int,_CurvedAdmissionEllipse}
    measure::Dict{Int,Bool}
    metric::NTuple{2,Float64}
    work::_CurvedGCQBoxBatch
end

function _CurvedGCQOwnTree(cache)
    depth = _CURVED_GCQ_OWN_DEPTH
    boxes = Vector{Union{Nothing,_CurvedGLBatchBox}}(nothing,2^(depth+1)-1)
    boxes[1] = cache.boxes[1]
    rules = Vector{Union{Nothing,_CurvedGCQBoxRule}}(nothing,length(boxes))
    g = cache.geometry
    metric = (sum(norm,g.cu),sum(norm,g.cv))
    return _CurvedGCQOwnTree(boxes,rules,Dict{Int,_CurvedAdmissionEllipse}(),
                            Dict{Int,Bool}(),metric,_CurvedGCQBoxBatch(cache,32,depth))
end

# The weighted u cardinal on each fine strip is u^pw times the strip's
# polynomial interpolant. Compose its map to the GCQ nodes at cache setup.
struct _CurvedGCQNearCache{P<:CurvedPanel}
    geometry::_CurvedSurrogate
    origin::_CurvedCoeff
    panel::P
    work::_CurvedGCQLocalWork
    self_work::_CurvedGCQLocalWork
    monotone::Bool
    tail::Vector{NTuple{4,Float64}}
    legendre::Tuple{Vector{Float64},Vector{Float64}}
    jacobi::Tuple{Vector{Float64},Vector{Float64}}
    transverse::Tuple{Vector{Float64},Vector{Float64}}
    transverse_reference::Tuple{Vector{Float64},Vector{Float64}}
    boxes::_CurvedNearPages{_CurvedGLBatchBox}
    rules::_CurvedNearPages{_CurvedGCQBoxRule}
    hessian::NTuple{3,Float64}
    global_scale::Float64
    cutoff2::Float64
    root_cutoff2::Float64
    root_legacy::Bool
    root_admission::_CurvedAdmissionEllipse
    box_admission::Dict{Int,_CurvedAdmissionEllipse}
    admission_workspace::_CurvedGLBoxWorkspace
    rule_store::_CurvedGCQRuleStore
    admission_measure::Dict{Int,Bool}
    admission_theta::NTuple{2,Float64}
    admission_ref::NTuple{4,NTuple{2,Vector{Float64}}}
    max_depth::Int
    tree_depth::Int
    anisotropic::Bool
    min_gap::Float64
    values::NTuple{2,Matrix{Float64}}
    moment::Matrix{Float64}
    projected::Matrix{Float64}
    batch::Base.RefValue{Union{Nothing,_CurvedGCQBoxBatch}}
    own_tree::Base.RefValue{Union{Nothing,_CurvedGCQOwnTree}}
    own_strips::Base.RefValue{Union{Nothing,_CurvedGCQOwnStrips}}
    own_scratch::Union{Nothing,_CurvedGCQOwnScratch}
    point_buffers::Dict{Int,_CurvedGCQPointBuffers}
    own_fallbacks::Base.RefValue{Int}
    in_use::Threads.Atomic{Bool}
    composite_exits::Threads.Atomic{Int}
end

function _curved_gcq_batch_u(rule, legendre, jacobi, ua, ub,scratch=_CurvedGCQAxisScratch())
    z, w = legendre
    zj, wj = jacobi
    q, nz = length(z), length(rule.z0)
    parts = empty!(scratch.parts)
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
    n,p = q*length(parts),length(rule.x)
    single = length(parts) == 1
    # The single-piece result is retained by the rule store. A composed
    # rule publishes only the final transfer product.
    x = single ? Vector{Float64}(undef,n) : resize!(scratch.nodes,n)
    basis = single ? Matrix{Float64}(undef,n,p) : reshape(resize!(scratch.basis,n*p),n,p)
    local_basis = reshape(resize!(scratch.local_basis,q*nz),q,nz)
    L = resize!(scratch.cardinals,nz)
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
    single && return x, basis
    # Integrate the cardinal polynomials of one box-wide interpolation
    # grid against the piecewise GCQ basis. This keeps every fine strip
    # in the weight integral and uses only q geometric points per axis.
    z0 = 2 .* z .- 1
    bw = gl_barycentric_weights(z0,2 .* w)
    transfer = reshape(resize!(scratch.transfer,q*n),q,n)
    @inbounds for j in eachindex(x)
        column = view(transfer,:,j)
        s = _barycentric!(column,z0,bw,2(x[j]-ua)/(ub-ua)-1)
        column ./= s
    end
    return muladd.(ub-ua,z,ua), transfer*basis
end

_curved_gcq_batch_u(::Nothing,rule,legendre,jacobi,a,b) = _curved_gcq_batch_u(rule,legendre,jacobi,a,b)

function _curved_gcq_batch_u(store::_CurvedGCQAxisRules,rule,legendre,jacobi,a,b)
    return lock(store.lock) do
        get!(store.weighted,(a,b,length(legendre[1]))) do
            _curved_gcq_batch_u(rule,legendre,jacobi,a,b,store.scratch)
        end
    end
end

_curved_gcq_batch_geometry(::Nothing,g,box,u,v) = _curved_batch_geometry(g,u,v)

function _curved_gcq_batch_geometry(work::_CurvedGLBoxWorkspace,g,box,u,v)
    points = Matrix{Float64}(undef,length(u)*length(v),3)
    jac = Vector{Float64}(undef,size(points,1))
    _curved_box_geometry!(points,jac,work,g,box.bounds,u,v)
    return points,jac
end

_curved_gcq_batch_measure_geometry!(work::_CurvedGLBoxWorkspace,g,box,u,v) =
    _curved_box_measure!(work,g,box.bounds,u,v)
_curved_gcq_batch_measure_geometry!(::Nothing,g,box,u,v) = last(_curved_batch_geometry(g,u,v))

function _curved_gcq_batch_refined_rule(measure,workspace,g,box,u,v,bu,bv,cache_positions=true)
    cache_positions || return _CurvedGCQBoxRule(g,box.bounds,(u,v),copy(measure),bu,bv)
    if workspace === nothing
        points = first(_curved_batch_geometry(g,u,v))
        return _CurvedBatchRule(points,measure,bu,bv)
    end
    points = Matrix{Float64}(undef,length(measure),3)
    _curved_box_geometry!(points,nothing,workspace,g,box.bounds,u,v)
    return _CurvedBatchRule(points,copy(measure),bu,bv)
end

function _curved_gcq_batch_rule(g, panel, legendre, jacobi, box, transverse=legendre,workspace=nothing,
                               axis_store=nothing;cache_positions=true)
    ua, ub, va, vb = box.bounds
    u, bu = _curved_gcq_batch_u(axis_store,panel.ru,legendre,jacobi,ua,ub)
    v, bv = _curved_gl_batch_axis(panel.rv,transverse...,va,vb)
    points,jac = _curved_gcq_batch_geometry_for_rule(workspace,g,box,u,v,cache_positions)
    return cache_positions ? _CurvedBatchRule(points,jac,bu,bv) :
        _CurvedGCQBoxRule(g,box.bounds,(u,v),jac,bu,bv)
end

function _curved_gcq_batch_geometry_for_rule(workspace,g,box,u,v,cache_positions)
    if cache_positions || workspace === nothing
        return _curved_gcq_batch_geometry(workspace,g,box,u,v)
    end
    jac = Vector{Float64}(undef,length(u)*length(v))
    _curved_box_geometry!(nothing,jac,workspace,g,box.bounds,u,v)
    return nothing,jac
end

function _curved_gcq_measure_slices!(buffer,basis,jac,cols)
    values = reshape(jac,size(basis,1),cols)
    buffer === nothing && return transpose(basis)*values
    dest = reshape(resize!(buffer,size(basis,2)*cols),size(basis,2),cols)
    mul!(dest,transpose(basis),values)
    return dest
end

function _curved_gcq_batch_checked_rule(g,panel,legendre,jacobi,box,transverse,refined,workspace=nothing,
                                       axis_store=nothing;cache_positions=true)
    transverse === refined &&
        return _curved_gcq_batch_rule(g,panel,legendre,jacobi,box,transverse,workspace,axis_store;cache_positions)
    ua,ub,va,vb = box.bounds
    u,bu = _curved_gcq_batch_u(axis_store,panel.ru,legendre,jacobi,ua,ub)
    v,bv = _curved_gl_batch_axis(panel.rv,transverse...,va,vb)
    vr,br = _curved_gl_batch_axis(panel.rv,refined...,va,vb)
    points,jac = _curved_gcq_batch_geometry_for_rule(workspace,g,box,u,v,cache_positions)
    measure = _curved_gcq_batch_measure_geometry!(workspace,g,box,u,vr)
    candidate_buffer = workspace === nothing ? nothing : workspace.measure_candidate
    reference_buffer = workspace === nothing ? nothing : workspace.measure_reference
    area = _curved_gcq_measure_slices!(candidate_buffer,bv,jac,length(u))
    area_ref = _curved_gcq_measure_slices!(reference_buffer,br,measure,length(u))
    # Test each u slice before applying the weighted density transfer.
    # Cancellation in the projected area could hide a v quadrature error.
    for j in axes(area,2)
        a,b = view(area,:,j),view(area_ref,:,j)
        sum(i -> abs(a[i]-b[i]),eachindex(a)) <= 2e-14sum(abs,b) ||
            return _curved_gcq_batch_refined_rule(measure,workspace,g,box,u,vr,bu,br,cache_positions)
    end
    return cache_positions ? _CurvedBatchRule(points,jac,bu,bv) :
        _CurvedGCQBoxRule(g,box.bounds,(u,v),jac,bu,bv)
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

_curved_gcq_project_measure!(::Nothing,slices,basis) = slices*basis

function _curved_gcq_project_measure!(buffer,slices,basis)
    dest = _curved_tensor_matrix!(buffer,size(slices,1),size(basis,2))
    return mul!(dest,slices,basis)
end

function _curved_gcq_admission_measure(g,P,box,rule,refs,candidate_v_order,workspace=nothing,axis_store=nothing)
    # The checked rule can already have substituted a finer transverse
    # rule. Raise both axes from the actual rule before comparison.
    ref_v = size(rule.v,1) == candidate_v_order ? refs[3] : refs[4]
    ua,ub,va,vb = box.bounds
    u,bu = _curved_gcq_batch_u(axis_store,P.ru,refs[1],refs[2],ua,ub)
    v,bv = _curved_gl_batch_axis(P.rv,ref_v...,va,vb)
    jac = _curved_gcq_batch_measure_geometry!(workspace,g,box,u,v)
    reference = workspace === nothing ? nothing : workspace.measure_reference
    high_buffer = workspace === nothing ? nothing : workspace.projected_reference
    high = _curved_gcq_project_measure!(high_buffer,
        _curved_gcq_measure_slices!(reference,bv,jac,length(u)),bu)
    lower = workspace === nothing ? nothing : workspace.measure_candidate
    candidate_buffer = workspace === nothing ? nothing : workspace.projected_candidate
    candidate = _curved_gcq_project_measure!(candidate_buffer,
        _curved_gcq_measure_slices!(lower,rule.v,rule.jac,size(rule.u,1)),rule.u)
    error = sum(i -> abs(candidate[i]-high[i]),eachindex(candidate,high))
    return error <= 2e-14sum(abs,high)
end

function _curved_gcq_self_order(panel,g,local_order)
    length(panel.rv.x) == 12 || return local_order
    # Orthogonal tangents can still enclose short, highly curved strips.
    return max(length(panel.ru.z0),_curved_gl_self_batch_affine(g) ? 16 : 24)
end

"""
    _curved_gcq_near_cache(panel, g; order, estimate_tol=4e-14, max_depth=5)

Cache tensor-product rules on one curved panel with a GCQ u rule and
an unweighted GL v rule. The u quadrature respects fine segment boundaries
and uses a Jacobi rule for any box that touches the weighted edge.
Use one cache per concurrent row stream. Pass the same `rule_store`
to each cache to share the immutable rules and weighted-axis products
of one source. Lease an optional `scratch` to one active cache at a
time to reuse positions and own-strip moment tables across sources.
Constructing a cache with scratch already leased by a constructor or a
row call throws `ArgumentError`.
"""
function _curved_gcq_near_cache(panel::CurvedPanel, g::_CurvedSurrogate;
                                order::Int=max(length(panel.ru.z0)+10,length(panel.rv.x)+12,
                                               length(panel.rv.x)==12 ? 32 : 24),
                                estimate_tol::Real=4e-14,max_depth::Int=5,
                                local_order::Int=max(length(panel.ru.z0)+6,length(panel.rv.x)+6,18),
                                self_order::Int=_curved_gcq_self_order(panel,g,local_order),
                                radial_order::Int=max(length(panel.ru.z0),length(panel.rv.x),
                                                      cld(length(panel.ru.z0)+length(panel.rv.x),2)+10,22),
                                local_geometry::Bool=true,
                                anisotropic::Bool=length(panel.rv.x)==12 || _curved_admission_aspect_margin(g)>2log(2),
                                rule_store::_CurvedGCQRuleStore=_curved_gcq_rule_store(panel,g),
                                scratch::Union{Nothing,_CurvedGCQNearScratch}=nothing,
                                min_gap_ratio::Real=length(panel.rv.x)==12 ? 0.015 : 0.04,
                                composite_exits::Threads.Atomic{Int}=_CURVED_GCQ_EXACT_COMPOSITE_EXITS)
    _curved_surrogate_has_collapsed_edge(g) &&
        throw(ArgumentError("curved near quadrature does not support collapsed chart edges"))
    is_gcq(panel.ru) && length(panel.rv.segs) == 1 && panel.rv.pw == 0 ||
        throw(ArgumentError("cached GCQ rows require a weighted or graded u rule and a GL v rule"))
    g.anchor == panel.anchor || throw(ArgumentError("GCQ cache needs a surrogate of the source panel"))
    (rule_store.geometry === g && rule_store.ru === panel.ru && rule_store.rv === panel.rv) ||
        throw(ArgumentError("shared GCQ rules need the same source geometry and density rules"))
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
    tree_depth = anisotropic ? 2max_depth : max_depth
    tree_size = anisotropic ? 2^(tree_depth+1)-1 : (4^(tree_depth+1)-1)÷3
    boxes = _CurvedNearPages{_CurvedGLBatchBox}(tree_size)
    rules = _CurvedNearPages{_CurvedGCQBoxRule}(tree_size)
    root = _curved_gcq_batch_root(g,hessian)
    boxes[1] = root
    workspace = scratch === nothing ? _CurvedGLBoxWorkspace(g) :
        _CurvedGLBoxWorkspace(g;lease=scratch.box_lease)
    axes = rule_store.axes
    rule = _curved_gcq_published_rule!(rule_store,root,legendre,transverse,transverse_reference) do
        _curved_gcq_batch_checked_rule(g,panel,legendre,jacobi,root,transverse,transverse_reference,
            workspace,axes;cache_positions=false)
    end
    rules[1] = rule
    logtol = -Float64(log(estimate_tol))
    cutoff2 = (1.2sinh(logtol/order))^2
    pu, pv = length(panel.ru.x), length(panel.rv.x)
    directional_logtol = max(logtol,32.0)
    admission_theta = (directional_logtol/order,directional_logtol/(2v_order-pv+1))
    # The whole panel can be long in either coordinate, including the
    # weighted direction. Include the same short-width margin as GL.
    aspect_margin = _curved_admission_aspect_margin(g)
    root_cutoff2 = (1.2sinh((logtol+aspect_margin)/order)*root.scale)^2
    root_logtol = directional_logtol+aspect_margin
    root_theta = (root_logtol/order,root_logtol/(2v_order-pv+1))
    refs = (_curved_gl_near_gauss01(order+10),_curved_gcq_jacobi01(order+10,panel.ru.pw),
            _curved_gl_near_gauss01(v_order+10),
            _curved_gl_near_gauss01(length(transverse_reference[1])+10))
    measure_resolved = _curved_gcq_published_measure!(rule_store,root,legendre,transverse,transverse_reference) do
        _curved_gcq_admission_measure(g,panel,root,rule,refs,v_order,workspace,axes)
    end
    root_admission = measure_resolved ? _curved_admission_ellipse(g.coeffs,root_theta) : _CURVED_ADMISSION_DISABLED
    root_legacy = _curved_admission_legacy_remainder(root_admission)
    origin = _CurvedCoeff(_curved_surrogate_value(g,(0.0,0.0)))
    global_scale = max(sum(norm,g.cu),sum(norm,g.cv))/2
    work = _CurvedGCQLocalWork(panel.ru,panel.rv,g,local_order,radial_order,local_geometry,workspace;
                              exact_patches=rule_store.local_patches)
    self_work = self_order == local_order ? work :
        _CurvedGCQLocalWork(panel.ru,panel.rv,g,self_order,radial_order,local_geometry,workspace)
    self_work.patches = work.patches
    monotone = _curved_gcq_monotone_projection(g)
    in_use = scratch === nothing ? Threads.Atomic{Bool}(false) : scratch.in_use
    point_buffers = _curved_gcq_lease_points(scratch)
    own_scratch = scratch === nothing ? nothing : scratch.own
    return _CurvedGCQNearCache(g,origin,panel,work,self_work,monotone,sizehint!(NTuple{4,Float64}[],64),
        legendre,jacobi,transverse,transverse_reference,boxes,rules,hessian,global_scale,
        cutoff2,root_cutoff2,root_legacy,root_admission,Dict{Int,_CurvedAdmissionEllipse}(),workspace,rule_store,
        Dict{Int,Bool}(),admission_theta,refs,max_depth,tree_depth,anisotropic,Float64(min_gap_ratio)*g.diameter,
        (zeros(v_order,order),zeros(refined_order,order)),zeros(pv,order),zeros(pv,pu),
        Ref{Union{Nothing,_CurvedGCQBoxBatch}}(nothing),
        Ref{Union{Nothing,_CurvedGCQOwnTree}}(nothing),
        Ref{Union{Nothing,_CurvedGCQOwnStrips}}(nothing),own_scratch,point_buffers,Ref(0),in_use,composite_exits)
end

_curved_gcq_lease_points(::Nothing) = Dict{Int,_CurvedGCQPointBuffers}()

const _CURVED_GCQ_NEAR_LEASE_REJECTIONS = Threads.Atomic{Int}(0)
_curved_gcq_near_lease_rejections() = _CURVED_GCQ_NEAR_LEASE_REJECTIONS[]

@inline function _curved_gcq_acquire_lease(in_use)
    if Threads.atomic_cas!(in_use,false,true)
        Threads.atomic_add!(_CURVED_GCQ_NEAR_LEASE_REJECTIONS,1)
        throw(ArgumentError("GCQ near cache or scratch lease is already in use"))
    end
    return nothing
end

function _curved_gcq_lease_points(scratch::_CurvedGCQNearScratch)
    _curved_gcq_acquire_lease(scratch.in_use)
    try
        foreach(buffers -> fill!(buffers.rules,nothing),values(scratch.points))
        return scratch.points
    finally
        scratch.in_use[] = false
    end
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
    target = _curved_gl_near_physical_target(g,hi,lo,n;remember_position=false)
    return _curved_gl_near_reanchor_target(cache.panel,g,target,hi,lo)
end

_curved_gcq_batch_points!(cache,rule::_CurvedBatchRule) = rule.points

function _curved_gcq_batch_points!(cache,rule::_CurvedGCQBoxRule)
    count = length(rule.jac)
    buffers = get!(_CurvedGCQPointBuffers,cache.point_buffers,count)
    slot = Int(hash(rule.bounds) & (_CURVED_GCQ_POINT_SLOTS-1))+1
    if buffers.rules[slot] !== rule
        if !isassigned(buffers.points,slot)
            buffers.points[slot] = Matrix{Float64}(undef,count,3)
        end
        workspace,g = cache.admission_workspace,cache.geometry
        a,b,c,d = rule.bounds
        u,v = rule.axes
        local_u = resize!(workspace.geometry_u,length(u))
        local_v = resize!(workspace.geometry_v,length(v))
        local_u .= (u .- a)./(b-a)
        local_v .= (v .- c)./(d-c)
        # Evaluate the restricted position polynomial about the box
        # midpoint before rounding individual geometry points.
        series = _curved_gl_box_series!(workspace,g,rule.bounds,zero(_CurvedCoeff))
        _curved_batch_geometry!(buffers.points[slot],nothing,series,local_u,local_v,workspace)
        buffers.rules[slot] = rule
    end
    return buffers.points[slot]
end

@inline _curved_gcq_box_target_low(g,base,x,t,::Val{:sl}) = zero(_CurvedCoeff)

@inline function _curved_gcq_box_target_low(g,base,x,t,::Val{:dt})
    # The far placement stores its displacement from the rounded
    # anchor-frame origin. Preserve the low part of that sum directly.
    if t.c == (0.0,0.0) && !t.chart_anchored && !t.normal_at_foot
        return last(_two_sum(base,_CurvedCoeff(t.w)))
    end
    high,low = _curved_gcq_dd_target(g,t)
    return (_CurvedCoeff(high)-x)+_CurvedCoeff(low)
end

@inline _curved_gcq_box_target(rule::_CurvedGCQBoxRule,x,low) = _curved_gl_batch_tile_target(rule,x,low)
@inline _curved_gcq_box_target(rule::_CurvedBatchRule,x,low) = x

function _curved_gcq_batch_add!(row, cache, rule, x, n, kernel, points=_curved_gcq_batch_points!(cache,rule);
                                low=zero(_CurvedCoeff))
    nu = size(rule.u,1)
    values = view(cache.values[size(rule.v,1)==length(cache.transverse[1]) ? 1 : 2],:,1:nu)
    moment = view(cache.moment,:,1:nu)
    _curved_gl_batch_values!(values,points,_curved_gcq_box_target(rule,x,low),n,kernel,rule.jac)
    mul!(moment,transpose(rule.v),values)
    mul!(cache.projected,moment,rule.u)
    @inbounds @simd for i in eachindex(row)
        row[i] += cache.projected[i]
    end
    return nothing
end

@inline function _curved_gcq_batch_get_rule!(cache, box, index, rules=cache.rules)
    rule = rules[index]
    if rule === nothing
        store = cache.rule_store
        rule = _curved_gcq_published_rule!(store,box,cache.legendre,cache.transverse,cache.transverse_reference) do
            _curved_gcq_batch_checked_rule(cache.geometry,cache.panel,cache.legendre,cache.jacobi,box,
                cache.transverse,cache.transverse_reference,cache.admission_workspace,store.axes;cache_positions=false)
        end
        rules[index] = rule
    end
    return rule
end

function _curved_gcq_batch_child_admit!(cache,box,index,x,distance2,gap,
                                        admission=cache.box_admission,measure=cache.admission_measure,
                                        rules=cache.rules)
    distance2 > gap^2 || return false
    measured = get(measure,index,nothing)
    measured === false && return false
    ellipse = get!(admission,index) do
        C = _curved_gl_box_coefficients!(cache.admission_workspace,cache.geometry,box.bounds)
        margin = _curved_admission_aspect_margin(C)
        q,pv = length(cache.legendre[1]),size(cache.projected,1)
        qv = length(cache.transverse[1])
        a,b = cache.admission_theta
        _curved_admission_ellipse(C,(a+margin/q,b+margin/(2qv-pv+1)))
    end
    _curved_admission_outside(ellipse,x) || return false
    measured === true && return true
    return _curved_gcq_batch_check_measure!(cache,box,index,measure,rules)
end

@noinline function _curved_gcq_batch_check_measure!(cache,box,index,measure,rules)
    rule = _curved_gcq_batch_get_rule!(cache,box,index,rules)
    store = cache.rule_store
    measured = _curved_gcq_published_measure!(store,box,cache.legendre,cache.transverse,cache.transverse_reference) do
        _curved_gcq_admission_measure(cache.geometry,cache.panel,box,rule,cache.admission_ref,
            length(cache.transverse[1]),cache.admission_workspace,store.axes)
    end
    measure[index] = measured
    return measured
end

@inline function _curved_gcq_batch_root_admit(cache,x,distance2)
    return distance2 > cache.min_gap^2 &&
           ((cache.root_legacy && distance2 > cache.root_cutoff2) ||
            _curved_admission_outside(cache.root_admission,x))
end

# A shared child rule in the closer band must pass both certificates.
_curved_gcq_close_gap(cache) =
    length(cache.panel.rv.x) == 12 ? cache.min_gap/3 : cache.min_gap

function _curved_gcq_tree_children!(cache,box,index)
    branching = cache.anisotropic ? 2 : 4
    first = branching*(index-1)+2
    ids = first:first+branching-1
    if cache.boxes[first] === nothing
        a,b,c,d = box.bounds
        u,v = (a+b)/2,(c+d)/2
        regions = if cache.anisotropic
            yu,yv = _curved_surrogate_tangents(cache.geometry,(u,v))
            if (b-a)*_norm3(yu) >= (d-c)*_norm3(yv)
                ((a,u,c,d),(u,b,c,d))
            else
                ((a,b,c,v),(a,b,v,d))
            end
        else
            ((a,u,c,v),(u,b,c,v),(a,u,v,d),(u,b,v,d))
        end
        for (i,bounds) in zip(ids,regions)
            cache.boxes[i] = _curved_gl_batch_box(cache.geometry,cache.hessian,bounds)
        end
    end
    return ids
end

function _curved_gcq_batch_walk!(row, cache, box, index, depth, x, n, kernel, root_distance2,
                                 gap=cache.min_gap, low=zero(_CurvedCoeff))
    distance2 = max(root_distance2,_curved_gl_batch_distance2(box,x))
    if index == 1 ? _curved_gcq_batch_root_admit(cache,x,distance2) :
                    _curved_gcq_batch_child_admit!(cache,box,index,x,distance2,gap)
        rule = _curved_gcq_batch_get_rule!(cache,box,index)
        _curved_gcq_batch_add!(row,cache,rule,x,n,kernel;low)
        return nothing
    end
    if depth == cache.tree_depth || norm(x-box.center)+norm(box.extent) < gap
        # Inside the gap floor, the weighted strips use stable relative
        # displacements from the target foot.
        push!(cache.tail,box.bounds)
        return nothing
    end
    for i in _curved_gcq_tree_children!(cache,box,index)
        child = cache.boxes[i]::_CurvedGLBatchBox
        _curved_gcq_batch_walk!(row,cache,child,i,depth+1,x,n,kernel,root_distance2,gap,low)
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

function _curved_gcq_batch_local!(row,cache,t,kernel,on_chart,separation2=0.16)
    t = _curved_gl_near_recover_anchor(cache,t)
    work = on_chart ? cache.self_work : cache.work
    fill!(work.fine,0.0)
    fill!(work.grouped,0.0)
    work.last_u = (0,NaN,NaN)
    work.last_v = (NaN,NaN)
    g = cache.geometry
    if cache.monotone
        target = _CurvedGCQLocalTarget(cache.panel,g,t,kernel,separation2)
        for bounds in cache.tail
            if on_chart || !_curved_gcq_grouped_tile!(work,target,bounds,kernel)
                _curved_gcq_local_box!(work,g,target,bounds,kernel,on_chart)
            end
        end
    else
        xh,xl = _curved_gcq_dd_target(g,t)
        for bounds in cache.tail
            _curved_gcq_nonmonotone_box!(work,cache.panel,g,t,xh,xl,bounds,cache.hessian,kernel,on_chart)
        end
    end
    mul!(cache.projected,work.fine,work.ru.P)
    @inbounds @simd for i in eachindex(row)
        row[i] += cache.projected[i]+work.grouped[i]
    end
    return nothing
end

# A parent sends its unresolved targets to each child. Visit children in
# scalar walk order so the accepted box contributions sum in the same order.
@inline function _curved_gcq_batch_gather!(rows,cache,work,rule,kernel,offset)
    ids = work.accepted
    count = length(ids)
    count == 0 && return nothing
    points = _curved_gcq_batch_points!(cache,rule)
    if count < 3
        @inbounds for k in ids
            _curved_gcq_batch_add!(view(rows,:,offset+k),cache,rule,work.point[k],work.normal[k],kernel,points;
                                  low=work.point_low[k])
        end
        return nothing
    end
    q, nv = size(rule.u,1),size(rule.v,1)
    tier = nv == size(work.values[1],1) ? 1 : 2
    values = work.values[tier]
    if isempty(values)
        values = zeros(nv,size(work.values[1],2))
        work.values = (work.values[1],values)
    end
    packed = vec(values)
    @inbounds for (j,k) in enumerate(ids)
        section = view(packed,(j-1)*q*nv+1:j*q*nv)
        target = _curved_gcq_box_target(rule,work.point[k],work.point_low[k])
        _curved_gl_batch_values!(section,points,target,work.normal[k],kernel,rule.jac)
    end
    moments = view(work.moment,:,1:q*count)
    mul!(moments,transpose(rule.v),view(values,:,1:q*count))
    projected = cache.projected
    @inbounds for (j,k) in enumerate(ids)
        mul!(projected,view(moments,:,(j-1)*q+1:j*q),rule.u)
        @simd for a in eachindex(projected)
            rows[a,offset+k] += projected[a]
        end
    end
    return nothing
end

function _curved_gcq_batch_tree!(rows,cache,work,box,index,depth,kernel,offset,tiers)
    source = work.pending[depth+1]
    pending = empty!(work.pending[depth+2])
    accepted = empty!(work.accepted)
    gap = _curved_gcq_close_gap(cache)
    extent = norm(box.extent)
    @inbounds for i in source
        x = work.point[i]
        distance2 = depth == 0 ? work.rootdist[i] :
                    max(work.rootdist[i],_curved_gl_batch_distance2(box,x))
        if depth == 0 ? _curved_gcq_batch_root_admit(cache,x,distance2) :
                        _curved_gcq_batch_child_admit!(cache,box,index,x,distance2,gap)
            push!(accepted,i)
            depth == 0 && tiers !== nothing && (tiers[offset+i] = :smooth)
        elseif depth == cache.tree_depth || norm(x-box.center)+extent < gap
            push!(work.tails[i],box.bounds)
        else
            push!(pending,i)
        end
    end
    if !isempty(accepted)
        rule = _curved_gcq_batch_get_rule!(cache,box,index)
        _curved_gcq_batch_gather!(rows,cache,work,rule,kernel,offset)
    end
    isempty(pending) && return nothing
    @inbounds for j in _curved_gcq_tree_children!(cache,box,index)
        child = cache.boxes[j]::_CurvedGLBatchBox
        _curved_gcq_batch_tree!(rows,cache,work,child,j,depth+1,kernel,offset,tiers)
    end
    return nothing
end

function _curved_gcq_own_tree_walk!(rows,cache,tree,box,index,depth,kernel,offset)
    work = tree.work
    source = work.pending[depth+1]
    pending = empty!(work.pending[depth+2])
    accepted = empty!(work.accepted)
    extent = norm(box.extent)
    @inbounds for i in source
        x = work.point[i]
        d2 = max(work.rootdist[i],_curved_gl_batch_distance2(box,x))
        if _curved_gcq_batch_child_admit!(cache,box,index,x,d2,cache.min_gap,tree.admission,tree.measure,tree.rules)
            push!(accepted,i)
        elseif depth == _CURVED_GCQ_OWN_DEPTH || norm(x-box.center)+extent < cache.min_gap
            push!(work.tails[i],box.bounds)
        else
            push!(pending,i)
        end
    end
    if !isempty(accepted)
        rule = _curved_gcq_batch_get_rule!(cache,box,index,tree.rules)
        _curved_gcq_batch_gather!(rows,cache,work,rule,kernel,offset)
    end
    isempty(pending) && return nothing
    a,b,c,d = box.bounds
    u,v = (a+b)/2,(c+d)/2
    # Pick the longer direction of the box in the panel metric.
    # This defines the shared grid without admitting any target.
    regions = (b-a)*tree.metric[1] > (d-c)*tree.metric[2] ?
        ((a,u,c,d),(u,b,c,d)) : ((a,b,c,v),(a,b,v,d))
    @inbounds for k in 1:2
        i = 2index+k-1
        child = tree.boxes[i]
        if child === nothing
            child = _curved_gl_batch_box(cache.geometry,cache.hessian,regions[k])
            tree.boxes[i] = child
        end
        _curved_gcq_own_tree_walk!(rows,cache,tree,child,i,depth+1,kernel,offset)
    end
    return nothing
end

function _curved_gcq_own_rows!(rows,g,cache,targets,kernel,tiers;max_depth=32)
    tree = cache.own_tree[]
    if tree === nothing
        tree = _CurvedGCQOwnTree(cache)
        cache.own_tree[] = tree
    end
    work = tree.work
    root = tree.boxes[1]::_CurvedGLBatchBox
    tiers === nothing || fill!(tiers,:self)
    for first in 1:work.block:length(targets)
        n = min(work.block,length(targets)-first+1)
        offset = first-1
        list = empty!(work.pending[1])
        @inbounds for i in 1:n
            t = targets[offset+i]
            _curved_gl_near_validate_target(g,t,kernel)
            fill!(view(rows,:,offset+i),0.0)
            x = t.c == (0.0,0.0) ? cache.origin : _CurvedCoeff(_curved_surrogate_value(g,t.c))
            work.point[i] = x
            work.point_low[i] = _curved_gcq_box_target_low(g,x,x,t,kernel)
            work.normal[i] = _CurvedCoeff(t.n)
            work.rootdist[i] = _curved_gl_batch_distance2(root,x)
            empty!(work.tails[i])
            push!(list,i)
        end
        _curved_gcq_own_tree_walk!(rows,cache,tree,root,1,0,kernel,offset)
        @inbounds for i in 1:n
            resize!(cache.tail,length(work.tails[i]))
            copyto!(cache.tail,work.tails[i])
            j = offset+i
            accepted = _curved_gcq_own_local!(view(rows,:,j),cache,targets[j],kernel;max_depth)
            if !accepted && tiers !== nothing
                tiers[j] = :exact_self
            end
        end
    end
    return rows
end

function _curved_gcq_batch_tree_rows!(rows,g,cache,work,targets,kernel,tiers)
    root = cache.boxes[1]::_CurvedGLBatchBox
    tiers === nothing || fill!(tiers,:boxes)
    for first in 1:work.block:length(targets)
        n = min(work.block,length(targets)-first+1)
        offset = first-1
        list = empty!(work.pending[1])
        @inbounds for i in 1:n
            t = targets[offset+i]
            _curved_gl_near_validate_target(g,t,kernel)
            fill!(view(rows,:,offset+i),0.0)
            base = t.c == (0.0,0.0) ? cache.origin : _CurvedCoeff(_curved_surrogate_value(g,t.c))
            x = base+_CurvedCoeff(t.w)
            work.point[i] = x
            work.point_low[i] = _curved_gcq_box_target_low(g,base,x,t,kernel)
            work.normal[i] = _CurvedCoeff(t.n)
            work.rootdist[i] = _curved_gl_batch_distance2(root,x)
            empty!(work.tails[i])
            push!(list,i)
        end
        _curved_gcq_batch_tree!(rows,cache,work,root,1,0,kernel,offset,tiers)
        @inbounds for i in 1:n
            isempty(work.tails[i]) && continue
            resize!(cache.tail,length(work.tails[i]))
            copyto!(cache.tail,work.tails[i])
            j = offset+i
            _curved_gcq_batch_local!(view(rows,:,j),cache,targets[j],kernel,false)
            tiers === nothing || (tiers[j] = :mixed)
        end
    end
    return rows
end

"""
    _curved_gcq_near_rows!(rows, g, cache, targets, Val(kernel); tiers=nothing)

Write raw GCQ cardinal rows in panel node order. Prepared targets use
the same foot and displacement convention as the GL near-row API.
Close offsets use cached rules away from the target and metric-aware
weighted strips on the unresolved boxes. On-chart targets at order 12
share certified rectangular rules. An unresolved own row uses checked
original-chart quadrature and reports tier `:exact_self`.
For a non-affine strip that uses original-chart Dᵀ normal tangents,
the chart position or derivative must support their verification in BigFloat.

Use a cache and its optional scratch in one active call at a time.
An overlapping row call on the same cache or scratch throws
`ArgumentError`. Cache construction also needs exclusive scratch access.
"""
function _curved_gcq_near_rows!(rows::AbstractMatrix{Float64}, g::_CurvedSurrogate,
                               cache::_CurvedGCQNearCache, targets::AbstractVector{_CurvedGLNearTarget},
                               kernel::Union{Val{:sl},Val{:dt}};tiers=nothing)
    _curved_gcq_acquire_lease(cache.in_use)
    try
        _curved_gcq_near_leased_rows!(rows,g,cache,targets,kernel,tiers)
        return _curved_near_check_rows(rows)
    finally
        cache.in_use[] = false
    end
end

function _curved_gcq_near_leased_rows!(rows,g,cache,targets,kernel,tiers)
    Base.require_one_based_indexing(rows,targets)
    g === cache.geometry || throw(ArgumentError("cached GCQ rows need the cache's surrogate"))
    size(rows) == (length(cache.projected),length(targets)) ||
        throw(DimensionMismatch("cached GCQ rows"))
    if tiers !== nothing
        Base.require_one_based_indexing(tiers)
        length(tiers) == length(targets) || throw(DimensionMismatch("cached GCQ tiers"))
    end
    isempty(targets) && return rows
    targets = _curved_gl_near_anchor_targets(cache,targets)
    own_tree = cache.max_depth == 5 && length(cache.panel.rv.x) == 12
    if own_tree && all(t -> all(iszero,t.w),targets)
        return _curved_gcq_own_rows!(rows,g,cache,targets,kernel,tiers)
    end
    if length(targets) >= 32 && all(t -> !all(iszero,t.w),targets)
        work = cache.batch[]
        if work === nothing
            work = _CurvedGCQBoxBatch(cache,32)
            cache.batch[] = work
        end
        return _curved_gcq_batch_tree_rows!(rows,g,cache,work,targets,kernel,tiers)
    end
    root = cache.boxes[1]::_CurvedGLBatchBox
    rule = cache.rules[1]::_CurvedGCQBoxRule
    for j in eachindex(targets)
        t = targets[j]
        on_chart = all(iszero,t.w)
        if own_tree && on_chart
            ids = j:j
            own_tiers = tiers === nothing ? nothing : view(tiers,ids)
            _curved_gcq_own_rows!(view(rows,:,ids),g,cache,view(targets,ids),kernel,own_tiers)
            continue
        end
        _curved_gl_near_validate_target(g,t,kernel)
        row = view(rows,:,j)
        fill!(row,0.0)
        origin = t.c == (0.0,0.0) ? cache.origin : _CurvedCoeff(_curved_surrogate_value(g,t.c))
        x = origin+_CurvedCoeff(t.w)
        low = _curved_gcq_box_target_low(g,origin,x,t,kernel)
        n = _CurvedCoeff(t.n)
        root_distance2 = _curved_gl_batch_distance2(root,x)
        tier = if !on_chart && _curved_gcq_batch_root_admit(cache,x,root_distance2)
            _curved_gcq_batch_add!(row,cache,rule,x,n,kernel;low)
            :smooth
        else
            empty!(cache.tail)
            gap = on_chart ? cache.min_gap : _curved_gcq_close_gap(cache)
            _curved_gcq_batch_walk!(row,cache,root,1,0,x,n,kernel,root_distance2,gap,low)
            if isempty(cache.tail)
                :boxes
            else
                if on_chart
                    _curved_gcq_own_local!(row,cache,t,kernel) ? :self : :exact_self
                else
                    _curved_gcq_batch_local!(row,cache,t,kernel,false)
                    :mixed
                end
            end
        end
        tiers === nothing || (tiers[j] = tier)
    end
    return rows
end

"""
    _curved_near_cost_hint(cache, target, kernel)

Return the scheduling class `tier` and an estimated kernel point count
`points` for a prepared target. The source enclosure and quadrature orders
determine this estimate. The row evaluator assigns its own tier after
checking admission and any local quadrature.
"""
_curved_near_cost_hint(cache::_CurvedGCQNearCache,t::_CurvedGLNearTarget,kernel) =
    _curved_near_cost_hint(cache,t.c,t.w,t.check_foot,kernel)

function _curved_near_cost_hint(cache::_CurvedGCQNearCache,c,w,check_foot,kernel)
    root = cache.boxes[1]::_CurvedGLBatchBox
    rule = cache.rules[1]::_CurvedGCQBoxRule
    points = length(rule.jac)
    if all(iszero,w)
        # Near the graded edge an own row intersects more fine intervals.
        cells = cache.panel.ru.segs
        left = searchsortedlast(cells,(0.0,c[1]);by=last)
        n = (64+8(length(cells)-left))*length(cache.self_work.nodes)^2
        return (tier=:self,points=48points+n)
    end
    g = cache.geometry
    x = (c == (0.0,0.0) ? cache.origin : _CurvedCoeff(_curved_surrogate_value(g,c)))+_CurvedCoeff(w)
    distance2 = _curved_gl_batch_distance2(root,x)
    _curved_gcq_batch_root_admit(cache,x,distance2) && return (tier=:smooth,points)
    gap2 = max(distance2,check_foot ? _dot3(w,w) : 0.0)
    levels = _curved_near_cost_levels(root.scale,gap2,cache.max_depth)
    n = (1+3levels)*points
    if gap2 < cache.min_gap^2
        return (tier=:mixed,points=n+48length(cache.work.nodes)^2)
    end
    return (tier=:boxes,points=n)
end
