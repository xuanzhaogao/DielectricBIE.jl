# Columns express T_k(center + width*x) in the local Chebyshev basis.
function _curved_restrict_axis(n, center, width)
    return _curved_restrict_axis!(Matrix{Float64}(undef,n,n),center,width)
end

function _curved_restrict_axis!(A,center,width)
    n = size(A,1)
    fill!(A,0.0)
    A[1,1] = 1.0
    n == 1 && return A
    A[1,2], A[2,2] = center, width
    for j in 2:n-1
        for i in 1:j
            c = A[i,j]
            A[i,j+1] += 2center*c - A[i,j-1]
            if i == 1
                A[2,j+1] += 2width*c
            else
                A[i-1,j+1] += width*c
                A[i+1,j+1] += width*c
            end
        end
    end
    return A
end

const _CurvedBoxInterval = NTuple{2,Float64}
const _CurvedBoxRuleInterval = Tuple{Float64,Float64,Int}

mutable struct _CurvedTensorGeometry
    panel::Union{Nothing,_CurvedSurrogate}
    packed_fields::UInt8
    coefficients::NTuple{3,Vector{Float64}}
    restricted::Vector{Float64}
    u_basis::Vector{Float64}
    v_basis::Vector{Float64}
    intermediate::Vector{Float64}
    values::Vector{Float64}
end

_CurvedTensorGeometry() = _CurvedTensorGeometry(nothing,0x00,ntuple(_ -> Float64[],Val(3)),
    Float64[],Float64[],Float64[],Float64[],Float64[])

mutable struct _CurvedGLBoxScratch
    owner::_CurvedSurrogate
    bounds::NTuple{4,Float64}
    restriction::Matrix{_CurvedCoeff}
    product::Matrix{Float64}
    u_transform::Matrix{Float64}
    position::Matrix{_CurvedCoeff}
    du::Matrix{_CurvedCoeff}
    dv::Matrix{_CurvedCoeff}
end

const _CURVED_BOX_AXIS_SLOTS = 64

mutable struct _CurvedBoxAxisBuffers
    owner::Union{Nothing,_CurvedSurrogate}
    bounds::Vector{_CurvedBoxInterval}
    slots::Vector{NTuple{3,Vector{Float64}}}
end

_CurvedBoxAxisBuffers() = _CurvedBoxAxisBuffers(nothing,fill((NaN,NaN),_CURVED_BOX_AXIS_SLOTS),
    Vector{NTuple{3,Vector{Float64}}}(undef,_CURVED_BOX_AXIS_SLOTS))

struct _CurvedBoxTransforms
    keys::Vector{Tuple{Int,Float64,Float64}}
    slots::Vector{Vector{Float64}}
end

_CurvedBoxTransforms() = _CurvedBoxTransforms(fill((0,NaN,NaN),_CURVED_BOX_AXIS_SLOTS),
    Vector{Vector{Float64}}(undef,_CURVED_BOX_AXIS_SLOTS))

function _curved_box_transform!(cache,n,c,d)
    key = (n,c,d)
    slot = Int(hash(key) & (_CURVED_BOX_AXIS_SLOTS-1))+1
    if !isassigned(cache.slots,slot)
        cache.slots[slot] = Float64[]
    end
    V = _curved_tensor_matrix!(cache.slots[slot],n,n)
    if cache.keys[slot] != key
        _curved_restrict_axis!(V,c+d-1,d-c)
        cache.keys[slot] = key
    end
    return V
end

struct _CurvedGLBoxLease
    geometry::_CurvedTensorGeometry
    u_coefficients::_CurvedBoxAxisBuffers
    v_transform::_CurvedBoxTransforms
    restriction::Base.RefValue{Union{Nothing,_CurvedGLBoxScratch}}
end

_CurvedGLBoxLease() = _CurvedGLBoxLease(_CurvedTensorGeometry(),_CurvedBoxAxisBuffers(),
    _CurvedBoxTransforms(),Ref{Union{Nothing,_CurvedGLBoxScratch}}(nothing))

mutable struct _CurvedGLBoxWorkspace
    components::NTuple{3,Matrix{Float64}}
    u_basis::Dict{_CurvedBoxRuleInterval,Matrix{Float64}}
    v_basis::Dict{_CurvedBoxRuleInterval,Matrix{Float64}}
    last_bounds::NTuple{4,Float64}
    last_coefficients::Matrix{_CurvedCoeff}
    lease::_CurvedGLBoxLease
    geometry_u::Vector{Float64}
    geometry_v::Vector{Float64}
    measure_jac::Vector{Float64}
    measure_candidate::Vector{Float64}
    measure_reference::Vector{Float64}
    projected_candidate::Vector{Float64}
    projected_reference::Vector{Float64}
    cardinals::Vector{Float64}
    admission_weights::Vector{NTuple{2,Float64}}
end

function _CurvedGLBoxWorkspace(g;
    u_basis=Dict{_CurvedBoxRuleInterval,Matrix{Float64}}(),
    v_basis=Dict{_CurvedBoxRuleInterval,Matrix{Float64}}(),
    lease=_CurvedGLBoxLease())
    components = ntuple(k -> map(c -> c[k],g.coeffs),Val(3))
    return _CurvedGLBoxWorkspace(components,u_basis,v_basis,
        (NaN,NaN,NaN,NaN),Matrix{_CurvedCoeff}(undef,0,0),lease,
        Float64[],Float64[],Float64[],Float64[],Float64[],Float64[],Float64[],Float64[],
        Vector{NTuple{2,Float64}}(undef,maximum(size(g.coeffs))))
end

struct _CurvedGLBoxSeries{C,U,V}
    coeffs::C
    cu::U
    cv::V
    derivative_tail::Float64
end

function _curved_gl_box_scratch!(work,g)
    scratch = work.lease.restriction[]
    if scratch === nothing || size(scratch.restriction) != size(g.coeffs)
        m,n = size(g.coeffs)
        scratch = _CurvedGLBoxScratch(g,(NaN,NaN,NaN,NaN),
            similar(g.coeffs),Matrix{Float64}(undef,m,n),Matrix{Float64}(undef,m,m),
            similar(g.coeffs),similar(g.cu),similar(g.cv))
        work.lease.restriction[] = scratch
    elseif scratch.owner !== g
        scratch.owner = g
        scratch.bounds = (NaN,NaN,NaN,NaN)
    end
    return scratch
end

function _curved_gl_box_left!(work,scratch,g,bounds)
    buffers = work.lease.u_coefficients
    if buffers.owner !== g
        buffers.owner = g
        fill!(buffers.bounds,(NaN,NaN))
    end
    slot = Int(hash(bounds) & (_CURVED_BOX_AXIS_SLOTS-1))+1
    if !isassigned(buffers.slots,slot)
        buffers.slots[slot] = ntuple(_ -> Float64[],Val(3))
    end
    m,n = size(g.coeffs)
    left = map(s -> _curved_tensor_matrix!(s,m,n),buffers.slots[slot])
    if buffers.bounds[slot] != bounds
        a,b = bounds
        U = _curved_restrict_axis!(scratch.u_transform,a+b-1,b-a)
        for k in 1:3
            mul!(left[k],U,work.components[k])
        end
        buffers.bounds[slot] = bounds
    end
    return left
end

# The restriction is borrowed until the next box. Admission and rule
# construction consume it within the current stream and publish only
# their own data.
function _curved_gl_box_coefficients!(work,g,bounds)
    scratch = _curved_gl_box_scratch!(work,g)
    C = scratch.restriction
    bounds == scratch.bounds && return C
    a,b,c,d = bounds
    left = _curved_gl_box_left!(work,scratch,g,(a,b))
    V = _curved_box_transform!(work.lease.v_transform,size(C,2),c,d)
    for k in 1:3
        mul!(scratch.product,left[k],transpose(V))
        @inbounds for j in eachindex(C)
            C[j] = k == 1 ? _CurvedCoeff(scratch.product[j],0,0) :
                Base.setindex(C[j],scratch.product[j],k)
        end
    end
    scratch.bounds = bounds
    return C
end

function _curved_gl_box_coefficients(work,g,bounds)
    bounds == work.last_bounds && return work.last_coefficients
    work.last_coefficients = copy(_curved_gl_box_coefficients!(work,g,bounds))
    work.last_bounds = bounds
    return work.last_coefficients
end

function _curved_gl_box_series(work,g,bounds,
    center = _CurvedCoeff(_curved_surrogate_value(g, ((bounds[1]+bounds[2])/2,(bounds[3]+bounds[4])/2))))
    series = _curved_gl_box_series!(work,g,bounds,center)
    return _CurvedGLBoxSeries(copy(series.coeffs),copy(series.cu),copy(series.cv),series.derivative_tail)
end

function _curved_gl_box_series!(work, g, bounds,
    center = _CurvedCoeff(_curved_surrogate_value(g, ((bounds[1]+bounds[2])/2,(bounds[3]+bounds[4])/2))))
    a,b,c,d = bounds
    u,v = b-a,d-c
    C = _curved_gl_box_coefficients!(work,g,bounds)
    m,n = size(C)

    # |T′_k| ≤ k² on [-1,1]. Include position and both tangents in
    # the discarded tail, with tangents expressed in panel coordinates.
    width = min(u,v)
    limit = eps(Float64)*g.diameter*width/2048
    discarded = 0.0
    loss(i,j) = max(i-1,j-1)^2*norm(C[i,j])
    for k in m:-1:2
        tail = sum(j -> loss(k,j),1:n)
        discarded+tail <= limit || break
        discarded += tail
        m = k-1
    end
    for k in n:-1:2
        tail = sum(i -> loss(i,k),1:m)
        discarded+tail <= limit || break
        discarded += tail
        n = k-1
    end
    scratch = _curved_gl_box_scratch!(work,g)
    coeffs = view(scratch.position,1:m,1:n)
    copyto!(coeffs,view(C,1:m,1:n))
    # Recover the position at the box midpoint directly from the panel
    # expansion. Restriction roundoff in the constant term can dominate
    # a double-layer action using a nearly tangential target normal.
    coeffs[1,1] = zero(_CurvedCoeff)
    coeffs[1,1] = center - _surrogate_cheb_value(coeffs,0.0,0.0)
    cu = view(scratch.du,1:max(m-1,1),1:n)
    cv = view(scratch.dv,1:m,1:max(n-1,1))
    _surrogate_cheb_derivative!(cu,coeffs)
    _surrogate_v_derivative!(cv,coeffs)
    cu ./= u
    cv ./= v
    return _CurvedGLBoxSeries(coeffs,cu,cv,2discarded/width)
end

function _curved_gl_box_tangent_bound(C, weights, ::Val{U}) where U
    bound = 0.0
    @inbounds for j in axes(C,2), i in axes(C,1)
        i == j == 1 && continue
        bound += norm(C[i,j])*weights[U ? i : j]
    end
    return bound
end

function _curved_gl_box_measure_weights(dims, pu, pv, q)
    # With x-dependent cardinal polynomials of degree p-1, the q-point
    # rule integrates a Chebyshev truncation of the measure to 2q-p.
    # The GL Lebesgue constant is bounded by p via Cauchy-Schwarz on
    # the discrete Legendre reproducing kernel. Account for both
    # directions and |J|/min(J) ≤ 1.4/0.6 on the admitted ellipse.
    n_u,n_v = 2q-pu,2q-pv
    min(n_u,n_v) > 0 || return nothing
    return map(dims,(n_u,n_v)) do degree,n
        log_rho = max(log(2.0),log(32pu*pv/1e-14)/n)
        [cosh(j*log_rho) for j in 0:degree-1]
    end
end

function _curved_gl_box_measure_resolved(series, pu, pv, q::Int)
    dims = max.(size(series.cu),size(series.cv))
    return _curved_gl_box_measure_resolved(series,pu,pv,_curved_gl_box_measure_weights(dims,pu,pv,q))
end

function _curved_gl_box_measure_resolved(series, pu, pv, weights)
    weights === nothing && return false
    u0,v0 = series.cu[1],series.cv[1]
    nu,nv = norm(u0),norm(v0)
    area = norm(cross(u0,v0))
    area > 0 || return false
    for k in 1:2
        du = _curved_gl_box_tangent_bound(series.cu,weights[k],Val(k==1))
        dv = _curved_gl_box_tangent_bound(series.cv,weights[k],Val(k==1))
        normal_bound = nu*dv+nv*du+du*dv
        # If a cross product deviates by B, its squared bilinear norm
        # deviates by at most 2|n₀|B+B². Below 0.4|n₀| the square root
        # stays in the analytic disk about the positive constant.
        normal_bound <= 0.4area || return false
        tail = series.derivative_tail
        # The cardinal action of the real truncation error also carries
        # the two Lebesgue factors in the error bound.
        tail*(nu+nv+du+dv+tail) <= 2e-15area/(pu*pv) || return false
    end
    return true
end

function _curved_gl_box_direct_geometry(work, g, bounds, z)
    q = length(z)
    points = Matrix{Float64}(undef,q*q,3)
    jac = Vector{Float64}(undef,q*q)
    u,v = _curved_gl_box_nodes!(work,bounds,z)
    _curved_box_geometry!(points,jac,work,g,bounds,u,v)
    return points,jac
end

function _curved_gl_box_nodes!(work,bounds,z)
    a,b,c,d = bounds
    u = resize!(work.geometry_u,length(z))
    v = resize!(work.geometry_v,length(z))
    u .= muladd.(b-a,z,a)
    v .= muladd.(d-c,z,c)
    return u,v
end

function _curved_gl_box_direct_measure!(work,g,bounds,z)
    u,v = _curved_gl_box_nodes!(work,bounds,z)
    return _curved_box_measure!(work,g,bounds,u,v)
end

function _curved_box_measure!(work,g,bounds,u,v)
    jac = resize!(work.measure_jac,length(u)*length(v))
    _curved_box_geometry!(nothing,jac,work,g,bounds,u,v)
    return jac
end

function _curved_tensor_basis!(basis,nodes)
    m = size(basis,1)
    @inbounds for j in eachindex(nodes)
        x = _surrogate_coordinate(nodes[j])
        basis[1,j] = 1.0
        m == 1 && continue
        basis[2,j] = x
        for k in 3:m
            basis[k,j] = muladd(2x,basis[k-1,j],-basis[k-2,j])
        end
    end
    return basis
end

@inline function _curved_tensor_matrix!(buffer,m,n)
    count = m*n
    length(buffer) < count && resize!(buffer,count)
    return reshape(view(buffer,1:count),m,n)
end

function _curved_tensor_coefficients!(packed,fields,m,n)
    width = 3length(fields)
    A = _curved_tensor_matrix!(packed,n,width*m)
    for (field,C) in enumerate(fields)
        cu,cv = size(C)
        @inbounds for i in 1:m
            first = width*(i-1)+3(field-1)
            for j in 1:n
                value = i <= cu && j <= cv ? C[i,j] : zero(_CurvedCoeff)
                A[j,first+1] = value[1]
                A[j,first+2] = value[2]
                A[j,first+3] = value[3]
            end
        end
    end
    return A
end

function _curved_tensor_coefficients!(work,g::_CurvedSurrogate,fields,m,n)
    if work.panel !== g
        work.panel = g
        work.packed_fields = 0x00
    end
    packed = work.coefficients[length(fields)]
    flag = 0x01 << (length(fields)-1)
    if iszero(work.packed_fields & flag)
        A = _curved_tensor_coefficients!(packed,fields,m,n)
        work.packed_fields |= flag
        return A
    end
    return _curved_tensor_matrix!(packed,n,3length(fields)*m)
end

_curved_tensor_coefficients!(work,g::_CurvedGLBoxSeries,fields,m,n) =
    _curved_tensor_coefficients!(work.restricted,fields,m,n)

function _curved_tensor_geometry!(points,jac,work,g,u,v)
    fields = points === nothing ? (g.cu,g.cv) :
             jac === nothing ? (g.coeffs,) : (g.coeffs,g.cu,g.cv)
    _curved_tensor_geometry!(points,jac,work,g,fields,u,v)
    return nothing
end

function _curved_tensor_geometry!(points,jac,work,g,fields,u,v)
    m,n = size(g.coeffs)
    qu,qv = length(u),length(v)
    width = 3length(fields)
    C = _curved_tensor_coefficients!(work,g,fields,m,n)
    U = _curved_tensor_basis!(_curved_tensor_matrix!(work.u_basis,m,qu),u)
    V = m == n && u === v ? U :
        _curved_tensor_basis!(_curved_tensor_matrix!(work.v_basis,n,qv),v)
    # Keep the v nodes contiguous, then the fields, then the u modes.
    # The second contraction can use the same intermediate without a copy.
    mul!(_curved_tensor_matrix!(work.intermediate,qv,width*m),transpose(V),C)
    values = _curved_tensor_matrix!(work.values,width*qv,qu)
    mul!(values,_curved_tensor_matrix!(work.intermediate,width*qv,m),U)
    for i in 1:qu
        offset = (i-1)*qv
        if points !== nothing
            @inbounds @simd for j in 1:qv
                points[offset+j,1] = values[j,i]
                points[offset+j,2] = values[j+qv,i]
                points[offset+j,3] = values[j+2qv,i]
            end
        end
        if jac !== nothing
            a = points === nothing ? 0 : 3qv
            @inbounds @simd for j in 1:qv
                k = a+j
                yu = (values[k,i],values[k+qv,i],values[k+2qv,i])
                yv = (values[k+3qv,i],values[k+4qv,i],values[k+5qv,i])
                jac[offset+j] = _norm3(_cross3(yu,yv))/(4π)
            end
        end
    end
    return nothing
end

_curved_box_geometry!(points,jac,work,g,bounds,u,v) =
    _curved_tensor_geometry!(points,jac,work.lease.geometry,g,u,v)
