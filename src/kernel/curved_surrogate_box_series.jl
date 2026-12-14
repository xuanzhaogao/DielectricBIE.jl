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

mutable struct _CurvedGLBoxScratch
    bounds::NTuple{4,Float64}
    restriction::Matrix{_CurvedCoeff}
    product::Matrix{Float64}
    u_transform::Matrix{Float64}
    position::Matrix{_CurvedCoeff}
    du::Matrix{_CurvedCoeff}
    dv::Matrix{_CurvedCoeff}
end

mutable struct _CurvedGLBoxWorkspace
    components::NTuple{3,Matrix{Float64}}
    u_coeffs::Dict{_CurvedBoxInterval,NTuple{3,Matrix{Float64}}}
    v_transform::Dict{_CurvedBoxInterval,Matrix{Float64}}
    u_slices::Dict{_CurvedBoxRuleInterval,NTuple{3,Matrix{_CurvedCoeff}}}
    u_basis::Dict{_CurvedBoxRuleInterval,Matrix{Float64}}
    v_basis::Dict{_CurvedBoxRuleInterval,Matrix{Float64}}
    last_bounds::NTuple{4,Float64}
    last_coefficients::Matrix{_CurvedCoeff}
    scratch::Union{Nothing,_CurvedGLBoxScratch}
    geometry_u::Vector{Float64}
    geometry_v::Vector{Float64}
    geometry_y::Vector{Float64}
    measure_jac::Vector{Float64}
    measure_candidate::Vector{Float64}
    measure_reference::Vector{Float64}
    geometry_slices::NTuple{3,Vector{_CurvedCoeff}}
    admission_weights::Vector{NTuple{2,Float64}}
end

function _CurvedGLBoxWorkspace(g;
    u_basis=Dict{_CurvedBoxRuleInterval,Matrix{Float64}}(),
    v_basis=Dict{_CurvedBoxRuleInterval,Matrix{Float64}}(),
    v_transform=Dict{_CurvedBoxInterval,Matrix{Float64}}())
    components = ntuple(k -> map(c -> c[k],g.coeffs),Val(3))
    return _CurvedGLBoxWorkspace(components,Dict{_CurvedBoxInterval,typeof(components)}(),
        v_transform,Dict{_CurvedBoxRuleInterval,NTuple{3,Matrix{_CurvedCoeff}}}(),u_basis,v_basis,
        (NaN,NaN,NaN,NaN),Matrix{_CurvedCoeff}(undef,0,0),nothing,
        Float64[],Float64[],Float64[],Float64[],Float64[],Float64[],
        ntuple(_ -> _CurvedCoeff[],Val(3)),Vector{NTuple{2,Float64}}(undef,maximum(size(g.coeffs))))
end

struct _CurvedGLBoxSeries{C,U,V}
    coeffs::C
    cu::U
    cv::V
    derivative_tail::Float64
end

function _curved_gl_box_scratch!(work,g)
    scratch = work.scratch
    if scratch === nothing
        m,n = size(g.coeffs)
        scratch = _CurvedGLBoxScratch((NaN,NaN,NaN,NaN),
            similar(g.coeffs),Matrix{Float64}(undef,m,n),Matrix{Float64}(undef,m,m),
            similar(g.coeffs),similar(g.cu),similar(g.cv))
        work.scratch = scratch
    end
    return scratch
end

# The restriction is borrowed until the next box. Admission and rule
# construction consume it within the current stream and publish only
# their own data.
function _curved_gl_box_coefficients!(work,g,bounds)
    scratch = _curved_gl_box_scratch!(work,g)
    C = scratch.restriction
    bounds == scratch.bounds && return C
    a,b,c,d = bounds
    u,v = b-a,d-c
    left = get!(work.u_coeffs,(a,b)) do
        U = _curved_restrict_axis!(scratch.u_transform,a+b-1,u)
        map(C -> U*C,work.components)
    end
    V = get!(() -> _curved_restrict_axis(size(C,2),c+d-1,v),work.v_transform,(c,d))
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

# The reference measure only needs tangents. Keep its Jacobians in the
# stream workspace and populate positions only for rules we retain.
function _curved_box_geometry!(points,jac,work,g,bounds,u,v)
    a,b,_,_ = bounds
    slices = get!(work.u_slices,(a,b,length(u))) do
        x = _surrogate_coordinate.(u)
        map((g.coeffs,g.cu,g.cv)) do C
            [_surrogate_cheb_column(C,xx,j) for j in axes(C,2), xx in x]
        end
    end
    y = resize!(work.geometry_y,length(v))
    y .= _surrogate_coordinate.(v)
    nv = length(y)
    @inbounds for i in eachindex(u)
        columns = map(C -> view(C,:,i),slices)
        for j in eachindex(y)
            l = (i-1)*nv+j
            if points !== nothing
                p = columns[1]
                point = _curved_gl_near_slice(p,y[j],length(p))
                points[l,1],points[l,2],points[l,3] = point
            end
            if jac !== nothing
                cu,cv = columns[2],columns[3]
                yu = _curved_gl_near_slice(cu,y[j],length(cu))
                yv = _curved_gl_near_slice(cv,y[j],length(cv))
                jac[l] = _norm3(_cross3(yu,yv))/(4π)
            end
        end
    end
    return nothing
end
