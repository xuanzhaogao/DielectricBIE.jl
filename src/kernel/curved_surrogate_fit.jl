# Reconstruct the position series from derivative samples. Integration
# suppresses high-frequency sample noise and keeps the position, tangents,
# and divided differences tied to the same polynomial.
@inline function _surrogate_fit_tangents(p, u, v)
    if p.dmap === nothing
        return _map_derivative(t -> p.lmap(t,v), u), _map_derivative(t -> p.lmap(u,t), v)
    end
    return p.dmap(u,v)
end

function _surrogate_fit_hessian(p,u,v,::Type{R}=Float64) where R
    tangents = t -> begin
        a, b = _surrogate_fit_tangents(p,t[1],t[2])
        SVector(a...,b...)
    end
    D = ForwardDiff.jacobian(tangents, SVector(u,v))
    uu = SVector{3,R}(D[1,1],D[2,1],D[3,1])
    uv = SVector{3,R}((D[4,1]+D[1,2])/2,(D[5,1]+D[2,2])/2,(D[6,1]+D[3,2])/2)
    vv = SVector{3,R}(D[4,2],D[5,2],D[6,2])
    return uu, uv, vv
end

# The common fit grids are small. Store their DCT-II matrices once
# and apply each axis in a fixed order without a shared FFTW planner.
const _SURROGATE_DCT_MATRICES = ntuple(2) do size_index
    n = 8size_index
    [2cospi((2j-1)*(k-1)/(2n)) for j in 1:n, k in 1:n]
end

function _surrogate_roots_transform!(A)
    n = size(A, 2)
    if n != 8 && n != 16
        FFTW.r2r!(A, FFTW.REDFT10, (2, 3))
        return A
    end
    C = _SURROGATE_DCT_MATRICES[n ÷ 8]
    scratch = similar(A)
    @inbounds for j in 1:n, i in 1:n, k in 1:3
        s = 0.0
        for p in 1:n
            s = muladd(C[p, i], A[k, p, j], s)
        end
        scratch[k, i, j] = s
    end
    @inbounds for j in 1:n, i in 1:n, k in 1:3
        s = 0.0
        for p in 1:n
            s = muladd(C[p, j], scratch[k, i, p], s)
        end
        A[k, i, j] = s
    end
    return A
end

function _surrogate_roots_coefficients!(A)
    n = size(A,2)
    _surrogate_roots_transform!(A)
    # The advanced samples are arranged in increasing panel coordinate.
    # REDFT10 returns twice each cosine sum, with the opposite parity
    # convention and a doubled constant coefficient.
    floors = ntuple(k -> 3eps(Float64)*maximum(abs, view(A,k,:,:)), 3)
    return [_CurvedCoeff(ntuple(k -> abs(A[k,i,j]) <= floors[k] ? 0.0 :
                                  A[k,i,j] * (isodd(i+j) ? -1.0 : 1.0) /
                                  (n*n*(i==1 ? 2 : 1)*(j==1 ? 2 : 1)), 3))
            for i in 1:n, j in 1:n]
end

function _surrogate_integrate_v(C)
    m, n = size(C)
    D = zeros(eltype(C), m, n + 1)
    _surrogate_integrate_u!(PermutedDimsArray(D, (2, 1)), PermutedDimsArray(C, (2, 1)))
    return D
end

_surrogate_roots(n) = [sinpi((2i-1)/(4n))^2 for i in 1:n]

function _surrogate_hessian_coefficients(p, n, origin; mixed_for_v=false)
    # Even-order roots avoid panel endpoints and coordinate midpoints,
    # where some charts give undefined AD derivatives at an isolated pole.
    x = _surrogate_roots(n)
    Huu, Huv, Hvv = (Array{Float64}(undef,3,n,n) for _ in 1:3)
    for j in 1:n, i in 1:n
        d = _surrogate_fit_hessian(p,x[i],x[j])
        for k in 1:3
            Huu[k,i,j], Huv[k,i,j], Hvv[k,i,j] = d[1][k], d[2][k], d[3][k]
        end
    end
    all(isfinite,Huu) && all(isfinite,Huv) && all(isfinite,Hvv) || return nothing
    U = _surrogate_integrate_u(_surrogate_integrate_u(_surrogate_roots_coefficients!(Huu)))
    V = _surrogate_integrate_v(_surrogate_integrate_v(_surrogate_roots_coefficients!(Hvv)))
    # Take the T₁×T₁ term from the mixed derivative. On a graded chart the
    # same derivative can also recover mixed modes otherwise obtained from
    # the second v derivative, which has a larger scale along the edge.
    M = _surrogate_integrate_u(_surrogate_integrate_v(_surrogate_roots_coefficients!(Huv)))
    C = zeros(_CurvedCoeff,n+2,n+2)
    for j in 1:n+2, i in 1:n+2
        if mixed_for_v && 2 <= i < j <= n+1
            C[i,j] = M[i,j]
        elseif i >= 3 && i >= j && j <= n
            C[i,j] = U[i,j]
        elseif j >= 3 && i <= n
            C[i,j] = V[i,j]
        end
    end
    C[2,2] = M[2,2]
    uv = (0.4375,0.5625)
    x0, y0 = _surrogate_coordinate.(uv)
    yu, yv = map(_CurvedCoeff,_surrogate_fit_tangents(p,uv...))
    C[2,1] = (yu - _surrogate_cheb_value(_surrogate_cheb_derivative(C),x0,y0))/2
    C[1,2] = (yv - _surrogate_cheb_value(_surrogate_v_derivative(C),x0,y0))/2
    C[1,1] = origin - _surrogate_cheb_value(C,-1.0,-1.0)
    return C
end

# For maps that expose Float64 tangents only, sample the tangent derivative
# on two local interpolation grids. The check includes their disagreement.
function _surrogate_tangent_difference(p, uv, tangents, axis, nodes)
    c = uv[axis]
    du = dv = zero(_CurvedCoeff)
    for (j,t) in enumerate(nodes)
        # Differentiate the j-th Lagrange polynomial as a product so
        # the weights are defined even if the check point is a sample.
        value = denominator = 1.0
        derivative = 0.0
        for (k,x) in enumerate(nodes)
            k == j && continue
            derivative = muladd(derivative,c-x,value)
            value *= c-x
            denominator *= t-x
        end
        w = derivative/denominator
        sample = axis == 1 ? _surrogate_fit_tangents(p,t,uv[2]) :
                             _surrogate_fit_tangents(p,uv[1],t)
        du += w*(_CurvedCoeff(sample[1]) - tangents[1])
        dv += w*(_CurvedCoeff(sample[2]) - tangents[2])
    end
    return du,dv
end

function _surrogate_numerical_hessian(p, uv, tangents, nodes)
    uu, vu = _surrogate_tangent_difference(p,uv,tangents,1,nodes)
    uvderivative, vv = _surrogate_tangent_difference(p,uv,tangents,2,nodes)
    return uu,(uvderivative+vu)/2,vv
end

function _surrogate_curvature_checks(p,::Type{R}=Float64;corners=false) where R
    interior = ((0.0011,0.0027), (0.0013,0.9984), (0.9972,0.9981),
                (0.9973,0.0019), (0.2491,0.8827), (0.6129,0.5431), (0.8117,0.2497))
    ulo,uhi = extrema(p.ru.x)
    vlo,vhi = extrema(p.rv.x)
    uedge = (ulo/16,1-(1-uhi)/16)
    vedge = (vlo/16,1-(1-vhi)/16)
    coarse_roots = _surrogate_roots(16)
    fine_roots = _surrogate_roots(20)
    function sample(uv)
        u,v = R.(uv)
        tangents = _surrogate_fit_tangents(p,u,v)
        R === Float64 || any(t -> any(x -> x isa R,t),tangents) || return nothing
        tu,tv = map(SVector{3,R},tangents)
        normal = _cross3(tu,tv)
        a,b = _norm3(tu),_norm3(tv)
        scale = (a*a,a*b,b*b)
        hessian = try
            _surrogate_fit_hessian(p,u,v,R)
        catch err
            _surrogate_chart_error(err) || rethrow()
            nothing
        end
        if hessian === nothing
            R === Float64 || return nothing
            coarse = _surrogate_numerical_hessian(p,uv,(tu,tv),coarse_roots)
            hessian = _surrogate_numerical_hessian(p,uv,(tu,tv),fine_roots)
            return (;uv,normal,scale,hessian,increment=hessian.-coarse)
        end
        z = zero(SVector{3,R})
        return (;uv,normal,scale,hessian,increment=(z,z,z))
    end
    points = (interior...,
              ((u,v) for u in uedge for v in (0.25,0.5,0.75))...,
              ((u,v) for v in vedge for u in (0.25,0.5,0.75))...)
    corners && (points = (points...,(0.0,0.0),(0.0,1.0),(1.0,0.0),(1.0,1.0)))
    checks = [sample(uv) for uv in points]
    return any(isnothing,checks) ? nothing : checks
end

function _surrogate_curvature_resolved(g,checks,geom_tol)
    original = view(checks,1:7)
    global_scale = ntuple(k -> max(1e-3g.diameter,maximum(c -> _norm3(c.hessian[k]),original)),3)
    tolerance = max(96eps(Float64),256geom_tol)
    for (i,check) in enumerate(checks)
        d = _curved_surrogate_derivatives(g,check.uv)
        fitted_hessian = (d.yuu,d.yuv,d.yvv)
        n = check.normal
        nscale = _norm3(n)
        nscale > 0 || return false
        if i <= length(original)
            fitted_normal = _cross3(d.yu,d.yv)
            fitted_scale = _norm3(fitted_normal)
            fitted_scale > 0 || return false
            for (value,ref,scale) in zip(fitted_hessian,check.hessian,global_scale)
                abs(_dot3(fitted_normal,value .- ref)) <= tolerance*scale*fitted_scale || return false
            end
        end
        # At edges a small tangent can magnify the change in physical
        # curvature even when the second-derivative error is small.
        for (value,ref,increment,scale) in zip(fitted_hessian,check.hessian,check.increment,check.scale)
            error = abs(_dot3(n,value .- ref)) + abs(_dot3(n,increment))
            g.diameter*error <= 2tolerance*scale*nscale || return false
        end
    end
    return true
end

function _fit_surrogate_from_hessian(p, geom_tol, max_degree)
    o = _CurvedCoeff(p.lmap(0.0,0.0))
    corners = (o, _CurvedCoeff(p.lmap(1.0,0.0)), _CurvedCoeff(p.lmap(0.0,1.0)), _CurvedCoeff(p.lmap(1.0,1.0)))
    diam = maximum(_norm3(a-b) for a in corners, b in corners)
    isfinite(diam) && diam > 0 || return nothing
    positions = _surrogate_validation(p,Float64)
    node_tangents = _surrogate_node_tangents(p)
    curvature = nothing
    sample_atol = 2eps(Float64)*_norm3(p.anchor)
    n = min(8,max_degree)
    while true
        for mixed_for_v in (false,true)
            mixed_for_v && p.kind !== :edge && break
            C = _surrogate_hessian_coefficients(p,n,o; mixed_for_v)
            C === nothing && break
            m = min(max_degree+1,size(C,1))
            # The derivative transforms already removed their sample noise.
            # Exact affine and polynomial charts retain their active modes.
            u = findlast(i -> any(!iszero,view(C,i,1:m)),1:m)
            v = findlast(j -> any(!iszero,view(C,1:m,j)),1:m)
            g = _CurvedSurrogate(p,diam,C[1:something(u,1),1:something(v,1)])
            if _surrogate_resolved(g,positions,geom_tol;sample_atol) &&
                    _surrogate_nodes_resolved(g,p,node_tangents,geom_tol;sample_atol)
                curvature === nothing && (curvature = _surrogate_curvature_checks(p))
                _surrogate_curvature_resolved(g,curvature,geom_tol) || continue
                # Confirm the alternative with the ordinary reconstruction
                # on a finer grid, including the modes the fit omitted.
                if !mixed_for_v && !_surrogate_needs_finer_grid(g,n,max_degree)
                    return g
                end
                refined = _surrogate_hessian_coefficients(p,n+8,o)
                _surrogate_finer_grid_agrees(g,refined,geom_tol,sample_atol) && return g
            end
        end
        n == max_degree && return nothing
        n = min(n+8,max_degree)
    end
end

function _fit_surrogate_hessian_or_tangents(p, geom_tol, max_degree)
    g = try
        _fit_surrogate_from_hessian(p, geom_tol, max_degree)
    catch err
        _surrogate_chart_error(err) || rethrow()
        nothing
    end
    g !== nothing && return g
    return try
        _fit_surrogate_from_tangents(p,geom_tol,max_degree)
    catch err
        _surrogate_chart_error(err) || rethrow()
        nothing
    end
end

# Reserve expensive sampling for candidates with spectral room at the
# requested degree. Estimate the omitted derivative mass on an independent
# grid. The exact chart remains available when the fit budget is exhausted.
function _surrogate_degree_limited(p, geom_tol, max_degree)
    C = try
        origin = _CurvedCoeff(p.lmap(0.0,0.0))
        _surrogate_hessian_coefficients(p,max_degree+8,origin)
    catch err
        _surrogate_chart_error(err) || rethrow()
        nothing
    end
    C === nothing && return false
    tangent_tol = max(16geom_tol,32eps(Float64))
    omitted_u = omitted_v = 0.0
    for j in axes(C,2), i in axes(C,1)
        max(i,j) <= max_degree+1 && continue
        magnitude = _norm3(C[i,j])
        omitted_u += 2(i-1)^2*magnitude
        omitted_v += 2(j-1)^2*magnitude
    end
    return omitted_u > tangent_tol/2*sum(_norm3,_surrogate_cheb_derivative(C)) ||
           omitted_v > tangent_tol/2*sum(_norm3,_surrogate_v_derivative(C))
end
