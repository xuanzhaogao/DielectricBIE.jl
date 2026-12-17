# The complex distance uses a bilinear square. LinearAlgebra.dot would
# conjugate its first argument and eliminate the complex roots.
@inline _curved_admission_square(x) = x[1]^2+x[2]^2+x[3]^2
@inline _curved_admission_product(x,y) = x[1]*y[1]+x[2]*y[2]+x[3]*y[3]

function _curved_admission_slice(C, fixed, direction)
    if direction == 2
        return [_surrogate_cheb_column(C,fixed,j) for j in axes(C,2)]
    end
    values = Vector{_CurvedCoeff}(undef,size(C,1))
    @inbounds for i in eachindex(values)
        a = b = zero(_CurvedCoeff)
        for j in size(C,2):-1:2
            a,b = muladd(2fixed,a,C[i,j]-b),a
        end
        values[i] = muladd(fixed,a,C[i,1]-b)
    end
    return values
end

function _curved_admission_slice_value_derivative(coeffs, z)
    a = b = da = db = zero(SVector{3,ComplexF64})
    @inbounds for j in length(coeffs):-1:2
        da,db = 2a+2z*da-db,da
        a,b = coeffs[j]+2z*a-b,a
    end
    return coeffs[1]+z*a-b,a+z*da-db
end

"""
    _curved_admission_slice_root(g, bounds, direction, fixed, x)

Find a complex distance root on a real transverse slice. `fixed` is in
the panel's parameter coordinates and the returned root is normalized to
the selected box interval. The affine seed targets the upper half plane.
The returned root is a diagnostic, since Newton alone cannot exclude
another root or a smaller Bernstein radius on a different slice.
"""
function _curved_admission_slice_root(g, bounds, direction, fixed, x)
    a,b = direction == 1 ? bounds[1:2] : bounds[3:4]
    mid,scale = a+b-1,b-a
    coeffs = _curved_admission_slice(g.coeffs,_surrogate_coordinate(fixed),direction)
    value,derivative = _curved_admission_slice_value_derivative(coeffs,mid)
    tangent = real.(derivative)*scale
    step = x-real.(value)
    tangent2 = sum(abs2,tangent)
    tangent2 > 0 || return nothing
    projection = dot(step,tangent)/tangent2
    z = complex(projection,norm(step-projection*tangent)/sqrt(tangent2))
    for _ in 1:12
        value,derivative = _curved_admission_slice_value_derivative(coeffs,mid+scale*z)
        d = value-x
        f = _curved_admission_square(d)
        scale2 = sum(abs2,d)
        isfinite(scale2) && abs(f) <= 64eps(Float64)*scale2 && return complex(real(z),abs(imag(z)))
        df = 2scale*_curved_admission_product(d,derivative)
        df == 0 && return nothing
        z -= f/df
        isfinite(z) || return nothing
    end
    return nothing
end

struct _CurvedAdmissionDirection
    axis::_CurvedCoeff
    transverse::_CurvedCoeff
    inv_transverse2::Float64
    inv_minor::Float64
    inverse_difference::Float64
    margin2::Float64
end

struct _CurvedAdmissionEllipse
    center::_CurvedCoeff
    directions::NTuple{2,_CurvedAdmissionDirection}
end

const _CURVED_ADMISSION_DISABLED = let
    origin = zero(_CurvedCoeff)
    direction = _CurvedAdmissionDirection(origin,origin,0.0,0.0,0.0,Inf)
    _CurvedAdmissionEllipse(origin,(direction,direction))
end

_curved_admission_aspect_margin(g::_CurvedSurrogate) = _curved_admission_aspect_margin(g.coeffs)

function _curved_admission_aspect_margin(coeffs::AbstractMatrix)
    u,v = coeffs[2,1],coeffs[1,2]
    a,b,d = dot(u,u),dot(u,v),dot(v,v)
    largest = (a+d+hypot(a-d,2b))/2
    area = norm(cross(u,v))
    # Bound the amplification from normalizing a double-layer row by its
    # short projected width. The shorter real scale can also enter the
    # distance factor. The complex remainder is checked separately.
    return 2log(max(1.0,largest/area))
end

@inline function _curved_admission_transform(x, axis, inv_minor, inverse_difference)
    return inv_minor*x+(inverse_difference*dot(x,axis))*axis
end

@inline function _curved_admission_weights(theta, degree)
    radial = degree*theta
    return (cosh(radial),sqrt(cosh(2radial)))
end

function _curved_admission_direction(C, theta, direction, weights=nothing)
    zero3 = zero(_CurvedCoeff)
    u = size(C,1) > 1 ? C[2,1] : zero3
    v = size(C,2) > 1 ? C[1,2] : zero3
    tangent,transverse = direction == 1 ? (u,v) : (v,u)
    len = norm(tangent)
    len > 0 && isfinite(theta) || return _CurvedAdmissionDirection(zero3,zero3,0.0,0.0,0.0,Inf)
    axis = tangent/len
    major,minor = cosh(theta),sinh(theta)
    inverse = inv(len*minor)
    difference = inv(len*major)-inverse
    b = _curved_admission_transform(transverse,axis,inverse,difference)
    transverse2 = sum(abs2,b)

    # The affine roots have real part equal to the axial projection and
    # imaginary part equal to the perpendicular distance, divided by len.
    # The rest of the chart perturbs their ellipse norm. For perpendicular
    # complex vectors r+is, the principal square root of (r+is)·(r+is)
    # differs from norm(r) by at most norm(s). This follows by bounding its
    # real part between zero and norm(r) and expanding the squared modulus.
    # On the ellipse |T_k| ≤ cosh(kθ), and |Re T_k|+|Im T_k| ≤ √cosh(2kθ).
    margin = _curved_admission_remainder(C,theta,direction,axis,weights)
    return _CurvedAdmissionDirection(axis,b,transverse2 > 0 ? inv(transverse2) : 0.0,
                                    inverse,difference,(1+inverse*margin)^2)
end

function _curved_admission_remainder(C,theta,direction,axis,weights)
    margin = 0.0
    @inbounds for j in axes(C,2), i in axes(C,1)
        i+j <= 3 && continue
        k = direction == 1 ? i-1 : j-1
        c = C[i,j]
        along = dot(c,axis)
        across = norm(c-along*axis)
        real_weight,complex_weight = _curved_admission_weights(theta,k)
        margin += abs(along)*real_weight+across*complex_weight
    end
    return margin
end

function _curved_admission_remainder(C,theta,direction,axis,weights::Vector{NTuple{2,Float64}})
    @inbounds for k in 0:size(C,direction)-1
        weights[k+1] = _curved_admission_weights(theta,k)
    end
    margin = 0.0
    tail = 0.0
    # Keep the directional bound for low degrees. On a restricted box
    # the higher degrees are small. Bound their full complex contribution
    # by sqrt(2) * weight * the coefficient's Cartesian 1-norm:
    # real_weight <= complex_weight and |along| + |across| <= sqrt(2)|c|.
    # This retains all modes in the certificate without a projection and
    # square root for each higher-degree coefficient.
    @inbounds for j in axes(C,2)
        last_low = min(size(C,1),8-j)
        for i in max(1,4-j):last_low
            k = direction == 1 ? i : j
            c = C[i,j]
            along = dot(c,axis)
            across = norm(c-along*axis)
            w1,w2 = weights[k]
            margin += abs(along)*w1+across*w2
        end
        @simd for i in max(1,last_low+1):size(C,1)
            k = direction == 1 ? i : j
            c = C[i,j]
            tail += (abs(c[1])+abs(c[2])+abs(c[3]))*weights[k][2]
        end
    end
    # The contributions are nonnegative. Allow for summing this many
    # coefficients, the normalized axis and the stored ellipse weights.
    return (margin+sqrt(2.0)*tail)*(1+8length(C)*eps(Float64))
end

"""
    _curved_admission_ellipse(coefficients, theta)

Prepare an exclusion test for complex roots inside either coordinate's
Bernstein ellipse, with the transverse coordinate real. The coefficients
are for the queried box mapped to the reference square. The ellipse radii
are obtained by exponentiating `theta` in either direction. The certificate
concerns the polynomial geometry. The quadrature error prefactor and chart
measure need separate checks.
"""
_curved_admission_ellipse(coeffs, theta::Real) = _curved_admission_ellipse(coeffs,(theta,theta))

_curved_admission_ellipse(coeffs,theta::Real,weights) = _curved_admission_ellipse(coeffs,(theta,theta),weights)

function _curved_admission_ellipse(coeffs, theta::NTuple{2,Real}, weights=nothing)
    directions = (_curved_admission_direction(coeffs,theta[1],1,weights),
                  _curved_admission_direction(coeffs,theta[2],2,weights))
    return _CurvedAdmissionEllipse(coeffs[1],directions)
end

const _CURVED_ADMISSION_ANGLE_FALLBACKS = Threads.Atomic{Int}(0)

_curved_admission_angle_fallbacks() = _CURVED_ADMISSION_ANGLE_FALLBACKS[]

@inline _curved_admission_density(theta,ratio) = 2asinh(ratio*sinh(theta/2))

function _curved_admission_gl_theta(logtol, p, q, width)
    slope = 2q-p+1
    hi = logtol/slope
    width == 1 && return hi
    # A box ellipse contributes less growth to the panel cardinals. An
    # interval of this width abutting a panel endpoint gives the factor.
    ratio = sqrt(width)
    theta = logtol/(2q)
    for _ in 1:4
        sh,ch = sinh(theta/2),cosh(theta/2)
        z = ratio*sh
        residual = logtol-2q*theta+2(p-1)*asinh(z)
        derivative = 2q-(p-1)*ratio*ch/hypot(1,z)
        theta = clamp(theta+residual/derivative,0.0,hi)
    end
    density = _curved_admission_density(theta,ratio)
    residual = logtol-2q*theta+(p-1)*density
    roundoff = 64eps(max(abs(logtol),abs(2q*theta)))
    # For ratio ≤ 1 the derivative of the density term is ≤ 1.
    # Advance by the residual over a lower bound on the total slope,
    # then verify the exponent at the actual radius with roundoff room.
    theta += (max(0.0,residual)+roundoff)/slope
    # The full-width bracket also bounds every smaller width. Its
    # upward-rounded value is safe if the residual step overshoots.
    upper = nextfloat(hi)
    theta >= upper && return upper
    exponent = 2q*theta-(p-1)*_curved_admission_density(theta,ratio)
    if isfinite(exponent) && exponent-logtol >= roundoff/2
        return theta
    end
    Threads.atomic_add!(_CURVED_ADMISSION_ANGLE_FALLBACKS,1)
    lo = 0.0
    for _ in 1:32
        theta = (lo+hi)/2
        density = _curved_admission_density(theta,ratio)
        if 2q*theta-(p-1)*density >= logtol
            hi = theta
        else
            lo = theta
        end
    end
    return hi
end

@inline function _curved_admission_outside(d::_CurvedAdmissionDirection, x)
    isfinite(d.margin2) || return false
    y = _curved_admission_transform(x,d.axis,d.inv_minor,d.inverse_difference)
    v = clamp(dot(y,d.transverse)*d.inv_transverse2,-1.0,1.0)
    return sum(abs2,y-v*d.transverse) > d.margin2
end

@inline function _curved_admission_outside(ellipse::_CurvedAdmissionEllipse, x)
    r = x-ellipse.center
    return _curved_admission_outside(ellipse.directions[1],r) &&
           _curved_admission_outside(ellipse.directions[2],r)
end

@inline function _curved_admission_legacy_remainder(ellipse::_CurvedAdmissionEllipse)
    # The flat distance cutoff allows 20% padding. Use the shortcut
    # only if the complex chart remainder fits inside that allowance.
    return all(d -> d.margin2 <= 1.2^2,ellipse.directions)
end

function _curved_admission_box_ellipse(workspace, g, box, theta)
    C = _curved_gl_box_coefficients!(workspace, g, box.bounds)
    return _curved_admission_ellipse(C, theta)
end

function _curved_admission_child!(boxes, workspace, g, box, index, theta)
    return get!(boxes,index) do
        _curved_admission_box_ellipse(workspace, g, box, theta)
    end
end
