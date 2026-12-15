# The lifted graded map uses the same segment rule as the Float64 chart.
# These elementary operations keep its two-word arithmetic stack allocated.
# A chart that needs additional operations can still use its BigFloat path.
Base.:(==)(x::_DD,y::_DD) = x.hi == y.hi && x.lo == y.lo
Base.iszero(x::_DD) = iszero(x.hi) && iszero(x.lo)
Base.isfinite(x::_DD) = isfinite(x.hi) && isfinite(x.lo)

function Base.sqrt(x::_DD)
    iszero(x) && return x
    root = sqrt(x.hi)
    error = fma(-root,root,x.hi) + x.lo
    return _dd_fast(root,error/(2root))
end

function Base.hypot(x::_DD,y::_DD)
    scale = max(abs(x.hi),abs(y.hi))
    iszero(scale) && return zero(_DD)
    e = exponent(scale)
    a,b = _dd_ldexp(x,-e),_dd_ldexp(y,-e)
    return _dd_ldexp(sqrt(a*a+b*b),e)
end
Base.hypot(x::_DD,y::Union{Float64,Int}) = hypot(x,_DD(y))
Base.hypot(x::Union{Float64,Int},y::_DD) = hypot(_DD(x),y)

const _CURVED_DD_HALF_PI = _DD(1.5707963267948966,6.123233995736766e-17)

function _curved_dd_trig_coefficients(count,degree)
    return ntuple(count) do i
        exact = (-1)^(i-1)//factorial(big(2(i-1)+degree))
        hi = Float64(exact)
        _DD(hi,Float64(exact-Rational{BigInt}(hi)))
    end
end

# On the reduced interval |x| ≤ π/4, the first omitted terms in the
# degree-31 sine and degree-32 cosine are less than 5e-39.
const _CURVED_DD_SIN = _curved_dd_trig_coefficients(16,1)
const _CURVED_DD_COS = _curved_dd_trig_coefficients(17,0)

@inline function _curved_dd_horner(x,coefficients)
    term = last(coefficients)
    @inbounds for j in length(coefficients)-1:-1:1
        term = term*x + coefficients[j]
    end
    return term
end

@inline function Base.sincos(x::_DD)
    # Large arguments need a longer representation of π for reduction.
    abs(x.hi) <= 32 || throw(DomainError(x,"lifted chart angle"))
    quadrant = round(Int,x.hi/_CURVED_DD_HALF_PI.hi)
    a = x-quadrant*_CURVED_DD_HALF_PI
    a2 = a*a
    s,c = a*_curved_dd_horner(a2,_CURVED_DD_SIN),_curved_dd_horner(a2,_CURVED_DD_COS)
    q = mod(quadrant,4)
    q == 0 && return s,c
    q == 1 && return c,-s
    q == 2 && return -s,-c
    return -c,s
end

@inline Base.sin(x::_DD) = first(sincos(x))
@inline Base.cos(x::_DD) = last(sincos(x))

function Base.atan(y::_DD,x::_DD)
    # Start at the Float64 angle and apply the residual rotation.
    # The tangent of that residual differs from its angle at cubic order.
    angle = atan(y.hi,x.hi)
    scale = max(abs(x.hi),abs(y.hi))
    iszero(scale) && return _DD(angle)
    e = exponent(scale)
    a,b = _dd_ldexp(x,-e),_dd_ldexp(y,-e)
    s,c = sincos(_DD(angle))
    return _DD(angle) + (b*c-a*s)/(a*c+b*s)
end

Base.atan(x::_DD) = atan(x,one(x))
Base.atan(y::_DD,x::Union{Float64,Int}) = atan(y,_DD(x))
Base.atan(y::Union{Float64,Int},x::_DD) = atan(_DD(y),x)

const _CURVED_GCQ_DD_ANCHOR_FALLBACKS = Threads.Atomic{Int}(0)

"""Count GL and GCQ re-anchors that hand off from double-double to variable precision."""
_curved_gcq_dd_anchor_fallbacks() = _CURVED_GCQ_DD_ANCHOR_FALLBACKS[]

@noinline function _curved_near_dd_displacement(map::_CurvedGradedLocalMap,c,xh,xl)
    foot = try
        map(_DD(c[1]),_DD(c[2]))
    catch err
        _surrogate_chart_error(err) || rethrow()
        nothing
    end
    if foot isa Tuple{Vararg{Union{_DD,Float64,Int},3}} &&
            any(x -> x isa _DD,foot) && all(isfinite,foot)
        w = ntuple(Val(3)) do i
            Float64((_DD(xh[i]) - convert(_DD,foot[i])) + _DD(xl[i]))
        end
        # If cancellation has spent almost the entire high word, keep
        # the variable-precision path for the final displacement.
        scale = max(maximum(abs,xh),maximum(x -> abs(Float64(x)),foot))
        if maximum(abs,w) > 16eps(Float64)*scale
            return w
        end
    end
    Threads.atomic_add!(_CURVED_GCQ_DD_ANCHOR_FALLBACKS,1)
    return nothing
end

const _CurvedMeshLocalMap = Union{_CurvedPatchLocalMap, _CurvedGradedLocalMap}

_curved_placement_recover(P::CurvedPanel{<:_CurvedMeshLocalMap}, x, c) =
    _curved_mesh_lifted_placement(_curved_placement_recover_lifted, P, x, c)

_curved_placement_refine(P::CurvedPanel{<:_CurvedMeshLocalMap}, x, u, v) =
    _curved_mesh_lifted_placement(_curved_placement_refine_lifted, P, x, (u, v))

function _curved_mesh_lifted_placement(solve::F, P, x, c) where F
    foot = solve(P, x, c, _DD)
    if foot !== nothing
        Threads.atomic_add!(_CURVED_DD_PLACEMENTS, 1)
        return foot
    end
    Threads.atomic_add!(_CURVED_DD_PLACEMENT_FALLBACKS, 1)
    return solve(P, x, c, BigFloat)
end
