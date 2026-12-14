# A straight-line chart can prove planarity without a distance or fit
# threshold. Track its polynomial expressions over exact rational
# coefficients. Known nonlinear functions can be independent variables:
# any linear relation that still holds is also true of the real chart.

const _CurvedChartMonomial = Tuple{Vararg{Int}}
const _CurvedChartTerms = Dict{_CurvedChartMonomial,Rational{BigInt}}
const _CurvedChartConstant = Union{Integer,Rational,Float32,Float64}

struct _CurvedChartPolynomial <: Real
    terms::_CurvedChartTerms
    variables::Union{Nothing,Base.RefValue{Int}}
end

_curved_planar_unsupported() = throw(ArgumentError("chart operation is outside the planarity certificate"))

function _curved_chart_variable!(variables)
    variables === nothing && _curved_planar_unsupported()
    variables[] += 1
    variables[] <= 32 || _curved_planar_unsupported()
    return _CurvedChartPolynomial(_CurvedChartTerms((variables[],)=>1),variables)
end

function _curved_chart_constant(x::_CurvedChartConstant,variables)
    terms = _CurvedChartTerms()
    iszero(x) || (terms[()] = Rational{BigInt}(x))
    return _CurvedChartPolynomial(terms,variables)
end

function _curved_chart_coefficient!(terms,key,value)
    total = get(terms,key,0)+value
    if iszero(total)
        delete!(terms,key)
    else
        terms[key] = total
        length(terms) <= 64 || _curved_planar_unsupported()
    end
    return nothing
end

_CurvedChartPolynomial(x::_CurvedChartConstant) = _curved_chart_constant(x,nothing)
Base.convert(::Type{_CurvedChartPolynomial},x::_CurvedChartConstant) = _CurvedChartPolynomial(x)
Base.zero(::Type{_CurvedChartPolynomial}) = _CurvedChartPolynomial(0)
Base.one(::Type{_CurvedChartPolynomial}) = _CurvedChartPolynomial(1)
Base.zero(x::_CurvedChartPolynomial) = _curved_chart_constant(0,x.variables)
Base.one(x::_CurvedChartPolynomial) = _curved_chart_constant(1,x.variables)

function _curved_chart_variables(x,y)
    x.variables === nothing && return y.variables
    y.variables === nothing || x.variables === y.variables || _curved_planar_unsupported()
    return x.variables
end

function Base.:+(x::_CurvedChartPolynomial,y::_CurvedChartPolynomial)
    terms = copy(x.terms)
    for (k,v) in y.terms
        _curved_chart_coefficient!(terms,k,v)
    end
    return _CurvedChartPolynomial(terms,_curved_chart_variables(x,y))
end

Base.:-(x::_CurvedChartPolynomial) =
    _CurvedChartPolynomial(_CurvedChartTerms(k => -v for (k,v) in x.terms),x.variables)
Base.:-(x::_CurvedChartPolynomial,y::_CurvedChartPolynomial) = x+(-y)

function Base.:*(x::_CurvedChartPolynomial,y::_CurvedChartPolynomial)
    terms = _CurvedChartTerms()
    for (a,v) in x.terms, (b,w) in y.terms
        length(a)+length(b) <= 8 || _curved_planar_unsupported()
        key = Tuple(sort!([a...; b...]))
        _curved_chart_coefficient!(terms,key,v*w)
    end
    return _CurvedChartPolynomial(terms,_curved_chart_variables(x,y))
end

for op in (:+,:-,:*)
    @eval begin
        Base.$op(x::_CurvedChartPolynomial,y::_CurvedChartConstant) = $op(x,_curved_chart_constant(y,x.variables))
        Base.$op(x::_CurvedChartConstant,y::_CurvedChartPolynomial) = $op(_curved_chart_constant(x,y.variables),y)
    end
end

Base.:/(x::_CurvedChartPolynomial,y::_CurvedChartConstant) = x*inv(Rational{BigInt}(y))

function Base.:/(x::_CurvedChartPolynomial,y::_CurvedChartPolynomial)
    if all(isempty,keys(y.terms))
        denominator = _curved_chart_constant_value(y)
        iszero(denominator) && _curved_planar_unsupported()
        return x/denominator
    end
    # Widen a nonlinear reciprocal to a new scalar. A plane relation
    # that holds for every value of the scalar also holds on the chart.
    return x*_curved_chart_variable!(_curved_chart_variables(x,y))
end

Base.:/(x::_CurvedChartConstant,y::_CurvedChartPolynomial) = _curved_chart_constant(x,y.variables)/y

function Base.sqrt(x::_CurvedChartPolynomial)
    isempty(x.terms) && return zero(x)
    return _curved_chart_variable!(x.variables)
end

function Base.:^(x::_CurvedChartPolynomial,n::Integer)
    0 <= n <= 8 || _curved_planar_unsupported()
    return Base.power_by_squaring(x,n)
end

# Comparisons involving the parameters could select different branches
# on the chart. Only literal constants can be compared during a proof.
function _curved_chart_constant_value(x::_CurvedChartPolynomial)
    all(isempty,keys(x.terms)) || _curved_planar_unsupported()
    return get(x.terms,(),0)
end

Base.iszero(x::_CurvedChartPolynomial) = iszero(_curved_chart_constant_value(x))
Base.:(==)(x::_CurvedChartPolynomial,y::_CurvedChartPolynomial) =
    _curved_chart_constant_value(x) == _curved_chart_constant_value(y)
Base.:(==)(x::_CurvedChartPolynomial,y::Real) = _curved_chart_constant_value(x) == y
Base.:(==)(x::Real,y::_CurvedChartPolynomial) = x == _curved_chart_constant_value(y)

for (op,zero_value) in ((:sin,0),(:cos,1),(:exp,1),(:expm1,0))
    @eval function Base.$op(x::_CurvedChartPolynomial)
        isempty(x.terms) && return _curved_chart_constant($zero_value,x.variables)
        return _curved_chart_variable!(x.variables)
    end
end

function _curved_gl_chart_is_planar(chart::F,fit=nothing) where F
    variables = Ref(0)
    try
        param = ntuple(_ -> _curved_chart_variable!(variables),2)
        lifted_method = which(chart,(BigFloat,BigFloat))
        which(chart,typeof.(param)) === lifted_method || return false
        xyz = map(chart(param...)) do x
            x isa _CurvedChartPolynomial ? x : _curved_chart_constant(x,variables)
        end
        coefficients = [SVector(map(x -> get(x.terms,k,0//1),xyz))
                        for k in union(map(x -> keys(x.terms),xyz)...) if !isempty(k)]
        first = findfirst(v -> !iszero(v),coefficients)
        first === nothing && return false
        normal = map(v -> cross(coefficients[first],v),coefficients)
        i = findfirst(v -> !iszero(v),normal)
        i === nothing && return false
        all(v -> iszero(dot(normal[i],v)),coefficients) || return false
        fit === nothing && return true
        # A generic chart can still branch on its numeric argument type.
        # Reject a symbolic plane if the fitted physical chart contradicts it.
        n = normalize(_CurvedCoeff(normal[i]))
        residual = sum(c -> abs(dot(n,c)),view(vec(fit.coeffs),2:length(fit.coeffs));init=0.0)
        return residual <= 64eps(Float64)*fit.diameter
    catch err
        _surrogate_chart_error(err) || rethrow()
        return false
    end
end
