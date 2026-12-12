# Standalone geometry in the anchor frame of a CurvedPanel. The density rule
# plays no part in the fit.
const _CurvedCoeff = SVector{3, Float64}

struct _CurvedSurrogate
    anchor::NTuple{3, Float64}
    diameter::Float64
    flip::Bool
    coeffs::Matrix{_CurvedCoeff}
    cu::Matrix{_CurvedCoeff}
    cv::Matrix{_CurvedCoeff}
    cuu::Matrix{_CurvedCoeff}
    cuv::Matrix{_CurvedCoeff}
    cvv::Matrix{_CurvedCoeff}
end

function _surrogate_cheb_derivative(C)
    m, n = size(C)
    D = zeros(eltype(C), max(m - 1, 1), n)
    for j in 1:n
        for k in m-1:-1:1
            D[k, j] = 4k * C[k + 1, j]
            k + 2 < m && (D[k, j] += D[k + 2, j])
        end
        D[1, j] *= 0.5
    end
    return D
end

_surrogate_v_derivative(C) = permutedims(_surrogate_cheb_derivative(permutedims(C)))

function _CurvedSurrogate(p, diam, C)
    cu, cv = _surrogate_cheb_derivative(C), _surrogate_v_derivative(C)
    return _CurvedSurrogate(p.anchor, diam, p.flip, C, cu, cv,
                           _surrogate_cheb_derivative(cu), _surrogate_v_derivative(cu),
                           _surrogate_v_derivative(cv))
end

# Clenshaw in u first, then in v. These routines also accept other
# coefficient element types used while preparing quadrature stencils.
@inline function _surrogate_cheb_column(C, x, j)
    a = b = zero(eltype(C))
    @inbounds for i in size(C, 1):-1:2
        a, b = muladd(2x, a, C[i, j] - b), a
    end
    @inbounds return muladd(x, a, C[1, j] - b)
end

@inline function _surrogate_cheb_value(C, x, y)
    a = b = zero(eltype(C))
    @inbounds for j in size(C, 2):-1:2
        a, b = muladd(2y, a, _surrogate_cheb_column(C, x, j) - b), a
    end
    return muladd(y, a, _surrogate_cheb_column(C, x, 1) - b)
end

@inline _surrogate_coordinate(u) = muladd(2.0, u, -1.0)

@inline function _curved_surrogate_value(g::_CurvedSurrogate, uv)
    x, y = _surrogate_coordinate.(uv)
    return Tuple(_surrogate_cheb_value(g.coeffs, x, y))
end

@inline function _curved_surrogate_tangents(g::_CurvedSurrogate, uv)
    x, y = _surrogate_coordinate.(uv)
    return Tuple(_surrogate_cheb_value(g.cu, x, y)), Tuple(_surrogate_cheb_value(g.cv, x, y))
end

function _curved_surrogate_derivatives(g::_CurvedSurrogate, uv)
    x, y = _surrogate_coordinate.(uv)
    return (; y = Tuple(_surrogate_cheb_value(g.coeffs, x, y)),
            yu = Tuple(_surrogate_cheb_value(g.cu, x, y)),
            yv = Tuple(_surrogate_cheb_value(g.cv, x, y)),
            yuu = Tuple(_surrogate_cheb_value(g.cuu, x, y)),
            yuv = Tuple(_surrogate_cheb_value(g.cuv, x, y)),
            yvv = Tuple(_surrogate_cheb_value(g.cvv, x, y)))
end

"""
    _curved_leaf_geometry!(positions, jacobians, normals, g, points)

Evaluate a batch of parameter pairs into caller-owned buffers in matching
order. Positions are relative to `g.anchor`; normals follow the panel's
orientation. A point with zero Jacobian has no unit normal.
"""
function _curved_leaf_geometry!(positions, jacobians, normals, g::_CurvedSurrogate, points)
    s = g.flip ? -1.0 : 1.0
    for i in eachindex(positions, jacobians, normals, points)
        @inbounds uv = points[i]
        yu, yv = _curved_surrogate_tangents(g, uv)
        cross = _cross3(yu, yv)
        jac = _norm3(cross)
        @inbounds begin
            positions[i] = _curved_surrogate_value(g, uv)
            jacobians[i] = jac
            normals[i] = (s / jac) .* cross
        end
    end
    return nothing
end

# Sample in higher precision when the chart supports it. Differentiating
# degree-k interpolation data amplifies sample roundoff by up to O(k²).
function _surrogate_sample_type(p)
    probe = try
        p.lmap(BigFloat(0.375), BigFloat(0.625))
    catch err
        err isa MethodError || rethrow()
        return Float64
    end
    return any(x -> x isa BigFloat, probe) ? BigFloat : Float64
end

function _surrogate_samples(p, ::Type{R}, n, previous) where R
    z = [sinpi(R(i) / (2n))^2 for i in 0:n]
    F = Matrix{SVector{3, R}}(undef, n + 1, n + 1)
    old = size(previous, 1) - 1
    for j in 0:n, i in 0:n
        # Doubling reuses the coarser Lobatto grid. At a non-power-of-two
        # cap, reuse only abscissae actually shared by the grids.
        oi, ri = divrem(old * i, n)
        oj, rj = divrem(old * j, n)
        F[i + 1, j + 1] = old > 0 && iszero(ri) && iszero(rj) ?
            previous[oi + 1, oj + 1] : SVector{3, R}(p.lmap(z[i + 1], z[j + 1]))
    end
    return F
end

function _surrogate_coefficients(F::Matrix{SVector{3, R}}) where R
    n = size(F, 1) - 1
    # DCT-I including the half weights at both ends. The sample order is
    # from -1 to 1 in Chebyshev coordinates.
    D = [(isodd(k) ? -1 : 1) * cospi(R(k*i)/n) *
         (i == 0 || i == n ? R(0.5) : one(R)) * (k == 0 || k == n ? inv(R(n)) : R(2)/n)
         for k in 0:n, i in 0:n]
    work = similar(F)
    C = Matrix{_CurvedCoeff}(undef, n + 1, n + 1)
    for j in 1:n+1, i in 1:n+1
        work[i, j] = sum(k -> D[i, k] * F[k, j], 1:n+1)
    end
    for j in 1:n+1, i in 1:n+1
        C[i, j] = sum(k -> D[j, k] * work[i, k], 1:n+1)
    end
    return C
end

function _surrogate_degree(mass, n, tol)
    tail = 0.0
    for k in n:-1:1
        tail += mass[k + 1]
        tail > tol && return k
    end
    return 0
end

function _surrogate_validation(p, ::Type{R}) where R
    coordinates = (0.00073, 0.0863, 0.2917, 0.5013, 0.7131, 0.9329, 0.99917)
    return [(uv, SVector{3, R}(p.lmap(R(u), R(v))), _tangents(p, u, v))
            for u in coordinates for v in coordinates for uv in ((u, v),)]
end

function _surrogate_resolved(g, validation, geom_tol)
    tangent_tol = max(16geom_tol, 32eps(Float64))
    for (uv, value, tangents) in validation
        _norm3(_curved_surrogate_value(g, uv) .- value) <= geom_tol * g.diameter || return false
        for (t, exact) in zip(_curved_surrogate_tangents(g, uv), tangents)
            _norm3(t .- exact) <= tangent_tol * _norm3(exact) || return false
        end
    end
    return true
end

"""
    _fit_curved_surrogate(panel; geom_tol=1e-15, max_degree=48)

Fit the local chart on nested Chebyshev–Lobatto grids, selecting the two
degrees separately from the coefficient tails. Test position and tangents
at fresh abscissae. Return `nothing` for a chart unresolved at the cap.
The tail and sample checks are empirical for general callable charts.
"""
function _fit_curved_surrogate(p::CurvedPanel; geom_tol::Real = 1e-15, max_degree::Int = 48)
    isfinite(geom_tol) && geom_tol > 0 || throw(ArgumentError("geom_tol must be finite and positive"))
    max_degree >= 2 || throw(ArgumentError("max_degree must be at least 2"))
    R = _surrogate_sample_type(p)
    return _fit_curved_surrogate(p, R, Float64(geom_tol), max_degree)
end

function _fit_curved_surrogate(p, ::Type{R}, geom_tol, max_degree) where R
    n = min(4, max_degree)
    F = Matrix{SVector{3, R}}(undef, 0, 0)
    validation = _surrogate_validation(p, R)
    while true
        F = _surrogate_samples(p, R, n, F)
        all(v -> all(isfinite, v), F) || return nothing
        corners = (F[1, 1], F[end, 1], F[end, end], F[1, end])
        diam = Float64(maximum(_norm3(a - b) for a in corners, b in corners))
        isfinite(diam) && diam > 0 || return nothing
        C = _surrogate_coefficients(F)
        mass = map(_norm3, C)
        umass, vmass = vec(sum(mass; dims = 2)), vec(sum(mass; dims = 1))
        tol = geom_tol * diam / 4
        u, v = _surrogate_degree(umass, n, tol), _surrogate_degree(vmass, n, tol)
        if u < n && v < n
            # Keep small derivative-bearing coefficients if the shortest
            # position-resolved truncation fails the tangent check.
            for (du, dv) in ((0, 0), (2, 0), (0, 2), (2, 2), (4, 0), (0, 4), (4, 2), (2, 4), (4, 4))
                gu, gv = min(u + du, n - 1), min(v + dv, n - 1)
                g = _CurvedSurrogate(p, diam, C[1:gu+1, 1:gv+1])
                _surrogate_resolved(g, validation, geom_tol) && return g
            end
        end
        n == max_degree && return nothing
        n = min(2n, max_degree)
    end
end

# A series evaluated along c + tΔ has a constant part, a term linear in t,
# and t² times a remainder. Propagate all three through Clenshaw at t = 1
# without forming the rounded coordinate c + Δ or subtracting positions.
struct _SurrogateJet
    base::_CurvedCoeff
    linear::_CurvedCoeff
    remainder::_CurvedCoeff
end

@inline function _surrogate_jet_step(a, b, f, x, h)
    return _SurrogateJet(muladd(x, a.base, f.base - b.base),
                        muladd(x, a.linear, muladd(h, a.base, f.linear - b.linear)),
                        muladd(x + h, a.remainder, muladd(h, a.linear, f.remainder - b.remainder)))
end

@inline function _surrogate_jet_column(C, x, h, j)
    z = zero(_CurvedCoeff)
    a = b = _SurrogateJet(z, z, z)
    @inbounds for i in size(C, 1):-1:2
        a, b = _surrogate_jet_step(a, b, _SurrogateJet(C[i, j], z, z), 2x, 2h), a
    end
    @inbounds return _surrogate_jet_step(a, b, _SurrogateJet(C[1, j], z, z), x, h)
end

@inline function _surrogate_jet(g, c, Δ)
    x, y = _surrogate_coordinate.(c)
    h, k = 2 .* Δ
    z = zero(_CurvedCoeff)
    a = b = _SurrogateJet(z, z, z)
    for j in size(g.coeffs, 2):-1:2
        f = _surrogate_jet_column(g.coeffs, x, h, j)
        a, b = _surrogate_jet_step(a, b, f, 2y, 2k), a
    end
    return _surrogate_jet_step(a, b, _surrogate_jet_column(g.coeffs, x, h, 1), y, k)
end

function _curved_surrogate_step(g::_CurvedSurrogate, c, Δ)
    j = _surrogate_jet(g, c, Δ)
    return Tuple(j.linear + j.remainder), Tuple(j.remainder)
end

# Use Val(true) only when n is certified normal to the exact source chart at c.
function _curved_surrogate_target_step(g::_CurvedSurrogate, c, Δ, w, n, ::Val{T} = Val(false)) where T
    j = _surrogate_jet(g, c, Δ)
    d = w .- Tuple(j.linear + j.remainder)
    nd = _dot3(n, w) - (T ? 0.0 : _dot3(n, j.linear)) - _dot3(n, j.remainder)
    return d, nd
end

include("curved_surrogate_self.jl")
