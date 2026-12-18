const CURVED_COPY_DEGREES = (24, 32, 40, 48)

# A[i, j, k] multiplies T_{i-1}(2u - 1) T_{j-1}(2v - 1) in the residual of coordinate k.
struct _ChartCopy
    A::Array{Float64, 3}
    origin::NTuple{3, Float64}
    du::NTuple{3, Float64}
    dv::NTuple{3, Float64}
    err::Float64
end

@inline _copy_affine(c::_ChartCopy, u, v) = c.origin .+ u .* c.du .+ v .* c.dv

function _chart_copy(P::CurvedPanel; n::Union{Nothing, Int} = nothing)
    n === nothing || return _fit_chart_copy(P, n)
    for degree in CURVED_COPY_DEGREES[1:end-1]
        copy = _fit_chart_copy(P, degree)
        copy.err <= 1e-14 && return copy
    end
    copy = _fit_chart_copy(P, last(CURVED_COPY_DEGREES))
    if copy.err > 1e-13
        @warn "Curved panel chart copy exceeds the relative error budget" err = copy.err maxlog = 1
    end
    return copy
end

function _fit_chart_copy(P::CurvedPanel, n::Int)
    nodes = [(1 + cospi((2a - 1) / (2n))) / 2 for a in 1:n]
    transform = Matrix{Float64}(undef, n, n)
    for a in 1:n, k in 0:n-1
        # Reduce the cosine phase in integer arithmetic to preserve the transform's symmetries.
        q = mod(k * (2a - 1), 4n)
        q = min(q, 4n - q)
        t = q <= n ? cospi(q / (2n)) : -cospi((2n - q) / (2n))
        transform[k + 1, a] = (k == 0 ? 1 / n : 2 / n) * t
    end
    # Keep the affine part in panel parameters so an edge coordinate such as
    # L*u does not acquire a roundoff-size offset when u is close to zero.
    origin = curved_lpoint(P, 0.0, 0.0)
    du = curved_lpoint(P, 1.0, 0.0) .- origin
    dv = curved_lpoint(P, 0.0, 1.0) .- origin
    A = Array{Float64, 3}(undef, n, n, 3)
    c = _ChartCopy(A, origin, du, dv, 0.0)
    samples = similar(A)
    for j in 1:n, i in 1:n
        u, v = nodes[i], nodes[j]
        y = curved_lpoint(P, u, v) .- _copy_affine(c, u, v)
        for k in 1:3
            samples[i, j, k] = y[k]
        end
    end
    tmp = Matrix{Float64}(undef, n, n)
    for k in 1:3
        mul!(tmp, transform, view(samples, :, :, k))
        mul!(view(A, :, :, k), tmp, transpose(transform))
    end

    checks, _ = _gl01(n + 1)
    err = 0.0
    for v in checks, u in checks
        err = max(err, _norm3(_copy_point(c, u, v) .- curved_lpoint(P, u, v)))
    end
    return _ChartCopy(A, origin, du, dv, err / _curved_diam(P, 0.0, 1.0, 0.0, 1.0))
end

@inline _copy_clenshaw_step(x, b, prev, a) = muladd(2x, b, a - prev)
@inline _copy_clenshaw_end(x, b, prev, a) = muladd(x, b, a - prev)

@inline function _copy_series_column(A, x, j, k, ::Val{tangents}) where {tangents}
    a = prev = ax = prevx = 0.0
    @inbounds for i in size(A, 1):-1:2
        if tangents
            ax, prevx = _copy_clenshaw_step(x, ax, prevx, 2a), ax
        end
        a, prev = _copy_clenshaw_step(x, a, prev, A[i, j, k]), a
    end
    value = @inbounds _copy_clenshaw_end(x, a, prev, A[1, j, k])
    return value, tangents ? _copy_clenshaw_end(x, ax, prevx, a) : 0.0
end

# Clenshaw in u, then v. When requested, propagate the derivatives of the two recurrences.
@inline function _copy_series(A, x, y, k, mode::Val{tangents}) where {tangents}
    b = prev = bx = prevx = by = prevy = 0.0
    for j in size(A, 2):-1:2
        a, ax = _copy_series_column(A, x, j, k, mode)
        if tangents
            bx, prevx = _copy_clenshaw_step(y, bx, prevx, ax), bx
            by, prevy = _copy_clenshaw_step(y, by, prevy, 2b), by
        end
        b, prev = _copy_clenshaw_step(y, b, prev, a), b
    end
    a, ax = _copy_series_column(A, x, 1, k, mode)
    if tangents
        return 2 * _copy_clenshaw_end(y, bx, prevx, ax), 2 * _copy_clenshaw_end(y, by, prevy, b)
    end
    return _copy_clenshaw_end(y, b, prev, a)
end

function _copy_point(c::_ChartCopy, u::Float64, v::Float64)
    x, y = 2u - 1, 2v - 1
    return _copy_affine(c, u, v) .+ ntuple(k -> _copy_series(c.A, x, y, k, Val(false)), Val(3))
end

function _copy_tangents(c::_ChartCopy, u::Float64, v::Float64)
    x, y = 2u - 1, 2v - 1
    t = ntuple(k -> _copy_series(c.A, x, y, k, Val(true)), Val(3))
    return (c.du .+ (t[1][1], t[2][1], t[3][1]), c.dv .+ (t[1][2], t[2][2], t[3][2]))
end

struct _CopyGridWS
    U::Matrix{Float64}
    V::Matrix{Float64}
    Du::Matrix{Float64}
    Dv::Matrix{Float64}
    tmp::Matrix{Float64}
    tmp_u::Matrix{Float64}
    plane::Matrix{Float64}
end

function _CopyGridWS(c::_ChartCopy, nu::Int, nv::Int)
    n, m, _ = size(c.A)
    return _CopyGridWS(zeros(nu, n), zeros(nv, m), zeros(nu, n), zeros(nv, m),
                       zeros(nu, m), zeros(nu, m), zeros(nu, nv))
end

function _copy_grid_basis!(T, D, us)
    @inbounds for i in eachindex(us)
        T[i, 1], D[i, 1] = 1.0, 0.0
    end
    size(T, 2) == 1 && return nothing
    @inbounds for i in eachindex(us)
        T[i, 2], D[i, 2] = 2us[i] - 1, 2.0
    end
    @inbounds for k in 3:size(T, 2)
        @simd for i in eachindex(us)
            x = 2T[i, 2]
            T[i, k] = muladd(x, T[i, k - 1], -T[i, k - 2])
            D[i, k] = muladd(x, D[i, k - 1], 4T[i, k - 1] - D[i, k - 2])
        end
    end
    return nothing
end

# 1D Chebyshev bases and their parameter derivatives give the tensor grid by
# contracting one direction at a time. Reuse the u contraction for Y and Yv.
function _copy_grid!(Y, Yu, Yv, c::_ChartCopy, us, vs, ws::_CopyGridWS)
    _copy_grid_basis!(ws.U, ws.Du, us)
    _copy_grid_basis!(ws.V, ws.Dv, vs)
    for k in 1:3
        A = view(c.A, :, :, k)
        mul!(ws.tmp, ws.U, A)
        mul!(ws.tmp_u, ws.Du, A)
        mul!(ws.plane, ws.tmp, transpose(ws.V))
        @inbounds for j in eachindex(vs), i in eachindex(us)
            Y[k, i, j] = (c.origin[k] + us[i] * c.du[k] + vs[j] * c.dv[k]) + ws.plane[i, j]
        end
        mul!(ws.plane, ws.tmp_u, transpose(ws.V))
        @inbounds for j in eachindex(vs), i in eachindex(us)
            Yu[k, i, j] = c.du[k] + ws.plane[i, j]
        end
        mul!(ws.plane, ws.tmp, transpose(ws.Dv))
        @inbounds for j in eachindex(vs), i in eachindex(us)
            Yv[k, i, j] = c.dv[k] + ws.plane[i, j]
        end
    end
    return nothing
end

# Successive triples (T_k(x), T_k(x0), D_k). Form the first difference before translating the parameters.
struct _CopyDiffBasis
    x::Float64
    x0::Float64
    dx::Float64
end

_copy_diff_basis(u0, u) = _CopyDiffBasis(2u - 1, 2u0 - 1, 2 * (u - u0))
Base.IteratorSize(::Type{_CopyDiffBasis}) = Base.IsInfinite()

@inline function Base.iterate(b::_CopyDiffBasis)
    first = (1.0, 1.0, 0.0)
    return first, ((b.x, b.x0, b.dx), first)
end

@inline function Base.iterate(b::_CopyDiffBasis, state)
    t, t0, d = state[1]
    pt, pt0, pd = state[2]
    next = (muladd(2b.x, t, -pt), muladd(2b.x0, t0, -pt0), muladd(2b.x, d, muladd(2b.dx, t0, -pd)))
    return state[1], (next, state[1])
end

@inline function _copy_diff_column(A, j, k, us)
    ad = a0 = 0.0
    @inbounds for (i, (_, t0, d)) in zip(axes(A, 1), us)
        a = A[i, j, k]
        ad = muladd(a, d, ad)
        a0 = muladd(a, t0, a0)
    end
    return ad, a0
end

@inline _copy_diff_sum(s, ad, a0, t, d) = muladd(a0, d, muladd(ad, t, s))

@inline function _copy_diff_component(A, k, us, vs)
    s = 0.0
    for (j, (t, _, d)) in zip(axes(A, 2), vs)
        ad, a0 = _copy_diff_column(A, j, k, us)
        s = _copy_diff_sum(s, ad, a0, t, d)
    end
    return s
end

function _copy_diff(c::_ChartCopy, u0::Float64, v0::Float64, u::Float64, v::Float64)
    us, vs = _copy_diff_basis(u0, u), _copy_diff_basis(v0, v)
    affine = (u - u0) .* c.du .+ (v - v0) .* c.dv
    # Reuse the u basis across columns at every fitted degree.
    basis = Vector{NTuple{3, Float64}}(undef, size(c.A, 1))
    @inbounds for (i, term) in zip(eachindex(basis), us)
        basis[i] = term
    end
    return affine .+ ntuple(k -> _copy_diff_component(c.A, k, basis, vs), Val(3))
end

function _copy_grid_diff!(D::Array{Float64, 3}, c::_ChartCopy, u0::Float64, v0::Float64,
                          us::Vector{Float64}, vs::Vector{Float64})
    n = size(c.A, 1)
    ubasis = Vector{NTuple{3, Float64}}(undef, n)
    vbases = Matrix{NTuple{3, Float64}}(undef, n, length(vs))
    columns = Vector{Tuple{Float64, Float64}}(undef, n)
    for j in eachindex(vs), (r, term) in zip(1:n, _copy_diff_basis(v0, vs[j]))
        vbases[r, j] = term
    end
    for i in eachindex(us)
        for (r, term) in zip(1:n, _copy_diff_basis(u0, us[i]))
            ubasis[r] = term
        end
        for k in 1:3
            # Contract u first, then reuse those results for every v on the grid.
            for r in 1:n
                columns[r] = _copy_diff_column(c.A, r, k, ubasis)
            end
            for j in eachindex(vs)
                s = 0.0
                @inbounds for r in 1:n
                    t, _, d = vbases[r, j]
                    ad, a0 = columns[r]
                    s = _copy_diff_sum(s, ad, a0, t, d)
                end
                D[k, i, j] = ((us[i] - u0) * c.du[k] + (vs[j] - v0) * c.dv[k]) + s
            end
        end
    end
    return D
end
