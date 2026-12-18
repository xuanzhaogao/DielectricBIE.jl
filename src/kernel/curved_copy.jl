const CURVED_COPY_DEGREE = 24

# A[i, j, k] multiplies T_{i-1}(2u - 1) T_{j-1}(2v - 1) in coordinate k.
struct _ChartCopy
    A::Array{Float64, 3}
    err::Float64
end

function _chart_copy(P::CurvedPanel; n::Int = CURVED_COPY_DEGREE)
    nodes = [(1 + cospi((2a - 1) / (2n))) / 2 for a in 1:n]
    transform = Matrix{Float64}(undef, n, n)
    for a in 1:n, k in 0:n-1
        # Reduce the cosine phase in integer arithmetic to preserve the transform's symmetries.
        q = mod(k * (2a - 1), 4n)
        q = min(q, 4n - q)
        t = q <= n ? cospi(q / (2n)) : -cospi((2n - q) / (2n))
        transform[k + 1, a] = (k == 0 ? 1 / n : 2 / n) * t
    end
    samples = Array{Float64, 3}(undef, n, n, 3)
    for j in 1:n, i in 1:n
        y = curved_lpoint(P, nodes[i], nodes[j])
        for k in 1:3
            samples[i, j, k] = y[k]
        end
    end
    A = similar(samples)
    tmp = Matrix{Float64}(undef, n, n)
    for k in 1:3
        mul!(tmp, transform, view(samples, :, :, k))
        mul!(view(A, :, :, k), tmp, transpose(transform))
    end

    c = _ChartCopy(A, 0.0)
    checks, _ = _gl01(n + 1)
    err = 0.0
    for v in checks, u in checks
        err = max(err, _norm3(_copy_point(c, u, v) .- curved_lpoint(P, u, v)))
    end
    return _ChartCopy(A, err / _curved_diam(P, 0.0, 1.0, 0.0, 1.0))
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
    return ntuple(k -> _copy_series(c.A, x, y, k, Val(false)), Val(3))
end

function _copy_tangents(c::_ChartCopy, u::Float64, v::Float64)
    x, y = 2u - 1, 2v - 1
    t = ntuple(k -> _copy_series(c.A, x, y, k, Val(true)), Val(3))
    return ((t[1][1], t[2][1], t[3][1]), (t[1][2], t[2][2], t[3][2]))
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
    n = size(c.A, 1)
    if n <= 32
        # Reuse the u basis across columns for the usual orders. Higher orders can stream the recurrence too.
        basis = MVector{32, NTuple{3, Float64}}(undef)
        @inbounds for (i, term) in zip(eachindex(basis), us)
            basis[i] = term
        end
        terms = Tuple(basis)
        return ntuple(k -> _copy_diff_component(c.A, k, terms, vs), Val(3))
    end
    return ntuple(k -> _copy_diff_component(c.A, k, us, vs), Val(3))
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
                D[k, i, j] = s
            end
        end
    end
    return D
end
