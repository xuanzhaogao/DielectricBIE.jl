# Fit once at 48 to resolve tangent decay on coarse and warped panels.
const CURVED_COPY_MAX_DEGREE = 48
# Keep the tangent tail down to rounding scale to limit endpoint curvature error.
const CURVED_COPY_TAIL_TOL = 3e-16

# A[i, j, k] multiplies T_{i-1}(2u - 1) T_{j-1}(2v - 1) in the residual of coordinate k.
# With a collapsed side the u basis is u² T_{i-1}, with u in the last slot.
struct _ChartCopy
    A::Array{Float64, 3}
    Aflat::Matrix{Float64}
    origin::NTuple{3, Float64}
    du::NTuple{3, Float64}
    dv::NTuple{3, Float64}
    collapsed::Bool
    err::Float64
end

@inline _copy_affine(c::_ChartCopy, u, v) = c.origin .+ u .* c.du .+ v .* c.dv

_chart_copy(P::CurvedPanel) = _fit_chart_copy(P, CURVED_COPY_MAX_DEGREE, _gcq_curved_diam(P))

function _copy_chebyshev_transform(n)
    nodes = [(1 + cospi((2a - 1) / (2n))) / 2 for a in 1:n]
    transform = Matrix{Float64}(undef, n, n)
    for a in 1:n, k in 0:n-1
        # Reduce the cosine phase in integer arithmetic to preserve the transform's symmetries.
        q = mod(k * (2a - 1), 4n)
        q = min(q, 4n - q)
        t = q <= n ? cospi(q / (2n)) : -cospi((2n - q) / (2n))
        transform[k + 1, a] = (k == 0 ? 1 / n : 2 / n) * t
    end
    return nodes, transform
end

# Integrate T_k(2u-1) from u = 0, including the factor 1/2 from the change of variable.
function _copy_antiderivative!(B, a)
    B[2] = a[1] / 2
    length(a) >= 2 && (B[3] = a[2] / 8)
    for k in 2:length(a)-1
        B[k + 2] += a[k + 1] / (4 * (k + 1))
        B[k] -= a[k + 1] / (4 * (k - 1))
    end
    B[1] = sum(i -> iseven(i) ? B[i] : -B[i], 2:length(B))
    return nothing
end

function _fit_chart_copy(P::CurvedPanel, degree::Int, D)
    nodes, transform = _copy_chebyshev_transform(degree)
    origin = curved_lpoint(P, 0.0, 0.0)
    # Differentiate the position chart, including any quadrature used to form its local offsets.
    tangent_u(u, v) = _map_derivative(t -> P.lmap(t, v), u)
    tangent_v(v) = _map_derivative(t -> P.lmap(0.0, t), v)
    # Preserve affine coordinates exactly by transforming only the remaining tangent variation.
    du, dv = tangent_u(0.0, 0.5), tangent_v(0.5)
    samples_u = Array{Float64, 3}(undef, degree, degree, 3)
    samples_v = Matrix{Float64}(undef, degree, 3)
    for j in eachindex(nodes)
        yv = tangent_v(nodes[j])
        for k in 1:3
            samples_v[j, k] = yv[k] - dv[k]
        end
        for i in eachindex(nodes)
            yu = tangent_u(nodes[i], nodes[j])
            for k in 1:3
                samples_u[i, j, k] = yu[k] - du[k]
            end
        end
    end
    tmp = zeros(degree, degree)
    coeff_u = similar(samples_u)
    coeff_v = transform * samples_v
    for k in 1:3
        mul!(tmp, transform, view(samples_u, :, :, k))
        mul!(view(coeff_u, :, :, k), tmp, transpose(transform))
    end
    # Measure the tails relative to the full tangent series, including its affine slope.
    max_u = max(maximum(k -> abs(coeff_u[1, 1, k] + du[k]), 1:3),
                maximum(abs, view(coeff_u, 2:degree, :, :); init = 0.0),
                maximum(abs, view(coeff_u, 1, 2:degree, :); init = 0.0))
    max_v = max(maximum(k -> abs(coeff_v[1, k] + dv[k]), 1:3),
                maximum(abs, view(coeff_v, 2:degree, :); init = 0.0))
    nu = something(findlast(i -> maximum(abs, view(coeff_u, i, :, :)) > CURVED_COPY_TAIL_TOL * max_u, 1:degree), 1)
    nv = something(findlast(j -> maximum(abs, view(coeff_u, :, j, :)) > CURVED_COPY_TAIL_TOL * max_u, 1:degree), 1)
    ne = something(findlast(j -> maximum(abs, view(coeff_v, j, :)) > CURVED_COPY_TAIL_TOL * max_v, 1:degree), 1)
    # Integration raises the degree by one in u for the interior and in v for the edge.
    n, m = nu + 1, max(nv, ne + 1)
    A = zeros(n, m, 3)
    edge = zeros(ne + 1)
    for k in 1:3
        for j in 1:nv
            _copy_antiderivative!(view(A, :, j, k), view(coeff_u, 1:nu, j, k))
        end
        fill!(edge, 0.0)
        _copy_antiderivative!(edge, view(coeff_v, 1:ne, k))
        view(A, 1, 1:ne+1, k) .+= edge
    end
    Aflat = reshape(A, n, 3m)
    collapsed = (P.kind == :corner || is_gcq(P.rv)) && iszero(_norm3(dv)) &&
                all(v -> curved_lpoint(P, 0.0, v) == origin, (0.25, 0.5, 0.75, 1.0))
    # Factor the integrated series as u*slope(v) + u²*R(u,v). A plain
    # Chebyshev sum loses the first several digits at the innermost nodes.
    if collapsed
        for k in 1:3, j in 1:m
            a = view(A, :, j, k)
            _divide_by_u!(a)
            slope = sum(i -> iseven(i) ? a[i] : -a[i], 2:n)
            n > 2 && _divide_by_u!(view(a, 2:n))
            for i in 1:n-2
                a[i] = a[i + 2]
            end
            a[n - 1], a[n] = 0.0, slope
        end
        # A Duffy triangle has a linear tangent fan. Remove roundoff in its
        # higher angular modes, whose curvature would grow as 1/u.
        if maximum(abs, view(A, n, 3:m, :); init = 0.0) < 64eps() * max_u
            A[n, 3:m, :] .= 0
            A[n, 1, :] .= 0
            A[n, 2, :] .= (tangent_u(0.0, 1.0) .- tangent_u(0.0, 0.0)) ./ 2
        end
    end
    c = _ChartCopy(A, Aflat, origin, du, dv, collapsed, 0.0)
    checks, _ = _gl01(max(n, m) + 1)
    err = 0.0
    for v in checks, u in checks
        err = max(err, _norm3(_copy_point(c, u, v) .- curved_lpoint(P, u, v)))
    end
    return _ChartCopy(A, Aflat, origin, du, dv, collapsed, err / D)
end

@inline _copy_clenshaw_step(x, b, prev, a) = muladd(2x, b, a - prev)
@inline _copy_clenshaw_end(x, b, prev, a) = muladd(x, b, a - prev)

@inline function _copy_series_column(c, u, j, k, ::Val{tangents}) where {tangents}
    A, x = c.A, 2u - 1
    a = prev = ax = prevx = 0.0
    @inbounds for i in (size(A, 1) - c.collapsed):-1:2
        if tangents
            ax, prevx = _copy_clenshaw_step(x, ax, prevx, 2a), ax
        end
        a, prev = _copy_clenshaw_step(x, a, prev, A[i, j, k]), a
    end
    value = @inbounds _copy_clenshaw_end(x, a, prev, A[1, j, k])
    dx = tangents ? _copy_clenshaw_end(x, ax, prevx, a) : 0.0
    if c.collapsed
        slope = A[end, j, k]
        return u * (slope + u * value), slope / 2 + u * (value + u * dx)
    end
    return value, dx
end

# Clenshaw in u, then v. When requested, propagate the derivatives of the two recurrences.
@inline function _copy_series(c, u, y, k, mode::Val{tangents}) where {tangents}
    A = c.A
    b = prev = bx = prevx = by = prevy = 0.0
    for j in size(A, 2):-1:2
        a, ax = _copy_series_column(c, u, j, k, mode)
        if tangents
            bx, prevx = _copy_clenshaw_step(y, bx, prevx, ax), bx
            by, prevy = _copy_clenshaw_step(y, by, prevy, 2b), by
        end
        b, prev = _copy_clenshaw_step(y, b, prev, a), b
    end
    a, ax = _copy_series_column(c, u, 1, k, mode)
    if tangents
        return 2 * _copy_clenshaw_end(y, bx, prevx, ax), 2 * _copy_clenshaw_end(y, by, prevy, b)
    end
    return _copy_clenshaw_end(y, b, prev, a)
end

# Divide a Chebyshev series less its value at u = 0 by u, placing
# the quotient in a[2:end]. Use 4u T_j = T_{j+1} + 2T_j + T_{j-1}.
function _divide_by_u!(a)
    for j in length(a):-1:3
        a[j - 1] -= 2a[j]
        a[j - 2] -= a[j]
        a[j] *= 4
    end
    a[2] *= 2
end

# Basis for an integrated chart with a collapsed side: u² T_j, u.
# Form its values, derivatives and two-point differences by the product rule.
function _copy_tip_basis!(T, dT, D, u0, offsets, points = nothing)
    for j in 1:size(T, 2)-1
        @inbounds @simd for i in eachindex(offsets)
            u = points === nothing ? u0 + offsets[i] : points[i]
            D === nothing || (D[i, j] = u0^2 * D[i, j] + offsets[i] * (u + u0) * T[i, j])
            dT === nothing || (dT[i, j] = u^2 * dT[i, j] + 2u * T[i, j])
            T[i, j] *= u^2
        end
    end
    @inbounds for i in eachindex(offsets)
        T[i, end] = points === nothing ? u0 + offsets[i] : points[i]
        D === nothing || (D[i, end] = offsets[i])
        dT === nothing || (dT[i, end] = 1.0)
    end
end

function _copy_point(c::_ChartCopy, u::Float64, v::Float64)
    y = 2v - 1
    return _copy_affine(c, u, v) .+ ntuple(k -> _copy_series(c, u, y, k, Val(false)), Val(3))
end

function _copy_tangents(c::_ChartCopy, u::Float64, v::Float64)
    y = 2v - 1
    t = ntuple(k -> _copy_series(c, u, y, k, Val(true)), Val(3))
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
    c.collapsed && _copy_tip_basis!(ws.U, ws.Du, nothing, 0.0, us)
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

@inline _copy_diff_step(x, dx, d, t0, prev) = muladd(x, d, muladd(dx, t0, -prev))

function _copy_target_basis!(T0, u0)
    T0[1] = 1.0
    length(T0) == 1 && return nothing
    T0[2] = 2u0 - 1
    @inbounds for j in 3:length(T0)
        T0[j] = muladd(2T0[2], T0[j - 1], -T0[j - 2])
    end
    return nothing
end

# Columns are Chebyshev orders, rows are points. The first difference uses
# the original offset, even when adding it back to the target rounds it away.
function _copy_diff_tables!(T, D, dT, T0, u0, Δ, points = nothing)
    @inbounds for i in eachindex(Δ)
        T[i, 1] = 1.0
        D[i, 1] = 0.0
        dT === nothing || (dT[i, 1] = 0.0)
    end
    size(T, 2) == 1 && return nothing
    @inbounds for i in eachindex(Δ)
        u = points === nothing ? u0 + Δ[i] : points[i]
        T[i, 2] = 2u - 1
        D[i, 2] = 2Δ[i]
        dT === nothing || (dT[i, 2] = 2.0)
    end
    @inbounds for j in 3:size(T, 2)
        @simd ivdep for i in eachindex(Δ)
            x = 2T[i, 2]
            T[i, j] = muladd(x, T[i, j - 1], -T[i, j - 2])
            D[i, j] = _copy_diff_step(x, 4Δ[i], D[i, j - 1], T0[j - 1], D[i, j - 2])
            if dT !== nothing
                dT[i, j] = muladd(x, dT[i, j - 1], 4T[i, j - 1] - dT[i, j - 2])
            end
        end
    end
    return nothing
end

struct _CopyGridDiffWS
    du::Vector{Float64}
    dv::Vector{Float64}
    U::Matrix{Float64}
    V::Matrix{Float64}
    Du::Matrix{Float64}
    Dv::Matrix{Float64}
    U0::Vector{Float64}
    V0::Vector{Float64}
    at_target::Vector{Float64}
    at_target_cols::Matrix{Float64}
    along_v::Matrix{Float64}
    tmp::Matrix{Float64}
    planes::Array{Float64, 3}
end

function _CopyGridDiffWS(c::_ChartCopy, nu, nv)
    n, m, _ = size(c.A)
    at_target = zeros(3m)
    return _CopyGridDiffWS(zeros(nu), zeros(nv), zeros(nu, n), zeros(nv, m),
                           zeros(nu, n), zeros(nv, m), zeros(n), zeros(m),
                           at_target, reshape(at_target, m, 3), zeros(nv, 3), zeros(nu, 3m), zeros(nu, nv, 3))
end

function _copy_grid_diff!(D, c::_ChartCopy, u0, v0, us, vs, ws = _CopyGridDiffWS(c, length(us), length(vs)))
    ws.du .= us .- u0
    ws.dv .= vs .- v0
    _copy_target_basis!(ws.U0, u0)
    _copy_target_basis!(ws.V0, v0)
    _copy_diff_tables!(ws.U, ws.Du, nothing, ws.U0, u0, ws.du, us)
    _copy_diff_tables!(ws.V, ws.Dv, nothing, ws.V0, v0, ws.dv, vs)
    if c.collapsed
        _copy_tip_basis!(ws.U, nothing, ws.Du, u0, ws.du, us)
        _copy_tip_basis!(transpose(ws.U0), nothing, nothing, 0.0, (u0,))
    end
    m = size(c.A, 2)
    mul!(ws.tmp, ws.Du, c.Aflat)
    mul!(ws.at_target, transpose(c.Aflat), ws.U0)
    mul!(ws.along_v, ws.Dv, ws.at_target_cols)
    for k in 1:3
        mul!(view(ws.planes, :, :, k), view(ws.tmp, :, ((k - 1) * m + 1):(k * m)), transpose(ws.V))
    end
    @inbounds for j in eachindex(vs), i in eachindex(us), k in 1:3
        affine = ws.du[i] * c.du[k] + ws.dv[j] * c.dv[k]
        D[k, i, j] = affine + (ws.planes[i, j, k] + ws.along_v[j, k])
    end
    return D
end

# Matrices for the two directions of a batch of paired polar nodes.
struct _CopyPointBasis
    T::Matrix{Float64}
    D::Matrix{Float64}
    dT::Matrix{Float64}
    T0::Vector{Float64}
end

_CopyPointBasis(n, m) = _CopyPointBasis(zeros(n, m), zeros(n, m), zeros(n, m), zeros(m))

function _copy_point_basis!(basis, u0, Δ, n)
    I = 1:length(Δ)
    T, D, dT = view(basis.T, I, 1:n), view(basis.D, I, 1:n), view(basis.dT, I, 1:n)
    T0 = view(basis.T0, 1:n)
    _copy_target_basis!(T0, u0)
    _copy_diff_tables!(T, D, dT, T0, u0, Δ)
    return T, D, dT
end

# The first nρ rows hold the radial basis, and the next nρ its differences from the target.
# Rows 2nρ + 1 through 3nρ hold radial derivatives, and the last row holds the target basis.
# The packed rows share one multiplication by the chart coefficients per coordinate.
function _copy_polar_triangle!(Y, Yn, Yt, c, u0, v0, du, dv, nρ, radial, U0, along, tmp, swap)
    n, m, _ = size(c.A)
    nr, ns = swap ? (m, n) : (n, m)
    radial = view(radial, :, 1:nr)
    U0 = view(U0, 1:nr)
    tmp = view(tmp, :, 1:ns)
    U = view(radial, 1:nρ, :)
    Du = view(radial, (nρ + 1):2nρ, :)
    dU = view(radial, (2nρ + 1):3nρ, :)
    _copy_target_basis!(U0, u0)
    _copy_diff_tables!(U, Du, dU, U0, u0, view(du, 1:nρ))
    radial[end, :] .= U0
    V, Dv, dV = _copy_point_basis!(along, v0, dv, ns)
    if c.collapsed
        if swap
            _copy_tip_basis!(V, dV, Dv, v0, dv)
        else
            _copy_tip_basis!(U, dU, Du, u0, view(du, 1:nρ))
            _copy_tip_basis!(view(radial, 3nρ+1:3nρ+1, :), nothing, nothing, 0.0, (u0,))
        end
    end
    for k in 1:3
        A = view(c.A, :, :, k)
        mul!(tmp, radial, swap ? transpose(A) : A)
        _copy_polar_contract!(view(Y, :, k), view(Yn, :, k), view(Yt, :, k), tmp, V, Dv, dV, nρ)
    end
    return nothing
end

function _copy_polar_contract!(y, yn, yt, A, V, Dv, dV, nρ)
    fill!(y, 0.0)
    fill!(yn, 0.0)
    fill!(yt, 0.0)
    @inbounds for j in axes(A, 2), offset in 0:nρ:length(y)-1
        a0 = A[end, j]
        @simd ivdep for i in 1:nρ
            q = offset + i
            v = V[q, j]
            y[q] = muladd(A[nρ + i, j], v, muladd(a0, Dv[q, j], y[q]))
            yn[q] = muladd(A[2nρ + i, j], v, yn[q])
            yt[q] = muladd(A[i, j], dV[q, j], yt[q])
        end
    end
    return nothing
end
