_complex_gcq_shift(α, a0, n) = round(real(α) - a0 + n; digits = 12)
_complex_gcq_in_range(u, a0, qmax) = qmax === nothing || u + a0 <= qmax + 1e-12

# A conjugate pair spans the same two real columns. Canonicalize its sign
# before rounding so that conjugating all powers gives the very same rule.
function _complex_gcq_family(p, a0, nsmooth, qmax, integers)
    bases = integers ? [p; 0.0] : p
    q = ComplexF64[]
    for α in bases, n in 0:nsmooth
        u = _complex_gcq_shift(α, a0, n)
        v = round(abs(imag(α)); digits = 12)
        _complex_gcq_in_range(u, a0, qmax) || continue
        push!(q, complex(u, v <= 1e-12 ? 0.0 : v))
    end
    isempty(q) && throw(ArgumentError("empty complex GCQ family"))
    return sort!(unique!(q); by = z -> (real(z), imag(z)))
end

_complex_gcq_power(x, u) = isreal(u) ? complex(x^real(u)) : exp(log(x) * u)

function _complex_member_error(x, w, e)
    return abs(sum(w .* x .^ e) - 1 / (e + 1)) / max(1, 1 / (real(e) + 1))
end

function _complex_gcq_samples(x, q)
    F = Matrix{Float64}(undef, length(x), length(q) + count(!isreal, q))
    k = length(q)
    for (j, u) in enumerate(q)
        isreal(u) || (k += 1)
        for i in eachindex(x)
            f = _complex_gcq_power(x[i], u)
            F[i, j] = real(f)
            isreal(u) || (F[i, k] = imag(f))
        end
    end
    return F
end

_gcq_check_points() = [-cos(π * j / 32) for j in 0:32]

# As in _gcq_resolve_segments!, cache by a/b. Here scaling by b^q also
# rotates the two components, so retain the complex residual at each point.
function _complex_gcq_resolve_segments!(segs, q, z, w, grid_tol)
    τ = _gcq_check_points()
    L = _tensor_lagrange_mat(z, gl_barycentric_weights(z, w), τ)'
    cache = Dict{Float64, Matrix{ComplexF64}}()
    function resolved(a, b)
        ρ = a / b
        E = get!(cache, ρ) do
            samples(t) = [_complex_gcq_power(ρ + (1 - ρ) * (1 + s) / 2, u) for s in t, u in q]
            L * samples(z) - samples(τ)
        end
        for j in eachindex(q)
            scale = _complex_gcq_power(b, q[j])
            for i in axes(E, 1)
                e = scale * E[i, j]
                max(abs(real(e)), abs(imag(e))) <= grid_tol || return false
            end
        end
        return true
    end
    stack = [(a, b, 0) for (a, b) in reverse(segs[2:end])]
    resize!(segs, 1)
    while !isempty(stack)
        a, b, depth = pop!(stack)
        if resolved(a, b)
            push!(segs, (a, b))
        else
            depth < 16 || throw(ArgumentError("complex GCQ family unresolved on [$a, $b] at grid_tol = $grid_tol"))
            m = (a + b) / 2
            push!(stack, (m, b, depth + 1), (a, m, depth + 1))
        end
    end
    return segs
end

function _complex_gcq_grid(q, a0, tol, grid_tol)
    # A purely imaginary power is non-polynomial even though its real part
    # vanishes. Bound the fraction of its envelope mass in [0, 2^-K].
    c = minimum((real(u) for u in q if !isreal(u) || real(u) < 0 || !isinteger(real(u))); init = Inf)
    K = max(20, ceil(Int, log2(10 / tol) / (1 + a0 + c)))
    K <= 1000 || throw(ArgumentError("loss too small for the real-ified rule: need K = $K > 1000"))
    H = 2.0^-K
    z, w = gausslegendre(14)
    segs = [(0.0, H); [(2.0^-k, 2.0^(1-k)) for k in K:-1:1]]
    grid_tol === nothing || _complex_gcq_resolve_segments!(segs, q, z, w, grid_tol)
    ngj = max(24, ceil(Int, maximum(real, q) / 2) + 4)
    tj, wj = gaussjacobi(ngj, 0.0, a0)
    xq = H .* (1 .+ tj) ./ 2
    ωq = (H / 2)^(1 + a0) .* wj
    for (a, b) in @view segs[2:end]
        x = (a + b) / 2 .+ (b - a) / 2 .* z
        append!(xq, x)
        append!(ωq, (b - a) / 2 .* w .* x .^ a0)
    end
    return segs, z, w, xq, ωq, tj
end

"""
    complex_edge_gcq_rule(dpows; tol=1e-10, nsmooth=20, qmax=nothing,
                          floor=1e-9, grid_tol=tol, integers=true)

Real weighted `EdgeGCQRule` for complex density powers on [0,1]. With
`integers=true`, the family includes the smooth constant, so the weight
exponent is `a0 = min(0, minimum(real, dpows))`. This keeps all shifted
real parts nonnegative. With `integers=false`, use `a0 = minimum(real, dpows)`.

Fit real and imaginary components of the shifted powers through order
`nsmooth`. The optional `qmax` bounds the real part of the density exponents.
Only positive-cell nodes at or above `floor` are candidates.
An `ArgumentError` reports the floor if the normalized training moment
error exceeds `1000 * tol`.

The returned `pows` records real parts for information only. Use
`complex_gcq_diagnostics` with the original powers to check the rule.
Interpolation is local through `P`. No `GCQGlobalInterp` is registered.
"""
function complex_edge_gcq_rule(dpows::AbstractVector{<:Number}; tol::Real = 1e-10,
                               nsmooth::Int = 20, qmax = nothing, floor::Real = 1e-9,
                               grid_tol = tol, integers::Bool = true)
    p = ComplexF64.(dpows)
    !isempty(p) && all(isfinite, p) || throw(ArgumentError("need finite density powers"))
    amin = minimum(real, p)
    a0 = integers ? min(0.0, amin) : amin
    a0 > -1 || throw(ArgumentError("density power with real part $a0 is not integrable"))
    0 < tol < 1 || throw(ArgumentError("tol must be in (0, 1)"))
    grid_tol === nothing || grid_tol > 0 || throw(ArgumentError("grid_tol must be positive"))
    0 <= floor < 1 || throw(ArgumentError("floor must be in [0, 1)"))
    q = _complex_gcq_family(p, a0, nsmooth, qmax, integers)
    segs, z, w, xq, ωq, tj = _complex_gcq_grid(q, a0, Float64(tol), grid_tol)
    ngj = length(tj)
    sw = sqrt.(ωq)
    A = _complex_gcq_samples(xq, q)
    A .*= sw
    S = svd!(A)
    r = count(>(tol * S.S[1]), S.S)
    U = S.U[:, 1:r]
    cand = [i for i in ngj+1:length(xq) if xq[i] >= floor]
    length(cand) >= r || throw(ArgumentError("too few complex GCQ nodes above floor = $floor"))
    inds = sort(cand[qr(U[cand, :]', ColumnNorm()).p[1:r]])
    x = xq[inds]
    moments = U' * sw
    W = sw[inds] .* (U[inds, :]' \ moments)
    weights = W ./ x .^ a0
    # Enough candidates can remain even when the floor excludes the
    # nodes needed to resolve the singular members.
    err = maximum(u -> _complex_member_error(x, weights, u + a0), q)
    err <= 1e3 * tol || throw(ArgumentError("complex GCQ moment error $err at floor = $floor exceeds 1000 * tol"))

    # Use the training rows throughout: F V / Σ loses weak singular directions.
    # On the terminal cell project the Gauss-Jacobi samples onto the GL
    # Lagrange basis. The weighted least-squares residual is orthogonal to
    # every basis polynomial, so even the constant moment agrees with W.
    L = _tensor_lagrange_mat(z, gl_barycentric_weights(z, w), tj)'
    Ut = (sw[1:ngj] .* L) \ U[1:ngj, :]
    U ./= sw
    Ui = vcat(Ut, @view U[ngj+1:end, :])
    P = (Ui / U[inds, :]) * Diagonal(x .^ (-a0))
    return EdgeGCQRule(x, weights, a0, segs, z, w, P, real.(q) .+ a0, Float64(tol))
end

"""
    complex_gcq_diagnostics(rule, dpows; nsmooth=20, qmax=nothing, integers=true)

Measure normalized quadrature error on the original complex powers and their
shifts using the builder's `qmax` cutoff. Pass the same family options as
for the rule. Also measure nodal and integrated cardinal errors and absolute terminal
integral error for the leading power. The regularized Lebesgue maxima use
33 points per positive cell: `lebesgue_interp` includes cells whose upper
end exceeds `xmin`, and `lebesgue_extrap` covers the remaining cells.
For regularized weights W, report `weight_condition = Σ|W| / |ΣW|` and the
negative weight share. Also report depth, segment count, rank and smallest node.
"""
function complex_gcq_diagnostics(rule::EdgeGCQRule, dpows; nsmooth = 20, qmax = nothing, integers = true)
    p = ComplexF64.(dpows)
    x, w, a0 = rule.x, rule.w, rule.pw
    bases = integers ? [p; 0.0] : p
    member_error = -Inf
    for α in bases, n in 0:nsmooth
        _complex_gcq_in_range(_complex_gcq_shift(α, a0, n), a0, qmax) || continue
        member_error = max(member_error, _complex_member_error(x, w, α + n))
    end
    member_error == -Inf && throw(ArgumentError("empty complex GCQ family"))

    t = gcq_tensor_rule(rule)
    nz = length(t.z0)
    cardinal_identity = _gcq_nodal_identity(t.P, t.segs, t.z0, t.wz, x, a0)
    C = t.P .* (x .^ a0)'
    W = w .* x .^ a0
    mass = sum(abs, W)
    cardinal_weight = maximum(abs, C' * vec(t.fw) .- W) / mass
    weight_condition = mass / abs(sum(W))
    negative_share = sum(abs, W[W .< 0]) / mass
    L = _tensor_lagrange_mat(t.z0, t.bw, _gcq_check_points())'
    xmin = minimum(x)
    lebesgue_interp = 0.0
    lebesgue_extrap = 0.0
    for k in 2:length(t.segs)
        rows = (k-1)*nz+1:k*nz
        values = L * view(C, rows, :)
        cell_max = maximum(sum(abs, values; dims = 2))
        if t.segs[k][2] > xmin
            lebesgue_interp = max(lebesgue_interp, cell_max)
        else
            lebesgue_extrap = max(lebesgue_extrap, cell_max)
        end
    end

    H = t.segs[1][2]
    α = argmin(real, p)
    vh = t.P[1:nz, :] * (x .^ α)
    terminal_error = abs(sum(t.fw[:, 1] .* vh) - H^(α + 1) / (α + 1))
    return (; member_error, cardinal_identity, cardinal_weight, lebesgue_interp, lebesgue_extrap,
            weight_condition, negative_share, terminal_error, K = -exponent(H),
            nseg = length(t.segs), rank = length(x), xmin)
end
