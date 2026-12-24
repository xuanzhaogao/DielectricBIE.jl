# Polyhedral specialization of RCIP.jl's 1D Mellin pencil (Hua, Lai, Xie & Zhang,
# arXiv:2610.35664, §4). On the unit sphere each face is a great-circle arc,
# so its entire self block vanishes. The potential exponents γ are zeros of
# I + 2λ Kγ, Kγ(x,y) = (x⋅n_y) P'γ(-x⋅y) / (4 sin πγ). Transposition gives
# the same exponents for the single-layer density r^(γ-1).

# Follow B -> A around the vertex, so t' × t is the outward normal. Use the
# geometry's curve ids to join the arcs, including any coplanar subdivisions.
function _vertex_cone(g, quads, ks)
    c = quads[first(ks)].c
    contrast(p) = -0.5 / dielectric_tau(p.eps_in, p.eps_out)
    λ = contrast(g.patches[first(ks)])
    fan_error() = throw(ArgumentError("vertex $c needs one closed fan of faces, supply vertex_powers"))
    next = Dict{Int, Int}()
    for k in ks
        contrast(g.patches[k]) == λ ||
            throw(ArgumentError("vertex $c has multiple interface contrasts, supply vertex_powers"))
        id = g.side_curve[1, k]
        haskey(next, id) && fan_error()
        next[id] = k
    end
    ring = Int[]
    start = id = first(keys(next))
    while !isempty(next)
        k = pop!(next, id, 0)
        k == 0 && fan_error()
        push!(ring, k)
        id = g.side_curve[3, k]
    end
    id == start || fan_error()

    # Start on a true edge and accumulate arc lengths across smooth seams.
    j = findfirst(k -> !g.curves[g.side_curve[1, k]].smooth, ring)
    dirs = SVector{3, Float64}[]
    normals = similar(dirs)
    lengths = Float64[]
    if j !== nothing
        for k in circshift(ring, 1 - j)
            a, b = SVector(quads[k].A), SVector(quads[k].B)
            if !g.curves[g.side_curve[1, k]].smooth
                push!(dirs, normalize(b))
                push!(normals, normalize(cross(a, b)))
                push!(lengths, 0.0)
            end
            lengths[end] += atan(norm(cross(a, b)), dot(a, b))
        end
    end
    # Signed spherical interior angles, greater than π at reentrant edges.
    angles = map(eachindex(dirs)) do i
        n, p = normals[i], normals[mod1(i - 1, end)]
        π + atan(dot(dirs[i], cross(n, p)), dot(n, p))
    end
    return (; dirs, normals, lengths, angles, λ)
end

# A spherical polygon is determined by the ordered arc lengths and signed
# interior angles. Interleave them to compare cyclic shifts and reflections.
_cone_shape(C) = vec(permutedims(hcat(C.angles, C.lengths)))

function _cone_pencil(C, N)
    m = length(C.dirs)
    shape = _cone_shape(C)
    period = first(k for k in 1:m if m % k == 0 && maximum(abs, shape - circshift(shape, 2k)) < 1e-12)
    nsym = m ÷ period
    # Graded trapezoid, skipping the zero-weight endpoints. Keep offsets
    # from the nearer endpoint even far below machine epsilon.
    p = 0.9sqrt(N)
    nodes = [begin
        τ = min(j, N - j) / N
        f = τ^p / (τ^p + (1 - τ)^p)
        δ = C.lengths[i] * f
        w = C.lengths[i] * p * f * (1 - f) / (N * τ * (1 - τ))
        left = 2j <= N
        k = left ? i : mod1(i + 1, m)
        v = C.dirs[k]
        t = cross(v, C.normals[i])
        r = (-2sin(δ / 2)^2) * v + (left ? sin(δ) : -sin(δ)) * t
        (; i, k, r, x = v + r, w)
    end for i in 1:m for j in 1:N-1]

    n = length(nodes) ÷ nsym
    q = zeros(n, length(nodes))
    h = similar(q)
    area = sum(C.angles) - (m - 2) * π
    diag = fill(1 + 2C.λ * (area / (4π) - 0.5), n)
    for (j, y) in enumerate(nodes), i in 1:n
        x = nodes[i]
        # q = (1 - x⋅y)/2. If y's arc contains x's nearest endpoint,
        # the endpoint's dot product with its normal is exactly zero.
        d = x.k == y.k ? x.r - y.r : x.x - y.x
        q[i, j] = dot(d, d) / 4
        on = x.k == y.i || x.k == mod1(y.i + 1, m)
        a = x.i == y.i ? 0.0 : dot(on ? x.r : x.x, C.normals[y.i])
        h[i, j] = C.λ * y.w * a / 2
        # Constant-density subtraction, K₀ = (x⋅n_y)/(8πq).
        x.i == y.i || (diag[i] -= h[i, j] / (2π * q[i, j]))
    end
    return (; q, h, diag, nsym)
end

# P'γ(2q-1)/sin(πγ). Differentiate the hypergeometric series in 1-q
# and its logarithmic continuation in q (A&S 15.3.10), each used up to 1/2.
function _mellin_series(γ)
    c = ones(ComplexF64, 64)
    a = similar(c)
    a[1] = 2digamma(1.0) - digamma(-γ) - digamma(1 + γ)
    for k in 1:length(c)-1
        c[k+1] = c[k] * (k - 1 - γ) * (k + γ) / k^2
        a[k+1] = a[k] + 2 / k - 1 / (k - 1 - γ) - 1 / (k + γ)
    end
    return (; c, a, s = sinpi(γ))
end

function _mellin_derivative(L, q)
    v = 0.0im
    power = 1.0
    if q <= 0.5
        lq = log(q)
        @inbounds for j in eachindex(L.c)
            v += L.c[j] * ((j - 1) * (L.a[j] - lq) - 1) * power
            power *= q
            power < 1e-18 && break
        end
        return -v / (2π * q)
    end
    @inbounds for j in 2:length(L.c)
        v += (j - 1) * L.c[j] * power
        power *= 1 - q
        power < 1e-18 && break
    end
    return -v / (2L.s)
end

# One Fourier block when the cone repeats under rotations, otherwise the full pencil.
function _mellin_matrix(P, γ, mode)
    L = _mellin_series(γ)
    n = length(P.diag)
    A = zeros(ComplexF64, n, n)
    for k in 0:P.nsym-1
        phase = cispi(2mode * k / P.nsym)
        @inbounds for j in 1:n, i in 1:n
            col = j + k * n
            h = P.h[i, col]
            iszero(h) || (A[i, j] += phase * h * _mellin_derivative(L, P.q[i, col]))
        end
    end
    A[diagind(A)] .+= P.diag
    return A
end

# Beyn moments of A(z)⁻¹V and z A(z)⁻¹V on overlapping circles. The inverse
# remains bounded at the integer poles of A. Offset the trapezoid by half a step.
function _beyn_circle(P, mode, V, center)
    nq = 48
    A0 = zero(V)
    A1 = zero(V)
    scale = 0.0
    for j in 1:nq
        dz = 0.5cispi((2j - 1) / nq)
        z = center + dz
        X = _mellin_matrix(P, z, mode) \ V
        scale = max(scale, opnorm(X, 1))
        A0 .+= (dz / nq) .* X
        A1 .+= (z * dz / nq) .* X
    end
    F = svd(A0)
    k = count(>(1e-9 * scale), F.S)
    k == 0 && return ComplexF64[]
    B = F.U[:, 1:k]' * A1 * F.V[:, 1:k] * Diagonal(1 ./ F.S[1:k])
    return eigvals(B)
end

# Secant iteration on the eigenvalue nearest zero. Discard candidates
# that run into a pole or drift away from the contour estimate.
function _mellin_root(P, mode, z)
    function residual(γ)
        A = _mellin_matrix(P, γ, mode)
        ev = eigvals!(A)
        return ev[argmin(abs.(ev))]
    end
    a = z
    b = a + 1e-7 * max(1, abs(a))
    fa = residual(a)
    for _ in 1:30
        abs(b - z) < 0.125 && !isinteger(b) || return NaN
        fb = residual(b)
        (fb == fa || abs(b - a) < 1e-15 * max(1, abs(b))) && break
        a, b, fa = b, b - fb * (b - a) / (fb - fa), fb
    end
    γ = real(b)
    abs(imag(b)) < 1e-10 && 0 < γ < 7 && !isinteger(γ) || return NaN
    return minimum(svdvals!(_mellin_matrix(P, γ, mode))) < 1e-8 ? γ : NaN
end

function _cone_exponents(C)
    isempty(C.dirs) && return Float64[]
    P = _cone_pencil(C, 128)
    n = length(P.diag)
    # Fixed oscillatory probe columns for reproducible contour moments.
    V = ComplexF64[sin(i * j * (i + j)) for i in 1:n, j in 1:32]
    jobs = [(k, c) for k in 0:P.nsym÷2 for c in 0.0:0.5:7.0]
    candidates = Vector{Vector{ComplexF64}}(undef, length(jobs))
    _tforeach(length(jobs)) do i
        k, c = jobs[i]
        candidates[i] = filter(z -> abs(z - c) < 0.375 && 0 < real(z) < 7 && !isinteger(z),
                               _beyn_circle(P, k, V, c))
    end
    roots = [Float64[] for _ in jobs]
    _tforeach(length(jobs)) do i
        for z in candidates[i]
            γ = _mellin_root(P, jobs[i][1], z)
            isfinite(γ) && push!(roots[i], γ)
        end
    end
    # Merge multiplicities and overlaps between circles.
    distinct = Float64[]
    for γ in sort!(reduce(vcat, roots))
        (isempty(distinct) || γ - last(distinct) > 1e-9) && push!(distinct, γ)
    end
    return distinct
end

# Compare the cyclic sequences in either direction, keeping angles paired
# with angles. In reverse order the arc following a vertex is its previous arc.
function _congruent_cones(a, b)
    length(a) == length(b) || return false
    isempty(a) && return true
    for j in 1:2:length(b), step in (1, -1)
        all(i -> abs(a[i] - b[mod1(j + step * (i - 1), length(b))]) < 1e-12, eachindex(a)) && return true
    end
    return false
end

function _vertex_density_powers(g, quads)
    fans = Dict{NTuple{3, Float64}, Vector{Int}}()
    for (k, q) in enumerate(quads)
        push!(get!(Vector{Int}, fans, q.c), k)
    end
    classes = Tuple{Float64, Vector{Float64}, Vector{Float64}}[]
    powers = Dict{NTuple{3, Float64}, Vector{Float64}}()
    for (c, ks) in fans
        C = _vertex_cone(g, quads, ks)
        shape = _cone_shape(C)
        j = findfirst(t -> t[1] == C.λ && _congruent_cones(shape, t[2]), classes)
        if j === nothing
            push!(classes, (C.λ, shape, _cone_exponents(C) .- 1))
            j = length(classes)
        end
        powers[c] = classes[j][3]
    end
    return powers
end
