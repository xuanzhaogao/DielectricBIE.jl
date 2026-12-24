# Polyhedral specialization of RCIP.jl's 1D Mellin pencil (Hua, Lai, Xie & Zhang,
# arXiv:2610.35664, §4). The link of the vertex on the unit sphere is a network
# of great-circle arcs. Potential exponents γ are zeros of I + 2 diag(λ) Kγ,
# Kγ(x,y) = (x⋅n_y) P'γ(-x⋅y) / (4 sin πγ). Transposition gives the same
# exponents for the single-layer density r^(γ-1).

struct _ConeArc
    a::SVector{3, Float64}
    b::SVector{3, Float64}
    n::SVector{3, Float64}
    length::Float64
    λ::Float64
end

# Travel from A to B about A × B. Orient each interface from higher to
# lower permittivity: reversing both n and λ conjugates the pencil by a
# diagonal sign matrix. This also gives a consistent direction across seams.
function _vertex_cone(g, quads, ks)
    dirs = Dict{Int, SVector{3, Float64}}()
    seams = Dict{Int, Int}()
    pieces = map(ks) do k
        p, q = g.patches[k], quads[k]
        λ = -0.5 / dielectric_tau(p.eps_in, p.eps_out)
        i, j = g.side_curve[3, k], g.side_curve[1, k]
        a = get!(dirs, i, normalize(SVector(q.A)))
        b = get!(dirs, j, normalize(SVector(q.B)))
        if xor(p.flip, λ < 0)
            i, j = j, i
            a, b = b, a
        end
        n = cross(a, b)
        (; i, j, n = normalize(n), length = atan(norm(n), dot(a, b)), λ = abs(λ))
    end
    for (k, arc) in enumerate(pieces)
        g.curves[arc.i].smooth && (seams[arc.i] = k)
    end

    # Start once per outgoing arc at a true edge. A completely smooth
    # subdivision vertex has no such arcs and needs only integer powers.
    arcs = _ConeArc[]
    for arc in pieces
        haskey(seams, arc.i) && continue
        l, j = arc.length, arc.j
        while haskey(seams, j)
            next = pieces[seams[j]]
            l += next.length
            j = next.j
        end
        push!(arcs, _ConeArc(dirs[arc.i], dirs[j], arc.n, l, arc.λ))
    end
    return arcs
end

# Match one arc to every possible image. A reflection maps the start of
# each arc to the end of its image and reverses the tangent.
function _congruent_cones(a, b)
    length(a) == length(b) || return false
    isempty(a) && return true
    same(x, y) = abs(x.length - y.length) < 1e-12 && isapprox(x.λ, y.λ; rtol = 1e-14)
    frame(v, n) = hcat(v, cross(n, v), n)
    x = first(a)
    for y in b, hand in (1, -1)
        same(x, y) || continue
        start(t) = hand == 1 ? t.a : t.b
        Q = frame(start(y), y.n) * Diagonal(SVector(1, hand, 1)) * frame(x.a, x.n)'
        matches(u, v) = same(u, v) && norm(Q * u.a - start(v)) < 1e-12 && norm(Q * u.n - v.n) < 1e-12
        all(u -> any(v -> matches(u, v), b), a) && return true
    end
    return false
end

function _cone_pencil(arcs, N)
    # Graded trapezoid, skipping the zero-weight endpoints. Keep offsets
    # from the nearer endpoint even far below machine epsilon.
    # Keep at least N intervals per quadrant on long arcs. The grading
    # otherwise leaves too few nodes in the middle for the higher modes.
    counts = [max(N, round(Int, 2N * arc.length / π)) for arc in arcs]
    ends = cumsum(counts .- 1)
    block(k) = ends[k] - counts[k] + 2:ends[k]
    p = 0.9sqrt(N)
    nodes = [begin
        arc, M = arcs[i], counts[i]
        τ = min(j, M - j) / M
        f = τ^p / (τ^p + (1 - τ)^p)
        δ = arc.length * f
        w = arc.length * p * f * (1 - f) / (M * τ * (1 - τ))
        left = 2j <= M
        v = left ? arc.a : arc.b
        t = cross(arc.n, v)
        r = (-2sin(δ / 2)^2) * v + (left ? sin(δ) : -sin(δ)) * t
        (; v, r, x = v + r, w)
    end for i in eachindex(arcs) for j in 1:counts[i]-1]

    n = length(nodes)
    h = zeros(n, n)
    diag = ones(n)
    # P'γ depends only on q = (1 - x⋅y)/2. Tabulate distinct arguments
    # once: q is symmetric and many arc pairs have identical geometry.
    ids = zeros(Int, n, n)
    index = Dict{Float64, Int}()
    qs = Float64[]
    for (s, src) in enumerate(arcs), (t, trg) in enumerate(arcs)
        norm(cross(src.n, trg.n)) <= 64eps() && continue
        sn, cs = sincos(src.length / 2)
        mid = cs * src.a + sn * cross(src.n, src.a)
        for i in block(t)
            x = nodes[i]
            at_end = x.v == src.a || x.v == src.b
            a = dot(at_end ? x.r : x.x, src.n)
            iszero(a) && continue
            # Exact integral of (x⋅n)/(4π(1-x⋅y)) over the source arc.
            # The tangent half-angle substitution gives the difference of two
            # arctangents. Combine them with atan(y,x) to keep the right
            # branch also for lengths ≥ π. At either end v⋅mid = cos(L/2).
            d = at_end ? -dot(x.r, mid) : cs - dot(x.x, mid)
            diag[i] += trg.λ / π * atan(a * sn, d)
            for j in block(s)
                y = nodes[j]
                r = x.v == y.v ? x.r - y.r : x.x - y.x
                q = dot(r, r) / 4
                ids[i, j] = get!(index, q) do
                    push!(qs, q)
                    length(qs)
                end
                h[i, j] = trg.λ * y.w * a / 2
                diag[i] -= h[i, j] / (2π * q)
            end
        end
    end
    return (; ids, qs, h, diag)
end

# P'γ(2q-1)/sin(πγ). Differentiate the hypergeometric series in 1-q
# and its logarithmic continuation in q (A&S 15.3.10), each used up to 1/2.
function _mellin_series(γ::T) where T
    c = ones(T, 64)
    a = similar(c)
    a[1] = 2digamma(1.0) - digamma(-γ) - digamma(1 + γ)
    for k in 1:length(c)-1
        c[k+1] = c[k] * (k - 1 - γ) * (k + γ) / k^2
        a[k+1] = a[k] + 2 / k - 1 / (k - 1 - γ) - 1 / (k + γ)
    end
    return (; c, a, s = sinpi(γ))
end

function _mellin_derivative(L, q)
    v = zero(L.s)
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

function _mellin_matrix!(A, P, γ)
    L = _mellin_series(γ)
    values = [_mellin_derivative(L, q) for q in P.qs]
    @inbounds for k in eachindex(A)
        j = P.ids[k]
        A[k] = iszero(j) ? zero(γ) : P.h[k] * values[j]
    end
    A[diagind(A)] .= P.diag
    return A
end

# Beyn moments of A(z)⁻¹V and (z-center) A(z)⁻¹V on overlapping circles. The
# inverse remains bounded at the integer poles. A real probe lets us
# pair conjugate samples, shifted half a step off the real line.
function _beyn_circle(P, V, center)
    nq = 48
    A0, A1 = zero(V), zero(V)
    A = similar(P.h, ComplexF64)
    X = similar(V, ComplexF64)
    scale = 0.0
    for j in 1:nq÷2
        dz = 0.5cispi((2j - 1) / nq)
        z = center + dz
        ldiv!(lu!(_mellin_matrix!(A, P, z)), copyto!(X, V))
        scale = max(scale, opnorm(X, 1))
        A0 .+= real.((2dz / nq) .* X)
        A1 .+= real.((2dz^2 / nq) .* X)
    end
    F = svd!(A0)
    # Small residues occur in particular when a zero is close to a pole.
    k = count(>(1e-11 * scale), F.S)
    k == 0 && return Float64[]
    B = F.U[:, 1:k]' * A1 * F.V[:, 1:k] * Diagonal(1 ./ F.S[1:k])
    return [center + real(d) for d in eigvals!(B)
            if abs(d) < 0.375 && abs(imag(d)) < 1e-3 && 0 < center + real(d) < 7]
end

# Secant on 1/(cᵀ A(γ)⁻¹ b). A few inverse iterations with the first LU
# align b and c with the left and right singular vectors of the candidate.
function _mellin_root(P, z)
    tol = 1e-13 * max(1, z)
    δ = z - round(z)
    abs(δ) > tol || return NaN
    A = similar(P.h)
    F = lu!(_mellin_matrix!(A, P, z); check = false)
    issuccess(F) || return z
    b = [sin(i * (i + 1)) for i in axes(A, 1)]
    for _ in 1:2
        normalize!(ldiv!(F', normalize!(ldiv!(F, b))))
    end
    c = F \ b
    a, fa = z, inv(norm(c))
    normalize!(c)
    # Start on the same side of the nearest integer and scale the first
    # step to the distance from it. Never evaluate the series at a pole.
    x = a + copysign(min(1e-6, abs(δ) / 2), δ)
    for _ in 1:12
        0 < x < 7 && abs(x - z) < 0.1 && abs(x - round(x)) > tol || return NaN
        F = lu!(_mellin_matrix!(A, P, x); check = false)
        issuccess(F) || return x
        fx = inv(dot(c, F \ b))
        fx == fa && return NaN
        step = fx * (x - a) / (fx - fa)
        # A small step alone can also mean stagnation near a pole. Allow
        # for the relative roundoff in the distance to the nearest integer.
        if abs(step) <= tol && abs(fx) <= sqrt(eps()) + eps(x) / abs(x - round(x))
            return x - step
        end
        a, fa, x = x, fx, x - step
    end
    return NaN
end

function _cone_exponents(arcs; N = 128)
    isempty(arcs) && return Float64[]
    coarse = _cone_pencil(arcs, 48)
    V = [sin(i * j * (i + j)) for i in eachindex(coarse.diag), j in 1:32]
    centers = 0.0:0.5:7.0
    candidates = Vector{Vector{Float64}}(undef, length(centers))
    _tforeach(length(centers)) do i
        candidates[i] = _beyn_circle(coarse, V, centers[i])
    end
    seeds = Float64[]
    for z in sort!(reduce(vcat, candidates))
        (isempty(seeds) || z - last(seeds) > 1e-11) && push!(seeds, z)
    end
    fine = _cone_pencil(arcs, N)
    roots = similar(seeds)
    _tforeach(length(seeds)) do i
        roots[i] = _mellin_root(fine, seeds[i])
    end
    distinct = Float64[]
    for γ in sort!(roots)
        0 < γ < 7 && abs(γ - round(γ)) > 1e-13 * max(1, γ) || continue
        (isempty(distinct) || γ - last(distinct) > 1e-11) && push!(distinct, γ)
    end
    return distinct
end

# One spectrum per congruence class within a mesh.
function _cone_density_powers!(classes, arcs)
    j = findfirst(t -> _congruent_cones(arcs, t[1]), classes)
    j === nothing || return classes[j][2]
    p = _cone_exponents(arcs) .- 1
    push!(classes, (arcs, p))
    return p
end

function _vertex_density_powers(g, quads)
    fans = Dict{NTuple{3, Float64}, Vector{Int}}()
    for (k, q) in enumerate(quads)
        # A reflection can leave -0.0 at a point shared by two bodies.
        push!(get!(Vector{Int}, fans, q.c .+ 0.0), k)
    end
    classes = Tuple{Vector{_ConeArc}, Vector{Float64}}[]
    powers = Dict{NTuple{3, Float64}, Vector{Float64}}()
    for ks in values(fans)
        p = _cone_density_powers!(classes, _vertex_cone(g, quads, ks))
        for k in ks
            powers[quads[k].c] = p
        end
    end
    return powers
end
