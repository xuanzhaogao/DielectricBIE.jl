# Adaptation of RCIP.jl's 1D Mellin pencil (Hua, Lai, Xie & Zhang,
# arXiv:2610.35664, §4). The link of the vertex on the unit sphere is a network
# of spherical arcs. Potential exponents γ are zeros of I + 2 diag(λ) Kγ,
# Kγ(x,y) = (x⋅n_y) P'γ(-x⋅y) / (4 sin πγ). Transposition gives the same
# exponents for the single-layer density r^(γ-1).

struct _ConeArc
    a::SVector{3, Float64}
    b::SVector{3, Float64}
    n::SVector{3, Float64}
    length::Float64
    λ::Float64
    curve::Union{Nothing, Function}  # offset and normal at distance δ from either end
    closed::Bool
end
_ConeArc(a, b, n, l, λ) = _ConeArc(a, b, n, l, λ, nothing, false)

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

# For open curved arcs use Kress's polynomial grading. The cubic keeps
# ds/dτ = 2 at the midpoint even at high grading order. Directly raising
# τ and 1-τ to p starves the middle of nodes for the oscillatory modes.
function _cone_node(arc, j, M, p, curved)
    left = 2j <= M
    v = left ? arc.a : arc.b
    τ = min(j, M - j) / M
    if arc.closed
        f, w = τ, arc.length / M
    elseif curved
        z = 2τ - 1
        u = (1/2 - 1/p) * z^3 + z/p + 1/2
        du = 6(1/2 - 1/p) * z^2 + 2/p
        f = u^p / (u^p + (1 - u)^p)
        w = arc.length * p * f * (1 - f) * du / (M * u * (1 - u))
    else
        f = τ^p / (τ^p + (1 - τ)^p)
        w = arc.length * p * f * (1 - f) / (M * τ * (1 - τ))
    end
    δ = arc.length * f
    if isnothing(arc.curve)
        n = arc.n
        t = cross(n, v)
        r = (-2sin(δ / 2)^2) * v + (left ? sin(δ) : -sin(δ)) * t
    else
        r, n = arc.curve(δ, left)::Tuple{SVector{3,Float64}, SVector{3,Float64}}
    end
    return (; v, r, x = v + r, n, w)
end

_cone_diff(x, y) = x.v == y.v ? x.r - y.r : x.x - y.x

# Integral of x⋅n/(1-x⋅y). Stereographic projection from z = -x
# gives twice the change of argument plus the smooth integral with x
# replaced by z. Move the projection pole if the arc approaches -x.
# At a self node use both limiting tangents, excluding the π jump.
function _cone_constant(nodes, I, arc, i)
    x = nodes[i]
    z = -x.x
    clearance(b) = min(1 - dot(b, x.x), minimum(j -> 1 - dot(b, nodes[j].x), I))
    if clearance(z) < 0.4
        z = argmax(clearance, [SVector(ntuple(k -> k == d ? s : 0.0, 3)) for d in 1:3 for s in (-1., 1.)])
    end
    project(d) = (1 - dot(z, x.x)) * d + dot(z, d) * (x.x - z)
    angle(a, b) = atan(-dot(z, cross(a, b)), dot(a, b))
    endpoint(v) = project(x.v == v ? -x.r : v - x.x)
    tangent = project(cross(x.n, x.x))
    start = arc.closed ? (i == first(I) ? tangent : project(_cone_diff(nodes[first(I)], x))) : endpoint(arc.a)
    prev = start
    Δ = rem = 0.0
    for j in I
        y = nodes[j]
        rem += y.w * dot(z, y.n) / (1 - dot(z, y.x))
        if j == i
            (!arc.closed || j != first(I)) && (Δ += angle(prev, -tangent))
            prev = tangent
        else
            d = project(_cone_diff(y, x))
            Δ += angle(prev, d)
            prev = d
        end
    end
    stop = arc.closed ? (i == first(I) ? -tangent : start) : endpoint(arc.b)
    return 2(Δ + angle(prev, stop)) + rem
end

# Product rule minus trapezoid for log(4sin²(π(τ-τ'))), relative to 1/M.
# The diagonal log coefficient vanishes because x⋅n_y = O(|x-y|²).
function _cone_kress(M)
    return [-2sum(cospi(2l*k/M) / k for k in 1:(M-1)÷2) -
            (iseven(M) ? 2(-1)^l / M : 0.0) - log(4sinpi(l/M)^2) for l in 1:M-1]
end

function _cone_pencil(arcs, N)
    curved = any(a -> !isnothing(a.curve), arcs)
    counts = [curved ? N : max(N, round(Int, 2N * a.length / π)) for a in arcs]
    ends = cumsum([M - !a.closed for (a, M) in zip(arcs, counts)])
    block(k) = ends[k] - counts[k] + 2 - arcs[k].closed:ends[k]
    p = curved ? 8.0 : 0.9sqrt(N)
    nodes = [_cone_node(a, j, counts[i], p, curved) for (i, a) in enumerate(arcs)
             for j in Int(!a.closed):counts[i]-1]
    n = length(nodes)
    h = zeros(n, n)
    diag = ones(n)
    logweights = curved ? _cone_kress(N) : Float64[]
    logs = Tuple{Int,Float64}[]
    # P'γ depends only on q = (1 - x⋅y)/2. Tabulate distinct arguments
    # once: q is symmetric and many arc pairs have identical geometry.
    ids = zeros(Int, n, n)
    index = Dict{Float64, Int}()
    qs = Float64[]
    for (s, src) in enumerate(arcs), (t, trg) in enumerate(arcs)
        flat = isnothing(src.curve)
        flat && isnothing(trg.curve) && norm(cross(src.n, trg.n)) <= 64eps() && continue
        sn, cs = sincos(src.length / 2)
        mid = cs * src.a + sn * cross(src.n, src.a)
        for i in block(t)
            x = nodes[i]
            at_end = x.v == src.a || x.v == src.b
            a = dot(at_end ? x.r : x.x, src.n)
            if flat
                iszero(a) && continue
                # Exact integral over a great circle by tangent half-angle
                # substitution. At either end v⋅mid = cos(L/2).
                d = at_end ? -dot(x.r, mid) : cs - dot(x.x, mid)
                diag[i] += trg.λ / π * atan(a * sn, d)
            else
                diag[i] += trg.λ / (2π) * _cone_constant(nodes, block(s), src, i)
            end
            for j in block(s)
                i == j && continue
                y = nodes[j]
                r = _cone_diff(x, y)
                q = dot(r, r) / 4
                ids[i, j] = get!(index, q) do
                    push!(qs, q)
                    length(qs)
                end
                h[i, j] = trg.λ * y.w * (flat ? a : dot(r, y.n)) / 2
                diag[i] -= h[i, j] / (2π * q)
                # The continuation of the log coefficient is singular
                # at the antipode. Taper it away from the diagonal.
                if s == t && q < 1
                    taper = q < 0.5 ? 1.0 : exp(-((q - 0.5) / (1 - q))^8)
                    push!(logs, (i + (j-1)*n, taper * logweights[abs(i-j)]))
                end
            end
        end
    end
    return (; ids, qs, h, diag, logs, nodes, curved, conductor = curved && all(a -> a.λ == 1, arcs))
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
    @inbounds for (k, w) in P.logs
        q = P.qs[P.ids[k]]
        A[k] -= P.h[k] * w * L.s / π * _mellin_derivative(L, 1 - q)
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
    # Two roots can have the same angular eigenvector (e.g. interior
    # Neumann and exterior Dirichlet modes of a conductor). Stack a
    # second moment row and column to separate their residues.
    if P.curved
        A2, A3 = zero(V), zero(V)
    end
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
        if P.curved
            A2 .+= real.((2dz^3 / nq) .* X)
            A3 .+= real.((2dz^4 / nq) .* X)
        end
    end
    if P.curved
        A0, A1 = [A0 A1; A1 A2], [A1 A2; A2 A3]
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
            if P.conductor
                u = F \ b
                _exterior_field(P, x, u) || return NaN
            end
            return x - step
        end
        a, fa, x = x, fx, x - step
    end
    return NaN
end

# A conductor pencil also vanishes at interior Neumann eigenvalues.
# Their double layer is identically zero in the exterior. Probe it away
# from the boundary at several directions on the normal side.
function _exterior_field(P, γ, u)
    L = _mellin_series(γ)
    for i in 1:max(1, length(u) ÷ 16):length(u)
        y = P.nodes[i]
        x = normalize(y.x + 0.5y.n)
        field = 0.0
        for (j, a) in enumerate(P.nodes)
            q = sum(abs2, x - a.x) / 4
            field += dot(x, a.n) * a.w * _mellin_derivative(L, q) * u[j]
        end
        abs(field) > 1e-6 * norm(u, Inf) && return true
    end
    return false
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
