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
        (i, j, _ConeArc(a, b, normalize(n), atan(norm(n), dot(a, b)), abs(λ)))
    end
    return _merge_cone(g, pieces)
end

# Inward derivative across the collapsed side, normalized before taking
# its angular derivative. The surface normal itself is undefined at r=0.
function _pole_direction(f, s, t)
    ray(r) = s <= 2 ? f(s == 1 ? r : 1 - r, t) : f(t, s == 3 ? r : 1 - r)
    return normalize(SVector(_map_derivative(ray, zero(t))))
end

# Parameterize each piece by spherical arclength so that a chart change
# cannot introduce a speed jump into the periodic trapezoid rule.
function _pole_arc(y, a, b, λ)
    dy(t) = SVector(_map_derivative(y, t))
    n = normalize(cross(a, dy(0.0)))
    all(isfinite, n) || throw(ArgumentError("degenerate initial tangent at collapsed side"))
    if all(t -> abs(dot(n, y(t))) < 1e-13, 0:1/16:1)
        θ = atan(dot(n, cross(a, b)), dot(a, b))
        return _ConeArc(a, b, n, θ > 0 ? θ : θ + 2π, λ)
    end
    function integrate(f, t, h)
        x, w = _OFFSET_GL
        return (h / 2) * sum(wi * f(t + (xi + 1) * (h / 2)) for (xi, wi) in zip(x, w))
    end
    speed(t) = norm(dy(t))
    # Invert from the closer end. Keep the last step separate even if
    # the parameter rounds to 1, for offsets below machine precision.
    lengths = [integrate(speed, k / 8, 1 / 8) for k in 0:7]
    L = sum(lengths)
    isfinite(L) && L > 0 || throw(ArgumentError("degenerate tangent fan at collapsed side"))
    function curve(δ, left)
        base = left ? a : b
        if δ > L / 2
            δ, left = L - δ, !left
        end
        h = left ? 1 / 8 : -1 / 8
        t = left ? 0.0 : 1.0
        k = left ? 1 : 8
        d = δ
        while d > lengths[k]
            d -= lengths[k]
            k += left ? 1 : -1
            t += h
        end
        step = h * d / lengths[k]
        for _ in 1:10
            e = (integrate(speed, t, step) - copysign(d, h)) / speed(t + step)
            step = clamp(step - e, min(0.0, h), max(0.0, h))
            abs(e) <= 2eps() * abs(step) && break
        end
        x = y(t + step)
        r = δ < 1e-4 && k == (left ? 1 : 8) ? integrate(dy, t, step) + ((left ? a : b) - base) : x - base
        return r, normalize(cross(x, dy(t + step)))
    end
    return _ConeArc(a, b, n, L, λ, curve, false)
end

function _arc_offset(arc, δ, left)
    if arc.curve !== nothing
        return arc.curve(δ, left)::Tuple{SVector{3, Float64}, SVector{3, Float64}}
    end
    v = left ? arc.a : arc.b
    r = (-2sin(δ / 2)^2) * v + (left ? sin(δ) : -sin(δ)) * cross(arc.n, v)
    return r, arc.n
end

function _join_arcs(chain, closed)
    a, b = first(chain).a, last(chain).b
    n, λ = first(chain).n, first(chain).λ
    L = sum(t -> t.length, chain)
    if all(t -> isnothing(t.curve), chain)
        return _ConeArc(a, b, n, L, λ)
    end
    function curve(δ, left)
        for arc in (left ? chain : Iterators.reverse(chain))
            if δ <= arc.length
                r, normal = _arc_offset(arc, δ, left)
                return r + (left ? arc.a - a : arc.b - b), normal
            end
            δ -= arc.length
        end
        error("Distance outside cone arc")
    end
    return _ConeArc(a, b, n, L, λ, curve, closed)
end

# Follow smooth seams from each genuine edge, then any remaining
# cycles. A smooth sheet contributes a full great circle and no powers.
function _merge_cone(g, pieces)
    seams = Dict(i => k for (k, (i, _, _)) in enumerate(pieces) if g.curves[i].smooth)
    seen = falses(length(pieces))
    arcs = _ConeArc[]
    for closed in (false, true), k in eachindex(pieces)
        (seen[k] || haskey(seams, pieces[k][1]) != closed) && continue
        chain = _ConeArc[]
        l = k
        while !seen[l]
            seen[l] = true
            _, j, arc = pieces[l]
            push!(chain, arc)
            haskey(seams, j) || break
            l = seams[j]
        end
        arc = _join_arcs(chain, closed)
        closed && isnothing(arc.curve) && continue
        push!(arcs, arc)
    end
    return arcs
end

function _vertex_cone(g, v::CurvedVertex)
    dirs = Dict{Int, SVector{3, Float64}}()
    pieces = Tuple{Int, Int, _ConeArc}[]
    for (k, su, sv) in v.corners
        p = g.patches[k]
        λ = -0.5 / dielectric_tau(p.eps_in, p.eps_out)
        i, j = g.side_curve[sv, k], g.side_curve[su, k]
        xu, xv, _, _ = patch_frame(p, su - 1.0, sv - 3.0)
        a = get!(dirs, i, normalize(SVector(xu)) * (su == 1 ? 1 : -1))
        b = get!(dirs, j, normalize(SVector(xv)) * (sv == 3 ? 1 : -1))
        if p.flip ⊻ (λ < 0) ⊻ (su == 2) ⊻ (sv == 4)
            i, j, a, b = j, i, b, a
        end
        n = cross(a, b)
        push!(pieces, (i, j, _ConeArc(a, b, normalize(n), atan(norm(n), dot(a, b)), abs(λ))))
    end
    for (k, s) in v.sides
        p = g.patches[k]
        λ = -0.5 / dielectric_tau(p.eps_in, p.eps_out)
        rev = p.flip ⊻ (λ < 0) ⊻ (s == 2 || s == 3)
        lo = s <= 2 ? 3 : 1
        i, j = g.side_curve[lo + rev, k], g.side_curve[lo + !rev, k]
        y = t -> _pole_direction(p.map, s, rev ? 1 - t : t)
        a, b = get!(dirs, i, y(0.0)), get!(dirs, j, y(1.0))
        push!(pieces, (i, j, _pole_arc(y, a, b, abs(λ))))
    end
    return _merge_cone(g, pieces)
end

function _vertex_density_powers(g::CurvedGeometry)
    classes = Tuple{Vector{_ConeArc}, Vector{Float64}}[]
    return Dict(v.position => _cone_density_powers!(classes, _vertex_cone(g, v)) for v in g.vertices)
end

# Match one arc to every possible image. A reflection maps the start of
# each arc to the end of its image and reverses the tangent.
function _congruent_cones(a, b)
    length(a) == length(b) || return false
    isempty(a) && return true
    same(x, y) = x.closed == y.closed && isnothing(x.curve) == isnothing(y.curve) &&
                 abs(x.length - y.length) < 1e-12 && isapprox(x.λ, y.λ; rtol = 1e-14)
    frame(v, n) = hcat(v, cross(n, v), n)
    x = first(a)
    for y in b, hand in (1, -1)
        same(x, y) || continue
        start(t) = hand == 1 ? t.a : t.b
        normal(t) = hand == 1 || isnothing(t.curve) ? t.n : last(_arc_offset(t, 0.0, false))
        Q = frame(start(y), normal(y)) * Diagonal(SVector(1, hand, 1)) * frame(x.a, x.n)'
        function matches(u, v)
            same(u, v) && norm(Q * u.a - start(v)) < 1e-12 && norm(Q * u.n - normal(v)) < 1e-12 || return false
            isnothing(u.curve) && return true
            return all(1:31) do k
                r, n = _arc_offset(u, u.length * k / 32, true)
                s, m = _arc_offset(v, v.length * k / 32, hand == 1)
                norm(Q * r - s) < 1e-12 && norm(Q * n - m) < 1e-12
            end
        end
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
    r, n = _arc_offset(arc, δ, left)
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
    return [-2sum(cospi(2l * k / M) / k for k in 1:(M - 1)÷2) -
            (iseven(M) ? 2(-1)^l / M : 0.0) - log(4sinpi(l/M)^2) for l in 1:M-1]
end

function _cone_pencil(arcs, N)
    curved = any(a -> !isnothing(a.curve), arcs)
    # Keep the original grid (at least N intervals per quadrant of
    # long arcs) and analytic constant subtraction on polyhedral links.
    counts = [curved ? N : max(N, round(Int, 2N * a.length / π)) for a in arcs]
    # Graded rules omit both endpoints. Periodic rules include the start.
    sizes = [a.closed ? M : M - 1 for (a, M) in zip(arcs, counts)]
    ends = cumsum(sizes)
    block(k) = ends[k] - sizes[k] + 1:ends[k]
    p = curved ? 8.0 : 0.9sqrt(N)
    nodes = [_cone_node(a, j, counts[i], p, curved) for (i, a) in enumerate(arcs)
             for j in Int(!a.closed):counts[i]-1]
    n = length(nodes)
    h = zeros(n, n)
    diag = ones(n)
    logweights = curved ? _cone_kress(N) : Float64[]
    logs = Tuple{Int, Float64}[]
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
                s == t && push!(logs, (i + (j - 1) * n, logweights[abs(i - j)]))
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
        # The log coefficient is F′(-γ,1+γ;1;q)/(2π). Use its Taylor
        # polynomial globally so the split stays regular at antipodes.
        # The discarded log term is O(q^13 log q) including x⋅n_y.
        v = zero(γ)
        for j in 13:-1:2
            v = v * q + (j - 1) * L.c[j]
        end
        A[k] += P.h[k] * w * v / (2π)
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
        u = F \ b
        fx = inv(dot(c, u))
        fx == fa && return NaN
        step = fx * (x - a) / (fx - fa)
        # A small step alone can also mean stagnation near a pole. Allow
        # for the relative roundoff in the distance to the nearest integer.
        if abs(step) <= tol && abs(fx) <= sqrt(eps()) + eps(x) / abs(x - round(x))
            P.conductor && !_exterior_field(P, x, u) && return NaN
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
