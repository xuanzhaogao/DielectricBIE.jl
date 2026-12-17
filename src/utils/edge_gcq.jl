# Edge singularity powers and the weighted generalized Chebyshev quadrature
# (GCQ) rule for panels touching a dielectric edge.
#
# Near an edge the single-layer density behaves like σ ~ Σ_k c_k s^{p_k}, where
# s is the distance to the edge and p_k = γ_k - 1 with γ_k the roots of the
# wedge transmission determinant `theta_ODE_det` (corner_singularity.jl).
# `edge_gcq_rule` builds nodes and weights on [0,1] that integrate the family
#     { s^{p_k + n} } ∪ { s^n },   n = 0..nsmooth
# (edge terms times smooth factors) to a tolerance. The rule is weighted:
# σ = s^{p_1} v(s) with p_1 = min p_k, and GCQ runs for the v-family in the
# inner product with weight s^{p_1}, which only needs p_1 > -1 (plain L² GCQ
# needs every p > -1/2). The rule is invariant under s -> L s, so one rule
# serves every panel [0, L] touching an edge.

"""
    junction_powers(angles, eps; gmax=20.0, method=:chebyshev, ngrid=200_000)

Potential powers γ ∈ (0, gmax] at a 2D junction of sectors with openings
`angles` (summing to 2π, in angular order) and permittivities `eps`: the roots of
`theta_ODE_det`, a double root (the determinant touching zero, e.g. γ = 2m at a
right-angle corner) returned once. The density powers are `γ .- 1`.

If a sector has zero permittivity, each adjacent positive-permittivity arc
has a Neumann endpoint there. The zero-permittivity arcs contribute their
Dirichlet powers because the layer density also contains the exterior
normal derivative.

Both methods polish the roots on the cells of the grid of `ngrid` equispaced powers
in [1e-3, gmax]: a sign change of det on a cell is bisected, and a local minimum of
|det| without one is a double root or two simple roots inside one cell, told apart by
the sign of det at the extremum. `method = :grid` scans every cell. `method =
:chebyshev` (default) evaluates det only on the cells around the candidate roots of
Chebyshev proxy rootfinding (Boyd, SIAM Rev. 55 (2013) 375–396): on subintervals of
[1e-3, gmax] of width at most 1, det is interpolated at Chebyshev points, and the real
eigenvalues of the colleague matrix of the interpolant are the candidates. The two
methods polish a root on the same cell, so they return the same roots, bitwise; the
proxy only saves evaluating det on the cells without a root.
"""
function junction_powers(angles::AbstractVector, eps::AbstractVector;
                         gmax::Real = 20.0, method::Symbol = :chebyshev, ngrid::Int = 200_000)
    length(angles) == length(eps) || throw(ArgumentError("angles and eps must have equal length"))
    abs(sum(angles) - 2pi) < 1e-12 || throw(ArgumentError("angles must sum to 2π"))
    method in (:chebyshev, :grid) || throw(ArgumentError("method must be :chebyshev or :grid, got :$method"))
    # cached (one junction is ~1 ms of determinant evaluations, ~10 ms with :grid, and every mesh call asks for its
    # junctions again). The lock guards the dictionary only: the roots are found outside it, so threads asking for
    # different junctions run in parallel. Two threads asking for the same new junction both compute it (the roots are
    # deterministic) and the first one stored is kept.
    key = (Float64.(angles), Float64.(eps), Float64(gmax), method, ngrid)
    hit = lock(() -> get(JUNCTION_POWERS_CACHE, key, nothing), JUNCTION_POWERS_LOCK)
    hit === nothing || return copy(hit)
    roots = _junction_powers(angles, eps, gmax, method, ngrid)
    return copy(lock(() -> get!(JUNCTION_POWERS_CACHE, key, roots), JUNCTION_POWERS_LOCK))
end

const JUNCTION_POWERS_CACHE = Dict{Tuple{Vector{Float64}, Vector{Float64}, Float64, Symbol, Int}, Vector{Float64}}()
const JUNCTION_POWERS_LOCK = ReentrantLock()

function _junction_powers(angles, eps, gmax, method, ngrid)
    gs = range(1e-3, gmax, length = ngrid)
    any(iszero, eps) && return _zero_sector_powers(angles, eps, gs, method)
    f = ThetaODEDet(angles[1:end-1], eps)      # theta_ODE_det(angles[1:end-1], eps, ·) without allocations
    method === :grid && return _grid_roots(f, gs)
    return _chebyshev_roots(f, gs)
end

function _arc_powers(angle, gmax, mixed)
    step = pi / angle
    offset = mixed ? 0.5 : 0.0
    return [(k - offset) * step for k in 1:floor(Int, gmax / step + offset)]
end

function _zero_sector_powers(angles, eps, gs, method)
    n = length(eps)
    start = findfirst(i -> !iszero(eps[i]) && iszero(eps[mod1(i - 1, n)]), 1:n)
    start === nothing && return Float64[]
    a, e = circshift(angles, 1 - start), circshift(eps, 1 - start)
    roots = Float64[]
    i = 1
    while i <= n
        if isinf(e[i])
            i += 1
            continue
        end
        j = i + 1
        if iszero(e[i])
            while j <= n && iszero(e[j])
                j += 1
            end
            append!(roots, _arc_powers(sum(a[i:j-1]), last(gs), false))
        else
            while j <= n && isfinite(e[j]) && !iszero(e[j])
                j += 1
            end
            left_neumann = iszero(e[mod1(i - 1, n)])
            right_neumann = iszero(e[mod1(j, n)])
            arc = i:j-1
            if length(arc) == 1
                append!(roots, _arc_powers(a[i], last(gs), left_neumann != right_neumann))
            else
                opening = a[arc]
                permittivity = e[arc] ./ maximum(e[arc])
                function end_value(g)
                    # The state (u, ε u′/γ) is continuous across the whole positive arc.
                    u, flux = left_neumann ? (1.0, 0.0) : (0.0, 1.0)
                    for (angle, eps) in zip(opening, permittivity)
                        s, c = sincos(g * angle)
                        u, flux = c * u + (s / eps) * flux, c * flux - (eps * s) * u
                    end
                    return right_neumann ? flux : u
                end
                append!(roots, method === :grid ? _grid_roots(end_value, gs) : _chebyshev_roots(end_value, gs))
            end
        end
        i = j
    end
    distinct = Float64[]
    for g in sort!(roots)
        (isempty(distinct) || g - last(distinct) > 1e-10) && push!(distinct, g)
    end
    return distinct
end

# Chebyshev proxy rootfinding (Boyd 2013) for f on the grid gs. f = theta_ODE_det is entire in γ, with frequencies at
# most the total opening 2π, so on a subinterval of width ≤ 1 its Chebyshev coefficients fall to rounding by degree
# ~30 (those of e^{2πiγ} are Bessel values J_k(π)), and the coefficients beyond are the noise floor of det, at which the
# expansion is truncated. The angular problem is self-adjoint in γ² with positive weights ε_j, so every root of f is
# real: an eigenvalue of the colleague matrix near the real axis is a real root (a double root gives a pair ~1e-8
# apart, or a complex pair, ~1e-6 apart at the noise floor of high contrast), and the others lie far from the interval.
# Each candidate is then polished by `_grid_roots` on the cells of gs within two cells of it (overlapping windows
# merged): the same cells, hence the same brackets and bitwise the same roots, as `_grid_roots` on all of gs. (Windows
# centred on the candidates instead gave roots that moved in the last bits with the order of the sectors, as the
# candidates do: 18 or 18 + 7e-15 for the double root of a cube edge, which changed its GCQ rule.)
function _chebyshev_roots(f, gs::AbstractRange; n::Int = 48)
    lo, hi = Float64(first(gs)), Float64(last(gs))
    xk = [cos(pi * j / n) for j in 0:n]                         # Chebyshev points of the second kind on [-1, 1]
    Tkj = [cos(pi * k * j / n) for k in 0:n, j in 0:n]          # T_k(x_j)
    wj = [j == 0 || j == n ? 0.5 : 1.0 for j in 0:n]
    cands = Float64[]
    fscale = 0.0
    nsub = max(1, ceil(Int, hi - lo))
    stack = [(lo + (hi - lo) * (i - 1) / nsub, lo + (hi - lo) * i / nsub) for i in 1:nsub]
    while !isempty(stack)
        a, b = pop!(stack)
        v = [f((a + b) / 2 + (b - a) / 2 * x) for x in xk]
        fscale = max(fscale, maximum(abs, v))
        c = (2 / n) .* (Tkj * (wj .* v))                        # p(x) = Σ_k c_k T_k(x) interpolates v at xk
        c[1] /= 2; c[end] /= 2
        cmax = maximum(abs, c)
        cmax == 0 && continue
        # The trailing coefficients are the noise floor of det, not a resolution limit: at high contrast det cancels
        # (a ratio of 3e-7 gives a floor of ~1e-12 cmax), and halving the subinterval cannot lower it. Only a tail
        # far above any such floor (never seen; f is resolved by degree ~30) halves the subinterval, down to 1/16.
        tail = maximum(abs, @view c[end-7:end])
        if tail > 1e-8 * cmax && b - a > 1 / 16
            push!(stack, (a, (a + b) / 2), ((a + b) / 2, b))
            continue
        end
        d = findlast(ck -> abs(ck) > 10 * tail + 1e-15 * cmax, c)  # drop the coefficients at the noise floor
        for z in _colleague_eigvals(@view c[1:d])
            abs(imag(z)) < 1e-4 && abs(real(z)) <= 1 + 1e-8 &&
                push!(cands, clamp((a + b) / 2 + (b - a) / 2 * real(z), lo, hi))
        end
    end
    sort!(cands)
    h = Float64(step(gs))
    wins = UnitRange{Int}[]                                     # index windows of gs, two cells around each candidate
    for c in cands
        k = clamp(round(Int, (c - lo) / h) + 1, 1, length(gs))
        r = max(1, k - 2):min(length(gs), k + 2)
        if !isempty(wins) && first(r) <= last(wins[end]) + 1
            wins[end] = first(wins[end]):max(last(wins[end]), last(r))
        else
            push!(wins, r)
        end
    end
    roots = Float64[]
    for w in wins
        append!(roots, _grid_roots(f, [gs[i] for i in w]; fscale0 = fscale))
    end
    return sort!(roots)
end

# Roots of Σ_{k=0}^{d} c_k T_k(x), c = (c_0, …, c_d) with c_d ≠ 0, as the eigenvalues of the colleague matrix: from
# x T_0 = T_1 and x T_k = (T_{k-1} + T_{k+1}) / 2, with T_d eliminated by the polynomial (Boyd 2013, Sec. 4).
function _colleague_eigvals(c::AbstractVector)
    d = length(c) - 1
    d <= 0 && return ComplexF64[]
    d == 1 && return ComplexF64[-c[1] / c[2]]
    A = zeros(d, d)
    A[1, 2] = 1.0
    for k in 2:d-1
        A[k, k-1] = 0.5
        A[k, k+1] = 0.5
    end
    A[d, d-1] = 0.5
    for k in 1:d
        A[d, k] -= c[k] / (2 * c[d+1])
    end
    return complex.(eigvals(A))
end

# Roots of f on the grid gs: sign changes are bisected, and local minima of |f| without a sign change are told apart
# (below). `fscale0` is a lower bound for the scale of f (the window grids of `_chebyshev_roots` pass the scale of f on
# the whole interval); with fscale0 = 0 this is the earlier `:grid` root finder unchanged.
function _grid_roots(f, gs; fscale0::Float64 = 0.0)
    # One pass over the grid with three det values at a time, keeping the cells with a sign change, the candidate
    # double roots (below) and fscale. (Storing the ngrid values, 1.6 MB per junction, made threaded calls wait on
    # each other in garbage collection.)
    fscale = fscale0
    changes = Int[]                        # i: det changes sign on [gs[i], gs[i+1]]
    minima = Tuple{Int, Float64}[]         # (i, det(gs[i])): local minimum of |det|, same sign at gs[i±1]
    fm2 = fm1 = NaN                        # det at gs[i-2], gs[i-1]
    for i in eachindex(gs)
        fi = f(gs[i])
        fscale = max(fscale, abs(fi))
        i >= 2 && fm1 * fi < 0 && push!(changes, i - 1)
        i >= 3 && abs(fm1) < abs(fm2) && abs(fm1) < abs(fi) && fm2 * fm1 > 0 && fm1 * fi > 0 &&
            push!(minima, (i - 1, fm1))
        fm2, fm1 = fm1, fi
    end
    roots = Float64[]
    bisect(F, a, b) = begin
        fa = F(a)
        for _ in 1:200
            m = (a + b) / 2; fm = F(m)
            (fm == 0 || b - a < 4 * Base.eps(m)) && return m
            fa * fm < 0 ? (b = m) : (a = m; fa = fm)
        end
        return (a + b) / 2
    end
    for i in changes
        push!(roots, bisect(f, gs[i], gs[i+1]))
    end
    # A local minimum of |det| without a sign change on the grid is either a double
    # root or two simple roots inside one grid cell (e.g. γ1 ≈ 1 at low contrast,
    # where γ1 and 2 - γ1 nearly coincide). The extremum g0 tells them apart: if det
    # changes sign there, bracket one root on each side of it. Rounding at true
    # double roots is ~1e-30 fscale, far below the 1e-20 threshold.
    h = 1e-6
    df = g -> (f(g + h) - f(g - h)) / 2h
    for (i, fi) in minima
        if df(gs[i-1]) * df(gs[i+1]) < 0
            g0 = bisect(df, gs[i-1], gs[i+1])
            f0 = f(g0)
            if f0 * fi < 0 && abs(f0) > 1e-20 * fscale
                append!(roots, (bisect(f, gs[i-1], g0), bisect(f, g0, gs[i+1])))
            elseif abs(f0) < 1e-10 * fscale && all(abs.(roots .- g0) .> 1e-8)
                push!(roots, g0)
            end
        end
    end
    return sort(roots)
end

"""
    edge_density_powers(eps_in, eps_out; angle=π/2, gmax=20.0)

Density powers p_k = γ_k - 1 at the edge of a dielectric wedge of opening
`angle` (permittivity `eps_in`) in a medium `eps_out`. A perfect conductor is
`eps_in = Inf` (or `eps_out = Inf` for a conducting exterior): the potential then
satisfies a Dirichlet condition on the other sector, of opening β, and
γ_k = kπ/β, which is also the limit of the dielectric roots as the contrast → ∞
(for a right angle: p = -1/3, 1/3, 1, 5/3, ...).
"""
function edge_density_powers(eps_in::Real, eps_out::Real; angle::Real = pi / 2, gmax::Real = 20.0)
    isinf(eps_in) && isinf(eps_out) && throw(ArgumentError("eps_in and eps_out cannot both be infinite"))
    if isinf(eps_in) || isinf(eps_out)
        β = isinf(eps_in) ? 2pi - angle : angle                  # opening of the dielectric sector
        return [k * pi / β - 1 for k in 1:floor(Int, gmax * β / pi)]
    end
    return junction_powers([2pi - angle, angle], [Float64(eps_out), Float64(eps_in)]; gmax) .- 1
end

"""
    EdgeGCQRule

Weighted GCQ rule on [0,1] and the data to interpolate in its span:
- `x, w`    : nodes and weights acting on density values (∫₀¹ σ ≈ Σ w_j σ(x_j))
- `pw`      : weight power p_1 (σ = x^pw v)
- `segs, z0, wz` : fine grid (segments with 14-point Gauss-Legendre on [-1,1])
- `P`       : (n_fine × n) matrix, σ node values -> fine-node values of v
- `pows`    : exponents of the integrated family
"""
struct EdgeGCQRule
    x::Vector{Float64}
    w::Vector{Float64}
    pw::Float64
    segs::Vector{Tuple{Float64, Float64}}
    z0::Vector{Float64}
    wz::Vector{Float64}
    P::Matrix{Float64}
    pows::Vector{Float64}
    tol::Float64
end

Base.show(io::IO, r::EdgeGCQRule) =
    print(io, "EdgeGCQRule with $(length(r.x)) nodes (tol $(r.tol), weight x^$(round(r.pw, digits = 4)))")

"""
    edge_gcq_rule(dpows; tol=1e-10, nsmooth=20, qmax=nothing, ninterp=14, integers=true)
    edge_gcq_rule(eps_in, eps_out; angle=π/2, tol=1e-10, nsmooth=20, qmax=nothing, ninterp=14, integers=true)

Weighted GCQ rule for the density powers `dpows` (several contrasts may be
combined with `vcat`). The family is {s^{p_k + n}} ∪ {s^n}, n = 0..nsmooth; with
`qmax` given it is instead every such exponent up to `qmax` (n as large as
needed), so `dpows` (the powers up to some gmax) choose the classes and `qmax`
alone sets the size. `integers = false` leaves out the chain {s^n}: the density at an edge holds the powers p_k + 2j
only (the total potential has no integer-power part with a normal-derivative jump), and the kernel's smooth factor
makes them p_k + n, so unless some p_k is an integer the chain serves smooth data alone. The RHS refinement then
tests the RHS by Gauss-Legendre interpolation across the rule (`_rhs_test_rule`), not in its span. It saves a node or
two but is not more accurate per unknown, so it is not the default. Study 109 of dielectric_edge_singularity: a
regular tetrahedron (ε = 10, no integer power, a charge 0.02 from an edge, tol 1e-12), 28 nodes against 29, the
same potentials near the charge and ~3× larger far-field errors (4e-12 against 1e-12) on the same meshes; a cube
(ε = 10, a charge inside, nlev ≤ 3), the Gauss-law charge 1.5-2× less accurate at tol 1e-6 and 1e-10 with ~5% fewer
unknowns, 10-100× at tol 1e-3. Such a rule integrates smooth functions alone (no density factor) only approximately:
Σ w - 1 ≈ 1e-7 at tol 1e-12, ~1e-5 at tol 1e-6. Steps: fine grid for the weighted family, SVD of the weighted sample
matrix (rank at `tol`), column-pivoted QR for the nodes, transposed Vandermonde solve for the weights.

Fine grid (`grid`):
- `:graded` (default): dyadic segments [2^-k, 2^-k+1], k = 1..K, with 14-point
  Gauss-Legendre, and [0, 2^-K] with Gauss-Jacobi for the weight s^p1, so the
  weight is integrated exactly and p1 may approach -1 (checkerboard edges at high
  contrast). K is set so that the non-polynomial part of the family carries less
  than tol/10 on [0, 2^-K]: K ≈ log2(10/tol) / (1 + p1 + c), c the smallest
  non-integer exponent of v = σ/s^p1; a family needing K > 1000 (2^-K below the
  floating-point range) is refused.
- `:adaptive`: adaptive Gauss-Kronrod on s^p1 · family (fails for p1 ≲ -0.95).
In both, the interpolation matrix `P` gives v at the 14-point Gauss-Legendre
nodes of every fine segment (`segs`, `z0`). With `floor` > 0 the nodes are chosen
among the fine points s ≥ floor only (the fine grid still resolves the family below).

`ninterp` sets the points per fine segment of the interpolant (the near-field density representation, degree
`ninterp - 1` per segment); the nodes, weights and retained subspace do not depend on it. The default 14 is the
construction above. Otherwise P samples the retained-space global interpolant (`GCQGlobalInterp`) at the
`ninterp`-point Gauss-Legendre nodes of every segment, in 128-bit arithmetic (~9 s for 840 exponents at 28 points).
Measured against the continuous interpolant (study 62, regularized density relative to its maximum, tol 1e-12):
- members of the trained family: 14 points leave ~1e-12 (one power) to ~2e-11 (a 40-power family), and more at a lower
  tol (~5e-11 at 1e-8, ~6e-10 at 1e-4); 20 points ~1e-15 to ~2e-13; 28 points ~1e-14;
- data outside the family (solved corner densities) and the cardinal functions of large families need more points.
  A 40-power family's cardinal functions are resolved to ~8e-3 at 20 points, ~2e-9 at 28 and ~1e-14 at 36.

Family accuracy (studies 67, 73):
- `grid_tol` (default `nothing`: the bare dyadic grid above; `density_tol / 10` with `density_tol`): before the SVD,
  halve the positive graded cells until every original regularized component f_j = s^q_j (maximum 1 on [0, 1]) is
  interpolated by the cell's 14-point polynomial to `grid_tol` at 33 Chebyshev points (an ArgumentError when 16
  halvings do not suffice). The bare dyadic grid leaves up to 7.5e-5 on an octahedron edge's 840-component family, and
  its weighted inner product then misjudges weak singular directions. `grid_tol = tol` is `polyhedron_mesh`'s default
  (the whole construction in Float64; study 73: the PEC capacitance of the cube to ~3e-15 at tol 1e-12, with
  `GCQNearQuad` with planar admission); the other meshes keep the bare grid (their tests were tuned on it).
- `density_tol` (`grid = :graded`; sets `grid_tol = density_tol / 10` unless given): instead of the singular-value
  rank at `tol`, the smallest rank r (from it up to `rank_max`, default 16 more, and at most the numerical rank
  σ_r > 10 eps σ_1) such that, within the selected-node range, the rule's own evaluator (`ninterp`-point Lagrange per
  fine cell through its P) and the retained global model both reconstruct every original component from its exact
  nodal values to `density_tol / 4` at 43 points per cell, the model's Lebesgue constant there is at most
  `lebesgue_max` (100) and the negative share of the regularized weights, Σ|W_i < 0| / Σ|W_i|, is at most
  `negative_weight_max` (1e-4: the stability factor Σ|W| / |ΣW| stays below 1.0002). Ranks between the
  singular-value rank and the certified one often have sign-alternating weights (shares 1e-3 to 3e-2) or Lebesgue
  constants near 200. The check is sampled in Float64 (agrees with 128-bit evaluation to 2-3 digits down to 1e-13; a
  gate below 1e-14 is not certified), not a proven bound, on the node range only. Errors on all positive cells and the
  pointwise error on the terminal element (s < 2^-K, where the evaluator's polynomial misses s^q by 1e-5 to 1e-2 of
  the component's maximum; its weighted contribution is small) are measured and reported, not certified. Without a
  passing rank the rank of smallest error (within the limits if any rank is) is kept, marked uncertified.
  `gcq_certificate(rule)` returns the record. With `grid_tol` the singular-value rank leaves ~1e-10 on the
  840-component family; `density_tol = 1e-12` takes rank 34 (the numerical rank) for ~1e-13, at a Lebesgue constant
  52 (14 at the singular-value rank) and a negative weight share 2.4e-6.
"""
function edge_gcq_rule(dpows::AbstractVector; tol::Real = 1e-10, nsmooth::Int = 20,
                       qmax::Union{Nothing, Real} = nothing, grid::Symbol = :graded, floor::Real = 0.0,
                       ninterp::Int = 14, grid_tol::Union{Nothing, Real} = nothing,
                       density_tol::Union{Nothing, Real} = nothing, rank_max::Union{Nothing, Int} = nothing,
                       lebesgue_max::Real = 100.0, negative_weight_max::Real = 1e-4, integers::Bool = true)
    ninterp >= 2 || throw(ArgumentError("ninterp must be at least 2, got $ninterp"))
    grid_tol === nothing || grid_tol > 0 || throw(ArgumentError("grid_tol must be positive, got $grid_tol"))
    density_tol === nothing || density_tol > 0 || throw(ArgumentError("density_tol must be positive, got $density_tol"))
    rank_max === nothing || rank_max >= 1 || throw(ArgumentError("rank_max must be at least 1, got $rank_max"))
    density_tol !== nothing && grid != :graded && throw(ArgumentError("density_tol needs grid = :graded"))
    # a certified rank needs a component-resolved training grid (study 67: the default grid leaves 7.5e-5)
    density_tol !== nothing && grid_tol === nothing && (grid_tol = density_tol / 10)
    grid_tol !== nothing && grid != :graded && throw(ArgumentError("grid_tol needs grid = :graded"))
    p1 = minimum(dpows)
    p1 > -1 || throw(ArgumentError("density power $p1 is not integrable"))
    qmax === nothing || (nsmooth = ceil(Int, qmax - p1))
    q = sort(unique(round.(vcat([(p - p1) .+ (0:nsmooth) for p in dpows]...,
                                integers ? collect((0:nsmooth) .- p1) : Float64[]); digits = 12)))
    q = q[q .>= -1e-12]
    qmax === nothing || (q = q[q .+ p1 .<= qmax + 1e-12])
    fs = s -> [s^qi for qi in q]
    z0, w0 = gausslegendre(14)
    gstats = nothing
    if grid == :adaptive
        _, _, segbuf, _ = quadgk_segbuf_count(s -> s^p1 .* fs(s), 0.0, 1.0;
                                              atol = tol / 10, rtol = tol / 10)
        segs = sort([(sg.a, sg.b) for sg in segbuf])
        xq = reduce(vcat, [(a + b) / 2 .+ (b - a) / 2 .* z0 for (a, b) in segs])
        ωq = reduce(vcat, [(b - a) / 2 .* w0 for (a, b) in segs]) .* xq .^ p1
        xi = xq
    elseif grid == :graded
        cs = [c for c in q if abs(c - round(c)) > 1e-9]
        cmin = isempty(cs) ? 1.0 : minimum(cs)
        K = max(20, ceil(Int, log2(10 / tol) / (1 + p1 + cmin)))
        K <= 1000 || throw(ArgumentError("family too singular near s = 0 for Float64 " *
                                         "(needs segments down to 2^-$K)"))
        δ = 2.0^(-K)
        segs = vcat([(0.0, δ)], [(2.0^(-k), 2.0^(-k + 1)) for k in K:-1:1])
        gstats = grid_tol === nothing ? nothing : _gcq_resolve_segments!(segs, q, z0, Float64(grid_tol))
        ngj = max(24, ceil(Int, maximum(q) / 2) + 4)
        tj, wj = gaussjacobi(ngj, 0.0, p1)               # weight (1 + t)^p1 on [-1, 1]
        xq = vcat(δ .* (1 .+ tj) ./ 2,
                  reduce(vcat, [(a + b) / 2 .+ (b - a) / 2 .* z0 for (a, b) in segs[2:end]]))
        ωq = vcat((δ / 2)^(1 + p1) .* wj,
                  reduce(vcat, [(b - a) / 2 .* w0 for (a, b) in segs[2:end]]) .* xq[ngj+1:end] .^ p1)
        xi = reduce(vcat, [(a + b) / 2 .+ (b - a) / 2 .* z0 for (a, b) in segs])
    else
        throw(ArgumentError("grid must be :graded or :adaptive"))
    end
    A = reduce(vcat, [sqrt(ωj) .* fs(xj)' for (xj, ωj) in zip(xq, ωq)])
    # Keep the legacy rank and pivot selection so existing meshes retain their nodes.
    selection = svd(A)
    r = sum(selection.S .> tol * selection.S[1])
    # node candidates: the graded grid's Gauss-Jacobi points integrate the weight on
    # [0, 2^-K] but are not offered as nodes (they would put a node ~1e-17 from the
    # edge, which the near-field and FMM machinery resolves poorly); the smooth factor
    # varies negligibly on [0, 2^-K], so nodes above it carry that mass as well
    cand = grid == :graded ? collect(ngj+1:length(xq)) : collect(eachindex(xq))
    cand = filter(i -> xq[i] >= floor, cand)
    cert = Dict{String, Any}()
    zf, wf = ninterp == 14 ? (z0, w0) : gausslegendre(ninterp)
    if density_tol !== nothing
        r, cert = _gcq_density_rank(selection, q, xq, ωq, cand, segs, zf, wf, r, Float64(density_tol), rank_max,
                                    Float64(lebesgue_max), Float64(negative_weight_max))
    end
    gstats === nothing || merge!(cert, gstats)
    nodeinds = sort(cand[qr(selection.U[cand, 1:r]', ColumnNorm()).p[1:r]])
    x = xq[nodeinds]
    U, V, singular_values = _gcq_training_svd(A, r)
    sw = sqrt.(ωq)
    Is = vec(sum(sw .* U, dims = 1))
    Un = U[nodeinds, :]
    W = sw[nodeinds] .* ldiv!(lu!(transpose(copy(Un))), Is)
    scale = x .^ (-p1)
    gdata = GCQGlobalInterp(q, p1, x, V, singular_values; cert)
    P = if ninterp == 14 && density_tol === nothing
        Fi = reduce(vcat, [fs(xj)' for xj in xi])
        Fn = reduce(vcat, [fs(xj)' for xj in x])
        _gcq_float_density_map(Fi, V, _gcq_ordered_product(Fn, V), scale)
    else
        # Sampling in 128-bit arithmetic preserves the cardinal directions
        # that the Float64 FV/S map misses at density_tol's higher ranks.
        _gcq_sample_global(gdata, reduce(vcat, [(a + b) / 2 .+ (b - a) / 2 .* zf for (a, b) in segs]))
    end
    if density_tol !== nothing
        Fi = reduce(vcat, [fs(xj)' for xj in xi])
        B = V ./ transpose(singular_values)
        fvs_map = _gcq_float_density_map(Fi, B, Un ./ sw[nodeinds], scale)
        wts = W ./ x .^ p1
        cert["min_weight"] = minimum(wts); cert["cond_U_selected"] = cond(Un)
        cert["moment_error"] = maximum(abs(sum(wts .* x .^ (p1 + u)) * (p1 + u + 1) - 1) for u in q)
        cert["fvs_nodal_identity"] = _gcq_nodal_identity(fvs_map, segs, z0, w0, x, p1)
        # The rank-search trace describes the legacy selector. Report and
        # check the retained model and weights of the rule we actually return.
        en, ep, et, Λ = _gcq_model_errors(gdata, segs)
        cert["model_error_node_range"] = en; cert["model_error_positive"] = ep; cert["model_error_terminal"] = et
        cert["lebesgue_node_range"] = Λ
        cert["negative_weight_fraction"] = sum(abs, W[W .< 0]; init = 0.0) / sum(abs, W)
        cert["within_limits"] = Λ <= lebesgue_max && cert["negative_weight_fraction"] <= negative_weight_max
        # the certificate is of the rule's own evaluator (Lagrange per fine cell through this P), measured after the
        # build at the certificate's holdouts; the search above used the Float64 model at the fine nodes
        cert["map"] = "128-bit sampling of the retained model"
        ev, ep, et = _gcq_evaluator_errors(P, segs, zf, wf, q, x, p1)
        cert["evaluator_error_node_range"] = ev; cert["evaluator_error_positive"] = ep; cert["evaluator_error_terminal"] = et
        cert["evaluator"] = "$(length(zf))-point Lagrange per fine cell through P"
        cert["certified"] = cert["certified"] && cert["within_limits"] && max(en, ev) <= cert["gate_1d"]
    end
    rule = EdgeGCQRule(x, W ./ x .^ p1, p1, segs, zf, wf, P, q .+ p1, Float64(tol))
    _gcq_global_register!(P, gdata)
    return rule
end

function _gcq_ordered_product(A, B)
    # The basis can amplify rounding from different BLAS reduction orders.
    product = zeros(size(A, 1), size(B, 2))
    @inbounds for j in axes(B, 2), k in axes(B, 1)
        scale = B[k, j]
        for i in axes(A, 1)
            product[i, j] = muladd(A[i, k], scale, product[i, j])
        end
    end
    return product
end

function _gcq_training_svd(A, rank)
    wide = size(A, 1) < size(A, 2)
    factors = wide ? Matrix(transpose(A)) : copy(A)
    diagonal, off_diagonal, left_coefficients, right_coefficients = _gcq_bidiagonalize!(factors)
    m, n = size(factors)
    left_vectors = Matrix{Float64}(I, n, n)
    right_vectors = Matrix{Float64}(I, n, n)
    LAPACK.bdsqr!('U', diagonal, off_diagonal, right_vectors, left_vectors, zeros(n, 0))
    left = zeros(m, rank)
    left[1:n, :] .= view(left_vectors, :, 1:rank)
    for j in n:-1:1
        _gcq_apply_reflector!(view(left, j:m, :), view(factors, j:m, j), left_coefficients[j])
    end
    right = Matrix(transpose(view(right_vectors, 1:rank, :)))
    for j in n-1:-1:1
        _gcq_apply_reflector!(view(right, j+1:n, :), view(factors, j, j+1:n), right_coefficients[j])
    end
    U, V = wide ? (right, left) : (left, right)
    return U, V, diagonal[1:rank]
end

# Blocked LAPACK reductions can change the retained subspace with the
# BLAS thread count. Reduce the tall factor in a fixed contraction order.
function _gcq_bidiagonalize!(factors)
    m, n = size(factors)
    indices = collect(1:m)
    diagonal, off_diagonal = zeros(n), zeros(n - 1)
    left_coefficients, right_coefficients = zeros(n), zeros(n - 1)
    for j in 1:n
        # The indexed view dispatches reflector! to its generic vector norm.
        left = view(factors, view(indices, j:m), j)
        left_coefficients[j] = LinearAlgebra.reflector!(left)
        diagonal[j] = first(left)
        j == n && break
        _gcq_apply_reflector!(view(factors, j:m, j+1:n), left, left_coefficients[j])
        right = view(factors, j, view(indices, j+1:n))
        right_coefficients[j] = LinearAlgebra.reflector!(right)
        off_diagonal[j] = first(right)
        _gcq_apply_reflector!(transpose(view(factors, j+1:m, j+1:n)), right, right_coefficients[j])
    end
    return diagonal, off_diagonal, left_coefficients, right_coefficients
end

function _gcq_apply_reflector!(A, v, coefficient)
    @inbounds for j in axes(A, 2)
        projection = A[1, j]
        for i in 2:length(v)
            projection = muladd(v[i], A[i, j], projection)
        end
        projection *= coefficient
        A[1, j] -= projection
        for i in 2:length(v)
            A[i, j] = muladd(-projection, v[i], A[i, j])
        end
    end
    return A
end

function _gcq_float_density_map(Fi, basis, nodes, nodal_scale)
    P = _gcq_ordered_product(Fi, basis)
    # Solve P * nodes = Fi * basis as a left solve on transposed views.
    # These views select generic pivoted LU and triangular solves in Float64.
    ldiv!(lu!(transpose(nodes)), transpose(P))
    P .*= transpose(nodal_scale)
    return P
end

# max |R(x_i) - e_i| of the regularized local interpolant (cells of the GL points z, weights w) through P at the nodes x
function _gcq_nodal_identity(P, segs, z, w, x, pw)
    bw = gl_barycentric_weights(z, w); nz = length(z)
    e = 0.0
    for (i, xi) in enumerate(x)
        k = clamp(searchsortedlast(segs, (xi, Inf)), 1, length(segs)); sa, sb = segs[k]
        row = vec(_tensor_lagrange_mat(z, bw, [2 * (xi - sa) / (sb - sa) - 1])' * P[(k-1)*nz .+ (1:nz), :]) .* x .^ pw
        row[i] -= 1
        e = max(e, maximum(abs, row))
    end
    return e
end

# the regularized global interpolant at the points ts (full nodal values -> v = σ / s^pw), f(t) V Hn⁻¹ diag(x^-pw), in
# `prec`-bit arithmetic from the stored Float64 exponents, right singular vectors and nodes (exact inputs)
function _gcq_sample_global(g, ts; prec::Int = 128)        # g: a GCQGlobalInterp
    setprecision(BigFloat, prec) do
        q = big.(g.q); V = big.(g.V); x = big.(g.x)
        M = ([xi^qi for xi in x, qi in q] * V) \ Diagonal(x .^ (-big(g.pw)))
        out = zeros(length(ts), length(x))
        for c0 in 1:256:length(ts)                              # in chunks: m BigFloat powers per point
            rows = c0:min(c0 + 255, length(ts))
            out[rows, :] .= Float64.(([max(big(t), floatmin(BigFloat))^qi for t in ts[rows], qi in q] * V) * M)
        end
        return out
    end
end

# grid_tol: halve the positive cells of `segs` (in place, segment 1 the weighted terminal element) until every regularized
# component s^q (maximum 1 on [0, 1]) is interpolated at the cell's GL points `z` to grid_tol at 33 second-kind Chebyshev
# points; on a cell [a, b] the error of s^q is b^q times its error on [a/b, 1] (cached by the ratio)
function _gcq_resolve_segments!(segs, q, z, grid_tol; N = 33, maxdepth = 16)
    bw = gl_barycentric_weights(z, gausslegendre(length(z))[2])
    τ = [-cos(π * j / (N - 1)) for j in 0:N-1]
    L = transpose(_tensor_lagrange_mat(z, bw, τ))
    cache = Dict{Float64, Vector{Float64}}()
    function err(a, b)
        ρ = a / b
        e = get!(cache, ρ) do
            sn = ρ .+ (1 - ρ) .* (1 .+ z) ./ 2; st = ρ .+ (1 - ρ) .* (1 .+ τ) ./ 2
            vec(maximum(abs.(L * [x^u for x in sn, u in q] - [x^u for x in st, u in q]); dims = 1))
        end
        return maximum(e .* b .^ q)
    end
    out = [segs[1]]; maxerr = 0.0; splits = 0
    stack = [(a, b, 0) for (a, b) in reverse(segs[2:end])]
    while !isempty(stack)
        a, b, depth = pop!(stack); e = err(a, b)
        if e <= grid_tol
            push!(out, (a, b)); maxerr = max(maxerr, e)
        else
            depth < maxdepth || throw(ArgumentError("edge_gcq_rule: the family's components are not resolved to " *
                                                    "grid_tol = $grid_tol on [$a, $b] after $maxdepth halvings (error $e)"))
            m = (a + b) / 2
            push!(stack, (m, b, depth + 1), (a, m, depth + 1)); splits += 1
        end
    end
    base = length(segs)
    resize!(segs, length(out)); segs .= out
    return Dict{String, Any}("grid_tol" => grid_tol, "cells_base" => base, "cells" => length(out), "splits" => splits,
                             "component_resolution" => maxerr)
end

# the certificate's holdouts: 43 first-kind Chebyshev points (with the ends) per positive cell, 33 Gauss-Legendre points
# on the terminal element
_gcq_cert_tau() = vcat(-1.0, [-cos((2j - 1) * π / 82) for j in 1:41], 1.0)

function _gcq_model_errors(g, segs)
    τ = _gcq_cert_tau(); zt, _ = gausslegendre(33)
    th = reduce(vcat, [a .+ (b - a) .* (1 .+ τ) ./ 2 for (a, b) in segs[2:end]])
    tt = segs[1][2] .* (1 .+ zt) ./ 2
    Fh = [t^u for t in th, u in g.q]
    Ft = [t^u for t in tt, u in g.q]
    Hh = _gcq_ordered_product(Fh, g.V)
    Ht = _gcq_ordered_product(Ft, g.V)
    nodal = g.lu \ [x^u for x in g.x, u in g.q]
    Eh = abs.(Hh * nodal - Fh)
    Et = abs.(Ht * nodal - Ft)
    inr = minimum(g.x) .<= th .<= maximum(g.x)
    Λ = maximum(sum(abs.(Hh[inr, :] / g.Hn), dims = 2))
    return maximum(Eh[inr, :]), maximum(Eh), maximum(Et), Λ
end

# max over all original components of |evaluator - s^q| for the rule's evaluator (Lagrange at the GL points zf of each
# fine cell through P, from the exact full nodal values x^(pw + q)): (selected-node range, positive cells, terminal)
function _gcq_evaluator_errors(P, segs, zf, wf, q, x, pw)
    bw = gl_barycentric_weights(zf, wf); nz = length(zf)
    τ = _gcq_cert_tau(); zt, _ = gausslegendre(33)
    Lh = _tensor_lagrange_mat(zf, bw, τ)'; Lt = _tensor_lagrange_mat(zf, bw, zt)'
    Fx = [xi^(pw + u) for xi in x, u in q]; xmin, xmax = extrema(x)
    en = ep = 0.0
    for k in 2:length(segs)
        a, b = segs[k]; t = a .+ (b - a) .* (1 .+ τ) ./ 2
        E = abs.(Lh * (P[(k-1)*nz .+ (1:nz), :] * Fx) - [ti^u for ti in t, u in q])
        ep = max(ep, maximum(E))
        inr = xmin .<= t .<= xmax
        any(inr) && (en = max(en, maximum(E[inr, :])))
    end
    t = segs[1][2] .* (1 .+ zt) ./ 2
    et = maximum(abs.(Lt * (P[1:nz, :] * Fx) - [ti^u for ti in t, u in q]))
    return en, ep, et
end

# density_tol: the smallest rank r in r0 .. rmax whose retained model (QR-selected nodes from the training points
# `cand`) and the rule's evaluator (the model at the fine GL points zf, Lagrange per cell; Float64 here, measured again
# on the built 128-bit P) reconstruct every component s^q from its exact nodal values to density_tol / 4 at the
# certificate's holdouts within the selected-node range, with the model's Lebesgue constant there at most lebesgue_max
# and the negative share of the regularized weights (Σ|W_i<0| / Σ|W_i|) at most negative_weight_max. rmax is capped at
# the numerical rank (σ_r > 10 eps σ_1) and at rank_max (default r0 + 16). Else the rank of smallest error (within the
# limits when any rank is), uncertified. A gate below the Float64 check's floor (1e-14) is never certified.
function _gcq_density_rank(S, q, xq, ωq, cand, segs, zf, wf, r0, density_tol, rank_max, lebesgue_max, negative_weight_max)
    rnum = count(>(10 * eps() * S.S[1]), S.S)
    rsv = r0
    rmax = min(length(q), length(cand), rnum, rank_max === nothing ? r0 + 16 : rank_max)
    r0 = min(r0, rmax)
    τ = _gcq_cert_tau(); zt, _ = gausslegendre(33)
    bw = gl_barycentric_weights(zf, wf); nz = length(zf)
    Lh = _tensor_lagrange_mat(zf, bw, τ)'; Lt = _tensor_lagrange_mat(zf, bw, zt)'
    th = reduce(vcat, [a .+ (b - a) .* (1 .+ τ) ./ 2 for (a, b) in segs[2:end]])
    tt = segs[1][2] .* (1 .+ zt) ./ 2
    xf = reduce(vcat, [(a + b) / 2 .+ (b - a) / 2 .* zf for (a, b) in segs])
    Fh = [t^u for t in th, u in q]; Ft = [t^u for t in tt, u in q]
    Vr = S.V[:, 1:rmax]
    Hh = Fh * Vr; Ht = Ft * Vr; Hz = [t^u for t in xf, u in q] * Vr
    sw = sqrt.(ωq)
    gate = density_tol / 4; floor64 = 1e-14
    nh = length(τ); ncell = length(segs) - 1
    best = nothing; bestkey = (2, Inf); trace = Dict{String, Any}[]
    for r in r0:rmax
        U = S.U[:, 1:r]
        ii = sort(cand[qr(U[cand, :]', ColumnNorm()).p[1:r]])
        x = xq[ii]; xmin, xmax = extrema(x)
        Fx = [xi^u for xi in x, u in q]; Hn = Fx * S.V[:, 1:r]
        C = Hn \ Fx
        Eh = abs.(Hh[:, 1:r] * C - Fh); Et = abs.(Ht[:, 1:r] * C - Ft)
        inr = xmin .<= th .<= xmax
        en = maximum(Eh[inr, :])
        Mz = Hz[:, 1:r] * C                                       # the model at the fine GL points
        Ev = abs.(reduce(vcat, [Lh * Mz[k*nz .+ (1:nz), :] for k in 1:ncell]) - Fh)
        ev = maximum(Ev[inr, :])
        Is = vec(sum(sw .* U, dims = 1))
        W = sw[ii] .* (U[ii, :]' \ Is)                            # weights of the regularized density
        negf = sum(abs, W[W .< 0]; init = 0.0) / sum(abs, W)
        Λ = maximum(sum(abs.(Hh[inr, 1:r] / Hn), dims = 2))
        within = Λ <= lebesgue_max && negf <= negative_weight_max
        pass = within && en <= gate && ev <= gate && gate >= floor64
        rec = Dict{String, Any}("rank" => r, "model_error_node_range" => en, "model_error_positive" => maximum(Eh),
                                "model_error_terminal" => maximum(Et), "evaluator_error_node_range_float64" => ev,
                                "x_min" => xmin, "x_max" => xmax, "sigma_ratio" => S.S[r] / S.S[1],
                                "lebesgue_node_range" => Λ, "negative_weight_fraction" => negf, "within_limits" => within)
        push!(trace, Dict{String, Any}(k => rec[k] for k in ("rank", "model_error_node_range", "evaluator_error_node_range_float64",
                                                              "lebesgue_node_range", "negative_weight_fraction", "sigma_ratio")))
        key = (within ? 0 : 1, max(en, ev))
        key < bestkey && (best = rec; bestkey = key)
        pass && (best = rec; break)
    end
    certified = best["within_limits"] && max(best["model_error_node_range"], best["evaluator_error_node_range_float64"]) <= gate &&
                gate >= floor64
    merge!(best, Dict{String, Any}("certified" => certified, "domain" => "selected-node range",
                                   "density_tol" => density_tol, "gate_1d" => gate, "rank_singular_value" => rsv,
                                   "rank_numerical" => rnum, "rank_max" => rmax, "lebesgue_max" => lebesgue_max,
                                   "negative_weight_max" => negative_weight_max, "float64_floor" => floor64,
                                   "holdouts_per_cell" => nh, "sampled" => true, "trace" => trace))
    return best["rank"], best
end

edge_gcq_rule(eps_in::Real, eps_out::Real; angle::Real = pi / 2, kw...) =
    edge_gcq_rule(edge_density_powers(eps_in, eps_out; angle); kw...)

"""
    GCQGlobalInterp

The global interpolant of a weighted GCQ rule in its retained subspace, one formula on the whole of (0, 1]:
    σ(s) = s^pw h(s) c,   h(s) = f(s) V,   Hn c = σ(x) ./ x.^pw,   Hn = h(x)  (the nodes x),
with f(s) = [s^q_1, …, s^q_m] the regularized family and V (m × r) its retained right singular vectors (the weighted
training SVD of `edge_gcq_rule`, rank r = number of nodes), S the retained singular values. The rule's interpolation
matrix P is this interpolant at the fine nodes (through the SVD's own nodal factor), and its piecewise evaluator
(`tensor_rule_interp`) interpolates P in each fine segment; this object evaluates the formula itself at any point
(`global_interp!`). Hn is formed directly from f and V (not through 1/S) and LU-factored once. Powers run along the
integer chains of the exponents: `pred[k]` is the exponent q[pred[k]] = q[k] - 1 - δ[k] (|δ| ≤ 1e-10: the exponents
are rounded to 12 digits, so q[k] - 1 need not be one of them exactly), s^q[k] = s^q[pred[k]] s s^δ[k] with
s^δ = 1 + δ L + (δ L)²/2 (L = log s; exact to rounding for |δ L| ≤ 1e-8); `pred[k] = 0` for a power by `^`, in the order
`order` (predecessors first). Read-only after construction (safe to share between threads).
"""
struct GCQGlobalInterp
    q::Vector{Float64}
    pw::Float64
    x::Vector{Float64}
    V::Matrix{Float64}
    S::Vector{Float64}
    Hn::Matrix{Float64}
    lu::LU{Float64, Matrix{Float64}, Vector{Int}}
    xpw::Vector{Float64}             # x .^ (-pw)
    pred::Vector{Int}
    δ::Vector{Float64}
    order::Vector{Int}
    cert::Dict{String, Any}          # edge_gcq_rule's family-accuracy record (density_tol / grid_tol), else empty
end

function GCQGlobalInterp(q::Vector{Float64}, pw::Float64, x::Vector{Float64}, V::Matrix{Float64}, S::Vector{Float64};
                         cert::Dict{String, Any} = Dict{String, Any}())
    size(V) == (length(q), length(x)) && length(S) == length(x) ||
        throw(DimensionMismatch("GCQGlobalInterp: V must be (exponents × nodes) and S one value per node"))
    pred = zeros(Int, length(q)); δ = zeros(length(q))
    for k in eachindex(q)
        j = argmin(abs.(q .- (q[k] - 1.0)))
        d = q[k] - q[j] - 1.0
        abs(d) <= 1e-10 && (pred[k] = j; δ[k] = d)
    end
    order = sortperm(q)
    Hn = _gcq_ordered_product([t^qk for t in x, qk in q], V)
    return GCQGlobalInterp(q, pw, x, V, S, Hn, lu(Hn), x .^ (-pw), pred, δ, order, cert)
end

Base.show(io::IO, g::GCQGlobalInterp) =
    print(io, "GCQGlobalInterp ($(length(g.q)) exponents, rank $(length(g.x)), weight x^$(round(g.pw, digits = 4)))")

# The global data of the rules built by edge_gcq_rule, by objectid of their P (shared by the EdgeGCQRule and the
# TensorRule1D made from it): read without a lock from an immutable snapshot, replaced (copy-on-write) under the lock.
# P is held weakly: a rule's data live as long as its P (meshes build their rules per call, most never use the global
# backend), and a registration drops the entries of collected rules; an entry whose P is gone does not match a new array
# that reuses its objectid. A rule whose P is not registered (deserialized, deep-copied, or assembled by hand) has no
# data, and asking for it is an error; the struct layouts of the rules are unchanged. Rules built while precompiling are
# not registered (their arrays do not survive into the session).
const GCQ_GLOBAL = Ref(Dict{UInt, Tuple{WeakRef, GCQGlobalInterp}}())
const GCQ_GLOBAL_LOCK = ReentrantLock()

function _gcq_global_register!(P::Matrix{Float64}, g::GCQGlobalInterp)
    ccall(:jl_generating_output, Cint, ()) == 1 && return g
    lock(GCQ_GLOBAL_LOCK) do
        d = filter(e -> e.second[1].value !== nothing, GCQ_GLOBAL[])
        d[objectid(P)] = (WeakRef(P), g)
        GCQ_GLOBAL[] = d
    end
    return g
end

"""
    gcq_global_interp(r) -> GCQGlobalInterp

The retained global interpolation data of a GCQ rule `r` (an `EdgeGCQRule`, or a `TensorRule1D` made from one by
`gcq_tensor_rule`). An `ArgumentError` for a rule without them: a Gauss-Legendre rule, or a GCQ rule not built by
`edge_gcq_rule` in this session (deserialized or copied, its P a different array) or whose nodes or weight power differ
from those the data were built for.
"""
function gcq_global_interp(P::Matrix{Float64}, x::AbstractVector, pw::Real)
    e = get(GCQ_GLOBAL[], objectid(P), nothing)
    (e === nothing || e[1].value !== P) && throw(ArgumentError("gcq_global_interp: no global interpolation data for this " *
        "rule (not built by edge_gcq_rule in this session: rebuild it, e.g. after deserialization)"))
    g = e[2]
    g.x == x && g.pw == pw || throw(ArgumentError("gcq_global_interp: the rule's nodes or weight power differ from " *
                                                  "those of its global interpolation data"))
    return g
end
gcq_global_interp(r::EdgeGCQRule) = gcq_global_interp(r.P, r.x, r.pw)

"""
    gcq_certificate(rule) -> Dict

The family-accuracy record of a GCQ rule built with `edge_gcq_rule(...; grid_tol, density_tol)` (empty otherwise): for
`density_tol`, "certified" (the sampled gate density_tol / 4 on the domain "selected-node range", met by the rule's
evaluator and the retained model, within the limits), "rank", "rank_singular_value", "rank_numerical",
"evaluator_error_node_range" / "_positive" / "_terminal" (the rule's evaluator through its P, measured after the
build), "model_error_node_range" / "_positive" / "_terminal" (the retained global model), "lebesgue_node_range",
"negative_weight_fraction" with their limits "lebesgue_max" / "negative_weight_max", "cond_U_selected",
"min_weight", "moment_error", "fvs_nodal_identity", "map", and "trace" (per searched rank); for `grid_tol`, "cells",
"component_resolution". Sampled values, not proven bounds. The Dict is the rule's own (shared, not a copy).
"""
gcq_certificate(r) = gcq_global_interp(r).cert

"""
    universal_gcq_rule(pmin; qmax = 20.0, h = 0.01, tol = 1e-10, floor = 1e-10, ninterp = 14, integers = true)

Universal weighted GCQ rule: one rule for every density power in [pmin, qmax], for edges whose powers vary
along the curve (sector angles changing) or are not known. The family is {s^q : q ∈ pmin:h:qmax} ∪ {s^n}
(without {s^n} for `integers = false`, as in `edge_gcq_rule`),
refined to the step h/10 on [pmin, pmin + 10h] (the step h alone leaves ~1e-11 at exponents just above pmin),
built by `edge_gcq_rule` with the weight s^pmin. A continuous band of exponents also spans s^q log^k s, the
terms a varying power generates. Left free, the nodes reach much closer to s = 0 than a dedicated rule's (~1e-17 of
the panel at tol 1e-12, pmin = -0.3), below the rounding of absolute positions; `floor` keeps them at s ≥ floor. For
pmin ≳ -0.5 the default 1e-10 costs nothing (tol 1e-12: exponents in [pmin, 10] to ~1e-13, s^q log s to ~2e-12);
as pmin → -1 a floor costs accuracy.
"""
function universal_gcq_rule(pmin::Real; qmax::Real = 20.0, h::Real = 0.01, tol::Real = 1e-10, floor::Real = 1e-10,
                            ninterp::Int = 14, integers::Bool = true)
    pmin > -1 || throw(ArgumentError("density power $pmin is not integrable"))
    0 < h < 1 || throw(ArgumentError("the step h must be in (0, 1)"))
    dpows = pmin .+ unique(vcat(collect(0:h:1-h/2), collect(0:h/10:10h)))
    return edge_gcq_rule(dpows; tol, qmax, floor, ninterp, integers)
end

"Largest relative error of the rule over its own family (∫₀¹ x^p = 1/(p+1))."
edge_gcq_family_error(r::EdgeGCQRule) =
    maximum(abs(sum(r.w .* r.x .^ p) * (p + 1) - 1) for p in r.pows)
