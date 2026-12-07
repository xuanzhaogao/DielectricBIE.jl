# Product integration of a rule's segments: the tables (`_TensorNearTables`) that map point values on a leaf to the
# rule's node basis, and the one-direction leaf maps and splits that the quadtree walks of the engines share. They
# live here, not in laplace3d_tensor_near.jl, so that every engine depends on this one file.

const TENSOR_NEAR_M = 12
const TENSOR_NEAR_GL = gausslegendre(TENSOR_NEAR_M)      # (the old engines' leaves; the near tables carry their own, `pgl`)
# The points of the near traversal's leaf in a direction that is a part of one segment, or a whole segment of fewer
# nodes, with the segment's Lagrange basis of degree nz - 1: max(NEAR_PART_M, ⌈(nz + 18) / 2⌉) (owner decision
# 2026-12-06 on limitation L2, the floor 16; ruling R-z, above it the order whose exponent below is at least 19). A leaf
# admitted at d = 3 circumradii puts its target at a Bernstein parameter ρ ≈ 5.5 along its lines, and m points integrate
# the kernel times that basis to ~ρ^-(2m - nz + 1): with 12 (a whole segment's 12 own nodes at n_quad = 12 alike) rows
# erred by up to 1.5e-11 of Σ|row| (4.5e-11 on a 20:1 rectangle), with 16 by ~1e-16; at nz = 20, 16 points left 8e-13
# of ∫|K φ_j| in one leaf, 20 points 2e-15; a whole GL(16) segment by its 16 own nodes (ρ^-17) 1.1e-12 of A_j at
# η_leaf = 0.77 (ρ = 4.9), by 17 points (ρ^-19) 5e-14. So nz ≤ 14 takes 16 points, nz = 16 17, nz = 20 19, and a whole
# segment keeps its own nodes (ρ^-(nz + 1)) only when nz reaches the order (nz ≥ 18). The order is set here and in the
# tables' rules (pgl, pgj, wx) only: the leaves read it from those rules (and the gated reuse's rounding bound, solver/
# product_near.jl, its leaf points, from these tables).
const NEAR_PART_M = 16
_near_part_order(nz::Int) = max(NEAR_PART_M, cld(nz + 18, 2))
const TENSOR_GJ_CACHE = Dict{Float64, Tuple{Vector{Float64}, Vector{Float64}}}()
const TENSOR_GJ_LOCK = ReentrantLock()
_tensor_gj(pw) = lock(() -> get!(() -> gaussjacobi(TENSOR_NEAR_M, 0.0, pw), TENSOR_GJ_CACHE, pw),
                      TENSOR_GJ_LOCK)

# Double-double numbers hi + lo (|lo| ≤ ulp(hi)/2, ~106 bits: Hida, Li and Bailey's QD algorithms, products by fma),
# for the Gauss-Jacobi refinement below: a working precision fixed by the type, independent of the caller and touching
# no process-wide state (BigFloat's precision is global on Julia 1.10, task-local only from 1.11)
struct _DD <: Real
    hi::Float64
    lo::Float64
end
_DD(x::Union{Float64, Int}) = _DD(Float64(x), 0.0)                  # (an Int of the recurrences: exact below 2^53)
Base.convert(::Type{_DD}, x::Union{Float64, Int}) = _DD(x)
Base.promote_rule(::Type{_DD}, ::Type{<:Union{Float64, Int}}) = _DD
Base.Float64(x::_DD) = x.hi + x.lo
Base.zero(::Type{_DD}) = _DD(0.0, 0.0)
Base.one(::Type{_DD}) = _DD(1.0, 0.0)
@inline function _dd_two_sum(a::Float64, b::Float64)               # s + e == a + b exactly
    s = a + b; bb = s - a
    return s, (a - (s - bb)) + (b - bb)
end
@inline _dd_fast(a::Float64, b::Float64) = (s = a + b; _DD(s, b - (s - a)))   # (|a| ≥ |b|)
function Base.:+(x::_DD, y::_DD)
    s, e = _dd_two_sum(x.hi, y.hi); t, f = _dd_two_sum(x.lo, y.lo)
    u = _dd_fast(s, e + t)
    return _dd_fast(u.hi, u.lo + f)
end
Base.:-(x::_DD) = _DD(-x.hi, -x.lo)
Base.:-(x::_DD, y::_DD) = x + (-y)
function Base.:*(x::_DD, y::_DD)
    p = x.hi * y.hi
    return _dd_fast(p, fma(x.hi, y.hi, -p) + (x.hi * y.lo + x.lo * y.hi))
end
function Base.:/(x::_DD, y::_DD)
    q1 = x.hi / y.hi; r = x - q1 * y
    q2 = r.hi / y.hi; r = r - q2 * y
    return _dd_fast(q1, q2) + _DD(r.hi / y.hi)
end
Base.:<(x::_DD, y::_DD) = x.hi < y.hi || x.hi == y.hi && x.lo < y.lo
Base.:<=(x::_DD, y::_DD) = !(y < x)
Base.isless(x::_DD, y::_DD) = x < y
Base.abs(x::_DD) = x.hi < 0 ? -x : x
_dd_ldexp(x::_DD, m::Int) = _DD(ldexp(x.hi, m), ldexp(x.lo, m))

# 2^y for y ≥ 0: 2^⌊y⌋ exp(f ln 2), f = y - ⌊y⌋, the exponential of the reduced argument t = f ln 2 / 2^10 by its Taylor
# series to t^9/9! (below 1e-34) and squared ten times
function _dd_exp2(y::_DD)
    m = floor(Int, y.hi); f = y - m
    f < _DD(0) && (m -= 1; f = f + 1)
    t = _dd_ldexp(f * _DD(0.6931471805599453, 2.3190468138462996e-17), -10)
    e = _DD(1)
    for k in 9:-1:1
        e = 1 + t * e / k
    end
    for _ in 1:10
        e = e * e
    end
    return _dd_ldexp(e, m)
end

# Gauss-Jacobi for the weight (1 + x)^pw on [-1, 1], accurate to rounding, for the near tables: FastGaussQuadrature's
# nodes are off by up to ~5e-13 relative to 1 + x and its weights by ~2e-13 for pw = -0.9 at 28 to 64 points (~1e-13
# for pw = -0.13 at 64), which put errors of that size into the moments ∫ s^pw s^m of the weighted segment. Its nodes
# refined by Newton's method on P_n^(0, pw) in double-double arithmetic (_DD), the weights 2^(pw + 1) / ((1 - x²)
# P_n'(x)²) there (for the weight (1 + x)^pw alone the constant is 2^(pw + 1)); cached per (n, pw). The result is the
# same whatever the caller's BigFloat precision or rounding, which no BigFloat arithmetic here reads or changes.
const NEAR_GJ_CACHE = Dict{Tuple{Int, Float64}, Tuple{Vector{Float64}, Vector{Float64}}}()
const NEAR_GJ_LOCK = ReentrantLock()
_gauss_jacobi(n::Int, pw::Float64) = lock(() -> get!(() -> _gauss_jacobi_build(n, pw), NEAR_GJ_CACHE, (n, pw)), NEAR_GJ_LOCK)

function _gauss_jacobi_build(n::Int, pw::Float64)
    pw > -1 || throw(ArgumentError("_gauss_jacobi: the weight (1 + x)^$pw is not integrable"))
    t0, _ = gaussjacobi(n, 0.0, pw)
    β = _DD(pw)
    # P_n^(0, β)(x) and its derivative by the three-term recurrence
    function jac(x::_DD)
        p0, d0 = _DD(1), _DD(0)
        p1, d1 = 1 + (β + 2) * (x - 1) / 2, (β + 2) / 2
        for k in 2:n
            a = 2k * (k + β) * (2k + β - 2)
            b0 = (2k + β - 1) * (2k + β) * (2k + β - 2)
            c = 2 * (k - 1) * (k + β - 1) * (2k + β)
            b = (2k + β - 1) * (-(β * β)) + b0 * x
            p0, p1, d0, d1 = p1, (b * p1 - c * p0) / a, d1, (b * d1 + b0 * p1 - c * d0) / a
        end
        return p1, d1
    end
    # Newton from FastGaussQuadrature's nodes (~1e-13), quadratic, to the double-double rounding of the recurrence at the
    # root (~1e-32 |x|, and ~1e-33 absolute near x = 0: the central root of an odd order, which tends to 0 with pw).
    # Converged, the same test for the loop and the check, when its last step is at most max(2^-100, 2^-80 |x|): far
    # below half an ulp of the Float64 node, and above that rounding floor (a relative test alone, 2e-36 at the
    # central root of 33 points for pw = -1e-10, could not be met). The error left after that step is of the order of
    # its square: the double-double floor.
    newton_done(δ, xi) = abs(δ) <= max(2.0^-100, 2.0^-80 * abs(xi.hi))
    x = _DD.(t0); conv = true
    for i in 1:n
        δ = _DD(Inf)
        for _ in 1:10
            p, d = jac(x[i])
            δ = p / d
            x[i] -= δ
            newton_done(δ, x[i]) && break
        end
        conv &= newton_done(δ, x[i])
    end
    c2 = _dd_exp2(β + 1); I = c2 / (β + 1)                      # ∫ (1 + x)^β = 2^(β+1) / (β+1)
    w = [(d = jac(xi)[2]; c2 / ((1 - xi * xi) * (d * d))) for xi in x]
    # The weight of the node nearest -1, where (1 + x)^β concentrates as β → -1: its formula needs 1 + x to relative
    # precision, which the double-double node holds only to ~1e-32 / (1 + x) (1 + x₁ ≈ 0.014 (β + 1) at 12 points, 0.002
    # (β + 1) at 32: one ulp off from β + 1 = 1e-14, 26 at 1e-16). When it carries most of the mass it is the complement
    # I - Σ_{i>1} w_i instead (the Gauss rule integrates 1 exactly), relative error ≤ 2× the double-double's, and the
    # formula, still accurate to ~1e-14 there, must agree with it to 1e-8 (a wrong root is off by O(1)).
    w1 = w[1]
    w1 > I / 2 && (w[1] = I - sum(w[2:end]))
    # the rule found is the Gauss rule: Newton converged at every node, the nodes ordered inside (-1, 1) and distinct
    # as Float64 (the first may round to -1 when 1 + x₁ < 2^-54), the weights positive and summing to I to a sixteenth
    # of the Float64 weights' rounding
    conv && issorted(x) && allunique(Float64.(x)) && all(xi -> -1 < xi < 1, x) && all(wi -> wi > 0, w) &&
        abs(Float64(w1 / w[1] - 1)) <= 1e-8 && abs(Float64(sum(w) / I - 1)) <= eps() / 16 ||
        throw(ErrorException("_gauss_jacobi: Newton's method did not refine the $n-point rule for the weight (1 + x)^$pw"))
    return Float64.(x), Float64.(w)
end

# Lagrange basis at points t (columns), by _barycentric!. The normalizing sum is Base's `sum` of the column, as this
# function always had (it differs in the last bits from the sequential sum of the leaf maps, and the rows keep their bits).
function _tensor_lagrange_mat(z, bw, t)
    L = zeros(length(z), length(t))
    c = zeros(length(z))
    for (a, ta) in enumerate(t)
        _barycentric!(c, z, bw, ta)
        L[:, a] .= c ./ sum(c)
    end
    return L
end

# Tables of a rule for tensor_near_row, in its node basis (columns of P): for every segment k, `seg[k]` (nb × nz) maps
# values at the segment's fine nodes, times their weights, to the basis; `pk[k]` = P[rows of k, :]'. For a rule whose
# fine segments tile [0, 1] from 0 (a GCQ rule, dyadic or not), `clu[k]` (nb × Q) maps values at the Q Gauss-Legendre
# points `cx[k]` of [0, sb_k] (segments 1..k) to the basis: clu[k][j, q] = ∫_0^{sb_k} ℓ_q(s) s^pw v_j(s) ds, with ℓ_q
# the Lagrange polynomials of those points and v_j = P[:, j] on each segment, so that ∫ K(s) φ_j(s) ds ≈
# Σ_q clu[k][j, q] K(cx_q) when K is smooth on [0, sb_k] (the target farther than η sb_k). They are the moment
# builder's (_moment_map!) maps of the clusters, so that a cached cluster and a live interval are one integrator.
# For the near traversal's leaves (_moment_map!, _near_part_map!) also: the (nz + Q)-point rules of the moment
# builder's pieces, and the whole weighted segment at the edge as a leaf (its points wx, map wseg; see _weighted_segment_map).
# Every Gauss rule here is computed when the tables are built, none read from a module constant: a constant evaluated at
# precompilation can differ in the last bit from the same rule computed at run time.
struct _TensorNearTables
    seg::Vector{Matrix{Float64}}
    pk::Vector{Matrix{Float64}}
    clu::Vector{Matrix{Float64}}
    cx::Vector{Vector{Float64}}
    gj::Tuple{Vector{Float64}, Vector{Float64}}     # TENSOR_NEAR_M-point Gauss-Jacobi for x^pw (the old engines' leaves)
    pgl::Tuple{Vector{Float64}, Vector{Float64}}    # the leaf order's Gauss-Legendre on [-1, 1] (_near_part_map!), its
    pgj::Tuple{Vector{Float64}, Vector{Float64}}    # Gauss-Jacobi for x^pw (pgl for pw = 0): _near_part_order(nz) points
    fx::Vector{Vector{Float64}}                     # the segments' fine nodes on [0, 1]
    qz::Vector{Float64}                             # the Q-point Gauss-Legendre nodes of cx (on [-1, 1])
    qbw::Vector{Float64}                            # and their barycentric weights
    mgl::Tuple{Vector{Float64}, Vector{Float64}}    # (nz + Q)-point Gauss-Legendre on [-1, 1]
    mgj::Tuple{Vector{Float64}, Vector{Float64}}    # (nz + Q)-point Gauss-Jacobi for x^pw (mgl for pw = 0)
    wx::Vector{Float64}                             # [0, s] (pw ≠ 0, the segment at 0): twice the leaf order's points
    wseg::Matrix{Float64}                           # and their map (nb × points); empty without such a segment
end

const TENSOR_NEAR_Q = 18

# The rule tables by objectid(r.P), a snapshot that is never changed once published: read without a lock (an acquire
# load of the field), replaced copy-on-write under the lock when a new rule appears (a release store), so that a reader
# that overlaps a replacement gets the old snapshot or the new one, complete. (A plain Ref read beside its replacement
# is a data race in Julia's memory model: nothing orders the new Dict's contents before its publication.)
mutable struct _NearTablesSnapshot
    @atomic d::Dict{UInt, Tuple{TensorRule1D, _TensorNearTables}}
end
const TENSOR_TABLES = _NearTablesSnapshot(Dict{UInt, Tuple{TensorRule1D, _TensorNearTables}}())
const TENSOR_TABLES_LOCK = ReentrantLock()

function _tensor_near_tables(r::TensorRule1D)
    key = objectid(r.P)
    e = get(@atomic(:acquire, TENSOR_TABLES.d), key, nothing)
    e !== nothing && e[1] === r && return e[2]
    lock(TENSOR_TABLES_LOCK) do
        d0 = @atomic :acquire TENSOR_TABLES.d
        e = get(d0, key, nothing)
        e !== nothing && e[1] === r && return e[2]
        t = _tensor_near_tables_build(r)
        d = copy(d0); d[key] = (r, t)
        @atomic :release TENSOR_TABLES.d = d
        return t
    end
end

function _tensor_near_tables_build(r::TensorRule1D)
    nz = length(r.z0); nb = size(r.P, 2); ns = length(r.segs); Q = TENSOR_NEAR_Q
    pk = [Matrix(r.P[(k-1)*nz+1:k*nz, :]') for k in 1:ns]
    seg = [pk[k] .* r.fw[:, k]' for k in 1:ns]
    np = _near_part_order(nz)                          # the leaf order of a part of one segment
    pgl = gausslegendre(np); mgl = gausslegendre(nz + Q)
    zq, wq = gausslegendre(Q); bq = gl_barycentric_weights(zq, wq)
    gj = r.pw == 0 ? gausslegendre(TENSOR_NEAR_M) : map(copy, _gauss_jacobi(TENSOR_NEAR_M, r.pw))   # (copies of the
    pgj = r.pw == 0 ? pgl : map(copy, _gauss_jacobi(np, r.pw))                                     # cached rules)
    mgj = r.pw == 0 ? mgl : map(copy, _gauss_jacobi(nz + Q, r.pw))
    k0 = findfirst(sg -> sg[1] == 0, r.segs)
    wx, wseg = r.pw == 0 || k0 === nothing ? (Float64[], zeros(nb, 0)) : _weighted_segment_map(r, k0, pgj, pgl, pk[k0])
    fx = [r.fx[:, k] for k in 1:ns]
    tb = _TensorNearTables(seg, pk, Matrix{Float64}[], Vector{Float64}[], gj, pgl, pgj, fx, zq, bq, mgl, mgj, wx, wseg)
    _has_clusters(r) || return tb
    # the clusters [0, s_k]: each the moment builder's map, from the tables without them (it reads none)
    clu = Matrix{Float64}[]; cx = Vector{Float64}[]
    ws = _NearDirWS()
    for k in 1:ns
        G = zeros(nb, Q)
        pts, _ = _moment_map!(G, r, tb, 0.0, 0.0, r.segs[k][2], ws)
        push!(cx, collect(pts)); push!(clu, G)
    end
    return _TensorNearTables(seg, pk, clu, cx, gj, pgl, pgj, fx, zq, bq, mgl, mgj, wx, wseg)
end

# one direction of a quadtree node of tensor_near_row: the cluster of segments 1..k (seg = -k, the interval
# [0, sb_k]) or the part [c + a, c + b] of segment k (seg = k); a, b offsets from the target's projection c.
# Returns the leaf's points (offsets from c: pts .- sh), its map G (nb × npoints) from point values to the basis,
# and the factor of G
function _tensor_leaf_map!(ws, r::TensorRule1D, tb::_TensorNearTables, L, kseg, c, a, b)
    nb = size(tb.pk[1], 1)
    kseg < 0 && return tb.cx[-kseg], c, view(tb.clu[-kseg], 1:nb, :), L
    sa, sb = r.segs[kseg]
    nz = length(r.z0)
    a == sa - c && b == sb - c && nz >= TENSOR_NEAR_M && return tb.fx[kseg], c, view(tb.seg[kseg], 1:nb, :), L
    # TENSOR_NEAR_M points on the leaf (as _tensor_leaf_rule), the segment's Lagrange basis at them times the weights
    off, wts, Bf, Gf = ws
    B = view(Bf, 1:nz, :); G = view(Gf, 1:nb, :)
    if r.pw != 0 && a == -c
        zj, wj = tb.gj
        sc = ((c + b) / 2)^(r.pw + 1) * L
        @inbounds for q in 1:TENSOR_NEAR_M
            off[q] = a + (b - a) * (1 + zj[q]) / 2; wts[q] = sc * wj[q]
        end
    else
        zm, wm = TENSOR_NEAR_GL
        @inbounds for q in 1:TENSOR_NEAR_M
            off[q] = a + (b - a) * (1 + zm[q]) / 2
            wts[q] = (b - a) / 2 * wm[q] * L * (r.pw == 0 ? 1.0 : (c + off[q])^r.pw)
        end
    end
    @inbounds for q in 1:TENSOR_NEAR_M
        t = 2 * ((c + off[q]) - sa) / (sb - sa) - 1
        sm = _barycentric!(view(B, :, q), r.z0, r.bw, t)
        @inbounds for i in 1:nz
            B[i, q] *= wts[q] / sm
        end
    end
    mul!(G, tb.pk[kseg], B)
    return off, 0.0, G, 1.0
end

# children of one direction of a node: a cluster splits into the cluster one segment shorter and its last segment,
# a part of a segment into halves
function _tensor_dir_split(r::TensorRule1D, kseg, c, a, b)
    if kseg < 0
        k = -kseg
        sa, sb = r.segs[k]
        return ((k - 1 == 1 ? 1 : -(k - 1), -c, sa - c), (k, sa - c, sb - c))
    end
    m = (a + b) / 2
    return ((kseg, a, m), (kseg, m, b))
end
