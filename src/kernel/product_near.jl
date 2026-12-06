# Product integration of a rule's segments: the tables (`_TensorNearTables`) that map point values on a leaf to the
# rule's node basis, and the one-direction leaf maps and splits that the quadtree walks of the engines share. They
# live here, not in laplace3d_tensor_near.jl, so that every engine depends on this one file.

const TENSOR_NEAR_M = 12
const TENSOR_NEAR_GL = gausslegendre(TENSOR_NEAR_M)      # (the old engines' leaves; the near tables carry their own, `gl`)
const TENSOR_GJ_CACHE = Dict{Float64, Tuple{Vector{Float64}, Vector{Float64}}}()
const TENSOR_GJ_LOCK = ReentrantLock()
_tensor_gj(pw) = lock(() -> get!(() -> gaussjacobi(TENSOR_NEAR_M, 0.0, pw), TENSOR_GJ_CACHE, pw),
                      TENSOR_GJ_LOCK)

# Gauss-Jacobi for the weight (1 + x)^pw on [-1, 1], accurate to rounding, for the near tables: FastGaussQuadrature's
# nodes are off by up to ~5e-13 relative to 1 + x and its weights by ~2e-13 for pw = -0.9 at 28 to 64 points (~1e-13
# for pw = -0.13 at 64), which put errors of that size into the moments ∫ s^pw s^m of the weighted segment. Its nodes
# refined by Newton's method on P_n^(0, pw) in BigFloat, the weights 2^(pw + 1) / ((1 - x²) P_n'(x)²) there (for the
# weight (1 + x)^pw alone the constant is 2^(pw + 1)); cached per (n, pw). The refinement runs at the current BigFloat
# precision and requires 128 bits or more (the default is 256): it never sets one, because `setprecision` changes the
# process-wide precision on Julia 1.10 (task-local only from 1.11) and so every other task's BigFloat arithmetic.
const NEAR_GJ_CACHE = Dict{Tuple{Int, Float64}, Tuple{Vector{Float64}, Vector{Float64}}}()
const NEAR_GJ_LOCK = ReentrantLock()
_gauss_jacobi(n::Int, pw::Float64) = lock(() -> get!(() -> _gauss_jacobi_build(n, pw), NEAR_GJ_CACHE, (n, pw)), NEAR_GJ_LOCK)

function _gauss_jacobi_build(n::Int, pw::Float64)
    p = precision(BigFloat)
    p >= 128 || throw(ErrorException("_gauss_jacobi: the refinement needs a BigFloat precision of at least 128 bits, " *
                                     "the current one is $p"))
    t0, _ = gaussjacobi(n, 0.0, pw)
    β = BigFloat(pw)
    # P_n^(0, β)(x) and its derivative by the three-term recurrence
    function jac(x)
        p0, d0 = one(x), zero(x)
        p1, d1 = 1 + (β + 2) * (x - 1) / 2, (β + 2) / 2
        for k in 2:n
            a = 2k * (k + β) * (2k + β - 2)
            b0 = (2k + β - 1) * (2k + β) * (2k + β - 2)
            c = 2 * (k - 1) * (k + β - 1) * (2k + β)
            b = (2k + β - 1) * (-β^2) + b0 * x
            p0, p1, d0, d1 = p1, (b * p1 - c * p0) / a, d1, (b * d1 + b0 * p1 - c * d0) / a
        end
        return p1, d1
    end
    x = BigFloat.(t0)
    for i in 1:n
        for _ in 1:20
            p, d = jac(x[i])
            δ = p / d
            x[i] -= δ
            abs(δ) <= 2.0^-110 * (1 + x[i]) && break
        end
    end
    w = [2^(β + 1) / ((1 - xi^2) * jac(xi)[2]^2) for xi in x]
    # the rule found is the Gauss rule: ordered nodes inside (-1, 1), weights summing to ∫ (1 + x)^β
    issorted(x) && allunique(Float64.(x)) && all(xi -> -1 < xi < 1, x) &&
        abs(sum(w) / (2^(β + 1) / (β + 1)) - 1) < 1e-25 ||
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
    gj::Tuple{Vector{Float64}, Vector{Float64}}     # TENSOR_NEAR_M-point Gauss-Jacobi for the weight x^pw (gl for pw = 0)
    gl::Tuple{Vector{Float64}, Vector{Float64}}     # TENSOR_NEAR_M-point Gauss-Legendre on [-1, 1]
    fx::Vector{Vector{Float64}}                     # the segments' fine nodes on [0, 1]
    qz::Vector{Float64}                             # the Q-point Gauss-Legendre nodes of cx (on [-1, 1])
    qbw::Vector{Float64}                            # and their barycentric weights
    mgl::Tuple{Vector{Float64}, Vector{Float64}}    # (nz + Q)-point Gauss-Legendre on [-1, 1]
    mgj::Tuple{Vector{Float64}, Vector{Float64}}    # (nz + Q)-point Gauss-Jacobi for x^pw (mgl for pw = 0)
    wx::Vector{Float64}                             # [0, s] (pw ≠ 0, the segment at 0): 2 TENSOR_NEAR_M points
    wseg::Matrix{Float64}                           # and their map (nb × 2 TENSOR_NEAR_M); empty without such a segment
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
    gl = gausslegendre(TENSOR_NEAR_M); mgl = gausslegendre(nz + Q)
    zq, wq = gausslegendre(Q); bq = gl_barycentric_weights(zq, wq)
    gj = r.pw == 0 ? gl : map(copy, _gauss_jacobi(TENSOR_NEAR_M, r.pw))     # (copies of the cached rules)
    mgj = r.pw == 0 ? mgl : map(copy, _gauss_jacobi(nz + Q, r.pw))
    k0 = findfirst(sg -> sg[1] == 0, r.segs)
    wx, wseg = r.pw == 0 || k0 === nothing ? (Float64[], zeros(nb, 0)) : _weighted_segment_map(r, k0, gj, gl, pk[k0])
    fx = [r.fx[:, k] for k in 1:ns]
    tb = _TensorNearTables(seg, pk, Matrix{Float64}[], Vector{Float64}[], gj, gl, fx, zq, bq, mgl, mgj, wx, wseg)
    _has_clusters(r) || return tb
    # the clusters [0, s_k]: each the moment builder's map, from the tables without them (it reads none)
    clu = Matrix{Float64}[]; cx = Vector{Float64}[]
    ws = _NearDirWS()
    for k in 1:ns
        G = zeros(nb, Q)
        pts, _ = _moment_map!(G, r, tb, 0.0, 0.0, r.segs[k][2], ws)
        push!(cx, collect(pts)); push!(clu, G)
    end
    return _TensorNearTables(seg, pk, clu, cx, gj, gl, fx, zq, bq, mgl, mgj, wx, wseg)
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
