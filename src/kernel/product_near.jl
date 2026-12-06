# Product integration of a rule's segments: the tables (`_TensorNearTables`) that map point values on a leaf to the
# rule's node basis, and the one-direction leaf maps and splits that the quadtree walks of the engines share. They
# live here, not in laplace3d_tensor_near.jl, so that every engine depends on this one file.

const TENSOR_NEAR_M = 12
const TENSOR_NEAR_GL = gausslegendre(TENSOR_NEAR_M)
const TENSOR_GJ_CACHE = Dict{Float64, Tuple{Vector{Float64}, Vector{Float64}}}()
const TENSOR_GJ_LOCK = ReentrantLock()
_tensor_gj(pw) = lock(() -> get!(() -> gaussjacobi(TENSOR_NEAR_M, 0.0, pw), TENSOR_GJ_CACHE, pw),
                      TENSOR_GJ_LOCK)

# Gauss-Jacobi for the weight (1 + x)^pw on [-1, 1], accurate to rounding, for the near tables: FastGaussQuadrature's
# nodes are off by up to ~5e-13 relative to 1 + x and its weights by ~2e-13 for pw = -0.9 at 28 to 64 points (~1e-13
# for pw = -0.13 at 64), which put errors of that size into the moments ∫ s^pw s^m of the weighted segment (the
# clusters' tables against _moment_map!: 1e-13). Its nodes refined by Newton's method on P_n^(0, pw) in 128-bit
# arithmetic, the weights 2^(pw + 1) / ((1 - x²) P_n'(x)²) there (for the weight (1 + x)^pw alone the constant is
# 2^(pw + 1)); cached per (n, pw).
const NEAR_GJ_CACHE = Dict{Tuple{Int, Float64}, Tuple{Vector{Float64}, Vector{Float64}}}()
const NEAR_GJ_LOCK = ReentrantLock()
_gauss_jacobi(n::Int, pw::Float64) = lock(() -> get!(() -> _gauss_jacobi_build(n, pw), NEAR_GJ_CACHE, (n, pw)), NEAR_GJ_LOCK)

function _gauss_jacobi_build(n::Int, pw::Float64)
    t0, _ = gaussjacobi(n, 0.0, pw)
    setprecision(BigFloat, 128) do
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
            throw(ErrorException("_gauss_jacobi: Newton's method did not refine the $n-point rule for the weight x^$pw"))
        return Float64.(x), Float64.(w)
    end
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
# values at the segment's fine nodes, times their weights, to the basis; `pk[k]` = P[rows of k, :]'. For a GCQ rule
# (dyadic segments from the edge), `clu[k]` (nb × Q) maps values at the Q Gauss-Legendre points `cx[k]` of
# [0, sb_k] (segments 1..k) to the basis: clu[k][j, q] = ∫_0^{sb_k} ℓ_q(s) s^pw v_j(s) ds, with ℓ_q the Lagrange
# polynomials of those points and v_j = P[:, j] on each segment, so that ∫ K(s) φ_j(s) ds ≈ Σ_q clu[k][j, q] K(cx_q)
# when K is smooth on [0, sb_k] (the target farther than η sb_k).
# For the near traversal's leaves (_moment_map!, _near_part_map!) also: the (nz + Q)-point rules of the moment
# builder's pieces, and the whole weighted segment at the edge as a leaf (its points wx, map wseg; see _weighted_segment_map).
struct _TensorNearTables
    seg::Vector{Matrix{Float64}}
    pk::Vector{Matrix{Float64}}
    clu::Vector{Matrix{Float64}}
    cx::Vector{Vector{Float64}}
    gj::Tuple{Vector{Float64}, Vector{Float64}}     # TENSOR_NEAR_M-point Gauss-Jacobi for the weight x^pw
    fx::Vector{Vector{Float64}}                     # the segments' fine nodes on [0, 1]
    qz::Vector{Float64}                             # the Q-point Gauss-Legendre nodes of cx (on [-1, 1])
    qbw::Vector{Float64}                            # and their barycentric weights
    mgl::Tuple{Vector{Float64}, Vector{Float64}}    # (nz + Q)-point Gauss-Legendre on [-1, 1]
    mgj::Tuple{Vector{Float64}, Vector{Float64}}    # (nz + Q)-point Gauss-Jacobi for x^pw (mgl for pw = 0)
    wx::Vector{Float64}                             # [0, s] (pw ≠ 0, the segment at 0): 2 TENSOR_NEAR_M points
    wseg::Matrix{Float64}                           # and their map (nb × 2 TENSOR_NEAR_M); empty without such a segment
end

const TENSOR_NEAR_Q = 18
# rule tables by objectid(r.P): read without a lock from an immutable snapshot, replaced (copy-on-write) under the
# lock when a new rule appears
const TENSOR_TABLES = Ref(Dict{UInt, Tuple{TensorRule1D, _TensorNearTables}}())
const TENSOR_TABLES_LOCK = ReentrantLock()

function _tensor_near_tables(r::TensorRule1D)
    key = objectid(r.P)
    e = get(TENSOR_TABLES[], key, nothing)
    e !== nothing && e[1] === r && return e[2]
    lock(TENSOR_TABLES_LOCK) do
        e = get(TENSOR_TABLES[], key, nothing)
        e !== nothing && e[1] === r && return e[2]
        t = _tensor_near_tables_build(r)
        d = copy(TENSOR_TABLES[]); d[key] = (r, t)
        TENSOR_TABLES[] = d
        return t
    end
end

function _tensor_near_tables_build(r::TensorRule1D)
    nz = length(r.z0); nb = size(r.P, 2); ns = length(r.segs)
    pk = [Matrix(r.P[(k-1)*nz+1:k*nz, :]') for k in 1:ns]
    seg = [pk[k] .* r.fw[:, k]' for k in 1:ns]
    clu = Matrix{Float64}[]; cx = Vector{Float64}[]
    contiguous = ns > 1 && r.segs[1][1] == 0 && all(r.segs[k][1] == r.segs[k-1][2] for k in 2:ns)
    # (computed here, not as module constants: a constant evaluated at precompilation can differ in the last bit)
    zq, _ = gausslegendre(TENSOR_NEAR_Q)
    bq = gl_barycentric_weights(zq, gausslegendre(TENSOR_NEAR_Q)[2])
    if contiguous
        nq = 2 * (nz + TENSOR_NEAR_Q)
        tg, wg = gausslegendre(nq)
        tj, wj = r.pw == 0 ? (tg, wg) : _gauss_jacobi(nq, r.pw)
        # per segment, the exact integrals ∫ s^pw v_j(s) g(s) ds as (points, weights, v at the points)
        quad = map(1:ns) do k
            sa, sb = r.segs[k]
            if sa == 0 && r.pw != 0
                y = sb .* (1 .+ tj) ./ 2; w = (sb / 2)^(r.pw + 1) .* wj
            else
                y = sa .+ (sb - sa) .* (1 .+ tg) ./ 2; w = (sb - sa) / 2 .* wg .* (r.pw == 0 ? 1.0 : y .^ r.pw)
            end
            V = _tensor_lagrange_mat(r.z0, r.bw, 2 .* (y .- sa) ./ (sb - sa) .- 1)' * r.P[(k-1)*nz+1:k*nz, :]
            (y, w, V)
        end
        for k in 1:ns
            sb = r.segs[k][2]
            push!(cx, sb .* (1 .+ zq) ./ 2)
            G = zeros(nb, TENSOR_NEAR_Q)
            for kk in 1:k
                y, w, V = quad[kk]
                G .+= V' * (w .* _tensor_lagrange_mat(zq, bq, 2 .* y ./ sb .- 1)')
            end
            push!(clu, G)
        end
    end
    gj = r.pw == 0 ? TENSOR_NEAR_GL : _gauss_jacobi(TENSOR_NEAR_M, r.pw)
    gj = (collect(gj[1]), collect(gj[2]))
    mgl = gausslegendre(nz + TENSOR_NEAR_Q)
    mgj = r.pw == 0 ? mgl : _gauss_jacobi(nz + TENSOR_NEAR_Q, r.pw)
    k0 = findfirst(sg -> sg[1] == 0, r.segs)
    wx, wseg = r.pw == 0 || k0 === nothing ? (Float64[], zeros(nb, 0)) : _weighted_segment_map(r, k0, gj, pk[k0])
    return _TensorNearTables(seg, pk, clu, cx, gj, [r.fx[:, k] for k in 1:ns], zq, bq, (collect(mgl[1]), collect(mgl[2])),
                             (collect(mgj[1]), collect(mgj[2])), wx, wseg)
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

# ---- The weighted moment builder ----
# A leaf of the near traversal (below) maps its point values to the panel's node basis, per direction (nb × points, the
# weights included). One accuracy policy:
# - a cluster [0, s_k] or an interval across segment ends: the kernel interpolated at the TENSOR_NEAR_Q Gauss-Legendre
#   points of the leaf, and the moments ∫ φ_j ℓ_q of the basis against their Lagrange polynomials ℓ_q integrated
#   exactly, piece by piece (a segment ∩ the leaf), by _moment_map!. The basis has kinks or jumps at segment ends, where
#   a quadrature of the product K φ_j on the whole leaf would converge slowly; the moments leave only the kernel's
#   interpolation error, ~ρ^-Q for the Bernstein parameter ρ of the target (ρ ≥ 3 + √8 ≈ 5.83 at the admission
#   d ≥ 3 × circumradius of an affine leaf: ≈ 1.6e-14 for Q = 18, against ≈ 6e-10 for 12 points; an estimate, the
#   accuracy is the reference tests'). Clusters use the cached tables `clu`/`cx`, which this builder reproduces;
# - a part of one segment: TENSOR_NEAR_M Gauss points of the leaf with the segment's Lagrange basis (a polynomial of the
#   segment's degree: no high modes), as _tensor_leaf_map!, or the segment's own nodes for a whole segment; the whole
#   weighted segment at the edge never by its own (interpolatory) node weights, but split into a Gauss-Jacobi and a
#   Gauss-Legendre half, as the curved rows split it (gcq_curved_near.jl), its map cached (`wx`, `wseg`).
# Points are offsets from the leaf's lower bound, and a basis coordinate is formed from the leaf's lower bound in the
# segment's own coordinate (never as a small offset from an unrelated coordinate, such as the target's: on a segment
# [0, 5.7e-14] the points of offsets from a target's 0.4 lie on a grid of 1e-3 of the segment).

# One leaf direction's buffers (one task's: in _NearWS), grown to the largest rule they meet: the points and weights, the
# segment's basis times the weights (B: nz × points), the direction's map (G: nb × points), and the moment builder's
# Lagrange polynomials of the leaf at a piece's points (Lp: Q × points) and a segment's moments (S: nz × Q)
mutable struct _NearDirWS
    pts::Vector{Float64}
    wts::Vector{Float64}
    B::Matrix{Float64}
    G::Matrix{Float64}
    Lp::Matrix{Float64}
    S::Matrix{Float64}
end
_NearDirWS() = _NearDirWS(Float64[], Float64[], zeros(0, 0), zeros(0, 0), zeros(0, 0), zeros(0, 0))

# grow the buffers for a rule with nz fine nodes per segment and nb basis functions
function _near_dir_ws!(d::_NearDirWS, nz::Int, nb::Int)
    np = max(2 * TENSOR_NEAR_M, TENSOR_NEAR_Q, nz)          # a leaf direction's points
    nq = nz + TENSOR_NEAR_Q                                 # a moment piece's points
    length(d.pts) < np && (d.pts = zeros(np); d.wts = zeros(np))
    (size(d.B, 1) < nz || size(d.B, 2) < max(np, nq)) && (d.B = zeros(max(nz, size(d.B, 1)), max(np, nq, size(d.B, 2))))
    (size(d.G, 1) < nb || size(d.G, 2) < np) && (d.G = zeros(max(nb, size(d.G, 1)), max(np, size(d.G, 2))))
    size(d.Lp, 2) < nq && (d.Lp = zeros(TENSOR_NEAR_Q, nq))
    size(d.S, 1) < nz && (d.S = zeros(nz, TENSOR_NEAR_Q))
    return d
end

"""
    _moment_map!(G, r, tb, c, a, b, ws) -> (pts, G)

The leaf [c + a, c + b] of rule r (tables tb) in one direction, a cluster or an interval across segments: its
TENSOR_NEAR_Q Gauss-Legendre points `pts` (offsets from c, a view of `ws.pts`) and G[j, q] = ∫ φ_j ℓ_q over the leaf
(nb × Q, written into G), φ_j the basis (Lagrange in each fine segment through r.P, times s^pw), ℓ_q the Lagrange
polynomials of the points: ∫ K φ_j ≈ Σ_q G[j, q] K(c + pts[q]). Each piece (a segment ∩ the leaf) by nz + Q points:
Gauss-Legendre for pw = 0 (a polynomial: exact); for pw ≠ 0 Gauss-Jacobi on a piece from s = 0 (exact), and
Gauss-Legendre on sub-pieces [α, β] with β ≤ 2α of a piece from a positive α (halved from its left end until so; s^pw is
then analytic in a Bernstein ellipse of parameter ≥ 3 + √8 around each). The traversal calls it with c = the leaf's
lower bound and a = 0, so that the points are offsets from that bound (exact relative to the leaf), and a cluster
[0, s_k] reproduces `tb.cx[k]` and `tb.clu[k]`. `ws` is one direction's buffers (_NearDirWS).
"""
function _moment_map!(G::AbstractMatrix{Float64}, r::TensorRule1D, tb::_TensorNearTables, c::Float64, a::Float64,
                      b::Float64, ws::_NearDirWS)
    nz = length(r.z0); nb = size(tb.pk[1], 1); ns = length(r.segs); Q = TENSOR_NEAR_Q
    _near_dir_ws!(ws, nz, nb)
    zq = tb.qz
    h = b - a
    pts = view(ws.pts, 1:Q)
    @inbounds for q in 1:Q
        pts[q] = a + h * (1 + zq[q]) / 2
    end
    fill!(G, 0.0)
    lo = c + a; hi = c + b
    S = view(ws.S, 1:nz, 1:Q)
    k1 = clamp(searchsortedlast(r.segs, (lo, Inf)), 1, ns)
    k2 = clamp(searchsortedlast(r.segs, (hi, -Inf)), 1, ns)
    for k in k1:k2
        sa, sb = r.segs[k]
        pa = max(lo, sa); pb = min(hi, sb)
        pb > pa || continue
        fill!(S, 0.0)
        if r.pw == 0
            _moment_piece!(S, ws, r, tb.qz, tb.qbw, k, lo, h, pa, pb, tb.mgl, false)
        elseif pa == 0
            _moment_piece!(S, ws, r, tb.qz, tb.qbw, k, lo, h, pa, pb, tb.mgj, true)
        else
            β = pb
            while β > 2 * pa                                  # terminates: pa > 0
                m = (pa + β) / 2
                _moment_piece!(S, ws, r, tb.qz, tb.qbw, k, lo, h, m, β, tb.mgl, false)
                β = m
            end
            _moment_piece!(S, ws, r, tb.qz, tb.qbw, k, lo, h, pa, β, tb.mgl, false)
        end
        mul!(G, tb.pk[k], S, 1.0, 1.0)
    end
    return pts, G
end

# S += ∫_α^β s^pw ℓ_i(s) ℓ_q(s) ds (nz × Q) on the piece [α, β] of segment k of the leaf of lower bound `lo` and width
# h: ℓ_i the segment's Lagrange basis (in its coordinate, from α - s_a), ℓ_q the leaf's (nodes qz, barycentric weights
# qbw; from α - lo); the rule (t, w) on [-1, 1], Gauss-Jacobi for the weight s^pw when `jac` (then α = 0),
# Gauss-Legendre with s^pw in the weights otherwise
function _moment_piece!(S, ws::_NearDirWS, r::TensorRule1D, qz::Vector{Float64}, qbw::Vector{Float64}, k::Int,
                        lo::Float64, h::Float64, α::Float64, β::Float64, rule::Tuple{Vector{Float64}, Vector{Float64}},
                        jac::Bool)
    t, w = rule
    n = length(t); nz = length(r.z0); Q = TENSOR_NEAR_Q
    sa, sb = r.segs[k]; L = sb - sa
    B = view(ws.B, 1:nz, 1:n); Lp = view(ws.Lp, 1:Q, 1:n)
    hw = β - α; x0 = α - sa; y0 = α - lo
    sc = jac ? (hw / 2)^(r.pw + 1) : hw / 2
    @inbounds for i in 1:n
        δ = hw * (1 + t[i]) / 2
        wi = jac || r.pw == 0 ? sc * w[i] : sc * w[i] * (α + δ)^r.pw
        sm = _barycentric!(view(B, :, i), r.z0, r.bw, 2 * (x0 + δ) / L - 1)
        f = wi / sm
        for l in 1:nz
            B[l, i] *= f
        end
        sq = _barycentric!(view(Lp, :, i), qz, qbw, 2 * (y0 + δ) / h - 1)
        for q in 1:Q
            Lp[q, i] /= sq
        end
    end
    mul!(S, B, transpose(Lp), 1.0, 1.0)
    return S
end

# The whole weighted segment k0 = [0, s] (pw ≠ 0) as a leaf: TENSOR_NEAR_M-point Gauss-Jacobi on [0, s/2] and
# Gauss-Legendre (s^pw in the weights) on [s/2, s], with the segment's Lagrange basis (a part of one segment): its
# points (offsets from 0) and map (nb × 2M, pk times the basis and the weights). Its own nodes integrate s^pw exactly
# only against degree nz - 1 (their weights are interpolatory), which left up to 2.3e-7 of max|row| on the curved rows
# (gcq_curved_near.jl, whose split this is).
function _weighted_segment_map(r::TensorRule1D, k0::Int, gj, pk::Matrix{Float64})
    M = TENSOR_NEAR_M; nz = length(r.z0)
    s = r.segs[k0][2]; hs = s / 2
    pts = zeros(2M); wts = zeros(2M); B = zeros(nz, 2M)
    zj, wj = gj; zm, wm = TENSOR_NEAR_GL
    for q in 1:M
        pts[q] = hs * (1 + zj[q]) / 2; wts[q] = (hs / 2)^(r.pw + 1) * wj[q]
        pts[M + q] = hs + (s - hs) * (1 + zm[q]) / 2; wts[M + q] = (s - hs) / 2 * wm[q] * pts[M + q]^r.pw
    end
    for q in 1:2M
        sm = _barycentric!(view(B, :, q), r.z0, r.bw, 2 * pts[q] / s - 1)
        B[:, q] .*= wts[q] / sm
    end
    return pts, pk * B
end

# ---- Panel geometry of the near traversal ----
# A panel's point map in its anchor frame, read by the traversal through `_step`, `_jac` and `_admit`.

# y(u, v) = o + u a + v b + u v c, (u, v) in [0, 1]^2; `diam` bounds the panel's diameter. A TensorPanel has c = 0 and
# o = its local origin; a bilinear polyhedron panel has o = 0 (the anchor) and the c of its quadrilateral.
struct _AffineGeom
    o::NTuple{3, Float64}
    a::NTuple{3, Float64}
    b::NTuple{3, Float64}
    c::NTuple{3, Float64}
    diam::Float64
end

# any other CurvedPanel: its methods (point map, frame, admissibility by sampling) come with the curved rows, Task 5.1
struct _CurvedGeom{P <: CurvedPanel}
    P::P
    diam::Float64
end

# y(u + du, v + dv) - y(u, v), formed from the differences so that a small step near the edge keeps its relative precision
_step(g::_AffineGeom, u, v, du, dv) = du .* g.a .+ dv .* g.b .+ (u * dv + v * du + du * dv) .* g.c

# |y_u × y_v| at (u, v)
function _jac(g::_AffineGeom, u, v)
    yu = g.a .+ v .* g.c
    yv = g.b .+ u .* g.c
    return hypot(yu[2] * yv[3] - yu[3] * yv[2], yu[3] * yv[1] - yu[1] * yv[3], yu[1] * yv[2] - yu[2] * yv[1])
end

# y(u, v) in the anchor frame
_point(g::_AffineGeom, u, v) = g.o .+ u .* g.a .+ v .* g.b .+ (u * v) .* g.c

_corner_diam(f) = maximum(norm(f(u1, v1) .- f(u2, v2)) for (u1, v1) in ((0, 0), (1, 0), (0, 1), (1, 1)),
                                                          (u2, v2) in ((0, 0), (1, 0), (0, 1), (1, 1)))

_near_geom(p::TensorPanel) = _AffineGeom(NTuple{3, Float64}(p.o), NTuple{3, Float64}(p.Lu .* p.eu), NTuple{3, Float64}(p.Lv .* p.ev),
                                         (0.0, 0.0, 0.0), hypot(p.Lu, p.Lv))

function _near_geom(P::CurvedPanel{<:_BilinearMap})
    o, a, b, c = _affine_coeffs(P.lmap)
    return _AffineGeom(o, a, b, c, _corner_diam(P.lmap))
end

# the diameter is that of the panel's four corners (a lower bound of the panel's, refined with the curved rows)
_near_geom(P::CurvedPanel) = _CurvedGeom(P, _corner_diam(P.lmap))

# ---- The near traversal ----
# One walk of a panel's quadtree for a batch of targets (_near_walk!): every box a target is near splits, every box it
# is far from is a leaf, `leaf!(box, far)`, for the targets it is far from. A target is x = y(ur, vr) + w in the anchor
# frame (_NearTargets), and every separation is formed as w - (y(u, v) - y(ur, vr)) from parameter differences, never as
# a difference of positions (_near_sep), so that a target 1e-20 from an edge keeps its distance to relative precision.
#
# A box is one part per direction (as the planar walk's): a cluster [0, s_k] of the fine segments 1..k (k = -kseg), a
# part of segment k (kseg = k), or an interval across segments (kseg = 0). A direction's interval is [o + a, o + b], the
# origin o the unevaluated sum of up to four terms (_Origin). An absolute box (ref = 0) has o = 0 and belongs to the
# batch. Halving a box near a target at an O(1) parameter, the absolute bounds run out of bits after ~50 levels, long
# before the target is resolved (eps(0.625) ≈ 1.1e-16: a target 1e-20 from an edge needs leaves 1e-21 long). So before
# an absolute box narrower than 64 ulps of its bounds in a direction is split or admitted, each of its targets continues
# alone (ref = t) with the box rebased in that direction: its lower bound a appended to the origin and the bounds set to
# [0, b - a] (exact: b ≤ 2a). A relative direction splits while its midpoint lies strictly between its bounds, and is
# rebased again when none of the directions to split can; each rebase gains ~50 bits, so four terms cover the default
# depth cap of 120 halvings from an O(1) parameter, and a fifth rebase first folds the four terms into two exactly
# (_origin_push). A parameter difference from target t's foot is ((t1 - ur) + t2 + t3 + t4) + a (_foot_diff): the first
# difference is exact by Sterbenz near the target (t1 was a bound of a box beside it), and each later sum cancels to the
# next box's scale, exact for the same reason; a leaf point's offset from the box's lower bound is added last.
#
# Admission and splitting are geometry methods (_box_shape, _admit, _split_dirs; _AffineGeom here, _CurvedGeom with the
# curved rows): on an affine panel the planar walk's rules, d ≥ (1 + 2 η_leaf) × the box's circumradius from the image of
# its centre, both directions halved unless one is more than twice the other physically, clusters split at the segment
# end nearest below half their length. A target with an exclusion rectangle e (an own node's Duffy rectangle) drops the
# boxes inside e, and a box overlapping e splits for that target alone: its clusters peeled one segment at a time, then
# the part that extends past e halved while longer than twice e's extent and cut at e's sides after (_near_held!). A
# relative box descends from a box apart from e, so only absolute boxes meet it.

# the origin t1 + t2 + t3 + t4 of a direction's interval, unevaluated; zero (t1 = 0) for an absolute direction
struct _Origin
    t1::Float64
    t2::Float64
    t3::Float64
    t4::Float64
end
const _ORIGIN0 = _Origin(0.0, 0.0, 0.0, 0.0)

# (s, e) with s = fl(a + b) and s + e == a + b exactly (Knuth's two-sum)
@inline function _two_sum(a::Float64, b::Float64)
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)
end

# (o + x) - ur, the difference of the point at offset x from the origin o and the target's foot ur (see the header)
@inline _foot_diff(o::_Origin, x::Float64, ur::Float64) = ((((o.t1 - ur) + o.t2) + o.t3) + o.t4) + x

# o rounded to a Float64: where a parameter's value matters and its last bits do not (the bilinear term, the basis)
@inline _origin_value(o::_Origin) = ((o.t1 + o.t2) + o.t3) + o.t4

# o + a as an origin (a ≠ 0), for the target whose foot is ur: a appended as the next term; with four terms already,
# first folded into two by an error-free two-sum, ur + D with D = o - ur (exact, as _foot_diff is near the target)
function _origin_push(o::_Origin, a::Float64, ur::Float64)
    o.t1 == 0 && return _Origin(a, 0.0, 0.0, 0.0)
    o.t2 == 0 && return _Origin(o.t1, a, 0.0, 0.0)
    o.t3 == 0 && return _Origin(o.t1, o.t2, a, 0.0)
    o.t4 == 0 && return _Origin(o.t1, o.t2, o.t3, a)
    s, e = _two_sum(ur, _foot_diff(o, 0.0, ur))
    s == 0 && return _Origin(a, 0.0, 0.0, 0.0)               # (then e = 0: a sum of two Float64 rounds to 0 only if 0)
    return e == 0 ? _Origin(s, a, 0.0, 0.0) : _Origin(s, e, a, 0.0)
end

# a direction (o, a, b) rebased: [o + a, o + b] as [o' + 0, o' + (b - a)], o' = o + a (b - a exact: b ≤ 2a; a = 0 is
# already a rebased direction)
@inline _rebase_dir(o::_Origin, a::Float64, b::Float64, ur::Float64) =
    a == 0 ? (o, a, b) : (_origin_push(o, a, ur), 0.0, b - a)

"""
    _NearBox(ku, ua, ub, kv, va, vb, ou, ov, depth, ref)

A box of the near traversal: per direction a part (kseg, a, b) (a cluster [0, s_k] for kseg = -k, a part of fine
segment k for kseg = k, an interval across segments for kseg = 0) with the interval [o + a, o + b]; `depth` the
halvings from the root, `ref` 0 for an absolute box (o = 0, the batch's), t for the box of target t alone.
"""
struct _NearBox
    ku::Int
    ua::Float64
    ub::Float64
    kv::Int
    va::Float64
    vb::Float64
    ou::_Origin
    ov::_Origin
    depth::Int
    ref::Int
end

"""
    _NearTargets(ur, vr, w, nrm, cell, excl)

The targets of a panel's walk: target t is x = y(ur[t], vr[t]) + w[:, t] in the panel's anchor frame (_near_target:
for a node near a shared side, the foot on that side and the node's own step from it, so its distance from the side is
exact however small); `nrm` the target normals (Dᵀ, 3 × nt) or nothing (single layer); `cell` the fine (u, v) segments
of an own node with a self row, (0, 0) for the others; `excl` its exclusion rectangle (u0, u1, v0, v1) in the panel's
parameters (a self row's Duffy rectangle), NaNs for none.
"""
struct _NearTargets{N <: Union{Nothing, Matrix{Float64}}}
    ur::Vector{Float64}
    vr::Vector{Float64}
    w::Matrix{Float64}
    nrm::N
    cell::Vector{NTuple{2, Int}}
    excl::Vector{NTuple{4, Float64}}
end
const _NO_EXCL = (NaN, NaN, NaN, NaN)
_NearTargets(ur, vr, w, nrm) = _NearTargets(ur, vr, w, nrm, fill((0, 0), length(ur)), fill(_NO_EXCL, length(ur)))

# The workspace of one task's walks (one per _tforeach task, never shared): the pooled target lists, the leaf maps'
# buffers of the two directions (u, v), the leaf contraction's: the Jacobian at the points (J), the kernel (K,
# u points × targets × v points) and the two products (A1, A2), and the self rows' (near_self.jl): the Duffy rule's
# offsets and weights (du, dv, dw), the cell's Lagrange bases at a block of its points (Bu, Bv) and the products
# (M: nz_u × nz_v, PM: nb_u × nz_v). All grow to the largest need and are reused.
struct _NearWS
    pool::Vector{Vector{Int}}
    u::_NearDirWS
    v::_NearDirWS
    J::Vector{Float64}
    K::Vector{Float64}
    A1::Vector{Float64}
    A2::Vector{Float64}
    du::Vector{Float64}
    dv::Vector{Float64}
    dw::Vector{Float64}
    Bu::Vector{Float64}
    Bv::Vector{Float64}
    M::Vector{Float64}
    PM::Vector{Float64}
end
_NearWS() = _NearWS(Vector{Int}[], _NearDirWS(), _NearDirWS(), Float64[], Float64[], Float64[], Float64[], Float64[],
                    Float64[], Float64[], Float64[], Float64[], Float64[], Float64[])
_near_take!(ws::_NearWS) = isempty(ws.pool) ? Int[] : pop!(ws.pool)
_near_give!(ws::_NearWS, v::Vector{Int}) = (empty!(v); push!(ws.pool, v); nothing)

# whether fine segments tile [0, s_n] from 0: the rule has clusters (as _tensor_near_tables builds their tables)
_has_clusters(r::TensorRule1D) =
    length(r.segs) > 1 && r.segs[1][1] == 0 && all(r.segs[k][1] == r.segs[k - 1][2] for k in 2:length(r.segs))

"""
    _near_roots(ru, rv) -> Vector{_NearBox}

The roots of a panel's walk: per direction the cluster of all fine segments (a GCQ rule), the one segment
(Gauss-Legendre), or every fine segment on its own for a rule without clusters (_tensor_near_row_fine's fallback).
"""
function _near_roots(ru::TensorRule1D, rv::TensorRule1D)
    parts(r) = length(r.segs) == 1 ? [(1, r.segs[1][1], r.segs[1][2])] :
               _has_clusters(r) ? [(-length(r.segs), 0.0, r.segs[end][2])] :
               [(k, r.segs[k][1], r.segs[k][2]) for k in eachindex(r.segs)]
    return [_NearBox(ku, ua, ub, kv, va, vb, _ORIGIN0, _ORIGIN0, 0, 0) for (ku, ua, ub) in parts(ru) for (kv, va, vb) in parts(rv)]
end

# the part [a, b] (0 ≤ a < b, absolute) of rule r: a part of one fine segment (k, a, b), else an interval (0, a, b)
function _near_piece(r::TensorRule1D, a::Float64, b::Float64)
    ka = clamp(searchsortedlast(r.segs, (a, Inf)), 1, length(r.segs))
    kb = clamp(searchsortedlast(r.segs, (b, -Inf)), 1, length(r.segs))
    return ka == kb ? (ka, a, b) : (0, a, b)
end

# The children of one direction (k, a, b) and whether it was halved: a cluster [0, s_k] at the segment end s_m nearest
# below s_k / 2, into the cluster [0, s_m] (segment 1 itself for m = 1) and the piece [s_m, s_k] (study 99's half
# split: peeling one segment at a time cut a panel's far end at the fine grid whatever the target's distance); a part
# or an interval into halves (in the box's representation; an interval's halves only in an absolute direction)
function _near_dir_split(r::TensorRule1D, k::Int, a::Float64, b::Float64)
    if k < 0
        kk = -k; sk = r.segs[kk][2]; m = kk - 1
        while m > 1 && r.segs[m][2] > sk / 2 * (1 + 1e-12)
            m -= 1
        end
        p2 = m == kk - 1 ? (kk, r.segs[kk][1], r.segs[kk][2]) : _near_piece(r, r.segs[m][2], sk)
        return (m == 1 ? 1 : -m, 0.0, r.segs[m][2]), p2, false
    end
    mid = (a + b) / 2
    k > 0 && return (k, a, mid), (k, mid, b), true
    return _near_piece(r, a, mid), _near_piece(r, mid, b), true
end

# a cluster [0, s_k] peeled: the cluster one segment shorter (segment 1 for k = 2) and segment k
_near_peel(r::TensorRule1D, k::Int) =
    ((-k - 1 == 1 ? 1 : k + 1, 0.0, r.segs[-k][1]), (-k, r.segs[-k][1], r.segs[-k][2]))

# whether a direction can split: a cluster always (at a segment end), a part or an interval when its midpoint lies
# strictly between its bounds in the box's representation
@inline _can_split(k::Int, a::Float64, b::Float64) = k < 0 || (m = (a + b) / 2; a < m < b)

# whether an absolute direction is too narrow for its bounds: its leaves and halves would lose the target's scale
@inline _narrow(o::_Origin, a::Float64, b::Float64) = o.t1 == 0 && b - a < 64 * eps(max(abs(a), abs(b)))

# the box with the directions du, dv rebased, for target t (foot (ur, vr)) alone
function _rebase_box(b::_NearBox, t::Int, ur::Float64, vr::Float64, du::Bool, dv::Bool)
    ou, ua, ub = du ? _rebase_dir(b.ou, b.ua, b.ub, ur) : (b.ou, b.ua, b.ub)
    ov, va, vb = dv ? _rebase_dir(b.ov, b.va, b.vb, vr) : (b.ov, b.va, b.vb)
    return _NearBox(b.ku, ua, ub, b.kv, va, vb, ou, ov, b.depth, t)
end

# the box against the exclusion rectangle e of a target: 0 apart (the walk as usual), 1 inside e (no leaves), 2
# overlapping it (split for the target alone). A relative box descends from one apart from e.
@inline function _excl_state(b::_NearBox, e::NTuple{4, Float64})
    (b.ref != 0 || isnan(e[1])) && return 0
    (b.ub <= e[1] || b.ua >= e[2] || b.vb <= e[3] || b.va >= e[4]) && return 0
    (b.ua >= e[1] && b.ub <= e[2] && b.va >= e[3] && b.vb <= e[4]) && return 1
    return 2
end

# A box as an affine panel sees it: the centre (offsets mu, mv in the box's representation; uc, vc its parameters,
# rounded, for the bilinear term), the largest distance of a corner's image from the centre's, and the physical lengths
# of its sides (lu along u at the centre's v, lv along v at its u), as the planar walk measures them
struct _BoxShape
    mu::Float64
    mv::Float64
    uc::Float64
    vc::Float64
    rad::Float64
    lu::Float64
    lv::Float64
end

function _box_shape(g::_AffineGeom, b::_NearBox)
    mu = (b.ua + b.ub) / 2; mv = (b.va + b.vb) / 2
    ou = _origin_value(b.ou); ov = _origin_value(b.ov)
    uc = ou + mu; vc = ov + mv
    rad = 0.0
    for (s, t) in ((b.ua, b.va), (b.ub, b.va), (b.ub, b.vb), (b.ua, b.vb))
        rad = max(rad, _norm3(_step(g, uc, vc, s - mu, t - mv)))
    end
    lu = _norm3(_step(g, ou + b.ua, vc, b.ub - b.ua, 0.0))
    lv = _norm3(_step(g, uc, ov + b.va, 0.0, b.vb - b.va))
    return _BoxShape(mu, mv, uc, vc, rad, lu, lv)
end

"""
    _admit(geom, box, T, t[, shape, fac]; η_leaf = 1) -> Bool

Whether the box is a leaf for target t: on an affine panel, the target is (1 + 2 η_leaf) = `fac` times the box's
circumradius from the image of its centre (the planar walk's rule), the distance formed from parameter differences.
"""
function _admit(g::_AffineGeom, b::_NearBox, T::_NearTargets, t::Int, sh::_BoxShape, fac::Float64)
    ur = T.ur[t]; vr = T.vr[t]
    s = _step(g, ur, vr, _foot_diff(b.ou, sh.mu, ur), _foot_diff(b.ov, sh.mv, vr))
    return _norm3((T.w[1, t] - s[1], T.w[2, t] - s[2], T.w[3, t] - s[3])) >= fac * sh.rad
end
_admit(g::_AffineGeom, b::_NearBox, T::_NearTargets, t::Int; η_leaf::Real = 1.0) =
    _admit(g, b, T, t, _box_shape(g, b), 1 + 2 * Float64(η_leaf))

"""
    _split_dirs(geom, box, T, t[, shape]) -> (su, sv)

The directions in which the box splits for target t: on an affine panel both, unless one side is more than twice the
other physically (the planar walk's rule; the same for every target).
"""
_split_dirs(g::_AffineGeom, b::_NearBox, T::_NearTargets, t::Int, sh::_BoxShape) = (!(sh.lv > 2 * sh.lu), !(sh.lu > 2 * sh.lv))
_split_dirs(g::_AffineGeom, b::_NearBox, T::_NearTargets, t::Int) = _split_dirs(g, b, T, t, _box_shape(g, b))

"""
    _near_walk!(leaf!, geom, ru, rv, T, ws, tix, roots; η_leaf = 1, max_depth = 120)

The near traversal of a panel (geometry `geom`, rules `ru`, `rv`) for the targets `tix` of T, from the boxes `roots`
(_near_roots; a root with ref = t is walked for target t alone): `leaf!(box, far)` for every admitted box and the
targets it is admitted for (`far`, a pooled list: read it, do not keep it). A box is admitted for a target at
`(1 + 2 η_leaf)` circumradii, or `max_depth` halvings deep; see the header of this section. `ws` holds the walk's
lists (one per task).
"""
function _near_walk!(leaf!::F, g, ru::TensorRule1D, rv::TensorRule1D, T::_NearTargets, ws::_NearWS,
                     tix::Vector{Int}, roots::Vector{_NearBox}; η_leaf::Real = 1.0, max_depth::Int = 120) where F
    fac = 1 + 2 * Float64(η_leaf)
    for b in roots
        if b.ref == 0
            isempty(tix) || _near_box!(leaf!, g, ru, rv, T, ws, b, tix, fac, max_depth)
        else
            one = _near_take!(ws); push!(one, b.ref)
            _near_box!(leaf!, g, ru, rv, T, ws, b, one, fac, max_depth)
            _near_give!(ws, one)
        end
    end
    return nothing
end

# one box for the targets tix: exclusions first (dropped, or held: split for their target), then, for the others, the
# hand-off of a box too narrow in an absolute direction, or admission and splitting
function _near_box!(leaf!::F, g, ru, rv, T, ws, b::_NearBox, tix::Vector{Int}, fac::Float64, max_depth::Int) where F
    rest = _near_take!(ws); held = _near_take!(ws)
    for t in tix
        s = _excl_state(b, T.excl[t])
        s == 0 ? push!(rest, t) : s == 2 && push!(held, t)
    end
    isempty(held) || _near_held!(leaf!, g, ru, rv, T, ws, b, held, fac, max_depth)
    if !isempty(rest)
        nu = _narrow(b.ou, b.ua, b.ub); nv = _narrow(b.ov, b.va, b.vb)
        if nu || nv
            _near_handoff!(leaf!, g, ru, rv, T, ws, b, rest, nu, nv, fac, max_depth)
        else
            _near_admit!(leaf!, g, ru, rv, T, ws, b, rest, fac, max_depth)
        end
    end
    _near_give!(ws, rest); _near_give!(ws, held)
    return nothing
end

# A box narrow in an absolute direction: each target continues alone with the box rebased there. A narrow interval
# (across a segment end, only where a rule's segments are not dyadic) is first cut at that end, so that relative
# directions are parts of one segment.
function _near_handoff!(leaf!::F, g, ru, rv, T, ws, b::_NearBox, rest::Vector{Int}, nu::Bool, nv::Bool,
                        fac::Float64, max_depth::Int) where F
    if nu && b.ku == 0 || nv && b.kv == 0
        cu = nu && b.ku == 0
        r, a, bb = cu ? (ru, b.ua, b.ub) : (rv, b.va, b.vb)
        s = r.segs[clamp(searchsortedlast(r.segs, (a, Inf)), 1, length(r.segs))][2]   # the end inside (a, bb)
        for (k, x, y) in (_near_piece(r, a, s), _near_piece(r, s, bb))
            c = cu ? _NearBox(k, x, y, b.kv, b.va, b.vb, b.ou, b.ov, b.depth, b.ref) :
                     _NearBox(b.ku, b.ua, b.ub, k, x, y, b.ou, b.ov, b.depth, b.ref)
            _near_box!(leaf!, g, ru, rv, T, ws, c, rest, fac, max_depth)
        end
        return nothing
    end
    one = _near_take!(ws)
    for t in rest
        empty!(one); push!(one, t)
        _near_box!(leaf!, g, ru, rv, T, ws, _rebase_box(b, t, T.ur[t], T.vr[t], nu, nv), one, fac, max_depth)
    end
    _near_give!(ws, one)
    return nothing
end

# whether a geometry's split directions depend on the target (the near targets then split in groups)
_split_per_target(g) = true
_split_per_target(g::_AffineGeom) = false

# admission (leaf! for the far targets) and the split of the box for the near ones, grouped by their split directions
# (one group on an affine panel)
function _near_admit!(leaf!::F, g, ru, rv, T, ws, b::_NearBox, rest::Vector{Int}, fac::Float64, max_depth::Int) where F
    sh = _box_shape(g, b)
    far = _near_take!(ws); near = _near_take!(ws)
    for t in rest
        (b.depth >= max_depth || _admit(g, b, T, t, sh, fac)) ? push!(far, t) : push!(near, t)
    end
    isempty(far) || leaf!(b, far)
    if !isempty(near) && !_split_per_target(g)
        su, sv = _split_dirs(g, b, T, near[1], sh)
        su || sv || (su = sv = true)                                # (a geometry that chooses neither: both)
        _near_split!(leaf!, g, ru, rv, T, ws, b, near, su, sv, fac, max_depth)
    elseif !isempty(near)
        grp = _near_take!(ws)
        for (su, sv) in ((true, true), (true, false), (false, true))
            empty!(grp)
            for t in near
                d = _split_dirs(g, b, T, t, sh)
                (d == (su, sv) || (su, sv) == (true, true) && d == (false, false)) && push!(grp, t)
            end
            isempty(grp) || _near_split!(leaf!, g, ru, rv, T, ws, b, grp, su, sv, fac, max_depth)
        end
        _near_give!(ws, grp)
    end
    _near_give!(ws, far); _near_give!(ws, near)
    return nothing
end

# The children of the box in the chosen directions that can split in its representation. When none can, those
# directions are rebased (again, in a relative box) and each target continues alone; a box that cannot change at all
# (an empty relative interval: never, for a depth cap below ~1000) is admitted.
function _near_split!(leaf!::F, g, ru, rv, T, ws, b::_NearBox, grp::Vector{Int}, su::Bool, sv::Bool,
                      fac::Float64, max_depth::Int) where F
    cu = su && _can_split(b.ku, b.ua, b.ub); cv = sv && _can_split(b.kv, b.va, b.vb)
    if !cu && !cv
        one = _near_take!(ws)
        for t in grp
            empty!(one); push!(one, t)
            bt = _rebase_box(b, t, T.ur[t], T.vr[t], su, sv)
            bt == _NearBox(b.ku, b.ua, b.ub, b.kv, b.va, b.vb, b.ou, b.ov, b.depth, t) ? leaf!(b, one) :
                _near_box!(leaf!, g, ru, rv, T, ws, bt, one, fac, max_depth)
        end
        _near_give!(ws, one)
        return nothing
    end
    u1, u2, hu = cu ? _near_dir_split(ru, b.ku, b.ua, b.ub) : ((b.ku, b.ua, b.ub), (b.ku, b.ua, b.ub), false)
    v1, v2, hv = cv ? _near_dir_split(rv, b.kv, b.va, b.vb) : ((b.kv, b.va, b.vb), (b.kv, b.va, b.vb), false)
    depth = b.depth + (hu || hv)
    for (k1, a1, b1) in (cu ? (u1, u2) : (u1,)), (k2, a2, b2) in (cv ? (v1, v2) : (v1,))
        _near_box!(leaf!, g, ru, rv, T, ws, _NearBox(k1, a1, b1, k2, a2, b2, b.ou, b.ov, depth, b.ref), grp, fac, max_depth)
    end
    return nothing
end

# Boxes overlapping the exclusion rectangles of the held targets (absolute boxes): clusters peeled for all of them
# alike, and the rest per target, in the physically longer direction that extends past its rectangle e: halved while
# longer than twice e's extent there, then cut at e's sides (a quadtree ring around e, its pieces apart from e or inside)
function _near_held!(leaf!::F, g, ru, rv, T, ws, b::_NearBox, held::Vector{Int}, fac::Float64, max_depth::Int) where F
    if b.ku < 0 || b.kv < 0
        us = b.ku < 0 ? _near_peel(ru, b.ku) : ((b.ku, b.ua, b.ub),)
        vs = b.kv < 0 ? _near_peel(rv, b.kv) : ((b.kv, b.va, b.vb),)
        for (k1, a1, b1) in us, (k2, a2, b2) in vs
            _near_box!(leaf!, g, ru, rv, T, ws, _NearBox(k1, a1, b1, k2, a2, b2, b.ou, b.ov, b.depth, 0), held, fac, max_depth)
        end
        return nothing
    end
    sh = _box_shape(g, b)
    one = _near_take!(ws)
    for t in held
        empty!(one); push!(one, t)
        e = T.excl[t]
        ext_u = b.ua < e[1] || b.ub > e[2]; ext_v = b.va < e[3] || b.vb > e[4]
        split_u = ext_u && (!ext_v || sh.lu >= sh.lv)
        r, (k, a, bb), lo, hi = split_u ? (ru, (b.ku, b.ua, b.ub), e[1], e[2]) : (rv, (b.kv, b.va, b.vb), e[3], e[4])
        if bb - a > 2 * (hi - lo)
            p1, p2, _ = _near_dir_split(r, k, a, bb)
            for p in (p1, p2)
                _near_held_child!(leaf!, g, ru, rv, T, ws, b, split_u, p, b.depth + 1, one, fac, max_depth)
            end
        else
            x0 = a
            for x in (lo, hi, bb)
                a < x < bb || x == bb || continue
                x > x0 || continue
                _near_held_child!(leaf!, g, ru, rv, T, ws, b, split_u, k == 0 ? _near_piece(r, x0, x) : (k, x0, x),
                                  b.depth, one, fac, max_depth)
                x0 = x
            end
        end
    end
    _near_give!(ws, one)
    return nothing
end

_near_held_child!(leaf!::F, g, ru, rv, T, ws, b::_NearBox, split_u::Bool, p, depth::Int, tix, fac, max_depth) where F =
    _near_box!(leaf!, g, ru, rv, T, ws,
               split_u ? _NearBox(p[1], p[2], p[3], b.kv, b.va, b.vb, b.ou, b.ov, depth, 0) :
                         _NearBox(b.ku, b.ua, b.ub, p[1], p[2], p[3], b.ou, b.ov, depth, 0), tix, fac, max_depth)

"""
    _near_sep(geom, box, T, t, fu, fv) -> NTuple{3, Float64}

x - y for target t and the point at offsets (fu, fv) from the box's lower corner: the parameter steps from t's foot
are (o + a - foot) + f (_foot_diff, then the offset), the step y - y(foot) from them, and x - y = w - step.
"""
@inline function _near_sep(g::_AffineGeom, b::_NearBox, T::_NearTargets, t::Int, fu::Float64, fv::Float64)
    ur = T.ur[t]; vr = T.vr[t]
    s = _step(g, ur, vr, _foot_diff(b.ou, b.ua, ur) + fu, _foot_diff(b.ov, b.va, vr) + fv)
    return (T.w[1, t] - s[1], T.w[2, t] - s[2], T.w[3, t] - s[3])
end

# |d|² of a separation, an error at 0: a leaf point on the target (or so close that r² underflows) has no finite kernel,
# and a coincident pair is the node rule's to skip (the near builder) or an analytically zero row, never a leaf's
@noinline _near_on_point(t, panel) = throw(ErrorException("near walk: target $t on a leaf point of panel $panel"))
@inline function _near_r2(d::NTuple{3, Float64}, t::Int, panel)
    r2 = d[1] * d[1] + d[2] * d[2] + d[3] * d[3]
    r2 > 0 || _near_on_point(t, panel)
    return r2
end

# ---- The leaf contraction ----
# An admitted box adds ∫_leaf K(x_t - y) φ_i(u) φ_j(v) J du dv to the rows of its far targets t: each direction's map G
# (basis × points: the moment builder's, or a part of one segment's, see above), the kernel at the points times the
# Jacobian (u point × target × v point: K), then Gu K and (Gu K) Gvᵀ by two GEMMs, the second needing no permutation
# in this layout, and a scatter-add into R (nb_u × all targets × nb_v). The separation x - y of every point is
# _near_sep's: w - step from the target's foot, the parameter steps (o + a - foot) + offset (exact relative to the
# distance however small, in absolute and relative boxes alike), with the loop invariants hoisted out without changing
# a bit. A relative box (the hand-off: ref = t) is one target's leaf, the same contraction with one target.

# the map of one direction (k, a, b) of a box with origin o: (points as offsets from its lower bound o + a, map G)
function _near_dir_map!(d::_NearDirWS, r::TensorRule1D, tb::_TensorNearTables, k::Int, o::_Origin, a::Float64, b::Float64)
    nb = size(tb.pk[1], 1)
    k < 0 && return view(tb.cx[-k], 1:TENSOR_NEAR_Q), view(tb.clu[-k], 1:nb, 1:TENSOR_NEAR_Q)   # (absolute, from 0)
    _near_dir_ws!(d, length(r.z0), nb)
    if k == 0
        # the hand-off cuts an interval at its segment end before rebasing: an interval is always absolute
        o.t1 == 0 || throw(ErrorException("near walk: an interval across segments in a relative box"))
        return _moment_map!(view(d.G, 1:nb, 1:TENSOR_NEAR_Q), r, tb, a, 0.0, b - a, d)
    end
    return _near_part_map!(d, r, tb, k, o, a, b)
end

# A part [o + a, o + b] of segment k: the whole segment by its own nodes (nz ≥ TENSOR_NEAR_M; the whole weighted segment
# at the edge by its cached halves), else TENSOR_NEAR_M Gauss points of the leaf: Gauss-Jacobi for s^pw on a part from
# s = 0, Gauss-Legendre with s^pw in the weights otherwise; the segment's Lagrange basis at the points, from the leaf's
# lower bound in the segment's coordinate, ((o - s_a) + a) + offset (_foot_diff: exact near the leaf, Sterbenz)
function _near_part_map!(d::_NearDirWS, r::TensorRule1D, tb::_TensorNearTables, k::Int, o::_Origin, a::Float64, b::Float64)
    sa, sb = r.segs[k]
    nz = length(r.z0); nb = size(tb.pk[k], 1); M = TENSOR_NEAR_M
    if o.t1 == 0 && a == sa && b == sb
        r.pw != 0 && sa == 0 && return view(tb.wx, 1:2M), view(tb.wseg, 1:nb, 1:2M)
        if nz >= M
            pts = view(d.pts, 1:nz); fx = tb.fx[k]
            @inbounds for i in 1:nz
                pts[i] = fx[i] - sa
            end
            return pts, view(tb.seg[k], 1:nb, 1:nz)
        end
    end
    pts = view(d.pts, 1:M); wts = view(d.wts, 1:M)
    if r.pw != 0 && o.t1 == 0 && a == 0
        zj, wj = tb.gj
        sc = (b / 2)^(r.pw + 1)
        @inbounds for q in 1:M
            pts[q] = b * (1 + zj[q]) / 2; wts[q] = sc * wj[q]
        end
    else
        zm, wm = TENSOR_NEAR_GL
        h = b - a; s0 = _origin_value(o) + a                     # (s^pw: the rounded parameter is accurate enough)
        @inbounds for q in 1:M
            pts[q] = h * (1 + zm[q]) / 2
            wts[q] = r.pw == 0 ? h / 2 * wm[q] : h / 2 * wm[q] * (s0 + pts[q])^r.pw
        end
    end
    x0 = _foot_diff(o, a, sa); L = sb - sa
    B = view(d.B, 1:nz, 1:M)
    @inbounds for q in 1:M
        sm = _barycentric!(view(B, :, q), r.z0, r.bw, 2 * (x0 + pts[q]) / L - 1)
        f = wts[q] / sm
        for i in 1:nz
            B[i, q] *= f
        end
    end
    G = view(d.G, 1:nb, 1:M)
    mul!(G, tb.pk[k], B)
    return pts, G
end

# the first n entries of the buffer b (grown to n) as an array of size dims
function _near_buf(b::Vector{Float64}, dims::Int...)
    n = prod(dims)
    length(b) < n && resize!(b, n)
    return reshape(view(b, 1:n), dims)
end

# the kernels: Dᵀ n·(x - y) / (4π |x - y|³), the single layer 1 / (4π |x - y|), or any callable kern(x - y); `s` the
# Jacobian (over 4π for the two)
_near_kscale(::Union{Val{:dt}, Val{:sl}}, J::Float64) = J / (4π)
_near_kscale(kern, J::Float64) = J
@inline _near_kval(::Val{:sl}, s, n1, n2, n3, d1, d2, d3, r2) = s / sqrt(r2)
@inline _near_kval(::Val{:dt}, s, n1, n2, n3, d1, d2, d3, r2) = s * (n1 * d1 + n2 * d2 + n3 * d3) / (r2 * sqrt(r2))
@inline _near_kval(kern::F, s, n1, n2, n3, d1, d2, d3, r2) where F = s * kern((d1, d2, d3))
_near_nrm(nrm::Matrix{Float64}, t::Int) = @inbounds (nrm[1, t], nrm[2, t], nrm[3, t])
_near_nrm(::Nothing, t::Int) = (0.0, 0.0, 0.0)

# The kernel times the Jacobian at the point du (u offset from the target's foot) of column dv, and r²: x - y =
# w - step(foot; du, dv) as _step forms it, the terms in v (e = dv b, udv = u_r dv) hoisted by the caller, which
# changes no bit. J a number is a parallelogram's (c = 0: the term u v c of _step is +0 and left out, the same bits),
# already over 4π for the two kernels (_near_kscale); else the matrix of J at the leaf's points (a bilinear panel).
@inline function _near_kpoint(kern::F, J, i::Int, j::Int, du::Float64, dv::Float64, udv::Float64, vr::Float64, w, e, a, c,
                              n) where F
    if J isa Float64
        d1 = w[1] - (du * a[1] + e[1]); d2 = w[2] - (du * a[2] + e[2]); d3 = w[3] - (du * a[3] + e[3])
        s = J
    else
        X = (udv + vr * du) + du * dv
        d1 = w[1] - ((du * a[1] + e[1]) + X * c[1]); d2 = w[2] - ((du * a[2] + e[2]) + X * c[2])
        d3 = w[3] - ((du * a[3] + e[3]) + X * c[3])
        s = _near_kscale(kern, J[i, j])
    end
    r2 = d1 * d1 + d2 * d2 + d3 * d3
    return _near_kval(kern, s, n[1], n[2], n[3], d1, d2, d3, r2), r2
end

# K[i, f, j] = J(u_i, v_j) kern(x_t - y(u_i, v_j)) for t = far[f], at the offsets pu[i], pv[j] from the box's lower
# corner (J a number for a parallelogram, a matrix for a bilinear panel). An error at r² = 0 (_near_r2's). A callable
# kern is called in order (v point, target, u point), the two kernels vectorized.
function _near_kernel!(K, kern::F, g::_AffineGeom, J::Union{Float64, AbstractMatrix{Float64}}, b::_NearBox,
                       T::_NearTargets, far::Vector{Int}, pu, pv, panel::Int) where F
    Js = J isa Float64 ? _near_kscale(kern, J) : J
    @inbounds for j in eachindex(pv), (f, t) in enumerate(far)
        ur = T.ur[t]; vr = T.vr[t]
        du0 = _foot_diff(b.ou, b.ua, ur)
        dv = _foot_diff(b.ov, b.va, vr) + pv[j]
        e = (dv * g.b[1], dv * g.b[2], dv * g.b[3]); udv = ur * dv
        w = (T.w[1, t], T.w[2, t], T.w[3, t])
        n = _near_nrm(T.nrm, t)
        bad = 0.0
        if kern isa Val
            @simd for i in eachindex(pu)
                k, r2 = _near_kpoint(kern, Js, i, j, du0 + pu[i], dv, udv, vr, w, e, g.a, g.c, n)
                bad += ifelse(r2 > 0, 0.0, 1.0)
                K[i, f, j] = k
            end
        else
            for i in eachindex(pu)
                k, r2 = _near_kpoint(kern, Js, i, j, du0 + pu[i], dv, udv, vr, w, e, g.a, g.c, n)
                bad += ifelse(r2 > 0, 0.0, 1.0)
                K[i, f, j] = k
            end
        end
        bad == 0 || _near_on_point(t, panel)
    end
    return K
end

"""
    _near_leaf!(R, geom, kern, box, far, T, ws, ru, rv, tu, tv, panel)

R[:, t, :] += the leaf `box` of the panel (geometry `geom`, rules ru, rv with their near tables tu, tv) at its far
targets t ∈ `far`, in P's node basis (nb_u × nb_v): kern = Val(:dt) (n·(x - y) / (4π r³), T's normals), Val(:sl)
(1 / (4π r)) or any callable kern(x - y) (the Jacobian applied outside it), specialized behind this function barrier.
`panel` names the panel in the error of a leaf point at r² = 0.
"""
function _near_leaf!(R::AbstractArray{Float64, 3}, g::_AffineGeom, kern::F, b::_NearBox, far::Vector{Int},
                     T::_NearTargets, ws::_NearWS, ru::TensorRule1D, rv::TensorRule1D, tu::_TensorNearTables,
                     tv::_TensorNearTables, panel::Int) where F
    pu, Gu = _near_dir_map!(ws.u, ru, tu, b.ku, b.ou, b.ua, b.ub)
    pv, Gv = _near_dir_map!(ws.v, rv, tv, b.kv, b.ov, b.va, b.vb)
    mu, mv, nf = length(pu), length(pv), length(far)
    nbu, nbv = size(Gu, 1), size(Gv, 1)
    K = _near_buf(ws.K, mu, nf, mv)
    if g.c == (0.0, 0.0, 0.0)                                # a parallelogram: J is the same at every point
        _near_kernel!(K, kern, g, _jac(g, 0.0, 0.0), b, T, far, pu, pv, panel)
    else
        J = _near_buf(ws.J, mu, mv)
        u0 = _origin_value(b.ou) + b.ua; v0 = _origin_value(b.ov) + b.va
        @inbounds for j in 1:mv, i in 1:mu
            J[i, j] = _jac(g, u0 + pu[i], v0 + pv[j])
        end
        _near_kernel!(K, kern, g, J, b, T, far, pu, pv, panel)
    end
    A1 = _near_buf(ws.A1, nbu, nf * mv)
    mul!(A1, Gu, reshape(K, mu, nf * mv))
    A2 = _near_buf(ws.A2, nbu * nf, nbv)
    mul!(A2, reshape(A1, nbu * nf, mv), transpose(Gv))
    A = reshape(A2, nbu, nf, nbv)
    @inbounds for j in 1:nbv, (f, t) in enumerate(far), i in 1:nbu
        R[i, t, j] += A[i, f, j]
    end
    return nothing
end

"""
    _near_rows!(R, geom, ru, rv, T, ws, kern; tix, roots, η_leaf = 1, max_depth = 120, panel = 0) -> R

R[:, t, :] += the near rows of the panel (geometry `geom`, rules ru, rv) at the targets `tix` of T (default all), in
the node basis: R is nb_u × (all targets of T) × nb_v, the entry of node (i_u, j_v) at R[i_u, t, j_v]. The walk
_near_walk! from `roots` (default _near_roots(ru, rv)) with _near_leaf! at its leaves; `kern` Val(:dt), Val(:sl) or a
callable (see _near_leaf!). `ws` one task's workspace.
"""
function _near_rows!(R::AbstractArray{Float64, 3}, g::_AffineGeom, ru::TensorRule1D, rv::TensorRule1D, T::_NearTargets,
                     ws::_NearWS, kern::F; tix::Vector{Int} = collect(eachindex(T.ur)),
                     roots::Vector{_NearBox} = _near_roots(ru, rv), η_leaf::Real = 1.0, max_depth::Int = 120,
                     panel::Int = 0) where F
    size(R) == (size(ru.P, 2), length(T.ur), size(rv.P, 2)) ||
        throw(DimensionMismatch("_near_rows!: R must be $((size(ru.P, 2), length(T.ur), size(rv.P, 2))), got $(size(R))"))
    kern isa Val{:dt} && T.nrm === nothing && throw(ArgumentError("_near_rows!: Dᵀ rows need the targets' normals"))
    tu, tv = _tensor_near_tables(ru), _tensor_near_tables(rv)
    _near_walk!(g, ru, rv, T, ws, tix, roots; η_leaf, max_depth) do b, far
        _near_leaf!(R, g, kern, b, far, T, ws, ru, rv, tu, tv, panel)
    end
    return R
end

# ---- Targets of the near traversal ----
# A node of panel Pt as a target of P: x = y_P(ur, vr) + w. A node near a GCQ side of its own panel (u = 0 or v = 0,
# where the rule's nodes crowd the edge) that lies on a side of P is placed through that side: its foot on Pt's side,
# moved to P's side line (λ, by projection), and w its own step from the foot by Pt's map, so that its distance from the
# shared edge is exact however small (the planar `_flat_target` construction). The two panels' versions of the side
# differ by a residual r (rounding, or more if the sides only look alike); it is dropped (w = the step) only where the
# geometry supplies one exact line [R5-3]: TensorPanel sides axis-aligned along the same axis, with the same two fixed
# coordinates (==) and overlapping running intervals (a coarse side and a fine piece of it alike; equal endpoints are
# the shortcut for one segment). Polyhedron panels keep it (w = step + r): their sides come from two faces' maps. A
# geometry-scoped side id only locates the candidate side: (geom_id, curve id) for polyhedron panels, the sides of a
# TensorPanel within the old line tolerance otherwise. Everything is formed in the panels' affine representations
# (_AffineGeom), never from `lmap` (which _affine_coeffs reproduces to ~4 eps only), so an own node lies exactly on y.

# side j of an affine panel as the line q0 + λ d, λ ∈ [0, 1] (j = 1..4: u = 0, v = 0, u = 1, v = 1, the order of
# side_curves), and the parameters of its point λ
_affine_side_line(g::_AffineGeom, j::Int) =
    j == 1 ? (g.o, g.b) : j == 2 ? (g.o, g.a) : j == 3 ? (g.o .+ g.a, g.b .+ g.c) : (g.o .+ g.b, g.a .+ g.c)
_affine_side_uv(j::Int, λ::Float64) = j == 1 ? (0.0, λ) : j == 2 ? (λ, 0.0) : j == 3 ? (1.0, λ) : (λ, 1.0)

# a TensorPanel's side j as its two corners (absolute)
_tensor_side(p::TensorPanel, j::Int) =
    j == 1 ? (p.corners[1], p.corners[4]) : j == 2 ? (p.corners[1], p.corners[2]) :
    j == 3 ? (p.corners[2], p.corners[3]) : (p.corners[4], p.corners[3])

# whether two TensorPanel sides (pairs of absolute corners) lie on one exact line: equal endpoints, or axis-aligned
# along the same axis with the same two fixed coordinates and overlapping running intervals
function _tensor_common_line(s1, s2)
    (s1 == s2 || s1 == (s2[2], s2[1])) && return true
    ax(s) = (d = findall(i -> s[1][i] != s[2][i], 1:3); length(d) == 1 ? d[1] : 0)
    a = ax(s1)
    (a != 0 && ax(s2) == a) || return false
    all(i -> i == a || s1[1][i] == s2[1][i], 1:3) || return false
    lo1, hi1 = minmax(s1[1][a], s1[2][a]); lo2, hi2 = minmax(s2[1][a], s2[2][a])
    return max(lo1, lo2) < min(hi1, hi2)
end

# P's side holding Pt's side jt (1: u = 0, 2: v = 0), and whether the two are one exact line; (0, false) for none.
# Polyhedron panels: the side with the same curve of the same geometry
function _shared_side(P::CurvedPanel{<:_BilinearMap}, g, Pt::CurvedPanel{<:_BilinearMap}, gt, at, jt, tol)
    c = Pt.lmap.side_curves[jt]
    (c == 0 || P.lmap.geom_id != Pt.lmap.geom_id) && return 0, false
    j = findfirst(==(c), P.lmap.side_curves)
    return j === nothing ? 0 : j, false
end

# TensorPanels: a side of P parallel to Pt's side (to 1e-10) and through its line (within tol) locates it
function _shared_side(P::TensorPanel, g, Pt::TensorPanel, gt, at, jt, tol)
    p0, e = _affine_side_line(gt, jt); p0 = at .+ p0
    for j in 1:4
        q0, d = _affine_side_line(g, j)
        dd = _dot3(d, d)
        dd > 0 && _norm3(_cross3(e, d)) <= 1e-10 * _norm3(e) * sqrt(dd) && _norm3(_cross3(p0 .- q0, d)) <= tol * sqrt(dd) ||
            continue
        return j, _tensor_common_line(_tensor_side(P, j), _tensor_side(Pt, jt))
    end
    return 0, false
end
_shared_side(P, g, Pt, gt, at, jt, tol) = 0, false

"""
    _near_target(P, g, Pt, gt, at, ut, vt, x; tol) -> (ur, vr, w)

The node (ut, vt) of panel Pt (affine geometry gt, its anchor at `at` in P's anchor frame, its position `x` in that
frame) as a target of P (geometry g): P's own node at its parameters (w = 0); through a shared side (see the section's
header; `tol` the line tolerance that locates a TensorPanel's side); else _near_point.
"""
function _near_target(P, g::_AffineGeom, Pt, gt::_AffineGeom, at, ut::Float64, vt::Float64, x;
                      tol::Real = 1e-12 * (g.diam + _norm3(P.anchor)))
    P === Pt && return ut, vt, (0.0, 0.0, 0.0)
    wu = _step(gt, 0.0, vt, ut, 0.0)                 # the node from its foot on Pt's side u = 0
    wv = _step(gt, ut, 0.0, 0.0, vt)                 # and on its side v = 0
    order = _norm3(wu) <= _norm3(wv) ? ((1, is_gcq(Pt.ru), wu), (2, is_gcq(Pt.rv), wv)) :
                                       ((2, is_gcq(Pt.rv), wv), (1, is_gcq(Pt.ru), wu))
    for (jt, gcq, w) in order
        gcq || continue
        j, exact = _shared_side(P, g, Pt, gt, at, jt, tol)
        j == 0 && continue
        f = jt == 1 ? at .+ gt.o .+ vt .* gt.b : at .+ gt.o .+ ut .* gt.a     # the foot, in P's frame
        q0, d = _affine_side_line(g, j)
        ur, vr = _affine_side_uv(j, _dot3(f .- q0, d) / _dot3(d, d))
        exact && return ur, vr, w
        return ur, vr, w .+ (f .- _point(g, ur, vr))
    end
    return _near_point(P, g, x)
end

"""
    _near_point(P, g, x) -> (ur, vr, w)

Any other point x (P's anchor frame) as a target of P: on a TensorPanel its projection on the panel's plane clamped to
the panel, w the rest (tensor_near_row's), keeping a target's height above the panel to relative precision; on a
polyhedron panel the foot (0, 0) and w = x - y(0, 0) (the planar walk's).
"""
function _near_point(P::TensorPanel, g::_AffineGeom, x)
    r0 = x .- P.o
    ut = dot(r0, P.eu) / P.Lu; vt = dot(r0, P.ev) / P.Lv; h = dot(r0, P.normal)
    cu = clamp(ut, 0.0, 1.0); cv = clamp(vt, 0.0, 1.0)
    return cu, cv, ((ut - cu) * P.Lu) .* P.eu .+ ((vt - cv) * P.Lv) .* P.ev .+ h .* P.normal
end
_near_point(P, g::_AffineGeom, x) = 0.0, 0.0, NTuple{3, Float64}(x) .- g.o
