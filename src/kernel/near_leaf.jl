# The weighted moment builder and the leaf contraction: a leaf of the near traversal maps its values to the panel's node
# basis and adds its kernel contributions to the rows of its far targets. Included after near_walk.jl, whose boxes,
# targets and workspace it takes, and before near_self.jl, which drives it for the self rows.

# ---- The weighted moment builder ----
# A leaf of the near traversal (near_walk.jl) maps its point values to the panel's node basis, per direction (nb × points, the
# weights included). One accuracy policy:
# - a cluster [0, s_k] or an interval across segment ends: the kernel interpolated at the TENSOR_NEAR_Q Gauss-Legendre
#   points of the leaf, and the moments ∫ φ_j ℓ_q of the basis against their Lagrange polynomials ℓ_q integrated
#   exactly, piece by piece (a segment ∩ the leaf), by _moment_map!. The basis has kinks or jumps at segment ends, where
#   a quadrature of the product K φ_j on the whole leaf would converge slowly; the moments leave only the kernel's
#   interpolation error, ~ρ^-Q for the Bernstein parameter ρ of the target (ρ ≥ 3 + √8 ≈ 5.83 at the admission
#   d ≥ 3 × circumradius of an affine leaf: ≈ 1.6e-14 for Q = 18, against ≈ 6e-10 for 12 points; an estimate, the
#   accuracy is the reference tests'). Clusters use the cached tables `clu`/`cx`, which are this builder's maps;
# - a part of one segment: the leaf's _near_part_order(nz) = max(16, ⌈(nz + 18)/2⌉) Gauss points with the segment's
#   Lagrange basis (a polynomial of the segment's degree: no high modes; owner decision 2026-12-06 on limitation L2: 12
#   points erred by up to 1.5e-11 of Σ|row| at the admission boundary; ruling R-z: the exponent 2m - nz + 1 at least
#   19 above), or the segment's own nodes for a whole segment of as many nodes as that order or more (of fewer, the
#   order's points too: 12 own nodes erred as 12 points do, 16 own nodes by ρ^-17);
#   the whole weighted segment at the edge never by its own (interpolatory) node weights, but split into a Gauss-Jacobi
#   and a Gauss-Legendre half of the leaf order's points each, as the curved rows split it (gcq_curved_near.jl), its map
#   cached (`wx`, `wseg`); a weighted part [a, b] with 0 < a and b > 2a (no graded grid has one) by the moment builder,
#   as a weighted piece always is.
# Points are offsets from the leaf's lower bound, and a basis coordinate is formed from the leaf's lower bound in the
# segment's own coordinate (never as a small offset from an unrelated coordinate, such as the target's: on a segment
# [0, 5.7e-14] the points of offsets from a target's 0.4 lie on a grid of 1e-3 of the segment).

# grow the buffers for a rule with nz fine nodes per segment and nb basis functions
function _near_dir_ws!(d::_NearDirWS, nz::Int, nb::Int)
    np = max(2 * _near_part_order(nz), TENSOR_NEAR_Q)       # a leaf direction's points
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
then analytic in a Bernstein ellipse of parameter ≥ 3 + √8 around each), whatever the grid. The traversal calls it with
c = the leaf's lower bound and a = 0, so that the points are offsets from that bound (exact relative to the leaf); the
tables call it with c = a = 0 for each cluster [0, s_k] (`tb.cx[k]`, `tb.clu[k]`), and read nothing of `tb` but pk, qz,
qbw, mgl and mgj. `ws` is one direction's buffers (_NearDirWS).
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

# The whole weighted segment k0 = [0, s] (pw ≠ 0) as a leaf: the leaf order's Gauss-Jacobi gj on [0, s/2] and
# Gauss-Legendre (gl; s^pw in the weights) on [s/2, s], with the segment's Lagrange basis (a part of one segment): its
# points (offsets from 0) and map (nb × 2M, pk times the basis and the weights). Its own nodes integrate s^pw exactly
# only against degree nz - 1 (their weights are interpolatory), which left up to 2.3e-7 of max|row| on the curved rows
# (gcq_curved_near.jl, whose split this is).
function _weighted_segment_map(r::TensorRule1D, k0::Int, gj, gl, pk::Matrix{Float64})
    M = length(gl[1]); nz = length(r.z0)
    s = r.segs[k0][2]; hs = s / 2
    pts = zeros(2M); wts = zeros(2M); B = zeros(nz, 2M)
    zj, wj = gj; zm, wm = gl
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

# ---- The leaf contraction ----
# An admitted box adds ∫_leaf K(x_t - y) φ_i(u) φ_j(v) J du dv to the rows of its far targets t: each direction's map G
# (basis × points: the moment builder's, or a part of one segment's, see above), the kernel at the points times the
# Jacobian (u point × target × v point: K), then Gu K_t Gvᵀ for all the leaf's targets t by two products over the batch
# (u first or v first, whichever takes fewer operations: the leaf's shapes choose), and a scatter-add into R (nb_u × all
# targets × nb_v). The products are _fma_mul!'s, whose every entry is one fma chain in order and depends on its own row
# and column alone: the bits of a target's row do not depend on how many targets share its leaves or where it sits among
# them, so that a row is the same in any batch (the exact tier of reuse, solver/product_near.jl, shares rows across
# batches). BLAS did not keep that: it blocks a product by its operands' sizes, and a GL(18) × GL(18) Dᵀ row computed
# with nine targets differed from the same row alone by 3.4e-21. (A target's leaves come in the same order in any batch:
# the walk visits its boxes depth-first in one order, whichever other targets go down the same boxes.) The cost against
# two OpenBLAS GEMMs: +4 % on the Dᵀ rows, -1 % on the self rows of the cube nlev 4 (one thread). The separation x - y
# of every point is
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

# A part [o + a, o + b] of segment k: the whole segment by its own nodes (nz ≥ NEAR_PART_M; the whole weighted segment
# at the edge by its cached halves), else the leaf order's _near_part_order(nz) Gauss points of the leaf (the tables'
# pgl, pgj): Gauss-Jacobi for s^pw on a part from s = 0, Gauss-Legendre with s^pw in the weights otherwise; the
# segment's Lagrange basis at the points, from the leaf's lower bound in the segment's coordinate, ((o - s_a) + a) +
# offset (_foot_diff: exact near the leaf, Sterbenz). The
# weights s^pw (and a segment's own nodes) need a part [α, β] with β ≤ 2α, as every part of a graded grid's segments is
# (dyadic, or cells halved): a weighted part [a, b] with 0 < a and b > 2a, which only other grids have, is the moment
# builder's, which halves it to such pieces (as 12 Gauss points it erred by 2e-11 of Σ|row| at b = 3a, 4e-2 at 1.8e6 a:
# test near_rows_nondyadic_walk). A relative part is never one: it is a few ulps of its position wide.
function _near_part_map!(d::_NearDirWS, r::TensorRule1D, tb::_TensorNearTables, k::Int, o::_Origin, a::Float64, b::Float64)
    sa, sb = r.segs[k]
    nz = length(r.z0); nb = size(tb.pk[k], 1); M = length(tb.pgl[1])
    r.pw != 0 && o.t1 == 0 && a > 0 && b > 2 * a &&
        return _moment_map!(view(d.G, 1:nb, 1:TENSOR_NEAR_Q), r, tb, a, 0.0, b - a, d)
    if o.t1 == 0 && _near_part_tabled(r, tb, k, a, b)
        r.pw != 0 && sa == 0 && return view(tb.wx, 1:2M), view(tb.wseg, 1:nb, 1:2M)
        pts = view(d.pts, 1:nz); fx = tb.fx[k]
        @inbounds for i in 1:nz
            pts[i] = fx[i] - sa
        end
        return pts, view(tb.seg[k], 1:nb, 1:nz)
    end
    pts = view(d.pts, 1:M); wts = view(d.wts, 1:M)
    if r.pw != 0 && o.t1 == 0 && a == 0
        zj, wj = tb.pgj
        sc = (b / 2)^(r.pw + 1)
        @inbounds for q in 1:M
            pts[q] = b * (1 + zj[q]) / 2; wts[q] = sc * wj[q]
        end
    else
        zm, wm = tb.pgl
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

# ---- The leaf-map cache ----
# whether the map of the absolute part [a, b] of segment k is the tables' own (a view): the whole weighted edge segment
# (by its cached halves), or a whole segment by its own nodes (nz ≥ the leaf order), unless the moment builder takes it
# (a weighted part [a, b] with 0 < a and b > 2a)
@inline function _near_part_tabled(r::TensorRule1D, tb::_TensorNearTables, k::Int, a::Float64, b::Float64)
    (a, b) == r.segs[k] || return false
    r.pw != 0 && a == 0 && return true
    return length(r.z0) >= length(tb.pgl[1]) && !(r.pw != 0 && a > 0 && b > 2 * a)
end

# A direction's map of an absolute box, a part [a, b] of fine segment k (k > 0) or an interval [a, b] across segments
# (k = 0) with origin 0, is the rule's alone: _near_dir_map! forms it from the rule's near tables and (k, a, b) only.
# The walk meets the same parts over and over (the dyadic halves of a panel's segments, for every target, batch and
# panel of one rule: on the cube nlev 4, ~6.5 thousand distinct maps against ~19 million looked up, their forming ~29 %
# of the own-node self rows' time), so each task keeps them: `_NearWS.maps`, one store per workspace (one workspace
# per task, never shared), keyed by the identity of the rule's near tables and (k, a, b). The tables are named by their
# `pk` vector (a cheap identity: an immutable struct's objectid hashes all its fields), checked against the entry's own
# reference, so that a hash shared by two vectors is a miss. That rests on an invariant of _tensor_near_tables_build:
# a `pk` vector is made once per build, and the only other tables holding it (the build's tables without clusters,
# from which the clusters' maps are formed) carry the same leaf fields, which are all a part's or an interval's map
# reads; a constructor that put one `pk` into tables of other leaf rules would break it. A hit is the map that forming
# it again gives, bit for bit: the rows do not change. Three kinds of directions bypass the store: clusters (k < 0) and
# whole segments whose maps are the tables' own (_near_part_tabled: views, nothing to keep), and relative directions
# (origin ≠ 0, a hand-off's box rebased for one target), whose maps depend on that target's origin terms and which are
# not met again. The store is bounded: emptied whenever an entry would take it past `mapcap` floats (NEAR_MAP_CACHE by
# default: 2^22, 32 MB per task, where the cube nlev 4 needs ~3 million), a map larger than the cap is not kept, and
# `_NearWS(map_cache = 0)` disables it. `mapstat` counts (floats held, hits, misses, times emptied); NEAR_MAP_STATS
# sums the counts over a build when asked to (below).
const NEAR_MAP_CACHE = 1 << 22

"""
    _near_dir_map_cached!(ws, d, r, tb, k, o, a, b) -> (pts, G)

_near_dir_map!'s map of the direction (k, a, b) with origin o, from the task's store `ws.maps` when it holds it (see
the section's header), else formed (in `d`) and kept.
"""
function _near_dir_map_cached!(ws::_NearWS, d::_NearDirWS, r::TensorRule1D, tb::_TensorNearTables, k::Int, o::_Origin,
                               a::Float64, b::Float64)
    (ws.mapcap == 0 || k < 0 || o.t1 != 0 || k > 0 && _near_part_tabled(r, tb, k, a, b)) &&
        return _near_dir_map!(d, r, tb, k, o, a, b)
    st = ws.mapstat
    key = (objectid(tb.pk), k, a, b)
    e = get(ws.maps, key, nothing)
    if e !== nothing
        if e[1] === tb.pk
            st[2] += 1
            return view(e[2], 1:length(e[2])), view(e[3], 1:size(e[3], 1), 1:size(e[3], 2))
        end
        delete!(ws.maps, key); st[1] -= length(e[2]) + length(e[3])    # another tables' map under the same hash
    end
    st[3] += 1
    pts, G = _near_dir_map!(d, r, tb, k, o, a, b)
    n = length(pts) + length(G)
    if n <= ws.mapcap
        st[1] + n > ws.mapcap && (empty!(ws.maps); st[1] = 0; st[4] += 1)
        ws.maps[key] = (tb.pk, Vector{Float64}(pts), Matrix{Float64}(G))
        st[1] += n
    end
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
_near_kscale(::Union{Val{:dt}, Val{:sl}, Val{:dl}}, J::Float64) = J / (4π)
_near_kscale(kern, J::Float64) = J
@inline _near_kval(::Val{:sl}, s, n1, n2, n3, d1, d2, d3, r2) = s / sqrt(r2)
@inline _near_kval(::Val{:dt}, s, n1, n2, n3, d1, d2, d3, r2) = s * (n1 * d1 + n2 * d2 + n3 * d3) / (r2 * sqrt(r2))
# For the affine source-normal layer, n·(x - y) is the same at every point of the panel.
@inline _near_kval(::Val{:dl}, s, h, n2, n3, d1, d2, d3, r2) = s * h / (r2 * sqrt(r2))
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
# corner (J a number for a parallelogram, a matrix for a bilinear panel). A callable kern can have a finite value at
# zero separation. The Laplace kernels guard r² = 0 directly. All use (v point, target, u point) order.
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
        kern isa Val{:dl} && (n = (_dot3(n, w), 0.0, 0.0))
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
                bad += ifelse(r2 > 0 || isfinite(k), 0.0, 1.0)
                K[i, f, j] = k
            end
        end
        bad == 0 || _near_on_point(t, panel)
    end
    return K
end

# K (u point × target × v point) of a leaf on an affine panel: a parallelogram's J once, a bilinear panel's at every
# point
function _near_leaf_kernel!(K, kern::F, g::_AffineGeom, b::_NearBox, T::_NearTargets, far::Vector{Int}, pu, pv,
                            ws::_NearWS, panel::Int) where F
    if g.c == (0.0, 0.0, 0.0)                                # a parallelogram: J is the same at every point
        _near_kernel!(K, kern, g, _jac(g, 0.0, 0.0), b, T, far, pu, pv, panel)
    else
        mu, mv = length(pu), length(pv)
        J = _near_buf(ws.J, mu, mv)
        u0 = _origin_value(b.ou) + b.ua; v0 = _origin_value(b.ov) + b.va
        @inbounds for j in 1:mv, i in 1:mu
            J[i, j] = _jac(g, u0 + pu[i], v0 + pv[j])
        end
        _near_kernel!(K, kern, g, J, b, T, far, pu, pv, panel)
    end
    return K
end

# The same on a curved panel (the curved rows' kernel): at the point of offsets (du, dv) from target t's foot (ur, vr)
# (_foot_diff, then the leaf's offset), the Jacobian from the tangents there, and x - y as w - (y(ur + du, vr + dv) -
# y(ur, vr)) from the tangents' path integral (_curved_step), or, for a box whose point p̂ nearest the foot is at least
# GCQ_CURVED_PLAIN × the diameter from the target, the plain difference x - y(u, v) with x = y(ur, vr) + w. A target on
# the panel (w = 0, its normal checked by _near_rows!) takes Dᵀ's n·(x - y) from the map's second derivatives
# (_curved_nd_hess) at the points within GCQ_CURVED_HESS × the diameter of it (curved_geometry_ops.jl): in a box whose
# every point is (its p̂'s distance plus its sides below that radius) x - y and n·(x - y) from one path integral
# (_curved_step_nd), elsewhere point by point. An error at r² = 0 (_near_r2's)
const _CURVED_DT_OFF_PLAIN = 0.02

function _near_leaf_kernel!(K, kern::F, g::_CurvedGeom, b::_NearBox, T::_NearTargets, far::Vector{Int}, pu, pv,
                            ws::_NearWS, panel::Int) where F
    plain = GCQ_CURVED_PLAIN * g.diam; hc = GCQ_CURVED_HESS * g.diam; hc2 = hc^2
    @inbounds for (f, t) in enumerate(far)
        ur = T.ur[t]; vr = T.vr[t]
        w = (T.w[1, t], T.w[2, t], T.w[3, t]); n = _near_nrm(T.nrm, t)
        on = w == (0.0, 0.0, 0.0)
        sh = _curved_shape(g, b, T, t)
        # A close target off a curved chart can also have a nearly tangential
        # displacement. Use the same relative separation in both geometries
        # before taking its small normal component.
        pl = sh.d >= (kern isa Val{:dt} && !on ? _CURVED_DT_OFF_PLAIN * g.diam : plain)
        band = kern isa Val{:dt} && on && sh.d + sh.lu + sh.lv < hc       # (every point of the box within hc)
        x = pl ? _point(g, ur, vr) .+ w : w
        du0 = _foot_diff(b.ou, b.ua, ur); dv0 = _foot_diff(b.ov, b.va, vr)
        if pl && !band && g.surrogate !== nothing
            root = b.ku == b.kv == 1 && b.ua == b.va == 0 && b.ub == b.vb == 1 &&
                   b.ou == b.ov == _ORIGIN0
            _surrogate_plain_leaf!(K, kern, g, f, t, pu, pv, (ur, vr), (du0, dv0), x, n, on, hc2,
                                   ws, root, panel)
            continue
        end
        bad = 0.0
        for j in eachindex(pv), i in eachindex(pu)
            du = du0 + pu[i]; dv = dv0 + pv[j]
            J = _jac(g, ur + du, vr + dv)
            if band
                s, nd = _geom_step_nd(g, (ur, vr), (du, dv), n)
                r2 = _dot3(s, s)
                K[i, f, j] = J * -nd / (4π * r2 * sqrt(r2))
            else
                d = pl ? x .- _point(g, ur + du, vr + dv) : w .- _step(g, ur, vr, du, dv)
                r2 = _dot3(d, d)
                K[i, f, j] = _curved_kval(kern, g, (ur, vr), (du, dv), n, d, r2, J, on && r2 < hc2)
            end
            bad += ifelse(r2 > 0, 0.0, 1.0)
        end
        bad == 0 || _near_on_point(t, panel)
    end
    return K
end

# The tensor abscissae share the first Clenshaw sweep across all points in
# the second direction. The three cached columns are the chart and two
# tangent series evaluated at one u abscissa.
@inline function _surrogate_leaf_column_value(columns, start, count, y)
    a = b = zero(eltype(columns))
    @inbounds for j in count:-1:2
        a, b = muladd(2y, a, columns[start + j] - b), a
    end
    @inbounds return muladd(y, a, columns[start + 1] - b)
end

function _surrogate_plain_leaf!(K, kern, g, f, t, pu, pv, c, δ, x, n, on, hc2, ws, root, panel)
    s = g.surrogate
    cache = ws.curved_root
    m = length(pu)
    # The root's tensor points are shared by targets admitted at the entire
    # GL square. Evaluate at its absolute parameters so cache use is
    # independent of the target order or task that first visits the root.
    if root && cache.coefficients === s.coeffs
        bad = false
        @inbounds for j in eachindex(pv), i in eachindex(pu)
            a = i + (j - 1) * m
            d = x .- Tuple(cache.positions[a])
            r2 = _dot3(d, d)
            K[i, f, j] = _curved_kval(kern, g, c, (δ[1] + pu[i], δ[2] + pv[j]), n, d, r2,
                                     cache.jacobians[a], on && r2 < hc2)
            bad |= !(r2 > 0)
        end
        bad && _near_on_point(t, panel)
        return nothing
    end
    if root
        cache.coefficients = nothing
        resize!(cache.positions, m * length(pv))
        resize!(cache.jacobians, m * length(pv))
    end
    columns = ws.geom_columns
    ny, nu, nv = size(s.coeffs, 2), size(s.cu, 2), size(s.cv, 2)
    resize!(columns, ny + nu + nv)
    bad = false
    @inbounds for i in eachindex(pu)
        du = δ[1] + pu[i]
        u = _surrogate_coordinate(root ? pu[i] : c[1] + du)
        for j in 1:ny
            columns[j] = _surrogate_cheb_column(s.coeffs, u, j)
        end
        for j in 1:nu
            columns[ny + j] = _surrogate_cheb_column(s.cu, u, j)
        end
        for j in 1:nv
            columns[ny + nu + j] = _surrogate_cheb_column(s.cv, u, j)
        end
        for j in eachindex(pv)
            dv = δ[2] + pv[j]
            v = _surrogate_coordinate(root ? pv[j] : c[2] + dv)
            y = _surrogate_leaf_column_value(columns, 0, ny, v)
            d = x .- Tuple(y)
            yu = _surrogate_leaf_column_value(columns, ny, nu, v)
            yv = _surrogate_leaf_column_value(columns, ny + nu, nv, v)
            J = _norm3(_cross3(yu, yv))
            if root
                a = i + (j - 1) * m
                cache.positions[a] = y
                cache.jacobians[a] = J
            end
            r2 = _dot3(d, d)
            K[i, f, j] = _curved_kval(kern, g, c, (du, dv), n, d, r2, J, on && r2 < hc2)
            bad |= !(r2 > 0)
        end
    end
    bad && _near_on_point(t, panel)
    root && (cache.coefficients = s.coeffs)
    return nothing
end
# J K(x - y) at x - y = d (r² = |d|²): Dᵀ with n·(x - y) from the second derivatives at the step Δ from c (hess) or
# from d, the single layer, or a callable kern(d)
_curved_kval(::Val{:sl}, g, c, Δ, n, d, r2, J, hess) = J / (4π * sqrt(r2))
_curved_kval(::Val{:dt}, g, c, Δ, n, d, r2, J, hess) =
    J * (hess ? -_geom_nd_hess(g, c, Δ, n) : _dot3(n, d)) / (4π * r2 * sqrt(r2))
_curved_kval(kern, g, c, Δ, n, d, r2, J, hess) = J * kern(d)

# ---- Products whose entries do not depend on the operands' sizes ----
# C = A B with every entry C[i, j] one fma chain over k = 1 … kk in order from 0, held in a register across k: its bits
# depend on row i of A and column j of B alone, not on the sizes of the operands, nor on which register block computes
# it (a vector lane or a scalar: fma is rounded once either way). The operands by linear index into their storage:
# A[i, k] = A[ao + i + (k - 1) la], B[k, j] = B[bo + 1 + (k - 1) bk + (j - 1) bj], C[i, j] = C[co + i + (j - 1) lc].
# Blocks of MI × NJ entries, MI = 8, 4, 2 or 1 rows and NJ ≤ 8 columns, each block's rows stored contiguously.
#
# A block's MI rows are one explicit vector (NTuple{MI, VecElement{Float64}}, LLVM's <MI x double>) and each step one
# vector fma (llvm.fma: per lane one fma, rounded once, the bits of a scalar fma chain), B's entry broadcast to the
# lanes; a one-row block one scalar fma (Core.Intrinsics.fma_float). Written out rather than left to LLVM's SLP
# vectorizer, which vectorized the former tuple form (fma.(a, b, c) over an NTuple of Float64) when a session compiled
# it, but not in code compiled ahead of time into a package image: there the fmas stayed scalar, and the planar Dᵀ rows
# of the cube nlev 2 took 24 s instead of 16 s with SCTL loaded (its extension's workload reaches the builder).
for N in (2, 4, 8)
    vt = "<$N x double>"
    ir = """
        declare $vt @llvm.fma.v$(N)f64($vt, $vt, $vt)
        define $vt @entry($vt %a, $vt %b, $vt %c) #0 {
          %r = call $vt @llvm.fma.v$(N)f64($vt %a, $vt %b, $vt %c)
          ret $vt %r
        }
        attributes #0 = { alwaysinline }
        """
    @eval @inline _vfma(a::NTuple{$N, VecElement{Float64}}, b::NTuple{$N, VecElement{Float64}},
                        c::NTuple{$N, VecElement{Float64}}) =
        Base.llvmcall(($ir, "entry"), NTuple{$N, VecElement{Float64}},
                      Tuple{NTuple{$N, VecElement{Float64}}, NTuple{$N, VecElement{Float64}}, NTuple{$N, VecElement{Float64}}},
                      a, b, c)
end

for MI in (8, 4, 2), NJ in 1:8
    @eval @inline function _fma_block!(C, co::Int, lc::Int, A, ao::Int, la::Int, B, bo::Int, bk::Int, bj::Int,
                                       i0::Int, j0::Int, kk::Int, ::Val{$MI}, ::Val{$NJ})
        z = ntuple(_ -> VecElement(0.0), Val($MI))
        Base.Cartesian.@nexprs $NJ jj -> c_jj = z
        @inbounds for k in 1:kk
            a = ntuple(l -> VecElement(@inbounds(A[ao + i0 + l + (k - 1) * la])), Val($MI))   # (@inbounds reaches no closure)
            o = bo + 1 + (k - 1) * bk + j0 * bj
            Base.Cartesian.@nexprs $NJ jj -> (b_jj = B[o + (jj - 1) * bj];
                                              c_jj = _vfma(a, ntuple(_ -> VecElement(b_jj), Val($MI)), c_jj))
        end
        @inbounds Base.Cartesian.@nexprs $NJ jj -> for l in 1:$MI
            C[co + i0 + l + (j0 + jj - 1) * lc] = c_jj[l].value
        end
        return nothing
    end
end
for NJ in 1:8
    @eval @inline function _fma_block!(C, co::Int, lc::Int, A, ao::Int, la::Int, B, bo::Int, bk::Int, bj::Int,
                                       i0::Int, j0::Int, kk::Int, ::Val{1}, ::Val{$NJ})
        Base.Cartesian.@nexprs $NJ jj -> c_jj = 0.0
        @inbounds for k in 1:kk
            a = A[ao + i0 + 1 + (k - 1) * la]
            o = bo + 1 + (k - 1) * bk + j0 * bj
            Base.Cartesian.@nexprs $NJ jj -> c_jj = Core.Intrinsics.fma_float(a, Float64(B[o + (jj - 1) * bj]), c_jj)
        end
        @inbounds Base.Cartesian.@nexprs $NJ jj -> (C[co + i0 + 1 + (j0 + jj - 1) * lc] = c_jj)
        return nothing
    end
end

# the rows i0 + 1 … i0 + MI of C, all its n columns: blocks of 8, then one of the rest
@inline function _fma_rows!(C, co, lc, A, ao, la, B, bo, bk, bj, i0, n, kk, mi::Val)
    j0 = 0
    while n - j0 >= 8
        _fma_block!(C, co, lc, A, ao, la, B, bo, bk, bj, i0, j0, kk, mi, Val(8))
        j0 += 8
    end
    r = n - j0
    r == 0 && return nothing
    Base.Cartesian.@nif 7 d -> (r == d) d -> _fma_block!(C, co, lc, A, ao, la, B, bo, bk, bj, i0, j0, kk, mi, Val(d))
    return nothing
end

"""
    _fma_mul!(C, co, lc, A, ao, la, B, bo, bk, bj, m, n, kk) -> C

C (m × n) = A (m × kk) B (kk × n), the operands by linear index (see the section's header), every entry one fma chain
over k in order from 0: the same bits whatever m, n and the entry's place.
"""
function _fma_mul!(C, co::Int, lc::Int, A, ao::Int, la::Int, B, bo::Int, bk::Int, bj::Int, m::Int, n::Int, kk::Int)
    i0 = 0
    while m - i0 >= 8
        _fma_rows!(C, co, lc, A, ao, la, B, bo, bk, bj, i0, n, kk, Val(8))
        i0 += 8
    end
    m - i0 >= 4 && (_fma_rows!(C, co, lc, A, ao, la, B, bo, bk, bj, i0, n, kk, Val(4)); i0 += 4)
    m - i0 >= 2 && (_fma_rows!(C, co, lc, A, ao, la, B, bo, bk, bj, i0, n, kk, Val(2)); i0 += 2)
    m - i0 >= 1 && _fma_rows!(C, co, lc, A, ao, la, B, bo, bk, bj, i0, n, kk, Val(1))
    return C
end

# a leaf map G (a Matrix, or a view of one by ranges) as (storage, offset, leading dimension): G[i, k] =
# storage[offset + i + (k - 1) ld]
_strided(G::Matrix{Float64}) = (G, 0, size(G, 1))
function _strided(G::SubArray{Float64, 2, Matrix{Float64}, <:Tuple{UnitRange{Int}, UnitRange{Int}}})
    P = parent(G); r, c = parentindices(G)
    return P, (first(r) - 1) + (first(c) - 1) * size(P, 1), size(P, 1)
end

"""
    _near_leaf!(R, geom, kern, box, far, T, ws, ru, rv, tu, tv, panel)

R[:, t, :] += the leaf `box` of the panel (geometry `geom`, rules ru, rv with their near tables tu, tv) at its far
targets t ∈ `far`, in P's node basis (nb_u × nb_v): kern = Val(:dt) (n·(x - y) / (4π r³), T's normals), Val(:sl)
(1 / (4π r)) or any callable kern(x - y) (the Jacobian applied outside it), specialized behind this function barrier.
`panel` names the panel in the error of a leaf point at r² = 0. With a `_LeafRecord` `rec`, the leaf's maps are recorded
for its targets (_leaf_record!).
"""
function _near_leaf!(R::AbstractArray{Float64, 3}, g::Union{_AffineGeom, _CurvedGeom}, kern::F, b::_NearBox,
                     far::Vector{Int}, T::_NearTargets, ws::_NearWS, ru::TensorRule1D, rv::TensorRule1D,
                     tu::_TensorNearTables, tv::_TensorNearTables, panel::Int, rec = nothing) where F
    pu, Gu = _near_dir_map_cached!(ws, ws.u, ru, tu, b.ku, b.ou, b.ua, b.ub)
    pv, Gv = _near_dir_map_cached!(ws, ws.v, rv, tv, b.kv, b.ov, b.va, b.vb)
    mu, mv, nf = length(pu), length(pv), length(far)
    nbu, nbv = size(Gu, 1), size(Gv, 1)
    rec === nothing || _leaf_record!(rec, Gu, Gv, far)
    K = _near_buf(ws.K, mu, nf, mv)
    _near_leaf_kernel!(K, kern, g, b, T, far, pu, pv, ws, panel)
    # Gu K_f Gvᵀ for every target f by two _fma_mul! products, the batch in the second's columns, in the order of fewer
    # operations (a leaf's shapes alone choose it): an entry depends on its own target's K alone either way
    _near_buf(ws.A1, max(nbu, mu) * nf * max(mv, nbv)); _near_buf(ws.A2, max(nbu, mu) * nf * max(mv, nbv))
    A1 = ws.A1; A2 = ws.A2
    Pu, ou, lu = _strided(Gu); Pv, ov, lv = _strided(Gv)
    if nbu * mv * (mu + nbv) <= mu * nbv * (mv + nbu)
        # u first: A1 = Gu K (nbu × nf mv: K's columns (f, j) at q + (n - 1) mu of ws.K); A2 = A1 Gvᵀ (A1 as
        # nbu nf × mv, rows (i, f); Gvᵀ[j, jb] = Gv[jb, j]), entry ((i, f), jb)
        _fma_mul!(A1, 0, nbu, Pu, ou, lu, ws.K, 0, 1, mu, nbu, nf * mv, mu)
        _fma_mul!(A2, 0, nbu * nf, A1, 0, nbu * nf, Pv, ov, lv, 1, nbu * nf, nbv, mv)
        @inbounds for j in 1:nbv, (f, t) in enumerate(far), i in 1:nbu
            R[i, t, j] += A2[i + (f - 1) * nbu + (j - 1) * nbu * nf]
        end
    else
        # v first: A1 = K Gvᵀ (K as mu nf × mv, rows (q, f); entry ((q, f), jb)); A2 = Gu A1 (nbu × nf nbv: A1's columns
        # (f, jb) at q + (n - 1) mu), entry (i, (f, jb))
        _fma_mul!(A1, 0, mu * nf, ws.K, 0, mu * nf, Pv, ov, lv, 1, mu * nf, nbv, mv)
        _fma_mul!(A2, 0, nbu, Pu, ou, lu, A1, 0, 1, mu, nbu, nf * nbv, mu)
        @inbounds for j in 1:nbv, (f, t) in enumerate(far), i in 1:nbu
            R[i, t, j] += A2[i + (f - 1 + (j - 1) * nf) * nbu]
        end
    end
    return nothing
end

# the normals of a curved panel's Dᵀ targets on it (w = 0) checked (_curved_check_normal)
function _curved_check_normals(g::_CurvedGeom, T::_NearTargets, tix::Vector{Int}; who = nothing)
    for t in tix
        T.w[1, t] == 0 && T.w[2, t] == 0 && T.w[3, t] == 0 || continue
        context = who === nothing ? "near rows (target $t on the panel)" : who
        _curved_check_normal(g.P, (T.ur[t], T.vr[t]), _near_nrm(T.nrm, t), context)
    end
    return nothing
end

# The leaf-map stores' hits, misses and flushes summed over a build (the gate runs record them): with
# NEAR_MAP_STATS_ON[] set, every _near_rows! adds its workspace's counts of the call to NEAR_MAP_STATS (atomics: the
# tasks add from the threads); off by default, one flag read per call. Reset with _near_map_stats_reset!().
const NEAR_MAP_STATS_ON = Ref(false)
const NEAR_MAP_STATS = (hits = Threads.Atomic{Int}(0), misses = Threads.Atomic{Int}(0), flushes = Threads.Atomic{Int}(0))
_near_map_stats_reset!() = foreach(c -> c[] = 0, NEAR_MAP_STATS)

# The gated reuse's record of a row's leaves (its rounding and range bounds, solver/product_near.jl), per target t:
# n[t] the leaves (the additions into its row), and over them, with rs_u, rs_v the leaf maps' largest absolute row sums
# max_i Σ_q |G[i, q]| and m_u, m_v their points, s1[t] the largest of rs_u and rs_v (the first product's partial sums,
# per unit of the kernel), s2[t] the sum of rs_u rs_v (the second's and the row's), s3[t] the sum of
# m_u rs_v + m_v rs_u + m_u + m_v + 1 (the operations that may round to a subnormal, weighted as they propagate). The
# per-leaf values are rounded up (nextfloat); s2 and s3 are sums of n[t] of them, within γ_n of their exact sums, for
# whoever reads them to enclose (_rep_scale)
struct _LeafRecord
    n::Vector{Int}
    s1::Vector{Float64}
    s2::Vector{Float64}
    s3::Vector{Float64}
    buf::Vector{Float64}
end
_LeafRecord(nt::Int) = _LeafRecord(zeros(Int, nt), zeros(nt), zeros(nt), zeros(nt), Float64[])

# the largest absolute row sum of a leaf map, rounded up (m terms: the computed sum is within γ_(m - 1) < m eps of
# exact), the rows summed column by column into buf
function _map_rowsum!(buf::Vector{Float64}, G)
    nb = size(G, 1)
    length(buf) < nb && resize!(buf, nb)
    @inbounds for i in 1:nb
        buf[i] = 0.0
    end
    @inbounds for q in axes(G, 2)
        @simd for i in 1:nb
            buf[i] += abs(G[i, q])
        end
    end
    s = 0.0
    @inbounds for i in 1:nb
        s = max(s, buf[i])
    end
    return nextfloat(s * (1 + size(G, 2) * eps()))
end

function _leaf_record!(rec::_LeafRecord, Gu, Gv, far::Vector{Int})
    ru, rv = _map_rowsum!(rec.buf, Gu), _map_rowsum!(rec.buf, Gv); mu, mv = size(Gu, 2), size(Gv, 2)
    p = nextfloat(ru * rv); r1 = max(ru, rv)
    c = nextfloat(nextfloat(nextfloat(mu * rv) + nextfloat(mv * ru)) + (mu + mv + 1))
    @inbounds for t in far
        rec.n[t] += 1
        rec.s1[t] = max(rec.s1[t], r1); rec.s2[t] += p; rec.s3[t] += c
    end
    return nothing
end

"""
    _near_rows!(R, geom, ru, rv, T, ws, kern; tix, roots, η_leaf = 1, max_depth = 120, panel = 0, rec = nothing) -> R

R[:, t, :] += the near rows of the panel (geometry `geom`, rules ru, rv) at the targets `tix` of T (default all), in
the node basis: R is nb_u × (all targets of T) × nb_v, the entry of node (i_u, j_v) at R[i_u, t, j_v]. The walk
_near_walk! from `roots` (default _near_roots(geom, ru, rv, tix): the batch's on an affine panel, each target's own on
a curved one) with _near_leaf! at its leaves; `kern` Val(:dt), Val(:sl) or a callable (see _near_leaf!). `ws` one
task's workspace. With a `_LeafRecord` `rec` (of T's targets), the targets' leaves and maps are recorded into it (the
gated reuse's rounding and range bounds, solver/product_near.jl). On a curved panel (its rules P.ru, P.rv) a Dᵀ target
on the panel (w = 0) must have the panel's normal there (_curved_check_normal: an ArgumentError otherwise); its
admission factor is the geometry's η, not 1 + 2 η_leaf (near_walk.jl).
"""
function _near_rows!(R::AbstractArray{Float64, 3}, g::Union{_AffineGeom, _CurvedGeom}, ru::TensorRule1D,
                     rv::TensorRule1D, T::_NearTargets, ws::_NearWS, kern::F; tix::Vector{Int} = collect(eachindex(T.ur)),
                     roots::Vector{_NearBox} = _near_roots(g, ru, rv, tix), η_leaf::Real = 1.0, max_depth::Int = 120,
                     panel::Int = 0, rec::Union{Nothing, _LeafRecord} = nothing,
                     admission::Union{Nothing, _RectAdmission} = nothing) where F
    size(R) == (size(ru.P, 2), length(T.ur), size(rv.P, 2)) ||
        throw(DimensionMismatch("_near_rows!: R must be $((size(ru.P, 2), length(T.ur), size(rv.P, 2))), got $(size(R))"))
    kern isa Val{:dt} && T.nrm === nothing && throw(ArgumentError("_near_rows!: Dᵀ rows need the targets' normals"))
    kern isa Val{:dt} && g isa _CurvedGeom && _curved_check_normals(g, T, tix)
    tu, tv = _tensor_near_tables(ru), _tensor_near_tables(rv)
    st = ws.mapstat; h0, m0, f0 = st[2], st[3], st[4]
    _near_walk!(g, ru, rv, T, ws, tix, roots; η_leaf, max_depth, admission) do b, far
        _near_leaf!(R, g, kern, b, far, T, ws, ru, rv, tu, tv, panel, rec)
    end
    if NEAR_MAP_STATS_ON[]
        Threads.atomic_add!(NEAR_MAP_STATS.hits, st[2] - h0); Threads.atomic_add!(NEAR_MAP_STATS.misses, st[3] - m0)
        Threads.atomic_add!(NEAR_MAP_STATS.flushes, st[4] - f0)
    end
    return R
end

