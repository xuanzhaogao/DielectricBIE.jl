# Product integration of a rule's segments: the tables (`_TensorNearTables`) that map point values on a leaf to the
# rule's node basis, and the one-direction leaf maps and splits that the quadtree walks of the engines share. They
# live here, not in laplace3d_tensor_near.jl, so that every engine depends on this one file.

const TENSOR_NEAR_M = 12
const TENSOR_NEAR_GL = gausslegendre(TENSOR_NEAR_M)
const TENSOR_GJ_CACHE = Dict{Float64, Tuple{Vector{Float64}, Vector{Float64}}}()
const TENSOR_GJ_LOCK = ReentrantLock()
_tensor_gj(pw) = lock(() -> get!(() -> gaussjacobi(TENSOR_NEAR_M, 0.0, pw), TENSOR_GJ_CACHE, pw),
                      TENSOR_GJ_LOCK)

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
struct _TensorNearTables
    seg::Vector{Matrix{Float64}}
    pk::Vector{Matrix{Float64}}
    clu::Vector{Matrix{Float64}}
    cx::Vector{Vector{Float64}}
    gj::Tuple{Vector{Float64}, Vector{Float64}}     # TENSOR_NEAR_M-point Gauss-Jacobi for the weight x^pw
    fx::Vector{Vector{Float64}}                     # the segments' fine nodes on [0, 1]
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
    if contiguous
        zq, _ = gausslegendre(TENSOR_NEAR_Q)
        bq = gl_barycentric_weights(zq, gausslegendre(TENSOR_NEAR_Q)[2])
        nq = 2 * (nz + TENSOR_NEAR_Q)
        tg, wg = gausslegendre(nq)
        tj, wj = r.pw == 0 ? (tg, wg) : gaussjacobi(nq, 0.0, r.pw)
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
    gj = r.pw == 0 ? TENSOR_NEAR_GL : gaussjacobi(TENSOR_NEAR_M, 0.0, r.pw)
    return _TensorNearTables(seg, pk, clu, cx, (collect(gj[1]), collect(gj[2])), [r.fx[:, k] for k in 1:ns])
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

# A far test for the box [u0, u1] × [v0, v1] of an affine panel (u, v absolute in the panel): true when the target x
# (in the anchor frame, as y) lies farther than η box diameters from the box's bounding sphere. The sphere is centred
# at the image of the box's midpoint with the radius of the farthest of the box's four corners; the image is a convex
# combination of its corners, so the sphere contains the box. Task 1.3 may refine the signature and the test.
function _admit(g::_AffineGeom, x::NTuple{3, Float64}, u0, u1, v0, v1, η)
    um = (u0 + u1) / 2; vm = (v0 + v1) / 2
    cen = g.o .+ um .* g.a .+ vm .* g.b .+ (um * vm) .* g.c
    r = 0.0
    for u in (u0, u1), v in (v0, v1)
        y = g.o .+ u .* g.a .+ v .* g.b .+ (u * v) .* g.c
        r = max(r, norm(y .- cen))
    end
    return norm(x .- cen) - r > η * 2r
end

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
