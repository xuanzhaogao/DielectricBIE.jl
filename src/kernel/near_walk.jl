# The near traversal: the origin, box, target and workspace types and the walk of a panel quadtree for a batch of
# targets. Included after near_geometry.jl and before near_leaf.jl, which contracts the leaves this walk emits; the
# leaf buffers `_NearDirWS` sit here because the workspace `_NearWS` holds them as fields and near_leaf.jl needs both.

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

# ---- The near traversal ----
# One walk of a panel's quadtree for a batch of targets (_near_walk!): every box a target is near splits, every box it
# is far from is a leaf, `leaf!(box, far)`, for the targets it is far from. A target is x = y(ur, vr) + w in the anchor
# frame (_NearTargets), and every separation is formed as w - (y(u, v) - y(ur, vr)) from parameter differences, never as
# a difference of positions (_near_sep), so that a target 1e-20 from an edge keeps its distance to relative precision.
#
# A box is one part per direction (as the planar walk's): a cluster [0, s_k] of the fine segments 1..k (k = -kseg), a
# part of segment k (kseg = k), or an interval across segments (kseg = 0). A direction's interval is [o + a, o + b], the
# origin o the unevaluated sum of up to eight terms (_Origin). An absolute box (ref = 0) has o = 0 and belongs to the
# batch. Halving a box near a target at an O(1) parameter, the absolute bounds run out of bits after ~50 levels, long
# before the target is resolved (eps(0.625) ≈ 1.1e-16: a target 1e-20 from an edge needs leaves 1e-21 long). So before
# an absolute box narrower than 64 ulps of its bounds in a direction is split or admitted, each of its targets continues
# alone (ref = t) with the box rebased in that direction: its lower bound a appended to the origin and the bounds set to
# [0, b - a] (exact: b ≤ 2a). (A direction [0, b] is never narrow: its bounds keep their relative precision.) A
# relative direction splits while its midpoint lies strictly between its bounds, and is rebased again when none of the
# directions to split can. The terms are appended, never rounded, so an origin is its box's place exactly however
# deep the walk and wherever the target's foot (its difference from the foot need not fit a Float64: a caller's
# relative root, or a target's offset w along the panel, can make it longer). A relative direction is rebased again
# only after 51 halvings at least (from [0, W] down to one ulp of a bound below W, < 2^-52 W), so below a box a
# direction gains one term at once (a hand-off) and one per 51 halvings: eight terms hold the walk of an absolute root
# to depth 407 whatever its targets, and a rebase that would need a ninth term is an error naming the target (any
# depth cap runs while its walks need none). A parameter difference from target t's foot is
# ((t1 - ur) + t2 + …) + a (_foot_diff): the first difference is exact by Sterbenz near the target (t1 was a bound of a
# box beside it), each later sum cancels to the next box's scale or rounds at the difference's own (the terms decrease,
# each below the width of the box it rebased); a leaf point's offset from the box's lower bound is added last.
#
# Admission and splitting are geometry methods (_box_shape, _admit, _split_dirs): on an affine panel the planar walk's
# rules, d ≥ (1 + 2 η_leaf) × the box's circumradius from the image of its centre, both directions halved unless one is
# more than twice the other physically; on a curved panel (_CurvedGeom) the curved rows' rules, per target (below);
# clusters split at the segment end nearest below half their length. A target with an exclusion rectangle e (an own
# node's Duffy rectangle) drops the boxes inside e, and a box overlapping e splits for that target alone: its clusters
# peeled one segment at a time, then the part that extends past e halved while longer than twice e's extent and cut at
# e's sides after (_near_held!). A box with an origin (rebased) descends from a box apart from e, so only boxes of
# absolute bounds meet it: the batch's, and a curved target's own (ref = t from its root, origin 0).
#
# A curved panel's targets walk alone, from roots of their own (ref = t: _near_roots(::_CurvedGeom, …)), as the curved
# rows always did: its admission and split are measured from the target's foot, the closest point (u*, v*), at the
# box's point p̂ nearest it (the offsets of the box from the foot clamped to 0), not from a bound over the box (Codex
# R3-1: a bound from bilinear corners would not bound an exact curved image). The sides are the box's parameter
# lengths times |y_u|, |y_v| at p̂, d the distance of p̂ from the target (w - step(foot; p̂)), and the box is a leaf
# once d > η × its longer side (η = GCQ_CURVED_ETA, the geometry's), unless a direction is the whole weighted edge
# segment, which always splits, as the curved rows' did (into the Gauss-Jacobi and Gauss-Legendre halves the leaf maps
# would give it, each then admitted on its own). A near box splits in a direction longer than half the other and within
# η of d, else in its longer one.
#
# The gated tier's record (T.gap, when not empty; src/solver/product_near.jl): per target, the least |gap| of the
# decisions on its path, the admission's d - fac R (_admit_gap) at every box it is tested at, and at a box split for it
# the split rule's |lv - 2 lu|, |lu - 2 lv| (_split_gap): the margins by which its configuration may move and leave
# every decision, and so its leaves, as they are. A target admitted at the depth cap, or tested in a relative box (its
# separation formed from origin terms), gets -Inf: no record.

# the origin t1 + t2 + … + t8 of a direction's interval, unevaluated: the lower bounds of its rebases in order, its
# nonzero terms first (a rebase appends a ≠ 0), the rest 0; zero (t1 = 0) for an absolute direction
struct _Origin
    t1::Float64
    t2::Float64
    t3::Float64
    t4::Float64
    t5::Float64
    t6::Float64
    t7::Float64
    t8::Float64
end
const _ORIGIN_N = 8
# an origin of the given terms, the rest 0
_Origin(t::NTuple{N, Float64}) where N = _Origin(ntuple(k -> k <= N ? t[k] : 0.0, Val(_ORIGIN_N))...)
const _ORIGIN0 = _Origin(())
_origin_terms(o::_Origin) = (o.t1, o.t2, o.t3, o.t4, o.t5, o.t6, o.t7, o.t8)
_origin_nterms(o::_Origin) = (k = findfirst(iszero, _origin_terms(o)); k === nothing ? _ORIGIN_N : k - 1)

# (o + x) - ur, the difference of the point at offset x from the origin o and the target's foot ur (see the header)
@inline function _foot_diff(o::_Origin, x::Float64, ur::Float64)
    t = _origin_terms(o)
    s = t[1] - ur
    for k in 2:_ORIGIN_N
        t[k] == 0 && break
        s += t[k]
    end
    return s + x
end

# o rounded to a Float64: where a parameter's value matters and its last bits do not (the bilinear term, the basis)
@inline function _origin_value(o::_Origin)
    t = _origin_terms(o)
    s = t[1]
    for k in 2:_ORIGIN_N
        t[k] == 0 && break
        s += t[k]
    end
    return s
end

# o + a as an origin (a ≠ 0): a appended as the next term, exactly; an error past the last term (_rebase_box names
# the target first)
function _origin_push(o::_Origin, a::Float64)
    k = _origin_nterms(o) + 1
    k <= _ORIGIN_N || throw(ErrorException("near walk: a rebase past the origin's $_ORIGIN_N terms"))
    return _Origin(Base.setindex(_origin_terms(o), a, k))
end

# a direction (o, a, b) rebased: [o + a, o + b] as [o' + 0, o' + (b - a)], o' = o + a (b - a exact: b ≤ 2a; a = 0 is
# already a rebased direction)
@inline _rebase_dir(o::_Origin, a::Float64, b::Float64) = a == 0 ? (o, a, b) : (_origin_push(o, a), 0.0, b - a)

# A relative direction is rebased again only after this many halvings at least (see the header): a walk from an
# absolute root at depth 0 needs no ninth term above depth _ORIGIN_N _REBASE_HALVINGS - 1 = 407
const _REBASE_HALVINGS = 51

# the error of a rebase of target t's box b in direction `dir` that would need a ninth origin term
@noinline _origin_full(b, t::Int, dir::Char) =
    throw(ErrorException("near walk: target $t needs a rebase of $dir past its origin's $_ORIGIN_N terms at depth " *
                         "$(b.depth) (a target resolved only that deep: one rebase per $_REBASE_HALVINGS halvings " *
                         "or more; max_depth ≤ $(_ORIGIN_N * _REBASE_HALVINGS - 1) never gets here from an absolute " *
                         "root at depth 0)"))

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
    _NearTargets(ur, vr, w, nrm, cell, excl[, gap])

The targets of a panel's walk: target t is x = y(ur[t], vr[t]) + w[:, t] in the panel's anchor frame (_near_target:
for a node near a shared side, the foot on that side and the node's own step from it, so its distance from the side is
exact however small); `nrm` the target normals (Dᵀ, 3 × nt) or nothing (single layer); `cell` the fine (u, v) segments
of an own node with a self row, (0, 0) for the others; `excl` its exclusion rectangle (u0, u1, v0, v1) in the panel's
parameters (a self row's Duffy rectangle), NaNs for none, or empty when there are no exclusions; `gap` the walks'
record of each target's least decision gap
(see the walk's header), Inf to start, or empty (the default) for none.
"""
struct _NearTargets{N <: Union{Nothing, AbstractMatrix{Float64}}}
    ur::Vector{Float64}
    vr::Vector{Float64}
    w::Matrix{Float64}
    nrm::N
    cell::Vector{NTuple{2, Int}}
    excl::Vector{NTuple{4, Float64}}
    gap::Vector{Float64}
    # A batch-only target set initially stores the source-local point in w
    # for off-chart nodes. The row task places it before any walk fallback.
    deferred_curved::Bool
    curved_routes::Vector{UInt8}
end
const _CURVED_ANCHOR_ROUTE = UInt8(1)
const _CURVED_CAP_ROUTE = UInt8(2)
_NearTargets(ur, vr, w, nrm, cell, excl, gap, deferred_curved) =
    _NearTargets(ur, vr, w, nrm, cell, excl, gap, deferred_curved, UInt8[])
@inline _curved_target_route(T, t) = isempty(T.curved_routes) ? UInt8(0) : T.curved_routes[t]
const _NO_EXCL = (NaN, NaN, NaN, NaN)
@inline _target_exclusion(T::_NearTargets, t) = isempty(T.excl) ? _NO_EXCL : T.excl[t]
_NearTargets(ur, vr, w, nrm, cell, excl, gap) = _NearTargets(ur, vr, w, nrm, cell, excl, gap, false)
_NearTargets(ur, vr, w, nrm, cell, excl) = _NearTargets(ur, vr, w, nrm, cell, excl, Float64[])
_NearTargets(ur, vr, w, nrm) = _NearTargets(ur, vr, w, nrm, fill((0, 0), length(ur)), fill(_NO_EXCL, length(ur)))

# The workspace of one task's walks (one per _tforeach task, never shared): the pooled target lists, the leaf maps'
# buffers of the two directions (u, v), the leaf contraction's: the Jacobian at the points (J), the kernel (K,
# u points × targets × v points) and the two products (A1, A2), and the self rows' (near_self.jl): one point's basis
# (ℓ), the Duffy triangles' blocks of the two directions (Bu: nz_u × 4 nρ, Bv: nz_v × 4 nρ) and the products (M: nz_u ×
# nz_v, PM: nb_u × nz_v; the last in A2). All grow to the largest need and are reused. And the task's store of leaf maps
# (maps, its cap in floats mapcap, and mapstat: floats held, hits, misses, times emptied; near_leaf.jl).
mutable struct _CurvedRootWS
    coefficients::Union{Nothing, Matrix{SVector{3, Float64}}}
    positions::Vector{SVector{3, Float64}}
    jacobians::Vector{Float64}
end
_CurvedRootWS() = _CurvedRootWS(nothing, SVector{3, Float64}[], Float64[])

struct _NearWS
    pool::Vector{Vector{Int}}
    u::_NearDirWS
    v::_NearDirWS
    J::Vector{Float64}
    K::Vector{Float64}
    A1::Vector{Float64}
    A2::Vector{Float64}
    ℓ::Vector{Float64}
    Bu::Vector{Float64}
    Bv::Vector{Float64}
    M::Vector{Float64}
    PM::Vector{Float64}
    geom_columns::Vector{SVector{3, Float64}}
    curved_root::_CurvedRootWS
    maps::Dict{Tuple{UInt, Int, Float64, Float64}, Tuple{Vector{Matrix{Float64}}, Vector{Float64}, Matrix{Float64}}}
    mapcap::Int
    mapstat::Vector{Int}
end
# (map_cache: the leaf-map store's cap in floats, 0 for none: near_leaf.jl's _near_dir_map_cached!)
_NearWS(; map_cache::Integer = NEAR_MAP_CACHE) = map_cache < 0 ?
    throw(ArgumentError("_NearWS: map_cache is a number of floats, ≥ 0 (0: no leaf-map store), got $map_cache")) :
    _NearWS(Vector{Int}[], _NearDirWS(), _NearDirWS(), Float64[], Float64[], Float64[], Float64[], Float64[], Float64[],
            Float64[], Float64[], Float64[], SVector{3, Float64}[], _CurvedRootWS(),
            Dict{Tuple{UInt, Int, Float64, Float64}, Tuple{Vector{Matrix{Float64}}, Vector{Float64}, Matrix{Float64}}}(),
            Int(map_cache), zeros(Int, 4))
_near_take!(ws::_NearWS) = isempty(ws.pool) ? Int[] : pop!(ws.pool)
_near_give!(ws::_NearWS, v::Vector{Int}) = (empty!(v); push!(ws.pool, v); nothing)

# whether fine segments tile [0, s_n] from 0: the rule has clusters (as _tensor_near_tables builds their tables)
_has_clusters(r::TensorRule1D) =
    length(r.segs) > 1 && r.segs[1][1] == 0 && all(r.segs[k][1] == r.segs[k - 1][2] for k in 2:length(r.segs))

"""
    _near_roots(ru, rv) -> Vector{_NearBox}

The roots of a panel's walk: per direction the cluster of all fine segments (a GCQ rule), the one segment
(Gauss-Legendre), or every fine segment on its own for a rule without clusters (tensor_near_row's roots too).
"""
function _near_roots(ru::TensorRule1D, rv::TensorRule1D)
    parts(r) = length(r.segs) == 1 ? [(1, r.segs[1][1], r.segs[1][2])] :
               _has_clusters(r) ? [(-length(r.segs), 0.0, r.segs[end][2])] :
               [(k, r.segs[k][1], r.segs[k][2]) for k in eachindex(r.segs)]
    return [_NearBox(ku, ua, ub, kv, va, vb, _ORIGIN0, _ORIGIN0, 0, 0) for (ku, ua, ub) in parts(ru) for (kv, va, vb) in parts(rv)]
end

# the roots of a walk of the targets tix on geometry g: the batch's on an affine panel, on a curved panel each target's
# own (ref = t, absolute bounds: its walk alone, see the traversal's header)
_near_roots(g::_AffineGeom, ru::TensorRule1D, rv::TensorRule1D, tix::Vector{Int}) = _near_roots(ru, rv)
function _near_roots(g::_CurvedGeom, ru::TensorRule1D, rv::TensorRule1D, tix::Vector{Int})
    r0 = _near_roots(ru, rv)
    return [_NearBox(b.ku, b.ua, b.ub, b.kv, b.va, b.vb, b.ou, b.ov, b.depth, t) for t in tix for b in r0]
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

# whether an absolute direction is too narrow for its bounds: its leaves and halves would lose the target's scale. A
# direction [0, b] never is (its bounds keep their relative precision; its rebase would change nothing)
@inline _narrow(o::_Origin, a::Float64, b::Float64) = o.t1 == 0 && a > 0 && b - a < 64 * eps(max(abs(a), abs(b)))

# the box with the directions du, dv rebased, for target t alone (an error if a rebase needs a ninth term)
function _rebase_box(b::_NearBox, t::Int, du::Bool, dv::Bool)
    du && b.ua != 0 && _origin_nterms(b.ou) == _ORIGIN_N && _origin_full(b, t, 'u')
    dv && b.va != 0 && _origin_nterms(b.ov) == _ORIGIN_N && _origin_full(b, t, 'v')
    ou, ua, ub = du ? _rebase_dir(b.ou, b.ua, b.ub) : (b.ou, b.ua, b.ub)
    ov, va, vb = dv ? _rebase_dir(b.ov, b.va, b.vb) : (b.ov, b.va, b.vb)
    return _NearBox(b.ku, ua, ub, b.kv, va, vb, ou, ov, b.depth, t)
end

# the box against the exclusion rectangle e of a target: 0 apart (the walk as usual), 1 inside e (no leaves), 2
# overlapping it (split for the target alone). A box with an origin descends from one apart from e.
@inline function _excl_state(b::_NearBox, e::NTuple{4, Float64})
    (isnan(e[1]) || b.ou.t1 != 0 || b.ov.t1 != 0) && return 0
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
# (the walk's form, with the targets: an affine shape is the same for all of them)
_box_shape(g::_AffineGeom, b::_NearBox, T::_NearTargets) = _box_shape(g, b)

# A box as a curved panel sees it for target t (see the section's header): the distance d of p̂ from the target, the
# physical sides lu, lv at p̂, and whether the u or v direction is the whole weighted edge segment of its rule (eu, ev)
struct _CurvedShape
    d::Float64
    lu::Float64
    lv::Float64
    eu::Bool
    ev::Bool
end

function _curved_shape(g::_CurvedGeom, b::_NearBox, T::_NearTargets, t::Int)
    P = g.P
    ur = T.ur[t]; vr = T.vr[t]
    pu = clamp(0.0, _foot_diff(b.ou, b.ua, ur), _foot_diff(b.ou, b.ub, ur))      # p̂, offsets from the foot
    pv = clamp(0.0, _foot_diff(b.ov, b.va, vr), _foot_diff(b.ov, b.vb, vr))
    yu, yv = _geom_tangents(g, ur + pu, vr + pv)
    s = _step(g, ur, vr, pu, pv)
    d = _norm3((T.w[1, t] - s[1], T.w[2, t] - s[2], T.w[3, t] - s[3]))
    return _CurvedShape(d, (b.ub - b.ua) * _norm3(yu), (b.vb - b.va) * _norm3(yv),
                        _whole_edge_seg(P.ru, b.ku, b.ou, b.ua, b.ub), _whole_edge_seg(P.rv, b.kv, b.ov, b.va, b.vb))
end
# the walk's form: a curved box belongs to its one target (ref = t)
function _box_shape(g::_CurvedGeom, b::_NearBox, T::_NearTargets)
    b.ref == 0 && throw(ArgumentError("near walk: a curved panel's box belongs to one target (ref = t, " *
                                      "_near_roots(::_CurvedGeom, …)), got a batch's box"))
    return _curved_shape(g, b, T, b.ref)
end

# whether the direction (k, o, a, b) is the whole weighted edge segment [0, s] (pw ≠ 0) of rule r
@inline _whole_edge_seg(r::TensorRule1D, k::Int, o::_Origin, a::Float64, b::Float64) =
    k >= 1 && r.pw != 0 && o.t1 == 0 && r.segs[k][1] == 0 && a == 0 && b == r.segs[k][2]

"""
    _admit(geom, box, T, t[, shape, fac]; η_leaf = 1) -> Bool
    _admit_gap(geom, box, T, t, shape, fac) -> Float64

Whether the box is a leaf for target t: on an affine panel, the target is (1 + 2 η_leaf) = `fac` times the box's
circumradius from the image of its centre (the planar walk's rule), the distance formed from parameter differences.
_admit_gap is the rule's gap d - fac R in its arithmetic, admitted iff ≥ 0 (d ≥ p iff fl(d - p) ≥ 0); ±Inf from _admit
for a geometry without one.
"""
@inline function _admit_gap(g::_AffineGeom, b::_NearBox, T::_NearTargets, t::Int, sh::_BoxShape, fac::Float64)
    ur = T.ur[t]; vr = T.vr[t]
    s = _step(g, ur, vr, _foot_diff(b.ou, sh.mu, ur), _foot_diff(b.ov, sh.mv, vr))
    return _norm3((T.w[1, t] - s[1], T.w[2, t] - s[2], T.w[3, t] - s[3])) - fac * sh.rad
end
_admit_gap(g, b::_NearBox, T::_NearTargets, t::Int, sh, fac::Float64) = _admit(g, b, T, t, sh, fac) ? Inf : -Inf
_admit(g::_AffineGeom, b::_NearBox, T::_NearTargets, t::Int, sh::_BoxShape, fac::Float64) =
    _admit_gap(g, b, T, t, sh, fac) >= 0
_admit(g::_AffineGeom, b::_NearBox, T::_NearTargets, t::Int; η_leaf::Real = 1.0) =
    _admit(g, b, T, t, _box_shape(g, b), 1 + 2 * Float64(η_leaf))
# Compatibility with the old tensor walk: measure the distance to the rectangle itself.
struct _RectAdmission
    η::Float64
end

function _rect_distance(g::_AffineGeom, b::_NearBox, T::_NearTargets, t::Int)
    ur = T.ur[t]; vr = T.vr[t]
    pu = clamp(0.0, _foot_diff(b.ou, b.ua, ur), _foot_diff(b.ou, b.ub, ur))
    pv = clamp(0.0, _foot_diff(b.ov, b.va, vr), _foot_diff(b.ov, b.vb, vr))
    s = _step(g, ur, vr, pu, pv)
    return _norm3((T.w[1, t] - s[1], T.w[2, t] - s[2], T.w[3, t] - s[3]))
end

_admit(g::_AffineGeom, b::_NearBox, T::_NearTargets, t::Int, sh::_BoxShape, rule::_RectAdmission) =
    _rect_distance(g, b, T, t) > rule.η * max(sh.lu, sh.lv)
_admit_gap(g::_AffineGeom, b::_NearBox, T::_NearTargets, t::Int, sh::_BoxShape, rule::_RectAdmission) =
    _admit(g, b, T, t, sh, rule) ? Inf : -Inf

function _split_dirs(g::_AffineGeom, b::_NearBox, T::_NearTargets, t::Int, sh::_BoxShape, rule::_RectAdmission)
    d = _rect_distance(g, b, T, t)
    su = sh.lu > sh.lv / 2 && rule.η * sh.lu >= d
    sv = sh.lv > sh.lu / 2 && rule.η * sh.lv >= d
    return su || sv ? (su, sv) : (sh.lu >= sh.lv, sh.lu < sh.lv)
end

# a curved panel: d > η × the longer side at p̂ (the geometry's η: the walk's fac is the affine rule's), never the whole
# weighted edge segment (see the section's header)
_admit(g::_CurvedGeom, b::_NearBox, T::_NearTargets, t::Int, sh::_CurvedShape, fac::Float64) =
    !(sh.eu || sh.ev) && sh.d > g.η * max(sh.lu, sh.lv)

"""
    _split_dirs(geom, box, T, t[, shape]) -> (su, sv)

The directions in which the box splits for target t: on an affine panel both, unless one side is more than twice the
other physically (the planar walk's rule; the same for every target).
"""
_split_dirs(g::_AffineGeom, b::_NearBox, T::_NearTargets, t::Int, sh::_BoxShape) = (!(sh.lv > 2 * sh.lu), !(sh.lu > 2 * sh.lv))
_split_dirs(g::_AffineGeom, b::_NearBox, T::_NearTargets, t::Int) = _split_dirs(g, b, T, t, _box_shape(g, b))
# a curved panel (the curved rows' rule): a near box in each direction longer than half the other and within η of d,
# else in its longer one; a far box (the whole weighted edge segment) in that segment's direction
function _split_dirs(g::_CurvedGeom, b::_NearBox, T::_NearTargets, t::Int, sh::_CurvedShape)
    η = g.η; d = sh.d; lu = sh.lu; lv = sh.lv
    d <= η * max(lu, lv) || return sh.eu, sh.ev
    su = lu > lv / 2 && η * lu >= d
    sv = lv > lu / 2 && η * lv >= d
    !su && !sv && (lu >= lv ? (su = true) : (sv = true))
    return su, sv
end
# the split rule's gap: how far the sides are from its ties (the same for every target), -Inf for per-target splits
_split_gap(g::_AffineGeom, sh::_BoxShape) = min(abs(sh.lv - 2 * sh.lu), abs(sh.lu - 2 * sh.lv))
_split_gap(g, sh) = -Inf

# Specialize recursive calls on the concrete traversal state, including its
# leaf callback and curved map. Only the box and target list change per call.
struct _NearWalker{F, G, T, A}
    leaf!::F
    g::G
    ru::TensorRule1D
    rv::TensorRule1D
    targets::T
    ws::_NearWS
    fac::A
    max_depth::Int
end

"""
    _near_walk!(leaf!, geom, ru, rv, T, ws, tix, roots; η_leaf = 1, max_depth = 120)

The near traversal of a panel (geometry `geom`, rules `ru`, `rv`) for the targets `tix` of T, from the boxes `roots`
(_near_roots; a root with ref = t is walked for target t alone): `leaf!(box, far)` for every admitted box and the
targets it is admitted for (`far`, a pooled list: read it, do not keep it). A box is admitted for a target at
`(1 + 2 η_leaf)` circumradii, or `max_depth` halvings deep; see the header of this section. `ws` holds the walk's
lists (one per task).

Preconditions. A root's origins are its box's place exactly: o = 0 for an absolute root (ref = 0); for a relative root
(ref = t) the sum of its terms, nonzero terms first. The walk keeps the origins exact (appended, never rounded) and
assumes nothing of the feet. Any `max_depth` is accepted: a rebase that would need a ninth term throws an
`ErrorException` naming the target, the direction and the depth. A direction gains one term at once (the hand-off of an
absolute direction; a relative one with a > 0 may be stuck already) and one per 51 halvings at most, so that never
happens with `max_depth` ≤ 407 from an absolute root at depth 0 (≤ 254 from a relative root [0, b] of four terms), nor
deeper for a target admitted before its ninth rebase. A separation x - y = w - step cancels to rounding of |w| at most,
so a target is resolved to ~eps |w|: to relative precision when its foot lies beside it, w its distance from the panel
and a part along the panel no larger than the foot's rounding (_near_target, _near_point: down to ~eps² of the frame).
A target nearer the panel than eps times w's part along it (a far foot such as the old (0, 0): eps of the frame) is not
resolved, and the walk splits around it down to `max_depth`.
"""
function _near_walk!(leaf!::F, g, ru::TensorRule1D, rv::TensorRule1D, T::_NearTargets, ws::_NearWS,
                     tix::Vector{Int}, roots::Vector{_NearBox}; η_leaf::Real = 1.0, max_depth::Int = 120,
                     admission::Union{Nothing, _RectAdmission} = nothing) where F
    fac = something(admission, 1 + 2 * Float64(η_leaf))
    walk = _NearWalker(leaf!, g, ru, rv, T, ws, fac, max_depth)
    for b in roots
        if b.ref == 0
            isempty(tix) || _near_box!(walk, b, tix)
        else
            one = _near_take!(ws); push!(one, b.ref)
            _near_box!(walk, b, one)
            _near_give!(ws, one)
        end
    end
    return nothing
end

# one box for the targets tix: exclusions first (dropped, or held: split for their target), then, for the others, the
# hand-off of a box too narrow in an absolute direction, or admission and splitting
function _near_box!(walk::_NearWalker, b::_NearBox, tix::Vector{Int})
    T, ws = walk.targets, walk.ws
    rest = _near_take!(ws); held = _near_take!(ws)
    for t in tix
        s = _excl_state(b, _target_exclusion(T, t))
        s == 0 ? push!(rest, t) : s == 2 && push!(held, t)
    end
    isempty(held) || _near_held!(walk, b, held)
    if !isempty(rest)
        nu = _narrow(b.ou, b.ua, b.ub); nv = _narrow(b.ov, b.va, b.vb)
        if nu || nv
            _near_handoff!(walk, b, rest, nu, nv)
        else
            _near_admit!(walk, b, rest)
        end
    end
    _near_give!(ws, rest); _near_give!(ws, held)
    return nothing
end

# A box narrow in an absolute direction: each target continues alone with the box rebased there. A narrow interval
# (across a segment end, only where a rule's segments are not dyadic) is first cut at that end, so that relative
# directions are parts of one segment.
function _near_handoff!(walk::_NearWalker, b::_NearBox, rest::Vector{Int}, nu::Bool, nv::Bool)
    (; ru, rv, ws) = walk
    if nu && b.ku == 0 || nv && b.kv == 0
        cu = nu && b.ku == 0
        r, a, bb = cu ? (ru, b.ua, b.ub) : (rv, b.va, b.vb)
        s = r.segs[clamp(searchsortedlast(r.segs, (a, Inf)), 1, length(r.segs))][2]   # the end inside (a, bb)
        for (k, x, y) in (_near_piece(r, a, s), _near_piece(r, s, bb))
            c = cu ? _NearBox(k, x, y, b.kv, b.va, b.vb, b.ou, b.ov, b.depth, b.ref) :
                     _NearBox(b.ku, b.ua, b.ub, k, x, y, b.ou, b.ov, b.depth, b.ref)
            _near_box!(walk, c, rest)
        end
        return nothing
    end
    one = _near_take!(ws)
    for t in rest
        empty!(one); push!(one, t)
        _near_box!(walk, _rebase_box(b, t, nu, nv), one)
    end
    _near_give!(ws, one)
    return nothing
end

# whether a geometry's split directions depend on the target (the near targets then split in groups)
_split_per_target(g, fac) = true
_split_per_target(g::_AffineGeom, fac::Float64) = false

_split_dirs(g, b, T, t, sh, fac::Float64) = _split_dirs(g, b, T, t, sh)

# admission (leaf! for the far targets) and the split of the box for the near ones, grouped by their split directions
# (one group on an affine panel)
function _near_admit!(walk::_NearWalker, b::_NearBox, rest::Vector{Int})
    (; leaf!, g, ws, fac, max_depth) = walk
    T = walk.targets
    sh = _box_shape(g, b, T)
    far = _near_take!(ws); near = _near_take!(ws)
    cap = b.depth >= max_depth; rec = !isempty(T.gap); off = cap || b.ref != 0        # (the record: see the header)
    strict_cap = cap && g isa _CurvedGeom && g.strict
    for t in rest
        q = cap && !strict_cap ? Inf : _admit_gap(g, b, T, t, sh, fac)
        strict_cap && !(q >= 0) &&
            throw(ArgumentError("curved near traversal: depth cap $max_depth reached before admitting target $t"))
        rec && (T.gap[t] = off ? -Inf : min(T.gap[t], abs(q)))
        q >= 0 ? push!(far, t) : push!(near, t)
    end
    if rec && !isempty(near)
        m = _split_gap(g, sh)
        for t in near
            T.gap[t] = min(T.gap[t], m)
        end
    end
    isempty(far) || leaf!(b, far)
    if !isempty(near) && !_split_per_target(g, fac)
        su, sv = _split_dirs(g, b, T, near[1], sh, fac)
        su || sv || (su = sv = true)                                # (a geometry that chooses neither: both)
        _near_split!(walk, b, near, su, sv)
    elseif !isempty(near)
        grp = _near_take!(ws)
        for (su, sv) in ((true, true), (true, false), (false, true))
            empty!(grp)
            for t in near
                d = _split_dirs(g, b, T, t, sh, fac)
                (d == (su, sv) || (su, sv) == (true, true) && d == (false, false)) && push!(grp, t)
            end
            isempty(grp) || _near_split!(walk, b, grp, su, sv)
        end
        _near_give!(ws, grp)
    end
    _near_give!(ws, far); _near_give!(ws, near)
    return nothing
end

# The children of the box in the chosen directions that can split in its representation. When none can, those
# directions are rebased (again, in a relative box) and each target continues alone; a box that cannot change at all
# (each chosen direction [0, the smallest subnormal], ~1074 halvings deep) is admitted.
function _near_split!(walk::_NearWalker, b::_NearBox, grp::Vector{Int}, su::Bool, sv::Bool)
    (; leaf!, ru, rv, ws) = walk
    cu = su && _can_split(b.ku, b.ua, b.ub); cv = sv && _can_split(b.kv, b.va, b.vb)
    if !cu && !cv
        one = _near_take!(ws)
        for t in grp
            empty!(one); push!(one, t)
            bt = _rebase_box(b, t, su, sv)
            bt == _NearBox(b.ku, b.ua, b.ub, b.kv, b.va, b.vb, b.ou, b.ov, b.depth, t) ? leaf!(b, one) :
                _near_box!(walk, bt, one)
        end
        _near_give!(ws, one)
        return nothing
    end
    u1, u2, hu = cu ? _near_dir_split(ru, b.ku, b.ua, b.ub) : ((b.ku, b.ua, b.ub), (b.ku, b.ua, b.ub), false)
    v1, v2, hv = cv ? _near_dir_split(rv, b.kv, b.va, b.vb) : ((b.kv, b.va, b.vb), (b.kv, b.va, b.vb), false)
    depth = b.depth + (hu || hv)
    for (k1, a1, b1) in (cu ? (u1, u2) : (u1,)), (k2, a2, b2) in (cv ? (v1, v2) : (v1,))
        _near_box!(walk, _NearBox(k1, a1, b1, k2, a2, b2, b.ou, b.ov, depth, b.ref), grp)
    end
    return nothing
end

# Boxes overlapping the exclusion rectangles of the held targets (boxes of absolute bounds, the batch's or one curved
# target's: their children keep `ref`): clusters peeled for all of them alike, a part (or interval) beside a peeled
# cluster halved with it when physically longer than half the cluster (the curved rows' rule for a box around R:
# peeling alone left every peeled segment a strip of the whole other direction, walked toward the target on its own,
# 2.7× the old curved rows' leaves of whole segments; with the halves, the parts of a cluster away from e stay whole),
# and the rest per target, in the physically longer direction that extends past its rectangle e: halved while
# longer than twice e's extent there, then cut at e's sides (a quadtree ring around e, its pieces apart from e or inside)
function _near_held!(walk::_NearWalker, b::_NearBox, held::Vector{Int})
    (; g, ru, rv, ws) = walk
    T = walk.targets
    if b.ku < 0 || b.kv < 0
        sh = _box_shape(g, b, T)
        hu = b.ku >= 0 && _can_split(b.ku, b.ua, b.ub) && sh.lu > sh.lv / 2
        hv = b.kv >= 0 && _can_split(b.kv, b.va, b.vb) && sh.lv > sh.lu / 2
        us = b.ku < 0 ? _near_peel(ru, b.ku) : hu ? _near_dir_split(ru, b.ku, b.ua, b.ub)[1:2] : ((b.ku, b.ua, b.ub),)
        vs = b.kv < 0 ? _near_peel(rv, b.kv) : hv ? _near_dir_split(rv, b.kv, b.va, b.vb)[1:2] : ((b.kv, b.va, b.vb),)
        depth = b.depth + (hu || hv)
        for (k1, a1, b1) in us, (k2, a2, b2) in vs
            _near_box!(walk, _NearBox(k1, a1, b1, k2, a2, b2, b.ou, b.ov, depth, b.ref), held)
        end
        return nothing
    end
    sh = _box_shape(g, b, T)
    one = _near_take!(ws)
    for t in held
        empty!(one); push!(one, t)
        e = _target_exclusion(T, t)
        ext_u = b.ua < e[1] || b.ub > e[2]; ext_v = b.va < e[3] || b.vb > e[4]
        split_u = ext_u && (!ext_v || sh.lu >= sh.lv)
        r, (k, a, bb), lo, hi = split_u ? (ru, (b.ku, b.ua, b.ub), e[1], e[2]) : (rv, (b.kv, b.va, b.vb), e[3], e[4])
        if bb - a > 2 * (hi - lo)
            p1, p2, _ = _near_dir_split(r, k, a, bb)
            for p in (p1, p2)
                _near_held_child!(walk, b, split_u, p, b.depth + 1, one)
            end
        else
            x0 = a
            for x in (lo, hi, bb)
                a < x < bb || x == bb || continue
                x > x0 || continue
                _near_held_child!(walk, b, split_u, k == 0 ? _near_piece(r, x0, x) : (k, x0, x),
                                  b.depth, one)
                x0 = x
            end
        end
    end
    _near_give!(ws, one)
    return nothing
end

_near_held_child!(walk::_NearWalker, b::_NearBox, split_u::Bool, p, depth::Int, tix) =
    _near_box!(walk,
               split_u ? _NearBox(p[1], p[2], p[3], b.kv, b.va, b.vb, b.ou, b.ov, depth, b.ref) :
                         _NearBox(b.ku, b.ua, b.ub, p[1], p[2], p[3], b.ou, b.ov, depth, b.ref), tix)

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

