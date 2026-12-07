# The near builder's pairs: which (panel, target) rows a build computes, and in which frame. Not to be confused with
# src/kernel/product_near.jl, the product-integration tables and leaf maps of the one traversal, below the walk and one
# row at a time; this file works a level up, on the (panel, target) pairs of a whole build, over _near_rows! and
# _self_rows!. It grows into the one near builder (predicate, node-rule policy, snapping and panel blocks come with the
# later cutovers); so far it holds guarded reuse.
#
# ---- Guarded reuse ----
# Congruent pairs have the same row in the panel's node basis: ∫ K(x - y(u, v)) φ_j(u, v) |y_u × y_v| du dv, with
# K = 1 / (4π r) or n·(x - y) / (4π r³), is unchanged when the panel, the target and its normal move by one isometry (a
# rotation or a reflection, and a translation) and the panel keeps its parametrization. A pair takes the row of an
# earlier pair (its representative) only when one of two tiers says so; a key (_row_key: a hash of the class and the
# rounded inputs) only locates the candidates, and the tier's own test decides.
#
# The exact tier: the panel and the target in a canonical frame reached exactly, a signed permutation of the axes (the
# one that makes the panel's (a, b, c) least lexicographically, and among those that tie, the one that makes the
# target's (w, n) least) and a translation (to y(0, 0), o = 0: the targets are offsets from the panel already). Two
# pairs share iff these inputs (_RowInputs: the rules, by identity, the canonical (o, a, b, c), the foot (ur, vr), the
# offset w, the normal and the owned cell) are equal field by field (`==`; zeros are +0.0 there, so equal is bitwise
# equal). Every row of an affine panel is evaluated from its canonical inputs, with reuse or without (rows from the
# panels' own frames would agree only to rounding: permuting a separation's components changes the order of the sums
# |x - y|² and n·(x - y)), and a row's arithmetic does not depend on the batch it is computed in: the walk visits a
# target's leaves in one order whatever the batch, a leaf's maps depend on the box alone, the leaf contraction is
# _fma_mul!'s (an entry one fma chain, whatever the number of targets and the target's place among them: BLAS was not,
# a GL(18) row computed with nine targets differed from it alone by 3.4e-21) and a self row's Duffy products have the
# target's own shapes. So a shared row is by construction, bit for bit, the row its recipient computes without reuse
# (a BLAS call being a function of its operands' shapes and values, not of their addresses: true of OpenBLAS, which
# packs its operands; of MKL only in its conditional-reproducibility mode). Any distance, own-node (self) rows included:
# box meshes, the cube polyhedron, any mesh whose symmetries are signed permutations and whose construction commutes
# with them bit for bit.
#
# The gated tier (rotations: the octahedron, the stellated dodecahedron, any affine panel): the inputs in the panel's
# own orthonormal frame (_GatedPanel, from its coefficients a and b), whose rounding is ≤ δ = REUSE_DELTA × diam =
# 1.5e-15 diam on coordinates up to 2.5 diam (2 eps per product; the near region reaches 1.5 diam past the panel). A
# candidate must have the same rule objects, diameters within 4 eps (a single-layer row scales with the size), shapes
# (a, b, c), targets and normals within δ (normals within δ / diam), neither an own-node row nor an exclusion, and both
# targets at least REUSE_GATE × diam = 1e-2 diam from their panels (a lower bound: to the box of the panel's corners in
# its frame, which holds the bilinear quadrilateral). The δ and the gate are filters; the guarantee has two parts.
#
# The same leaves (a certificate). The representative's walk records its target's least decision gap g
# (src/kernel/near_walk.jl): at every box the target is tested at, the admission's d - fac R (d its distance from the
# image of the box's centre, R the box's circumradius, fac = 1 + 2 η_leaf), and at every box split for it the split
# rule's |l_v - 2 l_u| and |l_u - 2 l_v| (l_u, l_v the box's sides; on an affine panel the split depends on the box
# alone, not the target, but on the panel's shape, which a rotation rounds). Between the two pairs' exact configurations
# x - y(u, v) moves by at most e on [0, 1]² (_gated_bound), so d moves by ≤ e, and R, l_u and l_v (differences of two
# of the panel's points) by ≤ ΔA + ΔB + ΔC ≤ e: an admission's gap by ≤ (1 + fac) e, a split's by ≤ 3 e. Each walk
# rounds a gap by ≤ rw (_walk_round). So where g > (2 + fac) e + rw_a + rw_r, the recipient's walk, from the same roots
# by the same rule objects (the clusters' splits, the halvings and the hand-off tests are the rules' and the parametric
# bounds'), makes every decision as the representative's did: by induction from the root, the same boxes and the same
# leaves. The record is -Inf, and the pair computed, for a target admitted at the depth cap (its leaf's error is not
# the admission's) or tested in a relative box (handed off: its separations formed from origin terms, which rw does not
# cover). Gated targets meet neither at the defaults: a box is handed off after ~50 halvings, a target 1e-2 diam away is
# resolved ~20 deep; the record makes this a check, not an assumption. (A box that cannot split at all, ~1074 halvings
# deep, is a leaf untested, alike in both walks, far past any gated target's depth.) The plan precedes the rows, so
# its gated shares are provisional: _near_pair_rows! records the representatives' gaps while it computes their rows,
# then computes the rows whose certificate fails (`uncertified`).
#
# The rows. With the same leaves, a computed row is Q_j[f] = Σ_i c_ij f(p_i), f = K J at the leaves' points p_i, with
# coefficients c_ij of the rules and the boxes alone (the leaf maps, the moment tables), the same for both pairs. So
# Q_j[f_a] - Q_j[f_r] = I_j[f_a - f_r] + (E_j[f_a] - E_j[f_r]), E_j = Q_j - I_j the leaves' quadrature error:
# - |I_j[f_a - f_r]| ≤ β A_j (A_j = ∫ |K φ_j|), β a conservative bound from the two pairs' actual differences and each
#   side's rounding (_gated_bound: the kernel, the Dᵀ numerator n·(x - y) and the Jacobian, pointwise);
# - E_j[f_a] - E_j[f_r] is the change of the leaves' error between the configurations c_r and c_a. Along
#   c(s) = c_r + s (c_a - c_r), E_j(c(s)) is analytic in s for |s| < 1/τ, τ = max(4 e / d, 2 eN / h, 2 εJ)
#   (_gated_bound: the separation moves by < d / 4, the numerator by < h / 2, the Jacobian by < J / 2, so none
#   vanishes), where |f| < 8 times its real size (|1/r| ≤ 1.52 / r, so 3.5 for its cube; N and J ≤ 1.5 times theirs)
#   and the leaves' error is that of a target at 3/4 of its distance, ≤ 8 L A_j (_gated_leaf). Cauchy's estimate on
#   |s| ≤ 1/τ:
#   |E_j[f_a] - E_j[f_r]| ≤ 8 L τ / (1 - τ) A_j = D. As τ ≤ 4 β, D ≤ 32 L β / (1 - τ): at the defaults L ≤ 1e-7, so D is
#   a few millionths of β, and the leaf rules' error no longer enters as an allowance of its own.
# A pair shares only where β + D ≤ REUSE_TOL - 2 REUSE_ROUND (REUSE_TOL = 1e-12; REUSE_ROUND per computed row, their
# rounding: a floor ~1.2e-14 of A_j) and its representative's gap certifies the leaves.
# Distance alone bounds neither the numerator nor the admission: targets 1e-12 and 1.001e-12 above a square's plane,
# 0.03 beside it, have Dᵀ rows 1e-3 apart (the numerator is the height); two targets 4.4e-16 apart across the root
# box's admission of a 1 × 1e-4 GCQ × GL(4) panel at the default η_leaf have Dᵀ rows 1.7e-11 of A_j apart (the root
# leaf's error), and at η_leaf = 0 single-layer rows 7e-4 apart. Below the gate the rows' sensitivity has no useful
# bound: a target 1.4e-8 diam from a square moved 4e-14 along it changes its Dᵀ row by 2e-6 relative, and rectangles
# of sides (1, nextfloat(1)) and (nextfloat(1), 1), 2.2e-16 apart in shape, differ by 1e-4 at a target 2e-12 from an
# edge.
#
# Curved panels never share. reuse = false computes no key, and every pair its own row (in the canonical frame still).

const REUSE_DELTA = 1.5e-15     # δ / diam: the rounding of the gated tier's inputs in a panel's frame
const REUSE_GATE = 1e-2         # the gated tier's least distance of a target from its panel, / diam
const NEAR_BATCH = 64           # targets per walk of a panel's ordinary rows (its kernel buffers, the walk's lists)

# ---- The exact tier's canonical frame ----

# the 48 signed permutations of the axes: (S x)_i = s_i x_{p_i}
const _SIGNED_PERMS = [(p, (s1, s2, s3)) for p in ((1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1))
                       for s1 in (1.0, -1.0) for s2 in (1.0, -1.0) for s3 in (1.0, -1.0)]

# S x for the signed permutation i, exactly (components permuted and negated), -0.0 as +0.0
@inline function _sperm(i::Integer, x::NTuple{3, Float64})
    p, s = _SIGNED_PERMS[i]
    return (s[1] * x[p[1]] + 0.0, s[2] * x[p[2]] + 0.0, s[3] * x[p[3]] + 0.0)
end

"""
    _canon_frame(g::_AffineGeom) -> (gc, perms)

The exact tier's canonical frame of an affine panel: gc = ((0, 0, 0), S a, S b, S c) for the signed permutations S
that make (S a, S b, S c) least lexicographically (`perms`, their indices; more than one when a signed permutation
maps the panel to itself, a square in a coordinate plane say), its diameter that of these coefficients' corners, so
that gc is a function of the canonical inputs alone.
"""
function _canon_frame(g::_AffineGeom)
    coeffs(i) = (_sperm(i, g.a)..., _sperm(i, g.b)..., _sperm(i, g.c)...)
    best = coeffs(1); perms = UInt8[1]
    for i in 2:length(_SIGNED_PERMS)
        c = coeffs(i)
        if isless(c, best)
            best = c; empty!(perms); push!(perms, i)
        elseif c == best
            push!(perms, i)
        end
    end
    a = (best[1], best[2], best[3]); b = (best[4], best[5], best[6]); c = (best[7], best[8], best[9])
    g0 = _AffineGeom((0.0, 0.0, 0.0), a, b, c, 0.0)
    return _AffineGeom(g0.o, a, b, c, _corner_diam((u, v) -> _point(g0, u, v))), perms
end

# the target's signed permutation among the panel's `perms` (_canon_frame): the one that makes (S w, S n) least
function _canon_perm(perms::Vector{UInt8}, w::NTuple{3, Float64}, n::NTuple{3, Float64})
    best = perms[1]
    length(perms) == 1 && return best
    bk = (_sperm(best, w)..., _sperm(best, n)...)
    for i in 2:length(perms)
        k = (_sperm(perms[i], w)..., _sperm(perms[i], n)...)
        isless(k, bk) && (best = perms[i]; bk = k)
    end
    return best
end

_target_w(T::_NearTargets, t::Int) = @inbounds (T.w[1, t], T.w[2, t], T.w[3, t])

# every target's signed permutation (_canon_perm) among the panel's `perms`
_canon_perms(perms::Vector{UInt8}, T::_NearTargets) =
    UInt8[_canon_perm(perms, _target_w(T, t), _near_nrm(T.nrm, t)) for t in eachindex(T.ur)]

"""
    _canon_targets(T, perm) -> _NearTargets

The targets T of a panel in its canonical frame, target t moved by the signed permutation perm[t] (w and the normal;
the foot (ur, vr) kept, -0.0 as +0.0), their cells and exclusions copied (a self row writes its exclusions during
the call).
"""
function _canon_targets(T::_NearTargets, perm::Vector{UInt8})
    W = similar(T.w); N = T.nrm === nothing ? nothing : similar(T.nrm)
    for t in eachindex(T.ur)
        W[1, t], W[2, t], W[3, t] = _sperm(perm[t], _target_w(T, t))
        N === nothing || ((N[1, t], N[2, t], N[3, t]) = _sperm(perm[t], _near_nrm(T.nrm, t)))
    end
    return _NearTargets(T.ur .+ 0.0, T.vr .+ 0.0, W, N, copy(T.cell), copy(T.excl))
end

"""
    _RowInputs

The exact tier's inputs of a pair: the rules (compared by identity), the panel's canonical (o, a, b, c), and in the
canonical frame the target's foot (ur, vr), offset w and normal ((0, 0, 0) for the single layer), and its owned cell
(0 for none, else (k - 1) n_v + l for the fine cell (k, l) of an own node's self row, n_v the fine v segments): all
that _near_rows! and _self_rows! read of a pair besides the build's kernel and depth (and the exclusion, which a
shared pair never has).
"""
struct _RowInputs
    ru::TensorRule1D
    rv::TensorRule1D
    coeffs::NTuple{4, NTuple{3, Float64}}
    ur::Float64
    vr::Float64
    w::NTuple{3, Float64}
    nrm::NTuple{3, Float64}
    owned::Int
end

# pair t of T on a panel of rules ru, rv in its canonical frame gc (_canon_frame), moved by the signed permutation s
function _row_inputs(ru::TensorRule1D, rv::TensorRule1D, gc::_AffineGeom, T::_NearTargets, t::Int, s::Integer)
    k, l = T.cell[t]
    return _RowInputs(ru, rv, (gc.o, gc.a, gc.b, gc.c), T.ur[t] + 0.0, T.vr[t] + 0.0, _sperm(s, _target_w(T, t)),
                      _sperm(s, _near_nrm(T.nrm, t)), k == 0 ? 0 : (k - 1) * length(rv.segs) + l)
end

# the exact tier's test: the rules the same objects, every other field equal
_same_inputs(a::_RowInputs, b::_RowInputs) =
    a.ru === b.ru && a.rv === b.rv && a.coeffs == b.coeffs && a.ur == b.ur && a.vr == b.vr && a.w == b.w &&
    a.nrm == b.nrm && a.owned == b.owned

# ---- The gated tier ----

const REUSE_TOL = 1e-12          # the gated tier's bound on max_j |Δrow_j| / A_j: a pair shares only below it
const REUSE_ROUND = 64 * eps()   # a computed row's rounding, / A_j (its floor ~1.2e-14 = 54 eps): two rows, twice this
const REUSE_LEAF_SAFETY = 1e4    # the leaf rules' error over its estimate ρ^-p, in the derivative term (_gated_leaf)

# The exponent p of a rule's leaves in one direction, a leaf erring by ~ρ^-p (ρ the Bernstein parameter of its target):
# a part of one segment (and each half of the weighted segment at the edge) by m = _near_part_order(nz) Gauss points
# against the segment's basis of degree nz - 1, 2m - nz + 1; a whole segment by its own nz nodes where the leaf order
# takes them (nz ≥ m), nz + 1; a cluster or an interval across segment ends (a rule of several segments) by the kernel
# interpolated at TENSOR_NEAR_Q points, the basis's moments exact, TENSOR_NEAR_Q. The least of the kinds the rule has
# (at least 18 for every rule).
function _leaf_exponent(r::TensorRule1D)
    nz = length(r.z0); m = _near_part_order(nz)
    p = 2m - nz + 1
    nz >= m && (p = min(p, nz + 1))
    length(r.segs) > 1 && (p = min(p, TENSOR_NEAR_Q))
    return p
end

"""
    _gated_leaf(ru, rv, η_leaf) -> L

The leaf rules' error figure in the gated tier's derivative term D = 8 L τ / (1 - τ) (see the header), relative to A_j:
the error of the leaves of a target at f' = 3 fac / 4 circumradii from them (fac = 1 + 2 η_leaf, the admission's; 3/4
of it for the complex configurations of D's estimate), L = REUSE_LEAF_SAFETY (ρ^-p_u + ρ^-p_v) for ρ = f' + √(f'² - 1)
and p each direction's leaf exponent (_leaf_exponent); -1, no gated tier, where f' ≤ 1 (η_leaf ≤ 1/6: no ellipse).
The constant over ρ^-p, at a leaf's admission: at most 3.2 measured for the single layer (the root leaf, GL(4 … 20) and
GCQ rules on square and 1 × 1e-4 panels), ~1e3 for Dᵀ (Codex's straddle on the 1 × 1e-4 GCQ × GL(4) panel: 1.74e-11
of A_j at ρ^-18 = 1.7e-14), so REUSE_LEAF_SAFETY = 1e4. At the defaults (f' = 2.25, p ≥ 18) L ≤ 1e-7, and D is
≤ 32 L β: a constant a thousand times larger still would move no share.
"""
function _gated_leaf(ru::TensorRule1D, rv::TensorRule1D, η_leaf::Real)
    f = 0.75 * (1 + 2 * Float64(η_leaf))
    f > 1 || return -1.0
    ρ = f + sqrt(f^2 - 1)
    return REUSE_LEAF_SAFETY * (ρ^(-_leaf_exponent(ru)) + ρ^(-_leaf_exponent(rv)))
end

"""
    _GatedPanel

An affine panel y(u, v) = o + u a + v b + u v c in its own orthonormal frame F (e1 = a / |a|, e2 = b's part across e1
normalized, e3 = e1 × e2: built from the panel's coefficients, so congruent panels get congruent frames), with what
the gated tier's bound needs of it: the shape F'(a, b, c), the box [lo, hi] of its corners' coordinates (y - y(0, 0))
in F, which holds the quadrilateral (a bilinear map is a convex combination of its corners), its corners y - y(0, 0),
|a|, |b|, |c|, a lower bound `jmin` of its Jacobian |y_u × y_v|, its rules and diameter, and ρs: the frame coordinates
of a vector v are within ρs |v| (2-norm over the three) of v's coordinates in an exactly orthonormal frame F* (the
polar factor of F: ‖F - F*‖₂ ≤ ‖FᵀF - I‖₂ ≤ ω, its Frobenius norm formed error-free, plus each dot's rounding γ3 |v|).
"""
struct _GatedPanel
    f1::NTuple{3, Float64}
    f2::NTuple{3, Float64}
    f3::NTuple{3, Float64}
    shape::NTuple{9, Float64}
    lo::NTuple{3, Float64}
    hi::NTuple{3, Float64}
    corners::NTuple{4, NTuple{3, Float64}}
    na::Float64
    nb::Float64
    nc::Float64
    jmin::Float64
    ρs::Float64
    ru::TensorRule1D
    rv::TensorRule1D
    diam::Float64
end

_in_frame(gp::_GatedPanel, x) = (_dot3(gp.f1, x), _dot3(gp.f2, x), _dot3(gp.f3, x))

# panel P (affine geometry g, its anchor frame) in its own frame; nothing when the frame or the Jacobian's bound fails
# (a degenerate panel)
function _gated_panel(P, g::_AffineGeom)
    na, nb, nc = _norm3(g.a), _norm3(g.b), _norm3(g.c)
    na > 0 && nb > 0 || return nothing
    f1 = g.a ./ na
    bp = g.b .- _dot3(f1, g.b) .* f1; nbp = _norm3(bp)
    nbp > 1e-8 * nb || return nothing
    f2 = bp ./ nbp; f3 = _cross3(f1, f2)
    fs = (f1, f2, f3)
    ω = sqrt(sum(_gram_defect(fs[i], fs[j], Float64(i == j))^2 for i in 1:3, j in 1:3)) + 1e-30
    ω <= 1e-13 || return nothing
    fr(x) = (_dot3(f1, x), _dot3(f2, x), _dot3(f3, x))
    A, B, C = fr(g.a), fr(g.b), fr(g.c)
    cn = ((0.0, 0.0, 0.0), g.a, g.a .+ g.b .+ g.c, g.b)
    cs = map(fr, cn)
    lo = ntuple(i -> minimum(c[i] for c in cs), Val(3)); hi = ntuple(i -> maximum(c[i] for c in cs), Val(3))
    # J = |y_u × y_v| with y_u × y_v = a × b + u a × c + v c × b (c × c = 0: affine in u, v), so J ≥ |f3·(y_u × y_v)| /
    # |f3|, affine in u, v: at least its least corner when the corners agree in sign (beyond their rounding)
    s00 = _dot3(f3, _cross3(g.a, g.b)); sac = _dot3(f3, _cross3(g.a, g.c)); scb = _dot3(f3, _cross3(g.c, g.b))
    sj = (s00, s00 + sac, s00 + scb, s00 + sac + scb)
    mJ = 8 * eps() * (na * nb + na * nc + nc * nb)
    jmin = all(>(mJ), sj) || all(<(-mJ), sj) ? (minimum(abs, sj) - mJ) / (1 + ω) : 0.0
    jmin > 0 || return nothing
    return _GatedPanel(f1, f2, f3, (A..., B..., C...), lo, hi, cn, na, nb, nc, jmin, ω + sqrt(3) * 3.1 * eps() * (1 + ω),
                       P.ru, P.rv, g.diam)
end

# fᵢ·fⱼ - δᵢⱼ to ~eps² (the products and their sum error-free, s - δ exact by Sterbenz near 1): a frame's orthonormality
# defect without the check's own rounding
function _gram_defect(a::NTuple{3, Float64}, b::NTuple{3, Float64}, δ::Float64)
    p1, e1 = _two_prod(a[1], b[1]); p2, e2 = _two_prod(a[2], b[2]); p3, e3 = _two_prod(a[3], b[3])
    s, r1 = _two_sum(p1, p2); s, r2 = _two_sum(s, p3)
    return (s - δ) + ((r1 + r2) + ((e1 + e2) + e3))
end

"""
    _GatedInputs

The gated tier's inputs of a pair: its panel (_GatedPanel) and its target in the panel's frame: the position
x - y(0, 0), the normal ((0, 0, 0) for the single layer) and `dist`, the distance to the box of the corners; and for the
bound: `rx`, x's rounding (its frame coordinates against the exact frame's, and x - y(0, 0)'s own formation), `dlb` a
lower bound of the target's distance from the panel, `rmax` an upper one, `hmin` a lower bound of the Dᵀ numerator
|n·(x - y)| over the panel (Inf for the single layer, 0 where it may vanish) and |n|; and the parts of the walk's
rounding of its gaps (_walk_round), `rw0` = 8 eps fu² (|a| + |b| + 2 |c|), fu = (1 + |ur|)(1 + |vr|), and
`rw1` = 8 eps rmax.
"""
struct _GatedInputs
    gp::_GatedPanel
    x::NTuple{3, Float64}
    nrm::NTuple{3, Float64}
    dist::Float64
    rx::Float64
    dlb::Float64
    rmax::Float64
    hmin::Float64
    nn::Float64
    dt::Bool
    rw0::Float64
    rw1::Float64
end

# pair t of T on the panel gp (affine geometry g)
function _gated_inputs(gp::_GatedPanel, g::_AffineGeom, T::_NearTargets, t::Int)
    ur, vr = T.ur[t], T.vr[t]; w = _target_w(T, t); n = _near_nrm(T.nrm, t)
    xr = _step(g, 0.0, 0.0, ur, vr) .+ w
    x = _in_frame(gp, xr)
    dist = sqrt(sum(i -> max(gp.lo[i] - x[i], 0.0, x[i] - gp.hi[i])^2, 1:3))
    # x - y(0, 0) formed: ur a + vr b + (ur vr) c (three products summed, γ4 of their sizes) plus w (one rounding)
    nx = _norm3(xr)
    e0 = 4.1 * eps() * (abs(ur) * gp.na + abs(vr) * gp.nb + abs(ur * vr) * gp.nc) + 1.1 * eps() * nx
    rx = e0 + gp.ρs * nx
    dlb = dist - rx - gp.ρs * (gp.na + gp.nb + gp.nc)
    # over the panel |x - y| is convex and n·(x - y) bilinear in (u, v): their extremes at the corners
    rmax = maximum(c -> _norm3(xr .- c), gp.corners) * (1 + 4 * eps()) + e0
    nn = _norm3(n); dt = T.nrm !== nothing
    hmin = Inf
    if dt
        N = map(c -> _dot3(n, xr .- c), gp.corners)
        mN = nn * (e0 + 4 * eps() * (nx + gp.na + gp.nb + gp.nc))
        hmin = all(>(mN), N) || all(<(-mN), N) ? minimum(abs, N) - mN : 0.0
    end
    fu = (1 + abs(ur)) * (1 + abs(vr))
    return _GatedInputs(gp, x, _in_frame(gp, n), dist, rx, dlb, rmax, hmin, nn, dt,
                        8 * eps() * fu^2 * (gp.na + gp.nb + 2 * gp.nc), 8 * eps() * rmax)
end

# The rounding of a gap in one walk of pair a's target (_admit_gap, _split_gap; the walk's step from the foot
# (ur, vr) ∈ [0, 1]², |du| ≤ 1 + |ur| and |dv| ≤ 1 + |vr|): the step's products and sums ≤ 3 u per term and its
# coefficient's (ur dv + vr du + du dv) ≤ 3 u · 3 fu, the parameter difference's u, w - step's and the norm's ≤ 3.5 u d
# (d ≤ rmax), the circumradius's and the sides' alike, times fac: ≤ u fu² (4 (|a| + |b|) + 20 |c|) + 3.5 u rmax +
# fac u (3 (|a| + |b| + 2 |c|) + 3.5 diam), u = eps / 2, within rw = (1 + fac) rw0 + rw1 + 8 eps fac diam
_walk_round(a::_GatedInputs, fac::Float64) = (1 + fac) * a.rw0 + a.rw1 + 8 * eps() * fac * a.gp.diam

# whether a pair at the gate: its target at least REUSE_GATE diam from its panel (a lower bound of the distance)
_gated(a::_GatedInputs) = a.dlb >= REUSE_GATE * a.gp.diam

# whether the tuples a and b agree within tol in every component
_within(a::NTuple{N, Float64}, b::NTuple{N, Float64}, tol::Float64) where N =
    (ok = true; for i in 1:N; ok &= abs(a[i] - b[i]) <= tol; end; ok)

# |a - b| of 3-tuples, and of the tuples' three components from i
_dist3(a, b) = _norm3(a .- b)
_dist3(a::NTuple{9, Float64}, b::NTuple{9, Float64}, i::Int) =
    hypot(a[i] - b[i], a[i + 1] - b[i + 1], a[i + 2] - b[i + 2])

"""
    _gated_bound(a, r) -> (β, e, τ)

A bound β on max_j |row_j(a) - row_j(r)| / A_j (A_j = ∫ |K φ_j| on r's pair) between the exact rows of two gated
pairs, Inf where none can be established; with the configurations' distance e and the relative size τ of their
difference (the derivative term's, see the header). In exactly orthonormal frames F*_a, F*_r the two configurations
differ by Δx in the target, Δa, Δb, Δc in the panel's coefficients and ν in the normal: their computed frame
coordinates' 2-norm differences plus each side's rounding (rx; ρs |v|). Then x - y(u, v) moves by at most
e = Δx + Δa + Δb + Δc on [0, 1]², its length r ≥ d (the lower of dlb, e < d / 2) changes by e, and the kernel by
- single layer: |Δ(1/r)| ≤ e / (r (r - e)) ≤ e / (d - e) · 1/r, so εK = e / (d - e);
- Dᵀ, N / r³ with N = n·(x - y): |ΔN| ≤ ν (r + e) + |n| e = eN (r ≤ rmax), and with |N| ≥ h (hmin) on the panel,
  γ = (d / (d - e))³ ≥ (r / r')³: |ΔK| ≤ |K| (γ eN / h + γ - 1) = εK |K|. The numerator is what the distance alone does
  not bound: at h ≪ d (a target 1e-12 above a square's plane, 0.03 beside it) eN / h is ~1e-3 where e / d is ~1e-13;
  where n·(x - y) can vanish on the panel (h = 0) no bound holds, as no relative one does for the rows of densities
  crowded where it does;
- Jacobian, J = |y_u × y_v| with y_u × y_v = a × b + u a × c + v c × b: |ΔJ| ≤ Σ |Δ(p × q)| ≤ Σ (Δp |q| + |p| Δq +
  Δp Δq) over the three products, εJ = that / jmin.
So |Δ(K J)| ≤ (εK + εJ + εK εJ) |K| J pointwise and |Δrow_j| ≤ β A_j, β = εK + εJ (1 + εK); the basis φ_j and the
parameter domain are the same for both (the rules are the same objects). τ = max(4 e / d, 2 eN / h, 2 εJ) ≤ 4 β.
"""
function _gated_bound(a::_GatedInputs, r::_GatedInputs)
    pa, pr = a.gp, r.gp
    Δx = _dist3(a.x, r.x) + a.rx + r.rx
    ΔA = _dist3(pa.shape, pr.shape, 1) + pa.ρs * pa.na + pr.ρs * pr.na
    ΔB = _dist3(pa.shape, pr.shape, 4) + pa.ρs * pa.nb + pr.ρs * pr.nb
    ΔC = _dist3(pa.shape, pr.shape, 7) + pa.ρs * pa.nc + pr.ρs * pr.nc
    e = Δx + ΔA + ΔB + ΔC
    d = min(a.dlb, r.dlb)
    d > 0 && e < d / 2 || return (β = Inf, e = e, τ = Inf)
    na, nb, nc = max(pa.na, pr.na), max(pa.nb, pr.nb), max(pa.nc, pr.nc)
    εJ = (ΔA * (nb + nc) + ΔB * (na + nc) + ΔC * (na + nb) + ΔA * ΔB + ΔA * ΔC + ΔC * ΔB) / min(pa.jmin, pr.jmin)
    τ = max(4 * e / d, 2 * εJ)
    if a.dt || r.dt
        h = min(a.hmin, r.hmin)
        h > 0 || return (β = Inf, e = e, τ = Inf)
        ν = _dist3(a.nrm, r.nrm) + pa.ρs * a.nn + pr.ρs * r.nn
        γ = (d / (d - e))^3
        eN = ν * (max(a.rmax, r.rmax) + e) + max(a.nn, r.nn) * e
        εK = γ * eN / h + (γ - 1)
        τ = max(τ, 2 * eN / h)
    else
        εK = e / (d - e)
    end
    return (β = εK + εJ * (1 + εK), e = e, τ = τ)
end

# The gated tier's test of a pair (inputs a) against a representative (r), at fac = 1 + 2 η_leaf and the leaf figure L
# (_gated_leaf): the targets, normals and shapes within δ (normals δ / diam; the targets first, which tell most pairs
# apart), the diameters within 4 eps, the rules the same objects, both at the gate, and β + D within
# REUSE_TOL - 2 REUSE_ROUND (see the header). Returns the gap the representative's walk must exceed for the share to
# stand, (2 + fac) e + rw_a + rw_r (_walk_round), or -1 for no match.
function _gated_match(a::_GatedInputs, r::_GatedInputs, fac::Float64, L::Float64)
    pa, pr = a.gp, r.gp
    δ = REUSE_DELTA * pr.diam
    (_within(a.x, r.x, δ) && _within(a.nrm, r.nrm, REUSE_DELTA) && _within(pa.shape, pr.shape, δ) &&
     abs(pa.diam - pr.diam) <= 4 * eps() * max(pa.diam, pr.diam) && pa.ru === pr.ru && pa.rv === pr.rv &&
     a.dt == r.dt && _gated(a) && _gated(r)) || return -1.0
    b = _gated_bound(a, r)
    b.τ < 1 && b.β + 8 * L * b.τ / (1 - b.τ) <= REUSE_TOL - 2 * REUSE_ROUND || return -1.0
    return (2 + fac) * b.e + _walk_round(a, fac) + _walk_round(r, fac)
end

# ---- Keys and the plan ----

"""
    _row_key(h, x, unit) -> UInt

The key that locates a pair's candidates: the hash h (its class, and the values before) extended by the values x
rounded to `unit` (a power of two, so x / unit is exact; -0.0 as +0.0). Equal values give equal keys; values a rounding
apart give equal keys unless they straddle an odd multiple of unit / 2, which loses a candidate and never makes a wrong
share (the tier's test decides).
"""
@inline function _row_key(h::UInt, x::NTuple{N, Float64}, unit::Float64) where N
    for xi in x
        h = hash(round(xi / unit) + 0.0, h)
    end
    return h
end

"""
    _ReusePlan

Which pairs of a build compute their rows and which take another's. Per panel k and pair t (target t of Ts[k]):
`src[k][t]` = (0, 0) for a computed row, else the representative (k', t') whose computed row it takes; `tier[k][t]` 0,
1 (exact) or 2 (gated); `perm[k][t]` the signed permutation of the pair's canonical frame (_canon_targets). `geom[k]`
is the canonical frame panel k's rows are evaluated in when it is affine, `nothing` for a curved panel (its rows in
its own geometry). A gated share is provisional until _near_pair_rows! has checked its certificate: `need[k][t]` the
gap its representative's walk must exceed (_gated_match), `gap[k']` the gaps panel k''s walks recorded (empty but for
the panels of representatives; NaN for a pair not walked). Counters: `keys` computed, `eligible` pairs (all given),
rows `computed`, rows shared by the `exact` and the `gated` tier, and gated shares whose certificate failed, computed
after all (`uncertified`; _near_pair_rows! moves them from `gated` to `computed`).
"""
mutable struct _ReusePlan
    geom::Vector{Union{Nothing, _AffineGeom}}
    perm::Vector{Vector{UInt8}}
    src::Vector{Vector{NTuple{2, Int}}}
    tier::Vector{Vector{UInt8}}
    need::Vector{Vector{Float64}}
    gap::Vector{Vector{Float64}}
    keys::Int
    eligible::Int
    computed::Int
    exact::Int
    gated::Int
    uncertified::Int
end

"""
    _reuse_plan(ps, gs, Ts, kernel; reuse = true, η_leaf = 1, max_depth = 120) -> _ReusePlan

The guarded-reuse plan of a build's pairs: panel k (`ps[k]`, its near geometry `gs[k]`) with the targets `Ts[k]`, one
pair each, of the kernel :dt (normals in T.nrm; no owned targets) or :sl (owned targets for self rows). Every affine
panel gets its canonical frame. With `reuse`, the pairs are grouped by class (the rules, and the canonical diameter to
2^-30) and, within a class, by their target's distance from the panel's centre and height above its plane
(_group_cells), so that a class spreads over the threads; each group in its panels' order and their pairs' order: a
pair takes the first representative of its exact key whose inputs are equal (_same_inputs), else, at the gate and not
owned, the first of its gated key that passes _gated_match, else it is computed and becomes a representative of both.
A gated share is provisional: it stands when the representative's walk certifies the leaves (_near_pair_rows!). The
gated tier needs the build's `η_leaf` (its admission, and the leaf figure of _gated_leaf: none for η_leaf ≤ 1/6);
`max_depth` is the walk's (a target admitted at the cap gets no certificate). A pair with a caller's exclusion
(T.excl) is computed. The plan is the same on any number of threads. Without `reuse`, no key: every pair is computed.
"""
function _reuse_plan(ps::AbstractVector, gs::AbstractVector, Ts::AbstractVector{<:_NearTargets}, kernel::Symbol;
                     reuse::Bool = true, η_leaf::Real = 1.0, max_depth::Int = 120)
    kernel in (:dt, :sl) || throw(ArgumentError("_reuse_plan: kernel must be :dt or :sl, got :$kernel"))
    np = length(ps)
    length(gs) == np && length(Ts) == np ||
        throw(DimensionMismatch("_reuse_plan: $np panels, $(length(gs)) geometries, $(length(Ts)) target sets"))
    for (k, T) in enumerate(Ts)
        kernel == :dt && T.nrm === nothing && throw(ArgumentError("_reuse_plan: Dᵀ rows need the targets' normals"))
        kernel == :dt && any(!=((0, 0)), T.cell) &&
            throw(ArgumentError("_reuse_plan: panel $k has owned targets in a Dᵀ build (an own node lies in its " *
                                "panel's plane, where the row is zero: no self row)"))
    end
    geom = Vector{Union{Nothing, _AffineGeom}}(nothing, np); perm = Vector{Vector{UInt8}}(undef, np)
    gps = Vector{Union{Nothing, _GatedPanel}}(nothing, np); cells = Vector{Vector{UInt8}}(undef, np)
    fac = 1 + 2 * Float64(η_leaf); L = fill(-1.0, np)          # the gated tier's leaf figure per panel (_gated_leaf)
    src = [fill((0, 0), length(T.ur)) for T in Ts]; tier = [zeros(UInt8, length(T.ur)) for T in Ts]
    _tforeach(np) do k
        g = gs[k]; T = Ts[k]
        if g isa _AffineGeom
            gc, sp = _canon_frame(g)
            geom[k] = gc
            perm[k] = _canon_perms(sp, T)
            if reuse
                L[k] = _gated_leaf(ps[k].ru, ps[k].rv, η_leaf)
                L[k] >= 0 && (gps[k] = _gated_panel(ps[k], g))
                cells[k] = _group_cells(gc, T, perm[k])
            end
        else
            perm[k] = UInt8[]
        end
    end
    n = sum(T -> length(T.ur), Ts; init = 0)
    gap = [Float64[] for _ in 1:np]
    reuse || return _ReusePlan(geom, perm, src, tier, [Float64[] for _ in 1:np], gap, 0, n, n, 0, 0, 0)
    need = [gps[k] === nothing ? Float64[] : fill(NaN, length(Ts[k].ur)) for k in 1:np]
    # the classes: the rules and the canonical diameter (exact tier: equal; gated: within 4 eps, so a class rounds
    # it to 2^-30), each class's panels in order
    cls = Dict{Tuple{UInt, UInt, Int, Float64}, Vector{Int}}()
    for k in 1:np
        gs[k] isa _AffineGeom || continue
        d = geom[k].diam
        push!(get!(() -> Int[], cls, (objectid(ps[k].ru), objectid(ps[k].rv), exponent(d),
                                      round(d / ldexp(1.0, exponent(d) - 30)))), k)
    end
    # the groups: a class's pairs by their cells, each a list of (panel, its pairs in order), the panels in order
    groups = Vector{Vector{Tuple{Int, Vector{Int}}}}()
    for ks in values(cls)
        bins = Dict{UInt8, Vector{Tuple{Int, Vector{Int}}}}()
        for k in ks
            byc = Dict{UInt8, Vector{Int}}()
            for (t, c) in enumerate(cells[k])
                push!(get!(() -> Int[], byc, c), t)
            end
            for c in sort!(collect(keys(byc)))
                push!(get!(() -> Tuple{Int, Vector{Int}}[], bins, c), (k, byc[c]))
            end
        end
        append!(groups, values(bins))
    end
    counts = zeros(Int, length(groups), 3)
    _tforeach(sortperm([sum(r -> length(r[2]), grp) for grp in groups]; rev = true)) do c
        tb = _RepTables()
        for (k, tix) in groups[c]
            P = ps[k]
            r = _plan_panel!(tb, src[k], tier[k], need[k], k, P.ru, P.rv, gs[k]::_AffineGeom, geom[k]::_AffineGeom,
                             gps[k], Ts[k], perm[k], tix, fac, L[k])
            counts[c, 1] += r[1]; counts[c, 2] += r[2]; counts[c, 3] += r[3]
        end
    end
    ne, ng = sum(counts[:, 2]), sum(counts[:, 3])
    return _ReusePlan(geom, perm, src, tier, need, gap, sum(counts[:, 1]), n, n - ne - ng, ne, ng, 0)
end

# The group cells of a panel's pairs (canonical frame gc, the targets T moved by perm): the target's distance r from
# the panel's centre y(1/2, 1/2) and its height h above the panel's plane, both from the canonical inputs and so
# bitwise equal for the exact tier's pairs, and equal to rounding for the gated tier's (isometries keep them: not
# the foot, which for a far target of a bilinear panel can land on another corner, nor a frame's signed coordinates,
# which a reflection flips), each on a grid of diam / 4 offset from its multiples (16 × 16 cells, the last open). A pair
# loses a candidate only where r or h lies within rounding of a cell's side, and never gets a wrong share.
function _group_cells(gc::_AffineGeom, T::_NearTargets, perm::Vector{UInt8})
    m = _point(gc, 0.5, 0.5)
    nv = _cross3(gc.a, gc.b); nn = _norm3(nv)
    n = nn > 0 ? nv ./ nn : (0.0, 0.0, 0.0)
    s = 4 / gc.diam
    cell(z) = clamp(floor(Int, s * z + 0.37), 0, 15)
    return UInt8[(x = (_step(gc, 0.0, 0.0, T.ur[t] + 0.0, T.vr[t] + 0.0) .+ _sperm(perm[t], _target_w(T, t))) .- m;
                  16 * cell(_norm3(x)) + cell(abs(_dot3(n, x)))) for t in eachindex(T.ur)]
end

# One group's representatives (see _reuse_plan): per tier a table of key => their ids, their inputs and their pairs
struct _RepTables
    exact::Dict{UInt, Vector{Int}}
    re::Vector{_RowInputs}
    we::Vector{NTuple{2, Int}}
    gated::Dict{UInt, Vector{Int}}
    rg::Vector{_GatedInputs}
    wg::Vector{NTuple{2, Int}}
end
_RepTables() = _RepTables(Dict{UInt, Vector{Int}}(), _RowInputs[], NTuple{2, Int}[], Dict{UInt, Vector{Int}}(),
                          _GatedInputs[], NTuple{2, Int}[])

# the first representative of the key whose inputs pass the tier's test, or 0
function _find_rep(tab::Dict{UInt, Vector{Int}}, key::UInt, reps::Vector{_RowInputs}, ri::_RowInputs)
    ids = get(tab, key, nothing)
    ids === nothing && return 0
    for i in ids
        _same_inputs(ri, reps[i]) && return i
    end
    return 0
end
function _find_rep(tab::Dict{UInt, Vector{Int}}, key::UInt, reps::Vector{_GatedInputs}, gi::_GatedInputs,
                   fac::Float64, L::Float64)
    ids = get(tab, key, nothing)
    ids === nothing && return 0, -1.0
    for i in ids
        nd = _gated_match(gi, reps[i], fac, L)
        nd >= 0 && return i, nd
    end
    return 0, -1.0
end

# The pairs tix of panel k, in order, against the group's representatives tb (behind this function barrier the panel's
# and the targets' types are concrete): a pair takes the first representative of its exact key with equal inputs, else
# (at the gate, not owned) the first of its gated key that passes _gated_match (its need into `need`), else it is
# computed and becomes a representative of both tiers. Returns (keys, exact shares, gated shares).
function _plan_panel!(tb::_RepTables, src::Vector{NTuple{2, Int}}, tier::Vector{UInt8}, need::Vector{Float64}, k::Int,
                      ru::TensorRule1D, rv::TensorRule1D, g::_AffineGeom, gc::_AffineGeom,
                      gp::Union{Nothing, _GatedPanel}, T::_NearTargets, perm::Vector{UInt8}, tix::Vector{Int},
                      fac::Float64, L::Float64)
    nkeys = 0; ne = 0; ng = 0
    e = exponent(gc.diam); ue = ldexp(1.0, e - 50); ug = ldexp(1.0, e - 30)
    he = hash((gc.a, gc.b, gc.c))                                         # the panel's canonical shape
    hg = gp === nothing ? UInt(0) : _row_key(UInt(0), gp.shape, ug)       # and in its own frame, rounded
    for t in tix
        isnan(T.excl[t][1]) || continue              # (a caller's exclusion is no input of the key: computed)
        ri = _row_inputs(ru, rv, gc, T, t, perm[t])
        key = _row_key(_row_key(_row_key(hash(ri.owned, he), (ri.ur, ri.vr), 2.0^-50), ri.w, ue), ri.nrm, 2.0^-50)
        nkeys += 1
        r = _find_rep(tb.exact, key, tb.re, ri)
        if r != 0
            src[t] = tb.we[r]; tier[t] = 0x01; ne += 1
            continue
        end
        if gp !== nothing && ri.owned == 0
            gi = _gated_inputs(gp, g, T, t)
            if _gated(gi)
                gkey = _row_key(_row_key(hg, gi.x, ug), gi.nrm, 2.0^-30)
                nkeys += 1
                r, nd = _find_rep(tb.gated, gkey, tb.rg, gi, fac, L)
                if r != 0
                    src[t] = tb.wg[r]; tier[t] = 0x02; need[t] = nd; ng += 1
                    continue
                end
                push!(tb.rg, gi); push!(tb.wg, (k, t)); push!(get!(() -> Int[], tb.gated, gkey), length(tb.rg))
            end
        end
        push!(tb.re, ri); push!(tb.we, (k, t)); push!(get!(() -> Int[], tb.exact, key), length(tb.re))
    end
    return nkeys, ne, ng
end

# ---- The rows of a build's pairs ----

"""
    _near_pair_rows!(sink!, ps, gs, Ts, plan, kernel; η_leaf = 1, max_depth = 120)

The rows of the computed pairs of `plan` (_reuse_plan of the same ps, gs, Ts and kernel), batch by batch, each handed
to `sink!(k, ix, R)` as it is produced: panel k, the batch's targets ix (indices into Ts[k], in their order) and R
(nb_u × length(ix) × nb_v, as _near_rows! writes them), a buffer of the calling task that sink! must read before it
returns (no row is kept here). The batches of a panel: its owned targets (single layer: its own nodes) in their order,
SELF_BATCH at a time by _self_rows!, then the others NEAR_BATCH at a time by _near_rows!; an affine panel's in the frame
plan.geom[k] (_canon_targets), a curved panel's in its own geometry gs[k]. The batches go over the threads, the owned
ones (the Duffy rules) first, one workspace and row buffer per task; sink! is called from the threads, never twice for
one pair. The rows do not depend on the number of threads: a batch is the same targets in the same order on any.

The gated shares' certificates (see the header): the walks of the panels that hold representatives record their gaps
(plan.gap) while their rows are computed; then every gated share stands iff its representative's gap exceeds its need
(plan.need), and those that fail are computed in a second round of batches, their plan entries turned to computed
rows (plan.src, plan.tier and the counters; `uncertified` counts them). The caller copies the shared rows after this
returns, from plan.src as it then stands. A plan's rows computed once more find every certificate standing.
"""
function _near_pair_rows!(sink!::F, ps::AbstractVector, gs::AbstractVector, Ts::AbstractVector{<:_NearTargets},
                          plan::_ReusePlan, kernel::Symbol; η_leaf::Real = 1.0, max_depth::Int = 120) where F
    kernel in (:dt, :sl) || throw(ArgumentError("_near_pair_rows!: kernel must be :dt or :sl, got :$kernel"))
    for k in eachindex(ps), t in eachindex(plan.tier[k])          # the panels of gated representatives record
        plan.tier[k][t] == 0x02 || continue
        k2 = plan.src[k][t][1]
        isempty(plan.gap[k2]) && (plan.gap[k2] = fill(NaN, length(Ts[k2].ur)))
    end
    _pair_batches!(sink!, ps, gs, Ts, plan, [findall(==((0, 0)), s) for s in plan.src], kernel, true; η_leaf, max_depth)
    redo = [Int[] for _ in ps]
    for k in eachindex(ps), t in eachindex(plan.tier[k])
        plan.tier[k][t] == 0x02 || continue
        k2, t2 = plan.src[k][t]
        plan.gap[k2][t2] > plan.need[k][t] && continue             # (NaN, -Inf: no certificate)
        plan.src[k][t] = (0, 0); plan.tier[k][t] = 0x00; push!(redo[k], t)
    end
    nr = sum(length, redo)
    if nr > 0
        _pair_batches!(sink!, ps, gs, Ts, plan, redo, kernel, false; η_leaf, max_depth)
        plan.computed += nr; plan.gated -= nr; plan.uncertified += nr
    end
    return nothing
end

# The batches of the pairs sel[k] of every panel k (sorted), on the threads (see _near_pair_rows!); with `record`, the
# walks of a panel with a gap vector (plan.gap[k] not empty) record into it
function _pair_batches!(sink!::F, ps::AbstractVector, gs::AbstractVector, Ts::AbstractVector{<:_NearTargets},
                        plan::_ReusePlan, sel::Vector{Vector{Int}}, kernel::Symbol, record::Bool; η_leaf,
                        max_depth) where F
    items = Tuple{Int, Vector{Int}, Bool}[]                     # (panel, targets, owned)
    for k in eachindex(ps)
        cell = Ts[k].cell
        own = [t for t in sel[k] if cell[t] != (0, 0)]
        rest = [t for t in sel[k] if cell[t] == (0, 0)]
        foreach(c -> push!(items, (k, collect(c), true)), Iterators.partition(own, SELF_BATCH))
        foreach(c -> push!(items, (k, collect(c), false)), Iterators.partition(rest, NEAR_BATCH))
    end
    isempty(items) && return nothing
    order = sortperm([(!it[3], -length(it[2]), i) for (i, it) in enumerate(items)])
    nt = Threads.nthreads()
    pool = Channel{Tuple{_NearWS, Vector{Float64}}}(nt)
    foreach(_ -> put!(pool, (_NearWS(), Float64[])), 1:nt)
    _tforeach(order) do i
        k, ix, own = items[i]
        ws, buf = take!(pool)
        try
            gap = record && !own && !isempty(plan.gap[k]) ? plan.gap[k] : nothing
            _pair_batch!(sink!, ps[k], gs[k], plan.geom[k], plan.perm[k], Ts[k], k, ix, own, kernel, ws, buf, gap;
                         η_leaf, max_depth)
        finally
            put!(pool, (ws, buf))
        end
    end
    return nothing
end

# One batch of _near_pair_rows! (behind this function barrier the panel's, geometry's and targets' types are concrete):
# the targets ix of T0, moved to the canonical frame gc (unless nothing), their rows into the task's buffer, then sink!;
# with a gap vector, the walk records the targets' gaps into it (gap[ix])
function _pair_batch!(sink!::F, P, g0, gc, perm::Vector{UInt8}, T0::_NearTargets, k::Int, ix::Vector{Int}, own::Bool,
                      kernel::Symbol, ws::_NearWS, buf::Vector{Float64}, gap::Union{Nothing, Vector{Float64}};
                      η_leaf, max_depth) where F
    T = _sub_targets(T0, ix)
    gc === nothing || (T = _canon_targets(T, perm[ix]))
    gap === nothing || (T = _NearTargets(T.ur, T.vr, T.w, T.nrm, T.cell, T.excl, fill(Inf, length(ix))))
    nbu, nbv = size(P.ru.P, 2), size(P.rv.P, 2)
    R = _near_buf(buf, nbu, length(ix), nbv)
    fill!(R, 0.0)
    g = gc === nothing ? g0 : gc
    if own
        _self_rows!(R, g, P.ru, P.rv, T, ws; η_leaf, max_depth, panel = k)
    else
        _near_rows!(R, g, P.ru, P.rv, T, ws, kernel == :dt ? Val(:dt) : Val(:sl); η_leaf, max_depth, panel = k)
    end
    gap === nothing || (gap[ix] .= T.gap)
    sink!(k, ix, R)
    return nothing
end

# the targets ix of T, in that order (copies)
_sub_targets(T::_NearTargets, ix::Vector{Int}) =
    _NearTargets(T.ur[ix], T.vr[ix], T.w[:, ix], T.nrm === nothing ? nothing : T.nrm[:, ix], T.cell[ix], T.excl[ix])

"""
    _near_pair_rows(ps, gs, Ts, kernel; reuse = true, η_leaf = 1, max_depth = 120) -> (Rs, plan)

The rows of every pair of a build (see _reuse_plan for the arguments), with guarded reuse, as dense arrays: Rs[k]
(nb_u × the targets of Ts[k] × nb_v, as _near_rows!) holds the row of each target of panel k. The plan, the computed
rows by _near_pair_rows!, then every shared row copied from its representative's panel. All the pairs' rows at once:
for tests and small builds; a builder writes each batch into its own storage through _near_pair_rows! instead.
"""
function _near_pair_rows(ps::AbstractVector, gs::AbstractVector, Ts::AbstractVector{<:_NearTargets}, kernel::Symbol;
                         reuse::Bool = true, η_leaf::Real = 1.0, max_depth::Int = 120)
    plan = _reuse_plan(ps, gs, Ts, kernel; reuse, η_leaf, max_depth)
    Rs = [zeros(size(P.ru.P, 2), length(T.ur), size(P.rv.P, 2)) for (P, T) in zip(ps, Ts)]
    _near_pair_rows!(ps, gs, Ts, plan, kernel; η_leaf, max_depth) do k, ix, R
        @views Rs[k][:, ix, :] .= R
    end
    _tforeach(length(ps)) do k
        for (t, (k2, t2)) in enumerate(plan.src[k])
            k2 == 0 || (@views Rs[k][:, t, :] .= Rs[k2][:, t2, :])
        end
    end
    return Rs, plan
end
