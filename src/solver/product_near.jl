# The near builder's pairs: which (panel, target) rows a build computes, and in which frame. Not to be confused with
# src/kernel/product_near.jl, the product-integration tables and leaf maps of the one traversal, below the walk and one
# row at a time; this file works a level up, on the (panel, target) pairs of a whole build, over _near_rows! and
# _self_rows!: the near predicate with its enclosure, and guarded reuse. The rest of the one near builder is beside it:
# the node-rule policy in backends.jl, snapping and the panel blocks in near_blocks.jl.

# ---- The near predicate ----
# One decision per (panel, target) pair, gcq_near's, for every build that asks which pairs are near (the Dᵀ
# corrections and potentials of TensorPanels, the target-driven refinement, potential_tensor), and one enclosure,
# near_enclosure: a ball that holds every target gcq_near can call near, so that the targets a KD tree finds in it are
# a superset of the panel's near targets, each then decided by gcq_near.

_check_gcq_far(gcq_far::Symbol) = gcq_far === :max || gcq_far === :direction ||
    throw(ArgumentError("gcq_far must be :max or :direction, got :$gcq_far"))

# distance from local point xl to the sub-rectangle [ua,ub]×[va,vb] of p
function _tensor_rect_dist(p::TensorPanel, xl, ua = 0.0, ub = 1.0, va = 0.0, vb = 1.0)
    r = xl .- p.o
    u = dot(r, p.eu) / p.Lu; v = dot(r, p.ev) / p.Lv
    uc = clamp(u, ua, ub); vc = clamp(v, va, vb)
    return norm(r .- (uc * p.Lu) .* p.eu .- (vc * p.Lv) .* p.ev)
end

# Bernstein-ellipse parameter of a target at reference coordinate t ∈ R and
# scaled perpendicular distance δ from the segment [-1, 1]
function _bernstein_rho(t, δ)
    z = complex(t, δ)
    w = abs(z + sqrt(z - 1) * sqrt(z + 1))
    return max(w, 1 / w)
end

# the length that the near distance of p's GCQ directions is measured in: its larger side (gcq_far = :max), or the GCQ
# direction's own (:direction; the larger side for a corner panel, GCQ in both)
_gcq_length(p::TensorPanel, gcq_far::Symbol) =
    gcq_far === :max || (is_gcq(p.ru) && is_gcq(p.rv)) ? max(p.Lu, p.Lv) : is_gcq(p.ru) ? p.Lu : p.Lv

"""
    gcq_near(p::TensorPanel, xl; quad_tol, η_gcq, gcq_far) -> (near::Bool, su::Bool, sv::Bool)

Whether the target `xl` (in p's anchor frame) is near the panel `p`, whose own rule is then not accurate to `quad_tol`,
and in which directions (`su` along u, `sv` along v: the directions the target-driven refinement splits);
`near == su || sv`. A Gauss-Legendre direction with n points has error ≈ ρ^{-2n}, with ρ the Bernstein-ellipse
parameter of the target for that direction (its distance from the panel in the other two directions counted as the
ellipse's minor axis): the pair is near when the sum over the GL directions is ≥ `quad_tol`, and then each GL direction
whose own term is ≥ `quad_tol / 2` is near. A GCQ direction (span of polynomial degree ≈ 20 times the edge powers)
requires a distance of at least `η_gcq` lengths: of the panel's larger side (`gcq_far = :max`; within it the larger
side is the near direction, both when they are equal), or of the GCQ direction itself (`gcq_far = :direction`, the
near direction; for a corner panel, GCQ in both directions, the larger side as with `:max`). The node rule of an edge or
corner panel, for a density s^pw × smooth, is accurate to about 5e-10 at 1, and 1e-10 at 2, lengths of its GCQ
direction once the GL direction is resolved, so `:direction` with η_gcq = 2 keeps quad_tol ≥ 1e-10 while skipping the
long sides of edge panels. `gcq_far` other than `:max` and `:direction` is an `ArgumentError`, on any panel.
"""
function gcq_near(p::TensorPanel, xl; quad_tol::Real, η_gcq::Real, gcq_far::Symbol)
    _check_gcq_far(gcq_far)
    gu = is_gcq(p.ru); gv = is_gcq(p.rv)
    su = sv = false
    if (gu || gv) && _tensor_rect_dist(p, xl) <= η_gcq * _gcq_length(p, gcq_far)
        if gcq_far === :max || (gu && gv)
            su = p.Lu >= p.Lv; sv = p.Lv >= p.Lu
        else
            su = gu; sv = gv
        end
    end
    r = xl .- p.o
    u = dot(r, p.eu) / p.Lu; v = dot(r, p.ev) / p.Lv; h = abs(dot(r, p.normal))
    du = max(0.0, -u, u - 1) * p.Lu; dv = max(0.0, -v, v - 1) * p.Lv
    eu = gu ? 0.0 : _bernstein_rho(2u - 1, 2 * hypot(h, dv) / p.Lu)^(-2 * length(p.ru.x))
    ev = gv ? 0.0 : _bernstein_rho(2v - 1, 2 * hypot(h, du) / p.Lv)^(-2 * length(p.rv.x))
    # (eu + ev ≥ quad_tol makes one of them ≥ quad_tol / 2, in floating point too: two floats below quad_tol / 2 sum
    # to at most prevfloat(quad_tol), and rounding is monotone)
    if eu + ev >= quad_tol
        eu >= quad_tol / 2 && (su = true)
        ev >= quad_tol / 2 && (sv = true)
    end
    return (su || sv, su, sv)
end

"""
    _gcq_isnear(p::TensorPanel, xl; quad_tol, η_gcq, gcq_far) -> Bool

gcq_near's near flag alone, `gcq_near(p, xl; ...)[1]` exactly (in floating point too: see there), for the callers that
need no directions (the builder's lists, potential_tensor, the campaign's count): the GCQ distance first, which decides
most near pairs of an edge panel without the Bernstein terms (~90 ns a candidate less).
"""
function _gcq_isnear(p::TensorPanel, xl; quad_tol::Real, η_gcq::Real, gcq_far::Symbol)
    _check_gcq_far(gcq_far)
    gu = is_gcq(p.ru); gv = is_gcq(p.rv)
    (gu || gv) && _tensor_rect_dist(p, xl) <= η_gcq * _gcq_length(p, gcq_far) && return true
    r = xl .- p.o
    u = dot(r, p.eu) / p.Lu; v = dot(r, p.ev) / p.Lv; h = abs(dot(r, p.normal))
    du = max(0.0, -u, u - 1) * p.Lu; dv = max(0.0, -v, v - 1) * p.Lv
    eu = gu ? 0.0 : _bernstein_rho(2u - 1, 2 * hypot(h, dv) / p.Lu)^(-2 * length(p.ru.x))
    ev = gv ? 0.0 : _bernstein_rho(2v - 1, 2 * hypot(h, du) / p.Lv)^(-2 * length(p.rv.x))
    return eu + ev >= quad_tol
end

"""
    tensor_isfar(p, xl; quad_tol=1e-12, η_gcq=2.0, gcq_far=:max)

Whether the panel's own rule may be used for target `xl` (in p's anchor frame): the complement of the near predicate,
`!DielectricBIE.gcq_near(p, xl; quad_tol, η_gcq, gcq_far)[1]` (its rule there; computed by its flag alone,
`_gcq_isnear`), with these defaults. Module-qualified, not exported.
"""
tensor_isfar(p::TensorPanel, xl; quad_tol = 1e-12, η_gcq = 2.0, gcq_far::Symbol = :max) =
    !_gcq_isnear(p, xl; quad_tol, η_gcq, gcq_far)

_check_admission(admission::Symbol) = admission === :tensor || admission === :planar ||
    throw(ArgumentError("admission must be :tensor or :planar, got :$admission"))

"""
    _pn_geom(P) -> _AffineGeom

The near traversal's geometry of a flat panel: a polyhedron panel's from its map's data (`_near_geom`), any other
`CurvedPanel`'s from its callable map, y(u, v) = o + u a + v b + u v c with o, a, b, c from the corners, accepted when
the map agrees with it to 1e-12 of the diameter at three probe points (an `ArgumentError` otherwise: a curved map).
Either way the rules' fine segments must tile [0, 1] (`_pn_check_segs`).
"""
_pn_geom(P::CurvedPanel{<:_BilinearMap}) = (_pn_check_segs(P); _near_geom(P))
function _pn_geom(P::CurvedPanel)
    _pn_check_segs(P)
    y(u, v) = curved_lpoint(P, u, v)
    o = y(0.0, 0.0); a = y(1.0, 0.0) .- o; b = y(0.0, 1.0) .- o
    g = _AffineGeom(o, a, b, y(1.0, 1.0) .- o .- a .- b, _curved_diam(P, 0.0, 1.0, 0.0, 1.0))
    all(_norm3(y(u, v) .- _point(g, u, v)) <= 1e-12 * g.diam for (u, v) in ((0.3, 0.7), (0.8, 0.1), (0.5, 0.5))) ||
        throw(ArgumentError("near builder: the panel's map is not bilinear"))
    return g
end

# An ArgumentError unless the fine segments of each of P's rules tile its parameter interval [0, 1] exactly: each
# [a, b] running forward (a < b: ends that join can still double back, [0, 0.75], [0.75, 0.25], [0.25, 1], or hold a
# segment of zero width), the first from 0, each from the end of the one before (==), the last to 1. The traversal integrates a rule's segments as given
# (a rule without clusters segment by segment, near_walk.jl's roots), so a gap, an overlap or a short rule would give a
# wrong integral silently (σ = 1 on the unit square with [0, 0.4] and [0.6, 1]: 0.1262 at the centre, against
# 0.2805). The retired planar engine checked the same (exempting a rule of one segment, which it took to be [0, 1]).
function _pn_check_segs(P::CurvedPanel)
    for (r, dir) in ((P.ru, 'u'), (P.rv, 'v'))
        sg = r.segs
        !isempty(sg) && sg[1][1] == 0 && sg[end][2] == 1 && all(sg[k][1] == sg[k - 1][2] for k in 2:length(sg)) &&
            all(a < b for (a, b) in sg) ||
            throw(ArgumentError("near builder: the fine segments of a panel's rule in $dir must tile [0, 1] " *
                                "(each [a, b] with a < b, the first from 0, each from the end of the one before, the " *
                                "last to 1); got $sg"))
    end
    return nothing
end

_planar_diam(P::CurvedPanel{<:_BilinearMap}) = _corner_diam(P.lmap)
_planar_diam(P::CurvedPanel) = _curved_diam(P, 0.0, 1.0, 0.0, 1.0)

"""
    _CurvedNearSel

The near rule of one CurvedPanel under an admission, formed once per panel (its radius costs 32 map evaluations for
the planar diameter, or a pass of _mean_chords for the curved one) and then asked per target (`_isnear`): its nodes,
the radius R, and `planar` with lim = R² (the planar rule compares squared distances, as the planar lists did) or
lim = R (the curved rule compares distances, as _gcq_curved_nearest's dmin ≤ R).
"""
struct _CurvedNearSel
    points::Vector{NTuple{3, Float64}}
    R::Float64
    lim::Float64
    planar::Bool
end

# admission = :planar: η_gcq × the planar diameter (PlanarProductNearQuad's η × diameter); :tensor: _gcq_curved_radius
# (η_gcq × the larger mean chord, or the one across u with gcq_far = :direction), GCQNearQuad's on CurvedPanels
function _curved_near_sel(P::CurvedPanel, η_gcq::Real, gcq_far::Symbol, admission::Symbol)
    _check_gcq_far(gcq_far); _check_admission(admission)
    if admission === :planar
        R = η_gcq * _planar_diam(P)
        return _CurvedNearSel(P.points, R, R^2, true)
    end
    R = Float64(_gcq_curved_radius(P, η_gcq, gcq_far))
    return _CurvedNearSel(P.points, R, R, false)
end

# whether x (absolute coordinates, as the nodes) is near: within R of one of the panel's nodes
function _isnear(s::_CurvedNearSel, x)
    x1, x2, x3 = x
    s.planar && return any(y -> (x1 - y[1])^2 + (x2 - y[2])^2 + (x3 - y[3])^2 <= s.lim, s.points)
    return any(y -> sqrt((x1 - y[1])^2 + (x2 - y[2])^2 + (x3 - y[3])^2) <= s.lim, s.points)
end

"""
    gcq_near(P::CurvedPanel, x; η_gcq, gcq_far, admission) -> (near, near, near)

Whether the target `x` (absolute coordinates, as the nodes `P.points`) is near the panel `P`: within a radius of one of
its nodes, the radius chosen by the build's `admission` (ruling R-bb: the entry point's own rule, never the panel's map
type). `admission = :planar`, `PlanarProductNearQuad`'s: `η_gcq` × the panel's diameter (of its corners for a
polyhedron panel, of its callable map otherwise), compared in squares; `admission = :tensor`, `GCQNearQuad`'s on
CurvedPanels: `_gcq_curved_radius` (`η_gcq` × the larger mean chord, or with `gcq_far = :direction` the one across u).
The Gauss-Legendre × Gauss-Legendre panels and the GCQ panels alike, whoever computes their rows. The rule has no
direction: a near pair is near in both. One call forms the panel's radius; a build forms it once per panel
(`_curved_near_sel`). `gcq_far` other than `:max` and `:direction`, and `admission` other than `:tensor` and
`:planar`, are `ArgumentError`s.
"""
function gcq_near(P::CurvedPanel, x; η_gcq::Real, gcq_far::Symbol, admission::Symbol)
    near = _isnear(_curved_near_sel(P, η_gcq, gcq_far, admission), x)
    return (near, near, near)
end

# The farthest from a panel's centre that a target can be with a Gauss-Legendre direction's term ρ^{-2n} ≥ q (n points,
# side L along the direction, M across it): inside the Bernstein ellipse ρ⋆ = q^{-1/2n}, of semi-axes a = (ρ⋆ + 1/ρ⋆)/2
# along the direction and b = (ρ⋆ - 1/ρ⋆)/2 across it in units of L/2, the target is within a L/2 of the centre along
# the direction, and hypot(h, d_across) ≤ b L/2 with its offset across counted from the panel's side, M/2 from the
# centre, so |x - c|² ≤ (a L/2)² + (M/2 + b L/2)²
function _bernstein_reach(q::Real, n::Integer, L::Real, M::Real)
    ρ = q > 0 ? max(1.0, Float64(q)^(-1 / (2n))) : Inf
    a = (ρ + 1 / ρ) / 2; b = (ρ - 1 / ρ) / 2
    return hypot(a * L / 2, M / 2 + b * L / 2)
end

# The enclosure's allowance for rounding: gcq_near decides on rounded local coordinates (the target less the anchor,
# its projections, the power of ρ: relative errors of a few hundred eps at most), a KD tree on rounded absolute ones.
# `scale`: the size of the coordinates the decision rounds in besides the target's distance R, |c| for absolute ones
# and at least |anchor| + |o| for a TensorPanel's local ones (a panel far smaller than its offsets: the relative term
# 1e-6 R alone would not cover their rounding)
_enclosure_pad(R::Real, scale::Real) = R + 1e-6 * R + 64 * eps() * (scale + R)

"""
    near_enclosure(p::TensorPanel, quad_tol, η_gcq, gcq_far) -> (centre::NTuple{3,Float64}, radius::Float64)
    near_enclosure(P::CurvedPanel, quad_tol, η_gcq, gcq_far; admission) -> (centre, radius)

A ball in absolute coordinates that holds every target `gcq_near` can call near the panel `p` with these parameters:
the targets a KD tree finds within it are a superset of p's near targets.
`TensorPanel`: centred at the panel's centre, the larger of η_gcq × the GCQ length plus the half diagonal (a panel with
a GCQ direction) and, per Gauss-Legendre direction, the reach of its Bernstein ellipse at quad_tol / k (k the number of
GL directions: their terms sum to at least quad_tol, so one of them is at least quad_tol / k; `_bernstein_reach`).
`CurvedPanel`: centred at the mean of its nodes, their largest distance from it plus the near radius of the admission
(`quad_tol` not used). Both padded for rounding (`_enclosure_pad`).
"""
function near_enclosure(p::TensorPanel, quad_tol::Real, η_gcq::Real, gcq_far::Symbol)
    _check_gcq_far(gcq_far)
    c = NTuple{3, Float64}(p.anchor .+ p.o .+ (p.Lu / 2) .* p.eu .+ (p.Lv / 2) .* p.ev)
    gu = is_gcq(p.ru); gv = is_gcq(p.rv)
    R = gu || gv ? η_gcq * _gcq_length(p, gcq_far) + hypot(p.Lu, p.Lv) / 2 : 0.0
    k = !gu + !gv
    gu || (R = max(R, _bernstein_reach(quad_tol / k, length(p.ru.x), p.Lu, p.Lv)))
    gv || (R = max(R, _bernstein_reach(quad_tol / k, length(p.rv.x), p.Lv, p.Lu)))
    return c, Float64(_enclosure_pad(R, _norm3(c) + _norm3(p.anchor) + _norm3(p.o)))
end
near_enclosure(P::CurvedPanel, quad_tol::Real, η_gcq::Real, gcq_far::Symbol; admission::Symbol) =
    near_enclosure(_curved_near_sel(P, η_gcq, gcq_far, admission))

# the enclosure of a panel's near rule, its radius formed once (the builder's)
function near_enclosure(s::_CurvedNearSel)
    c = NTuple{3, Float64}(reduce(.+, s.points) ./ length(s.points))
    rad = maximum(_norm3(y .- c) for y in s.points)
    return c, Float64(_enclosure_pad(rad + s.R, _norm3(c)))
end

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
# The rows, computed against computed (ruling R-cc). With the same leaves, the representative's computed row and the
# row the recipient would compute are finite sums over the same terms t (a leaf and a point of each direction's map):
# the same leaf-map entries (the rules' and the boxes', the same bits), the same parameter points p_t (the leaf's lower
# bound plus the map's offset, exactly) and the same contraction (_fma_mul!'s fixed chains, in the order the leaf's
# shape picks). Let S_j = Σ_t c_t f(p_t) be the row in exact arithmetic on the computed maps, c_t = Gu[i, q] Gv[i', p]
# and f = K(x - y) J / (4π) (4π the Float64 constant), and T_j = Σ_t |c_t f(p_t)| the row's absolute term sum (the
# recipient's). Then:
# - |S_j(a) - S_j(r)| ≤ Σ_t |c_t| |f_a - f_r|(p_t) ≤ β T_j, as |f_a - f_r| ≤ β |f| pointwise for either side
#   (_gated_bound: the kernel, the Dᵀ numerator and the Jacobian, from the configurations' actual differences);
# - each computed row is within γ T_j of its S_j: its kernel values carry a relative error ≤ γK (_kernel_round: the
#   separation formed from the foot, r², the kernel's divisions, the Jacobian at a rounded point, the 1/(4π); a
#   pointwise bound from d, h, rmax, |a|, |b|, |c|, jmin and |n|), and a term passes through ≤ k roundings in the
#   contraction, each (1 + δ), |δ| ≤ u = eps / 2: ≤ n_u in the first product's fma chain, ≤ n_v in the second's and
#   ≤ n_L in the additions of the leaves into the row (n_u, n_v the most points a leaf takes in each direction,
#   _leaf_points; n_L the target's leaves, counted while its row is computed), so within γ_k = k u / (1 - k u),
#   k = n_u + n_v + n_L; γ = (1 + γK)(1 + γ_k) - 1 = γK + γ_k + γK γ_k.
# So |row_j(a) - row_j(r)| ≤ γ_a T_j(a) + β T_j(a) + γ_r T_j(r) + 2F ≤ (β + γ (2 + β)) T_j(a) + 2F (T_j(r) ≤ (1 + β)
# T_j(a); γ the larger of the two; F a row's subnormal floor, below), and a pair shares only where
# β + γ (2 + β) ≤ REUSE_TOL - REUSE_FLOOR and 2F ≤ REUSE_FLOOR T_j: a rigorous bound relative to T_j, in which no
# quadrature error appears (both rows have the same one).
# T_j ≥ |S_j| holds for the exact sum over the computed maps; a stored row's bound includes its rounding and floor,
# |row_j| ≤ (1 + γ) T_j + F (above; _rep_scale's lower bound of T_j uses it). T_j ≈ A_j = ∫ |K φ_j| up to the maps'
# signed entries: T_j / A_j measured 0.98 … 2.2 on the stellated dodecahedron and the octahedron, up to 5.1 above a
# GCQ × GL(8) rectangle (product_near_reuse.jl). The plan knows β and γK; n_L comes with the representative's row, so
# the plan stores the most leaves each share allows (`lmax`) and _near_pair_rows! checks it with the gap.
# The bound's own arithmetic (Codex phase 2 verify4, C): increments are formed directly, never as differences near 1
# (γ - 1 = δ (3 + 3δ + δ²), (1 + a)(1 + b) - 1 = a + b + a b: _inc); β, γK and the walk's need are each a formula of
# positive terms under +, ×, / and subtractions d - e with d ≥ 2e (which amplify a relative error by ≤ 3), of fewer
# than 150 roundings, so the computed value is within (1 - u)^-500 ≤ _ENC = 1 + 512 u of the formula's exact value on
# the same inputs, which are themselves bounds; the acceptance (_gated_accept) rounds every operation up (nextfloat)
# against prevfloat(REUSE_TOL - REUSE_FLOOR), and the leaf allowance is the largest count that test accepts
# (_leaf_allowance), so an accepted share satisfies the bound in exact arithmetic (a BigFloat test checks the largest
# accepted count and its successor).
# The range guard (_gated_inputs, `inrange`): the bound is the standard model's, so a pair is gated only where its feet
# lie in [0, 1]² (|du|, |dv| ≤ 1 above), diam, |a|, |b|, |c| (or 0), d, rmax, jmin, (|a| + |c|)(|b| + |c|) and, for Dᵀ,
# h and |n| lie in [2^-300, 2^300], and the kernel value's extremes and Dᵀ's s N in [2^-900, 2^900]: then no operation
# of the kernel or the Jacobian overflows (r² sqrt(r²) ≤ rmax³ ≤ 2^900), and an underflow (of a product of tiny
# components) errs by ≤ 2^-1075 absolute, which _kernel_round carries.
# The contraction's range (Codex phase 2 verify4, A): the kernel's range does not bound the products' partial sums,
# which the leaf maps scale (a rule's maps may hold any finite entries: 4e267 times a square of side 2^140 overflowed
# the first product of one target and not of its neighbour's). The representative's row records its maps as it is
# computed (_LeafRecord: the largest absolute row sum rs of a leaf map, the sum over its leaves of rs_u rs_v), and as
# the recipient's leaves and maps are the same, every partial sum of either row, through both fma products and the
# leaves' sum, is ≤ S K with S = max(max rs, Σ rs_u rs_v) (_rep_scale) and K the larger of the two pairs' kernel
# bounds (kmax: (|a| + |c|)(|b| + |c|) / (4π) over d, times |n| rmax / d³ for Dᵀ; the computed kernel within 1 + γK of
# it): a share stands only where S K ≤ REUSE_SCALE = 2^900, far below floatmax.
# The subnormal floor (Codex phase 2 verify4, B): an operation whose result is subnormal errs by ≤ 2^-1075 absolute
# (else relatively, in γ): a first product's in its fma chain, propagated through the second (weighted by the other
# map's row sums), the second's and the leaves' sum (a sum of two floats that is subnormal is exact), at most
# F ≤ 1.03 · 2^-1074 Σ_leaves (m_u rs_v + m_v rs_u + m_u + m_v + 1) per row entry, for either row. Its relative size
# needs a lower bound of T_j, which no rule-wide statistic gives (a basis value near a node, a halved leaf, a segment
# of any width: a subnormal first segment made shared and own rows differ by 4e-3 T_j); the representative's computed
# row does: T_j(r) ≥ (|row_j(r)| - F) / (1 + γ) and T_j(a) ≥ T_j(r) / (1 + β), so with rmin = min_j |row_j(r)|,
# 2F ≤ REUSE_FLOOR T_j(a) once rmin ≥ F (1 + 2.0001 / REUSE_FLOOR) (_rep_scale; S = Inf otherwise, which declines).
# For the rules and meshes here F is ~1e-300 and rmin ≥ 1e-20: no share is declined by it.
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

const REUSE_TOL = 1e-12          # the gated tier's bound on max_j |Δrow_j| / T_j: a pair shares only below it
const REUSE_FLOOR = REUSE_TOL / 2^20   # the part of REUSE_TOL kept for the two rows' subnormal floors
const REUSE_RANGE = 300          # the range guard's window [2^-300, 2^300] of the bound's inputs (2^±900 for products)
const REUSE_SCALE = 2.0^900      # the largest partial sum the contraction of a shared pair's rows may form
const _REUSE_BUDGET = prevfloat(REUSE_TOL - REUSE_FLOOR)   # (below the exact difference)
const _ENC = 1 + 256 * eps()     # encloses a bound formed by ≤ 500 roundings of positive terms (see the header)

# the standard bound of n roundings: γ_n = n u / (1 - n u), u = eps / 2
_γ(n::Integer) = (u = eps() / 2; n * u / (1 - n * u))
# an upper bound of the exact result of one rounded operation on non-negative upper bounds (round to nearest is within
# half an ulp: the next float is above); and the increment (1 + a)(1 + b) - 1 formed directly, never as a difference
_up(x::Float64) = nextfloat(x)
_inc(a, b) = a + b + a * b

"""
    _gated_accept(β, γK, k) -> Bool

Whether a contraction of k roundings per term keeps the gated bound β + γ (2 + β) within REUSE_TOL - REUSE_FLOOR,
γ = γK + γ_k + γK γ_k and γ_k = k u / (1 - k u) (u = eps / 2): every operation rounded up (_up) on the upper bounds β
and γK, k u and 1 - k u exact (k < 2^52), so a true answer is true of the exact values. Monotone in k.
"""
function _gated_accept(β::Float64, γK::Float64, k::Int)
    u = eps() / 2
    0 <= k && k * u < 0.5 || return false
    γk = _up(k * u / (1 - k * u))
    γ = _up(_up(γK + γk) + _up(γK * γk))
    return _up(β + _up(γ * _up(2 + β))) <= _REUSE_BUDGET
end

"""
    _leaf_allowance(β, γK, n) -> Int

The most leaves L a target may get, k = n + L roundings per term (n the most points of a leaf in both directions),
for which _gated_accept(β, γK, n + L) holds; -1 for none. An estimate from the exact inverse, then the largest L that
the rounded-up test accepts (it is monotone), checked against its successor.
"""
function _leaf_allowance(β::Float64, γK::Float64, n::Int)
    _gated_accept(β, γK, n) || return -1
    u = eps() / 2
    g = ((_REUSE_BUDGET - β) / (2 + β) - γK) / (1 + γK)                 # γ_k ≤ g, near enough
    L = g > 0 ? clamp(floor(Int, min(g / (u * (1 + g)), 2.0^50)) - n, 0, 2^50) : 0
    if _gated_accept(β, γK, n + L)              # lo accepted, hi not: up from the estimate by doubling steps
        lo, step = L, 1
        while _gated_accept(β, γK, n + lo + step)
            lo += step; step *= 2
        end
        hi = lo + step
    else                                        # down from it
        lo, hi = 0, L
    end
    while hi - lo > 1
        m = (lo + hi) ÷ 2
        _gated_accept(β, γK, n + m) ? (lo = m) : (hi = m)
    end
    return lo
end

# the most points a leaf of rule r takes in its direction (near_leaf.jl's maps, from the rule's tables: the leaf
# order's Gauss points, twice that for the weighted edge segment's halves, a segment's own nz nodes, or the moment
# builder's TENSOR_NEAR_Q)
_leaf_points(r::TensorRule1D) =
    max(2 * length(_tensor_near_tables(r).pgl[1]), length(r.z0), TENSOR_NEAR_Q)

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
|n·(x - y)| over the panel (Inf for the single layer, 0 where it may vanish) and |n|; the parts of the walk's
rounding of its gaps (_walk_round), `rw0` = 8 eps fu² (|a| + |b| + 2 |c|), fu = (1 + |ur|)(1 + |vr|), and
`rw1` = 8 eps rmax; `inrange`, the range guard (see the header), `γK`, the relative rounding of the pair's computed
kernel values (_kernel_round; Inf where it cannot be bounded), and `kmax`, an upper bound of the kernel values
|K| J / (4π) on the panel ((|a| + |c|)(|b| + |c|) / (4π) over d, or times |n| rmax / d³ for Dᵀ; Inf out of range).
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
    inrange::Bool
    γK::Float64
    kmax::Float64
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
    inrange = _gated_range(gp, ur, vr, dlb, rmax, hmin, nn, dt)
    smax = (gp.na + gp.nc) * (gp.nb + gp.nc) / (4π)
    return _GatedInputs(gp, x, _in_frame(gp, n), dist, rx, dlb, rmax, hmin, nn, dt,
                        8 * eps() * fu^2 * (gp.na + gp.nb + 2 * gp.nc), 8 * eps() * rmax, inrange,
                        inrange ? _kernel_round(gp, dlb, rmax, hmin, nn, dt) : Inf,
                        inrange ? (dt ? smax * nn * rmax / dlb^3 : smax / dlb) : Inf)
end

# The range guard (see the header): the feet in [0, 1]², the bound's inputs in [2^-REUSE_RANGE, 2^REUSE_RANGE] and the
# kernel value's extremes (s / r, s N / r³ with s = J / (4π)) and Dᵀ's s N in [2^-3 REUSE_RANGE, 2^3 REUSE_RANGE]
function _gated_range(gp::_GatedPanel, ur, vr, d, rmax, h, nn, dt::Bool)
    lo, hi = ldexp(1.0, -REUSE_RANGE), ldexp(1.0, REUSE_RANGE)
    lo3, hi3 = ldexp(1.0, -3REUSE_RANGE), ldexp(1.0, 3REUSE_RANGE)
    w(x) = lo <= x <= hi
    jmax = (gp.na + gp.nc) * (gp.nb + gp.nc)
    (0 <= ur <= 1 && 0 <= vr <= 1 && w(gp.diam) && w(gp.na) && w(gp.nb) && (gp.nc == 0 || w(gp.nc)) && w(d) &&
     w(rmax) && w(gp.jmin) && w(jmax)) || return false
    smin, smax = gp.jmin / (4π), jmax / (4π)
    dt || return lo3 <= smin / rmax && smax / d <= hi3
    return w(h) && w(nn) && lo3 <= smin * h && smax * nn * rmax <= hi3 && lo3 <= smin * h / rmax^3 &&
           smax * nn * rmax / d^3 <= hi3
end

# The relative rounding γK of a computed kernel value f̂ = K̂ Ĵ / (4π) at a leaf point of the pair's rows (near_leaf.jl's
# _near_kpoint and _jac), against f at the exact point p (the leaf's lower bound plus the map's offset) of the exact
# configuration; u = eps / 2, absolute boxes (the certificate), the feet in [0, 1]², so |du|, |dv| ≤ 1 and
# |X| ≤ 1 (X = ur dv + vr du + du dv), and the guard's range (no overflow; an underflow absolute, ≤ 2^-1075 each):
# - the separation x - y(p): du = fl(fl(ua - ur) + pu) is ≤ 2u off the exact difference (likewise dv), which moves the
#   point by ≤ 2u (|a| + |c|) + 2u (|b| + |c|); the step's products and sums (du a, dv b and their sum; X's five
#   operations, ≤ 8u; X c; the sum; w - step) err by ≤ u (3 (|a| + |b|) + 10 |c|) + u |d| in 2-norm: in all
#   ε = u (5 (|a| + |b|) + 14 |c| + rmax) (1 + 5u) + 2^-1000;
# - r² = (d1² + d2²) + d3² within γ3 of |d̂|², and |d̂| within ε of r ≥ d: the single layer's s / sqrt(r²) within
#   (d / (d - ε)) (1 + γ6) - 1 of s / r; Dᵀ's numerator within γ3 |n| |d̂| + |n| ε of n·d (|n·d| ≥ h), and
#   (s N) / (r² sqrt(r²)) within (1 + εN) (d / (d - ε))³ (1 + γ10) - 1, εN = |n| (γ3 (rmax + ε) + ε) / h;
# - J = |y_u × y_v| at fl(ua + pu) (≤ u off): y_u = a + v c within u (|a| + 3 |c|), y_v within u (|b| + 3 |c|), the
#   cross product's arithmetic within √2 γ2 |y_u| |y_v|, hypot's within 5u: relative ≤ (6u (|a| + 3 |c|)(|b| + 3 |c|) +
#   2^-1000) / jmin + 5u; s = J / (4π) one rounding more.
function _kernel_round(gp::_GatedPanel, d, rmax, h, nn, dt::Bool)
    u = eps() / 2; na, nb, nc = gp.na, gp.nb, gp.nc
    ε = u * (5 * (na + nb) + 14 * nc + rmax) * (1 + 5u) + ldexp(1.0, -1000)
    ε < d / 2 || return Inf
    γJ = _inc((6u * (na + 3nc) * (nb + 3nc) + ldexp(1.0, -1000)) / gp.jmin + 5u, u)
    δ = ε / (d - ε)                                     # d / (d - ε) - 1, and its cube's increment δ (3 + 3δ + δ²)
    γk = dt ? _inc(_inc(nn * (_γ(3) * (rmax + ε) + ε) / h, δ * (3 + δ * (3 + δ))), _γ(10)) : _inc(δ, _γ(6))
    return _inc(γk, γJ)
end

# The rounding of a gap in one walk of pair a's target (_admit_gap, _split_gap; the walk's step from the foot
# (ur, vr) ∈ [0, 1]², |du| ≤ 1 + |ur| and |dv| ≤ 1 + |vr|): the step's products and sums ≤ 3 u per term and its
# coefficient's (ur dv + vr du + du dv) ≤ 3 u · 3 fu, the parameter difference's u, w - step's and the norm's ≤ 3.5 u d
# (d ≤ rmax), the circumradius's and the sides' alike, times fac: ≤ u fu² (4 (|a| + |b|) + 20 |c|) + 3.5 u rmax +
# fac u (3 (|a| + |b| + 2 |c|) + 3.5 diam), u = eps / 2, within rw = (1 + fac) rw0 + rw1 + 8 eps fac diam
_walk_round(a::_GatedInputs, fac::Float64) = (1 + fac) * a.rw0 + a.rw1 + 8 * eps() * fac * a.gp.diam

# whether a pair at the gate: within the range guard, its target at least REUSE_GATE diam from its panel (a lower bound
# of the distance)
_gated(a::_GatedInputs) = a.inrange && a.dlb >= REUSE_GATE * a.gp.diam

# whether the tuples a and b agree within tol in every component
_within(a::NTuple{N, Float64}, b::NTuple{N, Float64}, tol::Float64) where N =
    (ok = true; for i in 1:N; ok &= abs(a[i] - b[i]) <= tol; end; ok)

# |a - b| of 3-tuples, and of the tuples' three components from i
_dist3(a, b) = _norm3(a .- b)
_dist3(a::NTuple{9, Float64}, b::NTuple{9, Float64}, i::Int) =
    hypot(a[i] - b[i], a[i + 1] - b[i + 1], a[i + 2] - b[i + 2])

"""
    _gated_bound(a, r) -> (β, e)

A pointwise bound β of |f_a - f_r| / |f| (f = K J, either side's) between two gated pairs' exact configurations at
any point of the panel's parameters, Inf where none can be established, and the configurations' distance e. In exactly
orthonormal frames F*_a, F*_r the two configurations
differ by Δx in the target, Δa, Δb, Δc in the panel's coefficients and ν in the normal: their computed frame
coordinates' 2-norm differences plus each side's rounding (rx; ρs |v|). Then x - y(u, v) moves by at most
e = Δx + Δa + Δb + Δc on [0, 1]², its length r ≥ d (the lower of dlb, e < d / 2) changes by e, and the kernel by
- single layer: |Δ(1/r)| ≤ e / (r r') ≤ e / (d - e) · 1/r (r' ≥ r - e), so εK = e / (d - e);
- Dᵀ, N / r³ with N = n·(x - y): |ΔN| ≤ ν (r + e) + |n| e = eN (r ≤ rmax), and with |N| ≥ h (hmin) on the panel,
  γ = (d / (d - e))³ ≥ (r / r')³: |ΔK| ≤ |K| (γ eN / h + γ - 1) = εK |K| (γ - 1 = δ (3 + 3δ + δ²), δ = e / (d - e),
  formed directly, not as a difference near 1). The numerator is what the distance alone does
  not bound: at h ≪ d (a target 1e-12 above a square's plane, 0.03 beside it) eN / h is ~1e-3 where e / d is ~1e-13;
  where n·(x - y) can vanish on the panel (h = 0) no bound holds, as no relative one does for the rows of densities
  crowded where it does;
- Jacobian, J = |y_u × y_v| with y_u × y_v = a × b + u a × c + v c × b: |ΔJ| ≤ Σ |Δ(p × q)| ≤ Σ (Δp |q| + |p| Δq +
  Δp Δq) over the three products, εJ = that / jmin.
So |Δ(K J)| ≤ (εK + εJ + εK εJ) |K| J = β |K| J pointwise (each bound holds relative to either side), and two sums
over the same points with the same coefficients differ by ≤ β times their absolute term sum (see the header).
"""
function _gated_bound(a::_GatedInputs, r::_GatedInputs)
    pa, pr = a.gp, r.gp
    Δx = _dist3(a.x, r.x) + a.rx + r.rx
    ΔA = _dist3(pa.shape, pr.shape, 1) + pa.ρs * pa.na + pr.ρs * pr.na
    ΔB = _dist3(pa.shape, pr.shape, 4) + pa.ρs * pa.nb + pr.ρs * pr.nb
    ΔC = _dist3(pa.shape, pr.shape, 7) + pa.ρs * pa.nc + pr.ρs * pr.nc
    e = Δx + ΔA + ΔB + ΔC
    d = min(a.dlb, r.dlb)
    d > 0 && e < d / 2 || return (β = Inf, e = e)
    na, nb, nc = max(pa.na, pr.na), max(pa.nb, pr.nb), max(pa.nc, pr.nc)
    εJ = (ΔA * (nb + nc) + ΔB * (na + nc) + ΔC * (na + nb) + ΔA * ΔB + ΔA * ΔC + ΔC * ΔB) / min(pa.jmin, pr.jmin)
    if a.dt || r.dt
        h = min(a.hmin, r.hmin)
        h > 0 || return (β = Inf, e = e)
        ν = _dist3(a.nrm, r.nrm) + pa.ρs * a.nn + pr.ρs * r.nn
        δ = e / (d - e); γ1 = δ * (3 + δ * (3 + δ))                  # γ - 1
        eN = ν * (max(a.rmax, r.rmax) + e) + max(a.nn, r.nn) * e
        εK = (1 + γ1) * eN / h + γ1
    else
        εK = e / (d - e)
    end
    return (β = εK + εJ * (1 + εK), e = e)
end

# The gated tier's test of a pair (inputs a) against a representative (r), at fac = 1 + 2 η_leaf and n the most points
# a leaf takes in both directions (_leaf_points): the targets, normals and shapes within δ (normals δ / diam; the targets
# first, which tell most pairs apart), the diameters within 4 eps, the rules the same objects, both at the gate (and in
# the guard's range), and room for at least one leaf (_leaf_allowance on β and the larger γK, each enclosed by _ENC).
# Returns (need, lmax, kmax): the gap the representative's walk must exceed, (2 + fac) e + rw_a + rw_r (_walk_round),
# the most leaves its target may get, and the larger kernel bound of the two (the range of the contraction), each
# rounded up; (-1, -1, -1) for no match.
function _gated_match(a::_GatedInputs, r::_GatedInputs, fac::Float64, n::Int)
    pa, pr = a.gp, r.gp
    δ = REUSE_DELTA * pr.diam
    (_within(a.x, r.x, δ) && _within(a.nrm, r.nrm, REUSE_DELTA) && _within(pa.shape, pr.shape, δ) &&
     abs(pa.diam - pr.diam) <= 4 * eps() * max(pa.diam, pr.diam) && pa.ru === pr.ru && pa.rv === pr.rv &&
     a.dt == r.dt && _gated(a) && _gated(r)) || return -1.0, -1.0, -1.0
    b = _gated_bound(a, r)
    β = _up(b.β * _ENC); γK = _up(max(a.γK, r.γK) * _ENC)
    isfinite(β) && isfinite(γK) || return -1.0, -1.0, -1.0
    L = _leaf_allowance(β, γK, n)
    L >= 1 || return -1.0, -1.0, -1.0
    need = _up(((2 + fac) * b.e + _walk_round(a, fac) + _walk_round(r, fac)) * _ENC)
    return need, Float64(L), _up(max(a.kmax, r.kmax) * _ENC)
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
its own geometry). A gated share is provisional until _near_pair_rows! has checked it against what its representative's
row records: `need[k][t]` the gap the representative's walk must exceed, `lmax[k][t]` the most leaves its target may
get and `kmax[k][t]` the pair's kernel bound (_gated_match); `gap[k']`, `nleaf[k']` and `scale[k']` what panel k''s
rows recorded: the walk's gap, the leaves, and the contraction's scale (_rep_scale; Inf where the row's subnormal
floor is not certified), empty but for the panels of representatives (NaN, 0 and NaN for a pair not computed).
Counters: `keys` computed, `eligible` pairs (all given), rows
`computed`, rows shared by the `exact` and the `gated` tier, and gated shares that failed the check, computed after all
(`uncertified`; _near_pair_rows! moves them from `gated` to `computed`).
"""
mutable struct _ReusePlan
    geom::Vector{Union{Nothing, _AffineGeom}}
    perm::Vector{Vector{UInt8}}
    src::Vector{Vector{NTuple{2, Int}}}
    tier::Vector{Vector{UInt8}}
    need::Vector{Vector{Float64}}
    lmax::Vector{Vector{Float64}}
    kmax::Vector{Vector{Float64}}
    gap::Vector{Vector{Float64}}
    nleaf::Vector{Vector{Int}}
    scale::Vector{Vector{Float64}}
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
pair each, of the kernel :dt (normals in T.nrm; owned targets, self rows, on curved panels only) or :sl (owned targets
for self rows). A curved panel's pairs are always computed (no key). Every affine panel gets its canonical frame. With
`reuse`, the pairs are grouped by class (the rules, and the canonical diameter to 2^-30) and, within a class, by their
target's distance from the panel's centre and height above its plane (_group_cells), so that a class spreads over the
threads; each group in its panels' order and their pairs' order: a pair takes the first representative of its exact
key whose inputs are equal (_same_inputs), else, at the gate and not owned, the first of its gated key that passes
_gated_match, else it is computed and becomes a representative of both. A gated share is provisional: it stands when
the representative's walk certifies the leaves and its leaf count fits the rounding bound (_near_pair_rows!). The
gated tier needs the build's `η_leaf` (its admission); `max_depth` is the walk's (a target admitted at the cap gets no
certificate). A pair with a caller's exclusion (T.excl) is computed. The plan is the same on any number of threads.
Without `reuse`, no key: every pair is computed.
"""
function _reuse_plan(ps::AbstractVector, gs::AbstractVector, Ts::AbstractVector{<:_NearTargets}, kernel::Symbol;
                     reuse::Bool = true, η_leaf::Real = 1.0, max_depth::Int = 120, compact_unshared::Bool = false)
    kernel in (:dt, :sl, :dl) || throw(ArgumentError("_reuse_plan: kernel must be :dt, :sl or :dl, got :$kernel"))
    # The existing reuse bounds cover the target-normal and single-layer kernels.
    kernel === :dl && (reuse = false)
    np = length(ps)
    length(gs) == np && length(Ts) == np ||
        throw(DimensionMismatch("_reuse_plan: $np panels, $(length(gs)) geometries, $(length(Ts)) target sets"))
    for (k, T) in enumerate(Ts)
        if kernel === :dl
            gs[k] isa _AffineGeom && T.nrm !== nothing && all(==((0, 0)), T.cell) ||
                throw(ArgumentError("_reuse_plan: :dl needs affine panels, source normals and no self rows"))
        end
        kernel == :dt && T.nrm === nothing && throw(ArgumentError("_reuse_plan: Dᵀ rows need the targets' normals"))
        kernel == :dt && gs[k] isa _AffineGeom && any(!=((0, 0)), T.cell) &&
            throw(ArgumentError("_reuse_plan: panel $k has owned targets in a Dᵀ build (an own node lies in its " *
                                "panel's plane, where the row is zero: no self row)"))
    end
    geom = Vector{Union{Nothing, _AffineGeom}}(nothing, np); perm = Vector{Vector{UInt8}}(undef, np)
    none() = [Float64[] for _ in 1:np]
    n = sum(T -> length(T.ur), Ts; init = 0)
    # An all-curved build consumes every target and never looks up a
    # representative. It only needs the plan's counts and walk buffers.
    if compact_unshared && all(g -> g isa _CurvedGeom, gs)
        fill!(perm, UInt8[])
        return _ReusePlan(geom, perm, Vector{NTuple{2, Int}}[], Vector{UInt8}[],
                          none(), none(), none(), none(), [Int[] for _ in 1:np], none(),
                          0, n, n, 0, 0, 0)
    end
    gps = Vector{Union{Nothing, _GatedPanel}}(nothing, np); cells = Vector{Vector{UInt8}}(undef, np)
    fac = 1 + 2 * Float64(η_leaf)
    src = [fill((0, 0), length(T.ur)) for T in Ts]; tier = [zeros(UInt8, length(T.ur)) for T in Ts]
    _tforeach(np) do k
        g = gs[k]; T = Ts[k]
        if g isa _AffineGeom
            gc, sp = _canon_frame(g)
            geom[k] = gc
            perm[k] = _canon_perms(sp, T)
            if reuse
                gps[k] = _gated_panel(ps[k], g)
                cells[k] = _group_cells(gc, T, perm[k])
            end
        else
            perm[k] = UInt8[]
        end
    end
    reuse || return _ReusePlan(geom, perm, src, tier, none(), none(), none(), none(), [Int[] for _ in 1:np], none(), 0,
                               n, n, 0, 0, 0)
    pairs() = [gps[k] === nothing ? Float64[] : fill(NaN, length(Ts[k].ur)) for k in 1:np]
    need = pairs(); lmax = pairs(); kmax = pairs()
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
            r = _plan_panel!(tb, src[k], tier[k], need[k], lmax[k], kmax[k], k, P.ru, P.rv, gs[k]::_AffineGeom,
                             geom[k]::_AffineGeom, gps[k], Ts[k], perm[k], tix, fac)
            counts[c, 1] += r[1]; counts[c, 2] += r[2]; counts[c, 3] += r[3]
        end
    end
    ne, ng = sum(counts[:, 2]), sum(counts[:, 3])
    return _ReusePlan(geom, perm, src, tier, need, lmax, kmax, none(), [Int[] for _ in 1:np], none(), sum(counts[:, 1]),
                      n, n - ne - ng, ne, ng, 0)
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
                   fac::Float64, n::Int)
    ids = get(tab, key, nothing)
    ids === nothing && return 0, -1.0, -1.0, -1.0
    for i in ids
        nd, lm, km = _gated_match(gi, reps[i], fac, n)
        nd >= 0 && return i, nd, lm, km
    end
    return 0, -1.0, -1.0, -1.0
end

# The pairs tix of panel k, in order, against the group's representatives tb (behind this function barrier the panel's
# and the targets' types are concrete): a pair takes the first representative of its exact key with equal inputs, else
# (at the gate, not owned) the first of its gated key that passes _gated_match (its need, most leaves and kernel bound
# into `need`, `lmax`, `kmax`), else it is computed and becomes a representative of both tiers. Returns (keys, exact
# shares, gated shares).
function _plan_panel!(tb::_RepTables, src::Vector{NTuple{2, Int}}, tier::Vector{UInt8}, need::Vector{Float64},
                      lmax::Vector{Float64}, kmax::Vector{Float64}, k::Int, ru::TensorRule1D, rv::TensorRule1D,
                      g::_AffineGeom, gc::_AffineGeom, gp::Union{Nothing, _GatedPanel}, T::_NearTargets,
                      perm::Vector{UInt8}, tix::Vector{Int}, fac::Float64)
    nkeys = 0; ne = 0; ng = 0
    n = _leaf_points(ru) + _leaf_points(rv)
    e = exponent(gc.diam); ue = ldexp(1.0, e - 50); ug = ldexp(1.0, e - 30)
    he = hash((gc.a, gc.b, gc.c))                                         # the panel's canonical shape
    hg = gp === nothing ? UInt(0) : _row_key(UInt(0), gp.shape, ug)       # and in its own frame, rounded
    for t in tix
        isnan(_target_exclusion(T, t)[1]) || continue              # (a caller's exclusion is no input of the key: computed)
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
                r, nd, lm, km = _find_rep(tb.gated, gkey, tb.rg, gi, fac, n)
                if r != 0
                    src[t] = tb.wg[r]; tier[t] = 0x02; need[t] = nd; lmax[t] = lm; kmax[t] = km; ng += 1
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
    _near_pair_rows!(sink!, ps, gs, Ts, plan, kernel; η_leaf = 1, max_depth = 120, batch = NEAR_BATCH)

The rows of the computed pairs of `plan` (_reuse_plan of the same ps, gs, Ts and kernel), batch by batch, each handed
to `sink!(k, ix, R)` as it is produced: panel k, the batch's targets ix (indices into Ts[k], in their order) and R
(nb_u × length(ix) × nb_v for the walk, or nb_u * nb_v × length(ix) for the cached quadrature),
a buffer of the calling task that sink! must read before it returns (no row is kept here).
Snapped coordinates and ownership are decided before the reuse plan and are
independent of the target batch. When reuse is enabled, changing the target set or order may change a row's representative
within the certified reuse bound. The batches of a panel: its owned targets (its own nodes: the single layer's, and on a
curved panel Dᵀ's) in their order, SELF_BATCH at a time by _self_rows!, then the others `batch` (≤ NEAR_BATCH) at a
time by _near_rows!; an affine panel's in the frame plan.geom[k] (_canon_targets), a curved panel's in its own
geometry gs[k]. The batches go over the threads, the owned ones (the Duffy rules) first, one workspace and row buffer
per task; sink! is called from the threads, never twice for one pair. The rows do not depend on the number of threads:
a batch is the same targets in the same order on any.

The gated shares' checks (see the header): the panels that hold representatives record their targets' gaps (the walk,
plan.gap), leaf counts (plan.nleaf) and contraction scales (plan.scale, _rep_scale) while their rows are computed; then
every gated share stands iff its representative's gap exceeds its need (plan.need: the same leaves), its leaf count is
at most plan.lmax (the rounding bound) and its scale times the pair's kernel bound is at most REUSE_SCALE (no overflow
in either row's contraction; Inf where the floor is not certified), and those that fail are computed in a second round
of batches, their plan entries turned to computed
rows (plan.src, plan.tier and the counters; `uncertified` counts them). The caller copies the shared rows after this
returns, from plan.src as it then stands. A plan's rows computed once more find every share standing.
"""
function _near_pair_rows!(sink!::F, ps::AbstractVector, gs::AbstractVector, Ts::AbstractVector{<:_NearTargets},
                          plan::_ReusePlan, kernel::Symbol; η_leaf::Real = 1.0, max_depth::Int = 120,
                          batch::Int = NEAR_BATCH, gl_near::Bool = false, batch_state = nothing,
                          exact_inputs = nothing) where F
    kernel in (:dt, :sl, :dl) || throw(ArgumentError("_near_pair_rows!: kernel must be :dt, :sl or :dl, got :$kernel"))
    planning_ns = batch_state === nothing ? nothing : get(batch_state, :planning_ns, nothing)
    planning_start = planning_ns === nothing ? zero(UInt64) : time_ns()
    if plan.exact == 0 && plan.gated == 0
        selected = [eachindex(T.cell) for T in Ts]
        planning_ns === nothing || (planning_ns[] += time_ns() - planning_start)
        return _pair_batches!(sink!, ps, gs, Ts, plan, selected, kernel, false;
                              η_leaf, max_depth, batch, gl_near, batch_state, exact_inputs)
    end
    for k in eachindex(ps), t in eachindex(plan.tier[k])          # the panels of gated representatives record
        plan.tier[k][t] == 0x02 || continue
        k2 = plan.src[k][t][1]
        nt2 = length(Ts[k2].ur)
        isempty(plan.gap[k2]) && (plan.gap[k2] = fill(NaN, nt2); plan.nleaf[k2] = zeros(Int, nt2);
                                  plan.scale[k2] = fill(NaN, nt2))
    end
    selected = [findall(==((0, 0)), s) for s in plan.src]
    planning_ns === nothing || (planning_ns[] += time_ns() - planning_start)
    gl_rows = _pair_batches!(sink!, ps, gs, Ts, plan, selected, kernel, true;
                             η_leaf, max_depth, batch, gl_near, batch_state, exact_inputs)
    plan.gated == 0 && return gl_rows
    redo = [Int[] for _ in ps]
    for k in eachindex(ps), t in eachindex(plan.tier[k])
        plan.tier[k][t] == 0x02 || continue
        k2, t2 = plan.src[k][t]
        plan.gap[k2][t2] > plan.need[k][t] && plan.nleaf[k2][t2] <= plan.lmax[k][t] &&
            _up(plan.scale[k2][t2] * plan.kmax[k][t]) <= REUSE_SCALE && continue            # (NaN, ±Inf: none)
        plan.src[k][t] = (0, 0); plan.tier[k][t] = 0x00; push!(redo[k], t)
    end
    nr = sum(length, redo)
    if nr > 0
        gl_rows += _pair_batches!(sink!, ps, gs, Ts, plan, redo, kernel, false;
                                  η_leaf, max_depth, batch, gl_near, batch_state, exact_inputs)
        plan.computed += nr; plan.gated -= nr; plan.uncertified += nr
    end
    return gl_rows
end

# The batches of the pairs sel[k] of every panel k (sorted), on the threads (see _near_pair_rows!); with `record`, the
# rows of a panel with a record (plan.gap[k] not empty) record their gaps, leaf counts and scales into plan.gap[k],
# plan.nleaf[k], plan.scale[k]
function _pair_batches!(sink!::F, ps::AbstractVector, gs::AbstractVector, Ts::AbstractVector{<:_NearTargets},
                        plan::_ReusePlan, sel::AbstractVector{<:AbstractVector{Int}}, kernel::Symbol, record::Bool; η_leaf,
                        max_depth, batch::Int = NEAR_BATCH, gl_near::Bool = false, batch_state = nothing,
                        exact_inputs = nothing) where F
    planning_ns = batch_state === nothing ? nothing : get(batch_state, :planning_ns, nothing)
    planning_start = planning_ns === nothing ? zero(UInt64) : time_ns()
    items = _CurvedBatchItem[]                                 # panel, target indices, own, route, predicted work
    key = kernel === :dt ? Val(:dt) : Val(:sl)
    plans = Vector{Union{Nothing, _CurvedBatchSourcePlan}}(nothing, length(ps))
    if batch_state !== nothing
        planning_order = sortperm(eachindex(ps); by = k -> (batch_state.kinds[k] === :gcq, length(sel[k])), rev = true)
        _tforeach_checked(planning_order, _CurvedBatchWorkspace) do k, work
            kind = batch_state.kinds[k]
            if (kind === :gl || kind === :gcq) && !isempty(sel[k])
                plans[k] = _curved_batch_source_plan(gs[k], Ts[k], sel[k], k, kind, key, batch_state, exact_inputs; work)
            end
        end
    end
    for k in eachindex(ps)
        source = plans[k]
        if source !== nothing
            append!(items, source.items)
            continue
        end
        # Reuse representatives are affine. Preserve their recorded walk
        # even if a future reuse plan admits a curved representative.
        if gl_near && kernel !== :dl && _supports_curved_stencils(gs[k]) && isempty(plan.gap[k])
            own, rest = _curved_gl_stream_targets(ps[k], Ts[k], sel[k])
            isempty(own) || push!(items, (k, own, true, :strip, 4096length(own)))
            for ids in Iterators.partition(rest, _CURVED_BATCH_STREAM_ROWS)
                push!(items, (k, collect(ids), false, :strip, 4096length(ids)))
            end
            continue
        end
        cell = Ts[k].cell
        own = [t for t in sel[k] if cell[t] != (0, 0)]
        rest = [t for t in sel[k] if cell[t] == (0, 0)]
        exact_kind = exact_inputs === nothing ? :walk : _curved_exact_kind(ps[k])
        if exact_kind !== :walk
            # Exact row entries adapt one target at a time. Keep chunks
            # small enough that a source with many close rows can use the pool.
            width = min(batch, 8)
            foreach(c -> push!(items, (k, collect(c), true, exact_kind, 4096length(c))), Iterators.partition(own, width))
            foreach(c -> push!(items, (k, collect(c), false, exact_kind, 4096length(c))), Iterators.partition(rest, width))
            continue
        end
        if !isempty(own) && _supports_curved_stencils(gs[k])
            node_rows = [t for t in own if _gl_self_node(ps[k], Ts[k], t) != 0]
            isempty(node_rows) || push!(items, (k, node_rows, true, :walk, 4096length(node_rows)))
            filter!(t -> _gl_self_node(ps[k], Ts[k], t) == 0, own)
        end
        foreach(c -> push!(items, (k, collect(c), true, :walk, 4096length(c))), Iterators.partition(own, SELF_BATCH))
        foreach(c -> push!(items, (k, collect(c), false, :walk, 4096length(c))), Iterators.partition(rest, batch))
    end
    if isempty(items)
        planning_ns === nothing || (planning_ns[] += time_ns() - planning_start)
        return 0
    end
    order = batch_state === nothing ? sortperm([(!it[3], -length(it[2]), i) for (i, it) in enumerate(items)]) :
            sortperm([(-it[5], i) for (i, it) in enumerate(items)])
    counts = gl_near ? zeros(Int, length(items)) : Int[]
    batch_counts = batch_state === nothing ? _CurvedBatchCounts[] : fill(_EMPTY_CURVED_BATCH, length(items))
    exact_counts = exact_inputs === nothing ? _CurvedExactCounts[] : fill(_EMPTY_CURVED_EXACT, length(items))
    radials = batch_state === nothing ? nothing : _curved_batch_self_radials(gs, items)
    planning_ns === nothing || (planning_ns[] += time_ns() - planning_start)
    _tforeach(order, _CurvedBatchWorkspace) do i, work
        k, ix, own, kind, _ = items[i]
        if kind === :gl || kind === :gcq
            batch_counts[i] = _curved_batch_stream_rows!(sink!, gs[k], Ts[k], k, ix, kind, key,
                                                         work, plans[k]::_CurvedBatchSourcePlan;
                                                         η_leaf, max_depth, batch, exact_inputs,
                                                         own_rule_store = batch_state.own_rule_store)
            if exact_inputs !== nothing
                c = batch_counts[i]
                near = c.unresolved_offset + c.unplaced_foot
                shape = iszero(near) ? :walk : _curved_exact_kind(ps[k])
                if shape === :exact_gl
                    exact_counts[i] = _CurvedExactCounts((0, near, 0, 0))
                elseif shape === :exact_gcq
                    exact_counts[i] = _CurvedExactCounts((0, 0, 0, near))
                end
            end
        elseif kind === :exact_gl || kind === :exact_gcq
            exact_counts[i] = _curved_exact_batch!(sink!, ps[k], Ts[k], k, ix, key, work.rows, exact_inputs, kind, own)
        elseif kind === :gl_self
            nodes = resize!(work.prepared, length(ix))
            for (b, t) in enumerate(ix)
                nodes[b] = _gl_self_node(ps[k], Ts[k], t)
            end
            _curved_batch_gl_self!(sink!, gs[k], Ts[k], k, ix, nodes, key, work, radials[k],
                                    batch_state.self_rule_store; exact_inputs)
            batch_counts[i] = _CurvedBatchCounts((length(ix), 0, 0, 0))
        elseif kind === :strip
            counts[i] = _curved_gl_source_rows!(sink!, gs[k], Ts[k], k, ix, key, _curved_batch_walk_workspace!(work), work.walk_rows; η_leaf, max_depth, batch)
        else
            rec = record && !own && !isempty(plan.gap[k])
            ws = _curved_batch_walk_workspace!(work)
            _pair_batch!(sink!, ps[k], gs[k], plan.geom[k], plan.perm[k], Ts[k], k, ix, own, kernel, ws, work.walk_rows,
                         rec ? (plan.gap[k], plan.nleaf[k], plan.scale[k]) : nothing; η_leaf, max_depth)
        end
    end
    if batch_state !== nothing
        for (i, c) in enumerate(batch_counts)
            k = items[i][1]
            batch_state.counts[k] = _CurvedBatchCounts(map(+, values(batch_state.counts[k]), values(c)))
        end
    end
    if exact_inputs !== nothing
        for counts in exact_counts
            exact_inputs.counts[] = _CurvedExactCounts(map(+, values(exact_inputs.counts[]), values(counts)))
        end
    end
    return sum(counts)
end

# A panel's own-node rows share transient stencils. Arbitrary surface feet
# and unequal or weighted tensor rules use the normal Duffy traversal.
_supports_curved_stencils(g) = false
function _supports_curved_stencils(g::_CurvedGeom)
    P = g.P
    return g.surrogate !== nothing && !_curved_surrogate_has_collapsed_edge(g.surrogate) &&
           is_gl_panel(P) && P.ru.pw == P.rv.pw == 0 &&
           P.ru.x == P.rv.x && isone(P.ru.P) && isone(P.rv.P)
end

function _gl_self_node(P, T, t)
    u, v = T.ur[t], T.vr[t]
    i = searchsortedfirst(P.ru.x, u); j = searchsortedfirst(P.rv.x, v)
    i <= length(P.ru.x) && j <= length(P.rv.x) && P.ru.x[i] == u && P.rv.x[j] == v || return 0
    return (i - 1) * length(P.rv.x) + j
end

function _surrogate_gl_self!(R, g, T, kernel)
    _supports_curved_stencils(g) || return false
    P = g.P
    nodes = [_gl_self_node(P, T, t) for t in eachindex(T.ur)]
    any(iszero, nodes) && return false
    stencils = _curved_gl_self_stencils(P, g.surrogate)
    ws = _CurvedGLSelfWorkspace(stencils)
    p = length(P.ru.x)
    row = Vector{Float64}(undef, p^2)
    if kernel === :dt
        _curved_check_normals(g, T, collect(eachindex(T.ur)))
    end
    for (t, node) in enumerate(nodes)
        _curved_gl_self_row!(row, stencils, ws, node, kernel === :dt ? Val(:dt) : Val(:sl))
        scale = 1.0
        if kernel === :dt
            n = _near_nrm(T.nrm, t)
            n₀ = P.normals[node]
            n == n₀ || (scale = _dot3(n, n₀) / _dot3(n₀, n₀))
        end
        for i in 1:p, j in 1:p
            R[i, t, j] = scale * row[(i - 1) * p + j]
        end
    end
    return true
end

function _curved_gl_prepared_target(c, w, n, on_chart::Bool)
    on_chart == all(iszero, w) || throw(ArgumentError("GL near target contact certificate disagrees with its offset"))
    return _CurvedGLNearTarget(c, w, n; normal_at_foot = on_chart)
end

@inline _curved_gl_offset(T, t) = (T.w[1, t], T.w[2, t], T.w[3, t])

# The scalar GL study route uses the same certified placement as the
# batch builder. Preserve the placed point while correcting a clamped foot.
function _curved_gl_source_rows!(sink!::F, g::_CurvedGeom, T::_NearTargets, k, ix, kernel::Val{K}, ws, buf;
                                 η_leaf, max_depth, batch) where {F, K}
    P, s = g.P, g.surrogate
    own, strips, fallback = Int[], Int[], Int[]
    targets = sizehint!(_CurvedGLNearTarget[], length(ix))
    for t in ix
        if T.cell[t] != (0, 0) && _gl_self_node(P, T, t) != 0
            all(iszero, _curved_gl_offset(T, t)) || throw(ArgumentError("GL self node has a nonzero target offset"))
            push!(own, t)
        else
            target, status = _curved_batch_target(g, T, t, kernel)
            if status === _BATCH_PLACED
                push!(strips, t)
                push!(targets, target)
            else
                push!(fallback, t)
            end
        end
    end

    perm = UInt8[]
    isempty(own) || _pair_batch!(sink!, P, g, nothing, perm, T, k, own, true, K, ws, buf, nothing;
                                 η_leaf, max_depth)
    for ids in Iterators.partition(fallback, batch)
        _pair_batch!(sink!, P, g, nothing, perm, T, k, collect(ids), false, K, ws, buf, nothing; η_leaf, max_depth)
    end
    isempty(strips) && return length(own)
    degree = max(size(s.coeffs)..., size(s.cu, 2), size(s.cv, 2)) - 1
    work = _CurvedGLNearWorkspace(P; max_degree = degree)
    p = length(P.ru.x)
    row = Vector{Float64}(undef, p^2)
    for first_id in 1:batch:length(strips)
        ids = view(strips, first_id:min(first_id + batch - 1, length(strips)))
        R = _near_buf(buf, p, length(ids), p)
        for b in eachindex(ids)
            _curved_gl_near_row!(row, s, work, targets[first_id + b - 1], kernel)
            @inbounds for i in 1:p, j in 1:p
                R[i, b, j] = row[(i - 1) * p + j]
            end
        end
        sink!(k, ids, R)
    end
    return length(own) + length(strips)
end

# One batch of _near_pair_rows! (behind this function barrier the panel's, geometry's and targets' types are concrete):
# the targets ix of T0, moved to the canonical frame gc (unless nothing), their rows into the task's buffer, then sink!;
# with record vectors (gap, nleaf, scale), the targets' gaps (the walk's), leaf counts and scales (_rep_scale) at ix
function _pair_batch!(sink!::F, P, g0, gc, perm::Vector{UInt8}, T0::_NearTargets, k::Int, ix::Vector{Int}, own::Bool,
                      kernel::Symbol, ws::_NearWS, buf::Vector{Float64}, record; η_leaf, max_depth) where F
    T = _sub_targets(T0, ix)
    gc === nothing || (T = _canon_targets(T, perm[ix]))
    record === nothing || (T = _NearTargets(T.ur, T.vr, T.w, T.nrm, T.cell, T.excl, fill(Inf, length(ix))))
    nbu, nbv = size(P.ru.P, 2), size(P.rv.P, 2)
    R = _near_buf(buf, nbu, length(ix), nbv)
    fill!(R, 0.0)
    g = gc === nothing ? g0 : gc
    if own
        _surrogate_gl_self!(R, g, T, kernel) ||
            _self_rows!(R, g, P.ru, P.rv, T, ws; kern = kernel == :dt ? Val(:dt) : Val(:sl), η_leaf, max_depth, panel = k)
    else
        rec = record === nothing ? nothing : _LeafRecord(length(ix))
        _near_rows!(R, g, P.ru, P.rv, T, ws, kernel === :dl ? Val(:dl) : kernel == :dt ? Val(:dt) : Val(:sl); η_leaf, max_depth, panel = k, rec)
        if rec !== nothing
            gap, nleaf, scale = record
            for (f, t) in enumerate(ix)
                gap[t] = T.gap[f]; nleaf[t] = rec.n[f]
                scale[t] = _rep_scale(rec, f, minimum(abs, view(R, :, f, :)))
            end
        end
    end
    sink!(k, ix, R)
    return nothing
end

# The representative's contraction scale S: every partial sum of its row's two products and of its leaves' sum, and of
# the recipient's (the same maps), is ≤ S times the kernel's largest value (_LeafRecord: s1 for the first product's,
# s2 for the second's and the row's). Inf where the row's subnormal floor is not certified small: an operation that
# rounds to a subnormal errs by ≤ 2^-1075 absolute (else relatively, in γ), so a row's floor is F ≤ 1.03 2^-1074 s3
# (s3 weighs each operation by its propagation through the later ones); with rmin = min_j |row_j| of the
# representative's computed row, the recipient's T_j ≥ (rmin - F) / ((1 + γ)(1 + β)), and the two floors 2F ≤
# REUSE_FLOOR T_j when rmin ≥ F (1 + 2.0001 / REUSE_FLOOR) (γ, β ≤ 1e-12). Every step rounded up.
function _rep_scale(rec::_LeafRecord, f::Int, rmin::Float64)
    e = 1 + (rec.n[f] + 1) * eps()                               # s2, s3: sums of n rounded-up terms (γ_n < n eps)
    s2 = _up(rec.s2[f] * e); s3 = _up(rec.s3[f] * e)
    thr = _up(ldexp(_up(_up(1.03 * s3) * _up(1 + 2.0001 / REUSE_FLOOR)), -1074))
    rmin >= thr || return Inf
    return max(rec.s1[f], s2)
end

# the targets ix of T, in that order (copies)
function _sub_targets(T::_NearTargets, ix::Vector{Int})
    # The fallback's self walk writes its Duffy exclusions into this copy.
    excl = isempty(T.excl) ? fill(_NO_EXCL, length(ix)) : T.excl[ix]
    return _NearTargets(T.ur[ix], T.vr[ix], T.w[:, ix], T.nrm === nothing ? nothing : T.nrm[:, ix], T.cell[ix], excl)
end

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

# Sum the far panels' node terms first, then add the near panels' integrated rows in panel order.
# panel_values supplies each panel's row products, either streamed or computed from the stored rows.
function _sum_replaced_potential(panel_values::F, interface::DielectricInterface,
                                 X::AbstractMatrix, tsl, σ::AbstractVector) where F
    panels = interface.panels
    cols = panel_column_ranges(interface)
    m = size(X, 2)
    near = [Int[] for _ in 1:m]
    for k in eachindex(panels)
        foreach(t -> push!(near[t], k), tsl[k])
    end
    u = zeros(Float64, m)
    Threads.@threads :dynamic for it in 1:m
        x1, x2, x3 = X[1, it], X[2, it], X[3, it]
        nk = near[it]
        acc::Float64 = 0.0
        for (k, ps) in enumerate(panels)
            insorted(k, nk) && continue
            # the node rule without the node the target is on (r = 0)
            for (j, y) in enumerate(ps.points)
                r2 = (x1 - y[1])^2 + (x2 - y[2])^2 + (x3 - y[3])^2
                r2 == 0 || (acc += ps.weights[j] * σ[cols[k][j]] / (4π * sqrt(r2)))
            end
        end
        u[it] = acc
    end
    for k in eachindex(panels)
        ts = tsl[k]
        isempty(ts) && continue
        u[ts] .+= panel_values(k, cols[k])
    end
    return u
end

# The one-shot callers stream the exact near rows to keep only one value per (panel, target).
function _direct_gcq_potential(q::GCQPotential, interface::DielectricInterface{<:TensorPanel},
                               targets::AbstractVector, σ::AbstractVector)
    X = Matrix{Float64}(undef, 3, length(targets))
    for (t, x) in enumerate(targets)
        X[:, t] .= x
    end
    p = _near_potential(interface, X, q; node_rule = false, contract = σ)
    return _sum_replaced_potential(interface, p.Xs, p.tsl, σ) do k, _
        p.vals[k]
    end
end
