# Near and self rows of flat panels: the CurvedPanels of planar polyhedra (polyhedron_mesh), bilinear maps with GCQ
# rules in u, v or both (edge panels GCQ × GL, vertex corners GCQ × GCQ, the rest GL × GL). PlanarProductNearQuad gives
# the near corrections of Dᵀ, planar_slp_corrections and planar_slp_nodes those of the single layer at the nodes, and
# planar_slp_potential the single layer at any targets. The corrections are the one near builder's (solver/
# near_blocks.jl: the pairs, the targets' placement, the rows of the near traversal with guarded reuse, the blocks with
# the node rule subtracted) under the planar configuration; this file keeps the quadrature's type, its geometry checks
# (_pn_geom) and the potentials (Task 4.2 moves them to the builder).
#
# A row is ∫_P K(x - y) φ_j(y) dA(y) over the basis φ_j of P's interpolation space (one per node: in a GCQ direction the
# fine segments' Lagrange polynomials through the rule's matrix P, times s^pw), K = n_x·(x - y) / (4π |x - y|³) (Dᵀ)
# or 1 / (4π |x - y|) (the single layer). The near correction is the row minus the node rule (what the far field adds).
#
# Geometry. P is y(u, v) = o + u a + v b + u v c in its anchor frame (_AffineGeom, _pn_geom): a polyhedron panel's from
# its map's data (_BilinearMap), any other flat panel's from its callable map, probed for bilinearity. A target is a
# foot (ur, vr) on P and its offset w (near_geometry.jl): a node of P its own parameters (w = 0); a node of another
# panel through the side the two panels share, when they share one, so that its distance from the edge is exact
# however small (_near_target); any other point its projection's foot (_near_point). The rules' fine segments must tile
# [0, 1] (_pn_check_segs): the traversal integrates a rule's segments as given, so a gap or an overlap would be a wrong
# integral, not an error.
#
# One rule (the traversal's): a box is a leaf for the targets (1 + 2 η_leaf) circumradii from it, or `max_depth`
# halvings deep; clusters of fine segments and intervals across segment ends by the weighted moment builder (the
# kernel interpolated at 18 points, the basis's moments exact), parts of one segment by max(16, ⌈(nz + 18)/2⌉) Gauss
# points with the segment's Lagrange basis (nz its interpolation nodes); the single layer at a panel's own node by the
# Duffy rule on a rectangle in the node's own fine cell plus the walk of the rest of the panel (exact for every density
# of the span). The alternatives this file had (scaled-GCQ endpoint clusters, Duffy rectangles across cells, the peel
# split, the global-interpolant self rows) are retired.
#
# On-surface targets that are not nodes (planar_slp_potential only; the corrections' targets are the nodes): the walk
# resolves a target to ~eps |w| (near_walk.jl); on the surface w is the rounding of its foot, so the boxes around the
# foot split down to `max_depth` (80: leaves 2^-80 of the panel, whose integrable 1/r adds ~2^-80 of the potential).
# A leaf point that coincides with a target is an error (near_leaf.jl), never a skipped term. On a GCQ panel's
# weighted edge segment (u = 0, density factor u^pw) the last leaf keeps ~(2^-80)^(1 + pw) of the integral (limitation
# L3 of the plan).

"""
    PlanarProductNearQuad(; η = 1.5, η_leaf = 1.0, max_depth = 80, symmetry = true, verbose = false)

Near corrections of Dᵀ (and of the single layer, `planar_slp_corrections`) for interfaces of flat `CurvedPanel`s with
bilinear maps (planar polyhedra, `polyhedron_mesh`; any flat panel whose map is bilinear) and GCQ rules in u, v or
both (GCQ × GCQ vertex corners), by product integration on the one near traversal; see the header of
`planar_near.jl`. A target within `η` panel diameters of one of a panel's nodes (for Dᵀ: off the panel's plane) gets
the exact row; a box of the panel is a leaf once the target is `η_leaf` box diameters from it, or after `max_depth`
halvings. `symmetry` reuses rows between congruent pairs (the guarded reuse of solver/product_near.jl: bitwise
equal inputs in a canonical frame, or rotated pairs at least 1e-2 diameters apart whose walks provably take the same
leaves and whose computed rows a rigorous bound keeps within 1e-12 of the row's absolute term sum); `verbose` logs the
counts and timings.

One rule, exact for every density of the panel's span: clusters and intervals across fine segments by the moment
builder, parts of one segment by max(16, ⌈(nz + 18)/2⌉) Gauss points (nz its interpolation nodes), the single layer
at a panel's own node by the Duffy rule in the node's own fine cell and the walk elsewhere. The keywords `duffy`,
`endpoint_rule`, `self` and `split` of the alternate quadratures are retired: passing one throws an `ArgumentError`, as
do η ≤ 0, η_leaf < 0 and max_depth < 0.
"""
struct PlanarProductNearQuad <: NearQuadrature
    η::Float64
    η_leaf::Float64
    max_depth::Int
    symmetry::Bool
    verbose::Bool
end

const _PN_RETIRED = (:duffy, :endpoint_rule, :self, :split)
const _PN_ONE_RULE = "the near rows have one rule: clusters and intervals across fine segments by the weighted moment " *
    "builder (the kernel interpolated at 18 points, the basis's moments exact), parts of one segment by " *
    "max(16, ⌈(nz + 18)/2⌉) Gauss points with the segment's Lagrange basis (nz its interpolation nodes), and the " *
    "single layer at a panel's " *
    "own node by the Duffy rule on a rectangle in the node's own fine cell plus the walk of the rest of the panel"

function PlanarProductNearQuad(; η::Real = 1.5, η_leaf::Real = 1.0, max_depth::Integer = 80, symmetry::Bool = true,
                               verbose::Bool = false, kw...)
    for k in keys(kw)
        k in _PN_RETIRED && throw(ArgumentError("PlanarProductNearQuad: `$k` is retired with the alternate " *
                                                "quadratures; " * _PN_ONE_RULE))
        throw(ArgumentError("PlanarProductNearQuad: unknown keyword `$k` (η, η_leaf, max_depth, symmetry, verbose)"))
    end
    # η_leaf ≥ 0: a box is a leaf (1 + 2 η_leaf) circumradii from its target, and a factor below 1 would admit a box whose
    # circumscribed ball holds the target. max_depth counts halvings: a negative count means nothing (it would act as 0,
    # every root a leaf, as max_depth = 0 makes it on purpose)
    η > 0 || throw(ArgumentError("PlanarProductNearQuad: η must be positive, got $η"))
    η_leaf >= 0 || throw(ArgumentError("PlanarProductNearQuad: η_leaf must be ≥ 0, got $η_leaf"))
    max_depth >= 0 || throw(ArgumentError("PlanarProductNearQuad: max_depth must be ≥ 0, got $max_depth"))
    return PlanarProductNearQuad(Float64(η), Float64(η_leaf), Int(max_depth), symmetry, verbose)
end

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
        throw(ArgumentError("PlanarProductNearQuad: the panel's map is not bilinear"))
    return g
end
_pn_geom(P) = throw(ArgumentError("PlanarProductNearQuad: CurvedPanels only, got a $(typeof(P).name.name)"))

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
            throw(ArgumentError("PlanarProductNearQuad: the fine segments of a panel's rule in $dir must tile [0, 1] " *
                                "(each [a, b] with a < b, the first from 0, each from the end of the one before, the " *
                                "last to 1); got $sg"))
    end
    return nothing
end

near_corrections(q::PlanarProductNearQuad, interface::DielectricInterface) = _pn_corrections(q, interface, :dt)
# dielectric_operator keeps the correction as per-panel blocks: the builder's, as a BlockCorrection, added to the
# matched far operator under its policy
_dt_parts(far::FarField, near::PlanarProductNearQuad, interface::DielectricInterface) =
    _builder_dt_parts(far, near, interface)[1:2]

"""
    planar_slp_corrections(interface; q = PlanarProductNearQuad()) -> SparseMatrixCSC

The near correction of the single layer at the nodes themselves (on-surface targets), as `near_corrections` builds it
for D^T: (product-integral row) - (node rule) for every target within `q.η` × a panel's diameter of one of its nodes,
the panel's own nodes and those in its plane included (a node's own panel by the Duffy rule in the node's own fine
cell and the walk of the rest), rows shared between congruent pairs with `q.symmetry`. The node rule skips the
coincident node, as `_pn_direct_slp` does, so that
u = _pn_direct_slp(X, w σ, X) + C σ at the nodes X (`planar_slp_nodes`).
"""
planar_slp_corrections(interface::DielectricInterface; q::PlanarProductNearQuad = PlanarProductNearQuad()) =
    _pn_corrections(q, interface, :slp)

"""
    planar_slp_nodes(interface, σ; q = PlanarProductNearQuad(), far = :direct) -> Vector

The single-layer potential Sσ at the interface's own nodes: the node rule without the coincident node, plus
`planar_slp_corrections`. With the weights w, ∫σ Sσ dA = dot(w .* σ, u). The node rule by direct summation
(`far = :direct`) or by a far field such as [`SCTLFarField`](@ref) (`far = SCTLFarField(tol = 1e-12)`: PVFMM, which
needs the close node pairs to rounding: `SCTL.has_feature(:EXACT_NEAR)`; it skips the coincident node too).
"""
function planar_slp_nodes(interface::DielectricInterface, σ::AbstractVector; q::PlanarProductNearQuad = PlanarProductNearQuad(),
                          far = :direct)
    X = reduce(hcat, [collect(y) for P in interface.panels for y in P.points])
    u0 = far === :direct ? _pn_direct_slp(X, all_weights(interface) .* σ, X) :
         far isa FarField ? _pottrg_far(far, interface, X) * σ : throw(ArgumentError("far must be :direct or a FarField"))
    return u0 .+ _pn_corrections(q, interface, :slp; blocks = true) * σ
end

# The planar builds on the one builder (solver/near_blocks.jl): Dᵀ (kernel = :dt) or the single layer (:slp) at the
# nodes, as one CSC matrix or as a BlockCorrection (`blocks`). Dᵀ under the policy of default_far_field() (rcut = 0
# with SCTL loaded, as before; the operator path, _dt_parts, takes its far operator's); the single layer under
# rcut = 0, the coincident node only, as the direct node sum (_pn_direct_slp) and PVFMM skip it (the potentials'
# far sums are matched in Task 4.2). The study harness (110_gates.jl, G3/G4) times this entry.
function _pn_corrections(q::PlanarProductNearQuad, interface::DielectricInterface, kernel::Symbol; blocks::Bool = false)
    kernel in (:dt, :slp) || throw(ArgumentError("kernel must be :dt or :slp"))
    all(p -> p isa CurvedPanel, interface.panels) || throw(ArgumentError("PlanarProductNearQuad: CurvedPanels only"))
    k = kernel === :dt ? :dt : :sl
    policy = k === :dt ? node_rule_policy(default_far_field(), first(_node_coords(interface))) : _NodeRulePolicy(0.0)
    return blocks ? first(_near_block_correction(q, interface, k; policy)) : _near_csc(q, interface, k; policy)
end

# Σ_j c_j / (4π |t - x_j|) at every target t (threaded over targets), without the node a target lies on
function _pn_direct_slp(X::Matrix{Float64}, c::Vector{Float64}, T::Matrix{Float64})
    x1, x2, x3 = X[1, :], X[2, :], X[3, :]
    u = zeros(size(T, 2))
    Threads.@threads :dynamic for t in axes(T, 2)
        t1, t2, t3 = T[1, t], T[2, t], T[3, t]
        acc = 0.0
        @inbounds @simd for j in eachindex(c)
            r2 = (t1 - x1[j])^2 + (t2 - x2[j])^2 + (t3 - x3[j])^2
            acc += ifelse(r2 > 0, c[j] / sqrt(r2), 0.0)
        end
        u[t] = acc / (4π)
    end
    return u
end

"""
    planar_slp_potential(interface, σ, T; q = PlanarProductNearQuad(), far = :direct, fmm_tol = 1e-13, chunk = 64) -> u

Single-layer potential u(x) = ∫ σ(y) / (4π |x - y|) dA(y) of the density σ (node values) on the flat CurvedPanels of
`interface`, at the targets `T` (3 × m): off the surface, or on it (a node, a point inside a panel, on a side two
panels share, at a vertex). The node rule everywhere, by direct summation (`far = :direct`, the node a target lies on
left out) or FMM3D (`far = :fmm`, off-surface targets only: it does not drop a coincident node); for a target within
`q.η` × a panel's diameter of one of its nodes, that panel's node rule is replaced by its product integral (the near
traversal, `chunk` targets at a time), the target placed on the panel by its projection's foot. An on-surface target
is resolved by the boxes around its foot halved `q.max_depth` times (2^-80 of the panel by default, whose integrable
1/r adds ~2^-80 of the potential); a target that coincides with a leaf's quadrature point is an error. Every near row
is computed: no reuse between arbitrary targets (`q.symmetry` does not apply here). The direct sum
is the default: the near correction subtracts the node terms exactly, so the node sum must be exact too, and a target
δ from a node has a term ~ w σ / δ that FMM3D evaluates only to ~1e-8 relative (a 1e-6 error at δ = 1e-8).
"""
function planar_slp_potential(interface::DielectricInterface, σ::AbstractVector, T::AbstractMatrix;
                              q::PlanarProductNearQuad = PlanarProductNearQuad(), far::Symbol = :direct,
                              fmm_tol::Real = 1e-13, chunk::Int = 64)
    chunk >= 1 || throw(ArgumentError("planar_slp_potential: chunk must be positive, got $chunk"))
    size(T, 1) == 3 || throw(DimensionMismatch("planar_slp_potential: the targets must be 3 × m, got $(size(T))"))
    ps = interface.panels
    all(p -> p isa CurvedPanel, ps) || throw(ArgumentError("PlanarProductNearQuad: CurvedPanels only"))
    T = Matrix{Float64}(T)
    X, _ = _interface_targets_normals(interface); X = Matrix{Float64}(X)
    w = all_weights(interface)
    u = far == :fmm ? lfmm3d(fmm_tol, X; charges = w .* σ, targets = T, pgt = 1).pottarg ./ (4π) :
        far == :direct ? _pn_direct_slp(X, w .* σ, T) : throw(ArgumentError("far must be :direct or :fmm"))
    offs = cumsum([0; [num_points(P) for P in ps]])
    tree = KDTree(T)
    gs = map(_pn_geom, ps)
    σv = Vector{Float64}(σ)
    corr = Vector{Tuple{Vector{Int}, Vector{Float64}}}(undef, length(ps))
    nth = Threads.nthreads()
    pool = Channel{Tuple{_NearWS, Vector{Float64}}}(nth)
    foreach(_ -> put!(pool, (_NearWS(), Float64[])), 1:nth)
    _tforeach(length(ps)) do k
        ws, buf = take!(pool)
        try
            corr[k] = _pn_potential_panel(ps[k], gs[k], k, σv, w, offs[k], T, tree, q, chunk, ws, buf)
        finally
            put!(pool, (ws, buf))
        end
    end
    for (ts, du) in corr
        u[ts] .+= du
    end
    return u
end

# Panel k's part of planar_slp_potential: its near targets (within q.η diameters of one of its nodes), each placed by
# _near_point, their rows by the near traversal `chunk` at a time, the row times σ minus the node rule (the far sum's
# part; the coincident node skipped, as the direct sum skips it). Returns (targets, corrections).
function _pn_potential_panel(P, g::_AffineGeom, k::Int, σ::Vector{Float64}, w::Vector{Float64}, off::Int,
                             T::Matrix{Float64}, tree, q::PlanarProductNearQuad, chunk::Int, ws::_NearWS,
                             buf::Vector{Float64})
    d = g.diam
    ctr = reduce(.+, P.points) ./ num_points(P)
    rad = maximum(norm(collect(y .- ctr)) for y in P.points)
    lim2 = (q.η * d)^2
    ts = sort(filter(t -> any(y -> (T[1, t] - y[1])^2 + (T[2, t] - y[2])^2 + (T[3, t] - y[3])^2 <= lim2, P.points),
                     inrange(tree, collect(ctr), rad + q.η * d)))
    du = zeros(length(ts))
    nbu, nbv = size(P.ru.P, 2), size(P.rv.P, 2)
    for c in Iterators.partition(eachindex(ts), chunk)
        m = length(c)
        ur = zeros(m); vr = zeros(m); W = zeros(3, m)
        for (b, i) in enumerate(c)
            t = ts[i]
            ur[b], vr[b], wt = _near_point(P, g, (T[1, t] - P.anchor[1], T[2, t] - P.anchor[2], T[3, t] - P.anchor[3]))
            W[1, b], W[2, b], W[3, b] = wt
        end
        R = _near_buf(buf, nbu, m, nbv)
        fill!(R, 0.0)
        _near_rows!(R, g, P.ru, P.rv, _NearTargets(ur, vr, W, nothing), ws, Val(:sl); η_leaf = q.η_leaf,
                    max_depth = q.max_depth, panel = k)
        for (b, i) in enumerate(c)
            t = ts[i]; s = 0.0
            @inbounds for iu in 1:nbu, jv in 1:nbv
                s += R[iu, b, jv] * σ[off + (iu - 1) * nbv + jv]
            end
            for (j, y) in enumerate(P.points)                 # minus the node rule (the far sum's part)
                r2 = (T[1, t] - y[1])^2 + (T[2, t] - y[2])^2 + (T[3, t] - y[3])^2
                r2 > 0 && (s -= w[off + j] * σ[off + j] / (4π * sqrt(r2)))
            end
            du[i] = s
        end
    end
    return ts, du
end
