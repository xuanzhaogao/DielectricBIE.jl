# Dielectric BIE operator assembled from interchangeable parts,
#
#     A σ = τ σ + D^T_nodes σ + C σ,
#
# with τ the per-panel contrast diagonal, D^T_nodes the adjoint double layer by the smooth node rule (quadrature
# points and weights of the interface) evaluated by a far-field backend (`FarField`), and C the sparse near
# correction (exact minus node rule) of a near quadrature (`NearQuadrature`). The DielectricBIE sign convention is
# that of `laplace3d_DT`: D^T[i, j] = w_j n_i·(x_i - y_j) / (4π |x_i - y_j|³).

# ---------------------------------------------------------------------------------------------------------------
# far field
# ---------------------------------------------------------------------------------------------------------------

"""
    FarField

Backend that evaluates the node-rule adjoint double layer `D^T_nodes X` (for a vector or an `N × K` block `X`).
Available: [`SCTLFarField`](@ref) (default) and [`FMM3DFarField`](@ref). A backend
implements `far_field_operator(far, interface)`, returning an object `F` with
`apply_far!(Y, F, X)` (`Y = D^T_nodes X`, both `N × K`).

The near corrections the package builds for `F` (`dielectric_operator` with [`GCQNearQuad`](@ref),
[`PlanarProductNearQuad`](@ref) or [`SCTLNearCorrection`](@ref)) omit the node-rule term for exactly the pairs whose
node-rule term `F` omits, its pair decision `DielectricBIE.node_rule_policy(F)` (a near pair keeps its accurate
quadrature value either way). By default that is the pairs at zero separation (`r² = 0`, `r²` the sum of the squared
coordinate differences), including distinct nodes at the same position: what a direct sum that skips zero separation
omits. An evaluator that skips other close pairs, e.g. those closer than a
cutoff `rcut`, says so with a method `DielectricBIE.node_rule_policy(F::MyEvaluator) = DielectricBIE._NodeRulePolicy(rcut)`
(pairs with `r² < rcut²` or `r² = 0` skipped). A correction supplied by the caller (a matrix, a function, a
self-defined `NearQuadrature`) carries no pair decision: the caller matches it to the evaluator (see
[`NearQuadrature`](@ref)).
"""
abstract type FarField end

"""
    FMM3DFarField(tol; close = 0.0)

Far field by FMM3D's `lfmm3d` at tolerance `tol`; a block of `K` densities is one vectorized FMM (`nd = K`).
FMM3D's direct sum between two points a distance r apart carries a relative error ~1e-17/r (its tree scales the
coordinates by 1/(their largest extent), which rounds them unless that extent is a power of two), far above rounding for the node pairs a GCQ rule puts on both sides of an edge (r ~ 1e-13:
1e-4), where the near correction must cancel that term to many digits. With `close` > 0 the nodes that have another
node closer than `close` are no FMM sources: their contributions are summed directly, with the same arithmetic as the
node-rule term the near corrections subtract (`dt_node_rule_block`), so the cancellation is exact up to rounding.

As the far field of a single-layer potential at targets ([`GCQPotential`](@ref) on `TensorPanel` and flat panels,
`planar_slp_potential`, `planar_slp_nodes`), `close` means the targets: the nodes with a target closer than `close`
are no FMM sources, and are summed directly at every target. FMM3D's term of a node a distance δ from a target errs by
~3e-18 wσ / δ² (w its weight, σ the density there: its frame's rounding), which the near correction does not cancel;
a `close` above the targets' distances from the nodes removes it. The curved `GCQPotential` (`CurvedPanel`s under
`admission = :tensor`) has no matched FMM3D far sum and takes `close = 0` only.
"""
struct FMM3DFarField <: FarField
    tol::Float64
    close::Float64
end
FMM3DFarField(tol::Real; close::Real = 0.0) = FMM3DFarField(Float64(tol), Float64(close))

"""
    SCTLFarField(; tol = 1e-10, close = nothing)

Far field by SCTL.jl's `ParticleFMM` (PVFMM, OpenMP, no MPI) at relative accuracy `tol`, keeping the octree across
applications; with fewer than 40000 nodes it is an exact direct sum. PVFMM's gradients lose about 1.5 digits, so it
runs with `-log10(tol) + 2` digits (at most 15; PVFMM reaches about 1e-11 at best). A block of `K` densities is `K`
evaluations on the same tree.

Close node pairs (the GCQ nodes on both sides of an edge, 1e-10 apart and less) must come out of the far field to
rounding, as the near corrections cancel their node-rule terms. PVFMM works in its unit box, whose coordinates are
rounded, so its own sum over a pair a distance r apart is off by ~1e-16/r relative (3e-5 at r = 1e-11); SCTL.jl
built with our SCTL and pvfmm forks sums those interactions itself from the original coordinates instead
(`SCTL.has_feature(:EXACT_NEAR)`, dmalhotra/pvfmm#39), and then everything goes through `ParticleFMM`. With an SCTL.jl
without it, the nodes with a neighbour closer than `close` are summed directly instead, with the arithmetic of the
node-rule term the near corrections subtract. `close = nothing` (default): none with `:EXACT_NEAR`, else 1e-4 times
the diameter of the node set; `close = 0`: everything through PVFMM.
"""
struct SCTLFarField <: FarField
    tol::Float64
    close::Union{Nothing, Float64}
end
SCTLFarField(; tol::Real = 1e-10, close::Union{Nothing, Real} = nothing) =
    SCTLFarField(Float64(tol), close === nothing ? nothing : Float64(close))
SCTLFarField(tol::Real) = SCTLFarField(; tol)

"""
    point_charge_field(far::FarField, sources, charges, targets; grad = false, hess = false)

Free-space Laplace field of point charges, kernel `1/(4π r)`: the potential `Σ_s q_s / (4π |x_t - x_s|)` at the
targets (a vector), its gradient (`grad = true`, `3 × Nt`) or its Hessian (`hess = true`, `6 × Nt`, rows ∂xx, ∂yy,
∂zz, ∂xy, ∂xz, ∂yz). `sources` and `targets` are `3 × N` matrices. Used
for volume sources (their quadrature points and masses) away from the source support: right-hand sides and
the far part of `PrecomputedVolumeField`. `FMM3DFarField` uses `lfmm3d`; `SCTLFarField` SCTL's `ParticleFMM`, whose
cost is set mostly by the points actually present rather than by a fixed source tree.
"""
function point_charge_field(far::FMM3DFarField, sources::AbstractMatrix, charges::AbstractVector,
                            targets::AbstractMatrix; grad::Bool = false, hess::Bool = false)
    (grad && hess) && throw(ArgumentError("ask for the gradient or the Hessian"))
    size(targets, 2) == 0 && return hess ? zeros(6, 0) : grad ? zeros(3, 0) : zeros(0)
    v = lfmm3d(far.tol, Matrix{Float64}(sources); charges = Vector{Float64}(charges),
               targets = Matrix{Float64}(targets), pgt = hess ? 3 : grad ? 2 : 1)
    return hess ? v.hesstarg ./ (4π) : grad ? v.gradtarg ./ (4π) : v.pottarg ./ (4π)   # FMM3D's kernel is 1/r
end
function point_charge_field(far::SCTLFarField, sources::AbstractMatrix, charges::AbstractVector,
                            targets::AbstractMatrix; grad::Bool = false, hess::Bool = false)
    (grad && hess) && throw(ArgumentError("ask for the gradient or the Hessian"))
    size(targets, 2) == 0 && return hess ? zeros(6, 0) : grad ? zeros(3, 0) : zeros(0)
    if hess                                    # Laplace3D_Fxd2U: row-major 3x3 per target -> xx, yy, zz, xy, xz, yz
        U = fmm_eval(Laplace3D_Fxd2U(), Matrix{Float64}(sources), Vector{Float64}(charges), Matrix{Float64}(targets);
                     digits = _pcf_digits(far.tol))
        return U[[1, 5, 9, 2, 3, 6], :]
    end
    U = fmm_eval(grad ? Laplace3D_FxdU() : Laplace3D_FxU(), Matrix{Float64}(sources), Vector{Float64}(charges),
                 Matrix{Float64}(targets); digits = _pcf_digits(far.tol))
    return grad ? U : vec(U)
end

# PVFMM needs about 5 digits more than requested for a max error (relative to the largest value) below tol on point
# charges, measured with 1e5 random points: gradients at digits 10 -> 2.5e-6, 12 -> 1.5e-8, 15 -> 7.8e-11; potentials
# at 12 -> 4e-10 to 3.5e-9, 15 -> 8e-13
_pcf_digits(tol::Real) = clamp(ceil(Int, -log10(tol)) + 5, 1, 15)

"""
    layer_field(far::FarField, sources, normals, charges, dipoles, targets) -> nd × Nt

Free-space Laplace potentials of `nd` densities of point charges and normal dipoles on the same sources:
row f is `Σ_s charges[f, s] / (4π r) + dipoles[f, s] n_s · (x_t - x_s) / (4π r³)`, `r = |x_t - x_s|` (the node rule of
single and double layers with source normals `normals`, 3 × Ns). Coincident points are skipped.
"""
function layer_field(far::FMM3DFarField, sources::AbstractMatrix, normals::AbstractMatrix, charges::AbstractMatrix,
                     dipoles::AbstractMatrix, targets::AbstractMatrix)
    nd, ns = size(charges)
    size(targets, 2) == 0 && return zeros(nd, 0)
    dip = zeros(nd, 3, ns)
    for i in 1:ns, f in 1:nd, d in 1:3
        dip[f, d, i] = dipoles[f, i] * normals[d, i]
    end
    v = lfmm3d(far.tol, Matrix{Float64}(sources); charges = Matrix{Float64}(charges), dipvecs = dip,
               targets = Matrix{Float64}(targets), pgt = 1, nd = nd)
    return reshape(v.pottarg, nd, :) ./ (4π)                  # FMM3D: q/r and d·(t - s)/r³
end
# SCTLFarField: Laplace3D_FxU for the charges, Laplace3D_DxU (source normals) for the dipoles, one tree per kernel, nd
# evaluations on it
function layer_field(far::SCTLFarField, sources::AbstractMatrix, normals::AbstractMatrix, charges::AbstractMatrix,
                     dipoles::AbstractMatrix, targets::AbstractMatrix)
    nd = size(charges, 1)
    size(targets, 2) == 0 && return zeros(nd, 0)
    d = _pcf_digits(far.tol)
    Xs = Matrix{Float64}(sources); Xn = Matrix{Float64}(normals); Xt = Matrix{Float64}(targets)
    U = zeros(nd, size(Xt, 2))
    for f in 1:nd
        U[f, :] .= vec(fmm_eval(Laplace3D_FxU(), Xs, Vector{Float64}(charges[f, :]), Xt; digits = d)) .+
                   vec(fmm_eval(Laplace3D_DxU(), Xs, Xn, Matrix{Float64}(reshape(dipoles[f, :], 1, :)), Xt; digits = d))
    end
    return U
end

"""
    far_field_operator(far::FarField, interface) -> F

Prepare the far-field evaluation of `D^T_nodes` on the nodes of `interface`; apply it with `apply_far!(Y, F, X)`.
"""
function far_field_operator end

"""
    apply_far!(Y, F, X) -> Y

`Y = D^T_nodes X` for `N × K` blocks (`F` from [`far_field_operator`](@ref)).
"""
function apply_far! end

# ---- SCTLFarField's Dᵀ: ParticleFMM (Laplace3D_FxdU), sources = targets = the nodes, the tree kept ----

# PVFMM's gradients (Laplace3D_FxdU) lose about 1.5 digits relative to the requested accuracy: ask for 2 more
const _EXTRA_DIGITS = 2
_digits(tol::Real) = clamp(ceil(Int, -log10(tol)) + _EXTRA_DIGITS, 1, 15)

struct SCTLDTFar
    fmm::ParticleFMM{Laplace3D_FxdU}
    sources::Matrix{Float64}
    weights::Vector{Float64}
    norms::Matrix{Float64}
    close::Vector{Int}   # nodes summed directly instead of by PVFMM (SCTLFarField's `close`)
    F::Matrix{Float64}   # 1 × N density buffer
    G::Matrix{Float64}   # 3 × N gradient buffer
end

function far_field_operator(far::SCTLFarField, interface::DielectricInterface)
    X, Nrm = _interface_targets_normals(interface)
    X = Matrix{Float64}(X); n = size(X, 2)
    fmm = ParticleFMM(Laplace3D_FxdU(); digits = _digits(far.tol))
    set_sources!(fmm, X)
    set_targets!(fmm, X)
    # close pairs: through ParticleFMM when it sums them at full precision (SCTL.has_feature(:EXACT_NEAR)), else
    # directly
    close = (far.close === nothing && SCTL.has_feature(:EXACT_NEAR)) ? 0.0 : far.close
    return SCTLDTFar(fmm, X, Vector{Float64}(all_weights(interface)), Matrix{Float64}(Nrm), _close_nodes(X, close),
                     Matrix{Float64}(undef, 1, n), Matrix{Float64}(undef, 3, n))
end

# SCTL's Laplace3D_FxdU is ∇_x 1/(4π|x-y|) = -(x-y)/(4π r³) (zero at r = 0), so D^T = -n·U.
function apply_far!(Y::AbstractMatrix, f::SCTLDTFar, X::AbstractMatrix)
    n = length(f.weights)
    for k in axes(X, 2)
        @inbounds for i in 1:n
            f.F[1, i] = f.weights[i] * X[i, k]
        end
        f.F[1, f.close] .= 0
        set_density!(f.fmm, f.F)
        fmm_evaluate!(f.G, f.fmm)
        Threads.@threads for i in 1:n
            @inbounds Y[i, k] = -(f.norms[1, i] * f.G[1, i] + f.norms[2, i] * f.G[2, i] + f.norms[3, i] * f.G[3, i])
        end
    end
    return _close_direct!(Y, X, f.sources, f.norms, f.weights, f.close)
end

struct FMM3DDTFar
    sources::Matrix{Float64}
    weights::Vector{Float64}
    norms::Matrix{Float64}
    tol::Float64
    close::Vector{Int}          # nodes summed directly instead of by the FMM (FMM3DFarField's `close`)
    rcut::Float64               # the direct sum of `close` skips the pairs below it (_skip_pair; 0: coincident only)
end

function far_field_operator(far::FMM3DFarField, interface::DielectricInterface)
    sources, norms = _interface_targets_normals(interface)
    S = Matrix{Float64}(sources)
    return FMM3DDTFar(S, Vector{Float64}(all_weights(interface)), Matrix{Float64}(norms), far.tol,
                      _close_nodes(S, far.close), 0.0)
end

# ---- the node-rule policy: one pair decision for the far sum and the near subtraction ----

"""
    _NodeRulePolicy(rcut)

The one pair decision of a near build and of the far sum it pairs with [R4-1]: the node-rule term of a (target,
source) pair is left out of both iff r² < rcut² or r² = 0 (`_skip_pair`), r² = (x₁ - y₁)² + (x₂ - y₂)² + (x₃ - y₃)²
formed alike by both. The squared form, because both loops hold r² already (the kernel needs it) and a test on r would
cost a square root per pair in the far sum's inner loop; r < rcut and r² < rcut² differ only for pairs within rounding
of rcut, where neither is more right than the other: what the decision needs is that the far sum (_close_direct!) and
the subtraction (_sub_node_rule!) call the same function on the same r². `rcut = 0`: coincident pairs only.
"""
struct _NodeRulePolicy
    rcut::Float64
    rcut2::Float64
    # (the only constructor: rcut2 is rcut², never set apart)
    function _NodeRulePolicy(rcut::Real)
        rcut >= 0 || throw(ArgumentError("_NodeRulePolicy: rcut must be ≥ 0, got $rcut"))
        return new(Float64(rcut), Float64(rcut)^2)
    end
end

# whether a pair at squared distance r2 is skipped (no branch: the far sum's SIMD loop calls it)
@inline _skip_pair(r2::Float64, rcut2::Float64) = (r2 < rcut2) | (r2 == 0)

# the largest coordinate extent of the points (columns of X)
function _coord_box(X::AbstractMatrix)
    size(X, 2) == 0 && return 0.0
    return maximum(d -> (lo = hi = Float64(X[d, 1]);
                         for i in axes(X, 2); lo = min(lo, X[d, i]); hi = max(hi, X[d, i]); end; hi - lo), 1:3)
end

# FMM3D's rcut: 2^-54 × the nodes' extent, the old box correction's guaranteed skip (FMM3D skips pairs below ~2^-51 ×
# its box; between 2^-54 and 2^-48 × box it may or may not, which only a matched far operator settles)
_fmm3d_rcut(X::AbstractMatrix) = 2.0^-54 * _coord_box(X)

"""
    node_rule_policy(F) -> _NodeRulePolicy
    node_rule_policy(far, X) -> _NodeRulePolicy

The pair decision (_NodeRulePolicy) of the far-field evaluator F (`far_field_operator`'s), or of the backend `far` (a
`FarField`, or `:direct` for a direct node sum) summing over the nodes X (3 × N): `SCTLFarField` (PVFMM, whose close
pairs SCTL sums exactly from the original coordinates) and direct sums skip coincident pairs only, `rcut = 0`;
`FMM3DFarField`'s operator `rcut = 2^-54 × box`, box the largest coordinate extent of the nodes. A build pairs its
blocks with the far evaluator it is added to: `_dt_parts` takes the policy of the operator it builds (a matched one
for FMM3D, `_matched_fmm3d_far`); `near_corrections` without a policy that of `default_far_field()` on the nodes.
An FMM3D operator: a matched one (`_matched_fmm3d_far`) carries its rcut, and so does a direct sum (every node in
`close`); an unmatched one (`far_field_operator`'s, rcut 0) has one decision only without directly summed nodes (FMM3D's
guaranteed skip, 2^-54 × box), and with some (coincident pairs skipped among them, ~2^-51 × box by the FMM elsewhere)
none: an `ArgumentError`.
"""
function node_rule_policy(F::FMM3DDTFar)
    (F.rcut > 0 || length(F.close) == length(F.weights)) && return _NodeRulePolicy(F.rcut)
    isempty(F.close) ||
        throw(ArgumentError("node_rule_policy: an FMM3D operator with directly summed nodes and rcut = 0 skips one " *
                            "pair differently in its direct sum and in the FMM; build it matched (_matched_fmm3d_far)"))
    return _NodeRulePolicy(_fmm3d_rcut(F.sources))
end
node_rule_policy(::SCTLDTFar) = _NodeRulePolicy(0.0)
node_rule_policy(::FMM3DFarField, X::AbstractMatrix) = _NodeRulePolicy(_fmm3d_rcut(X))
node_rule_policy(::SCTLFarField, X::AbstractMatrix) = _NodeRulePolicy(0.0)
node_rule_policy(far::Symbol, X::AbstractMatrix) = far === :direct ? _NodeRulePolicy(0.0) :
    throw(ArgumentError("node_rule_policy: a far field is a FarField or :direct, got :$far"))
node_rule_policy(F, X::AbstractMatrix) = node_rule_policy(F)
# any other evaluator (a self-defined FarField's far_field_operator): the pairs at zero separation (r² = 0), distinct
# nodes at the same position included (the FarField contract); one that skips other pairs overrides this method
node_rule_policy(F) = _NodeRulePolicy(0.0)
# (a built-in backend, not its evaluator: its decision depends on the nodes)
node_rule_policy(far::Union{FMM3DFarField, SCTLFarField}) =
    throw(ArgumentError("node_rule_policy: the pair decision of a $(nameof(typeof(far))) depends on the nodes: " *
                        "node_rule_policy(far, X), or node_rule_policy(far_field_operator(far, interface))"))

"""
    _matched_fmm3d_far(interface, far::FMM3DFarField) -> FMM3DDTFar

The FMM3D far operator of a matched build, one that constructs its far evaluator and its near blocks together under
this operator's policy (`node_rule_policy`: rcut = 2^-54 × box) [R5-2]: its `close` set is `far.close`'s plus every
node with another node within 2^-48 × box, and its direct sum of them skips the pairs below rcut, as the subtraction
does. So FMM3D decides no pair in the band [2^-54, 2^-48] × box where its own cutoff (~2^-51 × its box) may or may not
skip: such a pair's source is summed directly, at all its targets, by the policy; every pair FMM3D sums is at least
2^-48 × box apart, and the subtraction keeps it too. `far_field_operator(::FMM3DFarField, ...)` is unchanged for
every other caller.
"""
function _matched_fmm3d_far(interface::DielectricInterface, far::FMM3DFarField)
    sources, norms = _interface_targets_normals(interface)
    S = Matrix{Float64}(sources)
    box = _coord_box(S)
    close = sort!(union(_close_nodes(S, far.close), _close_nodes(S, 2.0^-48 * box)))
    return FMM3DDTFar(S, Vector{Float64}(all_weights(interface)), Matrix{Float64}(norms), far.tol, close,
                      2.0^-54 * box)
end

"""
    _sub_node_rule!(B, points, weights, ts, X, Nrm, kind, policy; normals = nothing) -> B

B[r, j] -= the node-rule term of node j of a panel (its `points` and `weights`) at the target ts[r] (positions X,
normals Nrm), the pairs that the policy skips (_skip_pair) left out: `kind = :dt` the Dᵀ term
w_j n_t·(x_t - y_j) / (4π r³) (dt_node_rule_block's arithmetic), `:sl` the single layer w_j / (4π r), `:d` the double
layer w_j n_j·(y_j - x_t) / (4π r³) with the source normals `normals[j]`. In place, the targets gathered once, the
skip an ifelse (B - 0.0 is B, bit for bit): no branch in the inner loop, the same bits as a scalar loop that skips.
"""
function _sub_node_rule!(B::AbstractMatrix{Float64}, points::AbstractVector{NTuple{3, Float64}},
                         weights::AbstractVector{Float64}, ts::AbstractVector{Int}, X::AbstractMatrix{Float64},
                         Nrm::Union{Nothing, AbstractMatrix{Float64}}, kind::Symbol, policy::_NodeRulePolicy;
                         normals::Union{Nothing, AbstractVector{NTuple{3, Float64}}} = nothing)
    m = length(ts)
    size(B) == (m, length(points)) || throw(DimensionMismatch("_sub_node_rule!: B is $(size(B)), expected $((m, length(points)))"))
    rc2 = policy.rcut2
    x1 = X[1, ts]; x2 = X[2, ts]; x3 = X[3, ts]
    if kind === :dt
        Nrm === nothing && throw(ArgumentError("_sub_node_rule!: Dᵀ needs the target normals"))
        n1 = Nrm[1, ts]; n2 = Nrm[2, ts]; n3 = Nrm[3, ts]
        @inbounds for j in eachindex(points)
            y = points[j]; wj = weights[j]
            @simd for r in 1:m
                d1, d2, d3 = x1[r] - y[1], x2[r] - y[2], x3[r] - y[3]
                r2 = d1^2 + d2^2 + d3^2
                B[r, j] -= ifelse(_skip_pair(r2, rc2), 0.0, wj * (n1[r] * d1 + n2[r] * d2 + n3[r] * d3) / (4π * r2 * sqrt(r2)))
            end
        end
    elseif kind === :sl
        @inbounds for j in eachindex(points)
            y = points[j]; wj = weights[j]
            @simd for r in 1:m
                d1, d2, d3 = x1[r] - y[1], x2[r] - y[2], x3[r] - y[3]
                r2 = d1^2 + d2^2 + d3^2
                B[r, j] -= ifelse(_skip_pair(r2, rc2), 0.0, wj / (4π * sqrt(r2)))
            end
        end
    elseif kind === :d
        normals === nothing && throw(ArgumentError("_sub_node_rule!: the double layer needs the source normals"))
        @inbounds for j in eachindex(points)
            y = points[j]; wj = weights[j]; n = normals[j]
            @simd for r in 1:m
                d1, d2, d3 = y[1] - x1[r], y[2] - x2[r], y[3] - x3[r]
                r2 = d1^2 + d2^2 + d3^2
                B[r, j] -= ifelse(_skip_pair(r2, rc2), 0.0, wj * (n[1] * d1 + n[2] * d2 + n[3] * d3) / (4π * r2 * sqrt(r2)))
            end
        end
    else
        throw(ArgumentError("_sub_node_rule!: kind must be :dt, :sl or :d, got :$kind"))
    end
    return B
end

# the nodes (columns of X) with another node closer than `close` (none for close <= 0); `nothing`: 1e-4 times the
# diameter of the node set
function _close_nodes(X::AbstractMatrix, close)
    c = close === nothing ? 1e-4 * norm(vec(maximum(X, dims = 2) .- minimum(X, dims = 2))) : close
    c > 0 || return Int[]
    return [i for (i, nb) in enumerate(inrange(KDTree(X), X, c)) if length(nb) > 1]
end

# Y += the node-rule D^T of the `close` nodes as sources, at every node (each term with the arithmetic of
# dt_node_rule_block), the pairs below rcut skipped as the policy decides (_skip_pair; rcut = 0: coincident pairs). The
# sources are gathered into contiguous arrays first, so the sum over them is one SIMD loop per target (for close = all
# nodes, the direct far field: 0.56 s instead of 3.0 s at N = 254k on 96 threads)
function _close_direct!(Y::AbstractMatrix, X::AbstractMatrix, sources::AbstractMatrix, norms::AbstractMatrix,
                        weights::AbstractVector, close::AbstractVector{Int}, rcut::Float64 = 0.0)
    isempty(close) && return Y
    rc2 = _NodeRulePolicy(rcut).rcut2
    s1 = Vector{Float64}(sources[1, close]); s2 = Vector{Float64}(sources[2, close]); s3 = Vector{Float64}(sources[3, close])
    wc = Vector{Float64}(weights[close])
    for k in axes(X, 2)
        xc = Vector{Float64}(X[close, k])
        _tforeach(cld(size(sources, 2), 256)) do c
            for i in 256(c - 1) + 1:min(256c, size(sources, 2))
                x1, x2, x3 = Float64(sources[1, i]), Float64(sources[2, i]), Float64(sources[3, i])
                n1, n2, n3 = Float64(norms[1, i]), Float64(norms[2, i]), Float64(norms[3, i])
                acc = 0.0
                @inbounds @simd for j in eachindex(xc)
                    d1 = x1 - s1[j]; d2 = x2 - s2[j]; d3 = x3 - s3[j]
                    r2 = d1^2 + d2^2 + d3^2
                    b = wc[j] * (n1 * d1 + n2 * d2 + n3 * d3) / (4π * r2 * sqrt(r2))
                    acc += ifelse(_skip_pair(r2, rc2), 0.0, b * xc[j])
                end
                @inbounds Y[i, k] += acc
            end
        end
    end
    return Y
end

function apply_far!(Y::AbstractMatrix, F::FMM3DDTFar, X::AbstractMatrix)
    n = length(F.weights); K = size(X, 2)
    charges = Matrix{Float64}(undef, K, n)
    Threads.@threads for i in 1:n
        @inbounds for k in 1:K
            charges[k, i] = F.weights[i] * X[i, k]
        end
    end
    charges[:, F.close] .= 0
    vals = lfmm3d(F.tol, F.sources, charges = charges, pg = 2, nd = K)
    grad = reshape(vals.grad, K, 3, n)    # (K, 3, n); also for nd == 1
    Threads.@threads for i in 1:n
        @inbounds begin
            n1 = F.norms[1, i]; n2 = F.norms[2, i]; n3 = F.norms[3, i]
            for k in 1:K
                Y[i, k] = -(n1 * grad[k, 1, i] + n2 * grad[k, 2, i] + n3 * grad[k, 3, i]) / (4π)
            end
        end
    end
    return _close_direct!(Y, X, F.sources, F.norms, F.weights, F.close, F.rcut)
end

# ---------------------------------------------------------------------------------------------------------------
# near quadrature
# ---------------------------------------------------------------------------------------------------------------

"""
    NearQuadrature

Near-field quadrature of the dielectric operator: [`near_corrections`](@ref)`(q, interface)` returns the sparse
`N × N` correction `C` = (accurate `D^T`) - (node-rule `D^T`), so that `D^T_nodes + C` is the corrected operator.

Built in:
- [`SCTLNearCorrection`](@ref): SCTL's near and singular quadrature of Gauss-Legendre × Gauss-Legendre panels
  ([`sctl_gl_corrections`](@ref)) as a sparse correction, with any far field (`FlatPanel` interfaces, default);
- [`GCQNearQuad`](@ref): the product-integration rules of the GCQ edge and corner panels, SCTL's for the
  Gauss-Legendre ones (`TensorPanel` and `CurvedPanel` interfaces, default);
- [`SCTLNearQuad`](@ref): SCTL's singular quadrature of `QuadElemList` as its whole operator (needs `SCTLFarField`);
- [`CorrectionMatrix`](@ref) (a precomputed `C`) and [`FunctionNearQuad`](@ref) (`C = f(interface)`).

A self-defined quadrature is a subtype with a `near_corrections` method:

```julia
struct MyQuad <: DielectricBIE.NearQuadrature
    tol::Float64
end
DielectricBIE.near_corrections(q::MyQuad, interface) = my_sparse_correction(interface, q.tol)
```

and is used as `dielectric_operator(interface; near = MyQuad(1e-10))`. Rows of `C` are targets, columns sources,
in the node order of `interface`; entries follow `laplace3d_DT`'s sign convention.

**Which far field a self-defined correction pairs with.** `dielectric_operator` adds a self-defined correction (a
`NearQuadrature` of the caller's, a [`CorrectionMatrix`](@ref), a [`FunctionNearQuad`](@ref), or a matrix or function
given as `near`) to the far evaluator `far_field_operator(far, interface)` as it is; the correction carries no pair
decision of its own. So `C` must omit the node-rule term for exactly the pairs whose node-rule term the selected
evaluator omits (a near pair keeps its accurate quadrature value either way):

- `SCTLFarField`, and a direct evaluator (`node_rule_policy`'s default), omit the node-rule term only for the pairs at
  zero separation (`r = 0`, distinct nodes at one position included): a coincident-only correction, one that subtracts
  the node-rule term of every other near pair (as [`dt_node_rule_block`](@ref), [`sctl_gl_corrections`](@ref) and
  `near_corrections` of the built-in quadratures under SCTL's far field do), pairs with them safely;
- `FMM3DFarField`'s operator (`far_field_operator`, unmatched): for the sources the FMM evaluates it omits the node-rule
  term for the pairs closer than about 2^-51 × the largest extent of the nodes, and decides the pairs in the band
  [2^-54, 2^-48] × that extent either way; the sources of its `close` set are summed directly and omit it only at zero
  separation. A correction for it must have no near pair of an FMM-evaluated source in that band, and omit the
  node-rule term for those below it (as `laplace3d_DT_tensor_corrections`' legacy cutoff does, warning about the
  band), and only at zero separation for a `close` source.

The built-in quadratures (`GCQNearQuad`, `PlanarProductNearQuad`, `SCTLNearCorrection`) need none of this:
`dielectric_operator` builds their far operator and their correction together, under one pair decision
(`node_rule_policy`; FMM3D's operator matched).
"""
abstract type NearQuadrature end

"""
    near_corrections(q::NearQuadrature, interface) -> SparseMatrixCSC
    near_corrections(q::NearQuadrature, interface, sources) -> SparseMatrixCSC

The sparse near correction `C` of `q` (see [`NearQuadrature`](@ref)). With `sources` (panel indices) only the
columns of those source panels, the others zero: what a combination of quadratures asks for. The default computes
all columns and drops the others; a quadrature that can do less work implements the three-argument method (as
[`GCQNearQuad`](@ref) and [`SCTLNearCorrection`](@ref) do).
"""
function near_corrections end

near_corrections(q::NearQuadrature, interface::DielectricInterface, sources::AbstractVector{<:Integer}) =
    _keep_source_columns(near_corrections(q, interface), interface, sources)

# zero all columns but those of the panels `sources`
function _keep_source_columns(C::SparseMatrixCSC, interface::DielectricInterface, sources)
    offs = cumsum([0; [num_points(p) for p in interface.panels]])
    keep = falses(size(C, 2))
    for k in sources
        keep[offs[k]+1:offs[k+1]] .= true
    end
    I, J, V = findnz(C)
    m = keep[J]
    return sparse(I[m], J[m], V[m], size(C)...)
end

"""
    GCQNearQuad(; quad_tol = 1e-12, η_gcq = 2.0, reuse = true, gcq_far = :max, gl = :sctl, admission = :tensor,
                assume_flat = false, η_leaf = 1.0, max_depth = 120)

Near corrections of GCQ interfaces, `TensorPanel` and `CurvedPanel` ones: DielectricBIE's product integration for
the GCQ edge and corner panels, in Julia, and SCTL's quadrature ([`sctl_gl_corrections`](@ref) at `quad_tol`) for the
Gauss-Legendre × Gauss-Legendre panels ([`is_gl_panel`](@ref); `gl = :sctl`), or the same product integration for
them too (`gl = :product`). `η_gcq`, `reuse` and `gcq_far`
concern the product-integrated panels.

- `TensorPanel`s: the one near builder (`DielectricBIE._near_panel_blocks`; `near_corrections` keeps every entry of
  its blocks, `dielectric_operator` takes them as a `BlockCorrection`). A pair is near when `DielectricBIE.gcq_near`
  says so at `quad_tol` (`admission = :tensor`); `gcq_far = :direction` measures the near distance of edge panels
  against their GCQ direction instead of their larger side; `reuse` shares the rows of congruent pairs (the guarded
  reuse of `solver/product_near.jl`); targets on a source panel's plane get no row (Dᵀ vanishes there). The rows are
  the near traversal's: a box of a panel is a leaf once the target is (1 + 2 `η_leaf`) circumradii from it, or after
  `max_depth` halvings. The node rule is subtracted under the far field's pair decision (`node_rule_policy`).
- `CurvedPanel`s with `admission = :planar`: the same builder with the planar rule (a target within `η_gcq` × a
  panel's diameter of one of its nodes; a target in a panel's plane with a parallel normal gets a zero Dᵀ row), flat
  panels only (polyhedron panels; any flat callable map with `assume_flat = true`): `PlanarProductNearQuad`'s
  configuration.
- `CurvedPanel`s (GCQ rule in u, the edge at u = 0): the rows of [`DielectricBIE.gcq_curved_row`](@ref) on the
  panel's exact map minus the node rule. A target is near a GCQ panel when it lies within `η_gcq` × L of one of its
  nodes, L the panel's larger mean chord (across u or across v; with `gcq_far = :direction` the one across u), and the
  panel's own nodes always are: they get its on-surface rows. A curved GCQ rule must have no node in its weighted
  edge segment [0, 2^-K] (else an `ArgumentError`, before any row is computed); graded grids, the default, guarantee
  it. Dᵀ rows of near-tangent targets (nodes of neighbouring panels of the same smooth surface) and of targets across
  the rim have a floor from the rounding of the mesh's Float64 node positions, not from the quadrature: on the lens,
  1.7e-11 (n_quad 8) to 1.7e-10 (n_quad 12) of max|row|, and about 1.9e-9 at ~5e-7 × the diameter across the rim.
  `quad_tol` goes to the GL×GL panels only, and `reuse` is ignored. The GL×GL panels are SCTL elements of their own
  order, whose geometry is SCTL's interpolant of the map (see [`sctl_gl_corrections`](@ref)). (Task 5.2 moves them to
  the builder.)

`gcq_far` other than `:max` and `:direction`, `gl` other than `:sctl` and `:product`, `admission` other than `:tensor`
and `:planar`, `quad_tol` or `η_gcq` not positive, `η_leaf` < 0 and `max_depth` < 0 are `ArgumentError`s.
"""
struct GCQNearQuad <: NearQuadrature
    quad_tol::Float64
    η_gcq::Float64
    reuse::Bool
    gcq_far::Symbol
    gl::Symbol
    admission::Symbol
    assume_flat::Bool
    η_leaf::Float64
    max_depth::Int
end

function GCQNearQuad(; quad_tol::Real = 1e-12, η_gcq::Real = 2.0, reuse::Bool = true, gcq_far::Symbol = :max,
                     gl::Symbol = :sctl, admission::Symbol = :tensor, assume_flat::Bool = false, η_leaf::Real = 1.0,
                     max_depth::Integer = 120)
    _check_gcq_far(gcq_far); _check_admission(admission)
    gl in (:sctl, :product) || throw(ArgumentError("GCQNearQuad: gl must be :sctl or :product, got :$gl"))
    quad_tol > 0 && η_gcq > 0 || throw(ArgumentError("GCQNearQuad: quad_tol and η_gcq must be positive"))
    η_leaf >= 0 || throw(ArgumentError("GCQNearQuad: η_leaf must be ≥ 0, got $η_leaf"))
    max_depth >= 0 || throw(ArgumentError("GCQNearQuad: max_depth must be ≥ 0, got $max_depth"))
    return GCQNearQuad(Float64(quad_tol), Float64(η_gcq), reuse, gcq_far, gl, admission, assume_flat, Float64(η_leaf),
                       Int(max_depth))
end

# GCQNearQuad's near correction of CurvedPanel interfaces under admission = :tensor: the curved engine (gcq_curved_row)
# for the GCQ panels, SCTL's for the GL×GL ones (Task 5.2 moves them to the builder), the node rule subtracted under
# `policy` (the far sum's) in both
function _gcq_curved_near_corrections(q::GCQNearQuad, interface::DielectricInterface{<:CurvedPanel},
                                      sources::AbstractVector{<:Integer}; policy::_NodeRulePolicy)
    ps = interface.panels
    gcq = filter(k -> !is_gl_panel(ps[k]), unique(sources))
    foreach(k -> _gcq_check_vrule(ps[k], "GCQNearQuad"), gcq)          # (own nodes are targets on the panel)
    # and none of them in a weighted edge segment (the smallest u-node decides): a plain ArgumentError here, before the
    # threaded rows
    foreach(k -> _gcq_check_edge_segment(ps[k].ru, minimum(ps[k].ru.x), "GCQNearQuad",
                                         "the smallest u-node of panel $k"), gcq)
    # the GL×GL source panels: SCTL (first, so that a missing SCTL fails before the GCQ rows are computed)
    gl = intersect(findall(is_gl_panel, ps), sources)
    n = num_points(interface)
    Cgl = nothing
    if !isempty(gl)
        X, Nrm = _node_coords(interface)
        tsl, blocks = _sctl_gl_blocks(interface, gl, :dt, X, Nrm, _node_owners(interface); tol = q.quad_tol, policy)
        Cgl = _blocks_to_csc(n, n, tsl, panel_column_ranges(interface), blocks; keep_zeros = true)
    end
    isempty(gcq) && return Cgl === nothing ? spzeros(n, n) : Cgl
    C = _gcq_curved_corrections(interface, gcq; η_gcq = q.η_gcq, gcq_far = q.gcq_far, policy)
    return Cgl === nothing ? C : _add_corrections(C, Cgl)
end

# The columns of the curved GCQ panels `gcq` (panel indices) of GCQNearQuad: per panel P, gcq_curved_row's Dᵀ rows
# minus the node rule under `policy` (_sub_node_rule!; rcut = 0: dt_node_rule_block's, bit for bit) for its near
# targets (_gcq_curved_nearest) and its own nodes. Its own nodes are targets on the panel (`on`, their parameters);
# another panel's node is taken into P's frame from its own, (anchor_t - anchor_P) + lpoint_t, never by subtracting
# absolute positions.
function _gcq_curved_corrections(interface::DielectricInterface{<:CurvedPanel}, gcq; η_gcq::Real, gcq_far::Symbol,
                                 policy::_NodeRulePolicy)
    ps = interface.panels
    n = num_points(interface)
    offs = cumsum([0; num_points.(ps)])
    owner = zeros(Int, n); loc = zeros(Int, n)
    for (k, P) in enumerate(ps), i in 1:num_points(P)
        owner[offs[k] + i] = k; loc[offs[k] + i] = i
    end
    X0, N0 = _interface_targets_normals(interface)
    X = Matrix{Float64}(X0); Nrm = Matrix{Float64}(N0)      # (new names: closures capture X and Nrm, unboxed)
    tree = KDTree(X)
    return _gcq_curved_assemble(ps, gcq, n) do k
        P = ps[k]; nv = length(P.rv.x)
        R = _gcq_curved_radius(P, η_gcq, gcq_far)
        cand, dmin = _gcq_curved_nearest(P, X, tree, R)
        ts = sort!([t for (i, t) in enumerate(cand) if owner[t] == k || dmin[i] <= R])
        rows = _gcq_curved_rows(P, length(ts)) do r, ws
            t = ts[r]; j = loc[t]; nt = (Nrm[1, t], Nrm[2, t], Nrm[3, t])
            if owner[t] == k                                        # P's own node (a, b)
                a, b = (j - 1) ÷ nv + 1, (j - 1) % nv + 1
                return gcq_curved_row(:dt, P, P.lpoints[j]; n = nt, on = (P.ru.x[a], P.rv.x[b]), ws)
            end
            Pt = ps[owner[t]]
            return gcq_curved_row(:dt, P, (Pt.anchor .- P.anchor) .+ Pt.lpoints[j]; n = nt, ws)
        end
        (ts, _sub_node_rule!(rows, P.points, P.weights, ts, X, Nrm, :dt, policy))
    end
end

# The near radius of the curved GCQ panel P: η_gcq × L, L its larger mean chord (across u or across v), or with
# gcq_far = :direction the one across u
function _gcq_curved_radius(P::CurvedPanel, η_gcq::Real, gcq_far::Symbol)
    su, sv = _mean_chords((u, v) -> curved_lpoint(P, u, v))
    return η_gcq * (gcq_far === :max ? max(su, sv) : su)
end

# The candidate targets (columns of X, `tree` its KD tree) for the targets within `rad` of a node of P: those within rad
# of the ball around P's nodes, with their distances to P's nearest node (a target is near P when that is ≤ the radius
# of _gcq_curved_radius)
function _gcq_curved_nearest(P::CurvedPanel, X::Matrix{Float64}, tree, rad::Real)
    Y = reduce(hcat, [collect(y) for y in P.points])
    c = vec(sum(Y; dims = 2)) ./ size(Y, 2)
    cand = inrange(tree, c, maximum(norm(Y[:, j] .- c) for j in axes(Y, 2)) + rad)
    _, dmin = isempty(cand) ? (Int[], Float64[]) : nn(KDTree(Y), X[:, cand])
    return cand, dmin
end

# The m rows of the curved GCQ panel P, row r = f(r, ws), over tasks: an edge panel has a large share of all targets
# near it, and its own rows next to the edge cost the most, so the rows are dealt to the tasks in turn rather than in
# blocks. Each task has its own workspace ws (P's tables and row buffers: not thread-safe, and built from P)
function _gcq_curved_rows(f::F, P::CurvedPanel, m::Int) where F
    rows = Matrix{Float64}(undef, m, num_points(P))
    nch = min(Threads.nthreads(), m)
    @sync for ch in 1:nch
        Threads.@spawn begin
            ws = _GCQCurvedWS(P)
            for r in ch:nch:m
                rows[r, :] .= f(r, ws)
            end
        end
    end
    return rows
end

# The m × N sparse correction with the column blocks block(k) = (ts, B) of the curved GCQ panels `gcq` (B: the rows of
# the targets ts over panel k's nodes), threaded over the panels; the rules' near tables (cached) are built first
function _gcq_curved_assemble(block::F, ps, gcq, m::Int) where F
    offs = cumsum([0; num_points.(ps)])
    foreach(k -> (_tensor_near_tables(ps[k].ru); _tensor_near_tables(ps[k].rv)), gcq)
    blocks = Vector{Tuple{Vector{Int}, Matrix{Float64}}}(undef, length(ps))
    _blas_single() do
        Threads.@threads :dynamic for k in gcq
            blocks[k] = block(k)
        end
    end
    I = Int[]; J = Int[]; V = Float64[]
    for k in gcq
        ts, B = blocks[k]
        for j in axes(B, 2), (r, t) in enumerate(ts)
            push!(I, t); push!(J, offs[k] + j); push!(V, B[r, j])
        end
    end
    return sparse(I, J, V, m, offs[end])
end

"""
    SCTLNearQuad(; tol = nothing)

SCTL's singular and near-singular quadrature (`QuadElemList`, `BoundaryIntegralOp`) for `FlatPanel` interfaces with
`n_quad` in 4, 8, 12, 16, 20. It replaces the whole `D^T_nodes + C` by SCTL's operator, so it only combines with
[`SCTLFarField`](@ref); `tol` (default: the far-field tolerance) is the target accuracy (SCTL's operator gets
`tol / 100`, as its FMM loses about two digits).
"""
Base.@kwdef struct SCTLNearQuad <: NearQuadrature
    tol::Union{Nothing, Float64} = nothing
end

near_corrections(::SCTLNearQuad, interface) =
    error("SCTLNearQuad is SCTL's whole operator; use it with far = SCTLFarField()")

"""
    SCTLNearCorrection(; tol = 1e-10)

SCTL's near correction as a sparse matrix, for interfaces of Gauss-Legendre × Gauss-Legendre panels
([`is_gl_panel`](@ref): `FlatPanel`s of any `n_quad` up to 20, GL `TensorPanel`s, GL `CurvedPanel`s with 4, 8, 12, 16
or 20 nodes per direction): [`sctl_gl_corrections`](@ref)`(interface, panels; tol)`, SCTL's near test and singular /
near-singular quadrature, each panel one SCTL element (a proxy element of the next SCTL order when its node count is
not one), minus the node rule. A GCQ panel throws an `ArgumentError`. The default for `FlatPanel` interfaces; unlike
[`SCTLNearQuad`](@ref) it combines with any far field (`FMM3DFarField` too): in `dielectric_operator` its blocks omit
the node-rule term for exactly the pairs the far operator omits it for (`node_rule_policy`; FMM3D's operator matched,
as for `GCQNearQuad`), `near_corrections` subtracts it for every pair but coincident ones.
"""
Base.@kwdef struct SCTLNearCorrection <: NearQuadrature
    tol::Float64 = 1e-10
end

"""
    sctl_near_list(interface; tol = 1e-10, radius = nothing, targets = nothing) -> SCTL.NearList

SCTL's near classification of the panels of `interface`: target `t` is near panel `k` if it lies within the radius
of one of the panel's nodes (SCTL's octree search). `SCTL.near_targets(nl, k)` lists them; targets default to the
interface nodes (indices in node order).

`radius` is one radius per node (a vector), or one for all (a number), so any panel type works (e.g. `TensorPanel`).
Without it, `FlatPanel` interfaces get SCTL's radius at accuracy `tol`: the distance at which the panel's
Gauss-Legendre node rule reaches `tol` (Bernstein ellipse).

With [`dt_node_rule_block`](@ref) and `SCTL.assemble_near_correction` this is the scaffolding of a near quadrature
written in Julia (see the guide).
"""
function sctl_near_list end

"""
    dt_node_rule_block(interface, k, targets) -> Matrix
    dt_node_rule_block(interface, k, Xt, Nt) -> Matrix

The node-rule `Dᵀ` from the nodes of panel `k` to targets (`length(targets) × num_points(panel k)`):
`w_j n_t·(x_t - y_j) / (4π |x_t - y_j|³)`, zero where `x_t = y_j`. `targets` are interface node indices (their
positions and normals), or give positions `Xt` and normals `Nt` (`3 × m`). This is what the far field contributes
for these pairs; a near correction is (accurate block) − (this block).
"""
function dt_node_rule_block(interface::DielectricInterface, k::Integer, Xt::AbstractMatrix, Nt::AbstractMatrix)
    p = interface.panels[k]
    size(Xt, 1) == 3 && size(Nt) == size(Xt) || throw(DimensionMismatch("Xt and Nt must be 3 × m"))
    B = zeros(size(Xt, 2), num_points(p))
    for j in 1:num_points(p), t in axes(Xt, 2)
        y = p.points[j]
        d1, d2, d3 = Xt[1, t] - y[1], Xt[2, t] - y[2], Xt[3, t] - y[3]
        r2 = d1^2 + d2^2 + d3^2
        r2 == 0 && continue
        B[t, j] = p.weights[j] * (Nt[1, t] * d1 + Nt[2, t] * d2 + Nt[3, t] * d3) / (4π * r2 * sqrt(r2))
    end
    return B
end

function dt_node_rule_block(interface::DielectricInterface, k::Integer, targets::AbstractVector{<:Integer})
    X, Nrm = _interface_targets_normals(interface)
    return dt_node_rule_block(interface, k, X[:, targets], Nrm[:, targets])
end

"""
    sctl_gl_corrections(interface, sources; tol, kernel = :DT) -> SparseMatrixCSC{Float64, Int}

SCTL's near correction of the GL×GL panels `sources` (panel indices, [`is_gl_panel`](@ref)): the `N × N` matrix,
rows = interface nodes, nonzero only in the columns of `sources`, of (SCTL's accurate block) − (DielectricBIE's node
rule) for every target near a source panel. `kernel = :DT` is `Dᵀ` (`w_j n_i·(x_i − y_j) / (4π r³)`, the node rule
[`dt_node_rule_block`](@ref)); `kernel = :D` the double layer with the sign of `laplace3d_D_fmm3d`
(`w_j n_j·(y_j − x_i) / (4π r³)`). Added to the node rule (the far field) it gives the accurate operator.

Each source panel is one SCTL element (`QuadElemList`) over its parameter square, with the panel's map:
- order `n`, the panel's node count per direction, when `n` is one of SCTL's orders 4, 8, 12, 16, 20 (the same in u
  and v): its nodes are the panel's (checked to 1e-13 of the panel's size). An interface node of such a panel is
  passed to SCTL with the element node's exact coordinates, so that it gets SCTL's Duffy self row;
- otherwise (`FlatPanel`, `TensorPanel`) a proxy element of the next SCTL order, the density interpolated from the
  panel's nodes (exact: it is a polynomial of lower degree). A `CurvedPanel` must have an SCTL order.
The element's geometry is SCTL's order-`p` interpolant of the map, which bounds the accuracy on curved panels (unit
sphere, 40 panels: `Dᵀ1` off by 2e-4 at `n = 8`, 5e-9 at 16, 9e-12 at 20). A target is near a panel within the
near radius at `tol` of the panel's own node rule, which the far field sums: SCTL's (`far_field_nodes`) when the
element is the panel; for a proxy, SCTL's formula (the accuracy ellipse of the panel's `n`-point rule, at the proxy's
nodes) evaluated in Julia. On a flat panel, `Dᵀ` vanishes for targets in its plane with its normal and `D` for all
targets in its plane: those rows are zero.

Throws an `ArgumentError` for a non-GL panel in `sources`, a GL panel above [`GL_MAX_ASPECT`](@ref)
([`check_gl_aspect`](@ref)), a `CurvedPanel` whose node counts differ in u and v or are not an SCTL order (or whose
nodes are not SCTL's), and more than 20 nodes per direction.
"""
function sctl_gl_corrections end

"""
    sctl_gl_potential_corrections(interface, sources, targets; tol) -> SparseMatrixCSC{Float64, Int}

SCTL's near correction of the single-layer potential `∫ σ(y) / (4π |x − y|) dS_y` of the GL×GL panels `sources` at
the points `targets` (`3 × Nt`): the `Nt × N` matrix of (SCTL's accurate block) − (the node rule
`w_j / (4π |x − y_j|)`, zero where `x = y_j`), nonzero only in the columns of `sources`. Elements, proxies and near
radii as for [`sctl_gl_corrections`](@ref); a target within max(1e-13 × a panel's size, 2^-48 × the extent or
magnitude of the nodes' coordinates) of a node of a non-proxied panel lies on it (the potentials' snapping): it is
passed to that panel's element with the element's node coordinates and gets SCTL's Duffy self row (each element its
own copy of a coordinate shared by panels), while the node rule is formed at the target as given. A target on a node
of a proxied panel throws an `ArgumentError` (SCTL has no self row there), as do the cases listed for
`sctl_gl_corrections`.
"""
function sctl_gl_potential_corrections end

"""
    CorrectionMatrix(C)

A precomputed near correction `C` (sparse `N × N`), e.g. from a quadrature computed elsewhere. It is added to the far
evaluator as it is: `C` must omit the node-rule term for exactly the pairs that evaluator omits it for (see
[`NearQuadrature`](@ref)).
"""
struct CorrectionMatrix <: NearQuadrature
    C::SparseMatrixCSC{Float64, Int}
end
CorrectionMatrix(C::AbstractMatrix) = CorrectionMatrix(SparseMatrixCSC{Float64, Int}(C))

function near_corrections(q::CorrectionMatrix, interface::DielectricInterface)
    n = num_points(interface)
    size(q.C) == (n, n) || throw(DimensionMismatch("correction matrix is $(size(q.C)), interface has $n nodes"))
    return q.C
end

"""
    FunctionNearQuad(f)

Near correction computed by `f(interface)` (returning a sparse `N × N` matrix). It is added to the far evaluator as
it is: the matrix must omit the node-rule term for exactly the pairs that evaluator omits it for (see
[`NearQuadrature`](@ref)).
"""
struct FunctionNearQuad{F} <: NearQuadrature
    f::F
end

near_corrections(q::FunctionNearQuad, interface::DielectricInterface) =
    near_corrections(CorrectionMatrix(q.f(interface)), interface)

# `near` may also be given as a matrix or a function
_near_quadrature(q::NearQuadrature) = q
_near_quadrature(C::AbstractMatrix) = CorrectionMatrix(C)
_near_quadrature(f::Function) = FunctionNearQuad(f)

"""
    default_near_quadrature(interface) -> NearQuadrature

[`SCTLNearCorrection`](@ref)`()` for `FlatPanel` interfaces, [`GCQNearQuad`](@ref)`()` for `TensorPanel` and
`CurvedPanel` ones: the GCQ panels' rows in Julia, the Gauss-Legendre × Gauss-Legendre panels' corrections SCTL's
([`sctl_gl_corrections`](@ref), at `quad_tol = 1e-12` under `GCQNearQuad()`).
"""
default_near_quadrature(::DielectricInterface{<:FlatPanel}) = SCTLNearCorrection()
default_near_quadrature(::DielectricInterface{<:TensorPanel}) = GCQNearQuad()
default_near_quadrature(::DielectricInterface{<:CurvedPanel}) = GCQNearQuad()

"""
    default_far_field() -> FarField

`SCTLFarField()` (PVFMM, tol 1e-10).
"""
default_far_field() = SCTLFarField()

# The two operator parts (far-field evaluator, correction or `nothing`); a backend that computes the whole D^T
# (SCTL's operator for SCTLNearQuad) overrides this for its (far, near) pair, and the built-in quadratures build a
# matched pair. A self-defined correction is paired with the evaluator as it is: it carries no pair decision, and its
# caller matches it to the evaluator's (NearQuadrature's docstring).
_dt_parts(far::FarField, near::NearQuadrature, interface) =
    (far_field_operator(far, interface), near_corrections(near, interface))

# ---------------------------------------------------------------------------------------------------------------
# operator
# ---------------------------------------------------------------------------------------------------------------

"""
    DielectricOperator

`A = τ I + D^T_nodes + C` of [`dielectric_operator`](@ref); `A * x`, `A * X`, `mul!(y, A, x)` and `mul!(Y, A, X)`
work for a vector or an `N × K` block, so it serves `Krylov.gmres` and `Krylov.block_gmres` (batch mode).
"""
struct DielectricOperator{F}
    far::F
    corrections::Union{Nothing, BlockCorrection{Float64}}   # per-panel dense blocks
    diag::Vector{Float64}
    n::Int
end

"""
    dielectric_operator(interface; far = default_far_field(), near = default_near_quadrature(interface))

The dielectric BIE operator `τ I + D^T` of `interface` from a far-field backend ([`FarField`](@ref)) and a near
quadrature ([`NearQuadrature`](@ref), or a sparse correction matrix, or a function `interface -> C`). A built-in
quadrature is built with its far operator under one pair decision; a self-defined correction is added to the far
evaluator as it is, and must omit the node-rule term for exactly the pairs that evaluator omits it for (see
[`NearQuadrature`](@ref)).
Examples:

```julia
A = dielectric_operator(interface)                                     # default far field and near quadrature
A = dielectric_operator(interface; far = FMM3DFarField(1e-12; close = 1e-4))    # FMM3D
A = dielectric_operator(interface; far = SCTLFarField(), near = SCTLNearQuad())  # all SCTL (FlatPanel)
A = dielectric_operator(gcq_interface; far = SCTLFarField(), near = GCQNearQuad(quad_tol = 1e-12))
A = dielectric_operator(gcq_interface; near = MyQuad(...))             # a self-defined quadrature
```
"""
function dielectric_operator(interface::DielectricInterface;
                             far::FarField = default_far_field(), near = default_near_quadrature(interface))
    F, C = _dt_parts(far, _near_quadrature(near), interface)
    C === nothing || (C = BlockCorrection(C, interface))
    diag = reduce(vcat, [fill(dielectric_tau(interface.eps_in[i], interface.eps_out[i]), num_points(p))
                         for (i, p) in enumerate(interface.panels)])
    return DielectricOperator(F, C, diag, length(diag))
end

Base.size(op::DielectricOperator) = (op.n, op.n)
Base.size(op::DielectricOperator, d::Integer) = d <= 2 ? op.n : 1
Base.eltype(::DielectricOperator) = Float64

function LinearAlgebra.mul!(Y::AbstractMatrix, op::DielectricOperator, X::AbstractMatrix)
    size(X, 1) == op.n && size(Y) == size(X) || throw(DimensionMismatch())
    apply_far!(Y, op.far, X)
    op.corrections === nothing || mul!(Y, op.corrections, X, true, true)
    Y .+= op.diag .* X
    return Y
end

LinearAlgebra.mul!(y::AbstractVector, op::DielectricOperator, x::AbstractVector) =
    (mul!(reshape(y, op.n, 1), op, reshape(x, op.n, 1)); y)
Base.:*(op::DielectricOperator, X::AbstractMatrix) = mul!(Matrix{Float64}(undef, op.n, size(X, 2)), op, X)
Base.:*(op::DielectricOperator, x::AbstractVector) = mul!(Vector{Float64}(undef, op.n), op, x)

# ---------------------------------------------------------------------------------------------------------------
# off-surface potential
# ---------------------------------------------------------------------------------------------------------------

"""
    PotentialEvaluator

How the single-layer potential `u(x) = ∫ G(x - y) σ(y) dS_y` of a solved density is evaluated at targets off (or
near) the interface: [`potential_operator`](@ref)`(ev, interface, targets)` returns a `LinearMap` `P` (`Nt × N`),
applied to one density at a time (`P * σ`). Available: [`SCTLPotential`](@ref) (the default of
`evaluate_batch_potential`, `four_index_matrix` and the campaign's eval phase) for Gauss-Legendre × Gauss-Legendre
interfaces, and [`GCQPotential`](@ref) for `TensorPanel` and `CurvedPanel` (GCQ) interfaces, off and on the surface.
"""
abstract type PotentialEvaluator end

"""
    SCTLPotential(; tol = 1e-10)

SCTL's `BoundaryIntegralOp` for the Laplace single layer with the targets set: SCTL's near test (per-node Bernstein
radius at `tol`), its near-singular rule (each target's closest point on the panel, dyadic refinement toward it) and
PVFMM for the far field, the octree kept for all densities. Accurate to about `tol` at any distance from the surface,
except for rounding: the near correction cancels the node rule's term of the nearest node, which for a target at
distance `d` from a node costs about `1e-16 × (node spacing) / d` (1e-9 at `d = 5e-9`). Gauss-Legendre ×
Gauss-Legendre panels ([`is_gl_panel`](@ref): `FlatPanel`s of any `n_quad` ≤ 20, GL `TensorPanel`s and
`CurvedPanel`s): each is a proxy SCTL element of order 4, 8, 12, 16 or 20 with the panel's geometry, the density
interpolated to its nodes (exact); an interface with GCQ edge or corner panels is an `ArgumentError` (use
[`GCQPotential`](@ref)). On the surface: a target within max(1e-13 × the panel's size, 2^-48 × the extent of the
nodes) of a node of a panel with 4, 8, 12, 16 or 20 nodes per direction (its own element) is moved onto the
element's node, where SCTL's row is the Duffy self row; elsewhere, the proxies' nodes included, the near-singular rule
(the single layer is continuous). One `potential_operator` map may be applied by several tasks at once: its
applications run one at a time (SCTL's operator keeps its state). The default evaluator of `evaluate_batch_potential`,
`four_index_matrix` (both with `tol = lhs_tol`) and the campaign's eval phase.
"""
Base.@kwdef struct SCTLPotential <: PotentialEvaluator
    tol::Float64 = 1e-10
end

"""
    potential_operator(ev::PotentialEvaluator, interface, targets) -> P

The single-layer potential operator at targets off or on the surface (as each evaluator allows), a `LinearMap` of
size `size(targets, 2) × num_points(interface)`, for densities in the interface's node order: `P * σ` (for a block
apply it per column; `P * Σ` is a lazy map).
"""
function potential_operator end

"""
    GCQPotential(; quad_tol = 1e-12, η_gcq = 2.0, gcq_far = :max, gl = :sctl, far = FMM3DFarField(1e-12), scope = :all,
                 admission = :tensor, assume_flat = false)

Single-layer potential for `TensorPanel` and `CurvedPanel` (GCQ) interfaces, off and on the surface, accurate near
edges and corners: the node rule over all nodes by the far field `far` ([`FMM3DFarField`](@ref),
[`SCTLFarField`](@ref), or `:direct`, the direct node sum), plus near corrections, (accurate row) − (node rule), built
together under one pair decision (`DielectricBIE.node_rule_policy`; FMM3D's far sum matched: its sources with a target
closer than 2^-48 × the extent of nodes and targets summed directly, the pairs below 2^-54 × it skipped on both sides,
as the coincident ones always are).

- Snapping (`scope`): a target within max(1e-13 × a panel's size, 2^-48 × the extent or magnitude of the nodes'
  coordinates) of one of its nodes is moved onto the node first, so that the far field, the corrections and the node
  rule skip the same pairs. The radius is the mesh's, so where a target is moved, what it owns and its near correction
  (its rows, each contracted alone) do not depend on the other targets; FMM3D's matched far sum does, at the level of
  FMM3D's error (its cutoff and the sources it sums directly come from the box of the nodes and all targets).
  `scope = :all`: onto the nodes of every panel; `:gl`: of the Gauss-Legendre × Gauss-Legendre panels only
  (`potential_tensor`'s); `:none`: no target is moved (the planar probes). Under every scope a target on a node owns
  every node at that coordinate (several panels, or nodes of one panel that round to one coordinate: each panel's row
  once, every coincident term skipped).
- `TensorPanel`s (`admission = :tensor`) and flat `CurvedPanel`s (polyhedron panels; any flat callable map with
  `assume_flat = true`) under `admission = :planar`: the one near builder (`DielectricBIE.near_potential_blocks`), the
  near traversal's rows for every (panel, target) pair that `DielectricBIE.gcq_near` calls near at `quad_tol` (`η_gcq`,
  `gcq_far` as for [`GCQNearQuad`](@ref); the planar admission: within `η_gcq` × a panel's diameter of one of its nodes).
  A target on a node gets its panel's self row (a Duffy rectangle in the node's fine cell plus the traversal of the
  rest). A target on a `TensorPanel` but on no node, to the rounding of coordinates (its height above the panel's
  plane within that floor), gets the panel's row at its foot; any other target keeps its height, however
  small (at a weighted edge the single layer changes like δ^(1 + p) with the height δ: 2e-9 of the potential at
  δ = 8e-14 by a u^-1/3 edge). On the panel: the same Duffy rectangle around it, also at a positive parameter inside a
  weighted edge segment; at the segment's endpoint (u = 0 of a GCQ rule, or a GCQ × GCQ vertex) the traversal to its
  depth cap, where the density's factor u^p (v^q) is integrable against 1/r only for p > -1 (p + q > -1 at a vertex):
  an `ArgumentError` otherwise. On a polyhedron panel such a target is resolved by the traversal
  (`planar_slp_potential`).
  The Gauss-Legendre × Gauss-Legendre panels: SCTL's corrections (`gl = :sctl`: SCTL's Duffy self
  row at a target on a node, each panel's element given its own copy of the node, an `ArgumentError` on a node of a
  panel whose `n_quad` is not an SCTL order) or the traversal (`gl = :product`).
- `CurvedPanel`s under `admission = :tensor` (GCQ rule in u, the edge at u = 0; its own snapping, onto every panel's
  nodes within max(1e-13 × a panel's size, 2^-48 × the extent of nodes and targets), for its FMM3D far sum's sake): the
  GCQ panels' rows are
  [`DielectricBIE.gcq_curved_row`](@ref)'s on the panel's exact map, for the targets within `η_gcq` × L of one of a
  panel's nodes (L and `gcq_far` as for [`GCQNearQuad`](@ref)) and those on it. A target lies on a GCQ panel within
  max(1e-13 × the panel's diameter, 2^-48 × the extent of nodes and targets) of its closest point there: it gets the
  panel's on-surface row at those parameters (the Duffy region around it), from every panel it lies on (a boundary
  shared by panels). A target on a GCQ panel in its weighted edge segment [0, 2^-K] (`ru.pw ≠ 0`; the edge u = 0
  included) is an `ArgumentError`, raised before any row is computed. `gl = :sctl` and `scope = :all` only; FMM3D's far
  sum unmatched (the curved engine's, until it moves to the builder), and with `close = 0` only (an `ArgumentError`
  otherwise: its far sum would ignore it).

One `potential_operator` map may be applied by several tasks at once: its applications run one at a time.

A target off the surface near a node, but outside the snap radius, loses accuracy through the FMM far field, whose
term of the node is off by ~3e-18 · wσ / δ² at distance δ (w the node's weight, σ the density there: ~1e-5 of the
potential at 1e-6 of a panel's size from a node of a unit box, 1e-11 at 1e-3), and through the cancellation of that
term between the far sum and the correction (~1e-16 wσ / δ); the direct sum (`far = :direct`), and FMM3D with `close`
(`FMM3DFarField(tol; close)`: the nodes with a target closer than `close` summed directly), have the second only. `quad_tol` or `η_gcq` not positive, and `gcq_far`, `gl`, `far`, `scope` or `admission` other than
listed, are `ArgumentError`s.
"""
struct GCQPotential{F} <: PotentialEvaluator
    quad_tol::Float64
    η_gcq::Float64
    gcq_far::Symbol
    gl::Symbol
    far::F
    scope::Symbol
    admission::Symbol
    assume_flat::Bool
end

function GCQPotential(; quad_tol::Real = 1e-12, η_gcq::Real = 2.0, gcq_far::Symbol = :max, gl::Symbol = :sctl,
                      far = FMM3DFarField(1e-12), scope::Symbol = :all, admission::Symbol = :tensor,
                      assume_flat::Bool = false)
    _check_gcq_far(gcq_far); _check_admission(admission)
    quad_tol > 0 && η_gcq > 0 || throw(ArgumentError("GCQPotential: quad_tol and η_gcq must be positive"))
    gl in (:sctl, :product) || throw(ArgumentError("GCQPotential: gl must be :sctl or :product, got :$gl"))
    scope in (:all, :gl, :none) || throw(ArgumentError("GCQPotential: scope must be :all, :gl or :none, got :$scope"))
    far isa FarField || far === :direct ||
        throw(ArgumentError("GCQPotential: far must be a FarField or :direct, got $(repr(far))"))
    return GCQPotential(Float64(quad_tol), Float64(η_gcq), gcq_far, gl, far, scope, admission, assume_flat)
end

# node-rule single-layer potential from the interface nodes to the targets (Nt × N LinearMap), unmatched (the curved
# engine's GCQPotential): FMM3D's lfmm3d, SCTL's PVFMM (ParticleFMM, its tree built once), or the direct sum
_pottrg_far(far::FMM3DFarField, interface::DielectricInterface, targets::AbstractMatrix) =
    laplace3d_pottrg_fmm3d(interface, Matrix{Float64}(targets), far.tol)
function _pottrg_far(far::SCTLFarField, interface::DielectricInterface, targets::AbstractMatrix)
    X, _ = _interface_targets_normals(interface)
    w = Vector{Float64}(all_weights(interface))
    nt = size(targets, 2); n = length(w)
    fmm = ParticleFMM(Laplace3D_FxU(); digits = _digits(far.tol))
    set_sources!(fmm, X); set_targets!(fmm, Matrix{Float64}(targets))
    F = Matrix{Float64}(undef, 1, n); U = Matrix{Float64}(undef, 1, nt)
    return LinearMap{Float64}(nt, n) do σ
        F[1, :] .= w .* σ
        set_density!(fmm, F)
        vec(copy(fmm_evaluate!(U, fmm)))
    end
end
_pottrg_far(far::Symbol, interface::DielectricInterface, targets::AbstractMatrix) =
    first(_matched_pottrg_far(far, interface, targets))

"""
    _matched_pottrg_far(far, interface, X) -> (F, policy)

The node-rule single layer Σ_j w_j σ_j / (4π |x − y_j|) from the interface's nodes to the targets X (3 × m, the
snapped coordinates of a potential build) as a LinearMap F, and its pair decision (`_NodeRulePolicy`), built together
[R3-3, R5-2]: the blocks the caller pairs with F subtract the node rule under that policy.
- `:direct`: the direct sum (`_pn_direct_slp`), the coincident pairs skipped: rcut = 0;
- `SCTLFarField`: SCTL's PVFMM (its close pairs exact with `SCTL.has_feature(:EXACT_NEAR)`), coincident pairs skipped:
  rcut = 0;
- `FMM3DFarField`: FMM3D matched. Its box holds the nodes and the targets (`box` their largest coordinate extent);
  FMM3D skips the pairs below ~2^-51 × its box and may or may not skip those in [2^-54, 2^-48] × box. Every source with
  a target at 0 < r < 2^-48 × box is summed directly instead, at every target, skipping the pairs below rcut =
  2^-54 × box (or at r = 0) as the subtraction does (_skip_pair); every pair FMM3D sums is at least 2^-48 × box apart or
  coincident (which it skips: identical coordinates stay identical in its frame), and the subtraction keeps or skips it
  alike. A target on a node (snapped) makes nothing direct. With `far.close` > 0 every source with a target at
  0 < r < `far.close` is summed directly too (FMM3DFarField's `close`, here against the targets): FMM3D's term of a
  source a distance r from a target errs by ~1e-17 × box / r relative (its frame's rounding; ~3e-18 wσ / r² for a node
  of weight w), which the correction does not cancel (limitation L1), the direct term exactly as the subtraction's.
- any other `FarField`: its `_pottrg_far`, rcut = 0.
"""
function _matched_pottrg_far(far::FMM3DFarField, interface::DielectricInterface, X::AbstractMatrix)
    S, _ = _node_coords(interface)
    w = Vector{Float64}(all_weights(interface))
    T = Matrix{Float64}(X); n = size(S, 2); m = size(T, 2)
    box = _coord_box(hcat(S, T))
    policy = _NodeRulePolicy(2.0^-54 * box)
    close = _close_sources(S, T, max(2.0^-48 * box, far.close))
    F = LinearMap{Float64}(σ -> _fmm3d_sl_apply(σ, S, w, T, far.tol, close, policy), m, n)
    return F, policy
end
function _matched_pottrg_far(far::Symbol, interface::DielectricInterface, X::AbstractMatrix)
    far === :direct || throw(ArgumentError("a potential's far field is a FarField or :direct, got :$far"))
    S, _ = _node_coords(interface)
    w = Vector{Float64}(all_weights(interface))
    T = Matrix{Float64}(X)
    return LinearMap{Float64}(σ -> _pn_direct_slp(S, w .* σ, T), size(T, 2), size(S, 2)), _NodeRulePolicy(0.0)
end
_matched_pottrg_far(far::FarField, interface::DielectricInterface, X::AbstractMatrix) =
    (_pottrg_far(far, interface, X), _NodeRulePolicy(0.0))

# the sources (columns of S) with a target (a column of T) at 0 < r < band: r decided on r², as the policy decides,
# among the KD tree's candidates within 2 band (a superset whatever the tree's rounding)
function _close_sources(S::Matrix{Float64}, T::Matrix{Float64}, band::Float64)
    (size(T, 2) == 0 || band <= 0) && return Int[]
    nb = inrange(KDTree(T), S, 2 * band)
    b2 = band^2
    return [j for j in axes(S, 2) if any(t -> (r2 = (S[1, j] - T[1, t])^2 + (S[2, j] - T[2, t])^2 + (S[3, j] - T[3, t])^2;
                                              0 < r2 < b2), nb[j])]
end

# the matched FMM3D single layer at the targets T: FMM3D over the sources but `close`, then the `close` sources at every
# target directly, the pairs the policy skips left out (_skip_pair; each term w_j / (4π r) times σ_j, the arithmetic of
# the node rule the blocks subtract, _sub_node_rule!)
function _fmm3d_sl_apply(σ::AbstractVector, S::Matrix{Float64}, w::Vector{Float64}, T::Matrix{Float64}, tol::Float64,
                         close::Vector{Int}, policy::_NodeRulePolicy)
    m = size(T, 2)
    m == 0 && return zeros(0)
    c = w .* σ
    c[close] .= 0
    u = lfmm3d(tol, S; charges = c, targets = T, pgt = 1).pottarg ./ (4π)          # FMM3D's kernel is 1/r
    isempty(close) && return u
    s1 = S[1, close]; s2 = S[2, close]; s3 = S[3, close]; wc = w[close]; σc = Vector{Float64}(σ[close])
    rc2 = policy.rcut2
    Threads.@threads for t in 1:m
        x1, x2, x3 = T[1, t], T[2, t], T[3, t]
        acc = 0.0
        @inbounds @simd for j in eachindex(wc)
            r2 = (x1 - s1[j])^2 + (x2 - s2[j])^2 + (x3 - s3[j])^2
            acc += ifelse(_skip_pair(r2, rc2), 0.0, wc[j] / (4π * sqrt(r2)) * σc[j])
        end
        @inbounds u[t] += acc
    end
    return u
end

# A potential's LinearMap (m targets × n nodes) applying f to one density, one application at a time: a lock per map
# around the whole apply [Codex P4 2(a)]. Its far evaluator and its BlockCorrection keep state across applications
# (SCTL's PVFMM its tree and its density and output buffers, SCTL's BoundaryIntegralOp its own; the BlockCorrection its
# products' buffer), which concurrent applications of one map would share. The lock rather than scratch per call:
# PVFMM's evaluator is not safe under concurrency whatever the caller allocates, and each application is threaded
# inside already, so queueing costs it no parallelism (the serial path pays one uncontended lock)
function _serial_map(f, m::Integer, n::Integer)
    lk = ReentrantLock()
    return LinearMap{Float64}(σ -> lock(() -> f(σ), lk), m, n)
end

# whether GCQPotential's potential is the one builder's on this interface (as _on_builder for GCQNearQuad's Dᵀ):
# TensorPanels, and CurvedPanels under the planar admission; CurvedPanels under admission = :tensor are the curved
# engine's (until Task 5.2)
_on_builder(ev::GCQPotential, itf::DielectricInterface{<:TensorPanel}) = true
_on_builder(ev::GCQPotential, itf::DielectricInterface) = ev.admission === :planar

function potential_operator(ev::GCQPotential, interface::DielectricInterface{<:TensorPanel}, targets::AbstractMatrix)
    size(targets, 1) == 3 || throw(DimensionMismatch("targets must be 3 × Nt"))
    return _builder_potential_operator(interface, targets; cf = _near_config(ev), scope = ev.scope, far = ev.far)
end

function potential_operator(ev::GCQPotential, interface::DielectricInterface{<:CurvedPanel}, targets::AbstractMatrix)
    size(targets, 1) == 3 || throw(DimensionMismatch("targets must be 3 × Nt"))
    _on_builder(ev, interface) &&
        return _builder_potential_operator(interface, targets; cf = _near_config(ev), scope = ev.scope, far = ev.far)
    ev.gl === :sctl && ev.scope === :all ||
        throw(ArgumentError("GCQPotential on CurvedPanels under admission = :tensor (the curved rows): gl = :sctl and " *
                            "scope = :all only, got gl = :$(ev.gl), scope = :$(ev.scope)"))
    ev.far isa FMM3DFarField && ev.far.close > 0 &&
        throw(ArgumentError("GCQPotential on CurvedPanels under admission = :tensor (the curved rows): its FMM3D far " *
                            "sum is not matched and takes close = 0 only, got close = $(ev.far.close)"))
    ps = interface.panels
    gl = findall(is_gl_panel, ps); gcq = findall(!is_gl_panel, ps)
    foreach(k -> _gcq_check_vrule(ps[k], "GCQPotential"), gcq)
    # every target within the snap radius of a node, of any panel, moved onto it (`hit`: which), so that the far field,
    # SCTL's correction and the node rule subtracted below all skip that pair (r = 0)
    X0 = Matrix{Float64}(targets)
    hbox = _snap_hbox(ps, X0)
    hit = fill((0, 0), size(X0, 2))
    Xt = _snap_to_gl_nodes(ps, eachindex(ps), X0; hit, hbox)
    # the GCQ panels' near targets and the targets on them, before any rows (one in a weighted edge segment throws)
    near = _gcq_curved_sl_targets(ps, gcq, Xt, hit; η_gcq = ev.η_gcq, gcq_far = ev.gcq_far, hbox)
    # the GL×GL panels: SCTL (before the GCQ rows, so that a missing SCTL fails first)
    Cgl = isempty(gl) ? nothing : sctl_gl_potential_corrections(interface, gl, Xt; tol = ev.quad_tol)
    Cgcq = _gcq_curved_sl_corrections(ps, gcq, Xt, hit, near)
    C = Cgl === nothing ? Cgcq : _add_corrections(Cgcq, Cgl)     # (not reassigned: the closure below captures it)
    F = _pottrg_far(ev.far, interface, Xt)
    return _serial_map(σ -> F * σ .+ C * σ, size(Xt, 2), num_points(interface))
end

# target t (column of Xt) in the frame of panel P, x_t - P.anchor: from the panel and node it was moved onto
# (hit[t] = (k, j)), (anchor_k - anchor_P) + lpoint_kj, else from its position
_gcq_target_frame(ps, P, Xt, hit, t) =
    hit[t][1] == 0 ? (Xt[1, t] - P.anchor[1], Xt[2, t] - P.anchor[2], Xt[3, t] - P.anchor[3]) :
                     (ps[hit[t][1]].anchor .- P.anchor) .+ ps[hit[t][1]].lpoints[hit[t][2]]

# GCQPotential's targets of the curved GCQ panels `gcq` (Xt: 3 × Nt, moved onto nodes as `hit` records): per panel P,
# (ts, on), the targets within η_gcq × L of one of its nodes (_gcq_curved_radius) and those on P, with their parameters
# on P, (NaN, NaN) for the others. A target lies on P on node j of P (its parameters), or within _gcq_on_tol(P's
# diameter, hbox) of its closest point (u*, v*) on P (_curved_closest; at least the rows' own test, on the same x), so
# one on a boundary shared by panels lies on each. Threaded over the panels; then the ArgumentErrors of the on-panel
# rows (_gcq_check_edge_segment: a target on P in its weighted edge segment), which would come from the threaded rows
function _gcq_curved_sl_targets(ps, gcq, Xt::Matrix{Float64}, hit; η_gcq::Real, gcq_far::Symbol, hbox::Real)
    tree = KDTree(Xt)
    near = Vector{Tuple{Vector{Int}, Vector{NTuple{2, Float64}}}}(undef, length(ps))
    Threads.@threads :dynamic for k in gcq
        P = ps[k]; nv = length(P.rv.x)
        R = _gcq_curved_radius(P, η_gcq, gcq_far)
        diam = _gcq_curved_diam(P)
        hon = _gcq_on_tol(diam, hbox)
        # every target that may be a row: within R of P's nearest node, or on P (a point of P is within its diameter)
        rad = max(R, diam)
        cand, dmin = _gcq_curved_nearest(P, Xt, tree, rad)
        ts = Int[]; on = NTuple{2, Float64}[]
        for (i, t) in enumerate(cand)
            uv = (NaN, NaN)
            if hit[t][1] == k
                j = hit[t][2]
                uv = (P.ru.x[(j - 1) ÷ nv + 1], P.rv.x[(j - 1) % nv + 1])
            elseif dmin[i] <= rad
                us, vs, d = _curved_closest(P, _gcq_target_frame(ps, P, Xt, hit, t))
                d <= hon && (uv = (us, vs))
            end
            (dmin[i] <= R || !isnan(uv[1])) || continue
            push!(ts, t); push!(on, uv)
        end
        p = sortperm(ts)
        near[k] = (ts[p], on[p])
    end
    for k in gcq, (t, uv) in zip(near[k]...)
        isnan(uv[1]) || _gcq_check_edge_segment(ps[k].ru, uv[1], "GCQPotential", "target $t (panel $k)")
    end
    return near
end

# GCQPotential's columns of the curved GCQ panels `gcq` at the targets Xt: per panel P, gcq_curved_row's single-layer
# rows of its targets `near` (_gcq_curved_sl_targets; one on P at the point of P at its parameters, `on`) minus the node
# rule
function _gcq_curved_sl_corrections(ps, gcq, Xt::Matrix{Float64}, hit, near)
    return _gcq_curved_assemble(ps, gcq, size(Xt, 2)) do k
        P = ps[k]; ts, on = near[k]
        rows = _gcq_curved_rows(P, length(ts)) do r, ws
            isnan(on[r][1]) && return gcq_curved_row(:sl, P, _gcq_target_frame(ps, P, Xt, hit, ts[r]); ws)
            return gcq_curved_row(:sl, P, curved_lpoint(P, on[r]...); on = on[r], ws)
        end
        (ts, rows .- _sl_node_rule_block(P, Xt, ts))
    end
end

# the node rule of the single layer from panel P's nodes to the targets ts (columns of X): w_j / (4π |x - y_j|), zero
# where x = y_j (the pair the far field skips)
function _sl_node_rule_block(P, X::AbstractMatrix, ts)
    B = zeros(length(ts), num_points(P))
    for j in 1:num_points(P), (r, t) in enumerate(ts)
        y = P.points[j]
        r2 = (X[1, t] - y[1])^2 + (X[2, t] - y[2])^2 + (X[3, t] - y[3])^2
        r2 == 0 || (B[r, j] = P.weights[j] / (4π * sqrt(r2)))
    end
    return B
end
