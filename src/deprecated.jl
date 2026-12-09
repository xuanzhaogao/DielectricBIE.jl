# Old entry points kept for scripts. Each wrapper gives a deprecation warning (with `--depwarn=yes`) naming its
# replacement. The potential: the in-house near quadrature it called (HCubature corrections) is gone, and it is now a
# thin wrapper over the interface's default potential evaluator; `range_factor` is accepted and ignored. (The FMM3D operators of this file went with
# FMM3D: dielectric_operator with SCTLFarField and SCTLNearCorrection replaces them.)
# SCTLCurvedNearQuad, the former near quadrature of curved interfaces, returns a GCQNearQuad: its GCQ panels' rows are
# Julia's.

"""
    laplace3d_pottrg_near(interface, target::NTuple{3}, sol, atol; range_factor = 5.0) -> Float64

Kept for old scripts: the single-layer potential of the density `sol` at one point `target`, by
[`SCTLPotential`](@ref)`(tol = atol)` on `FlatPanel` interfaces or
[`GCQPotential`](@ref)`(quad_tol = atol, far = SCTLFarField(tol = atol))` on `TensorPanel` interfaces.
`range_factor` is ignored. For many targets, build one [`potential_operator`](@ref)`(ev, interface, targets)`
(`3 × Nt`) and apply it.
"""
function laplace3d_pottrg_near(interface::DielectricInterface, target::NTuple{3, Real}, sol::AbstractVector, atol::Real;
                               range_factor::Real = 5.0)
    Base.depwarn("`laplace3d_pottrg_near(interface, target, sol, atol)` is deprecated, use " *
                 "`potential_operator(ev, interface, targets) * sol` with SCTLPotential on FlatPanels or " *
                 "GCQPotential on TensorPanels", :laplace3d_pottrg_near)
    ev = _default_potential(interface, atol)
    return (potential_operator(ev, interface, reshape(Float64[target...], 3, 1)) * sol)[1]
end

"""
    SCTLCurvedNearQuad(; tol = 1e-10, order = nothing, η = 1.5, ε_rel = 1e-9) -> GCQNearQuad

Kept for old scripts: [`GCQNearQuad`](@ref)`(quad_tol = tol)`, the near quadrature of `CurvedPanel` interfaces (their
default, with `quad_tol = 1e-12`): the GCQ edge panels' rows in Julia ([`DielectricBIE.gcq_curved_row`](@ref)), SCTL's
[`sctl_gl_corrections`](@ref) at `tol` for the Gauss-Legendre × Gauss-Legendre panels. `order`, `η` and `ε_rel`
(the proxy elements, near radius and principal value of the former SCTL quadrature of the GCQ panels) are ignored.
"""
function SCTLCurvedNearQuad(; tol::Real = 1e-10, order = nothing, η::Real = 1.5, ε_rel::Real = 1e-9)
    Base.depwarn("`SCTLCurvedNearQuad(; tol)` is deprecated, use `GCQNearQuad(quad_tol = tol)` (`order`, `η` and " *
                 "`ε_rel` are ignored)", :SCTLCurvedNearQuad)
    return GCQNearQuad(quad_tol = tol)
end

const _RETIRED_PLANAR_KEYWORDS = (:duffy, :endpoint_rule, :self, :split)
const _PLANAR_RULE = "the near rows have one rule: clusters and intervals across segments use weighted moments " *
    "with the kernel interpolated at 18 points, parts of a segment use its Lagrange basis with " *
    "max(16, ⌈(nz + 18)/2⌉) Gauss points, and own nodes use a Duffy rectangle in their fine cell plus " *
    "the traversal of its complement"

_legacy_planar_quad(; η = 1.5, η_leaf = 1.0, max_depth = 80, symmetry = true, verbose = false) =
    GCQNearQuad(; admission = :planar, assume_flat = true, η_gcq = η, reuse = symmetry, η_leaf, max_depth, verbose)

"""
    PlanarProductNearQuad(; η = 1.5, η_leaf = 1.0, max_depth = 80, symmetry = true, verbose = false)

Deprecated constructor for [`GCQNearQuad`](@ref)`(; admission = :planar, assume_flat = true, η_gcq = η,
reuse = symmetry, η_leaf, max_depth, verbose)`. The alternate quadrature keywords `duffy`, `endpoint_rule`,
`self` and `split` throw an `ArgumentError`.
"""
function PlanarProductNearQuad(; η::Real = 1.5, η_leaf::Real = 1.0, max_depth::Integer = 80,
                               symmetry::Bool = true, verbose::Bool = false, kw...)
    for k in keys(kw)
        k in _RETIRED_PLANAR_KEYWORDS &&
            throw(ArgumentError("PlanarProductNearQuad: `$k` is retired; " * _PLANAR_RULE))
        throw(ArgumentError("PlanarProductNearQuad: unknown keyword `$k`"))
    end
    Base.depwarn("PlanarProductNearQuad is deprecated, use GCQNearQuad(admission = :planar, assume_flat = true, " *
                 "η_gcq = η, reuse = symmetry, η_leaf = η_leaf, max_depth = max_depth, verbose = verbose)",
                 :PlanarProductNearQuad)
    return _legacy_planar_quad(; η, η_leaf, max_depth, symmetry, verbose)
end

PlanarProductNearQuad(η, η_leaf, max_depth, symmetry, verbose) =
    PlanarProductNearQuad(; η, η_leaf, max_depth, symmetry, verbose)

function _check_planar_compat(q::GCQNearQuad, interface::DielectricInterface)
    q.admission === :planar && all(p -> p isa CurvedPanel, interface.panels) ||
        throw(ArgumentError("planar single-layer quadrature requires CurvedPanels and admission = :planar"))
    return nothing
end

"""
    planar_slp_corrections(interface; q = PlanarProductNearQuad())

Deprecated in favor of [`near_corrections`](@ref)`(q, interface; kernel = :sl)` with the planar quadrature.
"""
function planar_slp_corrections(interface::DielectricInterface; q::GCQNearQuad = _legacy_planar_quad())
    Base.depwarn("planar_slp_corrections is deprecated, use near_corrections(q, interface; kernel = :sl)",
                 :planar_slp_corrections)
    _check_planar_compat(q, interface)
    return near_corrections(q, interface; kernel = :sl)
end

function _planar_compat_evaluator(q::GCQNearQuad, far, scope::Symbol; reuse::Bool = q.reuse)
    return GCQPotential(; q.quad_tol, q.η_gcq, q.gcq_far, far, scope, q.admission, q.assume_flat,
                        q.η_leaf, q.max_depth, reuse, q.verbose)
end

"""
    planar_slp_nodes(interface, σ; q = PlanarProductNearQuad(), far = :direct)

Use [`GCQPotential`](@ref)`(admission = :planar, assume_flat = true, η_gcq = 1.5, max_depth = 80,
scope = :all, far = :direct, reuse = true)` at the interface nodes. For a custom `q`, pass its settings
including `reuse = q.reuse`. `far` is `:direct` or a [`FarField`](@ref).
"""
function planar_slp_nodes(interface::DielectricInterface, σ::AbstractVector;
                          q::GCQNearQuad = _legacy_planar_quad(), far = :direct)
    Base.depwarn("planar_slp_nodes is deprecated, use potential_operator at the nodes with " *
                 "GCQPotential(admission = :planar, assume_flat = true, η_gcq = 1.5, max_depth = 80, " *
                 "scope = :all, far = :direct, reuse = q.reuse), with reuse = true by default. " *
                 "For a custom q, forward its settings and the requested far field.", :planar_slp_nodes)
    _check_planar_compat(q, interface)
    X, _ = _node_coords(interface)
    return potential_operator(_planar_compat_evaluator(q, far, :all), interface, X) * σ
end

"""
    planar_slp_potential(interface, σ, targets; q = PlanarProductNearQuad(), far = :direct, fmm_tol = 1e-13, chunk = 64)

Use [`GCQPotential`](@ref)`(admission = :planar, assume_flat = true, η_gcq = 1.5, max_depth = 80,
scope = :none, far = :direct, reuse = false)`. For a custom `q`, forward its quadrature settings and keep
`reuse = false`. `far = :fmm` selects `SCTLFarField(tol = fmm_tol)`. The deprecated wrapper contracts rows in
batches of at most `min(chunk, 64)`.
"""
function planar_slp_potential(interface::DielectricInterface, σ::AbstractVector, targets::AbstractMatrix;
                              q::GCQNearQuad = _legacy_planar_quad(), far::Symbol = :direct,
                              fmm_tol::Real = 1e-13, chunk::Int = 64)
    Base.depwarn("planar_slp_potential is deprecated, use potential_operator with " *
                 "GCQPotential(admission = :planar, assume_flat = true, η_gcq = 1.5, max_depth = 80, " *
                 "scope = :none, far = :direct, reuse = false). Forward any custom q settings except reuse, " *
                 "and use SCTLFarField(tol = fmm_tol) for far = :fmm.", :planar_slp_potential)
    chunk >= 1 || throw(ArgumentError("planar_slp_potential: chunk must be positive, got $chunk"))
    _check_planar_compat(q, interface)
    farop = far === :fmm ? SCTLFarField(tol = fmm_tol) : far === :direct ? :direct :
            throw(ArgumentError("far must be :direct or :fmm"))
    ev = _planar_compat_evaluator(q, farop, :none; reuse = false)
    p = _near_potential(interface, targets, ev; batch = min(chunk, NEAR_BATCH), contract = σ)
    return p.F * σ .+ _sum_pairs(size(targets, 2), p.tsl, p.vals)
end

"""
    tensor_near_row(kern, panel, xl; η = 1.5, maxdepth = 120, ws = nothing)

Deprecated single-target entry to the near traversal on a `TensorPanel`. The callable `kern` receives `x - y`.
The target `xl` is in the panel's anchor frame. `η` measures admissibility from the box itself, `maxdepth` caps
the traversal and `ws` is ignored.
"""
function tensor_near_row(kern::F, p::TensorPanel, xl; η = 1.5, maxdepth = 120, ws = nothing) where F
    Base.depwarn("tensor_near_row is deprecated, use the near traversal (DielectricBIE._near_rows!) for a " *
                 "custom kernel or GCQNearQuad and GCQPotential for Laplace kernels", :tensor_near_row)
    g = _near_geom(p)
    ur, vr, w = _near_point(p, g, xl)
    T = _NearTargets([ur], [vr], reshape(collect(w), 3, 1), nothing)
    R = zeros(size(p.ru.P, 2), 1, size(p.rv.P, 2))
    _near_rows!(R, g, p.ru, p.rv, T, _NearWS(), kern; max_depth = ceil(Int, maxdepth), admission = _RectAdmission(η))
    return vec(permutedims(R[:, 1, :]))
end

"""
    laplace3d_DT_tensor_corrections(interface; reuse = true, quad_tol = 1e-12, η_gcq = 2.0, gcq_far = :max, sources = nothing)

Deprecated in favor of [`near_corrections`](@ref)`(GCQNearQuad(; reuse, quad_tol, η_gcq, gcq_far), interface, sources)`.
Returns the CSC and the row counts `(pairs, unique)`; `sources = nothing` selects every source panel.
"""
function laplace3d_DT_tensor_corrections(interface::DielectricInterface{TensorPanel{T}, T};
                                         reuse::Bool = true, quad_tol = 1e-12, η_gcq = 2.0,
                                         gcq_far::Symbol = :max, sources = nothing) where T
    Base.depwarn("laplace3d_DT_tensor_corrections is deprecated, use near_corrections with GCQNearQuad",
                 :laplace3d_DT_tensor_corrections)
    q = GCQNearQuad(; reuse, quad_tol, η_gcq, gcq_far)
    src = sources === nothing ? eachindex(interface.panels) : collect(sources)
    policy = node_rule_policy(SCTLFarField(), first(_node_coords(interface)))
    C, st = _near_csc_stats(q, interface, :dt; policy, sources = src)
    return C, (pairs = st.eligible, unique = st.computed)
end

"""
    potential_tensor(interface, σ, targets; quad_tol = 1e-12, η_gcq = 2.0, gcq_far = :max)

Deprecated TensorPanel single-layer potential. Its directly summed near rows replace the near panels' node
rule with GL-only snapping. Use [`potential_operator`](@ref) with
[`GCQPotential`](@ref)`(; quad_tol, η_gcq, gcq_far, far = :direct, scope = :gl, summation = :replace)`
and pass a 3 × Nt matrix of targets.
"""
function potential_tensor(interface::DielectricInterface{TensorPanel{T}, T}, σ::AbstractVector,
                          targets::AbstractVector; quad_tol = 1e-12, η_gcq = 2.0,
                          gcq_far::Symbol = :max) where T
    Base.depwarn("potential_tensor is deprecated, use potential_operator with " *
                 "GCQPotential(; quad_tol, η_gcq, gcq_far, far = :direct, scope = :gl, summation = :replace) " *
                 "and pass targets as a 3 × Nt matrix", :potential_tensor)
    q = GCQPotential(; quad_tol, η_gcq, gcq_far, far = :direct, scope = :gl, summation = :replace,
                     admission = :tensor)
    return _direct_gcq_potential(q, interface, targets, σ)
end
