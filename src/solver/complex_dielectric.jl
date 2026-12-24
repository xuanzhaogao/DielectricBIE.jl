"""
    ComplexDielectricOperator

Real far field and near corrections with a complex diagonal. Supports `*` and
`mul!` for a ComplexF64 vector or a block of right-hand sides.
"""
struct ComplexDielectricOperator{F}
    far::F
    corrections::Union{Nothing, BlockCorrection{Float64}}
    diag::Vector{ComplexF64}
end

# At a strongly singular edge the two node sums (SCTL and the negative
# node rule in the correction) can reach 1e14 for an O(1) right-hand side.
# Exclude the closest pairs from BOTH sums and retain the accurate rows.
struct _ComplexPlanarFar
    far::SCTLDTFar
    close::Vector{Int}
    policy::_NodeRulePolicy
end

node_rule_policy(f::_ComplexPlanarFar) = f.policy

function apply_far!(Y::AbstractMatrix, f::_ComplexPlanarFar, X::AbstractMatrix)
    # Withhold the affected sources from SCTL. Restore their interactions
    # outside the cutoff with precisely the correction's pair decision.
    U = copy(X)
    U[f.close, :] .= 0.0
    F = f.far
    apply_far!(Y, F, U)
    return _close_direct!(Y, X, F.sources, F.norms, F.weights, f.close, f.policy.rcut)
end

_complex_parts(far, near, itf) = _dt_parts(far, near, itf)

function _complex_parts(far::SCTLFarField, near::GCQNearQuad, itf::DielectricInterface{<:CurvedPanel})
    cfg = _near_config(near, itf)
    cfg.admission === :planar && !isempty(itf.panels) || return _dt_parts(far, near, itf)
    F = _matched_far(far, itf)
    lo, hi = extrema(_planar_diam, itf.panels)
    # Switch only on tightly clustered meshes. At separations below eps^(1/3)
    # panel lengths the r^-3 kernel factor exceeds 1/eps in panel coordinates.
    # Include neighbouring scales too: cutting just at that threshold still
    # lost digits on singular edges. Planar admission guarantees a near row
    # within η times the source diameter, so cap by the smallest such radius.
    rcut = min(cfg.η * lo, 1e-3 * hi)
    if !isempty(_close_nodes(F.sources, min(rcut, cbrt(eps(Float64)) * hi)))
        close = _close_nodes(F.sources, rcut)
        F = _ComplexPlanarFar(F, close, _NodeRulePolicy(rcut))
    end
    C, _ = _near_block_correction(near, itf, :dt; policy = node_rule_policy(F))
    return F, C
end

"""
    complex_dielectric_operator(interface, eps_in, eps_out;
                                far = default_far_field(), near = default_near_quadrature(interface))

Build the dielectric operator using one finite permittivity per panel on each side.
The real permittivities of `interface` are placeholders. With SCTL and planar GCQ
on polyhedra, very close pairs use only the near quadrature to avoid cancellation
of large node-rule terms. Other backends use the same far and correction parts
as [`dielectric_operator`](@ref).
"""
function complex_dielectric_operator(interface::DielectricInterface, eps_in::AbstractVector{<:Number},
                                     eps_out::AbstractVector{<:Number}; far::FarField = default_far_field(),
                                     near = default_near_quadrature(interface))
    length(eps_in) == length(eps_out) == length(interface.panels) ||
        throw(DimensionMismatch("expected one inside and outside permittivity per panel"))
    diag = Vector{ComplexF64}(undef, num_points(interface))
    for (idx, ei, eo) in zip(panel_column_ranges(interface), eps_in, eps_out)
        diag[idx] .= dielectric_tau(ComplexF64(ei), ComplexF64(eo))
    end
    F, C = _complex_parts(far, _near_quadrature(near), interface)
    C === nothing || (C = BlockCorrection(C, interface))
    return ComplexDielectricOperator(F, C, diag)
end

Base.size(A::ComplexDielectricOperator) = (length(A.diag), length(A.diag))
Base.size(A::ComplexDielectricOperator, d::Integer) = d <= 2 ? length(A.diag) : 1
Base.eltype(::ComplexDielectricOperator) = ComplexF64

function LinearAlgebra.mul!(Y::AbstractMatrix{ComplexF64}, A::ComplexDielectricOperator, X::AbstractMatrix{ComplexF64})
    n, k = size(X)
    n == size(A, 2) && size(Y) == size(X) || throw(DimensionMismatch())
    # Pack [Re X, Im X] in one real block. The diagonal acts on the original complex columns.
    U = Matrix{Float64}(undef, n, 2k)
    V = similar(U)
    @views U[:, 1:k] .= real.(X)
    @views U[:, k+1:2k] .= imag.(X)
    apply_far!(V, A.far, U)
    A.corrections === nothing || mul!(V, A.corrections, U, true, true)
    @views Y .= complex.(V[:, 1:k], V[:, k+1:2k]) .+ A.diag .* X
    return Y
end

function LinearAlgebra.mul!(y::AbstractVector{ComplexF64}, A::ComplexDielectricOperator, x::AbstractVector{ComplexF64})
    mul!(reshape(y, :, 1), A, reshape(x, :, 1))
    return y
end

Base.:*(A::ComplexDielectricOperator, X::AbstractVecOrMat{ComplexF64}) =
    mul!(Array{ComplexF64}(undef, size(X)), A, X)

"""
    solve_complex_dielectric(A, b, interface; rtol = 1e-12, itmax = 500,
                              precondition = true, scaling_power = 1.0, memory = itmax)

Run complex GMRES on D A P D⁻¹ with D = diag(|w|^scaling_power) and P the inverse
contrast diagonal (identity if `precondition = false`). Charge scaling (power 1)
keeps integrable edge and vertex singularities bounded under refinement even
when the density is not square integrable. Power 0.5 gives the L² scaling.

By default GMRES retains the full basis. Set `memory < itmax` to restart after
that many iterations. Short restarts can stagnate at plasmonic contrasts.

Return `(σ, stats)` with Krylov's `niter` and `solved` (implicit stopping test),
the recomputed residuals `wres = ‖D(Aσ-b)‖ / ‖Db‖` and `relres = ‖Aσ-b‖ / ‖b‖`,
and net `charge` (unconstrained). Check `wres` for convergence in finite precision.
For a zero right-hand side the two residuals are absolute.
"""
function solve_complex_dielectric(A::ComplexDielectricOperator, b::AbstractVector{<:Number},
                                  interface::DielectricInterface; rtol::Real = 1e-12, itmax::Int = 500,
                                  precondition::Bool = true, scaling_power::Real = 1.0, memory::Int = itmax)
    n = length(b)
    size(A, 1) == n == num_points(interface) || throw(DimensionMismatch())
    itmax > 0 && memory > 0 || throw(ArgumentError("itmax and memory must be positive"))
    β = Float64(scaling_power)
    isfinite(β) || throw(ArgumentError("scaling_power must be finite"))
    w = all_weights(interface)
    d = abs.(w) .^ β
    all(x -> isfinite(x) && x > 0, d) || throw(ArgumentError("invalid diagonal weight scaling"))
    s = precondition ? inv.(A.diag) ./ d : inv.(d)
    As = LinearMap{ComplexF64}(z -> d .* (A * (s .* z)), n, n)
    rhs = d .* ComplexF64.(b)
    z, stats = Krylov.gmres(As, rhs; rtol, atol = 0.0, itmax, memory = min(memory, itmax),
                            restart = memory < itmax)
    σ = s .* z
    r = A * σ - b
    nb, nd = norm(b), norm(rhs)
    relres = norm(r) / (iszero(nb) ? 1.0 : nb)
    wres = norm(d .* r) / (iszero(nd) ? 1.0 : nd)
    return σ, (; stats.niter, stats.solved, relres, wres, charge = dot(w, σ))
end
