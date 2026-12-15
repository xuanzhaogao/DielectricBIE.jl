# Operators and solve for `TensorPanel` interfaces (GCQ edge panels):
#     (τ I + D^T_far + C) σ = rhs,   τ = (ε_out + ε_in) / (2 (ε_out - ε_in)),
# in DielectricBIE's sign convention, with C the near correction of the one near builder (solver/near_blocks.jl) under
# the pair decision of the far sum it is added to (node_rule_policy).

function _tensor_tau(interface::DielectricInterface)
    return reduce(vcat, [fill(dielectric_tau(interface.eps_in[i], interface.eps_out[i]), num_points(p))
                         for (i, p) in enumerate(interface.panels)])
end

# The pair decision of the box operators that sum the node rule directly (lhs_dielectric_box3d_gcq_dense,
# symmetric_dense_operator) and of the corrections added to them: a direct sum's and SCTL's far field's, the coincident
# pairs left out of both (rcut = 0)
_box_direct_policy() = _NodeRulePolicy(0.0)

"""
    lhs_dielectric_box3d_gcq_dense(interface; reuse=true, quad_tol=1e-12, η_gcq=2.0, gcq_far=:max)

The dielectric operator of a `TensorPanel` interface as a dense matrix (for tests and small problems): the node rule
summed directly, plus `GCQNearQuad(; reuse, quad_tol, η_gcq, gcq_far)`'s near correction, plus the diagonal τ, the
coincident pairs left out of the node rule and the correction alike (`dielectric_operator(interface; far =
SCTLFarField(), near = GCQNearQuad(...))` is the same operator with SCTL's far field).
"""
function lhs_dielectric_box3d_gcq_dense(interface::DielectricInterface{TensorPanel{Float64}, Float64}; reuse::Bool = true,
                                        quad_tol = 1e-12, η_gcq = 2.0, gcq_far::Symbol = :max)
    X = first(_node_coords(interface))
    policy = _box_direct_policy()
    A = laplace3d_DT(interface)
    # the pairs the policy skips (laplace3d_DT skips only the diagonal, not distinct nodes at one position): a KD search
    # within 2 rcut, then the policy's own decision on the r² the subtraction forms
    for (t, nb) in enumerate(inrange(KDTree(X), X, 2 * policy.rcut)), j in nb
        r2 = (X[1, t] - X[1, j])^2 + (X[2, t] - X[2, j])^2 + (X[3, t] - X[3, j])^2
        _skip_pair(r2, policy.rcut2) && (A[t, j] = 0.0)
    end
    A .+= _near_csc(GCQNearQuad(; reuse, quad_tol, η_gcq, gcq_far), interface, :dt; policy)
    A[diagind(A)] .+= _tensor_tau(interface)
    return A
end

# shift of the rank-one charge constraint: moves the equilibrium eigenvalue τ + ½ to τ
const _CHARGE_SHIFT = -0.5

"""
    ChargeConstraint(nodes, g, u, Q)

One charge constraint `gᵀ σ[nodes] = Q` for `solve_dielectric_box3d_gcq(...; constraints)`, imposed through the
rank-one term `(A - ½ u gᵀ) σ = b - ½ u Q` on the rows `nodes`. `g` holds the functional's coefficients (the quadrature
weights times any per-node factor, e.g. the permittivity across a conductor's face for its free charge), `u` the
vector the term is added along. The term fixes the near-null mode of the left null vector ℓ with `ℓᵀu = 1`.
The tuple `(range, Q)` stands for the plain total charge of a body: `g = w[range]`, `u = 1/|∂c|`.
"""
struct ChargeConstraint
    nodes::Vector{Int}
    g::Vector{Float64}
    u::Vector{Float64}
    Q::Float64
end

_charge_constraint(c::ChargeConstraint, w) = c
function _charge_constraint(c, w)
    rg, Q = c
    nodes = collect(rg)
    return ChargeConstraint(nodes, w[nodes], fill(1 / sum(w[nodes]), length(nodes)), Float64(Q))
end

"""
    solve_dielectric_box3d_gcq(A, b, interface; rtol=1e-12, itmax=500, constraints=nothing, precondition=true)

GMRES on the W^{1/2}-scaled system (unknowns W^{1/2} σ, W the quadrature
weights), which keeps the unknowns O(1)-scaled when σ is singular. Returns
(σ, stats) with the Krylov stats.

`precondition` (default `true`) applies the contrast scaling of [`dielectric_diagonal_scaling`](@ref),
`1/τ` per panel, as a right preconditioner, as the flat-panel solvers do: `A P = I + (Dᵀ + C) P` then has
one eigenvalue cluster at 1 instead of one per distinct contrast (a no-op with a single contrast).
`memory` is the Krylov basis size (GMRES restarts after that many iterations); its workspace is `N × memory`, so the
default caps it at 100 instead of preallocating `itmax` vectors per solve.

`constraints` imposes each body's total charge, which high-contrast problems and
perfect conductors (`eps_in = Inf`) otherwise leave undetermined. Given the total charges
(0 for a body without free charge inside, q(1 - 1/ε) in DielectricBIE's convention for a
body of permittivity ε containing the charge q), pass `[(range_c, Q_c), ...]` with
`range_c` the indices of body c's nodes; then
    (A - ½ Σ_c u_c w_cᵀ) σ = b - ½ Σ_c u_c Q_c,   u_c = 1_c / |∂c|,  w_cᵀσ = ∫_∂c σ,
is solved instead. The rank-one terms move each body's near-zero eigenvalue τ + ½ to τ
(|τ| ≥ ½) and leave the rest of the spectrum unchanged. An element may also be a
[`ChargeConstraint`](@ref), a weighted functional with its own `u` (the free charge of a conductor,
see `box_charge_constraints(mesh::MultiBoxGCQ, sources)`).
`box_charge_constraints` builds the constraints for box bodies, and
`solve_dielectric_boxes_gcq` applies them by default.
"""
function solve_dielectric_box3d_gcq(A, b::AbstractVector, interface::DielectricInterface;
                                    rtol::Real = 1e-12, itmax::Int = 500, constraints = nothing,
                                    precondition::Bool = true, memory::Int = min(itmax, 100))
    w = all_weights(interface)
    d = sqrt.(abs.(w))
    n = length(b)
    Ad, bd = A, b
    if constraints !== nothing
        cs = [_charge_constraint(c, w) for c in constraints]
        bd = copy(b)
        for c in cs
            view(bd, c.nodes) .+= (_CHARGE_SHIFT * c.Q) .* c.u
        end
        Ad = LinearMap{Float64}(n, n) do x
            y = A * x
            for c in cs
                view(y, c.nodes) .+= (_CHARGE_SHIFT * dot(c.g, view(x, c.nodes))) .* c.u
            end
            y
        end
    end
    # right preconditioner P: σ = P W^{-1/2} z, with z the GMRES unknowns
    p = precondition ? 1 ./ _tensor_tau(interface) : ones(n)
    As = LinearMap{Float64}(z -> d .* (Ad * (p .* (z ./ d))), n, n)
    z, stats = Krylov.gmres(As, d .* bd; rtol, atol = 0.0, itmax, memory)
    return p .* (z ./ d), stats
end

# the W^{1/2}-scaled, right-preconditioned operator of solve_dielectric_box3d_gcq on N × K blocks (one batched
# matvec of A per block)
struct _GCQScaledOp{TA}
    A::TA
    d::Vector{Float64}
    s::Vector{Float64}      # p ./ d
    n::Int
end
Base.size(op::_GCQScaledOp) = (op.n, op.n)
Base.size(op::_GCQScaledOp, k::Integer) = k <= 2 ? op.n : 1
Base.eltype(::_GCQScaledOp) = Float64
function LinearAlgebra.mul!(Y::AbstractMatrix, op::_GCQScaledOp, X::AbstractMatrix)
    Y .= op.A * (op.s .* X)
    Y .*= op.d
    return Y
end
LinearAlgebra.mul!(y::AbstractVector, op::_GCQScaledOp, x::AbstractVector) =
    (mul!(reshape(y, op.n, 1), op, reshape(x, op.n, 1)); y)

"""
    solve_dielectric_box3d_gcq_block(A, B, interface; rtol=1e-12, itmax=500, precondition=true, block=32)

[`solve_dielectric_box3d_gcq`](@ref) for the columns of `B` at once: block GMRES on the same W^{1/2}-scaled,
right-preconditioned system, `block` columns at a time, so that every iteration applies `A` to an N × `block` block
(one batched FMM) instead of one vector. `A` must accept `A * X` for a matrix `X` (as
[`dielectric_operator`](@ref) does). The tolerance is set so that every column's residual is at most `rtol` relative to
that column. Returns (Σ, iterations), the block iterations summed over the blocks.
"""
function solve_dielectric_box3d_gcq_block(A, B::AbstractMatrix, interface::DielectricInterface;
                                          rtol::Real = 1e-12, itmax::Int = 500, precondition::Bool = true,
                                          block::Int = 32)
    w = all_weights(interface)
    d = sqrt.(abs.(w))
    n = size(B, 1)
    p = precondition ? 1 ./ _tensor_tau(interface) : ones(n)
    op = _GCQScaledOp(A, d, p ./ d, n)
    Σ = zeros(n, size(B, 2)); iters = 0
    for cols in Iterators.partition(axes(B, 2), max(block, 1))
        Bd = d .* B[:, cols]
        cn = [norm(c) for c in eachcol(Bd)]
        keep = findall(>(0), cn)
        isempty(keep) && continue
        Bk = Bd[:, keep]
        # block GMRES stops on ‖R‖_F ≤ rtol_b ‖Bd‖_F: rtol_b = rtol min_j ‖b_j‖ / ‖Bd‖_F bounds every column
        Z, stats = Krylov.block_gmres(op, Bk; rtol = rtol * minimum(cn[keep]) / norm(Bk), atol = 0.0, itmax,
                                      memory = 20)
        Σ[:, collect(cols)[keep]] .= p .* (Z ./ d)
        iters += stats.niter
    end
    return Σ, iters
end

struct _ConstrainedGCQOperator{A}
    operator::A
    rows::Vector{ChargeConstraint}
end

function Base.:*(op::_ConstrainedGCQOperator, x::AbstractMatrix)
    y = op.operator * x
    for c in op.rows, j in axes(x, 2)
        @views y[c.nodes, j] .+= (_CHARGE_SHIFT * dot(c.g, x[c.nodes, j])) .* c.u
    end
    return y
end

function _block_charge_rows(constraints, weights)
    constraints === nothing && return ChargeConstraint[]
    rows = ChargeConstraint[_charge_constraint(c, weights) for c in constraints]
    for c in rows
        length(c.nodes) == length(c.g) == length(c.u) ||
            throw(DimensionMismatch("a charge row needs equally many node indices, g entries and u entries"))
        checkbounds(Bool, weights, c.nodes) || throw(ArgumentError("a charge row indexes nodes outside the interface"))
    end
    return rows
end

"""
    solve_dielectric_box3d_gcq_block_constrained(A, B, interface;
        constraints=nothing, charges=nothing, preconditioner=nothing, rtol=1e-12, itmax=500)

Solve all columns of the real RHS matrix `B` in one unrestarted block GMRES, with optional
[`ChargeConstraint`](@ref) rows shared by every column. Use the same rows as in
[`solve_dielectric_box3d_gcq`](@ref). `charges[i, j]` sets the value of the `i`th row for RHS
`j`. Omit `charges` to use each constraint's `Q` in all columns. A charge-only solve uses
zero `B`. The RHS and density follow the charge convention of the scalar solver.

The method normalizes each nonzero `W^(1/2)`-weighted constrained RHS to unit norm, and
rescales the solution afterwards. A zero constrained RHS has zero solution and residual.
`preconditioner` acts from the right in the weighted coordinates and must support multiplication
by a matrix via `mul!`. The default (`nothing`) applies the inverse contrast diagonal `1/τ`,
as in the scalar solver. Pass `LinearAlgebra.I` for an unpreconditioned solve. `A * X` must apply
the unconstrained operator to all columns of `X`, as [`dielectric_operator`](@ref) does.

Return `(; sigma, iterations, residuals)`. Each residual is the norm of the weighted
constrained-system residual divided by the norm of its weighted constrained RHS. Throw an
error if any residual is nonfinite or exceeds `rtol` after the iteration limit or Krylov stop.
For the original unconstrained API and return type, see [`solve_dielectric_box3d_gcq_block`](@ref).
"""
function solve_dielectric_box3d_gcq_block_constrained(A, B::AbstractMatrix, interface::DielectricInterface;
                                                     constraints = nothing, charges = nothing,
                                                     preconditioner = nothing, rtol::Real = 1e-12, itmax::Int = 500)
    isfinite(rtol) && rtol > 0 || throw(ArgumentError("rtol must be finite and positive"))
    itmax > 0 || throw(ArgumentError("itmax must be positive"))
    w = all_weights(interface)
    n, ncols = size(B)
    n == length(w) || throw(DimensionMismatch("B must have one row per interface node"))
    d = sqrt.(abs.(w))
    all(x -> isfinite(x) && x > 0, d) || throw(ArgumentError("interface weights must be finite and nonzero"))
    rows = _block_charge_rows(constraints, w)
    charges === nothing || size(charges) == (length(rows), ncols) ||
        throw(DimensionMismatch("charges must have one row per constraint and one column per RHS"))
    rhs = Matrix{Float64}(B)
    for (i, c) in enumerate(rows), j in 1:ncols
        q = charges === nothing ? c.Q : charges[i, j]
        iszero(q) && continue
        @views rhs[c.nodes, j] .+= (_CHARGE_SHIFT * q) .* c.u
    end

    b = d .* rhs
    norms = norm.(eachcol(b))
    all(isfinite, norms) || throw(ArgumentError("weighted constrained RHS norms must be finite"))
    keep = findall(>(0), norms)
    sigma = zeros(n, ncols)
    residuals = zeros(ncols)
    isempty(keep) && return (; sigma, iterations = 0, residuals)
    normalized = length(keep) == ncols ? b : b[:, keep]
    scale = norms[keep]
    normalized ./= scale'
    op = _ConstrainedGCQOperator(A, rows)
    scaled = _GCQScaledOp(op, d, 1 ./ d, n)
    right_preconditioner = preconditioner === nothing ? Diagonal(1 ./ _tensor_tau(interface)) : preconditioner
    # The Frobenius tolerance of rtol bounds each normalized column's residual.
    Z, stats = Krylov.block_gmres(scaled, normalized; N = right_preconditioner, ldiv = false,
                                 rtol = rtol / norm(normalized), atol = 0.0, itmax, memory = 20, restart = false)
    sigma[:, keep] .= Z .* scale' ./ d
    residual = op * sigma .- rhs
    for j in keep
        residuals[j] = norm(d .* view(residual, :, j)) / norms[j]
        residuals[j] <= rtol || error("constrained block GMRES column $j residual $(residuals[j]) exceeds $rtol after $(stats.niter) iterations ($(stats.status))")
    end
    return (; sigma, iterations = stats.niter, residuals)
end
