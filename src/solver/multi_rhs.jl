# Multi-RHS per-center batched solve (see docs/.../2026-06-03-per-center-multi-rhs-design.md)

using SparseArrays
using LinearAlgebra
using Krylov

"""
    pair_density_source(xsf_i, xsf_j; tol=0.0)

Form the pair density rho_ij = phi_i * phi_j as a VolumeSource by reading both orbital
.xsf grids and multiplying pointwise. Requires compatible grids; otherwise resamples
phi_j onto phi_i's grid via trilinear interpolation.
"""
# Product values phi_i .* phi_j as an (nx,ny,nz) array on phi_i's grid. Compatible grids ->
# direct pointwise product; otherwise resample phi_j onto phi_i's grid (trilinear, NaN->0).
function _pair_density_array(dg_i, dg_j)
    if dg_i === dg_j || datagrids_compatible(dg_i, dg_j)
        return dg_i.values .* dg_j.values
    end
    Minv_j = _datagrid_affine(dg_j)[3]
    prod = similar(dg_i.values)
    nx, ny, nz = dg_i.nx, dg_i.ny, dg_i.nz
    for ix in 1:nx, iy in 1:ny, iz in 1:nz
        p = grid_point(dg_i, ix, iy, iz)
        vj = _datagrid_trilinear_value(dg_j, Minv_j, p)
        prod[ix, iy, iz] = dg_i.values[ix, iy, iz] * (isnan(vj) ? 0.0 : vj)
    end
    return prod
end

function pair_density_source(xsf_i::AbstractString, xsf_j::AbstractString; tol::Real = 0.0)
    _, dg_i = read_xsf(xsf_i)
    xsf_i == xsf_j && return VolumeSource(dg_i, dg_i.values .* dg_i.values; tol = tol)
    _, dg_j = read_xsf(xsf_j)
    return VolumeSource(dg_i, _pair_density_array(dg_i, dg_j); tol = tol)
end

# true iff every source is sampled on identical grid points (=> one FMM tree can serve all)
function _sources_share_positions(vss::AbstractVector)
    length(vss) <= 1 && return true
    p1 = vss[1].positions
    for k in 2:length(vss)
        (size(vss[k].positions) == size(p1) && vss[k].positions == p1) || return false
    end
    return true
end

"""
    _rhs_volume_sources(interface, vss::Vector{VolumeSource}, far::SCTLFarField; screen_boxes, screen_epses,
                        screen_eps_out) -> N×K matrix

Column k is the BIE right-hand side of source `vss[k]`, screened using `screen_boxes`, `screen_epses`
and `screen_eps_out`. The resulting source is passed to `rhs_dielectric_box3d` with `eps_src = 1`. When all screened sources share their grid
points, one ParticleFMM tree serves all K densities (`_point_charge_fields`); otherwise each source is its own call.
"""
function _rhs_volume_sources(
    interface::DielectricInterface{P, Float64},
    vss::Vector{<:VolumeSource{Float64, 3}},
    far::SCTLFarField;
    screen_boxes::Union{Nothing, Vector{<:NamedTuple}} = nothing,
    screen_epses::Union{Nothing, Vector{Float64}} = nothing,
    screen_eps_out::Float64 = 1.0,
) where {P <: Union{FlatPanel{Float64,3},TensorPanel{Float64}}}
    n_points = num_points(interface)
    K = length(vss)
    K == 0 && return zeros(Float64, n_points, 0)
    _require_screen_boxes(screen_boxes, screen_epses)
    screened = [screened_volume_source(screen_boxes, screen_epses, screen_eps_out, vs, SharpScreening())
                for vs in vss]
    _sources_share_positions(screened) ||
        return reduce(hcat, [rhs_dielectric_box3d(interface, sv, 1.0, far) for sv in screened])
    # shared grid: one tree for all K densities (the per-source formula, the same points and charges)
    sources = first(_volume_source_fmm_sources(screened[1]))
    charges = reduce(vcat, [permutedims(last(_volume_source_fmm_sources(sv))) for sv in screened])     # K × Ns
    targets, normals = _interface_targets_normals(interface)
    g = _point_charge_fields(far, sources, charges, targets; grad = true)                             # 3 × N × K
    F = Matrix{Float64}(undef, n_points, K)
    @inbounds for k in 1:K, i in 1:n_points
        F[i, k] = normals[1, i] * g[1, i, k] + normals[2, i] * g[2, i, k] + normals[3, i] * g[3, i, k]
    end
    return F
end

"""
    dielectric_diagonal_scaling(interface) -> Vector{Float64}

Diagonal right preconditioner `P = G⁻¹` for the dielectric BIE operator
`A = G + Dᵀ + Cᵀ`, where the contrast term is `G = diag(t_P)` with
`t_P = ½(ε_out+ε_in)/(ε_out−ε_in)` per panel (this is `−½γ_P` in the paper's sign
convention; the code carries the opposite sign in BOTH `A` and the RHS). Entry `i` is
`1/t_{P(i)}`, so `A P = I + (Dᵀ+Cᵀ)P` has its spectrum in one cluster at 1 rather than
one cluster per distinct contrast.

Two properties worth knowing before using it:

  * `|γ| > 1` for any pair of positive permittivities, so `|1/t| < 2`: the scaling is
    uniformly bounded and cannot amplify a row.
  * It is a no-op whenever the geometry has a single contrast, since then `P` is a
    scalar multiple of `I` and GMRES is invariant under scalar scaling of `(A, F)`.
    Expect *identical* iteration counts on single-box problems.

It clusters the spectrum of a multi-material geometry; it does NOT help the
`|γ| → 1` (conductor) limit, where the eigenvalues of `I + (Dᵀ+Cᵀ)P` migrate toward 0.
"""
function dielectric_diagonal_scaling(interface::DielectricInterface{P, Float64}) where {P <: AbstractPanel}
    s = Vector{Float64}(undef, num_points(interface))
    offset = 0
    for i in 1:length(interface.panels)
        eps_in = interface.eps_in[i]; eps_out = interface.eps_out[i]
        np = num_points(interface.panels[i])
        t = dielectric_tau(eps_in, eps_out)
        for j in 1:np
            s[offset + j] = 1 / t
        end
        offset += np
    end
    return s
end

"""
    solve_dielectric_box3d_block(interface, vss::Vector{VolumeSource};
                                 screen_boxes, screen_epses, screen_eps_out = 1.0, kw...) -> (Σ, stats)

Low-level multi-RHS solve on a prebuilt shared interface: builds the operator and the N×K RHS (SCTL's FMM at
`fmm_tol`, one tree for sources on one grid), then block-GMRES solves A Σ = F for the layer densities Σ (N×K).
Pass the dielectric boxes and permittivities with `screen_boxes`, `screen_epses` and `screen_eps_out`.

The near and self interactions of the box mesh use [`GCQNearQuad`](@ref)`(quad_tol = up_tol)`.
`max_order` and `correct_edges`, of the former upsampling quadrature,
are accepted for compatibility and ignored.

`precondition` (default `true`) applies the diagonal contrast scaling of
[`dielectric_diagonal_scaling`](@ref) as a RIGHT preconditioner. Right rather than left so
that block GMRES keeps minimizing the true residual `‖F − AΣ‖` and `rtol` retains its
meaning; `Krylov.block_gmres` applies `N` to the returned solution, so `Σ` needs no
post-scaling. Same solution, fewer iterations: 1.6–2.1× on the multi-material benchmark of
`examples/diag_precond_experiment.jl`, and exactly a no-op for a single-contrast geometry.

`far` and `near` select operator backends (see [`dielectric_operator`](@ref)). The default far field is
`SCTLFarField(tol = fmm_tol)`, which applies the K columns one after another on one tree. An explicitly supplied
legacy `FlatPanel` interface defaults to `SCTLNearCorrection(tol = up_tol)`.
"""
function solve_dielectric_box3d_block(
    interface::DielectricInterface{P, Float64},
    vss::Vector{<:VolumeSource{Float64, 3}};
    fmm_tol::Float64 = 1e-9, up_tol::Float64 = 1e-9, max_order::Int = 8,
    rtol::Float64 = 1e-10, atol::Float64 = 0.0, itmax::Int = 500,
    precondition::Bool = true, correct_edges::Bool = true,
    screen_boxes::Union{Nothing, Vector{<:NamedTuple}} = nothing,
    screen_epses::Union{Nothing, Vector{Float64}} = nothing,
    screen_eps_out::Float64 = 1.0,
    far::Union{Nothing, FarField} = nothing, near = nothing,
) where {P <: Union{FlatPanel{Float64,3},TensorPanel{Float64}}}
    isempty(vss) || _require_screen_boxes(screen_boxes, screen_epses)
    if near === nothing
        near = P <: TensorPanel ? GCQNearQuad(quad_tol = up_tol) : SCTLNearCorrection(tol = up_tol)
    end
    op = dielectric_operator(interface; far = something(far, SCTLFarField(tol = fmm_tol)), near)
    F = _rhs_volume_sources(interface, vss, SCTLFarField(tol = fmm_tol);
        screen_boxes = screen_boxes, screen_epses = screen_epses, screen_eps_out = screen_eps_out)
    N = precondition ? Diagonal(dielectric_diagonal_scaling(interface)) : I
    return Krylov.block_gmres(op, F; N = N, rtol = rtol, atol = atol, itmax = itmax)
end

"""
    four_index_matrix(interface, sources, Σ; lhs_tol, volume_tol, screen_boxes, screen_epses,
                      screen_eps_out = 1.0, c_pad = 5.0, potential = nothing) -> K×K

Four-index contraction `V[a,b] = ∫ ρ_a (u_inc[ρ_b] + u[σ_b])` for `K` sources sharing one
interface. `Σ` is the `N × K` density matrix from [`solve_dielectric_box3d_block`](@ref).
The incident term `u_inc` uses a [`PrecomputedVolumeField`](@ref) of each screened source (tolerance
`volume_tol`, padding `c_pad`). Pass `screen_boxes` and `screen_epses` for volume screening. The exterior
permittivity `screen_eps_out` defaults to 1. The induced term `u[σ]` uses the [`PotentialEvaluator`](@ref)
given by `potential`. The default is [`SCTLPotential`](@ref)`(tol = lhs_tol)` for
`FlatPanel` interfaces and [`GCQPotential`](@ref)`(quad_tol = lhs_tol, far = SCTLFarField(tol = lhs_tol))` for
`TensorPanel` interfaces.
`range_factor` (of the former HCubature evaluator) is accepted and ignored. Targets are the quadrature points of
`sources[1]`, so all sources must share one grid.
"""
function four_index_matrix(interface, sources::Vector{<:VolumeSource{Float64, 3}},
        Σ::AbstractMatrix; lhs_tol::Float64, volume_tol::Float64, c_pad::Float64 = 5.0,
        range_factor::Float64 = 5.0, potential::Union{Nothing, PotentialEvaluator} = nothing,
        screen_boxes::Union{Nothing, Vector{<:NamedTuple}} = nothing,
        screen_epses::Union{Nothing, Vector{Float64}} = nothing,
        screen_eps_out::Float64 = 1.0)
    K = length(sources)
    K == 0 && return zeros(Float64, 0, 0)
    _require_screen_boxes(screen_boxes, screen_epses)
    targets = sources[1].positions
    ev = potential === nothing ? _default_potential(interface, lhs_tol) : potential
    pottrg = potential_operator(ev, interface, targets)
    u_inc = Vector{Vector{Float64}}(undef, K)
    for b in 1:K
        sb = screened_volume_source(screen_boxes, screen_epses, screen_eps_out, sources[b], SharpScreening())
        fld = PrecomputedVolumeField(sb; tol = volume_tol, c_pad = c_pad, compute_grad = false)
        u_inc[b] = volume_field_potential(fld, targets)
    end
    tw = [sources[a].weights .* sources[a].density for a in 1:K]
    V = Matrix{Float64}(undef, K, K)
    for b in 1:K
        φb = u_inc[b] .+ (pottrg * Σ[:, b])
        for a in 1:K
            V[a, b] = dot(tw[a], φb)
        end
    end
    return V
end

