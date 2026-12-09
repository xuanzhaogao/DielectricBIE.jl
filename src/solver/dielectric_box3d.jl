function lhs_dielectric_box3d(interface::DielectricInterface{P, T}) where {P <: AbstractPanel, T}
    D_transpose = laplace3d_DT(interface)
    Lhs = D_transpose
    offset = 0
    for i in 1:length(interface.panels)
        panel = interface.panels[i]
        eps_in = interface.eps_in[i]
        eps_out = interface.eps_out[i]
        n_pts = num_points(panel)
        t = dielectric_tau(eps_in, eps_out)
        for j in 1:n_pts
            Lhs[offset + j, offset + j] += t
        end
        offset += n_pts
    end
    return Lhs
end
const Lhs_dielectric_box3d = lhs_dielectric_box3d # backward compat

function rhs_dielectric_box3d(interface::DielectricInterface{P, T}, ps::PointSource{T, 3}, eps_src::T) where {P <: AbstractPanel, T}
    src = ps.point
    q = ps.charge
    n_points = num_points(interface)
    Rhs = zeros(T, n_points)
    for (i, point) in enumerate(eachpoint(interface))
        Rhs[i] = - q * laplace3d_grad(src, point.panel_point.point, point.panel_point.normal) / eps_src
    end
    return Rhs
end

function rhs_dielectric_box3d(interface::DielectricInterface{P, T}, vs::VolumeSource{T, 3}, eps_src::T) where {P <: AbstractPanel, T}
    positions = vs.positions
    n_points = num_points(interface)
    Rhs = zeros(T, n_points)
    for (i, point) in enumerate(eachpoint(interface))
        acc = zero(T)
        for s in eachindex(vs.density)
            pos = (positions[1, s], positions[2, s], positions[3, s])
            acc += vs.weights[s] * vs.density[s] *
                laplace3d_grad(pos, point.panel_point.point, point.panel_point.normal)
        end
        Rhs[i] = -acc / eps_src
    end
    return Rhs
end

"""
    rhs_dielectric_box3d(interface, vs::VolumeSource; screen_boxes, screen_epses, screen_eps_out = 1)

Screen the volume source using the supplied dielectric boxes and assemble its right-hand side.
The same screening geometry can be supplied as positional arguments
`rhs_dielectric_box3d(interface, screen_boxes, screen_epses, screen_eps_out, vs)`.
"""
function rhs_dielectric_box3d(interface::DielectricInterface{P, T}, vs::VolumeSource{T, 3};
                              screen_boxes::Union{Nothing, Vector{<:NamedTuple}} = nothing,
                              screen_epses::Union{Nothing, Vector{T}} = nothing,
                              screen_eps_out::T = one(T)) where {T, P <: Union{FlatPanel{T,3},TensorPanel{T}}}
    _require_screen_boxes(screen_boxes, screen_epses)
    return rhs_dielectric_box3d(interface, screen_boxes, screen_epses, screen_eps_out, vs)
end
const Rhs_dielectric_box3d = rhs_dielectric_box3d # backward compat

"""
    rhs_dielectric_box3d(interface, vs::VolumeSource, eps_src, far::FarField)

Right-hand side of a volume source (its quadrature points as point charges) at the interface nodes, by the
far-field evaluator `far` ([`point_charge_field`](@ref)): `SCTLFarField(tol = tol)`, SCTL's FMM. Accurate where the
nodes are well separated from the source support (point charges); near it use `PrecomputedVolumeField`.
"""
function rhs_dielectric_box3d(interface::DielectricInterface{P, Float64}, vs::VolumeSource{Float64, 3},
                              eps_src::Float64, far::FarField) where {P <: AbstractPanel}
    length(vs.density) == 0 && return zeros(Float64, num_points(interface))
    sources, charges = _volume_source_fmm_sources(vs)
    targets, normals = _interface_targets_normals(interface)
    g = point_charge_field(far, sources, charges, targets; grad = true)
    return [(normals[1, i] * g[1, i] + normals[2, i] * g[2, i] + normals[3, i] * g[3, i]) / eps_src
            for i in axes(targets, 2)]
end

function rhs_dielectric_box3d_hybrid(
    interface::DielectricInterface{P, Float64},
    vs::VolumeSource{Float64, 3},
    eps_src::Float64,
    fmm_tol::Float64;
    tkm_kmax::Union{Nothing, Float64} = nothing,
    c_pad::Float64 = 5.0,
) where {P <: AbstractPanel}
    n_points = num_points(interface)
    n_sources = length(vs.density)
    n_sources == 0 && return zeros(Float64, n_points)
    c_pad > 0 || throw(ArgumentError("c_pad must be positive"))

    sources, charges = _volume_source_fmm_sources(vs)

    targets, normals = _interface_targets_normals(interface)

    h = _estimate_source_spacing(vs)
    resolved_tkm_kmax = isnothing(tkm_kmax) ? _estimate_tkm3dc_kmax(h) : tkm_kmax
    resolved_tkm_kmax > 0 || throw(ArgumentError("tkm_kmax must be positive"))
    is_near = _classify_near_far_targets(targets, vs; c_pad = c_pad)
    rhs, n_near, n_far = _rhs_volume_targets_hybrid(
        sources,
        charges,
        targets,
        normals,
        eps_src,
        fmm_tol,
        resolved_tkm_kmax,
        is_near,
    )

    @info "rhs box3d hybrid evaluation, source points: $n_sources, near targets: $n_near, far targets: $n_far"
    # Match the sign convention used by rhs_dielectric_box3d.
    return -rhs
end
const Rhs_dielectric_box3d_hybrid = rhs_dielectric_box3d_hybrid # backward compat

"""
    rhs_dielectric_box3d_field(interface, field, eps_src) -> Vector

Dielectric-interface RHS assembled from a `PrecomputedVolumeField`
(in-box targets: type-2 NUFFT on stored coefficients; out-of-box: FMM at the
field tolerance). Drop-in alternative to `rhs_dielectric_box3d_hybrid`
when the same source density is used for many assemblies/evaluations.
Returns the same sign convention as `rhs_dielectric_box3d` (an internal negation is applied to match).
"""
function rhs_dielectric_box3d_field(
    interface::DielectricInterface{P, Float64},
    field::PrecomputedVolumeField{Float64},
    eps_src::Float64,
) where {P <: AbstractPanel}
    targets, normals = _interface_targets_normals(interface)
    # _rhs_volume_targets_field returns the same sign as _rhs_volume_targets_hybrid;
    # negate to match the sign convention of rhs_dielectric_box3d_hybrid (and
    # rhs_dielectric_box3d).
    return -_rhs_volume_targets_field(field, targets, normals, eps_src)
end

# --- Multi-box convenience overloads with automatic background screening ---

function rhs_dielectric_box3d(
    interface::DielectricInterface{P, T},
    boxes::Vector{<:NamedTuple},
    epses::Vector{T},
    eps_out::T,
    vs::VolumeSource{T, 3},
) where {T, P <: Union{FlatPanel{T,3},TensorPanel{T}}}
    return rhs_dielectric_box3d(interface, screened_volume_source(boxes, epses, eps_out, vs, SharpScreening()), one(T))
end

function rhs_dielectric_box3d_hybrid(
    interface::DielectricInterface{P, Float64},
    boxes::Vector{<:NamedTuple},
    epses::Vector{Float64},
    eps_out::Float64,
    vs::VolumeSource{Float64, 3},
    fmm_tol::Float64;
    tkm_kmax::Union{Nothing, Float64} = nothing,
    c_pad::Float64 = 5.0,
) where {P <: Union{FlatPanel{Float64,3},TensorPanel{Float64}}}
    return rhs_dielectric_box3d_hybrid(interface, screened_volume_source(boxes, epses, eps_out, vs, SharpScreening()), 1.0, fmm_tol; tkm_kmax = tkm_kmax, c_pad = c_pad)
end
