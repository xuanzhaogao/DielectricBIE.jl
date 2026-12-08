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
