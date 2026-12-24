```@meta
CurrentModule = DielectricBIE
```

# DielectricBIE.jl

DielectricBIE.jl solves three-dimensional electrostatic (Laplace transmission) problems with piecewise-constant
permittivities and perfect conductors, using boundary integral equations. It implements the solver of

> X. Gao, J. Kaye, A. Barnett, *A boundary integral electrostatics solver for polyhedral domains using generalized
> Chebyshev edge quadratures*, [arXiv:2612.32916](https://arxiv.org/abs/2612.32916) (2026).

The surface charge is singular at edges. The package computes the singular powers of every edge, including edges where
several materials meet, and builds a generalized Chebyshev quadrature (GCQ) for them. The mesh is then refined toward
the corners only.

- [Polyhedra](polyhedra.md): the method of the paper, its parameters, and how to reproduce its results.
- [User guide](guide.md): boxes, several bodies and conductors, volume charges, many right-hand sides, operators and
  quadratures, visualization.
- [Complex permittivity](complex.md) covers oscillatory edge rules and a lossy cube in a uniform field.
- [Lattice campaigns](campaign.md): batched, restartable four-index calculations across a cluster.
- [API reference](api.md): every exported function and type.
- [Development](development.md): tests, documentation builds and releases.

## Features

- GCQ rules for any junction of dielectric and perfectly conducting sectors ([`junction_powers`](@ref),
  [`edge_gcq_rule`](@ref)), including high-contrast edges where the density power approaches −1.
- Meshers for polyhedra ([`polyhedron_mesh`](@ref)) and for one or several boxes
  ([`single_dielectric_box3d_gcq`](@ref), [`multi_dielectric_box3d_gcq`](@ref)). A face shared by two bodies is meshed
  once.
- FMM far field through SCTL and PVFMM, with adaptive near-field quadrature ([`dielectric_operator`](@ref)).
- Total-charge constraints per body, which keep conductor and high-contrast solves accurate
  ([`solve_dielectric_boxes_gcq`](@ref)).
- Potentials on and off the surface ([`potential_operator`](@ref)).
- Volume charges, with a reusable spectral representation of their field ([`PrecomputedVolumeField`](@ref)).
- Block solves for many right-hand sides, and screened four-index Coulomb integrals.
- Optional plots through a Makie extension.

## Installation

DielectricBIE.jl requires Julia 1.10 or later.

Version 0.2 depends on [SCTL.jl](https://github.com/xuanzhaogao/SCTL.jl), which is not registered yet, so install both
from GitHub. `Pkg.add("DielectricBIE")` still gives version 0.1.0, without the GCQ solver.

```julia
using Pkg
Pkg.develop(url = "https://github.com/xuanzhaogao/SCTL.jl")
Pkg.build("SCTL")                      # compiles its C++ library
Pkg.add(url = "https://github.com/xuanzhaogao/DielectricBIE.jl")
```

The library is compiled for the CPU of the build machine and crashes with an illegal instruction on CPUs without the
same instruction set. For a portable build, set `ENV["SCTL_JL_MARCH"] = "-march=x86-64-v3"` before `Pkg.build`.

SCTL's library is being packaged as a prebuilt binary
([JuliaPackaging/Yggdrasil#16037](https://github.com/JuliaPackaging/Yggdrasil/pull/16037)). Installation will then need
no local compilation.

## Quickstart

```julia
using DielectricBIE

# a dielectric box, ε = 10 in vacuum, with a point charge inside
eps_in = 10.0
rule = edge_gcq_rule(eps_in, 1.0; tol = 1e-12)                          # quadrature for its edge singularity
interface = single_dielectric_box3d_gcq(1.0, 1.0, 1.0, eps_in, 1.0; nlev = 3, n_quad = 8, rule)

A = dielectric_operator(interface; far = SCTLFarField(tol = 1e-12))     # FMM + near-field correction
b = rhs_dielectric_box3d(interface, PointSource((0.1, 0.15, 0.2), 1.0), eps_in)
σ, stats = solve_dielectric_box3d_gcq(A, b, interface; rtol = 1e-12)    # GMRES

# the potential induced by the surface charge at a point outside
u = potential_operator(GCQPotential(far = :direct), interface, reshape([0.0, 0.0, 2.0], 3, 1)) * σ
```

`u` holds the potential of the surface charge. For the total, add that of the point charge in its own medium,
1/(4π `eps_in` |x − x₀|). The edges need no refinement:
`nlev` counts the dyadic levels toward the corners, and `n_quad` is the Gauss–Legendre order. Continue with
[Polyhedra](polyhedra.md) for other shapes, or the [User guide](guide.md) for boxes.

## Citation

```bibtex
@misc{GaoKayeBarnett2026,
  title         = {A boundary integral electrostatics solver for polyhedral domains using generalized {Chebyshev} edge quadratures},
  author        = {Gao, Xuanzhao and Kaye, Jason and Barnett, Alex},
  year          = {2026},
  eprint        = {2612.32916},
  archivePrefix = {arXiv},
  primaryClass  = {math.NA}
}
```

Version 0.1.0 produced the results of the earlier paper on screened electron repulsion integrals with adaptive
Gauss–Legendre panels, by X. Gao, M. Rösner, J. Kaye and A. Barnett, [arXiv:2610.26745](https://arxiv.org/abs/2610.26745).
