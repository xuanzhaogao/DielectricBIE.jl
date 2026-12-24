# DielectricBIE.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://xuanzhaogao.github.io/DielectricBIE.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://xuanzhaogao.github.io/DielectricBIE.jl/dev/)
[![Build Status](https://github.com/xuanzhaogao/DielectricBIE.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/xuanzhaogao/DielectricBIE.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![arXiv](https://img.shields.io/badge/arXiv-2612.32916-b31b1b.svg)](https://arxiv.org/abs/2612.32916)

DielectricBIE.jl solves three-dimensional electrostatic (Laplace transmission) problems with piecewise-constant
permittivities and perfect conductors, using boundary integral equations. It implements the solver of
[*A boundary integral electrostatics solver for polyhedral domains using generalized Chebyshev edge
quadratures*](https://arxiv.org/abs/2612.32916) (X. Gao, J. Kaye, A. Barnett, 2026).

The surface charge is singular at edges. The package computes the singular powers of every edge, including edges where
several materials meet, and builds a generalized Chebyshev quadrature (GCQ) for them. The mesh is then refined toward
the corners only. In the paper, this gives 13 to 15 digits in about 10 to 100 seconds on one node for capacitances and
polarizabilities of polyhedra.

## Features

- Polyhedra and boxes, separate or sharing faces and edges, of any permittivities, and perfect conductors.
- High-order Nyström discretization with GCQ edge panels and adaptive near-field quadrature.
- FMM-accelerated GMRES through SCTL and PVFMM, with total-charge constraints for conductors and high contrast.
- Volume charges, many right-hand sides, and screened four-index Coulomb integrals, also distributed over a cluster.

## Installation

Requires Julia 1.10 or later.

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

For the capacitance of a cube and the polarizability of a two-material body, as in the paper, run
[`examples/polyhedra_paper.jl`](examples/polyhedra_paper.jl).

## Documentation

- [Polyhedra](https://xuanzhaogao.github.io/DielectricBIE.jl/stable/polyhedra/): the method of the paper, its
  parameters, and how to reproduce its results.
- [User guide](https://xuanzhaogao.github.io/DielectricBIE.jl/stable/guide/): boxes, conductors, volume charges, many
  right-hand sides, operators and quadratures, visualization.
- [Lattice campaigns](https://xuanzhaogao.github.io/DielectricBIE.jl/stable/campaign/): large four-index calculations.
- [API reference](https://xuanzhaogao.github.io/DielectricBIE.jl/stable/api/) and
  [development notes](https://xuanzhaogao.github.io/DielectricBIE.jl/stable/development/).

[CHANGELOG.md](CHANGELOG.md) lists the changes from version 0.1, some of them breaking.

## Citation

If you use this package, please cite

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

## License

MIT. See [LICENSE](LICENSE).
