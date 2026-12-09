# DielectricBIE.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://xuanzhaogao.github.io/DielectricBIE.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://xuanzhaogao.github.io/DielectricBIE.jl/dev/)
[![Build Status](https://github.com/xuanzhaogao/DielectricBIE.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/xuanzhaogao/DielectricBIE.jl/actions/workflows/CI.yml?query=branch%3Amain)

DielectricBIE.jl solves Laplace problems with three-dimensional dielectric interfaces using
boundary integral equations. It provides single- and double-layer operators, panel-based
quadrature with adaptive refinement, FMM acceleration with near-field correction, volume
charge sources, many-right-hand-side (block) solves, and a batched four-index integral
pipeline that can run distributed across a cluster.

For box geometries it resolves edge singularities with generalized Chebyshev quadrature
built from the exact edge powers, handles several touching or separated bodies of any
contrast, including perfect conductors (`eps_in = Inf`), and imposes each body's total
charge (Gauss's law) so that high-contrast solves stay accurate.

## Versions

The `main` branch holds the released code, which produced the results of *Adaptive Boundary-Integral Computation of Screened Coulomb Integrals in Dielectric Environments*.
New features are developed on the [`dev`](https://github.com/xuanzhaogao/DielectricBIE.jl/tree/dev)
branch and documented in the [development docs](https://xuanzhaogao.github.io/DielectricBIE.jl/dev/):
generalized Chebyshev quadrature (GCQ) edge panels built from the exact edge-singularity powers,
several touching or separated bodies solved with a total-charge constraint per body, and perfect
conductors. They will be released from `main` once complete.

## Installation

Requires Julia 1.10 or later. To install the development version, first develop and build the unregistered
SCTL.jl fork, then install DielectricBIE from its repository. The registered DielectricBIE 0.1.0 release predates
the SCTL dependency.

```julia
using Pkg
Pkg.develop(url = "https://github.com/xuanzhaogao/SCTL.jl")
Pkg.build("SCTL")
Pkg.add(url = "https://github.com/xuanzhaogao/DielectricBIE.jl", rev = "dev")
```

For a portable SCTL build on x86-64 CPUs with AVX2, set `ENV["SCTL_JL_MARCH"] = "-march=x86-64-v3"` before
`Pkg.build("SCTL")`. A native (`-march=native`) build from an AVX-512 machine crashes with “Illegal instruction” on CPUs without AVX-512.

## Quickstart

```julia
using DielectricBIE

# single_dielectric_box3d(Lx, Ly, Lz, n_quad, l_ec, eps_in, eps_out[, T])
interface = single_dielectric_box3d(1.2, 0.8, 0.6, 4, 0.2, 4.0, 1.0, Float64)
lhs = lhs_dielectric_box3d(interface)
rhs = rhs_dielectric_box3d(interface, PointSource((0.1, 0.1, 0.1), 1.0), 4.0)

sigma = solve_lu(lhs, rhs)
```

## Documentation

The [documentation](https://xuanzhaogao.github.io/DielectricBIE.jl/dev/) covers:

- [Getting started](https://xuanzhaogao.github.io/DielectricBIE.jl/dev/) — 3D quickstart.
- [User guide](https://xuanzhaogao.github.io/DielectricBIE.jl/dev/guide/) — FMM-accelerated solves,
  GCQ edge panels, several bodies, high contrast and perfect conductors, volume sources and
  precomputed fields, many right-hand sides, four-index integrals, visualization.
- [Lattice campaigns](https://xuanzhaogao.github.io/DielectricBIE.jl/dev/campaign/) — batched,
  restartable four-index runs, with optional distributed/Slurm execution.
- [API reference](https://xuanzhaogao.github.io/DielectricBIE.jl/dev/api/)
- [Development](https://xuanzhaogao.github.io/DielectricBIE.jl/dev/development/) — tests and docs builds.

## Tests

Run `test/runtests.jl` from an environment with DielectricBIE, SCTL.jl, and the test dependencies.

- **Quick** uses `BI_TEST_LEVEL=quick`. CI runs this level with two threads.
- **Default** runs the standard suite with both level variables unset.
- **Full** uses `BI_RUN_FULL_TESTS=1`, which takes precedence over the quick setting.

Run the full suite before merging on Genoa or another AVX-512 or AVX2 host with an SCTL build for that CPU.
See the setup and commands in [Development](https://xuanzhaogao.github.io/DielectricBIE.jl/dev/development/#Tests).

## License

MIT. See `LICENSE`.
