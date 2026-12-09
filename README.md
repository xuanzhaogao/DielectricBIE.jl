# DielectricBIE.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://xuanzhaogao.github.io/DielectricBIE.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://xuanzhaogao.github.io/DielectricBIE.jl/dev/)
[![Build Status](https://github.com/xuanzhaogao/DielectricBIE.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/xuanzhaogao/DielectricBIE.jl/actions/workflows/CI.yml?query=branch%3Amain)

DielectricBIE.jl solves Laplace problems with three-dimensional dielectric interfaces using
boundary integral equations. It provides single- and double-layer operators, panel-based
quadrature with adaptive refinement, SCTL/PVFMM acceleration with GCQ near-field correction, volume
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

Requires Julia 1.10 or later. On `dev`, SCTL.jl is an unregistered hard dependency. Develop and build it
first, then install DielectricBIE from its repository. The registered DielectricBIE 0.1.0 release predates
the SCTL dependency.

```julia
using Pkg
Pkg.develop(url = "https://github.com/xuanzhaogao/SCTL.jl")
Pkg.build("SCTL")
Pkg.add(url = "https://github.com/xuanzhaogao/DielectricBIE.jl", rev = "dev")
```

`Pkg.build("SCTL")` compiles the C++ shim with `-march=native` by default. The resulting library crashes
with an illegal instruction on CPUs that lack the instruction set it was built for. For a portable build,
set `ENV["SCTL_JL_MARCH"]` before building, for example to `"-march=x86-64-v3"` for x86-64-v3 CPUs.
The [installation guide](https://xuanzhaogao.github.io/DielectricBIE.jl/dev/#Installation) tracks the planned `sctl_capi_jll`.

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

Set up the `@sctl` test environment with DielectricBIE, SCTL.jl, and the test dependencies.
See [Development](https://xuanzhaogao.github.io/DielectricBIE.jl/dev/development/#Tests).

```sh
# Quick, as in CI
BI_RUN_FULL_TESTS=0 BI_TEST_LEVEL=quick OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TKM3D_FINUFFT_NTHREADS=2 \
    julia --project=@sctl -t 2 test/runtests.jl
# Default
env -u BI_TEST_LEVEL -u BI_RUN_FULL_TESTS OMP_NUM_THREADS=8 julia --project=@sctl -t 8 test/runtests.jl
# Full, run before merging
BI_RUN_FULL_TESTS=1 OMP_NUM_THREADS=8 julia --project=@sctl -t 8 test/runtests.jl
```

## License

MIT. See `LICENSE`.
