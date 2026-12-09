# Development

The package depends on SCTL.jl, which is not registered: an environment that holds the package needs SCTL.jl added
first (`Pkg.develop(url = "https://github.com/xuanzhaogao/SCTL.jl")`), and `Pkg.test()` does not work.

## Tests

Run `test/runtests.jl` from a shared environment holding SCTL.jl, the package and the test dependencies, as CI does
(`.github/workflows/CI.yml` lists them):

```sh
julia --project=@sctl -e 'using Pkg; Pkg.develop(url = "https://github.com/xuanzhaogao/SCTL.jl");
    Pkg.develop(path = ".");
    Pkg.add(["Test", "Random", "LinearAlgebra", "SparseArrays", "Serialization", "Distributed", "SlurmClusterManager",
             "FastGaussQuadrature", "HCubature", "Krylov", "SpecialFunctions", "StaticArrays",
             "CRC32c", "Logging"]);
    Pkg.build("SCTL")'
```

| Level | Setting | Coverage |
| --- | --- | --- |
| Quick | `BI_TEST_LEVEL=quick` | CI runs unit and API tests, small integration cases, and the SCTL regressions on two threads. |
| Default | Both level variables unset | Runs the standard suite, including larger meshes, convergence, and cross-process determinism tests. |
| Full | `BI_RUN_FULL_TESTS=1` | Adds the box geometry, 3D dense solver, and serial and distributed campaign pipeline tests. |

Run the full suite before merging on Genoa or another AVX-512 or AVX2 host with an SCTL build for that CPU.
`BI_RUN_FULL_TESTS=1` takes precedence over `BI_TEST_LEVEL`.

```sh
BI_TEST_LEVEL=quick OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TKM3D_FINUFFT_NTHREADS=2 \
    julia --project=@sctl -t 2 test/runtests.jl
OMP_NUM_THREADS=8 julia --project=@sctl -t 8 test/runtests.jl
BI_RUN_FULL_TESTS=1 OMP_NUM_THREADS=8 julia --project=@sctl -t 8 test/runtests.jl
```

## Documentation

```sh
julia --project=docs -e 'using Pkg; Pkg.develop(url = "https://github.com/xuanzhaogao/SCTL.jl"); Pkg.build("SCTL");
    Pkg.develop(path = "."); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

The built site is written to `docs/build/`.

## Branches

Development happens on `dev`: open pull requests against `dev`, not `main`. `main` only
receives `dev` when a release is cut, and registered versions are tagged from it. CI runs on
pull requests and on pushes to both branches; the `dev` documentation is built from `dev`, the
`stable` documentation from release tags.
