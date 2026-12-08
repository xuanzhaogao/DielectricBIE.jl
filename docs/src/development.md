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
             "FastGaussQuadrature", "HCubature", "Krylov", "LegendrePolynomials", "SpecialFunctions", "StaticArrays",
             "CRC32c", "Logging"]);
    Pkg.build("SCTL")'
OMP_NUM_THREADS=8 julia --project=@sctl -t 8 test/runtests.jl
```

The default run covers the fast tests. Set `BI_RUN_FULL_TESTS=1` for the full suite, including the box geometry,
2D and 3D dense solver, and campaign pipeline tests:

```sh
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
