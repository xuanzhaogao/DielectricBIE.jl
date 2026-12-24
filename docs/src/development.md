# Development

SCTL.jl is an unregistered hard dependency. Use a shared environment for the tests because
`Pkg.test()` cannot resolve SCTL from a registry. See [Installation](index.md#Installation) for
the C++ build and the `SCTL_JL_MARCH` setting.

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

Run the full suite before merging, using an SCTL build compatible with the test host.
`BI_RUN_FULL_TESTS=1` takes precedence over `BI_TEST_LEVEL`.

```sh
BI_RUN_FULL_TESTS=0 BI_TEST_LEVEL=quick OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TKM3D_FINUFFT_NTHREADS=2 \
    julia --project=@sctl -t 2 test/runtests.jl
env -u BI_TEST_LEVEL -u BI_RUN_FULL_TESTS OMP_NUM_THREADS=8 julia --project=@sctl -t 8 test/runtests.jl
BI_RUN_FULL_TESTS=1 OMP_NUM_THREADS=8 julia --project=@sctl -t 8 test/runtests.jl
```

## Documentation

```sh
julia --project=docs -e 'using Pkg; Pkg.develop(url = "https://github.com/xuanzhaogao/SCTL.jl"); Pkg.build("SCTL");
    Pkg.develop(path = "."); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

The build runs the doctests and writes the site to `docs/build/`. To run only the doctests:

```sh
julia --project=docs -e 'using DielectricBIE, Documenter;
    DocMeta.setdocmeta!(DielectricBIE, :DocTestSetup, :(using DielectricBIE); recursive = true);
    doctest(DielectricBIE)'
```

## Branches

Development happens on `dev`: open pull requests against `dev`, not `main`. `main` only
receives `dev` when a release is cut, and registered versions are tagged from it. CI runs on
pull requests and on pushes to both branches; the `dev` documentation is built from `dev`, the
`stable` documentation from release tags.

## Releases

1. Branch from `dev`, set `version` in `Project.toml`, add the version to `CHANGELOG.md`, and open a pull request to `main`.
2. Run the full tests and `examples/polyhedra_paper.jl`, and merge once CI passes.
3. Tag the merge commit, which also builds the `stable` documentation:
   `gh release create v<version> --target main --title v<version>`.
4. Merge `main` back into `dev`.

Once SCTL.jl is registered, replace step 3 by a comment `@JuliaRegistrator register` on the merge commit. TagBot then
creates the tag and the release.
