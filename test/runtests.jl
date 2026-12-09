# SCTL, FMM2D and FINUFFT are OpenMP codes: unset, every call starts one OpenMP thread per core on top of Julia's
# threads, and an FMM of a few hundred points takes a second instead of milliseconds. Set before the libraries load.
haskey(ENV, "OMP_NUM_THREADS") || (ENV["OMP_NUM_THREADS"] = string(Threads.nthreads()))

# The package depends on SCTL.jl, which is not registered, so Pkg.test() cannot install it: the tests run from an
# environment that holds it, as in CI (docs/src/development.md)
Base.find_package("SCTL") === nothing &&
    error("""the tests need SCTL.jl, which this environment lacks (it is not registered: Pkg.test() cannot install it).
             Run test/runtests.jl from an environment with SCTL.jl, DielectricBIE and the test dependencies, as CI does:
                 using Pkg; Pkg.develop(url = "https://github.com/xuanzhaogao/SCTL.jl"); Pkg.develop(path = ".")
                 Pkg.add([...the test dependencies in .github/workflows/CI.yml...]); Pkg.build("SCTL")
             then `OMP_NUM_THREADS=8 julia --project=<that environment> -t 8 test/runtests.jl`
             (docs/src/development.md).""")

using DielectricBIE
using SCTL       # (a dependency of the package: the tests call some of its functions directly)
using LinearAlgebra
using Test
include("fixtures/flat_box3d.jl")

@testset "DielectricBIE.jl" begin
    run_full = get(ENV, "BI_RUN_FULL_TESTS", "0") == "1"


    # utilities
    include("utils/linear_algebra.jl")
    include("utils/barycentric.jl")
    include("utils/quad_order.jl")
    include("utils/best_grid.jl")
    include("utils/edge_gcq.jl")
    include("utils/gcq_global_interpolation.jl")      # the global GCQ interpolant (retained SVD data, global_interp!)
    include("utils/gcq_fine_interpolation.jl")        # the fine-grid interpolant against the global one; ninterp
    include("utils/gcq_family_accuracy.jl")           # component-resolved training, density_tol rank, certificate
    include("utils/fftw_threads.jl")
    include("utils/threads.jl")                       # _tforeach
    # visualization helpers
    include("visualization/extensions.jl")

    # core
    include("core/panels.jl")
    include("core/block_corrections.jl")
    include("solver/far_close_direct.jl")             # _close_direct! (direct far field, FMM close nodes)
    include("core/sources.jl")
    include("core/source_geometry.jl")
    include("core/tensor_panels.jl")
    include("core/curved_panels.jl")
    include("core/gl_panels.jl")
    include("shape/curved_geometry.jl")
    include("shape/polyhedron_mesh.jl")
    include("shape/volume_field.jl")
    include("shape/volume_field_window.jl")

    # kernel functions
    include("kernel/laplace2d.jl")
    include("kernel/laplace3d.jl")
    include("kernel/curved_geometry_ops.jl")
    include("kernel/duffy.jl")
    include("kernel/gcq_curved_near.jl")
    include("kernel/product_near_geometry.jl")
    include("kernel/product_near_walk.jl")            # the near traversal; the row references (near_reference.jl)
    include("kernel/near_tables.jl")                  # the near tables: Gauss-Jacobi rules, publication, cluster moments
    include("kernel/product_near_rows.jl")            # the moment builder and the leaf contraction: rows vs references
    include("kernel/product_near_self.jl")            # self rows: the owned-cell Duffy rectangle and its complement's walk
    include("solver/product_near_reuse.jl")           # guarded reuse: the exact and the distance-gated tier
    include("solver/product_near_select.jl")          # the near predicate (gcq_near) and its enclosure, vs the baseline
    include("solver/product_near_build.jl")           # the one builder, the node-rule policy, the one CSC writer
                                                      # (absorbs the planar assembly tests)
    include("solver/product_near_snap.jl")            # snapping: potential targets onto nodes, their owners
    include("solver/planar_near_rows.jl")             # the planar builders on the traversal: rows vs references, contact

    # shape functions
    if run_full
        include("shape/box3d.jl")
    end

    # multi-box 3d
    include("shape/multi_box3d.jl")
    include("shape/box3d_mesh_same_nodes.jl")

    # single box with GCQ edge panels (tensor panels, FMM + near corrections)
    include("solver/dielectric_box3d_gcq.jl")
    include("solver/dielectric_boxes_gcq.jl")
    include("solver/box_capacitance_gcq.jl")
    include("solver/product_near_potential.jl")      # potentials on the one builder (absorbs gcq_batched_potential.jl)
    include("solver/gcq_target_refine.jl")
    include("kernel/laplace3d_tensor_near_row.jl")
    include("solver/multi_box3d_gcq.jl")

    # multi-rhs solver
    include("solver/multi_rhs.jl")
    include("solver/multi_rhs_vector.jl")
    include("solver/lattice_batch.jl")
    include("solver/batch_io.jl")
    include("solver/deprecated_wrappers.jl")
    include("solver/near_api.jl")

    # operator backends (far field x near quadrature)
    include("ext/sctl_hard_dependency.jl")
    include("ext/sctl.jl")
    include("ext/sctl_curved.jl")
    include("ext/sctl_far_close.jl")
    include("ext/sctl_gl.jl")
    include("ext/sctl_rounding.jl")

    # campaign
    include("campaign/toml_input.jl")
    include("campaign/geometry.jl")
    include("campaign/manifest.jl")
    include("campaign/v_output.jl")
    include("campaign/tasks.jl")
    include("campaign/gcq.jl")
    include("campaign/gcq_cut.jl")
    include("campaign/surface_dl.jl")
    include("campaign/gcq_surface.jl")
    include("campaign/campaign_small_vs_old.jl")
    include("campaign/gcq_nearfar.jl")
    if run_full
        include("campaign/pipeline.jl")
        include("campaign/distributed_ext.jl")
    end

    # solver functions
    if run_full
        include("solver/dielectric_box2d.jl")
        include("solver/dielectric_box3d.jl")
    end
end
