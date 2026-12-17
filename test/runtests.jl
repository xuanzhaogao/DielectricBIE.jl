# SCTL and FINUFFT are OpenMP codes: unset, every call starts one OpenMP thread per core on top of Julia's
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
BLAS.set_num_threads(1)
using Test

@testset "DielectricBIE.jl" begin
    run_full = get(ENV, "BI_RUN_FULL_TESTS", "0") == "1"
    quick = !run_full && get(ENV, "BI_TEST_LEVEL", "") == "quick"

    # utilities
    include("utils/linear_algebra.jl")
    include("utils/barycentric.jl")
    include("utils/best_grid.jl")
    include("utils/edge_gcq.jl")
    # The interpolation and family accuracy sweeps build high-order GCQ rules and BigFloat references.
    if !quick
        include("utils/gcq_global_interpolation.jl")
        include("utils/gcq_fine_interpolation.jl")
        include("utils/gcq_family_accuracy.jl")
    end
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
    # The GL aspect-ratio tests build larger curved and graded box meshes.
    if !quick
        include("core/gl_panels.jl")
    end
    include("shape/curved_geometry.jl")
    # near_api.jl covers small polyhedron corrections. These files exercise mesh refinement and volume grids.
    if !quick
        include("shape/polyhedron_mesh.jl")
        include("shape/volume_field.jl")
        include("shape/volume_field_window.jl")
    end

    # kernel functions
    include("kernel/laplace3d.jl")
    include("kernel/curved_geometry_ops.jl")
    include("kernel/curved_target_placement.jl")
    include("kernel/curved_surrogate.jl")
    include("kernel/curved_gl_omission.jl")
    include("kernel/duffy.jl")
    # Curved near-row tests sweep parameters against numerical references.
    if !quick
        include("kernel/gcq_curved_near.jl")
    end
    include("kernel/product_near_geometry.jl")
    if quick
        include("solver/product_near_action.jl")     # assembled cancellation and cutoff regression
    else
        # Near-row references, reuse and assembly sweeps, including the cross-process builder hashes.
        include("kernel/product_near_walk.jl")
        include("kernel/near_tables.jl")
        include("kernel/product_near_rows.jl")
        include("kernel/product_near_self.jl")
        include("solver/product_near_reuse.jl")
        include("solver/product_near_select.jl")
        include("solver/product_near_build.jl")       # includes the same cutoff regression
    end
    include("solver/product_near_snap.jl")
    include("solver/near_builder_curved.jl")
    include("solver/curved_gl_source_rows.jl")
    include("solver/curved_batch_source_rows.jl")
    include("solver/curved_exact_builder.jl")
    include("solver/curved_batch_placement.jl")
    include("solver/curved_strict_rotated_row.jl")
    if !quick
        include("solver/curved_recovery_hash.jl")
    end
    include("solver/curved_batch_rule_sharing.jl")
    include("solver/curved_batch_schedule.jl")
    include("solver/curved_omission_list.jl")
    include("solver/curved_sl_contact.jl")
    include("solver/curved_gl_admission.jl")
    include("solver/curved_surrogate_builder.jl")
    include("solver/curved_surrogate_gcq.jl")
    # Independent planar reference rows include difficult contact cases.
    if !quick
        include("solver/planar_near_rows.jl")
    end

    # Full only: adaptive box RHS and geometry convergence.
    if run_full
        include("shape/box3d.jl")
    end

    # Multi-box integration and mesh compatibility fixtures cover larger meshes.
    if !quick
        include("shape/multi_box3d.jl")
        include("shape/box3d_mesh_same_nodes.jl")
    end

    # Dense box reference comparisons sweep orders and near rows.
    if !quick
        include("solver/dielectric_box3d_gcq.jl")
    end
    include("solver/dielectric_boxes_gcq.jl")         # small GCQ solves
    include("solver/dielectric_block_precond.jl")
    # Capacitance, potential and refinement studies use larger meshes or high-precision references.
    if !quick
        include("solver/box_capacitance_gcq.jl")
        include("solver/product_near_potential.jl")
        include("solver/gcq_target_refine.jl")
        include("kernel/laplace3d_tensor_near_row.jl")
        include("solver/multi_box3d_gcq.jl")
        include("shape/test_box3d_merged_gcq.jl")
    end

    # The larger block solves and lattice batches exercise multi-RHS scaling.
    if !quick
        include("solver/multi_rhs.jl")
        include("solver/multi_rhs_vector.jl")
        include("solver/lattice_batch.jl")
    end
    include("solver/batch_io.jl")
    include("solver/deprecated_wrappers.jl")
    include("solver/near_api.jl")                    # includes small polyhedron C and potential cases

    # operator backends (far field x near quadrature)
    include("ext/sctl_hard_dependency.jl")
    include("ext/sctl.jl")                          # dense and off-surface potential accuracy regressions
    # Full curved solves and the large close-pair FMM fixture.
    if !quick
        include("ext/sctl_curved.jl")
        include("ext/sctl_far_close.jl")
    end

    # campaign
    include("campaign/toml_input.jl")
    include("campaign/geometry.jl")
    include("campaign/manifest.jl")
    include("campaign/v_output.jl")
    include("campaign/tasks.jl")
    # Campaign mode comparisons run several quadrature and surface-correction variants.
    if !quick
        include("campaign/gcq.jl")
        include("campaign/gcq_cut.jl")
        include("campaign/surface_dl.jl")
        include("campaign/gcq_surface.jl")
    end
    include("campaign/campaign_small_vs_old.jl")
    # Near/far campaign comparison builds both paths on the same fixture.
    if !quick
        include("campaign/gcq_nearfar.jl")
    end
    # Full only: file-backed serial and distributed campaign pipelines.
    if run_full
        include("campaign/pipeline.jl")
        include("campaign/distributed_ext.jl")
    end

    # Full only: dense 3D solver integration and volume-source studies.
    if run_full
        include("solver/dielectric_box3d.jl")
    end
end
