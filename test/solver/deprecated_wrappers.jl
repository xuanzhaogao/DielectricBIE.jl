# The old entry points kept for scripts (src/deprecated.jl): thin wrappers over GCQPotential and GCQNearQuad. The
# in-house upsampling, adaptive-quadtree and HCubature near code they used to call is gone, and so is the SCTL path of
# SCTLCurvedNearQuad's GCQ panels; the operators of the removed far field went with it (Task 5.2).
using DielectricBIE
import DielectricBIE as BI
using LinearAlgebra, Random
using Test

@testset "wrappers kept for old scripts" begin
    rng = MersenneTwister(5)
    itf = single_dielectric_box3d(1.0, 1.0, 1.0, 8, 0.5, 4.0, 1.0, Float64)
    N = BI.num_points(itf)
    x = randn(rng, N)

    # the off-surface single layer
    T = [0.1 0.6 -0.2; 0.2 0.0 0.3; 0.9 0.1 0.5005]
    P = potential_operator(GCQPotential(quad_tol = 1e-10, far = SCTLFarField(tol = 1e-10)), itf, T)
    @test laplace3d_pottrg_near(itf, (0.1, 0.2, 0.9), x, 1e-10) ≈
          (potential_operator(GCQPotential(quad_tol = 1e-10, far = SCTLFarField(tol = 1e-10)), itf, [0.1; 0.2; 0.9;;]) * x)[1]
    @test laplace3d_pottrg_near(itf, (0.1, 0.2, 0.9), x, 1e-10; range_factor = 2.0) ≈ (P * x)[1]

    # the curved near quadrature: GCQNearQuad(quad_tol = tol) itself (===), its other keywords ignored (@test_deprecated
    # checks the warning under --depwarn=yes, and only runs the call otherwise)
    @test_deprecated r"GCQNearQuad" SCTLCurvedNearQuad(tol = 1e-10)
    @test SCTLCurvedNearQuad(tol = 1e-8, order = 16, η = 3.0, ε_rel = 1e-6) === GCQNearQuad(quad_tol = 1e-8)
    @test SCTLCurvedNearQuad() === GCQNearQuad(quad_tol = 1e-10)               # its tol's default

    # the in-house near code and its entry points without a wrapper are gone
    for name in (:UpsampledNearQuad, :HCubaturePotential, :SCTLProxyNearQuad, :build_neighbor_list,
                 :build_target_neighbor_list, :AdaptiveConfig, :laplace3d_DT_corrections,
                 :laplace3d_pottrg_corrections_hcubature, :_refine_interface_for_targets,
                 :_refined_interface_prolongation,
                 # and the forms of the removed far field (dielectric_operator with SCTLFarField replaces them)
                 :lhs_dielectric_box3d_fmm3d_corrected, :Lhs_dielectric_box3d_fmm3d_corrected,
                 :batched_lhs_dielectric_box3d_fmm3d_corrected, :BatchedDielectricOperator,
                 :laplace3d_DT_fmm3d_corrected, :laplace3d_DT_fmm3d_corrected_hcubature, :laplace3d_D_fmm3d_corrected,
                 :laplace3d_pottrg_fmm3d_corrected_hcubature, :lhs_dielectric_box3d_gcq_fmm3d,
                 :rhs_dielectric_box3d_fmm3d, :lhs_dielectric_box3d_fmm3d, :laplace3d_DT_fmm3d, :laplace3d_D_fmm3d,
                 :laplace3d_pottrg_fmm3d, :FMM3DFarField, :FMM3DDTFar)
        @test !isdefined(DielectricBIE, name)
    end
end
