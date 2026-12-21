include("../references/split_sphere_reference.jl")
include("../references/split_sphere_rows.jl")
include("../references/lens12_rows.jl")

function split_sphere_row_panel()
    g = CurvedGeometry(lens_patches(1.0, π / 2, π / 2, 2.0, 8.0, 1.0))
    mesh = BI._blas_single(() -> curved_gcq_mesh(g; nlev = 3, n_quad = 8, tol = 1e-12))
    panels = mesh.interface.panels
    k = findfirst(i -> mesh.panel_patch[i] <= 5 && panels[i].kind == :edge, eachindex(panels))
    return panels[k]
end

function contract_gcq_literal(P, fine)
    return (; fine.on, dt = contract_fine_row(P, fine.dt), sl = contract_fine_row(P, fine.sl))
end

@testset "Lens p12 corner own row" begin
    P = lens12_row_panel()
    ref = contract_gcq_literal(P, LENS12_OWN_ROW)
    test_curved_own_row(P, 277, ref)
end

# R25: Endpoint curvature amplifies the copy's tail error at u₀ ≤ 1e-11.
# Three times the measured errors serve as a regression tripwire, and 1e-9 is the contract.
@testset "Split-sphere near-edge rows" begin
    S = split_sphere_row_panel()
    ss = S.ru.segs
    s1, s5 = ss[1][2], ss[5][2]
    targets = ((1.5s1, 0.37), (s1, 0.37), (s5, 0.0))
    # Same-chart errors with the local self region and the 3e-16 copy tail threshold.
    measured_dt_errors = (1.136445e-11, 5.383903e-13, 1.367772e-10)
    D = BI._gcq_curved_diam(S)
    ws = BI._CurvedNearWS(S)
    for (on, fine, measured) in zip(targets, SPLIT_SPHERE_NEAR_EDGE_ROWS, measured_dt_errors)
        ref = contract_gcq_literal(S, fine)
        @test on == fine.on && on[1] <= 1e-11
        x = BI.curved_lpoint(S, on...)
        n = BI.curved_frame(S, on...)[3]
        @test abs(dot(n, S.anchor .+ x)) ≈ 1
        rd = BI.gcq_curved_row(:dt, S, x; n, on, ws)
        rs = BI.gcq_curved_row(:sl, S, x; on, ws)
        @test gcq_row_error(:dt, rd, ref.dt, ref.sl, D) <= min(3 * measured, 1e-9)
        @test gcq_row_error(:sl, rs, ref.sl, ref.sl, D) <= 1e-12
    end
end
