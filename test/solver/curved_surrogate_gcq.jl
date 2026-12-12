using DielectricBIE, LinearAlgebra, Test
import DielectricBIE as BI

isdefined(@__MODULE__, :lens_patches) || include("../shape/lens_patches.jl")
isdefined(@__MODULE__, :CURVED_NEAR_GCQ_ROWS) || include("../fixtures/curved_near_rows.jl")

@testset "Surrogate curved builder preserves weighted GCQ rows" begin
    lens = CurvedGeometry(lens_patches(1.0, π / 3, π / 3, 4.0, 4.0, 1.0))
    itf = curved_gcq_mesh(lens; nlev = 0, n_quad = 8, tol = 1e-6).interface
    cases = filter(c -> c.source == 1, CURVED_NEAR_GCQ_ROWS)
    cols = BI.panel_column_ranges(itf)
    js = [cols[c.owner][c.node] for c in cases]
    owners = BI._node_owners(itf)[js]
    X, N = BI._node_coords(itf)
    q = BI._SurrogateCurvedNear(GCQNearQuad(reuse = false); gcq = true)
    policy = BI._NodeRulePolicy(0.0)
    for kernel in (:dt, :sl)
        normals = kernel === :dt ? N[:, js] : nothing
        ts, rows, st = BI._near_panel_blocks(itf, kernel, X[:, js], normals, owners;
                                            sources = [1], q, policy, node_rule = false)
        @test ts[1] == collect(eachindex(cases))
        @test st.surrogate_rows == length(cases)
        @test st.stencil_rows == 0
        for (i, c) in enumerate(cases)
            ref = getproperty(c.positioned === nothing ? c : c.positioned, kernel)
            @test norm(rows[1][i, :] - ref, 1) <= 1e-12 * norm(ref, 1)
        end
    end
end
