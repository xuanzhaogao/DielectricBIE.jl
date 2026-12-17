using DielectricBIE, LinearAlgebra, Test
import DielectricBIE as BI

isdefined(@__MODULE__, :curved_near_polynomial_panel) || include("../fixtures/curved_near_rows.jl")
isdefined(@__MODULE__, :CURVED_NEAR_STORED_TARGET_ROWS) ||
    include("../fixtures/curved_near_stored_rows.jl")

@testset "Surrogate curved builder produces GL self and offset rows" begin
    P = curved_near_polynomial_panel(4)
    itf = DielectricInterface{typeof(P), Float64}([P], [4.0], [1.0])
    cases = filter(c -> c.p == 4, CURVED_NEAR_GL_ROWS)
    X = hcat((collect(c.x) for c in cases)...)
    N = hcat((collect(c.normal) for c in cases)...)
    own = BI._node_owners(itf)
    owners = [c.owner == 0 ? BI._Owner[] : own[c.node] for c in cases]
    q = BI._SurrogateCurvedNear(GCQNearQuad(reuse = false); bernstein = false)
    policy = BI._NodeRulePolicy(0.0)
    for kernel in (:dt, :sl)
        ts, rows, st = BI._near_panel_blocks(itf, kernel, X, kernel === :dt ? N : nothing, owners;
                                            q, policy, node_rule = false)
        @test ts == [collect(eachindex(cases))]
        @test st.surrogate_panels == 1
        @test st.surrogate_rows == length(cases)
        @test st.stencil_rows == 1
        for (i, c) in enumerate(cases)
            ref = getproperty(c, kernel)
            @test norm(rows[1][i, :] - ref, 1) <= 1e-12 * norm(ref, 1)
        end
    end
end

isdefined(@__MODULE__, :lens_patches) || include("../shape/lens_patches.jl")

@testset "Close cross-panel Dᵀ displacements match the exact geometry" begin
    lens = CurvedGeometry(lens_patches(1.0, π / 3, π / 3, 4.0, 4.0, 1.0))
    itf = curved_gcq_mesh(lens; nlev = 1, n_quad = 8, tol = 1e-6).interface
    P = itf.panels[1]
    j = 121
    X = reshape(collect(P.points[j]), 3, 1)
    N = reshape(collect(P.normals[j]), 3, 1)
    owners = [[BI._owner_of(P, 1, j, length(P.rv.x))]]
    q = GCQNearQuad(reuse = false)
    policy = BI._NodeRulePolicy(0.0)
    exact = BI._ExactCurvedNear(q)
    approx = BI._SurrogateCurvedNear(q; bernstein = false)
    te, B, _ = BI._near_panel_blocks(itf, :dt, X, N, owners; sources = [3],
                                     q = exact, policy, node_rule = false)
    ts, A, st = BI._near_panel_blocks(itf, :dt, X, N, owners; sources = [3],
                                      q = approx, policy, node_rule = false)
    @test te == ts && ts[3] == [1]
    @test st.surrogate_rows == 1
    ref = CURVED_NEAR_STORED_TARGET_ROWS.cross_panel
    @test max(ref.placed.order_delta.dt, ref.stored.order_delta.dt) <= 2e-13
    @test norm(vec(A[3]) - ref.placed.dt, 1) <= 1e-12 * norm(ref.placed.dt, 1)
    @test norm(vec(B[3]) - ref.stored.dt, 1) <= 1e-12 * norm(ref.stored.dt, 1)
end
