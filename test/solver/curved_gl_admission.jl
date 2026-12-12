using DielectricBIE, LinearAlgebra, Test
import DielectricBIE as BI

@testset "Opt-in curved Bernstein admission" begin
    r = BI.gl_tensor_rule(12)
    f(u, v) = (u, v, (u^2 + v^2) / 1024)
    q = GCQNearQuad(η_gcq = 4.0, reuse = false)
    policy = BI._NodeRulePolicy(0.0)
    owners = [BI._Owner[], BI._Owner[]]
    function admission_rows(P, q, X; policy = policy)
        itf = DielectricInterface{typeof(P), Float64}([P], [4.0], [1.0])
        return BI._near_panel_blocks(itf, :sl, X, nothing, owners; q, policy, node_rule = false)
    end
    for shift in (0.0, 1000.0)
        P = CurvedPanel((shift, shift, shift), f, r, r)
        X = shift .+ [0.5 0.5; 0.5 0.5; 0.1 3.0]
        exact = BI._ExactCurvedNear(q)
        candidate = BI._BernsteinCurvedNear(q)
        ts, B, _ = admission_rows(P, exact, X)
        new, Bnew, _ = admission_rows(P, candidate, X)
        @test ts == [[1, 2]] && new == [[1]]
        @test Bnew[1][1, :] == B[1][1, :]
        node_error = copy(B[1])
        BI._sub_node_rule!(node_error, P.points, P.weights, ts[1], X, nothing, :sl, policy)
        @test norm(node_error[2, :], 1) <= 1e-12 * norm(B[1][2, :], 1)
        @test first(admission_rows(P, candidate, X; policy = BI._NodeRulePolicy(4.0))) == ts
    end

    wavy(u, v) = (u, v, 0.3sin(13u) * sin(11v))
    P = CurvedPanel((0.0, 0.0, 0.0), wavy, r, r)
    X = [0.5 0.5; 0.5 0.5; 1.1 3.0]
    @test first(admission_rows(P, BI._BernsteinCurvedNear(q), X)) ==
          first(admission_rows(P, BI._ExactCurvedNear(q), X))

    P = CurvedPanel((0.0, 0.0, 0.0), f, r, r)
    cap = BI._BernsteinCurvedNear(GCQNearQuad(max_depth = 0))
    @test_throws "depth cap" admission_rows(P, cap, [0.5 0.5; 0.5 0.5; 0.01 0.2])
end
