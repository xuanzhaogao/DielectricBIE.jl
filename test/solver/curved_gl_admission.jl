using DielectricBIE, LinearAlgebra, Random, Test
import DielectricBIE as BI

@testset "Fitted curved admission defaults" begin
    q = GCQNearQuad()
    @test !BI._uses_bernstein(BI._SurrogateCurvedNear(q))
    @test !BI._uses_bernstein(BI._GLCurvedNear(q))
end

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
        @test norm(Bnew[1][1, :] - B[1][1, :], 1) <= 1e-12 * norm(B[1][1, :], 1)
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

@testset "Curved Bernstein omission against exact builder" begin
    q = GCQNearQuad(reuse = false)
    policy = BI._NodeRulePolicy(0.0)
    r = BI.gl_tensor_rule(12)
    rectangle(u, v) = (u, 0.25v, 0.0 * u)
    sector(u, v) = ((0.2 + 0.8v) * cos(2u - 1), (0.2 + 0.8v) * sin(2u - 1), 0.0 * u)
    fixtures = (
        ("rectangle", rectangle, (2.7523344499156024, 0.08879586094684194, -0.6895598576132944)),
        ("sector", sector, (-1.34955686695936, -1.4076351211934124, 0.22381785435664486)),
    )
    for (name, chart, counterexample) in fixtures
        @testset "$name" begin
            P = CurvedPanel((0.0, 0.0, 0.0), chart, r, r)
            itf = DielectricInterface{typeof(P), Float64}([P], [4.0], [1.0])
            cf = BI._near_config(q, itf)
            legacy, (center, radius) = BI._builder_sel(P, cf)
            selector = BI._curved_bernstein_selector(P, legacy, cf.quad_tol)
            diam = BI._CurvedGeom(P).diam
            rng = MersenneTwister(3)
            targets = [counterexample]
            # Sample the difficult part of the legacy list where the Bernstein
            # estimate alone permits omission, with varied feet and distances.
            for _ in 1:5000
                x = (center[1] + (2rand(rng) - 1) * 0.9radius,
                     center[2] + (2rand(rng) - 1) * 0.9radius,
                     center[3] + (2rand(rng) - 1) * 0.9radius)
                BI._isnear(legacy, x) && !BI._bernstein_keep(P, selector, center, diam, x) && push!(targets, x)
                length(targets) == 17 && break
            end
            @test length(targets) == 17
            X = reduce(hcat, collect.(targets))
            directions = map(targets) do x
                u, v, _ = BI._curved_closest(P, x)
                return normalize(collect(x .- P.lmap(u, v)))
            end
            aligned = reduce(hcat, directions)
            transverse = reduce(hcat, [normalize([-d[2], d[1], 0.0]) for d in directions])
            owners = [BI._Owner[] for _ in targets]
            for (kernel, N) in ((:sl, nothing), (:dt, aligned), (:dt, transverse))
                exact, B, _ = BI._near_panel_blocks(itf, kernel, X, N, owners;
                    q = BI._ExactCurvedNear(q), policy, node_rule = false)
                retained, _, _ = BI._near_panel_blocks(itf, kernel, X, N, owners;
                    q = BI._BernsteinCurvedNear(q), policy, node_rule = false)
                @test exact[1] == collect(eachindex(targets))
                if kernel === :dt && N === aligned
                    @test 1 in retained[1]
                end
                node_error = copy(B[1])
                BI._sub_node_rule!(node_error, P.points, P.weights, exact[1], X, N, kernel, policy)
                for (j, t) in enumerate(exact[1])
                    t in retained[1] && continue
                    @test sum(abs, view(node_error, j, :)) <= 1e-12 * sum(abs, view(B[1], j, :))
                end
            end
        end
    end
end
