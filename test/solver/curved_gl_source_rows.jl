using DielectricBIE, LinearAlgebra, Test
import DielectricBIE as BI

@testset "Prepared GL source rows preserve contact and offset" begin
    ready = isdefined(BI, :_GLCurvedNear)
    @test ready
    if ready
        r = BI.gl_tensor_rule(8)
        chart(u, v) = (u, v, (u^2 + v^2) / 8)
        tangents(u, v) = ((1, 0, u / 4), (0, 1, v / 4))
        P = CurvedPanel((0.0, 0.0, 0.0), chart, r, r; dmap = tangents)
        itf = DielectricInterface([P], [4.0], [1.0])
        c = (0.42, 0.53)
        x = collect(BI.curved_lpoint(P, c...))
        n = BI.curved_frame(P, c...)[3]
        zero_offset = (0.0, 0.0, 0.0)
        offset = 1e-7 .* n
        targets = hcat(collect(P.points[7]), x, x .+ offset, x .- offset)
        normals = hcat(collect(P.normals[7]), collect(n), collect(n), collect(n))
        owners = [[BI._owner_of(P, 1, 7, 8)], BI._Owner[], BI._Owner[], BI._Owner[]]
        hb = BI._snap_floor(itf.panels)
        q = GCQNearQuad(reuse = false)
        strip = BI._GLCurvedNear(q; bernstein = false)
        exact = BI._ExactCurvedNear(q)
        policy = BI._NodeRulePolicy(0.0)
        for kernel in (:dt, :sl)
            N = kernel === :dt ? normals : nothing
            ts, R, stats = BI._near_panel_blocks(itf, kernel, targets, N, owners;
                q = strip, policy, hbox = hb, node_rule = false)
            ref_ts, ref, _ = BI._near_panel_blocks(itf, kernel, targets, N, owners;
                q = exact, policy, hbox = hb, node_rule = false)
            @test ts == ref_ts == [[1, 2, 3, 4]]
            @test stats.gl_near_rows == 4
            @test stats.self_rows == 2
            for i in 1:4
                @test sum(abs, R[1][i, :] - ref[1][i, :]) <= 1e-12 * sum(abs, ref[1][i, :])
            end
            ts_corrected, corrected, _ = BI._near_panel_blocks(itf, kernel, targets, N, owners;
                q = strip, policy, hbox = hb)
            @test ts_corrected == ts
            expected = copy(R[1])
            BI._sub_node_rule!(expected, P.points, P.weights, ts[1], targets, N, kernel, policy)
            @test corrected[1] == expected
        end
        @test_throws ArgumentError BI._curved_gl_prepared_target(c, zero_offset, n, false)
        @test_throws ArgumentError BI._curved_gl_prepared_target(c, offset, n, true)
        @test !BI._curved_gl_prepared_target(c, offset, n, false).normal_at_foot
        @test BI._curved_gl_prepared_target(c, zero_offset, n, true).normal_at_foot
    end
end

@testset "Off-chart GL strips repair the constrained foot at a skew edge" begin
    r = BI.gl_tensor_rule(8)
    chart(u, v) = (u + 2v, v, 0.0)
    tangents(u, v) = ((1.0, 0.0, 0.0), (2.0, 1.0, 0.0))
    P = CurvedPanel((0.0, 0.0, 0.0), chart, r, r; dmap = tangents)
    itf = DielectricInterface([P], [4.0], [1.0])
    X = reshape([0.55, -1e-4, 1e-4], 3, 1)
    normals = reshape([0.0, 0.0, 1.0], 3, 1)
    owners = [BI._Owner[]]
    q = GCQNearQuad(reuse = false)
    strip = BI._GLCurvedNear(q; bernstein = false)
    exact = BI._ExactCurvedNear(q)
    policy = BI._NodeRulePolicy(0.0)
    cfg = BI._near_config(q, itf)
    g = BI._fit_builder_surrogate(BI._builder_geom(P, cfg), strip)
    placed = BI._panel_targets(itf.panels, [g], 1, [1], X, normals, owners, :dt)
    foot, status = BI._curved_batch_target(g, placed, 1, Val(:dt))
    _, residual = BI._curved_gl_near_projected_step(g.surrogate, foot.c, foot.w)
    @test status === BI._BATCH_PLACED
    @test residual / g.diam < 1e-12
    for kernel in (:dt, :sl)
        N = kernel === :dt ? normals : nothing
        ts, R, stats = BI._near_panel_blocks(itf, kernel, X, N, owners; q = strip, policy, node_rule = false)
        ref_ts, ref, _ = BI._near_panel_blocks(itf, kernel, X, N, owners; q = exact, policy, node_rule = false)
        @test ts == ref_ts == [[1]]
        @test stats.gl_near_rows == 1
        @test sum(abs, R[1] - ref[1]) <= 1e-12 * sum(abs, ref[1])
    end
end
