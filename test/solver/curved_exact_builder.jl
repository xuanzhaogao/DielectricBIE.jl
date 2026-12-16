@testset "Curved exact builder routes both tensor families to the chart rules" begin
    r = BI.gl_tensor_rule(4)
    z, w = gausslegendre(4)
    u = vcat((1 .+ z) ./ 4, (3 .+ z) ./ 4)
    q = BI.TensorRule1D(u, vcat(w, w) .* u.^(-1 / 3) ./ 4,
                        [(0.0, 0.5), (0.5, 1.0)], z, w,
                        Matrix(Diagonal(cbrt.(u))), -1 / 3)
    for (ru, kind) in ((r, :gl), (q, :gcq))
        chart(u, v) = (u, v, (u^2 + v^2) / 8)
        tangents(u, v) = ((one(u), zero(u), u / 4), (zero(v), one(v), v / 4))
        P = CurvedPanel((0.0, 0.0, 0.0), chart, ru, r; dmap = tangents, kind)
        itf = DielectricInterface([P], [4.0], [1.0])
        node = kind === :gl ? 5 : 21
        x = (0.375, 0.625, 0.25)
        n = (0.0, 0.0, 1.0)
        X = hcat(collect(P.points[node]), collect(x))
        N = hcat(collect(P.normals[node]), collect(n))
        owners = [[BI._owner_of(P, 1, node, 4)], BI._Owner[]]
        selection = BI._ExactCurvedNear(GCQNearQuad(reuse = false))
        ts, blocks, stats = BI._near_panel_blocks(itf, :dt, X, N, owners;
            q = selection, policy = BI._NodeRulePolicy(0.0), node_rule = false)
        @test ts == [[1, 2]]
        expected = zeros(length(P.points), 2)
        if kind === :gl
            BI._curved_gl_exact_self_rows!(view(expected, :, 1:1), P, [node], Val(:dt))
            BI._curved_gl_exact_near_row!(view(expected, :, 2), P, x, n, Val(:dt))
        else
            BI._curved_gcq_exact_self_row!(view(expected, :, 1), P, node, Val(:dt))
            BI._curved_gcq_exact_near_row!(view(expected, :, 2), P, x, n, Val(:dt))
        end
        @test only(blocks) == transpose(expected)
        counts = kind === :gl ? (1, 1, 0, 0) : (0, 0, 1, 1)
        @test values(stats.curved_exact_rows) == counts
        @test all(iszero, values(stats.curved_certificate_exits))
        @test stats.curved_certificate_work == (gcq_own_fallbacks = 0,
            gl_self_interpolated_retries = 0, gl_self_embedded_retries = 0,
            gl_close_window_retries = 0, gl_unanchored_rejections = 0,
            gl_near_lease_rejections = 0, gcq_near_lease_rejections = 0,
            gl_float64_anchors = 0, gcq_dd_anchor_fallbacks = 0,
            dd_placed_feet = 0, dd_placement_fallbacks = 0,
            gl_self_input_limited = 0, gl_self_absolute_zero = 0, admission_angle_fallbacks = 0,
            gl_self_local_frame_rows = 0, gl_self_local_frame_rejections = 0, gl_self_planar_rows = 0,
            gl_self_original_chart_rows = 0, gl_self_original_chart_failures = 0,
            exact_foot_free_rows = 0, exact_foot_repairs = 0, exact_foot_repair_failures = 0,
            exact_foot_free_cells = 0, interval_exceptions = Dict{DataType, Int}())
        @test stats.t_curved_exact_rows > 0
        @test stats.t_curved_exact_foot_free == 0
        @test stats.t_curved_gcq_own_fallbacks == 0
    end
end
