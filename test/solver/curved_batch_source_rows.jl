using DielectricBIE, LinearAlgebra, Test
using FastGaussQuadrature: gausslegendre
import DielectricBIE as BI

@testset "Curved builder batches GL and weighted GCQ rows" begin
    batch_ready = isdefined(BI, :_BatchCurvedNear)
    @test batch_ready
    if batch_ready
        r = BI.gl_tensor_rule(8)
        z, wz = gausslegendre(6)
        u = vcat((1 .+ z) ./ 4, (3 .+ z) ./ 4)
        wu = vcat(wz, wz) .* u.^(-1 / 3) ./ 4
        rq = BI.TensorRule1D(u, wu, [(0.0, 0.5), (0.5, 1.0)], z, wz,
                             Matrix(Diagonal(u.^(1 / 3))), -1 / 3)
        chart(u, v) = (u, v, (u^2 + v^2) / 8)
        tangents(u, v) = ((one(u), zero(u), u / 4), (zero(v), one(v), v / 4))
        q = GCQNearQuad(reuse = false)
        policy = BI._NodeRulePolicy(0.0)
        for (rule, kind) in ((r, :gl), (rq, :gcq))
            P = CurvedPanel((0.0, 0.0, 0.0), chart, rule, r; dmap = tangents, kind = kind)
            itf = DielectricInterface([P], [4.0], [1.0])
            c = (0.42, 0.53)
            x = BI.curved_lpoint(P, c...)
            n = BI.curved_frame(P, c...)[3]
            node = kind === :gl ? 7 : 55
            X = hcat(collect(P.points[node]), collect(x .+ 0.03 .* n), collect(x .- 0.03 .* n))
            Nrm = hcat(collect(P.normals[node]), collect(n), collect(n))
            owners = [[BI._owner_of(P, 1, node, 8)], BI._Owner[], BI._Owner[]]
            for kernel in (:dt, :sl)
                N = kernel === :dt ? Nrm : nothing
                ts, actual, stats = BI._near_panel_blocks(itf, kernel, X, N, owners;
                    q = BI._BatchCurvedNear(q), policy, batch = 1, node_rule = false)
                ref_ts, ref, _ = BI._near_panel_blocks(itf, kernel, X, N, owners;
                    q = BI._ExactCurvedNear(q), policy, node_rule = false)
                @test ts == ref_ts == [[1, 2, 3]]
                @test (stats.gl_near_rows, stats.gcq_near_rows) == (kind === :gl ? (3, 0) : (0, 3))
                @test iszero(sum(values(stats.batch_walk)))
                @test stats.self_rows == 1
                for i in 1:3
                    @test sum(abs, actual[1][i, :] - ref[1][i, :]) <= 1e-12 * sum(abs, ref[1][i, :])
                end
                tsc, corrected, _ = BI._near_panel_blocks(itf, kernel, X, N, owners;
                    q = BI._BatchCurvedNear(q), policy)
                expected = copy(actual[1])
                BI._sub_node_rule!(expected, P.points, P.weights, ts[1], X, N, kernel, policy)
                @test tsc == ts && corrected[1] == expected

                owned_indices = 1:1
                owned_normals = N === nothing ? nothing : N[:, owned_indices]
                _, owned, owned_stats = BI._near_panel_blocks(
                    itf, kernel, X[:, owned_indices], owned_normals, owners[owned_indices];
                    q = BI._BatchCurvedNear(q), policy, node_rule = false)
                @test owned[1] ≈ actual[1][owned_indices, :] rtol = 1e-13
                @test owned_stats.t_fit == 0 && owned_stats.t_batch_fit_work > 0
                @test owned_stats.surrogate_panels == 1
            end
            weights = range(0.5, 1.5; length = length(P.points))
            _, corrected, _ = BI._near_panel_blocks(itf, :sl, X, nothing, owners;
                q = BI._BatchCurvedNear(q), policy)
            _, contracted, _ = BI._near_panel_blocks(itf, :sl, X, nothing, owners;
                q = BI._BatchCurvedNear(q), policy, batch = 1, contract = weights)
            expected = zeros(length(contracted[1]))
            BI._row_dots!(expected, corrected[1], weights)
            @test contracted[1] == expected
        end
    end
end

@testset "Curved batch repairs the constrained foot on a skew edge" begin
    if isdefined(BI, :_BatchCurvedNear)
        r = BI.gl_tensor_rule(8)
        chart(u, v) = (u + 2v, v, zero(u))
        tangents(u, v) = ((1.0, 0.0, 0.0), (2.0, 1.0, 0.0))
        P = CurvedPanel((0.0, 0.0, 0.0), chart, r, r; dmap = tangents)
        itf = DielectricInterface([P], [4.0], [1.0])
        X = reshape([0.55, -1e-4, 1e-4], 3, 1)
        Nrm = reshape([0.0, 0.0, 1.0], 3, 1)
        owners = [BI._Owner[]]
        q = GCQNearQuad(reuse = false)
        policy = BI._NodeRulePolicy(0.0)
        for kernel in (:dt, :sl)
            N = kernel === :dt ? Nrm : nothing
            ts, actual, stats = BI._near_panel_blocks(itf, kernel, X, N, owners;
                q = BI._BatchCurvedNear(q), policy, node_rule = false)
            ref_ts, ref, _ = BI._near_panel_blocks(itf, kernel, X, N, owners;
                q = BI._ExactCurvedNear(q), policy, node_rule = false)
            @test ts == ref_ts == [[1]]
            @test stats.gl_near_rows == 1
            @test iszero(sum(values(stats.batch_walk)))
            @test sum(abs, actual[1] - ref[1]) <= 1e-12 * sum(abs, ref[1])
        end
    end
end


@testset "Curved batch counts unsupported tensor rules on the walk" begin
    r, v = BI.gl_tensor_rule(4), BI.gl_tensor_rule(5)
    chart(u, v) = (u, v, (u^2 + v^2) / 8)
    tangents(u, v) = ((one(u), zero(u), u / 4), (zero(v), one(v), v / 4))
    P = CurvedPanel((0.0, 0.0, 0.0), chart, r, v; dmap = tangents)
    itf = DielectricInterface([P], [4.0], [1.0])
    X = reshape(collect(P.points[8]), 3, 1)
    owners = [[BI._owner_of(P, 1, 8, 5)]]
    q = GCQNearQuad(reuse = false)
    p = BI._NodeRulePolicy(0.0)
    ts, rows, stats = BI._near_panel_blocks(itf, :sl, X, nothing, owners;
        q = BI._BatchCurvedNear(q), policy = p, node_rule = false)
    sel = BI._SurrogateCurvedNear(q)
    expected_ts, expected, _ = BI._near_panel_blocks(itf, :sl, X, nothing, owners;
        q = sel, policy = p, node_rule = false)
    @test ts == expected_ts == [[1]]
    @test rows == expected
    @test stats.batch_walk.unsupported_rule == 1
    @test sum(values(stats.batch_walk)) == stats.computed == 1
end

@testset "Cached Dᵀ rows resolve a gnomonic corner neighbor" begin
    r = BI.gl_tensor_rule(16)
    function sphere_panel(v0)
        a = (-1.0, v0 / 8 - 1, 1.0)
        radius = norm(a)
        anchor = a ./ radius
        chart = function (u, v)
            d = (u / 8, v / 8, zero(u))
            shifted = norm(a .+ d)
            dr = (2dot(a, d) + sum(abs2, d)) / (shifted + radius)
            return (d .- (dr / radius) .* a) ./ shifted
        end
        tangents = function (u, v)
            y = (u / 8 - 1, (v + v0) / 8 - 1, one(u))
            scale = norm(y)
            y = y ./ scale
            return ((one(u), zero(u), zero(u)) .- y[1] .* y) ./ (8scale),
                   ((zero(v), one(v), zero(v)) .- y[2] .* y) ./ (8scale)
        end
        return CurvedPanel(anchor, chart, r, r; dmap = tangents)
    end
    P, Q = sphere_panel(0.0), sphere_panel(1.0)
    itf = DielectricInterface([P, Q], [4.0, 4.0], [1.0, 1.0])
    X = reshape(collect(Q.points[1]), 3, 1)
    N = reshape(collect(Q.normals[1]), 3, 1)
    owners = [[BI._owner_of(Q, 2, 1, 16)]]
    policy = BI._NodeRulePolicy(0.0)
    q = GCQNearQuad(reuse = false)
    ts, actual, stats = BI._near_panel_blocks(itf, :dt, X, N, owners; q = BI._BatchCurvedNear(q),
        sources = [1], policy, node_rule = false)
    ref_ts, expected, _ = BI._near_panel_blocks(itf, :dt, X, N, owners; q = BI._ExactCurvedNear(q),
        sources = [1], policy, node_rule = false)
    @test ts == ref_ts == [[1], Int[]]
    @test stats.gl_near_rows == 1
    @test sum(abs, actual[1] - expected[1]) <= 1e-12 * sum(abs, expected[1])
end

@testset "Weighted batch cache covers unequal input orders" begin
    z, w = gausslegendre(8)
    u = vcat((1 .+ z) ./ 4, (3 .+ z) ./ 4)
    weights = vcat(w, w) .* u.^(-1 / 3) ./ 4
    ru = BI.TensorRule1D(u, weights, [(0.0, 0.5), (0.5, 1.0)], z, w,
                         Matrix(Diagonal(u.^(1 / 3))), -1 / 3)
    rv = BI.gl_tensor_rule(32)
    P = CurvedPanel((0.0, 0.0, 0.0), (u, v) -> (u, v, zero(u)), ru, rv; kind = :edge)
    s = BI._fit_curved_surrogate(P)
    cache = BI._curved_gcq_near_cache(P, s)
    @test cache.geometry === s
    @test size(cache.projected) == (32, 16)
end
