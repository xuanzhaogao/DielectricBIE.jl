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
                @test owned_stats.t_fit > 0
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


@testset "Curved batch counts exact fallback for unequal GL rules" begin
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
    sel = BI._ExactCurvedNear(q)
    expected_ts, expected, _ = BI._near_panel_blocks(itf, :sl, X, nothing, owners;
        q = sel, policy = p, node_rule = false)
    @test ts == expected_ts == [[1]]
    @test rows == expected
    @test stats.batch_walk.unsupported_rule == 1
    @test stats.curved_exact_rows.gl_self == 1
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

@testset "Curved GCQ rows with order 40 in u and order 8 in v" begin
    z, w = gausslegendre(40)
    segments = [(0.0, 0.5), (0.5, 1.0)]
    u = vcat((1 .+ z) ./ 4, (3 .+ z) ./ 4)
    ru = BI.TensorRule1D(u, vcat(w, w) ./ 4, segments, z, w,
                         Matrix{Float64}(I, length(u), length(u)), 0.0)
    rv = BI.gl_tensor_rule(8)
    P = CurvedPanel((0.0, 0.0, 0.0), (u, v) -> (u, v, zero(u)), ru, rv; kind = :edge)
    itf = DielectricInterface([P], [4.0], [1.0])
    x = (0.375, 0.625, 0.375)
    X = reshape(collect(x), 3, 1)
    normal = reshape([0.0, 0.0, 1.0], 3, 1)
    opt = BI._BatchCurvedNear(GCQNearQuad(reuse = false))
    # Direct tensor integration on each flat segment, with cardinal
    # polynomials evaluated independently of the near engine.
    cardinal(nodes, t, j) = prod((t - nodes[i]) / (nodes[j] - nodes[i])
                                 for i in eachindex(nodes) if i != j)
    function reference(order, kernel)
        t, weights = gausslegendre(order)
        U = [weights[i] * cardinal(z, t[i], j) for i in eachindex(t), j in eachindex(z)]
        v = (1 .+ t) ./ 2
        V = [weights[i] * cardinal(rv.x, v[i], j) / 2 for i in eachindex(v), j in eachindex(rv.x)]
        rows = map(segments) do (a, b)
            points = a .+ ((b - a) / 2) .* (1 .+ t)
            K = map(Iterators.product(points, v)) do (u, v)
                r = sqrt((u - x[1])^2 + (v - x[2])^2 + x[3]^2)
                kernel === :sl ? inv(4π * r) : x[3] / (4π * r^3)
            end
            vec(transpose(((b - a) / 2) .* (transpose(U) * K * V)))
        end
        return vcat(rows...)
    end
    for kernel in (:sl, :dt)
        N = kernel === :dt ? normal : nothing
        ts, block, stats = BI._near_panel_blocks(itf, kernel, X, N, [BI._Owner[]];
            q = opt, policy = BI._NodeRulePolicy(0.0), node_rule = false)
        ref = reference(96, kernel)
        @test ts == [[1]] && stats.gcq_near_rows == 1
        @test sum(abs, ref - reference(72, kernel)) <= 2e-13 * sum(abs, ref)
        @test sum(abs, vec(only(block)) - ref) <= 1e-12 * sum(abs, ref)
    end
end

@testset "Curved batch streams respect the target budget" begin
    r = BI.gl_tensor_rule(4)
    chart(u, v) = (u + 2v, v, zero(u))
    tangents(u, v) = ((1.0, 0.0, 0.0), (2.0, 1.0, 0.0))
    P = CurvedPanel((0.0, 0.0, 0.0), chart, r, r; dmap = tangents)
    itf = DielectricInterface([P], [4.0], [1.0])
    X = hcat(collect(P.points[5]), ([u, -1e-4, 1e-4] for u in range(0.25, 0.65; length = 7))...)
    N = repeat([0.0, 0.0, 1.0], 1, size(X, 2))
    owners = vcat([[BI._owner_of(P, 1, 5, 4)]], [BI._Owner[] for _ in 1:7])
    q = GCQNearQuad(reuse = false)
    policy = BI._NodeRulePolicy(0.0)
    ready = applicable(BI._BatchCurvedNear, q, false, 3)
    @test ready
    if ready
        sel = BI._BatchCurvedNear(q; stream_rows = 3)
        ts, actual, stats = BI._near_panel_blocks(itf, :dt, X, N, owners;
            q = sel, policy, node_rule = false)
        ref_ts, expected, _ = BI._near_panel_blocks(itf, :dt, X, N, owners;
            q = BI._ExactCurvedNear(q), policy, node_rule = false)
        @test ts == ref_ts == [collect(1:8)]
        @test stats.gl_near_rows == 8 && iszero(sum(values(stats.batch_walk)))
        @test stats.batch_max_stream_rows == 3
        @test stats.batch_streams == 4
        @test all(sum(abs, actual[1][i, :] - expected[1][i, :]) <=
            1e-12 * sum(abs, expected[1][i, :]) for i in 1:8)
    end
end

@testset "GL self streams count and split like other curved rows" begin
    r = BI.gl_tensor_rule(4)
    chart(u, v) = (u, v, (u^2 + v^2) / 8)
    P = CurvedPanel((0.0, 0.0, 0.0), chart, r, r)
    itf = DielectricInterface([P], [4.0], [1.0])
    X, N = BI._node_coords(itf)
    owners = BI._node_owners(itf)
    q = GCQNearQuad(reuse = false)
    policy = BI._NodeRulePolicy(0.0)
    for kernel in (:sl, :dt)
        normals = kernel === :dt ? N : nothing
        ids, block, stats = BI._near_panel_blocks(itf, kernel, X, normals, owners;
            q = BI._BatchCurvedNear(q), policy, node_rule = false)
        split_ids, split, split_stats = BI._near_panel_blocks(itf, kernel, X, normals, owners;
            q = BI._BatchCurvedNear(q; stream_rows = 3), policy, node_rule = false)
        @test ids == split_ids == [collect(1:16)]
        @test stats.batch_streams == 1 && stats.batch_max_stream_rows == 16
        @test split_stats.batch_streams == 6 && split_stats.batch_max_stream_rows == 3
        @test split_stats.batch_max_stream_points > 0
        @test reinterpret(UInt64, only(block)) == reinterpret(UInt64, only(split))
    end
end

@testset "Curved GL rows do not become reuse representatives" begin
    r = BI.gl_tensor_rule(4)
    affine = TensorPanel((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                         (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0, 1.0, r, r, :gl, 1)
    curved = CurvedPanel((0.0, 0.0, 0.0), (u, v) -> (u, v, (u^2 + v^2) / 9), r, r)
    panels = [affine, curved]
    g = [BI._near_geom(P) for P in panels]
    T = [BI._NearTargets([0.4, 0.4], [0.5, 0.5], [0.0 0.0; 0.0 0.0; 0.3 0.3], nothing)
         for _ in panels]
    plan = BI._reuse_plan(panels, g, T, :sl)
    @test g[1] isa BI._AffineGeom && g[2] isa BI._CurvedGeom
    @test plan.exact == 1 && plan.src[1][2] == (1, 1)
    @test plan.src[2] == [(0, 0), (0, 0)] && isempty(plan.gap[2])
end
