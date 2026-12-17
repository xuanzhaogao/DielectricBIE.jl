using DielectricBIE, LinearAlgebra, Test
using FastGaussQuadrature: gausslegendre
using Logging: Warn, with_logger
import DielectricBIE as BI

@testset "Interval recovery enclosures on curved mesh panels" begin
    isdefined(@__MODULE__, :lens_patches) || include("../shape/lens_patches.jl")
    geometry = CurvedGeometry(lens_patches(1.0, π / 3, π / 3, 4.0, 4.0, 1.0))
    gcq = curved_gcq_mesh(geometry; nlev = 1, n_quad = 8, tol = 1e-6)
    gl = curved_gcq_mesh(geometry; nlev = 1, n_quad = 8, tol = 1e-6, edge = :gl)
    sphere = BI._precompile_sphere_mesh()
    graded(mesh) = first(filter(p -> p.lmap isa BI._CurvedGradedLocalMap, mesh.interface.panels))
    side = (0.0, 0.25, 0.25, 0.5)
    for panel in (graded(gcq), graded(gl), graded(sphere))
        image = BI._curved_recovery_image(panel, side)
        @test image !== nothing && all(i -> isfinite(BI.IA.inf(i)) && isfinite(BI.IA.sup(i)), image)
    end

    pole = gcq.interface.panels[findfirst(==(5), gcq.panel_patch)]
    @test BI._curved_recovery_image(pole, (0.25, 0.5, 0.25, 0.5)) !== nothing
    @test BI._curved_recovery_image(pole, (0.75, 1.0, 0.75, 1.0)) === nothing
end

@testset "Interval recovery counts expected exceptions and propagates programming errors" begin
    exceptions = BI._CurvedIntervalExceptions()
    expected = (BI.IA.InconclusiveBooleanOperation("test", "none"), MethodError(sin, ("test",)),
                DomainError(-1), ArgumentError("test"))
    @test BI._curved_recovery_interval(() -> throw(first(expected)), exceptions) === nothing
    @test_logs min_level = Warn BI._warn_curved_interval_exceptions(exceptions)
    empty!(exceptions.counts)
    for err in expected
        @test BI._curved_recovery_interval(() -> throw(err), exceptions) === nothing
    end
    @test exceptions.counts == Dict(typeof(err) => 1 for err in expected)
    for err in (BoundsError(), AssertionError("test"), ErrorException("test"))
        @test_throws typeof(err) BI._curved_recovery_interval(() -> throw(err), exceptions)
    end
    @test length(exceptions.counts) == length(expected)
end

@testset "Curved batched node placement skips exact charts on separated inputs" begin
    gl = BI.gl_tensor_rule(4)
    z, wz = gausslegendre(4)
    u = vcat((1 .+ z) ./ 4, (3 .+ z) ./ 4)
    wu = vcat(wz, wz) .* u.^(-1 / 3) ./ 4
    gcq = BI.TensorRule1D(u, wu, [(0.0, 0.5), (0.5, 1.0)], z, wz,
                         Matrix(Diagonal(u.^(1 / 3))), -1 / 3)
    evaluations = Threads.Atomic{Int}(0)
    anchor_evaluations = Threads.Atomic{Int}(0)
    chart(u, v) = (u, v, (u^2 + v^2) / 8)
    function counted_chart(u, v)
        if u isa BigFloat && iszero(u) && iszero(v)
            # The near rule cache aligns its origin once with the lifted chart.
            Threads.atomic_add!(anchor_evaluations, 1)
        else
            Threads.atomic_add!(evaluations, 1)
        end
        return chart(u, v)
    end
    tangent(u, v) = ((one(u), zero(u), u / 4), (zero(v), one(v), v / 4))
    probe = CurvedPanel((0.0, 0.0, 0.9), chart, gl, gl; dmap = tangent)
    quad = GCQNearQuad(; reuse = false)
    policy = BI._NodeRulePolicy(0.0)
    for (rule, kind) in ((gl, :gl), (gcq, :gcq))
        panel = CurvedPanel((0.0, 0.0, 0.0), counted_chart, rule, gl; dmap = tangent, kind)
        interface = DielectricInterface([panel, probe], [4.0], [1.0])
        X, _ = BI._node_coords(interface)
        owners = BI._node_owners(interface)
        # The weighted first segment has no native self-node contract.
        own_start = kind === :gl ? 1 : 1 + length(z) * length(gl.x)
        own_points = own_start:length(panel.points)
        chosen = vcat(own_points, (length(panel.points) + 1):size(X, 2))
        X, owners = X[:, chosen], owners[chosen]
        own_ids = 1:length(own_points)
        q = BI._BatchCurvedNear(quad)
        evaluations[] = 0
        BI._near_panel_blocks(interface, :sl, X[:, own_ids], nothing, owners[own_ids];
                              q, sources = [1], policy, node_rule = false)
        own_evals = evaluations[]
        own_anchors = anchor_evaluations[]
        evaluations[] = 0
        anchor_evaluations[] = 0
        ts, blocks, st = BI._near_panel_blocks(interface, :sl, X, nothing, owners;
                                              q, sources = [1], policy, node_rule = false)
        @test evaluations[] == own_evals
        # The separated stream can build a planning cache and a worker cache.
        @test anchor_evaluations[] <= own_anchors + 2
        @test ts[1] == collect(axes(X, 2))
        @test st.self_rows == length(own_ids)
        @test iszero(sum(values(st.batch_walk)))
        ts_ref, exact, _ = BI._near_panel_blocks(interface, :sl, X, nothing, owners;
            q = BI._ExactCurvedNear(quad), sources = [1], policy, node_rule = false)
        @test ts == ts_ref
        @test maximum(sum(abs, blocks[1] - exact[1]; dims = 2) ./ sum(abs, exact[1]; dims = 2)) <= 1e-12

        chunked = BI._BatchCurvedNear(quad; stream_rows = 3)
        split_ts, split_blocks, split_stats = BI._near_panel_blocks(interface, :sl, X, nothing, owners;
            q = chunked, sources = [1], policy, node_rule = false)
        @test split_ts == ts && split_blocks == blocks
        @test split_stats.batch_max_stream_rows == 3
        if kind === :gcq
            @test split_stats.batch_streams == cld(length(own_ids), 3) + cld(size(X, 2) - length(own_ids), 3)
        end
    end
end

@testset "Far anchor rows match direct chart quadrature" begin
    for shift in ((0.0, 0.0, 0.0), (1000.0, 500.0, 1000.0 / 3))
        r = BI.gl_tensor_rule(4)
        chart(u, v) = (u, v, (u^2 + v^2) / 8)
        tangents(u, v) = ((1.0, 0.0, u / 4), (0.0, 1.0, v / 4))
        panel = CurvedPanel(shift, chart, r, r; dmap = tangents)
        probe = CurvedPanel(shift .+ (2.5, 0.3, 1.0), chart, r, r; dmap = tangents)
        interface = DielectricInterface([panel, probe], [4.0], [1.0])
        x = probe.points[1]
        n = probe.normals[1]
        X = reshape(collect(x), 3, 1)
        normals = reshape(collect(n), 3, 1)
        owners = [[BI._owner_of(probe, 2, 1, length(r.x))]]
        q = BI._BatchCurvedNear(GCQNearQuad(; reuse = false, quad_tol = 1e-12))
        cfg = BI._near_config(q, interface)
        source = BI._fit_builder_surrogate(BI._builder_geom(panel, cfg), q)
        geometry = [source, BI._builder_geom(probe, cfg)]
        targets = BI._panel_targets(interface.panels, geometry, 1, [1], X, normals, owners, :dt;
                                    deferred_curved = true)
        cache = BI._curved_gl_near_cache(panel, source.surrogate)
        local_x = (probe.anchor .- panel.anchor) .+ probe.lpoints[1]
        @test local_x[1] - 1 > source.diam
        target, status = BI._curved_batch_target(source, cache, targets, 1, Val(:dt))
        @test status === BI._BATCH_PLACED && !target.check_foot

        z, w = gausslegendre(32)
        nodes, weights = (1 .+ z) ./ 2, w ./ 2
        cardinal(t, i) = prod((t - r.x[j]) / (r.x[i] - r.x[j]) for j in eachindex(r.x) if j != i)
        basis = [cardinal(t, i) for t in nodes, i in eachindex(r.x)]
        for kernel in (:dt, :sl)
            N = kernel === :dt ? normals : nothing
            _, blocks, stats = BI._near_panel_blocks(interface, kernel, X, N, owners; q, sources = [1],
                listed_targets = [[1], Int[]], policy = BI._NodeRulePolicy(0.0), node_rule = false)
            @test iszero(sum(values(stats.batch_walk)))
            integrand = zeros(length(nodes), length(nodes))
            for (j, v) in enumerate(nodes), (i, u) in enumerate(nodes)
                d = local_x .- chart(u, v)
                rnorm = norm(d)
                kvalue = kernel === :dt ? dot(n, d) / rnorm^3 : inv(rnorm)
                jac = sqrt(1 + (u^2 + v^2) / 16)
                integrand[j, i] = weights[i] * weights[j] * jac * kvalue / (4π)
            end
            reference = vec(transpose(basis) * integrand * basis)
            @test sum(abs, vec(blocks[1]) - reference) <= 1e-14 * sum(abs, reference)
        end
    end
end

@testset "Closest-point placement stops on floating-point stagnation" begin
    rule = BI.gl_tensor_rule(8)
    λ = log(6.0)
    function flare(u, v)
        scale = exp(λ * (0.5 - u))
        return ((exp(λ / 2) - scale) / λ, (v - 0.5) / scale, zero(u))
    end
    chart(u, v) = flare(u, v) .- flare(zero(u), zero(v))
    tangent_calls = Ref(0)
    function counted_tangents(u, v)
        tangent_calls[] += 1
        return BI._map_tangents(chart, u, v)
    end
    panel = CurvedPanel(flare(0.0, 0.0), chart, rule, rule; dmap = counted_tangents)
    x = (-0.021703877752515224, -0.14535797773257536, 0.0)
    tangent_calls[] = 0
    u, v, distance = BI._curved_closest(panel, x)
    @test tangent_calls[] < 20
    @test max(abs(u), abs(v)) <= 4eps(Float64)
    @test isapprox(distance, norm(x); rtol = 4eps(Float64), atol = 0)
end

@testset "GL corner placement respects the independently rounded target floor" begin
    rule = BI.gl_tensor_rule(8)
    for flare in (1 // 2, 4 // 5)
        chart(u, v) = (u + flare * (u - 0.5)^2, (v - 0.5) * (1 - flare * (2u - 1)), zero(u))
        origin = chart(0.0, 0.0)
        local_chart(u, v) = chart(u, v) .- origin
        panel = CurvedPanel(origin, local_chart, rule, rule)
        diameter = BI._curved_diam(panel, 0.0, 1.0, 0.0, 1.0)
        height = big"0.0001" * BigFloat(diameter)
        absolute = Float64.(chart(big(0), big(1)) .+ (0, 0, height))
        point = absolute .- origin
        expected = Float64.(BigFloat.(point) .- local_chart(big(0), big(1)))
        u, v, _, offset = BI._curved_target(panel, point)
        @test (u, v) == (0.0, 1.0)
        @test norm(offset .- expected) <= 3eps(diameter)
    end
end

@testset "Weighted local patch trimming avoids boxed coefficients" begin
    r = BI.gl_tensor_rule(4)
    panel = CurvedPanel((0.0, 0.0, 0.0), (u, v) -> (u, v, u * v / 8), r, r)
    C = fill(BI._CurvedCoeff(0.0, 0.0, 0.0), 17, 17)
    C[1, 1] = BI._CurvedCoeff(0.5, 0.5, 1 / 32)
    C[2, 1] = BI._CurvedCoeff(0.5, 0.0, 1 / 32)
    C[1, 2] = BI._CurvedCoeff(0.0, 0.5, 1 / 32)
    C[2, 2] = BI._CurvedCoeff(0.0, 0.0, 1 / 32)
    g = BI._CurvedSurrogate(panel, sqrt(2.0), C)
    bounds = (0.25, 0.5, 0.25, 0.5)
    workspace = BI._CurvedGLBoxWorkspace(g)
    restrict() = BI._curved_gcq_restrict(g, bounds, workspace)
    @test size(restrict().geometry.coeffs) == (2, 2)
    @test (@allocated restrict()) < 4_096
end

@testset "The exact placement band reports its independent audit" begin
    r, probe = BI.gl_tensor_rule(4), BI.gl_tensor_rule(1)
    P = CurvedPanel((0.0, 0.0, 0.0), (u, v) -> (u, v, zero(u)), r, r)
    x = (0.4, 0.6, 1e-4)
    Q = CurvedPanel(x, (u, v) -> (1e-4 * (u - 0.5), 1e-4 * (v - 0.5), zero(u)), probe, probe)
    itf = DielectricInterface(CurvedPanel[P, Q], [4.0, 4.0], [1.0, 1.0])
    owners = [[BI._owner_of(Q, 2, 1, 1)]]
    q = BI._BatchCurvedNear(GCQNearQuad(reuse = false))
    policy = BI._NodeRulePolicy(0.0)
    function band(audit)
        _, _, stats = BI._near_panel_blocks(itf, :sl, reshape(collect(x), 3, 1), nothing, owners;
            sources = [1], q, policy, node_rule = false, placement_audit = audit)
        return stats.batch_placement.exact_band
    end
    @test band((_, x, _, d) -> abs(d - abs(x[3])) <= 32eps()) ==
        (rows = 1, cap_hits = 0, stagnations = 0, audited = 1, non_global = 0)
    @test band((args...) -> false).non_global == 1
    @test band(nothing).audited == 0
end

struct _PlacementNoFitChart end
(::_PlacementNoFitChart)(u, v) = (u, v, (u^2 + v^2) / 8)
BI._fit_builder_surrogate(g::BI._CurvedGeom{<:CurvedPanel{_PlacementNoFitChart}}, ::BI._BatchCurvedNear) = g

@testset "Nondeferred curved placements report caps and audits" begin
    rule = BI.gl_tensor_rule(4)
    tangent(u, v) = ((one(u), zero(u), u / 4), (zero(v), one(v), v / 4))
    panel = CurvedPanel((0.0, 0.0, 0.0), _PlacementNoFitChart(), rule, rule; dmap = tangent)
    probe = CurvedPanel((0.39, 0.63, 0.31), (u, v) -> (0.01u, 0.01v, 0.0), rule, rule)
    itf = DielectricInterface([panel, probe], [4.0], [1.0])
    X, _ = BI._node_coords(itf)
    chosen = length(panel.points) + 1
    owners = BI._node_owners(itf)[[chosen]]
    lists = [[1], Int[]]
    counts = Symbol[]
    function audit(actual, x, foot, distance, status)
        @test actual === panel
        @test all(t -> 0 <= t <= 1, foot)
        @test isfinite(distance)
        push!(counts, status)
        return true
    end
    q = BI._BatchCurvedNear(GCQNearQuad(reuse = false))
    _, _, stats = BI._near_panel_blocks(itf, :sl, X[:, [chosen]], nothing, owners;
        q, sources = [1], policy = BI._NodeRulePolicy(0.0), node_rule = false,
        listed_targets = lists, placement_audit = audit, placement_iterations = 1)
    @test stats.batch_walk.unresolved_fit == 1
    @test stats.curved_exact_rows.gl_near == 1
    @test counts == [:cap]
    @test stats.batch_placement.nondeferred ==
        (rows = 1, cap_hits = 1, stagnations = 0, audited = 1, non_global = 0)
    @test stats.batch_placement.exact_band.rows == 0
end

@testset "Curved owner target retains both source-local parts" begin
    r = BI.gl_tensor_rule(4)
    P = CurvedPanel((0.0, 0.0, 0.0), (u, v) -> (u, v, zero(u)), r, r)
    Q = CurvedPanel((0.39, 0.6, 1e-4), (u, v) -> (0.1u, 0.1v, 1e-4u), r, r)
    panels = CurvedPanel[P, Q]
    itf = DielectricInterface(panels, [4.0], [1.0])
    coordinates = reshape(collect(Q.points[1]), 3, 1)
    owners = [[BI._owner_of(Q, 2, 1, length(r.x))]]
    q = BI._BatchCurvedNear(GCQNearQuad(reuse = false))
    cfg = BI._near_config(q, itf)
    g = BI._fit_builder_surrogate(BI._builder_geom(P, cfg), q)
    gs = [g, BI._builder_geom(Q, cfg)]
    T = BI._panel_targets(panels, gs, 1, [1], coordinates, nothing, owners, :sl; deferred_curved = true)
    inputs = (; anchors = map(p -> p.anchor, panels), coordinates, owners, sources = [1], targets = [[1], Int[]], row_positions = [[1]])
    high, low = BI._curved_exact_offset(P, inputs, 1, 1)
    @test !iszero(low[1])
    cache = BI._curved_gl_near_cache(P, g.surrogate)
    positions = BI._CurvedBatchPositions(1)
    BI._curved_batch_record_target!(positions, g, cache, T, 1, Val(:sl), 12_000_000; exact_inputs = inputs, k = 1)
    target, status = only(positions.values)
    @test status === BI._BATCH_PLACED
    expected = map((hi, lo, y) -> Float64((BigFloat(hi) - y) + BigFloat(lo)), high, low, P.lmap(BigFloat.(target.c)...))
    @test target.w === expected
    @test target.w[1] != high[1] - target.c[1]
end

@testset "List-stage contact search reports forced caps" begin
    rule = BI.gl_tensor_rule(4)
    chart(u, v) = (u, v, (u^2 + v^2) / 8)
    panel = CurvedPanel((0.0, 0.0, 0.0), chart, rule, rule)
    itf = DielectricInterface([panel], [4.0], [1.0])
    X = reshape([0.4, 0.5, 0.12], 3, 1)
    q = BI._BatchCurvedNear(GCQNearQuad(reuse = false, η_gcq = 0.05))
    _, _, stats = BI._near_panel_blocks(itf, :sl, X, nothing, [BI._Owner[]]; q, node_rule = false,
        policy = BI._NodeRulePolicy(0.0), hbox = 0.0, placement_iterations = 1)
    @test stats.batch_placement.contact.rows == 1
    @test stats.batch_placement.contact.cap_hits == 1
    @test stats.curved_placement_fallbacks == 1
    @test all(iszero, values(stats.curved_certificate_exits))
end

@testset "TensorPanel placement handles an unowned contact" begin
    rule = BI.gl_tensor_rule(4)
    panel = BI.TensorPanel((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0, 1.0, rule, rule, :gl, 1)
    itf = DielectricInterface([panel], [4.0], [1.0])
    X = reshape([0.4, 0.5, 0.0], 3, 1)
    targets, blocks, stats = BI._near_panel_blocks(itf, :sl, X, nothing, [BI._Owner[]];
        q = GCQNearQuad(reuse = false), policy = BI._NodeRulePolicy(0.0), node_rule = false, hbox = 0.0)
    @test only(targets) == [1]
    @test stats.self_rows == 1
    @test all(isfinite, only(blocks)) && sum(only(blocks)) > 0
end

@testset "Capped GL and GCQ rows repair the foot before quadrature" begin
    r = BI.gl_tensor_rule(4)
    z, wz = gausslegendre(4)
    u = vcat((1 .+ z) ./ 4, (3 .+ z) ./ 4)
    wu = vcat(wz, wz) .* u.^(-1 / 3) ./ 4
    gcq = BI.TensorRule1D(u, wu, [(0.0, 0.5), (0.5, 1.0)], z, wz,
                         Matrix(Diagonal(u.^(1 / 3))), -1 / 3)
    c = (0.05, 0.9)
    y = (c..., sum(abs2, c) / 8)
    n = Tuple(normalize([-c[1] / 4, -c[2] / 4, 1.0]))
    q = BI._BatchCurvedNear(GCQNearQuad(reuse = false, quad_tol = 1e-12))
    for (ru, kind, h, kernel) in ((r, :gl, 1e-5, :sl), (r, :gl, 1e-5, :dt), (gcq, :edge, 1e-3, :sl))
        panel = CurvedPanel((0.0, 0.0, 0.0), _PlacementNoFitChart(), ru, r; kind)
        itf = DielectricInterface([panel], [4.0], [1.0])
        x = y .+ h .* n
        X = reshape(collect(x), 3, 1)
        normals = kernel === :dt ? reshape(collect(n), 3, 1) : nothing
        _, blocks, stats = BI._near_panel_blocks(itf, kernel, X, normals, [BI._Owner[]];
            q, policy = BI._NodeRulePolicy(0.0), node_rule = false, hbox = 0.0, placement_iterations = 1)
        row = view(only(blocks), 1, :)
        reference = similar(row)
        if kind === :gl
            BI._curved_gl_exact_near_row!(reference, panel, x, n, Val(kernel))
        else
            BI._curved_gcq_exact_near_row!(reference, panel, x, n, Val(kernel))
        end
        @test stats.curved_placement_fallbacks == 1
        @test stats.curved_certificate_work.exact_foot_repairs == 1
        @test stats.curved_certificate_work.exact_foot_repair_failures == 0
        @test all(iszero, values(stats.curved_certificate_exits))
        @test sum(abs, row .- reference) <= 1e-12 * sum(abs, reference)
    end
end

struct _CappedHandoffChart end
(::_CappedHandoffChart)(u, v) = (u, v, (u^2 + v^2) / 8)

function BI._curved_closest_status(P::CurvedPanel{_CappedHandoffChart}, x, seed,
                                  iterations::Int = BI._CURVED_CLOSEST_ITERATIONS)
    nv = length(P.rv.x)
    u, v = P.ru.x[cld(seed, nv)], P.rv.x[mod1(seed, nv)]
    return u, v, norm(x .- P.lmap(u, v)), true, false
end

@testset "Capped GCQ builder hands the two-part target to the anchor" begin
    gl = BI.gl_tensor_rule(4)
    z, w = gausslegendre(4)
    u = vcat((1 .+ z) ./ 4, (3 .+ z) ./ 4)
    gcq = BI.TensorRule1D(u, vcat(w, w) .* u.^(-1 / 3) ./ 4, [(0.0, 0.5), (0.5, 1.0)],
                         z, w, Matrix(Diagonal(cbrt.(u))), -1 / 3)
    tangents(u, v) = ((one(u), zero(u), u / 4), (zero(v), one(v), v / 4))
    panel = CurvedPanel((0.0, 0.0, 0.0), _CappedHandoffChart(), gcq, gl; dmap = tangents, kind = :edge)
    other(u, v) = (0.2u, 0.2v, 0.01u * v)
    owner = CurvedPanel((0.3, 0.37, 0.06), other, gl, gl)
    itf = DielectricInterface([panel, owner], [4.0], [1.0])
    node = 6
    X = reshape(collect(owner.points[node]), 3, 1)
    N = reshape(collect(owner.normals[node]), 3, 1)
    owners = [[BI._owner_of(owner, 2, node, 4)]]
    q = BI._BatchCurvedNear(GCQNearQuad(reuse = false, quad_tol = 1e-12))
    g = BI._fit_builder_surrogate(BI._builder_geom(panel, BI._near_config(q, itf)), q).surrogate
    @test g !== nothing
    parts = map(BI._two_sum, owner.anchor .- panel.anchor, owner.lpoints[node])
    high, low = map(first, parts), map(last, parts)
    @test any(!iszero, low)
    for kernel in (:sl, :dt)
        normals = kernel === :dt ? N : nothing
        n = normals === nothing ? (0.0, 0.0, 0.0) : Tuple(vec(N))
        key = Val(kernel)
        cache = BI._curved_gcq_near_cache(panel, g)
        function direct(xlow)
            target = BI._curved_gl_near_physical_target(g, high, xlow, n; remember_position = false)
            anchored = BI._curved_gl_near_reanchor_target(panel, g, target, high, xlow)
            row = zeros(length(panel.points), 1)
            BI._curved_gcq_near_rows!(row, g, cache, [anchored], key)
            return vec(row)
        end
        expected = direct(low)
        rounded = direct((0.0, 0.0, 0.0))
        @test reinterpret(UInt64, expected) != reinterpret(UInt64, rounded)
        targets, blocks, stats = BI._near_panel_blocks(itf, kernel, X, normals, owners;
            q, sources = [1], policy = BI._NodeRulePolicy(0.0), node_rule = false, listed_targets = [[1], Int[]])
        @test targets[1] == [1]
        @test stats.curved_placement_fallbacks == 1
        @test stats.curved_reanchored_caps == 1
        @test stats.gcq_near_rows == 1 && stats.batch_walk.unplaced_foot == 0
        @test all(iszero, values(stats.curved_exact_rows))
        @test all(iszero, values(stats.curved_certificate_exits))
        @test reinterpret(UInt64, vec(blocks[1])) == reinterpret(UInt64, expected)
    end
end

struct _PlacementCappedStarts
    mode::Symbol
    starts::Vector{Tuple{Int, Int}}
    lifted::Vector{NTuple{2, Float64}}
    enclosure::Bool
    exit_mode::Symbol
    exit_injected::Base.RefValue{Bool}
end

_PlacementCappedStarts(mode, starts, lifted, enclosure, exit_mode = :none) =
    _PlacementCappedStarts(mode, starts, lifted, enclosure, exit_mode, Ref(false))

function (chart::_PlacementCappedStarts)(u, v)
    chart.enclosure && return _PlacementNoFitChart()(u, v)
    u isa BI.IA.Interval && throw(ArgumentError("test chart rejects the interval enclosure"))
    # On the parameter square these are identity operations. This map
    # supplies its tangents and has no interval or dual extension.
    uf, vf = Float64(u), Float64(v)
    return _PlacementNoFitChart()(uf - floor(uf / 2), mod(vf, 2))
end
BI._fit_builder_surrogate(g::BI._CurvedGeom{<:CurvedPanel{_PlacementCappedStarts}}, ::BI._BatchCurvedNear) = g
function BI._curved_placement_recover_lifted(P::CurvedPanel{_PlacementCappedStarts}, x, foot, ::Type{BigFloat})
    push!(P.lmap.lifted, foot)
    return nothing
end

function BI._curved_closest_status(P::CurvedPanel{_PlacementCappedStarts}, x, seed,
                                    iterations::Int = BI._CURVED_CLOSEST_ITERATIONS)
    push!(P.lmap.starts, (seed, iterations))
    nearest = seed == BI._curved_nearest_node(P, x)
    mode = P.lmap.mode
    if mode === :all_cap || (nearest && mode !== :verified)
        u, v = nearest ? (0.3, 0.3) : (0.07, 0.9)
        return u, v, norm(x .- P.lmap(u, v)), mode !== :unverified, false
    end
    return invoke(BI._curved_closest_status, Tuple{Any, Any, Any, Int}, P, x, seed, iterations)
end

function BI._curved_gl_exact_error!(row, P::CurvedPanel{_PlacementCappedStarts}, target, triangles,
                                   work, kernel, nr, na, sr, sa)
    chart = P.lmap
    chart.exit_mode === :row && return Inf
    if chart.exit_mode === :other && !chart.exit_injected[]
        # Simulate a different task logging an exit during our check.
        Threads.atomic_add!(BI._CURVED_GL_EXACT_COMPOSITE_EXITS, 1)
        chart.exit_injected[] = true
    end
    return invoke(BI._curved_gl_exact_error!, NTuple{10, Any}, row, P, target, triangles, work, kernel, nr, na, sr, sa)
end

@testset "Exact builder verifies supplied feet and bounds recovery" begin
    r = BI.gl_tensor_rule(4)
    z, wz = gausslegendre(4)
    u = vcat((1 .+ z) ./ 4, (3 .+ z) ./ 4)
    gcq = BI.TensorRule1D(u, vcat(wz, wz) .* u.^(-1 / 3) ./ 4, [(0.0, 0.5), (0.5, 1.0)],
                         z, wz, Matrix(Diagonal(u.^(1 / 3))), -1 / 3)
    c = (0.05, 0.9)
    y = _PlacementNoFitChart()(c...)
    n = Tuple(normalize([-c[1] / 4, -c[2] / 4, 1.0]))
    x = y .+ 0.04 .* n
    X = reshape(collect(x), 3, 1)
    q = BI._BatchCurvedNear(GCQNearQuad(reuse = false, quad_tol = 1e-12))
    for (ru, kind) in ((r, :gl), (gcq, :edge)), kernel in (:sl, :dt)
        reference_panel = CurvedPanel((0.0, 0.0, 0.0), _PlacementNoFitChart(), ru, r; kind)
        reference = zeros(length(reference_panel.points))
        normals = kernel === :dt ? reshape(collect(n), 3, 1) : nothing
        if kind === :gl
            BI._curved_gl_exact_near_row!(reference, reference_panel, x, n, Val(kernel))
        else
            BI._curved_gcq_exact_near_row!(reference, reference_panel, x, n, Val(kernel))
        end
        # A nonstationary repair is terminal for the standalone entry point.
        # The same initial foot below must instead reach the builder's recovery.
        wrong = (0.3, 0.3)
        failed_search(P, x) = (wrong..., norm(x .- P.lmap(wrong...)))
        @test_throws "could not verify a stationary foot" BI._curved_exact_near_target(
            reference_panel, wrong, x, n, (0.0, 0.0, 0.0); closest = failed_search)
        for mode in (:verified, :unverified, :alternate, :all_cap)
            chart = _PlacementCappedStarts(mode, Tuple{Int, Int}[], NTuple{2, Float64}[], true)
            panel = CurvedPanel((0.0, 0.0, 0.0), chart, ru, r; kind)
            itf = DielectricInterface([panel], [4.0], [1.0])
            _, blocks, stats = BI._near_panel_blocks(itf, kernel, X, normals, [BI._Owner[]];
                q, policy = BI._NodeRulePolicy(0.0), node_rule = false, hbox = 0.0)
            retry = mode !== :verified
            all_cap = mode === :all_cap
            @test length(chart.starts) == 1 + retry
            @test chart.starts[1][1] == BI._curved_nearest_node(panel, x)
            @test all(start -> last(start) == BI._CURVED_CLOSEST_ITERATIONS, chart.starts)
            if retry
                @test chart.starts[2][1] != chart.starts[1][1]
                @test first(chart.lifted) == (0.3, 0.3)
            end
            @test length(unique(chart.lifted)) == (all_cap ? 5 : Int(retry))
            @test stats.curved_placement_fallbacks == (mode in (:alternate, :all_cap))
            @test stats.curved_certificate_work.exact_foot_repairs == retry
            @test stats.curved_certificate_work.exact_foot_repair_failures == all_cap
            @test stats.curved_certificate_work.exact_foot_free_rows == all_cap
            @test all(iszero, values(stats.curved_certificate_exits))
            @test sum(abs, vec(only(blocks)) .- reference) <= 1e-12 * sum(abs, reference)
            if all_cap
                empty!(chart.starts)
                target = BI._curved_exact_retry_target(panel, x, (0.0, 0.0, 0.0), n, (0.3, 0.3))
                @test target === nothing
                @test length(chart.starts) == 1
            end
        end
        unavailable = _PlacementCappedStarts(:all_cap, Tuple{Int, Int}[], NTuple{2, Float64}[], false)
        dmap(u, v) = ((1.0, 0.0, u / 4), (0.0, 1.0, v / 4))
        panel = CurvedPanel((0.0, 0.0, 0.0), unavailable, ru, r; kind, dmap)
        itf = DielectricInterface([panel], [4.0], [1.0])
        @test BI._curved_recovery_image(panel, (0.0, 1.0, 0.0, 1.0)) === nothing
        logger = TestLogger(min_level = Warn)
        _, blocks, stats = with_logger(logger) do
            BI._near_panel_blocks(itf, kernel, X, normals, [BI._Owner[]];
                q, policy = BI._NodeRulePolicy(0.0), node_rule = false, hbox = 0.0)
        end
        warnings = filter(log -> startswith(log.message, "Curved near recovery skipped interval bounds"), logger.logs)
        @test length(warnings) == 1
        counts = only(warnings).kwargs[:interval_exceptions]
        @test counts[ArgumentError] > 1
        @test counts == filter(entry -> first(entry) !== BI.IA.InconclusiveBooleanOperation,
                               stats.curved_certificate_work.interval_exceptions)
        @test stats.curved_certificate_work.exact_foot_free_rows == 1
        @test stats.curved_certificate_work.exact_foot_free_cells > 0
        @test sum(values(stats.curved_certificate_work.interval_exceptions)) > 0
        @test stats.t_curved_exact_foot_free > 0
        @test all(iszero, values(stats.curved_certificate_exits))
        @test sum(abs, vec(only(blocks)) .- reference) <= 1e-12 * sum(abs, reference)

        if kind === :gl && kernel === :sl
            for exit_mode in (:row, :other)
                chart = _PlacementCappedStarts(:alternate, Tuple{Int, Int}[], NTuple{2, Float64}[], true, exit_mode)
                panel = CurvedPanel((0.0, 0.0, 0.0), chart, ru, r; kind)
                itf = DielectricInterface([panel], [4.0], [1.0])
                other_exits = BI._curved_gl_exact_composite_exits()
                _, blocks, stats = BI._near_panel_blocks(itf, :sl, X, nothing, [BI._Owner[]];
                    q, policy = BI._NodeRulePolicy(0.0), node_rule = false, hbox = 0.0)
                @test stats.curved_certificate_work.exact_foot_repairs == 1
                @test stats.curved_certificate_work.exact_foot_repair_failures == 0
                @test stats.curved_certificate_work.exact_foot_free_rows == (exit_mode === :row)
                @test stats.curved_certificate_exits.gl_composite == 0
                @test BI._curved_gl_exact_composite_exits() - other_exits == (exit_mode === :other)
                @test sum(abs, vec(only(blocks)) .- reference) <= 1e-12 * sum(abs, reference)
            end
        end
    end
end

struct _SlowExactPlacementChart end
(::_SlowExactPlacementChart)(u::Float64, v::Float64) = (u, v, (v - 0.5)^2 / 2)
BI._fit_builder_surrogate(g::BI._CurvedGeom{<:CurvedPanel{_SlowExactPlacementChart}}, ::BI._BatchCurvedNear) = g

@testset "Builder recovers a nonstationary foot on a Float64-only chart" begin
    rule = BI.gl_tensor_rule(4)
    tangents(u, v) = ((1.0, 0.0, 0.0), (0.0, 1.0, v - 0.5))
    P = CurvedPanel((0.0, 0.0, 0.0), _SlowExactPlacementChart(), rule, rule; dmap = tangents)
    itf = DielectricInterface([P], [4.0], [1.0])
    x, n = (1.2, 0.5, 0.95), (0.0, 0.0, 1.0)
    X, N = reshape(collect(x), 3, 1), reshape(collect(n), 3, 1)
    q = BI._BatchCurvedNear(GCQNearQuad(admission = :tensor, reuse = false, quad_tol = 1e-12))

    # The foot is unconverged at the active u = 1 side. Direct product
    # quadrature is well resolved at this target and needs no placement.
    z, w = gausslegendre(32)
    nodes = (1 .+ z) ./ 2
    cardinal(t, i) = prod((t - rule.x[j]) / (rule.x[i] - rule.x[j]) for j in eachindex(rule.x) if j != i)
    basis = [cardinal(t, i) for t in nodes, i in eachindex(rule.x)]
    for kernel in (:sl, :dt)
        ts, blocks, stats = BI._near_panel_blocks(itf, kernel, X, kernel === :dt ? N : nothing, [BI._Owner[]];
            q, policy = BI._NodeRulePolicy(0.0), node_rule = false, hbox = 0.0)
        integrand = map(CartesianIndices((length(nodes), length(nodes)))) do I
            i, j = Tuple(I)
            u, v = nodes[i], nodes[j]
            d = x .- P.lmap(u, v)
            r = norm(d)
            value = kernel === :sl ? inv(r) : d[3] / r^3
            return w[i] * w[j] * hypot(1.0, v - 0.5) * value / (16π)
        end
        reference = vec(transpose(basis' * integrand * basis))
        work = stats.curved_certificate_work
        @test ts == [[1]]
        @test stats.curved_placement_fallbacks == 1 && stats.curved_exact_rows.gl_near == 1
        @test work.exact_foot_repairs == work.exact_foot_repair_failures == work.exact_foot_free_rows == 1
        @test all(iszero, values(stats.curved_certificate_exits))
        @test sum(abs, vec(only(blocks)) .- reference) <= 1e-12 * sum(abs, reference)
    end
end

@testset "Batch builder retains Duffy exclusions on affine self fallback" begin
    rule = BI.gl_tensor_rule(4)
    panel = BI.TensorPanel((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0, 1.0, rule, rule, :gl, 1)
    itf = DielectricInterface([panel], [4.0], [1.0])
    X, N = BI._node_coords(itf)
    owners = BI._node_owners(itf)
    q = GCQNearQuad(reuse = false)
    policy = BI._NodeRulePolicy(0.0)
    expected, rows, _ = BI._near_panel_blocks(itf, :sl, X, N, owners; q, policy, node_rule = false)
    targets, blocks, stats = BI._near_panel_blocks(itf, :sl, X, N, owners;
        q = BI._BatchCurvedNear(q), policy, node_rule = false)
    @test targets == expected
    @test blocks == rows
    @test stats.self_rows == length(panel.points)
    @test stats.batch_walk.noncurved == length(panel.points)

    cfg = BI._near_config(q, itf)
    geom = BI._builder_geom(panel, cfg)
    direct_targets = BI._panel_targets(itf.panels, [geom], 1, [1], X, nothing, owners, :sl)
    direct = zeros(length(rule.x), 1, length(rule.x))
    BI._self_rows!(direct, geom, rule, rule, direct_targets, BI._NearWS();
        η_leaf = cfg.η_leaf, max_depth = cfg.max_depth, panel = 1)
    @test [direct[i, 1, j] for i in eachindex(rule.x) for j in eachindex(rule.x)] == rows[1][1, :]
    @test isequal(direct_targets.excl, [BI._NO_EXCL])
end
