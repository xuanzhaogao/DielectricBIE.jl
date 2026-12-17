using DielectricBIE, Test

@testset "Curved stream cuts preserve order and bound predicted work" begin
    DB = DielectricBIE
    scores = [1, 12, 12, 40, 9, 1, 1, 1]
    items = DB._CurvedBatchItem[]
    indices = collect(eachindex(scores))
    DB._push_curved_streams!(t -> scores[t], items, 2, indices, :gcq, true, 3, 20)
    @test all(item -> parent(item[2]) === indices, items)
    @test getindex.(items, 2) == [[1, 2], [3], [4], [5, 6, 7], [8]]
    @test getindex.(items, 5) == [13, 12, 40, 11, 1]
    @test all(item -> item[1] == 2 && item[3] && item[4] === :gcq, items)
end

@testset "Cost-based streams preserve p12 grouped GL blocks" begin
    DB = DielectricBIE
    gl = DB.gl_tensor_rule(12)
    chart(u, v) = (u, v, 0.12u * v)
    tangents(u, v) = ((one(u), zero(u), 0.12v), (zero(v), one(v), 0.12u))
    P = DB.CurvedPanel((0.0, 0.0, 0.0), chart, gl, gl; dmap = tangents, kind = :face)
    itf = DielectricInterface([P], [4.0], [1.0])
    xyz = [(0.24 + 0.013i, 0.13 + 0.02j, h)
           for i in 1:12 for j in 1:3 for h in (-0.13, 0.08, 0.14)]
    X = reduce(hcat, [collect(x) for x in xyz])
    normals = repeat([0.0, 0.0, 1.0], 1, length(xyz))
    owners = [DB._Owner[] for _ in xyz]
    q = GCQNearQuad(reuse = false)
    policy = DB._NodeRulePolicy(0.0)
    for kernel in (:sl, :dt), node_rule in (false, true)
        function build(cap)
            selector = DB._BatchCurvedNear(q; stream_rows = cap)
            return DB._near_panel_blocks(itf, kernel, X, kernel === :dt ? normals : nothing, owners;
                                         q = selector, policy, node_rule)
        end
        ref_list, reference, ref_stats = DB._with_serial_tforeach(() -> build(typemax(Int)))
        actual_list, actual, stats = build(7)
        @test ref_stats.batch_max_stream_rows >= 32
        @test 0 < stats.batch_max_stream_rows <= 7
        @test stats.batch_max_stream_points > 0
        @test actual_list == ref_list
        @test reinterpret(UInt64, only(actual)) == reinterpret(UInt64, only(reference))
    end
end
using DielectricBIE, Test

if !isdefined(@__MODULE__, :lens_patches)
    include(joinpath(dirname(dirname(pathof(DielectricBIE))), "test", "shape", "lens_patches.jl"))
end

@testset "Weighted own nodes have a separate stream budget" begin
    DB = DielectricBIE
    lens = CurvedGeometry(lens_patches(1.0, π / 3, π / 3, 4.0, 4.0, 1.0))
    mesh = curved_gcq_mesh(lens; nlev = 0, n_quad = 12, tol = 1e-12)
    panel = first(filter(!DB.is_gl_panel, mesh.interface.panels))
    itf = DielectricInterface([panel], [4.0], [1.0])
    q = DB._BatchCurvedNear(GCQNearQuad(reuse = false))
    geometry = DB._fit_builder_surrogate(DB._builder_geom(panel, DB._near_config(q, itf)), q)
    X = first(DB._node_coords(itf))
    indices = collect(axes(X, 2))
    targets = DB._panel_targets([panel], [geometry], 1, indices, X, nothing,
                                DB._node_owners(itf), :sl; deferred_curved = true)
    state = (; stream_rows = DB._CURVED_BATCH_STREAM_ROWS, streams = zeros(Int, 1),
             max_stream_rows = zeros(Int, 1), max_stream_points = zeros(Int, 1))
    plan = DB._curved_batch_source_plan(geometry, targets, indices, 1, :gcq, Val(:sl), state)
    @test reduce(vcat, getindex.(plan.items, 2)) == indices
    @test all(item -> item[3] && item[4] === :gcq, plan.items)
    @test only(state.max_stream_rows) <= 128
    @test only(state.max_stream_points) <= 12_000_000
end

@testset "Far target hints keep planning allocation bounded" begin
    DB = DielectricBIE
    gl = DB.gl_tensor_rule(12)
    chart(u, v) = (u, v, (u^2 + v^2) / 8)
    tangents(u, v) = ((one(u), zero(u), u / 4), (zero(v), one(v), v / 4))
    panel = DB.CurvedPanel((0.0, 0.0, 0.0), chart, gl, gl; dmap = tangents)
    itf = DielectricInterface([panel], [4.0], [1.0])
    q = DB._BatchCurvedNear(GCQNearQuad(reuse = false))
    geom = DB._fit_builder_surrogate(DB._builder_geom(panel, DB._near_config(q, itf)), q)
    function planner_bytes(n)
        w = repeat([0.4, 0.5, 0.4], 1, n)
        targets = DB._NearTargets(zeros(n), zeros(n), w, nothing, fill((0, 0), n),
                                  fill(DB._NO_EXCL, n), Float64[], true)
        indices = collect(1:n)
        state = (; stream_rows = q.stream_rows, streams = zeros(Int, 1),
                 max_stream_rows = zeros(Int, 1), max_stream_points = zeros(Int, 1))
        DB._curved_batch_source_plan(geom, targets, indices, 1, :gl, Val(:sl), state)
        return @allocated DB._curved_batch_source_plan(geom, targets, indices, 1, :gl, Val(:sl), state)
    end
    small = planner_bytes(128)
    large = planner_bytes(8192)
    @test large - small <= 128 * (8192 - 128)
end
