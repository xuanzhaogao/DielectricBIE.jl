using DielectricBIE, Test

@testset "Curved stream cuts preserve order and bound predicted work" begin
    DB = DielectricBIE
    scores = [1, 12, 12, 40, 9, 1, 1, 1]
    items = DB._CurvedBatchItem[]
    DB._push_curved_streams!(t -> scores[t], items, 2, collect(eachindex(scores)), :gcq, true, 3, 20)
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
