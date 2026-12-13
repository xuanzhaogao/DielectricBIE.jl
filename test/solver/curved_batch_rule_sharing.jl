using DielectricBIE, FastGaussQuadrature, LinearAlgebra, Test

@noinline function weighted_child_admissions(cache::C, box, target) where C
    return sum(1:100; init = 0) do _
        DielectricBIE._curved_gcq_batch_child_admit!(cache, box, 6, target, 1e4, cache.min_gap)
    end
end

@testset "Curved source rules are shared across isolated row streams" begin
    DB = DielectricBIE
    gl = DB.gl_tensor_rule(8)
    z, w = gausslegendre(6)
    u = vcat((1 .+ z) ./ 4, (3 .+ z) ./ 4)
    wu = vcat(w, w) .* u.^(-1 / 3) ./ 4
    gcq = DB.TensorRule1D(u, wu, [(0.0, 0.5), (0.5, 1.0)], z, w,
                         Matrix(Diagonal(u.^(1 / 3))), -1 / 3)
    chart(u, v) = (u, v, (u^2 + v^2) / 8)
    tangents(u, v) = ((one(u), zero(u), u / 4), (zero(v), one(v), v / 4))
    for (rule, kind) in ((gl, :gl), (gcq, :gcq))
        P = CurvedPanel((0.0, 0.0, 0.0), chart, rule, gl; dmap = tangents, kind)
        geometry = DB._fit_curved_surrogate(P)
        cache(seeds) = kind === :gl ? DB._curved_gl_near_cache(P, seeds) :
                                     DB._curved_gcq_near_cache(P, geometry; rule_store = seeds)
        rules(shared) = kind === :gl ? DB._curved_gl_near_rules(P, geometry; shared) :
                                      DB._curved_gcq_rule_store(P, geometry)
        function fill_rows!(Y, work, targets, key)
            if kind === :gl
                DB._curved_gl_near_rows!(Y, geometry, work, targets, key)
            else
                DB._curved_gcq_near_rows!(Y, geometry, work, targets, key)
            end
        end
        standalone_count(c) = kind === :gl ? count(b -> b !== nothing && b.rule !== nothing, c.boxes) :
                                               length(c.rule_store.rules) - 1
        if kind === :gcq
            stream = cache(rules(true))
            box = DB._curved_gl_batch_box(geometry, stream.hessian, (0.0, 0.25, 0.0, 0.25))
            target = DB._CurvedCoeff(100.0, 100.0, 100.0)
            @test weighted_child_admissions(stream, box, target) == 100
            @test (@allocated weighted_child_admissions(stream, box, target)) == 0
        end
        x = [DB.curved_lpoint(P, a, b) .+ (0.0, 0.0, h)
             for (a, b, h) in Iterators.product((0.22, 0.49, 0.76), (0.26, 0.63), (0.03, 0.12))]
        n = (0.0, 0.0, 1.0)
        for key in (Val(:dt), Val(:sl))
            single = cache(rules(false))
            targets = [DB._CurvedGLNearTarget(geometry, single, t, n) for t in vec(x)]
            reference = zeros(length(P.points), length(targets))
            fill_rows!(reference, single, targets, key)
            @test standalone_count(single) > 0
            for cap in (3, 7)
                seeds = rules(true)
                ranges = collect(Iterators.partition(eachindex(targets), cap))
                streams = [cache(seeds) for _ in ranges]
                @test streams[1].work !== streams[2].work
                @test allunique(propertynames(streams[1]))
                rows = similar(reference)
                DB._tforeach(eachindex(ranges)) do i
                    r = ranges[i]
                    fill_rows!(view(rows, :, r), streams[i], targets[r], key)
                end
                @test reinterpret(UInt64, vec(rows)) == reinterpret(UInt64, vec(reference))
                published = kind === :gl ? sum(t -> count(!isnothing, values(t)), seeds.shared.rules.tables) :
                                           length(seeds.rules) - 1
                @test published == standalone_count(single)
            end
        end
        itf = DielectricInterface([P], [4.0], [1.0])
        X = reduce(hcat, [collect(t) for t in vec(x)])
        N = repeat(collect(n), 1, size(X, 2))
        owners = [DB._Owner[] for _ in axes(X, 2)]
        q = GCQNearQuad(reuse = false)
        policy = DB._NodeRulePolicy(0.0)
        for kernel in (:dt, :sl), node_rule in (false, true)
            function build(cap)
                selector = DB._BatchCurvedNear(q; stream_rows = cap)
                return DB._near_panel_blocks(itf, kernel, X, kernel === :dt ? N : nothing, owners;
                                             q = selector, policy, node_rule)
            end
            indices, reference, _ = DB._with_serial_tforeach(() -> build(typemax(Int)))
            actual_indices, rows, stats = build(3)
            @test actual_indices == indices
            @test stats.batch_streams > 1
            @test reinterpret(UInt64, vec(only(rows))) == reinterpret(UInt64, vec(only(reference)))
        end
    end
end
