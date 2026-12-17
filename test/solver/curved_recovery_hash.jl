using Test, DielectricBIE, LinearAlgebra, SHA
using Logging: NullLogger, with_logger
import DielectricBIE as BI

struct _RecoveryHashChart
    enclosure::Bool
end

function (chart::_RecoveryHashChart)(u, v)
    if !chart.enclosure && u isa BI.IA.Interval
        throw(ArgumentError("test chart declines interval enclosures"))
    end
    return (u, v, (u^2 + v^2) / 8)
end

function BI._curved_closest_status(P::CurvedPanel{_RecoveryHashChart}, x, seed,
                                  iterations::Int = BI._CURVED_CLOSEST_ITERATIONS)
    nv = length(P.rv.x)
    u, v = P.ru.x[cld(seed, nv)], P.rv.x[mod1(seed, nv)]
    return u, v, norm(x .- P.lmap(u, v)), true, false
end

BI._curved_gl_near_anchor_target(::CurvedPanel{_RecoveryHashChart}, g, t) =
    throw(ArgumentError("test chart declines capped re-anchoring"))

function curved_recovery_hashes()
    BLAS.set_num_threads(1)
    r = BI.gl_tensor_rule(4)
    panels = [CurvedPanel((8.0 * (i - 1), 0.0, 0.0), _RecoveryHashChart(i == 1), r, r) for i in 1:2]
    itf = DielectricInterface(panels, [4.0], [1.0])
    feet = ((0.3, 0.4), (0.7, 0.2))
    points = [collect(P.anchor .+ P.lmap(foot...) .+ (0.0, 0.0, 0.04)) for P in panels for foot in feet]
    X = reduce(hcat, points)
    N = repeat([0.0, 0.0, 1.0], 1, size(X, 2))
    owners = [BI._Owner[] for _ in axes(X, 2)]
    q = BI._BatchCurvedNear(GCQNearQuad(reuse = false, quad_tol = 1e-12); stream_rows = 1)
    for kernel in (:sl, :dt)
        targets, blocks, stats = with_logger(NullLogger()) do
            BI._near_panel_blocks(itf, kernel, X, kernel === :dt ? N : nothing, owners;
                q, policy = BI._NodeRulePolicy(0.0), node_rule = false, hbox = 0.0)
        end
        work = stats.curved_certificate_work
        @assert targets == [[1, 2], [3, 4]]
        @assert stats.batch_streams == stats.curved_placement_fallbacks == stats.curved_exact_rows.gl_near == 4
        @assert work.exact_foot_repairs == 4
        @assert work.exact_foot_repair_failures == work.exact_foot_free_rows == 2
        @assert work.exact_foot_free_cells > 0 && get(work.interval_exceptions, ArgumentError, 0) > 0
        @assert all(iszero, values(stats.curved_certificate_exits))
        ctx = SHA.SHA256_CTX()
        for (ids, block) in zip(targets, blocks)
            @assert all(isfinite, block)
            SHA.update!(ctx, reinterpret(UInt8, Int64.(ids)))
            SHA.update!(ctx, reinterpret(UInt8, vec(block)))
        end
        println("hash ", kernel, " ", bytes2hex(SHA.digest!(ctx)))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    curved_recovery_hashes()
else
    @testset "Curved exact repair and foot-free rows are thread deterministic" begin
        hashes = map((1, 4)) do nt
            cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -t $nt,0 $(@__FILE__)`
            output = read(addenv(cmd, "OMP_NUM_THREADS" => string(nt), "TKM3D_FINUFFT_NTHREADS" => string(nt),
                                 "OPENBLAS_NUM_THREADS" => "1"), String)
            filter(line -> startswith(line, "hash "), split(output, '\n'))
        end
        @test length(first(hashes)) == 2
        @test hashes[1] == hashes[2]
    end
end
