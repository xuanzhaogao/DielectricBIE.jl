# Standalone determinism fixture. Run in separate processes at 1 and 96 threads.
using DielectricBIE, LinearAlgebra, SHA
import DielectricBIE as DB
include(joinpath(@__DIR__, "..", "shape", "lens_patches.jl"))

struct ForcedCappedChart{F}
    map::F
end

(chart::ForcedCappedChart)(u, v) = chart.map(u, v)

function DB._curved_closest_status(P::CurvedPanel{<:ForcedCappedChart}, x, seed,
                                    iterations::Int = DB._CURVED_CLOSEST_ITERATIONS)
    nv = length(P.rv.x)
    u, v = P.ru.x[cld(seed, nv)], P.rv.x[mod1(seed, nv)]
    return u, v, norm(x .- P.lmap(u, v)), true, false
end

function forced_fixture()
    geometry = CurvedGeometry(lens_patches(1.0, π / 3, π / 3, 4.0, 4.0, 1.0))
    mesh = curved_gcq_mesh(geometry; nlev = 1, n_quad = 8, tol = 1e-6)
    side, pole = mesh.interface.panels[[4, 17]]
    panels = [CurvedPanel(P.anchor, ForcedCappedChart(P.lmap), P.ru, P.rv; P.kind, P.flip, P.dmap)
              for P in (side, pole)]
    points, normals = NTuple{3, Float64}[], NTuple{3, Float64}[]
    for (P, feet) in ((side, ((0.3, 0.4), (0.71, 0.18))),
                      (pole, ((0.9999, 0.9999), (0.95, 0.97))))
        @assert DB.is_gl_panel(P)
        diameter = DB._curved_diam(P, 0.0, 1.0, 0.0, 1.0)
        for foot in feet, gap in (1e-3, 1e-5)
            _, _, n, _ = DB.curved_frame(P, foot...)
            push!(points, P.anchor .+ P.lmap(foot...) .+ (gap * diameter) .* n)
            push!(normals, Tuple(normalize(collect(n) .+ [0.2, -0.1, 0.3])))
        end
    end
    itf = DB.DielectricInterface{CurvedPanel, Float64}(panels, [4.0, 4.0], [1.0, 1.0])
    return itf, reduce(hcat, collect.(points)), reduce(hcat, collect.(normals))
end

function forced_cap_hashes()
    BLAS.set_num_threads(1)
    itf, X, N = forced_fixture()
    owners = [DB._Owner[] for _ in axes(X, 2)]
    q = DB._BatchCurvedNear(GCQNearQuad(admission = :tensor, reuse = false, quad_tol = 1e-12); stream_rows = 1)
    println((; fixture = :forced_cap, package = pkgdir(DB), threads = Threads.nthreads()))
    for kernel in (:dt, :sl), node_rule in (false, true)
        tsl, blocks, stats = DB._near_panel_blocks(itf, kernel, X, kernel === :dt ? N : nothing, owners;
            q, policy = DB._NodeRulePolicy(0.0), node_rule, hbox = 0.0)
        @assert all(i -> i in tsl[1], 1:4) && all(i -> i in tsl[2], 5:8)
        work = stats.curved_certificate_work
        # The checked re-anchor can resolve these caps before A's exact
        # repair. Require the cap itself and consistent recovery counts.
        @assert stats.curved_placement_fallbacks == 8
        @assert 0 <= work.exact_foot_repair_failures <= work.exact_foot_repairs <= stats.curved_placement_fallbacks
        @assert work.exact_foot_free_rows >= work.exact_foot_repair_failures
        @assert iszero(work.exact_foot_free_rows) == iszero(work.exact_foot_free_cells)
        @assert all(iszero, values(stats.curved_certificate_exits))
        ctx = SHA.SHA256_CTX()
        for (targets, block) in zip(tsl, blocks)
            @assert all(isfinite, block)
            SHA.update!(ctx, reinterpret(UInt8, Int64.(targets)))
            SHA.update!(ctx, reinterpret(UInt8, vec(block)))
        end
        println((; kernel, node_rule, stats.near_rows, stats.curved_placement_fallbacks, stats.curved_certificate_exits,
            work.exact_foot_repairs, work.exact_foot_repair_failures, work.exact_foot_free_rows,
            work.exact_foot_free_cells, work.interval_exceptions))
        println("hash kernel=", kernel, " corrected=", node_rule, " sha256=", bytes2hex(SHA.digest!(ctx)))
        flush(stdout)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    forced_cap_hashes()
end
