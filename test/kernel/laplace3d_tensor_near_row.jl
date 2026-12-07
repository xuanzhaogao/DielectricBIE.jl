using DielectricBIE
import DielectricBIE as BI
using LinearAlgebra, SparseArrays, Random
using Test
# the near corrections of GL×GL panels are SCTL's (sctl_gl_corrections): they need SCTL.jl
using SCTL
include("near_reference.jl")                   # _near_row_ref: the fine-grid product integration, test-only

@testset "tensor_near_row: clustered quadtree against the fine-grid reference; rules without clusters" begin
    # edge and corner panels with the GCQ rule (dyadic segments), GL panels; targets near and far, near edges and
    # corners, above and beside the panel. The reference (_near_row_ref, a copy of the deleted runtime fallback
    # _tensor_near_row_fine with the leaf order a parameter) at tensor_near_row's own η and 12-point leaves
    itf = single_dielectric_box3d_gcq(1.0, 1.0, 1.0, 10.0, 1.0; nlev = 2, n_quad = 5, rule = edge_gcq_rule(10.0, 1.0; tol = 1e-8))
    rng = MersenneTwister(11)
    nx = (0.3, -0.5, 0.8) ./ norm((0.3, -0.5, 0.8))
    kerns = (d -> 1 / (4π * norm(d)), d -> BI._tensor_dnG(nx, d))
    worst = 0.0
    for kind in (:gl, :edge, :corner), k in 1:2
        p = rand(rng, filter(q -> q.kind == kind, itf.panels))
        for _ in 1:25
            u, v = rand(rng) * 1.4 - 0.2, rand(rng) * 1.4 - 0.2
            h = 10.0^(-rand(rng) * 5) * max(p.Lu, p.Lv)
            u = rand(rng) < 0.3 ? 10.0^(-rand(rng) * 8) : u          # close to the edge at u = 0
            xl = p.o .+ (u * p.Lu) .* p.eu .+ (v * p.Lv) .* p.ev .+ (rand(rng, (-1, 1)) * h) .* p.normal
            for kern in kerns
                a = tensor_near_row(kern, p, xl); b = _near_row_ref(kern, p, xl)
                worst = max(worst, maximum(abs, a - b) / sum(abs, b))
            end
        end
    end
    @test worst < 1e-12
    # a reused workspace gives the same rows
    p = first(filter(q -> q.kind == :corner, itf.panels)); ws = BI._TensorRowWS(itf.panels)
    xl = p.o .+ (0.3 * p.Lu) .* p.eu .+ (0.2 * p.Lv) .* p.ev .+ (0.05 * p.Lu) .* p.normal
    @test tensor_near_row(kerns[1], p, xl; ws) == tensor_near_row(kerns[1], p, xl)
    # the runtime fine-grid fallback is gone: a rule whose fine segments do not tile [0, 1] from 0 (no clusters) is
    # walked from one root per fine segment (the near traversal's roots), against the reference over its segments
    @test !isdefined(BI, :_tensor_near_row_fine)
    z0, wz = BI.gausslegendre(8)
    segs = [(0.0, 0.3), (0.45, 0.7), (0.7, 1.0)]                # a gap: no cluster tables
    x = reduce(vcat, [sa .+ (sb - sa) .* (1 .+ z0) ./ 2 for (sa, sb) in segs])
    w = reduce(vcat, [(sb - sa) / 2 .* wz for (sa, sb) in segs])
    rg = BI.TensorRule1D(x, w, segs, z0, wz, Matrix(1.0I, length(x), length(x)), 0.0)
    @test isempty(BI._tensor_near_tables(rg).clu) && length(BI._near_roots(rg, BI.gl_tensor_rule(6))) == 3
    pg = TensorPanel((0.0, 0.0, 1.0), (0.1, 0.2, 0.3), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.6, 0.4, rg,
                     BI.gl_tensor_rule(6), :edge, 1)
    wg = 0.0
    for (u, v, h) in ((0.37, 0.5, 1e-3), (0.31, 0.2, 1e-6), (0.71, 0.9, 0.2), (1.2, 0.5, 0.01), (0.05, -0.1, 1e-9))
        xl = pg.o .+ (u * pg.Lu) .* pg.eu .+ (v * pg.Lv) .* pg.ev .+ h .* pg.normal
        for kern in kerns
            a = tensor_near_row(kern, pg, xl); b = _near_row_ref(kern, pg, xl)
            wg = max(wg, maximum(abs, a - b) / sum(abs, b))
        end
    end
    @test wg < 1e-12
    (worst < 1e-12 && wg < 1e-12) || @info "tensor_near_row against the reference" clustered = worst without_clusters = wg

    # the corrections convert to blocks by the equal-rows fast path; the general path agrees
    C, _ = laplace3d_DT_tensor_corrections(itf; quad_tol = 1e-8)
    B = BI.BlockCorrection(C, itf)
    @test sparse(B) == C
    x = randn(rng, size(C, 2))
    @test B * x ≈ C * x rtol = 1e-13
    Cp = copy(C); Cp.nzval[1] = 0.0; dropzeros!(Cp)               # one column with fewer rows: general path
    @test sparse(BI.BlockCorrection(Cp, itf)) == Cp
end
