using DielectricBIE, Test
import DielectricBIE as BI

module CurvedSLContactFixture
using DielectricBIE
include(joinpath(@__DIR__, "..", "shape", "lens_patches.jl"))
end

@testset "Fitted contact reach encloses a chart outside the legacy list" begin
    r = BI.gl_tensor_rule(4)
    chart(u, v) = (u, v, 4u * (1 - u) * v * (1 - v))
    P = CurvedPanel((0.0, 0.0, 0.0), chart, r, r)
    ps = [P]
    itf = DielectricInterface(ps, [4.0], [1.0])
    q = BI._SurrogateCurvedNear(GCQNearQuad(η_gcq = 0.1, reuse = false))
    cf = BI._near_config(q, itf)
    g = BI._fit_builder_surrogate(BI._builder_geom(P, cf), q)
    @test BI._has_surrogate(g)
    sel, enclosure = BI._builder_sel(P, cf)
    x = chart(0.5, 0.5)
    @test !BI._isnear(sel, x)
    X = reshape(collect(x), 3, 1)
    hb = BI._snap_floor(ps)
    ts, zero = BI._panel_list(ps, P, 1, sel, enclosure, BI.KDTree(X), X, nothing,
                              [BI._Owner[]], :sl, cf, g, hb)
    @test ts == [1]
    @test zero == [false]
end

@testset "Default SL contact tolerance on a split-sphere disk" begin
    patches = CurvedSLContactFixture.lens_patches(1.0, π / 2, π / 2, 2.0, 8.0, 1.0)
    mesh = curved_gcq_mesh(CurvedGeometry(patches); nlev = 1, n_quad = 8, tol = 1e-6)
    itf = mesh.interface
    k = 43
    P = itf.panels[k]
    x = P.anchor .+ P.lmap(0.42, 0.53)
    X = reshape(collect(x), 3, 1)
    owners = [BI._Owner[]]
    hb = BI._snap_floor(itf.panels)
    policy = BI._NodeRulePolicy(0.0)
    q = GCQNearQuad(reuse = false)
    for route in (BI._ExactCurvedNear(q), BI._SurrogateCurvedNear(q; bernstein = false),
                  BI._GLCurvedNear(q; bernstein = false))
        expected_ts, expected, _ = BI._near_panel_blocks(itf, :sl, X, nothing, owners;
            sources = [k], q = route, policy, hbox = hb, node_rule = false)
        ts, actual, stats = BI._near_panel_blocks(itf, :sl, X, nothing, owners;
            sources = [k], q = route, policy, node_rule = false)
        @test ts[k] == expected_ts[k] == [1]
        @test stats.self_rows == 1
        @test actual[k] == expected[k]
    end
end
