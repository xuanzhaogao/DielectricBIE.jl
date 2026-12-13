using DielectricBIE, LinearAlgebra, Test
using FastGaussQuadrature: gausslegendre
import DielectricBIE as BI

@testset "Curved batched node placement skips exact charts on separated inputs" begin
    gl = BI.gl_tensor_rule(4)
    z, wz = gausslegendre(4)
    u = vcat((1 .+ z) ./ 4, (3 .+ z) ./ 4)
    wu = vcat(wz, wz) .* u.^(-1 / 3) ./ 4
    gcq = BI.TensorRule1D(u, wu, [(0.0, 0.5), (0.5, 1.0)], z, wz,
                         Matrix(Diagonal(u.^(1 / 3))), -1 / 3)
    evaluations = Ref(0)
    chart(u, v) = (u, v, (u^2 + v^2) / 8)
    function counted_chart(u, v)
        evaluations[] += 1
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
        evaluations[] = 0
        ts, blocks, st = BI._near_panel_blocks(interface, :sl, X, nothing, owners;
                                              q, sources = [1], policy, node_rule = false)
        @test evaluations[] == own_evals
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
    restrict() = BI._curved_gcq_restrict(g, bounds)
    @test size(restrict().geometry.coeffs) == (2, 2)
    @test (@allocated restrict()) < 48_000
end
