using DielectricBIE, LinearAlgebra, Test
using FastGaussQuadrature: gausslegendre
import DielectricBIE as BI

@testset "Opt-in curved omission radii are local to the source order" begin
    gl = BI.gl_tensor_rule(4)
    z, wz = gausslegendre(6)
    u = vcat((1 .+ z) ./ 4, (3 .+ z) ./ 4)
    wu = vcat(wz, wz) .* u.^(-1 / 3) ./ 4
    graded = BI.TensorRule1D(u, wu, [(0.0, 0.5), (0.5, 1.0)], z, wz,
                            Matrix(Diagonal(u.^(1 / 3))), -1 / 3)
    chart(u, v) = (u, v, (u^2 + v^2) / 8)
    tangent(u, v) = ((one(u), zero(u), u / 4), (zero(v), one(v), v / 4))
    quad = GCQNearQuad(reuse = false)
    node_rule = BI._NodeRulePolicy(0.0)
    @test_throws ArgumentError BI._CurvedOmissionList(; gl = (4 => -1.0,))
    @test_throws ArgumentError BI._CurvedOmissionList(; gcq = (6 => NaN,))
    @test_throws ArgumentError BI._CurvedOmissionList(; gl = (4 => 0.2, 4 => 0.3))
    selection = BI._CurvedOmissionList(; gl = (4 => 0.12,), gcq = (4 => 0.45,))
    @test_throws ArgumentError BI._BatchCurvedNear(quad; list = selection, bernstein = true)
    for (u_rule, kind, radius) in ((gl, :gl, 0.12), (graded, :gcq, 0.45))
        panel = CurvedPanel((2.0, -1.0, 0.0), chart, u_rule, gl; dmap = tangent, kind)
        interface = DielectricInterface([panel], [4.0], [1.0])
        node = length(panel.points) - 1
        visited = [panel.points[node] .+ (0.0, 0.0, z) for z in (0.0, 0.10, 0.35, 10.0)]
        targets = reduce(hcat, collect.(visited))
        owners = [t == 1 ? [BI._owner_of(panel, 1, node, 4)] : BI._Owner[] for t in 1:4]
        diameter = BI._curved_diam(panel, 0.0, 1.0, 0.0, 1.0)
        @test BI._curved_omission_radius(selection, panel) == radius
        expected = findall(x -> minimum(y -> norm(x .- y), panel.points) <= radius * diameter, visited)
        @test 1 < length(expected) < 4
        selected, _, _ = BI._near_panel_blocks(interface, :sl, targets, nothing, owners;
            q = BI._BatchCurvedNear(quad; list = selection), policy = node_rule, node_rule = false)
        @test only(selected) == expected
        missing_order = BI._CurvedOmissionList(; gl = (8 => 1.45,), gcq = (8 => 0.80,))
        infinite_radius = BI._CurvedOmissionList(; gl = (4 => Inf,), gcq = (4 => Inf,))
        normal = reshape(collect(panel.normals[node]), 3, 1)
        for kernel in (:sl, :dt), subtract_node in (false, true)
            normals = kernel === :dt ? repeat(normal; outer = (1, length(visited))) : nothing
            default, default_blocks, _ = BI._near_panel_blocks(interface, kernel, targets, normals, owners;
                q = BI._BatchCurvedNear(quad), policy = node_rule, node_rule = subtract_node)
            legacy, _, _ = BI._near_panel_blocks(interface, kernel, targets, normals, owners;
                q = BI._ExactCurvedNear(quad), policy = node_rule, node_rule = subtract_node)
            @test default == legacy
            @test lastindex(visited) ∉ only(default)
            for list in (missing_order, infinite_radius)
                chosen, blocks, _ = BI._near_panel_blocks(interface, kernel, targets, normals, owners;
                    q = BI._BatchCurvedNear(quad; list), policy = node_rule, node_rule = subtract_node)
                @test chosen == default
                @test reinterpret(UInt64, vec(only(blocks))) == reinterpret(UInt64, vec(only(default_blocks)))
            end
        end
    end
end

@testset "A frozen curved list uses the normal block builder" begin
    gl = BI.gl_tensor_rule(4)
    chart(u, v) = (u, v, (u^2 + v^2) / 8)
    panel = CurvedPanel((0.0, 0.0, 0.0), chart, gl, gl)
    interface = DielectricInterface([panel], [4.0], [1.0])
    q = BI._BatchCurvedNear(GCQNearQuad(reuse = false))
    policy = BI._NodeRulePolicy(0.0)
    listed_targets = [[2, 5, 8]]
    all_blocks, _ = BI._near_block_correction(q, interface, :sl; policy)
    selected, stats = BI._near_block_correction(q, interface, :sl; policy, listed_targets)
    @test selected.rows == listed_targets
    @test stats.near_rows == 3
    @test selected.blocks[1] == all_blocks.blocks[1][listed_targets[1], :]
    @test_throws ArgumentError BI._near_block_correction(q, interface, :sl; policy, listed_targets = [[3, 3]])
end
