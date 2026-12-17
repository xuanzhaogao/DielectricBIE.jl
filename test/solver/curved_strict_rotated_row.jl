using Test, DielectricBIE
using ForwardDiff: Dual, value
import DielectricBIE as BI

isdefined(@__MODULE__, :lens_patches) || include("../shape/lens_patches.jl")

_strict_lens_parameter(x) = x
_strict_lens_parameter(x::Union{BigFloat, BI._DD}) =
    throw(MethodError(_strict_lens_parameter, (x,)))
function _strict_lens_parameter(x::Dual)
    _strict_lens_parameter(value(x))
    return x
end

@testset "Strict rotated p12 lens certifies the close GCQ row" begin
    axis = (1.0, 2.0, 3.0) ./ sqrt(14.0)
    s, c = sincos(1.0)
    a, b, d = axis
    skew = ((0.0, -d, b), (d, 0.0, -a), (-b, a, 0.0))
    rotation = ntuple(3) do i
        ntuple(j -> (i == j ? c : 0.0) + (1 - c) * axis[i] * axis[j] + s * skew[i][j], 3)
    end
    patches = map(lens_patches(1.0, π / 3, π / 3, 4.0, 4.0, 1.0)) do p
        function chart(u, v)
            y = p.map(_strict_lens_parameter(u), _strict_lens_parameter(v))
            return ntuple(i -> rotation[i][1] * y[1] + rotation[i][2] * y[2] + rotation[i][3] * y[3], 3)
        end
        SurfacePatch(chart; p.eps_in, p.eps_out, p.flip)
    end
    itf = curved_gcq_mesh(CurvedGeometry(patches); nlev = 0, n_quad = 12, tol = 1e-10, m = 2).interface
    source, target = 4, 3753
    X, N = BI._node_coords(itf)
    owners = BI._node_owners(itf)
    P = itf.panels[source]
    owner = only(owners[target])
    Q = itf.panels[owner.panel]
    xloc = Q.anchor .- P.anchor .+ Q.lpoints[owner.node]
    u, v, _, _, _ = BI._curved_closest_status(P, xloc, BI._curved_nearest_node(P, xloc))

    # Checked re-anchoring can recover the row even when the descent stalls.
    @test u == 0.0
    @test v ≈ 0.7936589771433084 atol = 1e-14 rtol = 0

    q = BI._BatchCurvedNear(GCQNearQuad(admission = :tensor, reuse = false, quad_tol = 1e-12, η_gcq = 2.0);
                            bernstein = false)
    targets, blocks, stats = BI._near_panel_blocks(itf, :dt, X[:, target:target], N[:, target:target],
        owners[target:target]; sources = [source], q, policy = BI._NodeRulePolicy(0.0), node_rule = false)

    @test !BI.is_gl_panel(P)
    @test targets[source] == [1]
    @test size(blocks[source]) == (1, length(P.points))
    @test all(isfinite, blocks[source]) && any(!iszero, blocks[source])
    @test all(iszero, values(stats.curved_certificate_exits))
end

@testset "Translated Float64-only lens recovers after re-anchoring" begin
    shift = 1000 .* (1.0, 2.0, 2.0) ./ 3
    patches = map(lens_patches(1.0, π / 3, π / 3, 4.0, 4.0, 1.0)) do p
        chart(u, v) = p.map(_strict_lens_parameter(u), _strict_lens_parameter(v)) .+ shift
        SurfacePatch(chart; p.eps_in, p.eps_out, p.flip)
    end
    itf = curved_gcq_mesh(CurvedGeometry(patches); nlev = 1, n_quad = 8, tol = 1e-6, m = 2).interface
    # Source 1, 1e-6 panel diameters outward from the (0, 0.5) side
    # midpoint in the tangent plane. The world target was rounded once.
    X = reshape([334.2277608666157, 666.2194529000254, 666.6666660038395], 3, 1)
    N = reshape([-0.7745966692414834, 0.3872983346207417, -0.5], 3, 1)
    q = BI._BatchCurvedNear(GCQNearQuad(admission = :tensor, reuse = false, quad_tol = 1e-12, η_gcq = 2.0);
                            bernstein = false)
    for kernel in (:sl, :dt)
        targets, blocks, stats = BI._near_panel_blocks(itf, kernel, X, kernel === :dt ? N : nothing,
            [BI._Owner[]]; sources = [1], q, policy = BI._NodeRulePolicy(0.0), hbox = 0.0, node_rule = false)
        @test targets[1] == [1]
        @test stats.curved_placement_fallbacks == 0
        @test stats.batch_walk.unplaced_foot == stats.curved_exact_rows.gcq_near == 1
        @test all(iszero, values(stats.curved_certificate_exits))
        @test all(isfinite, blocks[1]) && any(!iszero, blocks[1])
    end
end
