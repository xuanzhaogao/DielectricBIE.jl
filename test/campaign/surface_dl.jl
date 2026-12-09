using DielectricBIE, HCubature, LinearAlgebra, Test
import DielectricBIE as BI

@testset "affine source-normal double layer" begin
    rule = BI.gl_tensor_rule(4)
    p = BI.TensorPanel((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                       (0.0, 1.0, 0.0), 1.0, 1.0, rule, rule, :gl, 1)
    other = BI.TensorPanel((-1.0, 0.0, 0.0), (1.02, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                           (0.0, 0.0, 1.0), 1.0, 1.0, rule, rule, :gl, 2)
    itf = BI.DielectricInterface([p, other], [2.0, 2.0], [1.0, 1.0])
    X = [0.42 0.64 other.points[5][1] 0.3 0.3;
         0.58 0.47 other.points[5][2] 0.4 0.4;
         0.20 -0.002 other.points[5][3] 0.0 eps()]
    _, owners = BI._snap_targets(itf.panels, :none, X)
    q = GCQNearQuad()
    policy = BI._NodeRulePolicy(0)
    build(Y, own; kw...) = BI._near_panel_blocks(itf, :dl, Y, nothing, own; sources = [1], q, policy, kw...)
    ts, rows, _ = build(X, owners; node_rule = false)
    @test all(t -> t in ts[1], 1:3)
    @test 4 ∉ ts[1]
    @test iszero(rows[1][findfirst(==(5), ts[1]), :])
    # Integrate each cardinal on the unit square using an independent adaptive cubature.
    basis(i, u) = prod((u - rule.x[j]) / (rule.x[i] - rule.x[j]) for j in eachindex(rule.x) if j != i)
    # The same affine map with its normal reversed. An arbitrary target needs no owner.
    curved = CurvedPanel((0.0, 0.0, 0.0), (u, v) -> (u, v, zero(u)), rule, rule; flip = true)
    curved_itf = BI.DielectricInterface([curved], [2.0], [1.0])
    tc, rc, _ = BI._near_panel_blocks(curved_itf, :dl, X, nothing, [BI._Owner[] for _ in axes(X, 2)];
        q = GCQNearQuad(admission = :planar, assume_flat = true), policy, node_rule = false)
    @test 4 ∉ tc[1]
    @test iszero(rc[1][findfirst(==(5), tc[1]), :])
    for t in 1:3
        @test rc[1][findfirst(==(t), tc[1]), :] ≈ -rows[1][findfirst(==(t), ts[1]), :] rtol = 2e-12
    end
    row_error = Float64[]
    for t in 1:3
        x, y, z = X[:, t]
        function cardinal_integral(i, j)
            value, _ = hcubature((0.0, 0.0), (1.0, 1.0); atol = 2e-17, rtol = 1e-13) do uv
                u, v = uv
                basis(i, u) * basis(j, v) * z / (4π * ((x - u)^2 + (y - v)^2 + z^2)^1.5)
            end
            return value
        end
        ref = [cardinal_integral(i, j) for i in eachindex(rule.x) for j in eachindex(rule.x)]
        row = rows[1][findfirst(==(t), ts[1]), :]
        push!(row_error, maximum(abs, row - ref) / sum(abs, ref))
        @test last(row_error) <= 1e-13
    end

    @info "source-normal double-layer cardinal error" maximum_relative_error = maximum(row_error)

    ts, C, _ = build(X, owners)
    t = 5
    row = C[1][findfirst(==(t), ts[1]), :]
    node = [p.weights[j] * X[3, t] / (4π * norm(Tuple(X[:, t]) .- y)^3)
            for (j, y) in enumerate(p.points)]
    @test row ≈ -node rtol = 8eps() atol = 0.0
    for t in 1:3
        ti, Ci, _ = build(X[:, t:t], owners[t:t]; batch = 1)
        @test ti[1] == [1]
        @test Ci[1][1, :] == C[1][findfirst(==(t), ts[1]), :]
    end
end
