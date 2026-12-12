using DielectricBIE, Test
import DielectricBIE as BI

@testset "Curved target displacement near the chart anchor" begin
    r = BI.gl_tensor_rule(4)
    height(u, v) = (u^2 + v^2) / 2
    chart(u, v) = (u, v, (16.0 + height(u, v)) - 16.0)
    tangents(u, v) = ((1.0, 0.0, u), (0.0, 1.0, v))
    P = CurvedPanel((0.0, 0.0, 16.0), chart, r, r; dmap = tangents)
    u, v = 1 / 32, 1 / 64
    x = (u, v, height(u, v) + 2.0^-20)
    us, vs, _, w = BI._curved_target(P, x)
    foot = (big(us), big(vs), height(big(us), big(vs)))
    separation = big.(x) .- foot
    error = big.(w) .- separation
    normal = (-big(us), -big(vs), big(1))
    @test maximum(abs, error) <= 8eps(Float64) * max(u, v)
    @test abs(sum(error .* normal)) <= 3e-18
end
