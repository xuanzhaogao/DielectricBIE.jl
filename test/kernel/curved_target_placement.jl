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

@testset "Closest point stops on a rounded spherical meridian" begin
    θ = π / 3
    function sphere_point(u, v)
        y = 2 * (0.875 + v / 8) - 1
        s = sqrt(1 + y^2)
        φ = (2θ / π) * atan(s, 0.125 + u / 8)
        R = inv(sin(θ))
        radius = R * sin(φ)
        return (radius / s, radius * y / s, R * (cos(φ) - cos(θ)))
    end
    anchor = sphere_point(0.0, 0.0)
    r = BI.gl_tensor_rule(12)
    P = CurvedPanel(anchor, (u, v) -> sphere_point(u, v) .- anchor, r, r)
    x = (-0.12168886062290776, 0.09341768825590871, 0.03060554203050355)
    u, v, _, capped, stagnated = BI._curved_closest_status(P, x, BI._curved_nearest_node(P, x))
    @test !capped && stagnated
    # The v=1 meridian has constant azimuth; project onto its circle.
    X = big.(x) .+ big.(anchor)
    radius = (X[1] + X[2]) / sqrt(big(2))
    height = X[3] + big(inv(sin(θ))) * big(cos(θ))
    polar = atan(radius, height)
    expected = 8 * (sqrt(big(2)) / tan(polar / big(2θ / π)) - big(0.125))
    @test v == 1
    @test abs(big(u) - expected) <= 2e-14
end
