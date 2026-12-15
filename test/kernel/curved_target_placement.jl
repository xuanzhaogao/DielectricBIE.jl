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

@testset "Curvature resolves a slowly contracting edge foot" begin
    rule = BI.gl_tensor_rule(4)
    chart(u, v) = (u, v, (v - 0.5)^2 / 2)
    panel = CurvedPanel((0.0, 0.0, 0.0), chart, rule, rule)
    x = (1.2, 0.5, 0.95)
    u, v, distance, capped, recovered = BI._curved_closest_status(panel, x, BI._curved_nearest_node(panel, x))
    @test !capped && recovered
    @test (u, v) == (1.0, 0.5)
    @test distance ≈ hypot(x[1] - 1, x[3]) rtol = eps(Float64)
end

@testset "A corner normal cone resolves a vanishing interior step" begin
    rule = BI.gl_tensor_rule(12)
    chart(u, v) = (u, v, u^2 / 100)
    panel = CurvedPanel((0.0, 0.0, 0.0), chart, rule, rule)
    x = (0.0, 0.0, 0.2)
    u, v, distance, capped, _ = BI._curved_closest_status(panel, x, BI._curved_nearest_node(panel, x))
    @test !capped
    @test (u, v) == (0.0, 0.0)
    @test distance == x[3]
end

@testset "Warm curved placement keeps the displacement integration unboxed" begin
    rule = BI.gl_tensor_rule(8)
    chart(u, v) = (u, v, (u^2 + v^2) / 8)
    panel = CurvedPanel((0.0, 0.0, 0.0), chart, rule, rule)
    function placement_bytes(P, x)
        BI._curved_target_status(P, x)
        return @allocated BI._curved_target_status(P, x)
    end
    @test placement_bytes(panel, (0.39, 0.63, 0.22)) == 0
end

@testset "Chart-coordinate rounding resolves a small contact residual" begin
    rule = BI.gl_tensor_rule(16)
    a = (-1.0, -1.0, 1.0)
    r0 = sqrt(3.0)
    function chart(u, v)
        increment = (u / 8, v / 8, zero(u))
        r = sqrt(sum(abs2, a .+ increment))
        radial = (2 * BI._dot3(a, increment) + sum(abs2, increment)) / (r + r0)
        return (increment .- (radial / r0) .* a) ./ r
    end
    function tangents(u, v)
        w = (u / 8 - 1, v / 8 - 1, one(u))
        r = sqrt(sum(abs2, w))
        y = w ./ r
        e1, e2 = (one(u), zero(u), zero(u)), (zero(v), one(v), zero(v))
        return (e1 .- y[1] .* y) ./ (8r), (e2 .- y[2] .* y) ./ (8r)
    end
    panel = CurvedPanel(a ./ r0, chart, rule, rule; dmap = tangents)
    x = (-0.01081745439260584, 0.022266980058894603, 0.01081745439260584)
    u, v, distance, capped, _ = BI._curved_closest_status(panel, x, BI._curved_nearest_node(panel, x))
    @test !capped
    @test abs(u) <= 8eps(Float64) && abs(v - 0.45) <= 8eps(Float64)
    @test distance <= 2eps(Float64)
end

@testset "Nonfinite chart tangents do not certify a placement" begin
    rule = BI.gl_tensor_rule(4)
    chart(u, v) = (u, v, zero(u))
    bad_seed = Ref(false)
    function tangents(u, v)
        if bad_seed[] || abs(u - 0.5) < 0.01
            return (NaN, NaN, NaN), (NaN, NaN, NaN)
        end
        return (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    end
    panel = CurvedPanel((0.0, 0.0, 0.0), chart, rule, rule; dmap = tangents)
    for bad in (false, true)
        bad_seed[] = bad
        _, _, _, w, capped, stagnated = BI._curved_target_status(panel, (0.5, 0.5, 0.1))
        @test capped && !stagnated
        @test all(isfinite, w)
    end
end

@testset "Lifted recovery certifies physical rounding beside chart endpoints" begin
    warp(q) = q + 0.95q*(1 - q)*(2q - 1)
    function sphere(u, v)
        x = (warp(u)/8 - 1, warp(v)/8 - 1, one(u))
        return x ./ BI._norm3(x)
    end
    anchor = sphere(0.0, 0.0)
    chart(u, v) = sphere(u, v) .- sphere(zero(u), zero(v))
    rule = BI.gl_tensor_rule(12)
    panel = CurvedPanel(anchor, chart, rule, rule)
    for (x, expected) in (
        ((-0.024547119033932585, 0.013071467730039865, 0.024547119033932585), (0.0, 0.5)),
        ((0.013071467730039865, -0.024547119033932585, 0.024547119033932585), (0.5, 0.0)),
        ((0.00035650024059030727, 0.010392419723538993, -0.00035650024059030727), (0.0, 0.23)),
        ((0.051757343086889174, -0.02332736064207319, 0.02332736064207319), (1.0, 0.0)),
    )
        u, v, _, capped, _ = BI._curved_closest_status(panel, x, BI._curved_nearest_node(panel, x))
        @test !capped
        @test maximum(abs, (u, v) .- expected) <= 8eps(Float64)
        # Radial distance to the sphere bounds the chart distance below.
        lifted_x = big.(x) .+ sphere(big(0.0), big(0.0))
        distance = BI._norm3(lifted_x .- sphere(big(u), big(v)))
        nearest = abs(BI._norm3(lifted_x) - 1)
        @test abs(distance - nearest) <= eps(Float64(nearest))
    end
end

@testset "Backtracking ties recover a stationary foot" begin
    warp(q) = q + 0.95q * (1 - q) * (2q - 1)
    function sphere(u, v)
        at = (warp(u) / 8 - 1, warp(v) / 8 - 1, one(u))
        return at ./ BI._norm3(at)
    end
    anchor = sphere(0.0, 0.0)
    chart(u, v) = sphere(u, v) .- sphere(zero(u), zero(v))
    rule = BI.gl_tensor_rule(12)
    panel = CurvedPanel(anchor, chart, rule, rule)
    x = (-0.584860260469271, -0.5620234035185337, 0.5848641240889856) .- anchor
    u, v, _, capped, _ = BI._curved_closest_status(panel, x, BI._curved_nearest_node(panel, x))
    lifted = big.(u), big.(v)
    w = big.(x) .- chart(lifted...)
    yu, yv = BI._tangents_at(panel, lifted...)
    @test !capped
    @test 0 < u < 1 && 0 < v < 1
    @test max(abs(BI._dot3(w, yu)) / BI._norm3(yu), abs(BI._dot3(w, yv)) / BI._norm3(yv)) <= 1e-16
end

@testset "Mesh patch recovery checks the rounded foot and counts its fallback" begin
    rule = BI.gl_tensor_rule(8)
    anchor = (0.0, 0.0, 0.0)
    chart(u, v) = (u, v, (u^2 + v^2) / 8)
    function precision_limited(u, v)
        v isa BI._DD && throw(MethodError(precision_limited, (u, v)))
        return chart(u, v)
    end
    tangents(u, v) = ((one(u), zero(u), u / 4), (zero(v), one(v), v / 4))
    expected = (0.25, 0.75)
    normal = (-expected[1] / 4, -expected[2] / 4, 1.0)
    x = chart(expected...) .+ 2.0^-16 .* normal
    seed = expected .+ (2.0^-20, -2.0^-20)
    parameter(u, v) = (u, v)
    for (patch, routes) in ((chart, (1, 0)), (precision_limited, (0, 1)))
        maps = (BI._CurvedGradedLocalMap(patch, parameter, (0.0, 0.0), anchor, true),
                BI._CurvedPatchLocalMap(patch, parameter, anchor))
        for local_chart in maps
            panel = CurvedPanel(anchor, local_chart, rule, rule; dmap = tangents)
            counters() = (BI._CURVED_DD_PLACEMENTS[], BI._CURVED_DD_PLACEMENT_FALLBACKS[])
            before = counters()
            foot = BI._curved_placement_recover(panel, x, seed)
            @test foot === expected
            @test counters() .- before == routes
            @test foot === BI._curved_placement_recover_lifted(panel, x, seed, BigFloat)
            before = counters()
            @test BI._curved_placement_refine(panel, x, expected...) === expected
            @test counters() .- before == routes
        end
    end
end
