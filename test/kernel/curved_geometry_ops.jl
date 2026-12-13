# The pure-Julia curved-geometry helpers of GCQ panels (src/kernel/curved_geometry_ops.jl): differences of panel points
# from the tangents, the closest point. No SCTL.
using DielectricBIE
import DielectricBIE as BI
using LinearAlgebra
using Test

include(joinpath(@__DIR__, "..", "shape", "lens_patches.jl"))

@testset "curved geometry ops" begin
    g = CurvedGeometry(lens_patches(1.0, π / 3, π / 3, 4.0, 4.0, 1.0))
    m = curved_gcq_mesh(g; nlev = 0, n_quad = 8, tol = 1e-6)
    P = first(p for p in m.interface.panels if p.kind == :edge)

    # y(b) - y(a) by Gauss along the parameter segment of the tangents
    d = BI._curved_diff(P, (0.2, 0.3), (0.7, 0.9))
    @test d isa NTuple{3, Float64}
    @test maximum(abs.(d .- (BI.curved_lpoint(P, 0.7, 0.9) .- BI.curved_lpoint(P, 0.2, 0.3)))) <= 1e-14

    # the closest point to x = y(0.4, 0.6) + 1e-3 n
    _, _, n, _ = BI.curved_frame(P, 0.4, 0.6)
    x = BI.curved_lpoint(P, 0.4, 0.6) .+ 1e-3 .* n
    u, v, dist = BI._curved_closest(P, x)
    @test isapprox(u, 0.4; atol = 1e-10) && isapprox(v, 0.6; atol = 1e-10)
    @test isapprox(dist, 1e-3; rtol = 1e-8)
end

@testset "Closest point on a skewed chart boundary" begin
    r = BI.gl_tensor_rule(4)
    chart(u, v) = (u + v / 2, v, zero(u))
    panel = CurvedPanel((0.0, 0.0, 0.0), chart, r, r)
    x = (1.5, 0.4, 0.1)
    # The projection lies on u = 1. The tangential coordinate is obtained
    # by projecting onto that edge, with direction (1/2, 1, 0).
    foot = (1.0, 0.52)
    u, v, distance, w = BI._curved_target(panel, x)
    @test u == foot[1]
    @test v ≈ foot[2] atol = 4eps(Float64)
    @test distance ≈ norm(x .- chart(foot...))
    @test norm(w .- (x .- chart(foot...))) <= 8eps(Float64)
end

@noinline function curved_tangent_checksum(P, u, v)
    yu, yv = BI._tangents(P, u, v)
    return yu[3] + yv[3]
end

function curved_tangent_bytes(P)
    curved_tangent_checksum(P, 0.3, 0.4)
    return @allocated curved_tangent_checksum(P, 0.3, 0.4)
end

@testset "Inferred curved tangents without a supplied differential" begin
    r = BI.gl_tensor_rule(4)
    p = CurvedPanel((0.0, 0.0, 0.0), (u, v) -> (u, v, u^2 + v^2), r, r)
    @test BI._tangents(p, 0.3, 0.4) == ((1.0, 0.0, 0.6), (0.0, 1.0, 0.8))
    @test curved_tangent_bytes(p) == 0
end
