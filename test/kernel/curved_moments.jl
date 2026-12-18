using DielectricBIE
import DielectricBIE as BI
using FastGaussQuadrature: gausslegendre, gaussjacobi
using LinearAlgebra
using Test

isdefined(@__MODULE__, :lens_patches) || include(joinpath(@__DIR__, "..", "shape", "lens_patches.jl"))

function curved_moments_brute(r, a, b, g)
    t, w = gausslegendre(48)
    result = zeros(length(r.x))
    for (sa, sb) in r.segs
        s0, s1 = max(a, sa), min(b, sb)
        s0 < s1 || continue
        if s0 == 0 && r.pw != 0
            tj, wj = gaussjacobi(48, 0.0, r.pw)
            u = s1 .* (1 .+ tj) ./ 2
            weights = (s1 / 2)^(r.pw + 1) .* wj
            E = BI.tensor_rule_interp(r, u) ./ u .^ r.pw
        else
            u = s0 .+ (s1 - s0) .* (1 .+ t) ./ 2
            weights = (s1 - s0) / 2 .* w
            E = BI.tensor_rule_interp(r, u)
        end
        result .+= E' * (weights .* g.(u))
    end
    return result
end

@testset "curved density moments" begin
    lens = curved_gcq_mesh(CurvedGeometry(lens_patches(1.0, π / 3, π / 3, 4.0, 4.0, 1.0));
                           nlev = 0, n_quad = 8, tol = 1e-6)
    P = first(p for p in lens.interface.panels if p.kind == :edge)
    @test P.ru.pw != 0
    rules = ("p12 GL" => gl_tensor_rule(12), "p8 lens edge" => P.ru,
             "box edge" => gcq_tensor_rule(edge_gcq_rule(10.0, 1.0; tol = 1e-8)))
    Q = 18
    z, _ = gausslegendre(Q)
    @testset "$name" for (name, r) in rules
        # The last cluster is [0, 1]. The GL rule has only this cluster and an interior piece.
        intervals = [(0.0, sb) for (_, sb) in r.segs]
        sa, sb = last(r.segs)
        push!(intervals, (sa + (sb - sa) / 4, sb - (sb - sa) / 4))
        if length(r.segs) > 1
            s₁, s₂ = r.segs[1][2], r.segs[2][2]
            push!(intervals, (3 * s₁ / 4, s₁ + (s₂ - s₁) / 4), (0.0, s₁ / 3))
        end
        @testset "[$a, $b]" for (a, b) in intervals
            M = BI._curved_moments(r, a, b, Q)
            @test M isa Matrix{Float64}
            @test size(M) == (Q, length(r.x))
            uα = a .+ (b - a) .* (1 .+ z) ./ 2
            @testset "moments_constant" begin
                brute_int_f = curved_moments_brute(r, a, b, _ -> 1.0)
                @test norm(vec(sum(M; dims = 1)) .- brute_int_f) <= 1e-14 * sum(abs, brute_int_f)
            end
            @testset "moments_polynomial" begin
                g(u) = ((u - a) / (b - a) - 0.3)^(Q - 1)
                brute_int_gf = curved_moments_brute(r, a, b, g)
                @test norm(M' * g.(uα) .- brute_int_gf) <= 1e-13 * sum(abs, brute_int_gf)
            end
        end
    end
    r = first(rules).second
    @test BI._curved_moments(r, 0.0, 1.0, Q) !== BI._curved_moments(r, 0.0, 1.0, Q)
end
