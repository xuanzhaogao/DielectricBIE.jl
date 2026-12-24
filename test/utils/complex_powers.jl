using DielectricBIE
using Test

@testset "two-sector complex edge powers" begin
    contrasts = (-2+0.1im, -2+0.3im, -4+0.3im, -0.5+0.1im, -0.6+0.1im, -6+0.3im, 2+0.5im)
    @testset "closed form" begin
        for ε in contrasts
            λ = (ε - 1) / (ε + 1)
            q = 2 / π * asin(λ / 2)
            q = real(q) < 0 ? -q : q
            expected = ComplexF64[e for m in 0:4 for e in (2m - q, 2m + q, 2m + 1) if -1 < real(e) <= 5.9]
            p = edge_density_powers_complex(ε, 1.0; gmax = 6.9)
            @test p isa Vector{ComplexF64}
            @test length(p) == length(expected)
            @test maximum(abs, p .- expected) <= 1e-12
        end
    end
    @testset "real agreement" begin
        for (e, a) in ((2.0, π/2), (10.0, π/3), (10.0, 2π/3), (0.2, π/2), (-8.0, π/2),
                       (3.0, 4π/3), (2.0, 3π/2))
            p = edge_density_powers_complex(ComplexF64(e), 1.0; angle = a, gmax = 19.9)
            ref = edge_density_powers(e, 1.0; angle = a, gmax = 19.9)
            @test maximum(abs, imag(p)) <= 1e-10
            @test length(p) == length(ref)
            @test maximum(abs, real(p) .- ref) <= 1e-10
        end
    end
    @testset "endpoint inclusion" begin
        @test last(edge_density_powers_complex(2.0, 1.0; gmax = 20.0)) == 19
        # Both parities contain γ = 3, even if roundoff moves them just above the cutoff.
        p = edge_density_powers_complex(-1+0.5im, 1; angle = 4π/3, gmax = 3.0)
        @test count(==(2), p) == 1
        @test last(edge_density_powers_complex(-1+0.5im, 1; angle = 11π/10)) == 19
    end
    @testset "conjugation" begin
        for ε in (-2+0.1im, -0.5+0.1im), a in (π/2, π/3)
            p = edge_density_powers_complex(ε, 1.0; angle = a)
            pc = edge_density_powers_complex(conj(ε), 1.0; angle = a)
            @test length(pc) == length(p)
            @test maximum(minimum(abs, pc .- conj(z)) for z in p) <= 1e-12
        end
    end
    @testset "residual" begin
        for ε in contrasts, a in (π/2, 3π/2, π/3, 1.1)
            λ = (ε - 1) / (ε + 1)
            p = edge_density_powers_complex(ε, 1.0; angle = a)
            @test issorted(p; by = z -> (real(z), imag(z)))
            for γ in p .+ 1
                s, t = sin(π * γ), λ * sin((π - a) * γ)
                @test min(abs(s - t), abs(s + t)) <= 1e-12 * max(1, abs(s))
            end
        end
    end
    @testset "large imaginary roots" begin
        for a in (π/2, π/3)
            p = edge_density_powers_complex(-1+1e-7im, 1.0; angle = a)
            @test maximum(abs, imag(p)) > 10
        end
    end
    @testset "axis guard" begin
        @test_throws ArgumentError edge_density_powers_complex(-2.0+0im, 1.0)
        @test_throws ArgumentError edge_density_powers_complex(-2+1e-7im, 1.0)
        @test_throws ArgumentError edge_density_powers_complex(-1.5+0im, 1.0; angle = π/3)
        @test_throws ArgumentError edge_density_powers_complex(-1.5+1e-7im, 1.0; angle = π/3)
    end
    @testset "degenerate contrasts" begin
        for ε in (-3, -1/3, -1, 1, Inf, 0, NaN)
            @test_throws ArgumentError edge_density_powers_complex(ε, 1.0)
        end
        @test_throws ArgumentError edge_density_powers_complex(-1, 1; angle = π)
    end
end
