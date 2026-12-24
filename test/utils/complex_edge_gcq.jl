using DielectricBIE
using Random
using Test

@testset "complex edge GCQ rule" begin
    # Independent check on the original, unrounded exponents. Factor out
    # the length scaling from both the integral and its error envelope.
    members(p) = [α + n for α in [p; 0.0] for n in 0:20]
    function member_error(r, p, L)
        return maximum(members(p)) do e
            Q = sum(L .* r.w .* (L .* r.x) .^ e)
            abs(Q - L^(1 + e) / (1 + e)) / (L^(1 + real(e)) * max(1, 1 / (1 + real(e))))
        end
    end

    function check_stability(d)
        @test d.lebesgue_interp <= 50
        @test d.lebesgue_extrap <= 1000
        @test d.weight_condition <= 1.1
    end

    @testset "production baseline" begin
        @testset "ε = $ε" for ε in (2.0, -8.0)
            p = edge_density_powers(ε, 1.0)
            r = edge_gcq_rule(p; tol = 1e-12, grid_tol = 1e-12)
            check_stability(complex_gcq_diagnostics(r, p))
        end
    end

    @testset "real reduction" begin
        p = edge_density_powers(2.0, 1.0)
        r1 = edge_gcq_rule(p; tol = 1e-12, grid_tol = 1e-12)
        r2 = complex_edge_gcq_rule(ComplexF64.(p); tol = 1e-12, floor = 0.0)
        @test length(r2.x) == length(r1.x)
        @test member_error(r1, p, 1.0) <= 1e-11
        @test member_error(r2, p, 1.0) <= 1e-11
        @show maximum(abs.(r2.x ./ r1.x .- 1))
        @test_throws ArgumentError DielectricBIE.gcq_global_interp(r2)
    end

    @testset "positive leading power at angle $a" for (a, ε) in ((π/3, -1+1e-4im), (acos(1/3), -1+0.01im))
        p = edge_density_powers_complex(ε, 1.0; angle = a)
        @test real(first(p)) > 0
        @test complex_edge_gcq_rule(p; tol = 1e-12, integers = false).pw == minimum(real, p)
        r = complex_edge_gcq_rule(p; tol = 1e-12)
        @test r.pw == 0
        @test complex_gcq_diagnostics(r, p).member_error <= 1e-11
    end

    @testset "ε = $ε" for ε in (-2+0.3im, -4+0.3im, -0.5+0.1im, -2+0.1im, -6+0.3im)
        p = edge_density_powers_complex(ε, 1.0)
        r = complex_edge_gcq_rule(p; tol = 1e-12)
        d = complex_gcq_diagnostics(r, p)
        @testset "members exact" begin
            @test r isa EdgeGCQRule
            @test r.pw == minimum(real, p)
            @test d.member_error <= 1e-11
            @test member_error(r, p, 2.0^-10) <= 1e-11
        end
        @testset "cardinal consistency" begin
            @test d.cardinal_identity <= 1e-12
            @test d.cardinal_weight <= 1e-11
            check_stability(d)
        end
        if ε == -2+0.3im
            @testset "negative leading power preserves nodes and weights" begin
                # With a negative leading power the explicit constant reproduces
                # the pre-fix rule without freezing BLAS-dependent SVD roundoff.
                ref = complex_edge_gcq_rule([p; 0.0]; tol = 1e-12, integers = false)
                @test reinterpret(UInt64, r.x) == reinterpret(UInt64, ref.x)
                @test reinterpret(UInt64, r.w) == reinterpret(UInt64, ref.w)
            end
            @testset "interpolation" begin
                exps = sort(unique(e -> round(e; digits = 12), members(p)); by = real)[1:20]
                c = randn(MersenneTwister(122), ComplexF64, 20)
                σ(s) = sum(c .* s .^ exps)
                t = exp.(range(log(minimum(r.x)), 0.0; length = 400))
                E = DielectricBIE.tensor_rule_interp(gcq_tensor_rule(r), t)
                exact = σ.(t)
                err = maximum(abs, E * σ.(r.x) .- exact) / maximum(abs, exact)
                @show err
                @test err <= 1e-9
            end
        end
        if ε == -2+0.1im
            @testset "floor" begin
                @test minimum(r.x) >= 1e-9
            end
        end
    end

    @testset "terminal cardinal consistency, ε = $ε" for (ε, a) in ((-3.1+0im, π/2), (-1+0.3im, π/4))
        p = edge_density_powers_complex(ε, 1.0; angle = a)
        r = complex_edge_gcq_rule(p; tol = 1e-12)
        d = complex_gcq_diagnostics(r, p)
        @test d.cardinal_weight < 1e-13
        # A constant kernel integrated by the full near cluster must give
        # the same regularized weights as the far rule.
        G = last(DielectricBIE._tensor_near_tables(gcq_tensor_rule(r)).clu)
        scale = r.x .^ r.pw
        err = maximum(abs, scale .* (vec(sum(G; dims = 2)) - r.w))
        @test err / sum(abs, scale .* r.w) < 1e-13
    end

    @testset "loss guard" begin
        p = edge_density_powers_complex(-2+0.05im, 1.0)
        err = @test_throws ArgumentError complex_edge_gcq_rule(p; tol = 1e-12)
        @test occursin("loss", sprint(showerror, err.value))
    end

    @testset "inaccurate selection above floor" begin
        p = edge_density_powers_complex(-2+0.1im, 1.0)
        for floor in (1e-3, 1e-2)
            err = @test_throws ArgumentError complex_edge_gcq_rule(p; tol = 1e-12, floor)
            @test occursin("floor", sprint(showerror, err.value))
        end
    end

    @testset "diagnostics for a truncated family" begin
        p = edge_density_powers_complex(-6+0.3im, 1.0)
        r = complex_edge_gcq_rule(p; tol = 1e-12, qmax = 2)
        @test complex_gcq_diagnostics(r, p).member_error > 1e-4
        @test complex_gcq_diagnostics(r, p; qmax = 2).member_error <= 1e-11
    end
end
