using DielectricBIE
import DielectricBIE as DB
using LinearAlgebra, Test

isdefined(@__MODULE__, :ComplexPolyhedra) || include("complex_polyhedra.jl")
isdefined(@__MODULE__, :_complex_dipoles) || include("complex_dipoles.jl")

@testset "complex dielectric solves" begin
    ε = -2 + 0.3im
    @testset "small cube complex" begin
        α = _complex_dipoles(ComplexPolyhedra.unit_cube, ε, 1:3)
        @test imag(α[3, 3]) > 0
        @test maximum(abs, diag(α) .- α[3, 3]) <= 1e-8 * abs(α[3, 3])
        @test maximum(abs, α - Diagonal(diag(α))) < 1e-10 * abs(α[3, 3])
        αc = _complex_dipoles(ComplexPolyhedra.unit_cube, conj(ε), 3:3)
        @test αc[3, 3] ≈ conj(α[3, 3]) rtol = 1e-12
    end
    @testset "reciprocity" begin
        asym = map(1:3) do nlev
            α = _complex_dipoles(ComplexPolyhedra.tetrahedron, ε, 1:3; nlev)
            norm(α - transpose(α)) / norm(α)
        end
        @info "tetrahedron reciprocity" asym
        @test asym[3] <= asym[1] / 4
        @test asym[3] <= 1e-5
    end
end
