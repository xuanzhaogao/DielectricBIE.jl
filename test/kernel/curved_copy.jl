using DielectricBIE
import DielectricBIE as BI
using LinearAlgebra
using Random
using Test

isdefined(@__MODULE__, :lens_patches) || include(joinpath(@__DIR__, "..", "shape", "lens_patches.jl"))

function copy_test_meshes()
    lens = curved_gcq_mesh(CurvedGeometry(lens_patches(1.0, π / 3, π / 3, 4.0, 4.0, 1.0));
                           nlev = 0, n_quad = 8, tol = 1e-6)
    sphere = curved_gcq_mesh(CurvedGeometry(lens_patches(1.0, π / 2, π / 2, 2.0, 8.0, 1.0));
                             nlev = 3, n_quad = 8, tol = 1e-12)
    return lens, sphere
end

# Evaluate both points separately with the Float64 coefficients and parameters promoted before any arithmetic.
function copy_big_point(c, u, v)
    n, m, _ = size(c.A)
    θu, θv = acos(2big(u) - 1), acos(2big(v) - 1)
    tu = [cos(k * θu) for k in 0:n-1]
    tv = [cos(k * θv) for k in 0:m-1]
    return ntuple(3) do k
        affine = BigFloat(c.origin[k]) + big(u) * c.du[k] + big(v) * c.dv[k]
        affine + sum(BigFloat(c.A[i, j, k]) * tu[i] * tv[j] for i in 1:n, j in 1:m)
    end
end

function copy_grid_diff_point(c, u0, v0, u, v)
    D = Array{Float64, 3}(undef, 3, 1, 1)
    BI._copy_grid_diff!(D, c, u0, v0, (u,), (v,))
    return Tuple(D[:, 1, 1])
end

@testset "curved chart copy" begin
    lens, sphere = copy_test_meshes()
    @testset "copy_degree" begin
        control = curved_gcq_mesh(CurvedGeometry(lens_patches(1.0, π / 2, π / 2, 4.0, 4.0, 1.0));
                                  nlev = 0, n_quad = 4, tol = 1e-10, m = 1)
        for panel in control.interface.panels
            @test BI._chart_copy(panel).err <= 1e-14
        end
        t53 = curved_gcq_mesh(CurvedGeometry(lens_patches(1.0, π / 3, π / 3, 4.0, 4.0, 1.0));
                              nlev = 4, n_quad = 12, tol = 1e-12)
        for (i, panel) in enumerate(t53.interface.panels)
            c = BI._chart_copy(panel)
            @test c.err <= 1e-14 && size(c.A, 1) <= 29
            if i in (80, 200)
                err = maximum(Iterators.product(panel.ru.x, panel.rv.x)) do (u, v)
                    normal = BI._cross3(BI._copy_tangents(c, u, v)...)
                    normal = ((panel.flip ? -1 : 1) / norm(normal)) .* normal
                    norm(normal .- BI.curved_frame(panel, u, v)[3])
                end
                @test err <= 1e-13
            end
        end
    end
    @testset "copy_matches_chart" begin
        points = rand(MersenneTwister(1234), 2, 50)
        for mesh in (lens, sphere), P in mesh.interface.panels
            c = BI._chart_copy(P)
            D = BI._curved_diam(P, 0.0, 1.0, 0.0, 1.0)
            @test c.err <= 1e-13
            point_err = tangent_u_err = tangent_v_err = 0.0
            for (u, v) in eachcol(points)
                point_err = max(point_err, norm(BI._copy_point(c, u, v) .- BI.curved_lpoint(P, u, v)))
                yu, yv, _, _ = BI.curved_frame(P, u, v)
                yu_copy, yv_copy = BI._copy_tangents(c, u, v)
                tangent_u_err = max(tangent_u_err, norm(yu_copy .- yu) / norm(yu))
                tangent_v_err = max(tangent_v_err, norm(yv_copy .- yv) / norm(yv))
            end
            @test point_err <= 1e-13 * D
            @test tangent_u_err <= 1e-12
            @test tangent_v_err <= 1e-12
        end
    end

    P = argmin(p -> p.ru.x[1], (p for p in sphere.interface.panels if p.kind == :edge))
    c = BI._chart_copy(P)
    u0, v0 = P.ru.x[1], P.rv.x[2]
    @testset "copy_diff_relative" begin
        yu, yv = BI._copy_tangents(c, u0, v0)
        n0 = normalize(cross(collect(yu), collect(yv)))
        @test copy_grid_diff_point(c, u0, v0, u0, v0) === (0.0, 0.0, 0.0)
        setprecision(BigFloat, 256) do
            p0 = copy_big_point(c, u0, v0)
            # The second v node admits a step of 0.3 in the (1, -0.25) direction.
            for Δ in (10.0 .^ (-12:3:-3)..., 0.3), (du, dv) in ((1, 0), (0, 1), (1, 1), (1, -0.25))
                u, v = u0 + Δ * du, v0 + Δ * dv
                ref = copy_big_point(c, u, v) .- p0
                d = copy_grid_diff_point(c, u0, v0, u, v)
                @test norm(d .- ref) <= 1e-14 * norm(ref)
                @test abs(dot(n0, d) - dot(n0, ref)) <= 1e-14 * norm(ref)
            end
            u = nextfloat(u0)
            ref = copy_big_point(c, u, v0) .- p0
            @test norm(copy_grid_diff_point(c, u0, v0, u, v0) .- ref) <= 1e-14 * norm(ref)
        end
    end

    @testset "copy_grid_diff" begin
        us = [u0; nextfloat(u0); range(0.0, 1.0; length = 16)]
        vs = [v0; nextfloat(v0); range(0.0, 1.0; length = 16)]
        D = Array{Float64, 3}(undef, 3, length(us), length(vs))
        BI._copy_grid_diff!(D, c, u0, v0, us, vs)
        setprecision(BigFloat, 256) do
            p0 = copy_big_point(c, u0, v0)
            for (j, v) in enumerate(vs), (i, u) in enumerate(us)
                ref = copy_big_point(c, u, v) .- p0
                @test norm(Tuple(D[:, i, j]) .- ref) <= 1e-14 * norm(ref)
            end
        end
    end

    @testset "copy_grid" begin
        for panel in (P, first(p for p in lens.interface.panels if p.kind == :gl))
            c = BI._chart_copy(panel)
            D = BI._curved_diam(panel, 0.0, 1.0, 0.0, 1.0)
            us = collect(range(0.0, 1.0; length = 24))
            vs = collect(range(0.01, 0.93; length = 19))
            Y = Array{Float64, 3}(undef, 3, length(us), length(vs))
            Yu, Yv = similar(Y), similar(Y)
            grid = BI._CopyGridWS(c, length(us), length(vs))
            BI._copy_grid!(Y, Yu, Yv, c, us, vs, grid)
            for (j, v) in enumerate(vs), (i, u) in enumerate(us)
                yu, yv = BI._copy_tangents(c, u, v)
                @test norm(Tuple(Y[:, i, j]) .- BI._copy_point(c, u, v)) <= 8eps() * D
                @test norm(Tuple(Yu[:, i, j]) .- yu) <= 8eps() * D
                @test norm(Tuple(Yv[:, i, j]) .- yv) <= 8eps() * D
            end
            @test (@allocated BI._copy_grid!(Y, Yu, Yv, c, us, vs, grid)) == 0
        end
    end
end
