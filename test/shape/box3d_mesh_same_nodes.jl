using DielectricBIE, LinearAlgebra, Test, TOML
include("box3d_mesh_cases.jl")

@testset "mesh_same_nodes" begin
    ref = TOML.parsefile(joinpath(@__DIR__, "..", "fixtures", "box3d_flat_meshes.toml"))
    @test length(ref) == 20
    box_mesh_cases() do name, itf
        @testset "$name" begin
            @test itf isa DielectricBIE.DielectricInterface{DielectricBIE.TensorPanel{Float64}}
            @test all(p -> p isa DielectricBIE.TensorPanel && p.kind === :gl && DielectricBIE.is_gl_panel(p), itf.panels)
            @test box_mesh_digest(itf) == ref[name]
            # Reconstruct the stored nodes and the surface Jacobian from the affine panel frame.
            @test all(itf.panels) do p
                points = [p.anchor .+ (p.o .+ (u * p.Lu) .* p.eu .+ (v * p.Lv) .* p.ev)
                          for u in p.ru.x for v in p.rv.x]
                jacobian = norm(cross(collect(p.eu), collect(p.ev))) * p.Lu * p.Lv
                weights = [wu * wv * jacobian for wu in p.ru.w for wv in p.rv.w]
                scale = maximum(abs, Iterators.flatten(p.corners))
                all(maximum(abs, y .- z) <= 8eps(scale) for (y, z) in zip(points, p.points)) &&
                    all(isapprox(w, w0; rtol = 8eps()) for (w, w0) in zip(weights, p.weights))
            end
        end
    end
end
