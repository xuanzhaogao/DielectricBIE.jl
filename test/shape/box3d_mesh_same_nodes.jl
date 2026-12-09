using DielectricBIE, Test, TOML
include("box3d_mesh_cases.jl")

@testset "mesh_same_nodes" begin
    ref = TOML.parsefile(joinpath(@__DIR__, "..", "fixtures", "box3d_flat_meshes.toml"))
    box_mesh_cases() do name, itf
        @testset "$name" begin
            @test itf isa DielectricBIE.DielectricInterface{DielectricBIE.TensorPanel{Float64}}
            @test all(p -> p isa DielectricBIE.TensorPanel && p.kind === :gl && DielectricBIE.is_gl_panel(p), itf.panels)
            @test box_mesh_digest(itf) == ref[name]
        end
    end
end
