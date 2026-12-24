using DielectricBIE, LinearAlgebra, Test
include("box3d_mesh_cases.jl")

@testset "mesh_same_nodes" begin
    cases = 0
    box_mesh_cases() do name, itf
        cases += 1
        @testset "$name" begin
            @test itf isa DielectricBIE.DielectricInterface{DielectricBIE.TensorPanel{Float64}}
            @test all(p -> p isa DielectricBIE.TensorPanel && p.kind === :gl && DielectricBIE.is_gl_panel(p), itf.panels)
            # Repeat the original quadrature arithmetic on this host, in its original expression order.
            @test all(itf.panels) do p
                ns, ws = BI.gausslegendre(length(p.ru.x))
                a, b, c, d = p.corners
                cc = (a .+ b .+ c .+ d) ./ 4
                Lab = norm(b .- a)
                Lbc = norm(c .- b)
                points = [cc .+ (b .- a) .* (u / 2) .+ (d .- a) .* (v / 2) for u in ns for v in ns]
                weights = [wu * wv * Lab * Lbc / 4 for wu in ws for wv in ws]
                p.points == points && p.weights == weights
            end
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
    @test cases == 20
end
