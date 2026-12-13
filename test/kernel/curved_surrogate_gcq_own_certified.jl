using Test, LinearAlgebra
using FastGaussQuadrature: gausslegendre
import DielectricBIE as DB

@testset "GCQ own-strip budget and fallback" begin
    z,w = gausslegendre(6)
    u = vcat((1 .+ z)./4,(3 .+ z)./4)
    power = -1/3
    ru = DB.TensorRule1D(u,zeros(length(u)),[(0.0,0.5),(0.5,1.0)],z,w,
                         Matrix(Diagonal(u.^(-power))),power)
    rv = DB.gl_tensor_rule(12)
    panel = DB.CurvedPanel((0.0,0.0,0.0),(s,t)->(s,t,0.1s^2+0.12s*t+0.14t^2),ru,rv;kind=:edge)
    g = DB._fit_curved_surrogate(panel)
    c = (0.25,0.61)
    _,_,normal,_ = DB.curved_frame(panel,c...)
    target = DB._CurvedGLNearTarget(c,(0.0,0.0,0.0),normal;normal_at_foot=true)
    cache = DB._curved_gcq_near_cache(panel,g)
    push!(cache.tail,(0.0,1.0,0.0,1.0))
    @test isdefined(DB,:_curved_gcq_own_local!)
    if isdefined(DB,:_curved_gcq_own_local!)
        for kernel in (Val(:sl),Val(:dt))
            expected = zeros(length(panel.points))
            DB._curved_gcq_batch_local!(expected,cache,target,kernel,true,0.25)
            fallback = zeros(length(panel.points))
            @test !DB._curved_gcq_own_local!(fallback,cache,target,kernel;max_depth=0)
            @test fallback == expected
            checked = zeros(length(panel.points))
            @test DB._curved_gcq_own_local!(checked,cache,target,kernel)
            @test sum(abs,checked-expected) <= 1e-12sum(abs,checked)
        end
    end
end
