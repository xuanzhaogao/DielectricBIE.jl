using Test, LinearAlgebra, DielectricBIE
import DielectricBIE as DB
using FastGaussQuadrature: gausslegendre

function gcq_smooth_allocations(rows,g,cache,targets,kernel)
    DB._curved_gcq_near_rows!(rows,g,cache,targets,kernel)
    return @allocated DB._curved_gcq_near_rows!(rows,g,cache,targets,kernel)
end

function weighted_flat_reference(c, h, pw, kernel)
    f(s) = begin
        # With u = s^3, u^pw du is 3s ds when pw = -1/3.
        u = s^3
        q = (u-c[1])^2 + h^2
        a, b = c[2], 1-c[2]
        weight = 3s^(3pw+2)/(4π)
        if kernel === :sl
            return weight*(asinh(a/sqrt(q)) + asinh(b/sqrt(q)))
        end
        return weight*(h/q)*(a/sqrt(q+a^2) + b/sqrt(q+b^2))
    end
    center = cbrt(c[1])
    δ = abs(h)/(3center^2)
    cuts = sort!(unique!([0.0,center,1.0,
        [clamp(center+s*2^k*δ,0.0,1.0) for k in 0:12 for s in (-1,1)]...]))
    z, w = gausslegendre(64)
    return sum(zip(cuts[1:end-1],cuts[2:end])) do (a,b)
        (b-a)/2*sum(w[i]*f((a+b)/2+(b-a)*z[i]/2) for i in eachindex(z))
    end
end

@testset "Cached GCQ rows on a weighted flat panel" begin
    z, wz = gausslegendre(6)
    fine = vcat((1 .+ z)./4,(3 .+ z)./4)
    pw = -1/3
    P = DB.TensorRule1D(fine,zeros(12),[(0.0,0.5),(0.5,1.0)],z,wz,Matrix(Diagonal(fine.^(-pw))),pw)
    V = DB.gl_tensor_rule(8)
    panel = DB.CurvedPanel((0.0,0.0,0.0),(u,v)->(u,v,0.0),P,V; kind=:edge)
    g = DB._fit_curved_surrogate(panel)
    @test isdefined(DB,:_curved_gcq_near_cache)
    if isdefined(DB,:_curved_gcq_near_cache)
        cache = DB._curved_gcq_near_cache(panel,g)
        c, n = (0.37,0.61), (0.0,0.0,1.0)
        hs = (1.9, -0.16, 1e-3)
        targets = [DB._CurvedGLNearTarget(c,(0.0,0.0,h),n;normal_at_foot=true) for h in hs]
        rows = fill(NaN,length(panel.points),length(hs))
        tiers = Vector{Symbol}(undef,length(hs))
        density = repeat(P.x.^pw;inner=length(V.x))
        for kernel in (:sl,:dt)
            DB._curved_gcq_near_rows!(rows,g,cache,targets,Val(kernel); tiers)
            @test tiers == [:smooth,:boxes,:mixed]
            for j in eachindex(hs)
                ref = weighted_flat_reference(c,hs[j],pw,kernel)
                @test dot(rows[:,j],density) ≈ ref rtol=8e-13
            end
            placed = DB._CurvedGLNearTarget(g,cache,(c...,first(hs)),n)
            @test placed.c == (0.0,0.0)
            smooth = zeros(size(rows,1),1)
            @test gcq_smooth_allocations(smooth,g,cache,[placed],Val(kernel)) == 0
            @test sum(abs,smooth[:,1].-rows[:,1]) <= 3e-14sum(abs,rows[:,1])
        end
        @test_throws DimensionMismatch DB._curved_gcq_near_rows!(view(rows,1:5,:),g,cache,targets,Val(:sl))
    end
end
