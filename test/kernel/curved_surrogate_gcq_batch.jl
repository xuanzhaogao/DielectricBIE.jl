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
    δ = iszero(center) ? cbrt(abs(h)) : abs(h)/(3center^2)
    cuts = sort!(unique!([0.0,center,1.0,
        [clamp(center+s*2^k*δ,0.0,1.0) for k in 0:28 for s in (-1,1)]...]))
    z, w = gausslegendre(64)
    return sum(zip(cuts[1:end-1],cuts[2:end])) do (a,b)
        (b-a)/2*sum(w[i]*f((a+b)/2+(b-a)*z[i]/2) for i in eachindex(z))
    end
end

@testset "Surrogate-only GCQ edge and on-chart rows" begin
    z, wz = gausslegendre(6)
    x = vcat((1 .+ z)./4,(3 .+ z)./4)
    pw = -1/3
    ru = DB.TensorRule1D(x,zeros(12),[(0.0,0.5),(0.5,1.0)],z,wz,Matrix(Diagonal(x.^(-pw))),pw)
    rv = DB.gl_tensor_rule(8)
    chart_enabled = Ref(true)
    chart = function (u,v)
        chart_enabled[] || error("unexpected exact-chart call")
        (u,v,zero(u))
    end
    panel = DB.CurvedPanel((0.0,0.0,0.0),chart,ru,rv;kind=:edge)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gcq_near_cache(panel,g)
    chart_enabled[] = false
    c, n = (0.0,0.61), (0.0,0.0,1.0)
    h = 1e-8
    edge = DB._CurvedGLNearTarget(c,(0.0,0.0,h),n)
    own = DB._CurvedGLNearTarget((0.25,0.61),(0.0,0.0,0.0),n;normal_at_foot=true)
    rows = zeros(length(panel.points),2)
    density = repeat(x.^pw;inner=length(rv.x))
    for kernel in (:sl,:dt)
        passed = try
            DB._curved_gcq_near_rows!(rows,g,cache,[edge,own],Val(kernel))
            true
        catch err
            (err isa ErrorException || err isa ArgumentError) || rethrow()
            false
        end
        @test passed
        if passed
            ref = weighted_flat_reference(c,h,pw,kernel)
            @test dot(rows[:,1],density) ≈ ref rtol=1e-12
            @test kernel === :dt ? iszero(rows[:,2]) : all(isfinite,rows[:,2]) && dot(rows[:,2],density) > 0
        end
    end
end

include("curved_surrogate_gcq_fold.jl")

@testset "GCQ strips retain sub-ulp source intervals" begin
    z,wz = gausslegendre(6)
    rv = DB.gl_tensor_rule(8)
    c,n = (0.1,0.6),(0.0,0.0,1.0)
    h = 1e-4
    target = DB._CurvedGLNearTarget(c,(0.0,0.0,h),n)
    # Both endpoints of the tested interval round to the same offset
    # relative to the target's foot. Its weighted mass is still finite.
    for segments in ([(0.0,2.0^-60),(2.0^-60,0.5),(0.5,1.0)],
                     [(2.0^-60,2.0^-59),(0.25,0.5),(0.5,1.0)])
        x = reduce(vcat,[a .+ (b-a)/2 .* (1 .+ z) for (a,b) in segments])
        ru = DB.TensorRule1D(x,zeros(length(x)),segments,z,wz,Matrix(Diagonal(sqrt.(x))),-0.5)
        panel = DB.CurvedPanel((0.,0.,0.),(u,v)->(u,v,zero(u)),ru,rv;kind=:edge)
        g = DB._fit_curved_surrogate(panel)
        cache = DB._curved_gcq_near_cache(panel,g;max_depth=0)
        rows = zeros(length(panel.points),1)
        DB._curved_gcq_near_rows!(rows,g,cache,[target],Val(:sl))
        a,b = first(segments)
        r = hypot(c[1]-(a+b)/2,h)
        mass = 2(b-a)/(sqrt(b)+sqrt(a))
        ref = mass*(asinh(c[2]/r)+asinh((1-c[2])/r))/(4π)
        measured = sum(rows[(j-1)*length(rv.x)+k,1]/sqrt(x[j])
                       for j in eachindex(z), k in eachindex(rv.x))
        @test measured ≈ ref rtol=8e-13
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
