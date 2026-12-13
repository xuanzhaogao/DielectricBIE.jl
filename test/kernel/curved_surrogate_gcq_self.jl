using Test, LinearAlgebra
using FastGaussQuadrature: gausslegendre
import DielectricBIE as DB

function gcq_cylinder_self_reference(c, order)
    θ = π/2
    z,w = gausslegendre(order)
    sc = cbrt(c[1])
    a,b = c[2],1-c[2]
    sl = dt = 0.0
    for bound in (0.0,1.0), k in 0:7, j in eachindex(z)
        # u=s^3 removes the weight u^(-1/3). A sixth-power step in s
        # regularizes the logarithmic singularity of the v integral at s=sc.
        t = (k+(1+z[j])/2)/8
        ds = (bound-sc)*t^6
        s = sc+ds
        u = s^3
        du = ds*(s^2+s*sc+sc^2)
        chord = 2abs(sin(θ*du/2))
        weight = 9θ/(32π)*abs(bound-sc)*w[j]*t^5*s*(1+u+u^2)
        sl += weight*(asinh(a/chord)+asinh(b/chord))
        dt -= weight/2*(a/hypot(a,chord)+b/hypot(b,chord))
    end
    return sl,dt
end

@testset "GCQ self resolves unsheared short-wide curved strips" begin
    geometry = CurvedGeometry(lens_patches(1.0,π/3,π/3,4.0,4.0,1.0))
    mesh = curved_gcq_mesh(geometry;nlev=1,n_quad=12,tol=1e-6)
    template = first(P for P in mesh.interface.panels if !DB.is_gl_panel(P))
    function chart(u,v)
        angle = (2π/3)*v
        return (0.2u,sin(angle),2sin(angle/2)^2)
    end
    panel = CurvedPanel((0.0,0.0,0.0),chart,template.ru,template.rv;kind=:edge)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gcq_near_cache(panel,g)
    refined = DB._curved_gcq_near_cache(panel,g;self_order=32,radial_order=40)
    @test length(cache.self_work.nodes) >= 24
    ids = ((6,1),(11,12),(15,1))
    targets = [DB._CurvedGLNearTarget((panel.ru.x[i],panel.rv.x[j]),(0.0,0.0,0.0),
        panel.normals[12(i-1)+j];normal_at_foot=true) for (i,j) in ids]
    rows = zeros(length(panel.points),length(targets))
    reference = similar(rows)
    for kernel in (Val(:sl),Val(:dt))
        DB._curved_gcq_near_rows!(rows,g,cache,targets,kernel)
        DB._curved_gcq_near_rows!(reference,g,refined,targets,kernel)
        for (row,ref) in zip(eachcol(rows),eachcol(reference))
            @test sum(abs,row.-ref) <= 1e-12sum(abs,ref)
        end
    end
end

@testset "Weighted GCQ self rows on a sheared quarter cylinder" begin
    geom = CurvedGeometry(lens_patches(1.0,π/3,π/3,4.0,4.0,1.0))
    mesh = curved_gcq_mesh(geom;nlev=1,n_quad=12,tol=1e-6)
    template = first(P for P in mesh.interface.panels if !DB.is_gl_panel(P))
    θ,shear = π/2,0.4
    function chart(u,v)
        a = θ*(u-0.5)+shear*v
        return (cos(a)-cos(θ/2),sin(a)+sin(θ/2),v)
    end
    P = CurvedPanel((0.0,0.0,0.0),chart,template.ru,template.rv;kind=:edge)
    g = DB._fit_curved_surrogate(P)
    cache = DB._curved_gcq_near_cache(P,g)
    refined = DB._curved_gcq_near_cache(P,g;self_order=28,radial_order=32)
    targets = [DB._CurvedGLNearTarget((u,v),(0.0,0.0,0.0),P.normals[(i-1)*length(P.rv.x)+j];
                 normal_at_foot=true)
               for (i,u) in enumerate(P.ru.x) for (j,v) in enumerate(P.rv.x)]
    rows = zeros(length(targets),length(targets))
    reference = similar(rows)
    for kernel in (Val(:sl),Val(:dt))
        DB._curved_gcq_near_rows!(rows,g,cache,targets,kernel)
        DB._curved_gcq_near_rows!(reference,g,refined,targets,kernel)
        errors = [sum(abs,rows[:,j].-reference[:,j])/sum(abs,reference[:,j])
                  for j in eachindex(targets)]
        @test maximum(errors) <= 1e-12
    end
end

@testset "Weighted GCQ self rows on a quarter cylinder" begin
    z,w = gausslegendre(8)
    segments = [(0.,0.0625),(0.0625,0.25),(0.25,0.5),(0.5,1.)]
    u = reduce(vcat,[a .+ (b-a)/2 .* (1 .+ z) for (a,b) in segments])
    ru = DB.TensorRule1D(u,zeros(length(u)),segments,z,w,Matrix(Diagonal(cbrt.(u))),-1/3)
    rv = DB.gl_tensor_rule(12)
    θ = π/2
    chart(u,v) = (sin(θ*u),v,2sin(θ*u/2)^2)
    tangents(u,v) = ((θ*cos(θ*u),0.0,θ*sin(θ*u)),(0.0,1.0,0.0))
    P = DB.CurvedPanel((0.0,0.0,0.0),chart,ru,rv;kind=:edge,dmap=tangents)
    g = DB._fit_curved_surrogate(P)
    cache = DB._curved_gcq_near_cache(P,g)
    ids = ((1,1),(7,8),(17,6),(32,12))
    targets = map(collect(ids)) do (i,j)
        c = (ru.x[i],rv.x[j])
        n = P.normals[(i-1)*length(rv.x)+j]
        DB._CurvedGLNearTarget(c,(0.0,0.0,0.0),n;normal_at_foot=true)
    end
    rows = zeros(length(P.points),length(targets))
    density = repeat((1 .+ u .+ u.^2)./cbrt.(u);inner=length(rv.x))
    refs = map(t -> gcq_cylinder_self_reference(t.c,80),targets)
    for (i,t) in enumerate(targets)
        coarse = gcq_cylinder_self_reference(t.c,48)
        @test all(isapprox.(coarse,refs[i];rtol=2e-13))
    end
    tiers = fill(:unset,length(targets))
    split = similar(rows)
    split_cache = DB._curved_gcq_near_cache(P,g)
    for (j,kernel) in enumerate((Val(:sl),Val(:dt)))
        DB._curved_gcq_near_rows!(rows,g,cache,targets,kernel;tiers)
        @test all(==(:self),tiers)
        for ids in (1:2,3:4)
            DB._curved_gcq_near_rows!(view(split,:,ids),g,split_cache,view(targets,ids),kernel)
        end
        @test reinterpret(UInt64,rows) == reinterpret(UInt64,split)
        for i in eachindex(targets)
            @test dot(view(rows,:,i),density) ≈ refs[i][j] rtol=1e-12
        end
    end
end

@testset "GCQ self strips resolve high-order graded stretching" begin
    geometry = CurvedGeometry(lens_patches(1.0,π/3,π/3,4.0,4.0,1.0))
    mesh = curved_gcq_mesh(geometry;nlev=1,n_quad=12,tol=1e-6)
    template = first(P for P in mesh.interface.panels if !DB.is_gl_panel(P))
    function chart(u,v)
        x = 2u-1
        t2 = 2x^2-1
        t4 = 2t2^2-1
        t8 = 2t4^2-1
        a = π*v/2
        return (sin(a),0.092*(u+(0.075/64)*(t8-1)),2sin(a/2)^2)
    end
    panel = CurvedPanel((0.0,0.0,0.0),chart,template.ru,template.rv;kind=:edge)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gcq_near_cache(panel,g)
    refined = DB._curved_gcq_near_cache(panel,g;self_order=32,radial_order=32)
    p = length(panel.rv.x)
    ids = (1,25,96,157,192)
    targets = map(collect(ids)) do k
        c = (panel.ru.x[cld(k,p)],panel.rv.x[mod1(k,p)])
        DB._CurvedGLNearTarget(c,(0.0,0.0,0.0),panel.normals[k];normal_at_foot=true)
    end
    rows = zeros(length(panel.points),length(targets))
    reference = similar(rows)
    for kernel in (Val(:sl),Val(:dt))
        DB._curved_gcq_near_rows!(rows,g,cache,targets,kernel)
        DB._curved_gcq_near_rows!(reference,g,refined,targets,kernel)
        for (actual,exact) in zip(eachcol(rows),eachcol(reference))
            @test sum(abs,actual.-exact) <= 1e-12sum(abs,exact)
        end
    end
end
