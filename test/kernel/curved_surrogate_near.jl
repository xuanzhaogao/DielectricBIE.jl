using LinearAlgebra: norm

function _near_surrogate_flat_totals(c, h)
    sl = dt = 0.0
    for (i, a) in enumerate((-c[1], 1-c[1])), (j, b) in enumerate((-c[2], 1-c[2]))
        r = hypot(a, b, h)
        angle = iszero(h) ? 0.0 : atan(a*b, abs(h)*r)
        area = a*asinh(b/hypot(a,h)) + b*asinh(a/hypot(b,h)) - abs(h)*angle
        side = iseven(i+j) ? 1 : -1
        sl += side*area
        dt += side*angle*sign(h)
    end
    return sl/(4π), dt/(4π)
end

function _near_surrogate_allocations(row, g, work, target, kernel)
    DielectricBIE._curved_gl_near_row!(row, g, work, target, kernel)
    return @allocated DielectricBIE._curved_gl_near_row!(row, g, work, target, kernel)
end

@testset "Curved GL non-self near rows" begin
    DB = DielectricBIE
    p = 8
    rule = DB.gl_tensor_rule(p)
    P = CurvedPanel((100.0, -200.0, 300.0), (u,v) -> (u,v,zero(u)), rule, rule)
    g = DB._fit_curved_surrogate(P)
    work = DB._CurvedGLNearWorkspace(P)
    row = zeros(p^2)
    c = (0.42, 0.53)
    n = (0.0, 0.0, 1.0)
    for h in (0.1, -1e-4, 1e-8)
        target = DB._CurvedGLNearTarget(c, (0.,0.,h), n; normal_at_foot=true)
        for (kernel, ref) in zip((Val(:sl), Val(:dt)), _near_surrogate_flat_totals(c,h))
            @test _near_surrogate_allocations(row, g, work, target, kernel) == 0
            @test sum(row) ≈ ref rtol=2e-13
            if kernel isa Val{:dt}
                for d in 1:2
                    a, b = -c[d], 1-c[d]
                    lo, hi = -c[3-d], 1-c[3-d]
                    extra(z) = asinh(hi/hypot(z,h)) - asinh(lo/hypot(z,h))
                    moment = c[d]*ref + h*(extra(a) - extra(b))/(4π)
                    values = [d == 1 ? u : v for u in rule.x for v in rule.x]
                    @test sum(row .* values) ≈ moment rtol=2e-13
                end
            end
        end
    end

    # On-chart parameters specify the limiting weak singularity. The same
    # chart stored far from the origin cannot lose these parameters to snapping.
    on = DB._CurvedGLNearTarget(c, (0.,0.,0.), n; normal_at_foot=true)
    @test _near_surrogate_allocations(row, g, work, on, Val(:sl)) == 0
    @test sum(row) ≈ _near_surrogate_flat_totals(c,0.0)[1] rtol=2e-13
    DB._curved_gl_near_row!(row, g, work, on, Val(:dt))
    @test iszero(row)

    # The owner-local coordinates preserve small offsets through the rounding
    # of a shared large anchor. On a skew panel the constrained foot must also
    # minimize along the free coordinate after hitting an edge.
    owner = CurvedPanel(P.anchor, (u,v) -> (u,v,1e-8 + zero(u)), rule, rule)
    j = 18
    owned = DB._CurvedGLNearTarget(g, owner.points[j], n; owner=(owner, j))
    @test norm(owned.c .- owner.lpoints[j][1:2]) <= eps(Float64)
    @test owned.w[3] == 1e-8

    skew = CurvedPanel((0.0, 0.0, 0.0), (u,v) -> (u + v/2, v, zero(u)), rule, rule)
    gs = DB._fit_curved_surrogate(skew)
    x = (-0.21, 0.63, 0.04)
    s = DB._CurvedGLNearTarget(gs, x, n)
    @test s.c[1] == 0
    @test s.c[2] ≈ (x[1]/2 + x[2])/1.25 atol=4eps()
    @test norm(s.w .- (x .- skew.lmap(s.c...))) <= eps(Float64)

    # The sphere identity compares both kernels across every cardinal entry.
    sphere(u,v) = (u,v,one(u)) ./ sqrt(u*u + v*v + 1)
    panel = CurvedPanel((0.,0.,1.), (u,v) -> sphere(u,v) .- (0.,0.,1.), rule, rule)
    sphere_fit = DB._fit_curved_surrogate(panel)
    sphere_normal = sphere(c...)
    sl = zeros(p^2)
    for sign in (-1,1)
        t = DB._CurvedGLNearTarget(c,(0.,0.,0.),sign .* sphere_normal;normal_at_foot=true)
        @test _near_surrogate_allocations(row, sphere_fit, work, t, Val(:dt)) == 0
        DB._curved_gl_near_row!(sl,sphere_fit,work,t,Val(:sl))
        @test sum(abs,row .- (sign/2).*sl) <= 2e-13*sum(abs,sl)
    end

    @test_throws DimensionMismatch DB._curved_gl_near_row!(zeros(3), g, work, on, Val(:sl))
    @test_throws ArgumentError DB._CurvedGLNearTarget((-0.01, 0.5), (0.,0.,0.), n)
end

@testset "Collapsed-edge near row refusal" begin
    DB = DielectricBIE
    rule = DB.gl_tensor_rule(8)
    panel = CurvedPanel((0.,0.,0.), (u,v) -> (u,u*v,zero(u)), rule, rule)
    e = DB._CurvedCoeff(.5,.25,0.)
    f = DB._CurvedCoeff(0.,.25,0.)
    coefficients = reshape([e,e,f,f],2,2)
    g = DB._CurvedSurrogate(panel,sqrt(2.0),coefficients)
    work = DB._CurvedGLNearWorkspace(panel)
    row = zeros(length(panel.points))
    n = (0.,0.,1.)
    for h in (1e-2,1e-4,1e-8), kernel in (Val(:sl),Val(:dt))
        target = DB._CurvedGLNearTarget((0.,.5),h .* n,n)
        @test_throws ArgumentError DB._curved_gl_near_row!(row,g,work,target,kernel)
    end
    @test_throws ArgumentError DB._curved_gl_near_cache(panel,g)
end

@testset "Constrained feet on curved planar edges" begin
    DB = DielectricBIE
    rule = DB.gl_tensor_rule(8)
    λ = log(6.0)
    flare(u,v) = ((exp(oftype(u,λ)/2) - exp(oftype(u,λ)*(1/2-u)))/oftype(u,λ),
                  (v-1/2)*exp(-oftype(u,λ)*(1/2-u)), zero(u))
    square(u,v) = (u + 0.8*(u-0.5)^2, (v-0.5)*(1-0.8*(2u-1)), zero(u))
    cases = ((flare, (0.5311165981943033,-0.8101521550208215,0.0), (0.5,0.0)),
             (square, (0.4794010400418555,-0.9698502600104641,0.0), (0.0,0.0)))
    for (chart, x, foot) in cases
        local_map(u,v) = chart(u,v) .- chart(zero(u),zero(u))
        panel = CurvedPanel(chart(0.0,0.0), local_map, rule, rule)
        g = DB._fit_curved_surrogate(panel)
        cache = DB._curved_gl_near_cache(panel,g)
        t = DB._CurvedGLNearTarget(g,cache,x)
        _, shift = DB._curved_gl_near_projected_step(g,t.c,t.w)
        @test shift <= DB._curved_gl_near_foot_tolerance(g,norm(t.w))
        @test t.c[2] == foot[2]
        @test t.c[1] ≈ foot[1] atol=5e-9
        rows = zeros(64,1)
        @test_nowarn DB._curved_gl_near_rows!(rows,g,cache,[t],Val(:sl))
        @test all(isfinite,rows)
    end
end

@testset "Constrained foot beside a saddle panel" begin
    DB = DielectricBIE
    rule = DB.gl_tensor_rule(12)
    saddle(u,v) = (u,v,0.12sin(2π*u)*cos(1.5π*v))
    panel = CurvedPanel((0.0,0.0,0.0),saddle,rule,rule)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_near_cache(panel,g)
    x = (0.49999999999999994,1.0,0.3014602074729484)
    n = (0.0,0.0,1.0)
    t = DB._CurvedGLNearTarget(g,cache,x,n)
    _, shift = DB._curved_gl_near_projected_step(g,t.c,t.w)
    @test t.check_foot
    @test shift <= DB._curved_gl_near_foot_tolerance(g,norm(t.w))
    @test t.c[1] ≈ 0.5459047072 atol=5e-9
    @test t.c[2] ≈ 0.9538118090 atol=5e-9
    rows = zeros(144,1)
    for kernel in (Val(:sl),Val(:dt))
        @test_nowarn DB._curved_gl_near_rows!(rows,g,cache,[t],kernel)
        @test all(isfinite,rows)
    end
end

@testset "Curved GL p8 stable strips on a saddle panel" begin
    DB = DielectricBIE
    rule = DB.gl_tensor_rule(8)
    saddle(u,v) = (u,v,0.20sin(2π*u)*cos(1.5π*v))
    panel = CurvedPanel((0.0,0.0,0.0),saddle,rule,rule)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_near_cache(panel,g)
    x = (0.4122735411545683,0.5730648213669368,-0.05911202309515555)
    target = DB._CurvedGLNearTarget(g,cache,x,(0.3,-0.5,0.81))
    @test target.check_foot
    rows = zeros(64,1)
    reference = zeros(64)
    tiers = [:unset]
    refined = DB._CurvedGLNearWorkspace(panel;order=28)
    for kernel in (Val(:sl),Val(:dt))
        DB._curved_gl_near_rows!(rows,g,cache,[target],kernel;tiers)
        @test only(tiers) === :fallback
        DB._curved_gl_near_row!(reference,g,refined,target,kernel)
        @test sum(abs,vec(rows) .- reference) <= 1e-12sum(abs,reference)
    end
end
