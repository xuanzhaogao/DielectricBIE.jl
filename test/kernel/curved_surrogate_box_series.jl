@testset "Restricted GL box geometry and measure" begin
    DB = DielectricBIE
    @test isdefined(DB, :_curved_gl_box_series)
    if isdefined(DB, :_curved_gl_box_series)
        rule = DB.gl_tensor_rule(12)
        chart(u,v) = (u+0.2u*v,v,0.16sin(2u+v)+0.1v^2)
        panel = DB.CurvedPanel((0.0,0.0,0.0),chart,rule,rule)
        g = DB._fit_curved_surrogate(panel)
        @test g !== nothing
        box = (0.375,0.40625,0.625,0.65625)
        work = DB._CurvedGLBoxWorkspace(g)
        first_bounds = (0.0,0.25,0.0,0.25)
        second_bounds = (0.25,0.5,0.25,0.5)
        first_coeffs = DB._curved_gl_box_coefficients(work,g,first_bounds)
        @test DB._curved_gl_box_coefficients(work,g,first_bounds) === first_coeffs
        second_coeffs = DB._curved_gl_box_coefficients(work,g,second_bounds)
        @test second_coeffs !== first_coeffs
        @test DB._curved_gl_box_coefficients(work,g,first_bounds) == first_coeffs
        series = DB._curved_gl_box_series(work,g,box)
        @test DB._curved_gl_box_measure_resolved(series,12,12,16)
        for (u,v) in ((0.0,0.0),(0.21,0.83),(0.61,0.47),(1.0,1.0))
            x,y = (2u-1,2v-1)
            c = (box[1]+u*(box[2]-box[1]),box[3]+v*(box[4]-box[3]))
            y0 = DB._curved_surrogate_value(g,c)
            yu,yv = DB._curved_surrogate_tangents(g,c)
            @test norm(DB._surrogate_cheb_value(series.coeffs,x,y) .- y0) <= 2e-15g.diameter
            @test norm(DB._surrogate_cheb_value(series.cu,x,y) .- yu) <= 3e-14g.diameter
            @test norm(DB._surrogate_cheb_value(series.cv,x,y) .- yv) <= 3e-14g.diameter
        end
        root = DB._curved_gl_box_series(work,g,(0.0,1.0,0.0,1.0))
        @test !DB._curved_gl_box_measure_resolved(root,12,12,7)
    end
end

@testset "Restricted GL box preserves its midpoint position" begin
    DB = DielectricBIE
    r = DB.gl_tensor_rule(12)
    panel = DB.CurvedPanel((0.0,0.0,0.0),(u,v) -> (u,v,zero(u)),r,r)
    coefficients = zeros(DB._CurvedCoeff,2,49)
    coefficients[1,1] = DB._CurvedCoeff(0.5,0.5,0.0003)
    coefficients[2,1] = DB._CurvedCoeff(0.5,0.0,0.0)
    coefficients[1,2] = DB._CurvedCoeff(0.0,0.5,0.0)
    coefficients[1,end] = DB._CurvedCoeff(0.0,0.0,0.004)
    g = DB._CurvedSurrogate(panel,1.5,coefficients)
    bounds = (0.5,0.5625,0.9375,1.0)
    midpoint = ((bounds[1]+bounds[2])/2,(bounds[3]+bounds[4])/2)
    expected = DB._curved_surrogate_value(g,midpoint)
    work = DB._CurvedGLBoxWorkspace(g)
    series = DB._curved_gl_box_series(work,g,bounds)
    actual = DB._surrogate_cheb_value(series.coeffs,0.0,0.0)
    @test all(abs.(actual .- expected) .<= eps.(abs.(expected)))
end

@testset "GL box work reuses restrictions without overwriting published geometry" begin
    DB = DielectricBIE
    rule = DB.gl_tensor_rule(8)
    panel = DB.CurvedPanel((0.0,0.0,0.0),(u,v) -> (u,v,0.13sin(u+2v)),rule,rule)
    g = DB._fit_curved_surrogate(panel)
    work = DB._CurvedGLBoxWorkspace(g)
    a = (0.0,0.25,0.25,0.5)
    b = (0.25,0.5,0.25,0.5)
    saved = DB._curved_gl_box_coefficients(work,g,a)
    expected_a = copy(saved)
    expected_b = DB._curved_gl_box_coefficients(work,g,b)
    scratch = DB._curved_gl_box_coefficients!(work,g,a)
    @test scratch == expected_a
    @test DB._curved_gl_box_coefficients!(work,g,b) === scratch
    @test scratch == expected_b
    @test saved == expected_a

    snapshot = DB._curved_gl_box_series(work,g,a)
    series = DB._curved_gl_box_series!(work,g,a)
    @test series.coeffs == snapshot.coeffs
    @test series.cu == snapshot.cu
    @test series.cv == snapshot.cv
    @test series.derivative_tail == snapshot.derivative_tail
end

@testset "Box measure work is private to the stream" begin
    DB = DielectricBIE
    density = DB.gl_tensor_rule(8)
    panel = DB.CurvedPanel((0.0,0.0,0.0),(u,v) -> (u,v,0.13sin(u+2v)),density,density)
    g = DB._fit_curved_surrogate(panel)
    work = DB._CurvedGLBoxWorkspace(g)
    bounds = (0.0,0.5,0.25,0.75)
    box = DB._curved_gl_batch_box(g,map(C -> sum(norm,C),(g.cuu,g.cuv,g.cvv)),bounds)
    z = first(DB._curved_gl_near_gauss01(16))
    u = muladd.(0.5,z,bounds[1])
    v = muladd.(0.5,z,bounds[3])
    points,published = DB._curved_gcq_batch_geometry(work,g,box,u,v)
    baseline = copy(published)
    scratch = DB._curved_gcq_batch_measure_geometry!(work,g,box,u,v)
    @test scratch == baseline
    @test scratch !== published
    @test DB._curved_gcq_batch_measure_geometry!(work,g,box,u,reverse(v)) === scratch
    @test published == baseline
    @test size(points,1) == length(scratch)
end

@testset "Concurrent GL caches share only published box rules" begin
    DB = DielectricBIE
    density = DB.gl_tensor_rule(8)
    panel = DB.CurvedPanel((0.0,0.0,0.0),(u,v) -> (u,v,0.05sin(u+v)),density,density)
    g = DB._fit_curved_surrogate(panel)
    store = DB._curved_gl_rule_store(panel,g)
    caches = ntuple(_ -> DB._curved_gl_near_cache(panel,g;rule_store=store),2)
    bounds = (0.0,0.5,0.0,0.5)
    boxes = map(cache -> DB._curved_gl_batch_box(g,cache.hessian,bounds,cache.gradient),caches)
    tasks = ntuple(i -> Threads.@spawn(DB._curved_gl_batch_prepare_box!(caches[i],boxes[i],2)),2)
    first_rule,second_rule = map(fetch,tasks)
    @test first_rule !== nothing
    @test first_rule === second_rule
    @test caches[1].box_workspace !== caches[2].box_workspace
    certificate_tasks = ntuple(i -> Threads.@spawn(
        DB._curved_gl_batch_child_certificate(caches[i],boxes[i],1,store)),2)
    first_certificate,second_certificate = map(fetch,certificate_tasks)
    @test first_certificate === second_certificate
    other = DB._curved_gl_batch_box(g,caches[1].hessian,(0.5,1.0,0.0,0.5),caches[1].gradient)
    @test DB._curved_gl_batch_prepare_box!(caches[1],other,3) !== first_rule
    first_points,first_jac = DB._curved_gl_batch_tile_geometry!(caches[1],boxes[1],2)
    second_points,second_jac = DB._curved_gl_batch_tile_geometry!(caches[2],boxes[2],2)
    @test first_points !== second_points && first_jac !== second_jac
    @test isequal(first_points,second_points) && isequal(first_jac,second_jac)
    # Force three boxes into the same set. The latest lookup preserves
    # the first box and the third box borrows the second box's storage.
    other_points,other_jac = DB._curved_gl_batch_tile_geometry!(caches[1],other,2)
    @test other_points !== first_points && other_jac !== first_jac
    @test DB._curved_gl_batch_tile_geometry!(caches[1],boxes[1],2) === (first_points,first_jac)
    third = DB._curved_gl_batch_box(g,caches[1].hessian,(0.0,0.5,0.5,1.0),caches[1].gradient)
    @test DB._curved_gl_batch_tile_geometry!(caches[1],third,2) === (other_points,other_jac)
    @test isequal(first_points,second_points) && isequal(first_jac,second_jac)
end

@testset "GL near leases isolate interleaved sources" begin
    DB = DielectricBIE
    rule = DB.gl_tensor_rule(12)
    panels = map((0.12,0.24)) do curvature
        DB.CurvedPanel((0.0,0.0,0.0),(u,v)->(u,v,curvature*u*v),rule,rule)
    end
    fits = map(DB._fit_curved_surrogate,panels)
    scratch = DB._CurvedGLNearScratch()
    streams = map((p,g)->DB._curved_gl_near_cache(p,g;scratch),panels,fits)
    fresh = map(DB._curved_gl_near_cache,panels,fits)
    normal = (0.0,0.0,1.0)
    targets = map(fits,streams) do g,cache
        [DB._CurvedGLNearTarget(g,cache,(1.02,0.3,h),normal) for h in (0.05,0.08,0.14)]
    end
    rows = zeros(length(panels[1].points),3)
    reference = similar(rows)
    tiers = fill(:unset,3)
    expected = similar(tiers)
    for kernel in (Val(:dt),Val(:sl)), i in (1,2,1)
        DB._curved_gl_near_rows!(reference,fits[i],fresh[i],targets[i],kernel;tiers=expected)
        DB._curved_gl_near_rows!(rows,fits[i],streams[i],targets[i],kernel;tiers)
        @test :boxes in tiers
        @test tiers == expected && isequal(rows,reference)
    end
    rejected = DB._curved_gl_near_lease_rejections()
    scratch.in_use[] = true
    try
        for i in 1:2
            @test_throws ArgumentError DB._curved_gl_near_rows!(rows,fits[i],streams[i],targets[i],Val(:dt))
        end
    finally
        scratch.in_use[] = false
    end
    @test DB._curved_gl_near_lease_rejections() == rejected+2
end
