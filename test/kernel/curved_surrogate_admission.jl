@testset "Complex roots of curved near-chart distance" begin
    DB = DielectricBIE
    @test isdefined(DB,:_curved_admission_slice_root)
    if isdefined(DB,:_curved_admission_slice_root)
        rule = DB.gl_tensor_rule(8)
        bounds = (0.0,1.0,0.0,1.0)
        panel = DB.CurvedPanel((0.0,0.0,0.0),(u,v)->(4u,v,zero(u)),rule,rule)
        g = DB._fit_curved_surrogate(panel)
        x = DB._CurvedCoeff(5,0.3,0.5)
        @test DB._curved_admission_slice_root(g,bounds,1,0.3,x) ≈ 1.5+0.25im
        @test DB._curved_admission_slice_root(g,bounds,2,0.75,x) ≈ -0.4+sqrt(17.0)*im
        @test DB._curved_admission_slice_root(g,(0.25,0.75,0.1,0.9),1,0.3,x) ≈ 3+0.5im

        cylinder(u,v) = (cos(u-0.5),sin(u-0.5),v)
        panel = DB.CurvedPanel((0.0,0.0,0.0),cylinder,rule,rule)
        g = DB._fit_curved_surrogate(panel)
        x = DB._CurvedCoeff(1.2,0,0.6)
        @test DB._curved_admission_slice_root(g,bounds,1,0.6,x) ≈ 2log(1.2)*im atol=1e-12
    end
end

@testset "Directional exponents for subdivided curved rules" begin
    DB = DielectricBIE
    @test isdefined(DB,:_curved_admission_gl_theta)
    if isdefined(DB,:_curved_admission_gl_theta)
        logtol,p,q = 32.0,12,16
        root = DB._curved_admission_gl_theta(logtol,p,q,1.0)
        child = DB._curved_admission_gl_theta(logtol,p,q,0.25)
        @test root ≈ logtol/(2q-p+1)
        @test child < root
        @test 2q*child-(p-1)*2asinh(0.5sinh(child/2)) ≈ logtol

        for p in (8,12,16,20), q in (cld(p,2),p,p+8), width in (prevfloat(1.0),0.5,0.25,2.0^-8,2.0^-24)
            theta = DB._curved_admission_gl_theta(logtol,p,q,width)
            # Evaluate the actual density exponent at higher precision.
            t = BigFloat(theta)
            loss = 2(p-1)*asinh(sqrt(BigFloat(width))*sinh(t/2))
            @test 2q*t-loss >= logtol
            @test theta <= nextfloat(logtol/(2q-p+1))
        end

        rule = DB.gl_tensor_rule(8)
        panel = DB.CurvedPanel((0.0,0.0,0.0),(u,v)->(u,v,zero(u)),rule,rule)
        g = DB._fit_curved_surrogate(panel)
        ellipse = DB._curved_admission_ellipse(g.coeffs,(0.75,1.25))
        @test !DB._curved_admission_outside(ellipse,DB._CurvedCoeff(0.5,0.5,0.75))
        @test DB._curved_admission_outside(ellipse,DB._CurvedCoeff(0.5,0.5,1.0))
    end
end

@testset "Curved root exclusion distinguishes lateral and normal targets" begin
    DB = DielectricBIE
    @test isdefined(DB,:_curved_admission_ellipse)
    if isdefined(DB,:_curved_admission_ellipse)
        rule = DB.gl_tensor_rule(8)
        panel = DB.CurvedPanel((0.0,0.0,0.0),(u,v)->(4u,v,zero(u)),rule,rule)
        g = DB._fit_curved_surrogate(panel)
        ellipse = DB._curved_admission_ellipse(g.coeffs,1.0)
        # An axis-1 root at (x/2-1, h/2) sits inside this ellipse when
        # the target is above the chart centre and outside at the side.
        @test !DB._curved_admission_outside(ellipse,DB._CurvedCoeff(2,0.5,2.0))
        @test DB._curved_admission_outside(ellipse,DB._CurvedCoeff(5.5,0.5,0.0))
        # The perpendicular coordinate is attained inside the transverse
        # interval, not just at the ends or at the central slice.
        @test !DB._curved_admission_outside(ellipse,DB._CurvedCoeff(5,0.2,0.0))

        cylinder(u,v) = (cos(u-0.5),sin(u-0.5),v)
        panel = DB.CurvedPanel((0.0,0.0,0.0),cylinder,rule,rule)
        g = DB._fit_curved_surrogate(panel)
        ellipse = DB._curved_admission_ellipse(g.coeffs,1.0)
        # The true root is 2im*log(1.7), inside this ellipse. The affine
        # part alone would put it outside.
        @test !DB._curved_admission_outside(ellipse,DB._CurvedCoeff(1.7,0,0.5))
        @test DB._curved_admission_outside(ellipse,DB._CurvedCoeff(5,0,0.5))
    end
end

@testset "Directional whole-panel admission on a quarter cylinder" begin
    DB = DielectricBIE
    p = 8
    panel = _review_panel(DB,Val(:quarter_cylinder),p)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_near_cache(panel,g)
    @test cache.limits == (Inf,Inf)
    ellipse = cache.whole_admission[2]
    c = (0.5,0.5)
    _,_,direction,_,_ = _near_review_frame(panel,c)
    apex = panel.anchor .+ panel.lmap(c...)
    anchor = DB._CurvedCoeff(panel.anchor)
    lo,hi = 0.0,8g.diameter
    for _ in 1:52
        h = (lo+hi)/2
        x = DB._CurvedCoeff(apex .+ h.*direction)-anchor
        if DB._curved_admission_outside(ellipse,x)
            hi = h
        else
            lo = h
        end
    end
    x = apex .+ (1.001hi).*direction
    perpendicular = _near_review_unit(_review_cross(direction,(0.0,0.0,1.0)))
    normals = (direction,perpendicular,_near_review_unit((0.3,-0.5,0.81)))
    targets = [DB._CurvedGLNearTarget(g,cache,x,n) for n in normals]
    low = _whole_panel_reference_data(panel,48)
    high = _whole_panel_reference_data(panel,62)
    rows = zeros(p^2,length(targets))
    tiers = fill(:unset,length(targets))
    for kernel in (:sl,:dt)
        DB._curved_gl_near_rows!(rows,g,cache,targets,Val(kernel);tiers)
        @test all(==(:fine),tiers)
        for (j,n) in enumerate(normals)
            r0 = _whole_panel_reference_row(low,x,n,kernel)
            ref = _whole_panel_reference_row(high,x,n,kernel)
            @test _near_review_l1(r0,ref) <= 2e-13
            @test _near_review_l1(view(rows,:,j),ref) <= 1e-12
        end
    end
end

@testset "Whole GL rules resolve the short-side double layer" begin
    DB = DielectricBIE
    p = 8
    rule = DB.gl_tensor_rule(p)
    panel = CurvedPanel((0.0,0.0,0.0),(u,v) -> (4u,0.5v,zero(u)),rule,rule;
                        dmap=(u,v) -> ((4.0,0.0,0.0),(0.0,0.5,0.0)))
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_near_cache(panel,g)
    low = _whole_panel_reference_data(panel,48)
    high = _whole_panel_reference_data(panel,64)
    n = (0.0,1.0,0.0)
    rows = zeros(p^2,1)
    tiers = [:unset]
    for tier in (:smooth,:fine)
        lo,hi = 0.0,16.0
        for _ in 1:52
            h = (lo+hi)/2
            x = DB._CurvedCoeff(-h,0.25,0.0)
            distance2 = DB._curved_gl_batch_distance2(cache.root,x)
            selected = DB._curved_gl_batch_root_tier(cache,distance2,x)
            if selected === :smooth || (tier === :fine && selected === :fine)
                hi = h
            else
                lo = h
            end
        end
        x = (-1.00001hi,0.25,0.0)
        target = DB._CurvedGLNearTarget(g,cache,x,n)
        DB._curved_gl_near_rows!(rows,g,cache,[target],Val(:dt);tiers)
        @test only(tiers) === tier
        r0 = _whole_panel_reference_row(low,x,n,:dt)
        r1 = _whole_panel_reference_row(high,x,n,:dt)
        @test _near_review_l1(r0,r1) <= 2e-13
        @test _near_review_l1(vec(rows),r1) <= 6.5e-13
    end
end

@testset "Directional GL child stops at the certified box" begin
    DB = DielectricBIE
    panel = _review_panel(DB,Val(:rect4),12)
    g = DB._fit_curved_surrogate(panel)
    # Keep the target below the isotropic cutoff for the order-16 rule.
    cache = DB._curved_gl_near_cache(panel,g;box_order=16)
    bounds = (0.75,1.0,0.75,1.0)
    box = DB._curved_gl_batch_box(g,cache.hessian,bounds,cache.gradient)
    h = 0.82
    x,n = DB._CurvedCoeff(4,1,h),DB._CurvedCoeff(0,0,1)
    distance2 = DB._curved_gl_batch_distance2(box,x)
    @test distance2 < cache.box_limits[3]*box.scale^2
    target = DB._CurvedGLNearTarget(g,cache,Tuple(x),Tuple(n))
    row = zeros(length(panel.points))
    # Depth-two box at the upper-right corner of the upper-right quadrant.
    cache.boxes[21] = box
    tier = DB._curved_gl_batch_walk!(row,cache,box,21,2,x,n,target,Val(:dt),0.0)
    @test tier === :boxes
    @test box.rule !== nothing
    ref = _near_review_flat_reference((1.0,1.0),h,(0.0,0.25,0.0))
    @test sum(row) ≈ ref rtol=1e-12
end

@testset "GL ripple child keeps the directional error margin" begin
    DB = DielectricBIE
    panel = _review_arc_ripple(8,8.0,0.032482)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_near_cache(panel,g)
    bounds = (0.0,0.125,0.0,0.125)
    box = DB._curved_gl_batch_box(g,cache.hessian,bounds,cache.gradient)
    x = DB._CurvedCoeff(0.06498241972689131,0.0625,-0.1590663165056299)
    d2 = DB._curved_gl_batch_distance2(box,x)
    @test !DB._curved_gl_batch_child_admit!(cache,box,22,3,x,d2)
end

@testset "Higher anisotropic whole GL rule" begin
    DB = DielectricBIE
    panel = _review_panel(DB,Val(:rect4),12)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_near_cache(panel,g)
    x,n = (2.0,0.5,2.2),(0.0,0.0,1.0)
    target = DB._CurvedGLNearTarget(g,cache,x,n)
    rows = zeros(length(panel.points),1)
    tiers = [:unset]
    low = _whole_panel_reference_data(panel,44)
    high = _whole_panel_reference_data(panel,58)
    for kernel in (:sl,:dt)
        DB._curved_gl_near_rows!(rows,g,cache,[target],Val(kernel);tiers)
        @test only(tiers) === :higher_whole
        reference = _whole_panel_reference_row(high,x,n,kernel)
        @test _near_review_l1(_whole_panel_reference_row(low,x,n,kernel),reference) <= 2e-13
        @test _near_review_l1(vec(rows),reference) <= 1e-12
        @test _near_batch_allocations(rows,g,cache,[target],Val(kernel)) == 0

        batch = fill(target,19)
        grouped = zeros(size(rows,1),length(batch))
        DB._curved_gl_near_rows!(grouped,g,cache,batch,Val(kernel))
        bits = reinterpret(UInt64,vec(rows))
        @test all(col -> reinterpret(UInt64,col) == bits,eachcol(grouped))
    end
end

@testset "GL child boxes certify their own affine aspect" begin
    r = DB.gl_tensor_rule(8)
    P = DB.CurvedPanel((0.,0.,0.),(u,v)->(4u,0.5v,zero(u)),r,r;kind=:face)
    g = DB._fit_curved_surrogate(P)
    cache = DB._curved_gl_near_cache(P,g)
    bounds = (0.,0.125,0.5,0.625)
    box = DB._curved_gl_batch_box(g,cache.hessian,bounds,cache.gradient)
    x = DB._CurvedCoeff(-0.5719277532847516,0.3125,0.)
    d2 = DB._curved_gl_batch_distance2(box,x)
    @test !DB._curved_gl_batch_child_admit!(cache,box,22,3,x,d2)
    children = DB._curved_gl_batch_children!(cache,cache.root,1)
    @test length(children) == 2
    @test cache.boxes[first(children)].bounds == (0.,0.5,0.,1.)
    @test cache.boxes[last(children)].bounds == (0.5,1.,0.,1.)
end


@testset "Restricted chart ellipse tail bound" begin
    C = [DB._CurvedCoeff(sin(i*j),cos(i+j),sin(i+j))*0.12^(i+j-2)
         for i in 1:14, j in 1:12]
    C[2,1] = DB._CurvedCoeff(0.49,0.12,0.03)
    C[1,2] = DB._CurvedCoeff(-0.15,0.37,0.04)
    weights = Vector{NTuple{2,Float64}}(undef,maximum(size(C)))
    for theta in ((0.23,0.52),(0.75,1.25),(1.9,2.1))
        reference = DB._curved_admission_ellipse(C,theta)
        bound = DB._curved_admission_ellipse(C,theta,weights)
        for (a,b) in zip(reference.directions,bound.directions)
            @test a.margin2 <= b.margin2
        end
    end
end
