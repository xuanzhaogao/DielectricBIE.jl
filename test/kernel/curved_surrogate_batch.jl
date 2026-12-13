function _near_batch_allocations(rows, g, cache, targets, kernel)
    DielectricBIE._curved_gl_near_rows!(rows, g, cache, targets, kernel)
    return @allocated DielectricBIE._curved_gl_near_rows!(rows, g, cache, targets, kernel)
end

@testset "Short GL strips on a regular curved chart" begin
    DB = DielectricBIE
    kind = Val(:cylinder4)
    panel = _review_panel(DB,kind,12)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_near_cache(panel,g)
    @test length(cache.close_work.nodes) == 16
    c = (0.41,0.58)
    _, _, n, τ, _ = _near_review_frame(panel,c)
    w = (1e-8*g.diameter) .* n
    t = DB._CurvedGLNearTarget(c,w,_near_review_unit(n .+ 0.4 .* τ))
    _near_review_check(kind,panel,g,t,c,w)
end

@testset "Close GL rows use cached boxes and local strips" begin
    DB = DielectricBIE
    kind = Val(:small_sphere)
    panel = _review_panel(DB, kind, 12)
    g = DB._fit_curved_surrogate(panel)
    work = DB._CurvedGLNearWorkspace(panel)
    c = (0.38,0.61)
    _, _, n, τ, _ = _near_review_frame(panel,c)
    target_normal = _near_review_unit(n .+ 0.4 .* τ)
    @test DB._curved_gl_near_local_series!(work,g,c) > 0
    for h in (-1e-4,1e-8)
        w = (h*g.diameter) .* n
        t = DB._CurvedGLNearTarget(c,w,target_normal)
        _near_review_check(kind,panel,g,t,c,w)
    end
    t = DB._CurvedGLNearTarget(c,(1e-8*g.diameter).*n,target_normal)
    cache = DB._curved_gl_near_cache(panel,g)
    rows = zeros(length(panel.points),1)
    DB._curved_gl_near_rows!(rows,g,cache,[t],Val(:dt))
    @test any(b -> b !== nothing && b.rule !== nothing,cache.boxes)
    @test _near_batch_allocations(rows,g,cache,[t],Val(:dt)) == 0
end

@testset "Grazing double layer near a skew chart edge" begin
    DB = DielectricBIE
    kind = Val(:skew)
    panel = _review_panel(DB,kind,12)
    g = DB._fit_curved_surrogate(panel)
    u,v = last(panel.ru.x)-1,first(panel.rv.x)
    x = _review_map(kind,u,v)
    yu = DB._map_derivative(s -> _review_map(kind,s,v),u)
    yv = DB._map_derivative(s -> _review_map(kind,u,s),v)
    n = _near_review_unit(_review_cross(yu,yv))
    placed = DB._CurvedGLNearTarget(g,x,n)
    exact = _review_map(kind,big(u),big(v))
    w = Float64.(exact .- _review_map(kind,big.(placed.c)...))
    target = DB._CurvedGLNearTarget(placed.c,w,n)
    cache = DB._curved_gl_near_cache(panel,g)
    rows = zeros(length(panel.points),1)
    tiers = [:unset]
    DB._curved_gl_near_rows!(rows,g,cache,[target],Val(:dt);tiers)
    old = last(_near_review_reference(kind,panel,target.c,w,n,24))
    ref = last(_near_review_reference(kind,panel,target.c,w,n,36))
    @test _near_review_l1(old,ref) <= 2e-13
    @test _near_review_l1(vec(rows),ref) <= 1e-12
    @test only(tiers) === :close
end

@testset "Cached curved rows resolve the skew chart measure" begin
    DB = DielectricBIE
    p = 12
    panel = _review_panel(DB, Val(:skew), p)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_near_cache(panel, g)
    c = (0.014,0.83)
    _, _, n, _ = DB.curved_frame(panel,c...)
    w = (2.5g.diameter) .* n
    x = panel.lmap(c...) .+ w
    target = DB._CurvedGLNearTarget(c,w,n)
    rows = zeros(p^2,1)
    DB._curved_gl_near_rows!(rows,g,cache,[target],Val(:dt))

    rule = DB.gl_tensor_rule(44)
    reference = zeros(p,p)
    a, b = zeros(p), zeros(p)
    for (i,u) in enumerate(rule.x), (j,v) in enumerate(rule.x)
        _, _, _, jac = DB.curved_frame(panel,u,v)
        d = x .- panel.lmap(u,v)
        r = norm(d)
        sa = DB._barycentric!(a,panel.ru.x,panel.ru.bw,u)
        sb = DB._barycentric!(b,panel.rv.x,panel.rv.bw,v)
        weight = jac*DB._dot3(n,d)*rule.w[i]*rule.w[j]/(4π*r^3*sa*sb)
        for uidx in 1:p, vidx in 1:p
            reference[vidx,uidx] += weight*a[uidx]*b[vidx]
        end
    end
    @test sum(abs,vec(rows)-vec(reference)) <= 1e-12sum(abs,reference)
end

@testset "Resolved GL boxes accept the anchor displacement" begin
    DB = DielectricBIE
    rule = DB.gl_tensor_rule(12)
    panel = DB.CurvedPanel((0.,0.,0.),(u,v)->(u,v,zero(u)),rule,rule)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_near_cache(panel,g;box_order=16,max_depth=6)
    x = (1.04,0.5,0.03)
    target = DB._CurvedGLNearTarget(g,cache,x,(0.,0.,1.))
    @test !target.check_foot
    rows = zeros(length(panel.points),1)
    tiers = fill(:unset,1)
    DB._curved_gl_near_rows!(rows,g,cache,[target],Val(:dt);tiers)
    @test only(tiers) === :boxes
    ref = _near_review_flat_reference(x[1:2],x[3],(0.,1.,0.))
    @test sum(rows) ≈ ref rtol=1e-12
end

@testset "Cached curved GL rows" begin
    DB = DielectricBIE
    p = 8
    rule = DB.gl_tensor_rule(p)
    panel = CurvedPanel((100.0, -200.0, 300.0), (u,v) -> (u,v,zero(u)), rule, rule)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_near_cache(panel, g; block_size=2)
    c = (0.42, 0.53)
    n = (0.0, 0.0, 1.0)
    heights = (2.5, -0.8, 0.15, -1e-6, 0.0, 3.0, 4.0, 1e-6)
    centers = [j == 4 ? (0.0,c[2]) : c for j in eachindex(heights)]
    targets = [DB._CurvedGLNearTarget(f, (0.0,0.0,h), n; normal_at_foot=true) for (f,h) in zip(centers,heights)]
    rows = zeros(p^2, length(targets))
    tiers = fill(:unset, length(targets))
    for (k, kernel) in enumerate((Val(:sl), Val(:dt)))
        DB._curved_gl_near_rows!(rows, g, cache, targets, kernel; tiers)
        @test tiers[1] === :smooth
        @test tiers[2] === :fine
        @test tiers[3] === :boxes
        @test tiers[4] === :local
        @test tiers[5] === tiers[8] === :fallback
        @test _near_batch_allocations(rows, g, cache, targets, kernel) == 0
        for (j, h) in enumerate(heights)
            ref = _near_surrogate_flat_totals(centers[j], h)[k]
            @test iszero(ref) ? iszero(rows[:,j]) : isapprox(sum(rows[:,j]), ref; rtol=2e-13)
        end
    end
    @test_throws DimensionMismatch DB._curved_gl_near_rows!(zeros(3,8), g, cache, targets, Val(:sl))
    @test_throws DimensionMismatch DB._curved_gl_near_rows!(rows, g, cache, targets, Val(:sl); tiers=[:unset])
end
