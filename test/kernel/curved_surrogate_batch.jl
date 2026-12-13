function _near_batch_allocations(rows, g, cache, targets, kernel)
    DielectricBIE._curved_gl_near_rows!(rows, g, cache, targets, kernel)
    return @allocated DielectricBIE._curved_gl_near_rows!(rows, g, cache, targets, kernel)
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
