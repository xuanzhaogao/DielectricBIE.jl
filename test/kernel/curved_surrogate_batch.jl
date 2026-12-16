function _near_batch_allocations(rows, g, cache, targets, kernel)
    DielectricBIE._curved_gl_near_rows!(rows, g, cache, targets, kernel)
    return @allocated DielectricBIE._curved_gl_near_rows!(rows, g, cache, targets, kernel)
end

using SpecialFunctions: besselj

@testset "Unplaced GL rows on a rotated fine sphere" begin
    DB = DielectricBIE
    axis = (big(1),big(2),big(3))./sqrt(big(14))
    sine,cosine = sincos(big(1))
    a,b,d = axis
    skew = ((big(0),-d,b),(d,big(0),-a),(-b,a,big(0)))
    rotation = ntuple(i -> ntuple(j -> (i == j ? cosine : zero(cosine))+
                                           (1-cosine)*axis[i]*axis[j]+sine*skew[i][j],3),3)
    rounded = map(row -> Float64.(row),rotation)
    function chart(i,j,u,v)
        U,V = (i+u)/64,(j+v)/64
        y = 2V-1
        s = sqrt(1+y*y)
        sn,cs = sincos(atan(s,U))
        cap_point = (sn/s,sn*y/s,cs-cos(π/2))
        R = u isa BigFloat ? rotation : rounded
        return ntuple(k -> sum(R[k].*cap_point),3)
    end
    rule = DB.gl_tensor_rule(12)
    function make_panel(i,j)
        anchor = chart(i,j,0.0,0.0)
        return DB.CurvedPanel(anchor,(u,v) -> chart(i,j,u,v).-anchor,rule,rule)
    end
    panel,owner = make_panel(19,30),make_panel(20,30)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_near_cache(panel,g)
    targets = DB._CurvedGLNearTarget[]
    inputs = []
    for (node,foot,tier) in ((41,(1.0,0.31762847763946817),:boxes),
                            (72,(1.0,0.9927400976205736),:higher_whole))
        physical = big.(owner.anchor).+big.(owner.lpoints[node]).-big.(panel.anchor)
        hi = Float64.(physical)
        lo = Float64.(physical.-big.(hi))
        w = (DB._CurvedCoeff(hi)-cache.origin)+DB._CurvedCoeff(lo)
        n = owner.normals[node]
        push!(targets,DB._CurvedGLNearTarget((0.0,0.0),w,n;check_foot=false,
                                            position=DB._CurvedGLPhysicalPosition(hi,lo)))
        push!(inputs,(;foot,hi,lo,n,tier))
    end

    # Exercise both whole-rule orders at unplaced physical inputs.
    foot = (0.5,0.5)
    point = panel.lmap(foot...)
    _,_,normal,_ = DB.curved_frame(panel,foot...)
    for tier in (:smooth,:fine)
        gaps = range(0.1g.diameter,6g.diameter;length=180)
        i = findfirst(gaps) do gap
            x = DB._CurvedCoeff(point.+gap.*normal)
            d2 = DB._curved_gl_batch_distance2(cache.root,x)
            DB._curved_gl_batch_root_tier(cache,d2,x) === tier
        end
        @test i !== nothing
        i === nothing && continue
        physical = big.(panel.lmap(big.(foot)...)).+big(gaps[i]).*big.(normal)
        hi = Float64.(physical)
        lo = Float64.(physical.-big.(hi))
        w = (DB._CurvedCoeff(hi)-cache.origin)+DB._CurvedCoeff(lo)
        push!(targets,DB._CurvedGLNearTarget((0.0,0.0),w,normal;check_foot=false,
                                            position=DB._CurvedGLPhysicalPosition(hi,lo)))
        push!(inputs,(;foot,hi,lo,n=normal,tier))
    end
    block = repeat(targets,DB._CURVED_GL_BOX_BLOCK÷length(targets)+1)
    rows = zeros(length(panel.points),length(block))
    tiers = fill(:unset,length(block))
    scalar = similar(rows,size(rows,1),1)
    ref = similar(vec(scalar))
    work = DB._CurvedGLExactWork(panel)
    for kernel in (Val(:dt),Val(:sl))
        DB._curved_gl_near_rows!(rows,g,cache,block,kernel;tiers)
        for (j,input) in enumerate(inputs)
            scalar_tier = [:unset]
            DB._curved_gl_near_rows!(scalar,g,cache,targets[j:j],kernel;tiers=scalar_tier)
            @test only(scalar_tier) === tiers[j]
            kernel isa Val{:dt} && @test tiers[j] === input.tier
            @test isequal(vec(scalar),view(rows,:,j))
            DB._curved_gl_exact_near_row!(ref,panel,work,input.foot,input.hi,input.n,kernel;xlow=input.lo)
            @test sum(abs,vec(scalar).-ref) <= 1e-12sum(abs,ref)
        end
    end

    # The rotation and a close grazing edge foot made the residual of
    # the corner translation visible in the unplaced Dᵀ row.
    for step in (0.004,0.006)
        foot = (1.0,0.15)
        physical = panel.lmap(1+big(step),big(foot[2]))
        _,_,n,_ = DB.curved_frame(panel,1+step,foot[2])
        hi = Float64.(physical)
        lo = Float64.(physical.-big.(hi))
        w = (DB._CurvedCoeff(hi)-cache.origin)+DB._CurvedCoeff(lo)
        deferred = DB._curved_gl_near_unplaced_target(w,n,hi,lo)
        anchored = DB._curved_gl_near_anchor_target(panel,g,deferred)
        @test DB._curved_near_deferred_close(cache,deferred)
        kernel = Val(:dt)
        before = DB._curved_near_deferred_stats()
        DB._curved_gl_near_rows!(scalar,g,cache,[deferred],kernel)
        @test DB._curved_near_deferred_stats().reanchors == before.reanchors+1
        DB._curved_gl_near_rows!(view(rows,:,1:1),g,cache,[anchored],kernel)
        @test isequal(vec(scalar),view(rows,:,1))
        DB._curved_gl_exact_near_row!(ref,panel,work,foot,hi,n,kernel;xlow=lo)
        @test sum(abs,vec(scalar).-ref) <= 1e-12sum(abs,ref)
        if step == 0.004
            # Keep the prepared enclosure, but make surrogate placement
            # fail so the deferred row has to use the checked chart rule.
            coefficient = g.coeffs[1,1]
            g.coeffs[1,1] = DB._CurvedCoeff(NaN,NaN,NaN)
            exact_tier = [:unset]
            before = DB._curved_near_deferred_stats()
            try
                DB._curved_gl_near_rows!(scalar,g,cache,[deferred],kernel;tiers=exact_tier)
            finally
                g.coeffs[1,1] = coefficient
            end
            @test only(exact_tier) === :exact_near
            @test DB._curved_near_deferred_stats().exact_rows == before.exact_rows+1
            @test sum(abs,vec(scalar).-ref) <= 1e-12sum(abs,ref)
        end
    end
end

@testset "Grazing double layer on a rotated saddle" begin
    DB = DielectricBIE
    function rotate(y, angle)
        axis = (one(angle),oftype(angle,2),oftype(angle,3))./sqrt(oftype(angle,14))
        s,c = sincos(angle)
        return c.*y .+ s.*DB._cross3(axis,y) .+ ((1-c)*DB._dot3(axis,y)).*axis
    end
    function chart(u,v)
        x,y = u-1//2,v-1//2
        return rotate((x,y,oftype(u,0.02)*(x*x-y*y)/2),one(u))
    end
    local_chart(u,v) = chart(u,v) .- chart(zero(u),zero(v))
    rule = DB.gl_tensor_rule(12)
    panel = DB.CurvedPanel(chart(0.0,0.0),local_chart,rule,rule)
    geometry = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_near_cache(panel,geometry)
    q = BigFloat(1+1e-6)
    slope = big(0.02)*(q-1//2)
    unit_normal = (-slope,slope,one(q))./sqrt(1+2slope^2)
    normal = Float64.(rotate(unit_normal,one(q)))
    x = Float64.(big.(panel.anchor).+local_chart(q,q))
    target = DB._CurvedGLNearTarget(geometry,cache,x,normal)
    kernel = Val(:dt)
    rows = zeros(length(panel.points),32)
    scalar = similar(rows,length(panel.points),1)
    DB._curved_gl_near_rows!(scalar,geometry,cache,[target],kernel)
    DB._curved_gl_near_rows!(rows,geometry,cache,fill(target,size(rows,2)),kernel)
    @test all(col -> isequal(col,vec(scalar)),eachcol(rows))

    matched = local_chart(big.(target.c)...) .+ big.(target.w)
    hi = Float64.(matched)
    lo = Float64.(matched.-big.(hi))
    reference = similar(vec(scalar))
    DB._curved_gl_exact_near_row!(reference,panel,DB._CurvedGLExactWork(panel),
                                 target.c,hi,normal,kernel;xlow=lo)
    @test sum(abs,vec(scalar).-reference) <= 1e-12sum(abs,reference)
end

@testset "Grazing double layer at a corner with a nonfinite chart derivative" begin
    DB = DielectricBIE
    function chart(u,v)
        r = sqrt((1-u)^2+v^2)
        return u,v,(r*r-1)/8
    end
    regular_chart(u,v) = (u,v,((1-u)^2+v^2-1)/8)
    rule = DB.gl_tensor_rule(8)
    panel = DB.CurvedPanel((0.0,0.0,0.0),chart,rule,rule)
    reference_panel = DB.CurvedPanel(panel.anchor,regular_chart,rule,rule)
    surrogate = DB._fit_curved_surrogate(panel)
    normal = Tuple(normalize([0.1,-0.2,0.97]))
    target = DB._CurvedGLNearTarget((1.0,0.0),(0.02,-0.02,0.0003),normal)
    kernel = Val(:dt)
    @test !all(tangent -> all(isfinite,tangent),DB._surrogate_fit_tangents(panel,target.c...))
    row = zeros(length(panel.points))
    DB._curved_gl_near_row!(row,surrogate,DB._CurvedGLNearWorkspace(panel),target,kernel)

    matched = regular_chart(big.(target.c)...) .+ big.(target.w)
    hi = Float64.(matched)
    lo = Float64.(matched.-big.(hi))
    reference = similar(row)
    DB._curved_gl_exact_near_row!(reference,reference_panel,DB._CurvedGLExactWork(reference_panel),
                                 target.c,hi,normal,kernel;xlow=lo)
    @test sum(abs,row.-reference) <= 1e-12sum(abs,reference)
end

@testset "Tensor geometry on rectangular quadrature rules" begin
    DB = DielectricBIE
    rule = DB.gl_tensor_rule(12)
    chart(u,v) = (u,v,0.2sin(u+v)*cos(v^2)-0.1u^3*v)
    panel = DB.CurvedPanel((0.0,0.0,0.0),chart,rule,rule)
    g = DB._fit_curved_surrogate(panel)
    work = DB._CurvedGLBoxWorkspace(g)
    bounds = (0.375,0.5,0.25,0.5)
    z = first(DB._curved_gl_near_gauss01(16))
    u,v = DB._curved_gl_box_nodes!(work,bounds,z)
    y = v[1:13]
    points,jac = DB._curved_batch_geometry(g,u,y,work)
    for (i,a) in enumerate(u), (j,b) in enumerate(y)
        k = (i-1)*length(y)+j
        tu,tv = DB._curved_surrogate_tangents(g,(a,b))
        @test norm(points[k,:]-collect(DB._curved_surrogate_value(g,(a,b))),Inf) <= 8eps(Float64)
        @test jac[k] ≈ norm(cross(collect(tu),collect(tv)))/(4π) rtol=16eps(Float64)
    end
    only_points = similar(points)
    only_jac = similar(jac)
    DB._curved_box_geometry!(only_points,nothing,work,g,bounds,u,y)
    DB._curved_box_geometry!(nothing,only_jac,work,g,bounds,u,y)
    @test only_points ≈ points rtol=8eps(Float64)
    @test only_jac ≈ jac rtol=8eps(Float64)
    series = DB._curved_gl_box_series!(work,g,bounds)
    restricted_points,restricted_jac = DB._curved_batch_geometry(series,z,z[1:13],work)
    @test restricted_points ≈ points rtol=16eps(Float64)
    @test restricted_jac ≈ jac rtol=16eps(Float64)
end

@testset "Tangential Dᵀ rows retain small box displacements" begin
    DB = DielectricBIE
    kind = Val(:small_sphere)
    panel = _review_panel(DB,kind,12)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_near_cache(panel,g)
    # A target just beyond the edge has a nearly tangential displacement.
    # Its radial normal makes the exterior box sum sensitive to cancellation.
    x = _review_map(kind,1.0015,0.9)
    target = DB._CurvedGLNearTarget(g,cache,x,x)
    low = _near_review_reference(kind,panel,target.c,target.w,x,32)[2]
    ref = _near_review_reference(kind,panel,target.c,target.w,x,44)[2]
    @test _near_review_l1(low,ref) <= 1e-13

    targets = fill(target,32)
    rows = zeros(length(ref),length(targets))
    tiers = fill(:unused,length(targets))
    DB._curved_gl_near_rows!(rows,g,cache,targets,Val(:dt);tiers)
    @test cache.box_batch[] !== nothing
    @test all(==(:close),tiers)
    @test maximum(row -> _near_review_l1(row,ref),eachcol(rows)) <= 2.5e-13
end

@testset "Leased box and strip buffers across curved sources" begin
    DB = DielectricBIE
    rule = DB.gl_tensor_rule(12)
    first = DB.CurvedPanel((0.0,0.0,0.0),(u,v)->(u,v,0.08u^2*v),rule,rule)
    second = DB.CurvedPanel((0.0,0.0,0.0),(u,v)->(u,v,0.09u*v^2),rule,rule)
    lease = DB._CurvedGLNearScratch()
    a = DB._curved_gl_stream_workspace(lease,first,22,12)
    b = DB._curved_gl_stream_workspace(lease,second,22,12)
    @test a.panel === first && b.panel === second
    @test a.pos === b.pos && a.strip_caps !== b.strip_caps
    g,h = map(DB._fit_curved_surrogate,(first,second))
    work = DB._curved_gl_near_box_workspace(lease,g,rule,rule)
    other = DB._curved_gl_near_box_workspace(lease,h,rule,rule)
    bounds = (0.25,0.5,0.375,0.5)
    reference = copy(DB._curved_gl_box_coefficients!(work,g,bounds))
    updated = DB._curved_gl_box_coefficients!(other,h,bounds)
    @test updated != reference
    @test DB._curved_gl_box_coefficients!(work,g,bounds) == reference
end

@testset "Close rows are independent of earlier lease users" begin
    DB = DielectricBIE
    wave(u,v) = (u + 3v/10,v,0.12sin(3.1u + 2.3v) + 0.05u*v)
    cub4(u,v) = (u + v/10,v,0.15*(u^2 - v^2) + u^3/5 + 0.08u^3*v^3)
    pol6(u,v) = (u + v/10,v - u^2/20,0.15*(u^2 - v^2) + u^5/7 + 0.06u^3*v^5 + u^4*v^2/20)
    feet = ((0.37,0.52),(0.5,0.5),(0.11,0.83),(0.91,0.2),(0.03,0.04))
    for p in (8,12), (chart,degree) in ((cub4,4),(pol6,6))
        rule = DB.gl_tensor_rule(p)
        high = DB.CurvedPanel((0.0,0.0,0.0),wave,rule,rule)
        low = DB.CurvedPanel((0.0,0.0,0.0),chart,rule,rule)
        high_g,low_g = map(DB._fit_curved_surrogate,(high,low))
        @test size(low_g.coeffs) == (degree,degree)
        lease = DB._CurvedGLNearScratch()
        high_cache = DB._curved_gl_near_cache(high,high_g;scratch=lease)
        c = first(feet)
        _,_,normal,_ = DB.curved_frame(high,c...)
        high_target = DB._CurvedGLNearTarget(high_g,high_cache,
            wave(c...) .+ (1e-4*high_g.diameter).*normal,normal)
        DB._curved_gl_near_rows!(zeros(p^2,1),high_g,high_cache,[high_target],Val(:dt))
        pooled = DB._curved_gl_near_cache(low,low_g;scratch=lease)
        fresh = DB._curved_gl_near_cache(low,low_g;scratch=DB._CurvedGLNearScratch())
        @test pooled.work.pos === high_cache.work.pos
        @test size(pooled.work.pos,1) > size(fresh.work.pos,1)
        for (kernel,oblique) in ((Val(:sl),false),(Val(:dt),false),(Val(:dt),true))
            targets = DB._CurvedGLNearTarget[]
            for c in feet, gap in (1e-6,1e-5,1e-4,1e-3), sign in (-1,1)
                _,_,n,_ = DB.curved_frame(low,c...)
                direction = oblique ? _near_review_unit((0.3,-0.5,0.81)) : n
                offset = (sign*gap*low_g.diameter).*n
                x = Float64.(chart(big.(c)...) .+ offset)
                push!(targets,DB._CurvedGLNearTarget(low_g,fresh,x,direction))
            end
            expected,actual = zeros(p^2,length(targets)),zeros(p^2,length(targets))
            expected_tiers,actual_tiers = fill(:unset,length(targets)),fill(:unset,length(targets))
            DB._curved_gl_near_rows!(expected,low_g,fresh,targets,kernel;tiers=expected_tiers)
            DB._curved_gl_near_rows!(actual,low_g,pooled,targets,kernel;tiers=actual_tiers)
            @test all(isfinite,expected)
            @test isequal(actual,expected)
            @test actual_tiers == expected_tiers
        end
    end
end

function _review_arc_ripple(p, frequency, amplitude)
    cx = [besselj(2m,amplitude)/(m*frequency) for m in 1:8]
    cz = [2besselj(m,amplitude)/(m*frequency) for m in 1:2:15]
    map(u,v) = (besselj(0,amplitude)*u + sum(cx[m]*sin(2m*frequency*u) for m in eachindex(cx)),
                v, sum(cz[m]*(1-cos((2m-1)*frequency*u)) for m in eachindex(cz)))
    function tangents(u,v)
        sn, cs = sincos(amplitude*sin(frequency*u))
        return ((cs,0.0,sn),(0.0,1.0,0.0))
    end
    rule = DielectricBIE.gl_tensor_rule(p)
    return CurvedPanel((0.0,0.0,0.0),map,rule,rule;dmap=tangents)
end

function _review_arc_rows(P, x, n, order)
    z,w = gausslegendre(order)
    uv = (1 .+ z)./2
    quad = w./2
    nodes = P.ru.x
    p = length(nodes)
    bw = [inv(prod(nodes[j]-nodes[k] for k in 1:p if j != k)) for j in 1:p]
    L = zeros(p,order)
    for i in eachindex(uv)
        _review_cardinal!(view(L,:,i),nodes,bw,uv[i])
    end
    sl = zeros(order,order)
    dt = similar(sl)
    for i in eachindex(uv), j in eachindex(uv)
        d = x .- P.lmap(uv[i],uv[j])
        r2 = sum(abs2,d)
        sl[j,i] = quad[i]*quad[j]/(4π*sqrt(r2))
        dt[j,i] = sl[j,i]*dot(n,d)/r2
    end
    return map(K -> vec(L*K*transpose(L)),(sl,dt))
end

@testset "Constant-measure ripple at whole-panel cutoffs" begin
    DB = DielectricBIE
    for p in (8,12), (frequency,amplitude) in ((8.0,0.032482),(12.0,0.019375))
        panel = _review_arc_ripple(p,frequency,amplitude)
        g = DB._fit_curved_surrogate(panel)
        cache = DB._curved_gl_near_cache(panel,g)
        c = (0.3,0.7)
        _,_,n,_ = DB.curved_frame(panel,c...)
        y = panel.lmap(c...)
        for rule in (cache.smooth,cache.fine), sign in (-1,1)
            q = size(rule.u,1)
            cutoff = 1.001*(1.2sinh(-log(4e-14)/(2q-p+1))*cache.root.scale)^2
            lo,hi = 0.0,16g.diameter
            for _ in 1:52
                h = (lo+hi)/2
                x = y .+ (sign*h).*n
                if DB._curved_gl_batch_distance2(cache.root,DB._CurvedCoeff(x)) > cutoff
                    hi = h
                else
                    lo = h
                end
            end
            x = y .+ (sign*hi).*n
            target = DB._CurvedGLNearTarget(g,cache,x,n)
            low,high = _review_arc_rows(panel,x,n,44),_review_arc_rows(panel,x,n,56)
            rows = zeros(p^2,1)
            for (i,key) in enumerate((:sl,:dt))
                @test _near_review_l1(low[i],high[i]) <= 2e-13
                DB._curved_gl_near_rows!(rows,g,cache,[target],Val(key))
                @test _near_review_l1(vec(rows),high[i]) <= 1e-12
            end
        end
    end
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

@testset "Double-layer strip windows follow the nearby dyadic boundaries" begin
    DB = DielectricBIE
    @test DB._curved_gl_close_interval(0.0,32) == (0.0,1/32)
    @test DB._curved_gl_close_interval(0.42,32) == (13/32,14/32)
    @test DB._curved_gl_close_interval(0.5,32) == (15/32,17/32)
    @test DB._curved_gl_close_interval(1.0,32) == (31/32,1.0)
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

@testset "Physical close targets use the original chart foot" begin
    DB = DielectricBIE
    function chart(u,v)
        λ = log(oftype(u,6))
        s = exp(λ*(0.5-u))
        return ((exp(λ/2)-s)/λ,(v-0.5)/s+inv(2exp(λ/2)),zero(u))
    end
    function tangents(u,v)
        λ = log(oftype(u,6))
        s = exp(λ*(0.5-u))
        return (s,λ*(v-0.5)/s,zero(u)),(zero(u),inv(s),zero(u))
    end
    rule = DB.gl_tensor_rule(12)
    z,w = gausslegendre(6)
    u = vcat((1 .+ z)./4,(3 .+ z)./4)
    density = DB.TensorRule1D(u,zeros(length(u)),[(0.0,0.5),(0.5,1.0)],z,w,
        Matrix(Diagonal(u.^(1/3))),-1/3)
    anchor = (0.0,-Float64(inv(2sqrt(big(6.0)))),0.0)
    n = _near_review_unit((0.3,-0.5,0.81))
    for (ru,kind,make_cache) in ((rule,:gl,DB._curved_gl_near_cache),
                                  (density,:edge,DB._curved_gcq_near_cache))
        panel = CurvedPanel(anchor,chart,ru,rule;dmap=tangents,kind)
        g = DB._fit_curved_surrogate(panel)
        cache = make_cache(panel,g)
        x = (0.0,0.0,1e-5g.diameter)
        hi,lo = DB._curved_gl_near_local_position(g,x,nothing)
        previous = DB._curved_gl_near_physical_target(g,hi,lo,n)
        target = DB._CurvedGLNearTarget(g,cache,x,n)
        foot = chart(BigFloat.(target.c)...)
        exact = Tuple(Float64.(BigFloat.(hi) .+ BigFloat.(lo) .- foot))
        @test target.c == previous.c
        @test target.w == exact
        @test !isequal(target.w,previous.w)
        distant = DB._CurvedGLNearTarget(g,cache,(0.0,0.0,10g.diameter),n)
        @test !distant.chart_anchored && DB._curved_gl_near_anchor_ready(distant)
    end
    float_chart(u::Float64,v::Float64) = chart(u,v)
    panel = CurvedPanel(anchor,float_chart,rule,rule;dmap=tangents)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_near_cache(panel,g)
    x = (0.0,0.0,1e-5g.diameter)
    hi,lo = DB._curved_gl_near_local_position(g,x,nothing)
    target = DB._CurvedGLNearTarget(g,cache,x,n)
    expected = DB._curved_exact_target(panel,target.c,hi,n,Val(false);xlow=lo)
    @test target.w == expected.w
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
    store = DB._curved_gl_rule_store(panel,g)
    cache = DB._curved_gl_near_cache(panel,g;box_order=16,max_depth=6,rule_store=store)
    @test pointer(cache.smooth_scratch.values) == pointer(cache.fine_scratch.values)
    @test cache.smooth_scratch.moment === cache.fine_scratch.moment
    @test size(cache.smooth_scratch.values,1) == size(cache.smooth.u,1)
    @test size(cache.fine_scratch.values,1) == size(cache.fine.u,1)
    x = (1.04,0.5,0.03)
    target = DB._CurvedGLNearTarget(g,cache,x,(0.,0.,1.))
    @test !target.check_foot
    rows = zeros(length(panel.points),1)
    tiers = fill(:unset,1)
    DB._curved_gl_near_rows!(rows,g,cache,[target],Val(:dt);tiers)
    @test only(tiers) === :boxes
    ref = _near_review_flat_reference(x[1:2],x[3],(0.,1.,0.))
    @test sum(rows) ≈ ref rtol=1e-12
    certificates, rules = length(store.admission),length(store.boxes)
    @test certificates > 0 && rules > 0
    second = DB._curved_gl_near_cache(panel,g;box_order=16,max_depth=6,rule_store=store)
    replay = similar(rows)
    DB._curved_gl_near_rows!(replay,g,second,[target],Val(:dt);tiers)
    @test only(tiers) === :boxes
    @test reinterpret(UInt64,vec(replay)) == reinterpret(UInt64,vec(rows))
    @test (length(store.admission),length(store.boxes)) == (certificates,rules)
    admissions(state) = Dict(box.bounds => box.admission for page in state.boxes.pages if page !== nothing
                             for box in page if box !== nothing && box.admission !== nothing)
    first_admissions,second_admissions = admissions(cache),admissions(second)
    @test keys(first_admissions) == keys(second_admissions)
    @test all(b -> first_admissions[b] === second_admissions[b],keys(first_admissions))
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

# Whole-panel cutoff fixtures and an independent exact-chart tensor rule.
_review_map(::Val{:rect4}, u, v) = (4u,v,zero(u))
_review_map(::Val{:quarter_cylinder}, u, v) =
    (cospi((u-0.5)/2),sinpi((u-0.5)/2),v)
_review_map(::Val{:sphere_face}, u, v) = _review_sphere(2u,2v)
_review_map(::Val{:measure_ripple}, u, v) = (u,v,2e-4sin(24u))
function _review_map(::Val{:chebyshev_ripple}, u, v)
    x = 2u-1
    previous, value = one(x), x
    for _ in 2:24
        previous, value = value, muladd(2x,value,-previous)
    end
    return (u,v,3.4e-7*(value-1))
end

function _whole_panel_reference_data(panel, order)
    z,w = gausslegendre(order)
    z,w = (z .+ 1)./2,w./2
    nodes = panel.ru.x
    p = length(nodes)
    weights = [inv(prod(nodes[j]-nodes[k] for k in 1:p if k != j)) for j in 1:p]
    basis = zeros(order,p)
    for (i,u) in enumerate(z)
        _review_cardinal!(view(basis,i,:),nodes,weights,u)
    end
    points = [(panel.anchor .+ panel.lmap(u,v)) for v in z, u in z]
    measure = [begin
                   yu,yv = panel.dmap(z[j],z[i])
                   (w[i]*w[j]/(4π))*norm(_review_cross(yu,yv))
               end for i in eachindex(z), j in eachindex(z)]
    return (;points,measure,basis)
end

function _whole_panel_reference_row(data,x,n,kernel)
    values = map(data.points,data.measure) do point,weight
        d = x .- point
        r2 = dot(d,d)
        sl = weight/sqrt(r2)
        return kernel === :dt ? sl*dot(n,d)/r2 : sl
    end
    return vec(transpose(data.basis)*values*data.basis)
end

function _whole_panel_cutoff_point(cache, g, x, n, cutoff)
    dist2(y) = DielectricBIE._curved_gl_batch_distance2(
        cache.root,DielectricBIE._CurvedCoeff(y .- g.anchor))
    lo,hi = 0.0,max(g.diameter,sqrt(cutoff))
    while dist2(x .+ hi.*n) <= cutoff
        hi *= 2
    end
    for _ in 1:52
        m = (lo+hi)/2
        if dist2(x .+ m.*n) <= cutoff
            lo = m
        else
            hi = m
        end
    end
    return x .+ hi.*n
end

function _whole_panel_cutoff_errors(panel,g,cache,low,high,selection,limit)
    DB = DielectricBIE
    p = length(panel.ru.x)
    center = panel.anchor .+ panel.lmap(0.5,0.5)
    rows = zeros(p^2,3)
    tiers = fill(:unset,3)
    worst,increment = 0.0,0.0
    actual_tiers = Symbol[]
    for c in ((0.5,0.5),(0.0,0.0),(1.0,1.0),(0.0,0.5),(0.2,0.8))
        apex = panel.anchor .+ panel.lmap(c...)
        _,_,normal,_,_ = _near_review_frame(panel,c)
        for sign in (-1,1)
            x = _whole_panel_cutoff_point(cache,g,apex,sign.*normal,1.001limit*cache.root.scale^2)
            separation = _near_review_unit(x .- center)
            axis = abs(separation[3]) < 0.9 ? (0.,0.,1.) : (1.,0.,0.)
            perpendicular = _near_review_unit(_review_cross(separation,axis))
            normals = (separation,perpendicular,_near_review_unit((0.3,-0.5,0.81)))
            targets = [DB._CurvedGLNearTarget(g,cache,x,n) for n in normals]
            for kernel in (:sl,:dt)
                DB._curved_gl_near_rows!(rows,g,cache,targets,Val(kernel);tiers)
                push!(actual_tiers,first(tiers))
                # The single layer is independent of the target normal.
                for j in 1:(kernel === :dt ? 3 : 1)
                    l = _whole_panel_reference_row(low,x,normals[j],kernel)
                    r = _whole_panel_reference_row(high,x,normals[j],kernel)
                    worst = max(worst,_near_review_l1(view(rows,:,j),r))
                    increment = max(increment,_near_review_l1(l,r))
                end
            end
        end
    end
    expected = selection === :off || all(==(selection),actual_tiers)
    return (;worst,increment,expected)
end

@testset "GL whole-panel cutoff rows on exact charts" begin
    DB = DielectricBIE
    for kind in (:rect4,:cylinder4,:small_sphere,:small_torus,:quarter_cylinder,:sphere_face),
        p in (8,12,16,20)
        @testset "$kind at p=$p" begin
            panel = _review_panel(DB,Val(kind),p)
            g = DB._fit_curved_surrogate(panel)
            cache = DB._curved_gl_near_cache(panel,g)
            if kind === :rect4
                @test all(isfinite,cache.limits)
            elseif kind in (:small_sphere,:small_torus)
                @test all(ellipse -> all(d -> isfinite(d.margin2),ellipse.directions),
                          cache.whole_admission)
            elseif kind in (:quarter_cylinder,:sphere_face)
                @test cache.limits == (Inf,Inf)
            end
            low = _whole_panel_reference_data(panel,48)
            high = _whole_panel_reference_data(panel,62)
            for (side,label,rule) in ((1,:smooth,cache.smooth),(2,:fine,cache.fine))
                q = size(rule.u,1)
                legacy = (1.2sinh(-log(1e-11)/(2q-p+1)))^2
                corrected = (1.2sinh(-log(4e-14)/(2q-p+1)))^2
                if isfinite(cache.limits[side])
                    corrected = cache.limits[side]
                end
                selection = isfinite(cache.limits[side]) ? label : :off
                levs = ((legacy,:off),(corrected,selection))
                for (level,selection) in levs
                    check = _whole_panel_cutoff_errors(panel,g,cache,low,high,selection,level)
                    @test check.increment <= 2e-13
                    @test check.worst <= 1e-12
                    @test check.expected
                end
            end
        end
    end
end

@testset "GL root box uses the whole-panel kernel tolerance" begin
    DB = DielectricBIE
    p,q = 8,12
    panel = _review_panel(DB,Val(:rect4),p)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_near_cache(panel,g;smooth_order=q,fine_order=q,box_order=q)
    # Isolate the box route from the independently tested higher whole rules.
    empty!(cache.higher_whole)
    low = _whole_panel_reference_data(panel,48)
    high = _whole_panel_reference_data(panel,62)
    legacy = (1.2sinh(-log(1e-11)/(2q-p+1)))^2
    check = _whole_panel_cutoff_errors(panel,g,cache,low,high,:boxes,legacy)
    @test check.expected
    @test check.worst <= 1e-12
end

@testset "GL whole-panel admission checks the chart measure" begin
    DB = DielectricBIE
    for p in (8,12,16,20)
        panel = _review_panel(DB,Val(:sphere_face),p)
        g = DB._fit_curved_surrogate(panel)
        cache = DB._curved_gl_near_cache(panel,g)
        q = size(cache.fine.u,1)
        ref = _whole_panel_reference_data(panel,q+10)
        area = transpose(ref.basis)*ref.measure*ref.basis
        error = _near_review_l1(DB._curved_gl_batch_area(cache.fine),area)
        @test error <= 2e-14 || isinf(cache.limits[2])
    end

    # Mild tangent variation leaves this fixture eligible for the kernel
    # estimate, but its speed has higher frequencies than its tangents.
    panel = _review_panel(DB,Val(:measure_ripple),8)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_near_cache(panel,g)
    a,b,c = cache.hessian
    yu,yv = DB._curved_surrogate_tangents(g,(0.5,0.5))
    @test max((a+b)/(2norm(yu)),(b+c)/(2norm(yv))) < 0.3
    q = size(cache.fine.u,1)
    ref = _whole_panel_reference_data(panel,q+10)
    area = transpose(ref.basis)*ref.measure*ref.basis
    @test _near_review_l1(DB._curved_gl_batch_area(cache.fine),area) > 2e-14
    @test cache.limits == (Inf,Inf)

    panel = _review_panel(DB,Val(:chebyshev_ripple),8)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_near_cache(panel,g)
    x, n = (0.5,0.5,50.0), (0.0,0.0,1.0)
    target = DB._CurvedGLNearTarget(g,cache,x,n)
    rows = zeros(64,1)
    DB._curved_gl_near_rows!(rows,g,cache,[target],Val(:sl))
    low = _whole_panel_reference_row(_whole_panel_reference_data(panel,48),x,n,:sl)
    high = _whole_panel_reference_row(_whole_panel_reference_data(panel,62),x,n,:sl)
    @test _near_review_l1(low,high) <= 2e-13
    @test any(cache.rejected_boxes)
    @test _near_review_l1(vec(rows),high) <= 1e-12

    cache = DB._curved_gl_near_cache(panel,g;box_order=5,max_depth=2)
    target = DB._CurvedGLNearTarget(g,cache,x,n)
    @test !target.check_foot
    tiers = [:unset]
    DB._curved_gl_near_rows!(rows,g,cache,[target],Val(:sl);tiers)
    @test only(tiers) === :local
    @test _near_review_l1(vec(rows),high) <= 1e-12

    panel = _review_panel(DB,Val(:sphere_face),8)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_near_cache(panel,g;max_depth=0)
    c = (0.5,0.5)
    _,_,normal,_,_ = _near_review_frame(panel,c)
    x = panel.anchor .+ panel.lmap(c...) .+ 10 .* normal
    @test !DB._CurvedGLNearTarget(g,cache,x,normal).check_foot
    low = _whole_panel_reference_data(panel,48)
    high = _whole_panel_reference_data(panel,62)
    q = size(cache.smooth.u,1)
    legacy = (1.2sinh(-log(1e-11)/(2q-8+1)))^2
    check = _whole_panel_cutoff_errors(panel,g,cache,low,high,:local,legacy)
    @test check.expected
    @test check.worst <= 1e-12
end

@testset "GL groups their box rules without changing target order" begin
    gl = DB.gl_tensor_rule(12)
    P = DB.CurvedPanel((0.,0.,0.),(u,v)->(u,v,0.12u*v),gl,gl;kind=:face)
    g = DB._fit_curved_surrogate(P)
    cache = DB._curved_gl_near_cache(P,g;group_boxes=true)
    scalar = DB._curved_gl_near_cache(P,g;group_boxes=false)
    xyz = [(0.24+0.013i,0.13+0.02j,h) for (i,j,h) in
           ((i,j,h) for i in 1:12 for j in 1:3 for h in (-0.13,0.08,0.14))]
    targets = [DB._CurvedGLNearTarget(g,cache,x,(0.,0.,1.)) for x in xyz]
    grouped = zeros(length(P.points),length(targets))
    reference = similar(grouped)
    tiers = fill(:unset,length(targets))
    ref_tiers = similar(tiers)
    for kernel in (Val(:sl),Val(:dt))
        DB._curved_gl_near_rows!(reference,g,scalar,targets,kernel;tiers=ref_tiers)
        DB._curved_gl_near_rows!(grouped,g,cache,targets,kernel;tiers)
        @test cache.box_batch[] !== nothing
        @test :boxes in tiers
        @test tiers == ref_tiers
        @test reinterpret(UInt64,grouped) == reinterpret(UInt64,reference)
    end
end
@testset "Certified GL window widths, orders and strip refinement caps" begin
    DB = DielectricBIE
    λ = log(6.0)
    chart(u,v) = begin
        a = exp(λ*(0.5-u))
        y = (v-0.5)/a
        ((exp(λ/2)-a)/λ,sin(y),cos(y)-1)
    end
    p = 12
    rule = DB.gl_tensor_rule(p)
    panel = DB.CurvedPanel((0.0,0.0,0.0),chart,rule,rule)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_near_cache(panel,g)
    c = (0.996875,0.471875)
    _, _, n, _ = DB.curved_frame(panel,c...)
    point = DB._CurvedCoeff(chart(c...)) + (1.9e-3*g.diameter)*DB._CurvedCoeff(n)
    sep = normalize(point - DB._CurvedCoeff(chart(0.5,0.5)))
    axis = abs(sep[3]) < 0.9 ? DB._CurvedCoeff(0,0,1) : DB._CurvedCoeff(1,0,0)
    targets = DB._CurvedGLNearTarget[]
    c2 = (0.996875,0.484375)
    _, _, n2, _ = DB.curved_frame(panel,c2...)
    for normal in (Tuple(sep),Tuple(normalize(cross(sep,axis))),Tuple(normalize(DB._CurvedCoeff(0.3,-0.5,0.81))))
        t = DB._CurvedGLNearTarget(c,(1.9e-3*g.diameter).*n,normal)
        push!(targets,t,DB._CurvedGLNearTarget(c2,(-1e-4*g.diameter).*n2,normal))
        x = DB._CurvedCoeff(DB._curved_surrogate_value(g,c)) + DB._CurvedCoeff(t.w)
        nt = DB._CurvedCoeff(normal)
        d2 = DB._curved_gl_batch_distance2(cache.root,x)
        w3,w5 = (30/32,1.0,14/32,17/32),(29/32,1.0,13/32,18/32)
        window3,window5 = zeros(p^2),zeros(p^2)
        args = (cache,x,nt,t,Val(:dt),d2)
        before = DB._curved_gl_strip_stats(cache)
        process_before = DB._curved_gl_strip_stats()
        @test DB._curved_gl_batch_close!(window3,args...,w3) === :close
        @test DB._curved_gl_batch_close!(window5,args...,w5) === :close
        @test sum(abs,window3-window5) <= 2.5e-13sum(abs,window3)
        @test DB._curved_gl_strip_stats(cache) == before

        exterior = zeros(p^2)
        DB._curved_gl_batch_walk!(exterior,cache,cache.root,1,0,x,nt,t,Val(:dt),d2,w5)
        fill!(window5,0)
        @test DB._curved_gl_batch_close!(window5,args...,w5;max_levels=0) === :fallback
        @test window5 == exterior
        @test DB._curved_gl_strip_stats(cache).close_strip_caps == before.close_strip_caps + 1
        whole = similar(window5)
        DB._curved_gl_near_row!(whole,g,cache.work,t,Val(:dt))
        DB._curved_gl_near_row!(window5,g,cache.work,t,Val(:dt))
        @test whole == window5
        @test DB._curved_gl_strip_stats(cache).whole_strip_caps == before.whole_strip_caps

        fill!(window5,0)
        DB._curved_gl_near_certified_strips!(window5,g,cache.work,t,Val(:dt);max_levels=0)
        @test all(isfinite,window5)
        @test DB._curved_gl_strip_stats(cache).whole_strip_caps == before.whole_strip_caps + 1
        @test DB._curved_gl_strip_stats() == (whole_strip_caps=process_before.whole_strip_caps+1,
                                               close_strip_caps=process_before.close_strip_caps+1)
        # Keep the gate's process counts for unforced exits only.
        Threads.atomic_add!(DB._CURVED_GL_WHOLE_STRIP_CAPS,-1)
        Threads.atomic_add!(DB._CURVED_GL_CLOSE_STRIP_CAPS,-1)
    end
    rows = zeros(p^2,length(targets))
    tiers = fill(:unset,length(targets))
    DB._curved_gl_near_rows!(rows,g,cache,targets,Val(:dt);tiers)
    @test all(==(:close),tiers)
    replay = similar(rows)
    replay_tiers = similar(tiers)
    fresh = DB._curved_gl_near_cache(panel,g)
    for i in reverse(eachindex(targets))
        ids = i:i
        DB._curved_gl_near_rows!(view(replay,:,ids),g,fresh,view(targets,ids),Val(:dt);tiers=view(replay_tiers,ids))
    end
    @test reinterpret(UInt64,rows) == reinterpret(UInt64,replay)
    @test tiers == replay_tiers
end

@testset "A rejected GL boundary window retries the wider row" begin
    DB = DielectricBIE
    # On this elongated cap the near tiles outside the narrow window
    # are too close to pass admission at depth seven.
    chart(u,v) = (u,sin(v/4),cos(v/4)-1)
    rule = DB.gl_tensor_rule(12)
    panel = DB.CurvedPanel((0.0,0.0,0.0),chart,rule,rule)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_near_cache(panel,g;max_depth=7)
    c = (1.0,0.19)
    _,_,normal,_ = DB.curved_frame(panel,c...)
    target = DB._CurvedGLNearTarget(c,(-1e-6*g.diameter).*normal,normal)
    x = DB._CurvedCoeff(DB._curved_surrogate_value(g,c))+DB._CurvedCoeff(target.w)
    n = DB._CurvedCoeff(normal)
    distance = DB._curved_gl_batch_distance2(cache.root,x)
    args = (cache,x,n,target,Val(:dt),distance)
    trial,wide = zeros(length(panel.points)),zeros(length(panel.points))
    before = DB._curved_gl_close_window_retries()
    @test DB._curved_gl_batch_close!(trial,args...) === :close
    @test DB._curved_gl_batch_close!(wide,args...,DB._curved_gl_close_bounds(target,Val(:dt))) === :close
    @test trial == wide
    @test DB._curved_gl_close_window_retries(cache) == 1
    @test DB._curved_gl_close_window_retries() == before+1

    # Exercise both the batched complement and the counted wider retry.
    # Interleave regular boxes so the window belongs to the target index.
    ordinary = DB._CurvedGLNearTarget(g,cache,(0.7,0.07,0.12),(0.0,0.0,1.0))
    targets = repeat([target,target,ordinary],11)
    scalar_cache = DB._curved_gl_near_cache(panel,g;max_depth=7,group_boxes=false)
    grouped = zeros(length(panel.points),length(targets))
    scalar = similar(grouped)
    tiers = fill(:unset,length(targets))
    expected = similar(tiers)
    DB._curved_gl_near_rows!(scalar,g,scalar_cache,targets,Val(:dt);tiers=expected)
    DB._curved_gl_near_rows!(grouped,g,cache,targets,Val(:dt);tiers)
    @test cache.box_batch[] !== nothing
    @test count(==(:close),tiers) == 22
    @test tiers == expected
    @test isequal(grouped,scalar)
    @test DB._curved_gl_close_window_retries(cache) == 1 + DB._curved_gl_close_window_retries(scalar_cache)
end

@testset "Lifted p8 cubic sphere uses a checked interior window" begin
    DB = DielectricBIE
    warp(t) = t+0.95t*(1-t)*(2t-1)
    function chart(u,v)
        x,y = warp(u)/8-1,warp(v)/8-1
        return (x,y,one(u))./sqrt(x*x+y*y+1)
    end
    anchor = chart(0.0,0.0)
    rule = DB.gl_tensor_rule(8)
    panel = CurvedPanel(anchor,(u,v)->chart(u,v).-anchor,rule,rule)
    g = DB._fit_curved_surrogate(panel)
    @test g.lifted_curvature
    cache = DB._curved_gl_near_cache(panel,g)
    c = (0.21,0.83)
    lifted_normal = chart(big.(c)...)
    n = Float64.(lifted_normal)
    w = Float64.((big(1e-5)*g.diameter).*lifted_normal)
    t = DB._CurvedGLNearTarget(c,w,n)
    physical = panel.lmap(big.(c)...).+big.(w)
    hi = Float64.(physical)
    lo = Float64.(physical.-big.(hi))
    rows = zeros(length(panel.points),1)
    tiers = [:unset]
    ref = similar(vec(rows))
    exact = DB._CurvedGLExactWork(panel)
    retries = DB._curved_gl_close_window_retries(cache)
    caps = DB._curved_gl_strip_stats(cache)
    for kernel in (Val(:sl),Val(:dt))
        DB._curved_gl_near_rows!(rows,g,cache,[t],kernel;tiers)
        @test only(tiers) === :close
        DB._curved_gl_exact_near_row!(ref,panel,exact,c,hi,n,kernel;xlow=lo)
        @test sum(abs,vec(rows).-ref) <= 1e-12sum(abs,ref)
    end
    @test DB._curved_gl_close_window_retries(cache) == retries
    @test DB._curved_gl_strip_stats(cache) == caps
end

@testset "A recovered GL strip trial counts only a retry" begin
    DB = DielectricBIE
    λ = log(9.0)
    grade(s) = expm1(λ*s)/expm1(λ)
    chart(u,v) = (θ = grade(u); (sin(θ),grade(v),cos(θ)-1))
    rule = DB.gl_tensor_rule(12)
    panel = DB.CurvedPanel((0.0,0.0,0.0),chart,rule,rule)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_near_cache(panel,g)
    c = (1.0,0.5)
    _,_,normal,_ = DB.curved_frame(panel,c...)
    kernel = Val(:dt)
    target = DB._CurvedGLNearTarget(c,(1e-3*g.diameter).*normal,normal)
    x = DB._CurvedCoeff(DB._curved_surrogate_value(g,c))+DB._CurvedCoeff(target.w)
    n = DB._CurvedCoeff(normal)
    distance = DB._curved_gl_batch_distance2(cache.root,x)
    narrow = DB._curved_gl_close_bounds(target,kernel,6)
    wide = DB._curved_gl_close_bounds(target,kernel)
    row = zeros(length(panel.points))
    @test DB._curved_gl_batch_walk!(row,cache,cache.root,1,0,x,n,target,kernel,distance,narrow) !== :fallback

    args = (cache,x,n,target,kernel,distance)
    fill!(row,0)
    expected = similar(row)
    fill!(expected,0)
    @test DB._curved_gl_batch_close!(expected,args...,wide) === :close
    process_caps = DB._curved_gl_strip_stats()
    stream_caps = DB._curved_gl_strip_stats(cache)
    retries = DB._curved_gl_close_window_retries()
    @test DB._curved_gl_batch_close!(row,args...;trial_levels=0) === :close
    @test reinterpret(UInt64,row) == reinterpret(UInt64,expected)
    @test DB._curved_gl_strip_stats() == process_caps
    @test DB._curved_gl_strip_stats(cache) == stream_caps
    @test DB._curved_gl_close_window_retries() == retries+1
    @test DB._curved_gl_close_window_retries(cache) == 1
end
