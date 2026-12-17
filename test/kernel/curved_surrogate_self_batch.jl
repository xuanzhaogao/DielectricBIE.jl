function _self_batch_allocations(rows, s, w, kernel)
    DielectricBIE._curved_gl_self_rows!(rows, s, w, kernel)
    return @allocated DielectricBIE._curved_gl_self_rows!(rows, s, w, kernel)
end

function _self_batch_cache_allocations(rows, cache, kernel)
    DielectricBIE._curved_gl_self_rows!(rows, cache, kernel)
    return @allocated DielectricBIE._curved_gl_self_rows!(rows, cache, kernel)
end

@testset "Per-node GL self rows report the source of nonfinite output" begin
    DB = DielectricBIE
    panel = DB.CurvedPanel((1.0,2.0,3.0),(u,v)->(u,v,0.01u^2),DB.gl_tensor_rule(4),DB.gl_tensor_rule(4))
    g = DB._fit_curved_surrogate(panel)
    stencils = DB._curved_gl_self_stencils(panel,g,DB._curved_gl_self_radial(4,20))
    work = DB._CurvedGLSelfWorkspace(stencils)
    stencils.normals[1] = (NaN,0.0,1.0)
    message = r"nonfinite row for panel at \(1\.0, 2\.0, 3\.0\), first node"
    @test_throws message DB._curved_gl_self_row!(zeros(16),stencils,work,1,Val(:dt))
    @test_throws message DB._curved_gl_self_rows!(zeros(16,16),stencils,work,Val(:dt))
    cache = DB._CurvedGLSelfBatchCache(stencils,work,nothing)
    @test_throws message DB._curved_gl_self_rows!(zeros(16,16),cache,Val(:dt))
end

@testset "GL self stream reuses slices across polynomial degrees" begin
    DB = DielectricBIE
    p = 12
    rule = DB.gl_tensor_rule(p)
    radial = DB._curved_gl_self_radial(p,p+DB._CURVED_GL_SELF_RADIAL_PADDING)
    lease = DB._CurvedGLSelfScratch()
    nodes = [p^2,p+2,1]
    rows = zeros(p^2,length(nodes))
    reference = similar(rows)
    for degree in (7,2,7)
        chart(u,v) = (u,v,0.09u^degree+0.07v^degree)
        panel = DB.CurvedPanel((0.0,0.0,0.0),chart,rule,rule)
        g = DB._fit_curved_surrogate(panel)
        direct = DB._curved_gl_self_panel_slices(g,radial,nothing)
        batched = DB._curved_gl_self_panel_slices(g,radial,lease;contract=true)
        for (a,b) in zip(direct,batched)
            active = 1:a.rows
            @test view(b.step,active,:) ≈ a.step rtol=32eps(Float64)
            @test view(b.remainder,active,:) ≈ a.remainder rtol=32eps(Float64)
        end
        for kernel in (Val(:dt),Val(:sl))
            DB._curved_gl_self_rows!(rows,panel,g,radial,lease,nodes,kernel)
            DB._curved_gl_self_rows!(reference,panel,g,radial,DB._CurvedGLSelfScratch(),nodes,kernel)
            @test isequal(rows,reference)
        end
        fallback = DB._curved_gl_self_batch_cache(panel,g,radial,lease;embedded=false)
        independent = DB._curved_gl_self_batch_cache(panel,g,radial,nothing;embedded=false)
        DB._curved_gl_self_gauss_rows!(rows,fallback,Val(:dt),nothing,nodes)
        DB._curved_gl_self_gauss_rows!(reference,independent,Val(:dt),nothing,nodes)
        @test isequal(rows,reference)
    end
end

@testset "Cached curved GL own-node measures" begin
    DB = DielectricBIE
    @test isdefined(DB, :_curved_gl_self_batch_cache)
    if isdefined(DB, :_curved_gl_self_batch_cache)
        p = 12
        kind = Val(:small_sphere)
        P = _review_panel(DB, kind, p)
        g = DB._fit_curved_surrogate(P)
        cache = DB._curved_gl_self_batch_cache(P, g)
        @test cache.embedded !== nothing
        rows = zeros(p^2, p^2)
        for (i, k) in enumerate((Val(:sl), Val(:dt)))
            @test _self_batch_cache_allocations(rows, cache, k) == 0
            if cache.embedded !== nothing
                @test count(!, cache.embedded.rejected) > 0
            end
            for j in (1, p, p^2-p+1, p^2, 6p+7)
                ref = _review_reference(kind, P, j, 36)[i]
                @test sum(abs, rows[:,j] .- ref) <= 1e-12sum(abs, ref)
            end
        end
    end
end

@testset "Curved GL self batch falls back on skew curvature" begin
    DB = DielectricBIE
    p = 8
    kind = Val(:skew)
    P = _review_panel(DB, kind, p)
    g = DB._fit_curved_surrogate(P)
    @test DB._curved_gl_self_batch_radial_order(P,g) == p + DB._CURVED_GL_SELF_RADIAL_PADDING
    cache = DB._curved_gl_self_batch_cache(P,g)
    rows = zeros(p^2,p^2)
    DB._curved_gl_self_rows!(rows,cache,Val(:dt))
    for j in (1,p,p^2-p+1,p^2)
        ref = _review_reference(kind,P,j,36)[2]
        @test sum(abs,rows[:,j] .- ref) <= 1e-12sum(abs,ref)
    end
end

for (kind, a) in ((:grep45, 0.45), (:grep6, 0.6))
    @eval begin
        function _review_map(::Val{$(QuoteNode(kind))}, u, v)
            warp(t) = t + $a*t*(1-t)
            return _review_map(Val(:small_sphere), warp(u), warp(v))
        end

        function _review_displacement(::Val{$(QuoteNode(kind))}, c, delta, n)
            warped_c = c .+ $a .* c .* (1 .- c)
            warped_delta = delta .* (1 .+ $a .* (1 .- 2 .* c .- delta))
            return _review_displacement(Val(:small_sphere), warped_c, warped_delta, n)
        end
    end
end

@testset "Curved GL self batch on nonuniform spherical charts" begin
    DB = DielectricBIE
    for p in (8,12), kind in (Val(:grep45),Val(:grep6))
        @testset "p=$p $kind" begin
            P = _review_panel(DB,kind,p)
            g = DB._fit_curved_surrogate(P)
            @test g !== nothing
            cache = DB._curved_gl_self_batch_cache(P,g)
            rows = ntuple(_ -> zeros(p^2,p^2),2)
            for (i,kernel) in enumerate((Val(:sl),Val(:dt)))
                DB._curved_gl_self_rows!(rows[i],cache,kernel)
            end
            targets = p == 8 && kind isa Val{:grep6} ? (1:p^2) : (1,p,p^2-p+1,p^2)
            for j in targets
                lo = _review_reference(kind,P,j,32)
                hi = _review_reference(kind,P,j,44)
                for i in eachindex(rows)
                    scale = sum(abs,hi[i])
                    @test sum(abs,hi[i].-lo[i]) <= 2e-13scale
                    @test sum(abs,view(rows[i],:,j).-hi[i]) <= 1e-12scale
                end
            end
            if p == 8 && kind isa Val{:grep6}
                low = DB._curved_gl_self_radial(p,p+6)
                checked = DB._curved_gl_self_batch_cache(P,g,low)
                @test length(checked.stencils.radial.nodes) == p + DB._CURVED_GL_SELF_RADIAL_PADDING
            end
        end
    end
end

_review_p1_warp(t) = t - 0.7sinpi(2t)/(2π)

_review_map(::Val{:gsinv1_7}, u, v) = _review_map(Val(:small_sphere), _review_p1_warp(u), v)

function _review_displacement(::Val{:gsinv1_7}, (u,v), (du,dv), n)
    warped_du = du - 0.7cospi(2u+du)*sinpi(du)/π
    return _review_displacement(Val(:small_sphere), (_review_p1_warp(u),v), (warped_du,dv), n)
end

@testset "Curved GL self checks radial convergence on edge-dense charts" begin
    DB = DielectricBIE
    p = 16
    kind = Val(:gsinv1_7)
    panel = _review_panel(DB, kind, p)
    g = DB._fit_curved_surrogate(panel)
    radial = DB._curved_gl_self_radial(p, p + DB._CURVED_GL_SELF_RADIAL_PADDING)
    # The assembly path supplies a shared starting radial table.
    cache = DB._curved_gl_self_batch_cache(panel, g, radial)
    @test cache.stencils.radial === radial
    rows = ntuple(_ -> zeros(p^2,p^2), 2)
    for (row,kernel) in zip(rows, (Val(:sl), Val(:dt)))
        DB._curved_gl_self_rows!(row, cache, kernel)
    end
    @test length(cache.convergence.refinements) >= 2
    for node in (1, 2, p^2)
        low = _review_reference(kind, panel, node, 40)
        ref = _review_reference(kind, panel, node, 52)
        for i in eachindex(rows)
            scale = sum(abs, ref[i])
            @test sum(abs, low[i] .- ref[i]) <= 2e-13scale
            @test sum(abs, view(rows[i],:,node) .- ref[i]) <= 1e-12scale
        end
    end
end

@testset "Curved GL own-node batches" begin
    DB = DielectricBIE
    @test isdefined(DB, :_curved_gl_self_rows!)
    if isdefined(DB, :_curved_gl_self_rows!)
        p = 4
        kind = Val(:small_sphere)
        P = _review_panel(DB, kind, p)
        g = DB._fit_curved_surrogate(P)
        s = DB._curved_gl_self_stencils(P, g)
        w = DB._CurvedGLSelfWorkspace(s)
        rows = zeros(p^2, p^2)
        for (i, k) in enumerate((Val(:sl), Val(:dt)))
            @test _self_batch_allocations(rows, s, w, k) == 0
            for j in 1:p^2
                ref = _review_reference(kind, P, j, 32)[i]
                @test sum(abs, rows[:,j] .- ref) <= 1e-12sum(abs, ref)
            end
        end
        @test_throws DimensionMismatch DB._curved_gl_self_rows!(zeros(p^2, p^2-1), s, w, Val(:sl))
        @test_throws DimensionMismatch DB._curved_gl_self_rows!(zeros(p^2-1, p^2), s, w, Val(:sl))
    end
end

_review_angular_warp(t) = t + 0.9sinpi(2t)/(2π)
_review_map(::Val{:gsin9thin}, u, v) =
    _review_map(Val(:small_sphere), _review_angular_warp(u), 0.2 * _review_angular_warp(v))

function _review_displacement(::Val{:gsin9thin}, (u,v), (du,dv), n)
    warp_delta(t, d) = d + 0.9cospi(2t+d)*sinpi(d)/π
    return _review_displacement(Val(:small_sphere),
                                (_review_angular_warp(u), 0.2 * _review_angular_warp(v)),
                                (warp_delta(u,du), 0.2warp_delta(v,dv)), n)
end

@testset "Curved GL self checks angular convergence on a thin warped chart" begin
    DB = DielectricBIE
    kind = Val(:gsin9thin)
    panel = _review_panel(DB, kind, 12)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gl_self_batch_cache(panel, g)
    n = length(panel.points)
    rows = (zeros(n,n), zeros(n,n))
    for (row,kernel) in zip(rows, (Val(:sl),Val(:dt)))
        DB._curved_gl_self_rows!(row, cache, kernel)
    end
    for node in (101, 113)
        low = _review_reference(kind, panel, node, 56)
        ref = _review_reference(kind, panel, node, 72)
        for (i,kernel) in enumerate((Val(:sl),Val(:dt)))
            scale = sum(abs, ref[i])
            @test sum(abs, low[i] .- ref[i]) <= 2e-13scale
            @test sum(abs, view(rows[i],:,node) .- ref[i]) <= 1e-12scale
            fallback = zeros(n)
            DB._curved_gl_self_fallback!(fallback, cache.convergence, cache.stencils, cache.work, node, kernel)
            @test sum(abs, fallback .- ref[i]) <= 1e-12scale
        end
    end
end

@testset "GL self stream workspace reuses source tables" begin
    DB = DielectricBIE
    scratch = DB._CurvedGLSelfScratch()
    kinds = (Val(:small_sphere), Val(:skew), Val(:cylinder4))
    panels = map(kind -> _review_panel(DB, kind, 8), kinds)
    maps = map(DB._fit_curved_surrogate, panels)
    radial = DB._curved_gl_self_radial(8, 24)
    function check_source(slot, kernel)
        panel, g = panels[slot], maps[slot]
        n = length(panel.points)
        rows = zeros(n, n)
        reference = similar(rows)
        cache = DB._curved_gl_self_batch_cache(panel, g, radial)
        DB._curved_gl_self_rows!(reference, cache, kernel)
        DB._curved_gl_self_rows!(rows, panel, g, radial, scratch, kernel)
        @test reinterpret(UInt64, vec(rows)) == reinterpret(UInt64, vec(reference))
        return nothing
    end
    for i in (1, 2, 3, 2, 1, 3), kernel in (Val(:sl), Val(:dt))
        check_source(i, kernel)
    end
    panel, g = first(panels), first(maps)
    explicit = DB._curved_gl_self_radial(8, copy(radial.nodes), copy(radial.weights))
    short = DB._curved_gl_self_radial(8, 14)
    for table in (short, explicit)
        cache = DB._curved_gl_self_batch_cache(panel, g, table)
        @test cache.embedded === nothing
        rows, reference = zeros(64, 64), zeros(64, 64)
        for kernel in (Val(:sl), Val(:dt))
            DB._curved_gl_self_rows!(reference, cache, kernel)
            DB._curved_gl_self_rows!(rows, panel, g, table, scratch, kernel)
            @test reinterpret(UInt64, vec(rows)) == reinterpret(UInt64, vec(reference))
        end
    end
end

struct _ReviewTiltedSelfQuad
    amplitude::Float64
end

function _review_map(chart::_ReviewTiltedSelfQuad, u, v)
    x, y = u + 0.3u*v, v - 0.2u*v
    return (x, y, 0.3x + 0.2y + chart.amplitude*u*(1-u)*v*(1-v))
end

function _review_displacement(chart::_ReviewTiltedSelfQuad, (u,v), (du,dv), n)
    uv_step = muladd(u, dv, v*du) + du*dv
    dx, dy = muladd(0.3, uv_step, du), muladd(-0.2, uv_step, dv)
    U, V = u*(1-u), v*(1-v)
    dU, dV = du*(1-2u-du), dv*(1-2v-dv)
    dz = 0.3dx + 0.2dy + chart.amplitude*(dU*V + U*dV + dU*dV)
    bump_remainder = dU*dV - du^2*V - dv^2*U
    nd = (0.3n[1] - 0.2n[2] + 0.05n[3])*du*dv + n[3]*chart.amplitude*bump_remainder
    return (dx,dy,dz), -nd
end

@testset "Weak normal GL self rows use a checked local frame" begin
    DB = DielectricBIE
    p = 12
    kind = _ReviewTiltedSelfQuad(1e-4)
    panel = _review_panel(DB,kind,p)
    g = DB._fit_curved_surrogate(panel)
    nodes = [1,12,49,76,109,144]
    radial = DB._curved_gl_self_radial(p,DB._curved_gl_self_batch_radial_order(panel,g))
    rows = zeros(p^2,length(nodes))
    before = DB._curved_gl_self_original_chart_rows()
    local_before = DB._curved_gl_self_local_frame_rows()
    DB._curved_gl_self_rows!(rows,panel,g,radial,DB._CurvedGLSelfScratch(),nodes,Val(:dt))
    @test DB._curved_gl_self_original_chart_rows() == before
    @test DB._curved_gl_self_local_frame_rows() ==
        (rows=local_before.rows+length(nodes),rejected=local_before.rejected,planar=local_before.planar)
    for (column,node) in enumerate(nodes)
        reference = _review_reference(kind,panel,node,40)[2]
        @test sum(abs,view(rows,:,column)-reference) <= 1e-12sum(abs,reference)
    end

    # A 9:1 reparametrization introduces large in-plane second derivatives
    # into the weak normal action when the fit is made in world coordinates.
    q = Matrix(qr([0.3 -0.8 0.52; 0.9 0.2 -0.39; -0.31 0.57 0.76]).Q)
    map = (u,v) -> begin
        λ = log(9.0)
        w = expm1(λ*u)/expm1(one(u)*λ)
        x, y, z = w + 0.3w*v, v - 0.2w*v, 1e-4w*(1-w)*v*(1-v)
        ntuple(i -> q[i,1]*x + q[i,2]*y + q[i,3]*z,3)
    end
    rule = DB.gl_tensor_rule(p)
    graded = DB.CurvedPanel((0.0,0.0,0.0),map,rule,rule)
    fit = DB._fit_curved_surrogate(graded)
    warm = DB._curved_gl_self_radial(p,DB._curved_gl_self_batch_radial_order(graded,fit))
    scratch = DB._CurvedGLSelfScratch()
    dest = zeros(p^2,1)
    reference = zeros(p^2)
    node = 36
    DB._curved_gl_exact_self_row!(reference,graded,node,Val(:dt))
    before = DB._curved_gl_self_original_chart_rows()
    local_before = DB._curved_gl_self_local_frame_rows()
    DB._curved_gl_self_rows!(dest,graded,fit,warm,scratch,[node],Val(:dt))
    @test sum(abs,vec(dest)-reference) <= 1e-12sum(abs,reference)
    gauss = DB._curved_gl_self_batch_cache(graded,fit,warm,scratch;embedded=false)
    DB._curved_gl_self_gauss_rows!(dest,gauss,Val(:dt),nothing,[node])
    @test sum(abs,vec(dest)-reference) <= 1e-12sum(abs,reference)
    @test DB._curved_gl_self_original_chart_rows() == before
    @test DB._curved_gl_self_local_frame_rows() == (rows=local_before.rows+2,rejected=local_before.rejected,planar=local_before.planar)
end

@testset "Curved GL self on a tilted non-affine plane" begin
    DB = DielectricBIE
    kind = _ReviewTiltedSelfQuad(0.0)
    for p in (8,12,16)
        panel = _review_panel(DB, kind, p)
        g = DB._fit_curved_surrogate(panel)
        cache = DB._curved_gl_self_batch_cache(panel, g)
        sl, dt = zeros(p^2,p^2), zeros(p^2,p^2)
        DB._curved_gl_self_rows!(sl, cache, Val(:sl))
        DB._curved_gl_self_rows!(dt, cache, Val(:dt))
        @test DB._curved_gl_chart_is_planar(panel.lmap)
        @test iszero(dt)
        for j in (1,p^2)
            ref = _review_reference(kind, panel, j, 40)[1]
            @test sum(abs, view(sl,:,j) .- ref) <= 1e-12sum(abs, ref)
        end
    end
end

@testset "Weak GL self rows on Float64-only and lifted planar charts" begin
    DB = DielectricBIE
    p = 12
    rule = DB.gl_tensor_rule(p)
    nodes = [1,36,77,p^2]
    kernel = Val(:dt)
    chart = _ReviewTiltedSelfQuad(5e-4)
    function float64_chart(u,v)
        u isa Union{BigFloat,DB._CurvedChartPolynomial} && error("Float64-only chart")
        return _review_map(chart,u,v)
    end
    panel = DB.CurvedPanel((0.0,0.0,0.0),float64_chart,rule,rule)
    g = DB._fit_curved_surrogate(panel)
    radial = DB._curved_gl_self_radial(p,DB._curved_gl_self_batch_radial_order(panel,g))
    rows = zeros(p^2,length(nodes))
    before = DB._curved_gl_self_weak_routes()
    exact_before = DB._curved_gl_self_original_chart_rows()
    DB._curved_gl_self_rows!(rows,panel,g,radial,DB._CurvedGLSelfScratch(),nodes,kernel)
    @test all(0 < sum(abs,row) <= 1e-3 for row in eachcol(rows))
    @test DB._curved_gl_self_weak_routes().input_limited == before.input_limited+length(nodes)
    reference_panel = _review_panel(DB,chart,p)
    for (column,node) in enumerate(nodes)
        reference = _review_reference(chart,reference_panel,node,40)[2]
        @test sum(abs,view(rows,:,column)-reference) <= 1e-12sum(abs,reference)
    end

    q = Matrix(qr([0.3 -0.8 0.52; 0.9 0.2 -0.39; -0.31 0.57 0.76]).Q)
    for height in ((x,y) -> muladd(x,0.3,y),(x,y) -> π*x)
        tilted(u,v) = begin
            x,y = u+0.3u*v,v-0.2u*v
            z = height(x,y)
            ntuple(i -> q[i,1]*x+q[i,2]*y+q[i,3]*z,3)
        end
        panel = DB.CurvedPanel((0.0,0.0,0.0),tilted,rule,rule)
        g = DB._fit_curved_surrogate(panel)
        @test !DB._curved_gl_chart_is_planar(tilted,g)
        before = DB._curved_gl_self_weak_routes()
        DB._curved_gl_self_rows!(rows,panel,g,radial,DB._CurvedGLSelfScratch(),nodes,kernel)
        @test all(iszero,rows)
        @test DB._curved_gl_self_weak_routes().absolute_zero == before.absolute_zero+length(nodes)
    end
    @test DB._curved_gl_self_original_chart_rows() == exact_before
end

@testset "Weak GL self on planar polar and graded charts" begin
    DB = DielectricBIE
    p = 12
    rule = DB.gl_tensor_rule(p)
    q = Matrix(qr([0.3 -0.8 0.52; 0.9 0.2 -0.39; -0.31 0.57 0.76]).Q)
    rotate(x,y,z) = ntuple(i -> q[i,1]*x+q[i,2]*y+q[i,3]*z,3)
    polar(u,v) = rotate((0.5+0.5v)*cos(π*u),(0.5+0.5v)*sin(π*u),zero(u))
    function graded(u,v)
        w = expm1(log(9.0)*u)/expm1(log(9.0))
        x,y = w+0.3w*v,v-0.2w*v
        return rotate(x,y,muladd(x,0.3,y))
    end
    for chart in (polar,graded)
        panel = DB.CurvedPanel((0.0,0.0,0.0),chart,rule,rule)
        fit = DB._fit_curved_surrogate(panel)
        @test !DB._curved_gl_chart_is_planar(chart,fit)
        local_panel = DB._curved_gl_self_local_panel(panel)
        fine = DB._curved_gl_self_local_fit(local_panel,28,fit.diameter)
        @test isinf(DB._curved_gl_self_zero_bound(local_panel,fine))
        radial = DB._curved_gl_self_radial(p,DB._curved_gl_self_batch_radial_order(panel,fit))
        rows = zeros(p^2,p^2)
        before = DB._curved_gl_self_weak_routes()
        original = DB._curved_gl_self_original_chart_rows()
        DB._curved_gl_self_rows!(rows,panel,fit,radial,DB._CurvedGLSelfScratch(),axes(rows,2),Val(:dt))
        @test iszero(rows)
        after = DB._curved_gl_self_weak_routes()
        @test after.absolute_zero == before.absolute_zero+p^2
        @test after.numerical_zero == before.numerical_zero+p^2
        @test after.analytic_zero == before.analytic_zero
        @test after.direct_zero == before.direct_zero
        @test DB._curved_gl_self_original_chart_rows() == original
    end
    @test !DB._curved_gl_chart_is_planar((u,v) -> (u,v,u/0.0))
end

@testset "Weak GL self analytic certificate and rejected rows" begin
    DB = DielectricBIE
    p = 12
    rule = DB.gl_tensor_rule(p)
    c,s = cos(0.7),sin(0.7)
    a,b = cos(1.1),sin(1.1)
    rotate(x,y,z) = (c*x-s*y,a*(s*x+c*y)-b*z,b*(s*x+c*y)+a*z)
    bilinear(u,v) = (u+0.3u*v,v-0.2u*v)
    nodes = [1,66,144]
    rows = zeros(p^2,length(nodes))
    for (amplitude,wave) in ((0.0,20),(1e-13,20),(1e-14,20),(1e-15,20),(1e-16,20),(1e-13,48),(1e-15,92))
        function chart(u,v)
            x,y = bilinear(u,v)
            z = iszero(amplitude) ? muladd(x,0.3,y) : amplitude*sin(wave*u)*sin(wave*v)
            return rotate(x,y,z)
        end
        panel = DB.CurvedPanel((0.0,0.0,0.0),chart,rule,rule)
        fit = DB._fit_curved_surrogate(panel)
        radial = DB._curved_gl_self_radial(p,DB._curved_gl_self_batch_radial_order(panel,fit))
        before = DB._curved_gl_self_weak_routes()
        original = DB._curved_gl_self_original_chart_rows().rows
        rejected = DB._curved_gl_self_local_frame_rows().rejected
        DB._curved_gl_self_rows!(rows,panel,fit,radial,DB._CurvedGLSelfScratch(),nodes,Val(:dt))
        after = DB._curved_gl_self_weak_routes()
        if iszero(amplitude)
            @test iszero(rows)
            @test after.analytic_zero == before.analytic_zero+length(nodes)
            @test DB._curved_gl_self_original_chart_rows().rows == original
            @test DB._curved_gl_self_local_frame_rows().rejected == rejected
        else
            @test all(row -> sum(abs,row) > 0,eachcol(rows))
            @test after.absolute_zero == before.absolute_zero
            @test after.refined == before.refined+length(nodes)
            @test DB._curved_gl_self_original_chart_rows().rows == original
            @test DB._curved_gl_self_local_frame_rows().rejected == rejected+length(nodes)
            # Refine the original-chart quadrature beyond its small-action floor.
            target = DB._curved_gl_exact_self_target(panel,nodes[1])
            triangles = DB._curved_gl_exact_triangles(panel,target)
            work = DB._CurvedGLExactWork(panel)
            reference = zeros(p^2)
            confirmation = similar(reference)
            coarse,fine = wave == 20 ? ((44,28,1,1),(56,36,2,2)) :
                          wave == 48 ? ((60,40,2,2),(80,56,4,4)) :
                                       ((76,56,2,2),(96,72,4,4))
            DB._curved_gl_exact_integrate!(reference,panel,target,triangles,work,Val(:dt),coarse...)
            DB._curved_gl_exact_integrate!(confirmation,panel,target,triangles,work,Val(:dt),fine...)
            scale = sum(abs,confirmation)
            @test sum(abs,reference-confirmation) <= 1e-13scale
            @test sum(abs,view(rows,:,1)-confirmation) <= 1e-12scale
        end
    end
end

@testset "Curved GL self keeps the action of small nonzero bumps" begin
    DB = DielectricBIE
    p = 8
    for amplitude in (1e-6,1e-8)
        kind = _ReviewTiltedSelfQuad(amplitude)
        panel = _review_panel(DB, kind, p)
        g = DB._fit_curved_surrogate(panel)
        cache = DB._curved_gl_self_batch_cache(panel, g)
        dt = zeros(p^2,p^2)
        DB._curved_gl_self_rows!(dt, cache, Val(:dt))
        @test maximum(abs,dt) > 1e-3amplitude
        for j in (1,p^2÷2,p^2)
            sl_ref, dt_ref = _review_reference(kind, panel, j, 40)
            scale = sum(abs,sl_ref)/g.diameter
            @test sum(abs, view(dt,:,j) .- dt_ref) <= 1e-15scale
        end
    end
end

@testset "Curved GL self resolves roundoff on a rotated flare" begin
    DB = DielectricBIE
    rotation = Matrix(qr([0.3 -0.8 0.52; 0.9 0.2 -0.39; -0.31 0.57 0.76]).Q)
    function flare(u, v)
        λ = oftype(u, log(6.0))
        x = (exp(λ/2) - exp(λ*(0.5-u)))/λ
        y = (v-0.5)*exp(-λ*(0.5-u))
        return ntuple(i -> rotation[i,1]*x + rotation[i,2]*y, 3)
    end
    local_map(u,v) = flare(u,v) .- flare(zero(u),zero(v))
    for (p,node) in ((12,136),(16,253))
        rule = DB.gl_tensor_rule(p)
        panel = DB.CurvedPanel(flare(0.0,0.0), local_map, rule, rule)
        g = DB._fit_curved_surrogate(panel)
        g === nothing && (g = DB._fit_curved_surrogate(panel; method=:tangents))
        cache = DB._curved_gl_self_batch_cache(panel, g)
        rows = zeros(p^2,p^2)
        DB._curved_gl_self_rows!(rows, cache, Val(:sl))
        scale = sum(abs, view(rows,:,node))/g.diameter
        DB._curved_gl_self_rows!(rows, cache, Val(:dt))
        @test sum(abs, view(rows,:,node)) <= 1e-15scale
    end
end

@testset "GL self streams write mapped target columns" begin
    DB = DielectricBIE
    p = 8
    n = p^2
    radial = DB._curved_gl_self_radial(p, p + DB._CURVED_GL_SELF_RADIAL_PADDING)
    explicit = DB._curved_gl_self_radial(p, copy(radial.nodes), copy(radial.weights))
    sphere = _review_panel(DB, Val(:small_sphere), p)
    plane = _review_panel(DB, _ReviewTiltedSelfQuad(0.0), p)
    scratch = DB._CurvedGLSelfScratch()
    targets = Int32[n, 7, 42, 7, 1]
    for (panel, table) in ((sphere, radial), (sphere, explicit), (plane, radial))
        g = DB._fit_curved_surrogate(panel)
        cache = DB._curved_gl_self_batch_cache(panel, g, table)
        @test (cache.embedded !== nothing) == (table !== explicit)
        full = zeros(n, n)
        for kernel in (Val(:sl), Val(:dt))
            original_chart_before = DB._curved_gl_self_original_chart_rows().rows
            local_before = DB._curved_gl_self_local_frame_rows()
            DB._curved_gl_self_rows!(full, cache, kernel)
            if table === radial && panel === sphere
                @test count(cache.embedded.rejected) < n
            elseif panel === plane && kernel === Val(:dt)
                @test (DB._curved_gl_self_original_chart_rows().rows-original_chart_before +
                       DB._curved_gl_self_local_frame_rows().planar-local_before.planar) > 0
            end
            # The backing block includes other target rows and columns.
            # Transposing its view presents the cardinal-major destination.
            parent = fill(NaN, 2length(targets), n + 2)
            dest = transpose(view(parent, 2:2:size(parent, 1), 2:n+1))
            for nodes in (targets, view(targets, length(targets):-1:1))
                @test DB._curved_gl_self_rows!(dest, panel, g, table, scratch, nodes, kernel) === dest
                @test reinterpret(UInt64, vec(collect(dest))) == reinterpret(UInt64, vec(full[:, nodes]))
            end
            @test all(isnan, view(parent, 1:2:size(parent, 1), :))
            @test all(isnan, view(parent, :, [1, n+2]))
        end
    end

    g = DB._fit_curved_surrogate(sphere)
    dest = fill(NaN, n, 2)
    kernel = Val(:sl)
    @test_throws DimensionMismatch DB._curved_gl_self_rows!(dest, sphere, g, radial, scratch, 1:1, kernel)
    @test_throws DimensionMismatch DB._curved_gl_self_rows!(view(dest, 1:n-1, :), sphere, g, radial, scratch, 1:2, kernel)
    @test_throws BoundsError DB._curved_gl_self_rows!(dest, sphere, g, radial, scratch, [1, 0], kernel)
    @test_throws BoundsError DB._curved_gl_self_rows!(dest, sphere, g, radial, scratch, [1, n+1], kernel)
    @test all(isnan, dest)
    empty_dest = view(dest, :, 1:0)
    @test DB._curved_gl_self_rows!(empty_dest, sphere, g, radial, scratch, 1:0, kernel) === empty_dest
end

@testset "Interpolated GL self keeps both row checks and mapped bits" begin
    DB = DielectricBIE
    p = 12
    n = p^2
    kind = Val(:small_sphere)
    panel = _review_panel(DB,kind,p)
    g = DB._fit_curved_surrogate(panel)
    radial = DB._curved_gl_self_radial(p,p+DB._CURVED_GL_SELF_RADIAL_PADDING)
    cache = DB._curved_gl_self_batch_cache(panel,g,radial)
    trial = cache.interpolated
    @test trial !== nothing
    @test cache.reduced !== nothing
    @test length(cache.reduced.stencils.radial.nodes)+5 == length(trial.stencils.radial.nodes)
    @test trial.angular_weights === cache.embedded.angular_weights
    @test length(trial.stencils.radial.nodes) < length(cache.embedded.stencils.radial.nodes)
    rows = zeros(n,n)
    nodes = Int32[n,19,87,19,1]
    dest = transpose(zeros(length(nodes),n))
    rules = DB._CurvedGLSelfRuleStore()
    leases = ntuple(_ -> DB._CurvedGLSelfScratch(;rule_store=rules),2)
    tasks = map(leases) do lease
        Threads.@spawn (DB._curved_gl_self_embedded_radial(p,16,lease),
                        DB._curved_gl_self_radial_transfer(p,17,13,lease))
    end
    @test fetch(tasks[1]) === fetch(tasks[2])
    @test leases[1].slices !== leases[2].slices
    angle_tasks = map(leases) do lease
        Threads.@spawn begin
            plan = DB._curved_gl_self_embedded_cache(panel,g,lease;stream=true)
            DB._curved_gl_self_embedded_angular_column!(plan,1,(panel.ru.x[1],panel.rv.x[1]))
            plan
        end
    end
    plans = fetch.(angle_tasks)
    @test plans[1].angular_weights[1] === plans[2].angular_weights[1]
    @test plans[1].stencils.angular[1].basis !== plans[2].stencils.angular[1].basis
    scratch = first(leases)
    for (k,kernel) in enumerate((Val(:sl),Val(:dt)))
        DB._curved_gl_self_rows!(rows,cache,kernel)
        @test count(trial.rejected) < n
        DB._curved_gl_self_rows!(dest,panel,g,radial,scratch,nodes,kernel)
        @test reinterpret(UInt64,vec(collect(dest))) == reinterpret(UInt64,vec(rows[:,nodes]))
        for node in unique(nodes)
            reference = _review_reference(kind,panel,node,40)[k]
            @test sum(abs,view(rows,:,node).-reference) <= 1e-12sum(abs,reference)
        end
    end
    # A Float64-only chart bypasses the symbolic plane proof and
    # exercises both retries on an exactly zero Dᵀ row.
    rule = DB.gl_tensor_rule(p)
    map64(u::Float64,v::Float64) = (u,v,0.0)
    tangents64(u,v) = ((1.0,0.0,0.0),(0.0,1.0,0.0))
    plane = DB.CurvedPanel((0.0,0.0,0.0),map64,rule,rule;dmap=tangents64)
    flat = DB._fit_curved_surrogate(plane)
    prior = DB._curved_gl_self_rule_retries(scratch)
    process_prior = DB._curved_gl_self_rule_retries()
    DB._curved_gl_self_rows!(dest,plane,flat,radial,scratch,nodes,Val(:dt))
    @test all(iszero,dest)
    @test DB._curved_gl_self_rule_retries(scratch) ==
        (reduced=prior.reduced+length(nodes),
         interpolated=prior.interpolated+length(nodes),embedded=prior.embedded+length(nodes))
    @test DB._curved_gl_self_rule_retries() ==
        (reduced=process_prior.reduced+length(nodes),
         interpolated=process_prior.interpolated+length(nodes),embedded=process_prior.embedded+length(nodes))

    reused_plan = DB._curved_gl_self_stream_plan(plane,flat,radial,scratch)
    DB._curved_gl_self_stream_rows!(dest,reused_plan,nodes,Val(:dt))
    @test reused_plan.refresh
    reference = similar(dest)
    DB._curved_gl_self_rows!(reference,plane,flat,radial,DB._CurvedGLSelfScratch(),nodes,Val(:sl))
    DB._curved_gl_self_stream_rows!(dest,reused_plan,nodes,Val(:sl))
    @test isequal(dest,reference)
end

@testset "Direct exact-chart GL self and off-panel rows" begin
    DB = DielectricBIE
    p = 8
    n = p^2
    kind = Val(:small_sphere)
    sphere = _review_panel(DB, kind, p; flip=true)
    ids = [n, 1]
    rows = zeros(n, length(ids))
    for (k,kernel) in enumerate((Val(:sl),Val(:dt)))
        @test DB._curved_gl_exact_self_rows!(rows,sphere,ids,kernel) === rows
        for (column,node) in enumerate(ids)
            reference = _review_reference(kind,sphere,node,40)[k]
            @test sum(abs,view(rows,:,column).-reference) <= 1e-12sum(abs,reference)
        end
    end
    rule = DB.gl_tensor_rule(p)
    map(u::Float64,v::Float64) = (u,v,0.0)
    tangents(u,v) = ((1.0,0.0,0.0),(0.0,1.0,0.0))
    plane = DB.CurvedPanel((0.0,0.0,0.0),map,rule,rule;dmap=tangents)
    row = zeros(n)
    DB._curved_gl_exact_self_row!(row,plane,1,Val(:dt))
    @test all(iszero,row)
    h = 1e-3
    DB._curved_gl_exact_near_row!(row,plane,(0.5,0.5,h),(0.0,0.0,1.0),Val(:dt))
    solid_angle = atan(0.25/(h*sqrt(0.5+h^2)))/π
    @test sum(row) ≈ solid_angle rtol=1e-12
end

@testset "Placed exact GL near rows reuse work" begin
    DB = DielectricBIE
    rule = DB.gl_tensor_rule(8)
    tangents(u::Float64,v::Float64) = ((1.0,0.0,0.0),(0.0,1.0,0.0))
    plane = DB.CurvedPanel((0.0,0.0,0.0),(u,v) -> (u,v,zero(u)),rule,rule;dmap=tangents)
    work = DB._CurvedGLExactWork(plane)
    row,reference = zeros(length(plane.points)),zeros(length(plane.points))
    normal = (0.0,0.0,1.0)
    for (c,h) in (((0.5,0.5),1e-3),((0.3,0.6),-0.04))
        x,xlow = (c...,0.0),(0.0,0.0,h)
        u,v,_ = DB._curved_closest(plane,x .+ xlow)
        DB._curved_gl_exact_near_row!(reference,plane,x,normal,Val(:dt);xlow)
        @test DB._curved_gl_exact_near_row!(row,plane,work,(u,v),x,normal,Val(:dt);xlow) === row
        @test isequal(row,reference)
        @test sign(sum(row)) == sign(h)
        repairs = DB._curved_exact_foot_repairs()
        DB._curved_gl_exact_near_row!(row,plane,work,(u+1e-2,v),x,normal,Val(:dt);xlow)
        @test isequal(row,reference)
        @test DB._curved_exact_foot_repairs() == repairs+1
    end
    for (x,foot) in (((-0.04,0.6,1e-3),(0.0,0.6)),((1.05,1.02,-1e-3),(1.0,1.0)))
        repairs = DB._curved_exact_foot_repairs()
        target = DB._curved_exact_near_target(plane,foot,x,normal,(0.0,0.0,0.0))
        @test target.c == foot
        @test DB._curved_exact_foot_repairs() == repairs
    end
end

# Integrate in physical angle and axial coordinates, where the measure
# is dθ dz. The chord formula keeps the near-target displacement exact
# to relative precision without subtracting two cylindrical positions.
function displaced_cylinder_reference(gap,order,θ,axial,λ,nodes)
    ungrade(s) = log1p(s*expm1(λ))/λ
    q,w = DielectricBIE.gausslegendre(order)
    function axis(center)
        cuts = [0.0,-center,1-center]
        for sign in (-1,1), k in 0:24
            offset = sign*ldexp(gap,k)
            -center < offset < 1-center && push!(cuts,offset)
        end
        sort!(cuts)
        offsets = reduce(vcat,[(l+r)/2 .+ ((r-l)/2).*q for (l,r) in zip(cuts[1:end-1],cuts[2:end])])
        wt = reduce(vcat,[((r-l)/2).*w for (l,r) in zip(cuts[1:end-1],cuts[2:end])])
        u = ungrade.(center .+ offsets)
        modes = [prod((s-nodes[k])/(nodes[j]-nodes[k]) for k in eachindex(nodes) if k != j)
                 for s in u,j in eachindex(nodes)]
        return offsets,wt.*modes
    end
    δθ,weighted_u = axis(Float64(θ))
    δv,weighted_v = axis(Float64(axial))
    sl = zeros(length(δv),length(δθ))
    dt = similar(sl)
    for i in eachindex(δθ)
        chord = 4abs2(sin(δθ[i]/2))
        cross2 = gap^2+(1+gap)*chord
        numerator = gap+chord/2
        for j in eachindex(δv)
            r2 = cross2+δv[j]^2
            sl[j,i] = 1/(4π*sqrt(r2))
            dt[j,i] = sl[j,i]*numerator/r2
        end
    end
    project(values) = vec((weighted_v'*values)*weighted_u)
    return project(sl),project(dt)
end

@testset "Exact GL near rows repair a displaced foot on a graded cylinder" begin
    DB = DielectricBIE
    λ = log(9.0)
    grade(s) = expm1(λ*s)/expm1(typeof(s)(λ))
    curve(u,v) = (θ = grade(u); (sin(θ),grade(v),cos(θ)-1))
    rule = DB.gl_tensor_rule(12)
    panel = DB.CurvedPanel((0.0,0.0,0.0),curve,rule,rule)
    work = DB._CurvedGLExactWork(panel)
    foot = (0.13,0.81)
    foot_angle,axial = grade.(big.(foot))
    normal = Float64.((sin(foot_angle),zero(foot_angle),cos(foot_angle)))
    diameter = hypot(2sin(0.5),1.0)

    row = zeros(length(panel.points))
    for h in (1e-4,1e-6)
        gap = h*diameter
        position = ((1+big(gap))*sin(foot_angle),axial,(1+big(gap))*cos(foot_angle)-1)
        x = Float64.(position)
        xlow = Float64.(position.-big.(x))
        speeds = λ .* exp.(λ.*foot) ./ expm1(λ)
        displaced = foot .+ (100gap) .* (0.6,0.8) ./ speeds
        coarse = displaced_cylinder_reference(gap,20,foot_angle,axial,λ,rule.x)
        fine = displaced_cylinder_reference(gap,26,foot_angle,axial,λ,rule.x)
        # Independent physical-coordinate tensor integration of the Dᵀ row.
        expected_norm = h == 1e-4 ? 1.2912317387747025 : 1.3024903830431114
        @test isapprox(sum(abs,fine[2]),expected_norm;rtol=1e-10)
        for (i,kernel) in enumerate((Val(:sl),Val(:dt)))
            repairs = DB._curved_exact_foot_repairs()
            exits = DB._curved_gl_exact_composite_exits()
            DB._curved_gl_exact_near_row!(row,panel,work,displaced,x,normal,kernel;xlow)
            scale = sum(abs,fine[i])
            target = DB._curved_exact_near_target(panel,nothing,x,normal,xlow)
            @test maximum(abs,target.c .- foot) <= 4eps(Float64)
            @test isapprox(norm(target.w),gap;rtol=2e-13)
            @test sum(abs,coarse[i]-fine[i]) <= 2e-13scale
            @test sum(abs,row-fine[i]) <= 1e-12scale
            @test DB._curved_exact_foot_repairs() == repairs+1
            @test DB._curved_gl_exact_composite_exits() == exits
        end
    end
end


@testset "GL self retries a local-first node without repeating the local fit check" begin
    DB = DielectricBIE
    a = 0.0001160438728527675
    chart(u,v) = (u,v/4,a*sinpi(3u)*sinpi(v)+0.009v^2)
    rule = DB.gl_tensor_rule(12)
    panel = DB.CurvedPanel((0.0,0.0,0.0),chart,rule,rule)
    g = DB._fit_curved_surrogate(panel)
    radial = DB._curved_gl_self_radial(12,DB._curved_gl_self_batch_radial_order(panel,g))
    nodes = [3,4,124]
    rows = zeros(144,length(nodes))
    before = DB._curved_gl_self_local_frame_rows().rejected
    DB._curved_gl_self_rows!(rows,panel,g,radial,DB._CurvedGLSelfScratch(),nodes,Val(:dt))
    @test DB._curved_gl_self_local_frame_rows().rejected-before == length(nodes)
    @test all(row -> isfinite(sum(abs,row)) && sum(abs,row) > 1e-3,eachcol(rows))
    cache = DB._curved_gl_self_batch_cache(panel,g,radial)
    full = zeros(144,144)
    DB._curved_gl_self_rows!(full,cache,Val(:dt))
    @test isequal(rows,view(full,:,nodes))
end

@testset "Exact GL rows reject a nonstationary constrained repair" begin
    DB = DielectricBIE
    rule = DB.gl_tensor_rule(8)
    panel = DB.CurvedPanel((0.0,0.0,0.0),(u,v) -> (u+0.5v,v,zero(u)),rule,rule)
    # Clamping the unconstrained foot gives (0, 0.8). Minimizing
    # along the active edge gives (0, 0.72).
    x,n = (0.2,0.8,0.03),(0.0,0.0,1.0)
    foot = (0.0,0.95)
    scalar,stream = zeros(length(panel.points)),zeros(length(panel.points))
    work = DB._CurvedGLExactWork(panel)
    failures = DB._curved_exact_foot_repair_failures()
    repairs = DB._curved_exact_foot_repairs()
    exits = DB._curved_gl_exact_composite_exits()
    clamped(P,x) = (0.0,0.8,0.0)
    @test_throws "could not verify a stationary foot" DB._curved_gl_exact_near_row!(
        stream,panel,work,foot,x,n,Val(:sl);closest=clamped)
    @test all(iszero,stream)
    @test DB._curved_exact_foot_repairs() == repairs+1
    @test DB._curved_exact_foot_repair_failures() == failures+1
    DB._curved_gl_exact_near_row!(scalar,panel,work,(0.0,0.72),x,n,Val(:sl);closest=clamped)
    @test all(isfinite,scalar) && sum(abs,scalar) > 0
    @test DB._curved_exact_foot_repairs() == repairs+1
    @test DB._curved_exact_foot_repair_failures() == failures+1
    @test DB._curved_gl_exact_composite_exits() == exits

    u,v,_ = DB._curved_closest(panel,x)
    @test iszero(u) && v ≈ 0.72

    # Near the active edge there is no representable free coordinate
    # within the old relative-only stationarity allowance.
    c = (0.0,0.72)
    rounded = big(c[2])+big(eps(c[2]))/4
    for gap in (1e-10,1e-12)
        exact_x = (rounded/2-big(gap),rounded+big(gap)/2,big(gap)/10)
        hi = Float64.(exact_x)
        lo = Float64.(exact_x.-big.(hi))
        repaired = DB._curved_exact_near_target(panel,nothing,hi,n,lo)
        @test repaired.c[1] == 0
        @test abs(repaired.c[2]-rounded) <= 2eps(c[2])
    end
    biased(u::Float64,v::Float64) = (u+0.5v,v+2e-14,zero(u))
    biased(u,v) = (u+0.5v,v,zero(u))
    shifted = DB.CurvedPanel(panel.anchor,biased,rule,rule)
    near = (c[2]/2-1e-12,c[2]+0.5e-12,1e-13)
    u,v,_ = DB._curved_closest(shifted,near)
    first_foot = DB._curved_exact_target(shifted,(u,v),near,n,Val(false))
    @test !DB._curved_exact_foot_stationary(shifted,first_foot)
    polished = DB._curved_exact_near_target(shifted,nothing,near,n,(0.0,0.0,0.0))
    @test polished.c[1] == 0
    @test abs(polished.c[2]-c[2]) <= eps(c[2])
    for supplied in (nothing,foot)
        DB._curved_gl_exact_near_row!(stream,panel,work,supplied,x,n,Val(:sl))
        @test sum(abs,stream.-scalar) <= 1e-12sum(abs,scalar)
    end
    @test DB._curved_exact_foot_repairs() == repairs+2
    @test DB._curved_exact_foot_repair_failures() == failures+1
end
