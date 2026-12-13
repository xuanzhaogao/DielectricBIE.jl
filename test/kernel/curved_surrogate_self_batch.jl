function _self_batch_allocations(rows, s, w, kernel)
    DielectricBIE._curved_gl_self_rows!(rows, s, w, kernel)
    return @allocated DielectricBIE._curved_gl_self_rows!(rows, s, w, kernel)
end

function _self_batch_cache_allocations(rows, cache, kernel)
    DielectricBIE._curved_gl_self_rows!(rows, cache, kernel)
    return @allocated DielectricBIE._curved_gl_self_rows!(rows, cache, kernel)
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
        rows = zeros(p^2, p^2)
        for (i, k) in enumerate((Val(:sl), Val(:dt)))
            @test _self_batch_cache_allocations(rows, cache, k) == 0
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
        for i in eachindex(rows)
            scale = sum(abs, ref[i])
            @test sum(abs, low[i] .- ref[i]) <= 2e-13scale
            @test sum(abs, view(rows[i],:,node) .- ref[i]) <= 1e-12scale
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
end
