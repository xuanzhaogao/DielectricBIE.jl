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
