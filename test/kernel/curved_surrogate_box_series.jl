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
