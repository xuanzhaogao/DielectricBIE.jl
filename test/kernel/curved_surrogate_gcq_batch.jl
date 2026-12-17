using Test, LinearAlgebra, DielectricBIE
import DielectricBIE as DB
using FastGaussQuadrature: gaussjacobi, gausslegendre

function gcq_smooth_allocations(rows,g,cache,targets,kernel)
    DB._curved_gcq_near_rows!(rows,g,cache,targets,kernel)
    return @allocated DB._curved_gcq_near_rows!(rows,g,cache,targets,kernel)
end

function graded_chart_anchor_allocations(map,c,hi,lo)
    DB._curved_near_dd_displacement(map,c,hi,lo)
    return @allocated DB._curved_near_dd_displacement(map,c,hi,lo)
end

@testset "Lifted graded chart keeps the compensated foot" begin
    function cap(u,v)
        y = 2v-1
        s = sqrt(1+y*y)
        angle = (2/3)*atan(s,u)
        r = sin(angle)
        return (r/s,r*y/s,cos(angle))
    end
    origin = (0.0,0.0)
    anchor = cap(origin...)
    map = DB._CurvedGradedLocalMap(cap,(u,v) -> (u/16,v/4),origin,anchor,true)
    hi,lo = (0.17,0.3,0.06),(2e-19,-1e-18,2e-20)
    for c in ((0.0,0.8),(0.9,1.0),(1.0,0.0),(0.5,0.3))
        ref = DB._curved_near_big_displacement(map,c,hi,lo)
        result = DB._curved_near_dd_displacement(map,c,hi,lo)
        @test result === ref
        @test iszero(graded_chart_anchor_allocations(map,c,hi,lo))
    end

    # The unsupported operation leaves the same BigFloat displacement
    # available to the caller. It does not substitute a rounded foot.
    unsupported(u,v) = (u,v,exp(u+v))
    high_map = DB._CurvedGradedLocalMap(unsupported,(u,v)->(u,v),origin,
                                      unsupported(origin...),true)
    c = (0.4,0.6)
    count = DB._curved_gcq_dd_anchor_fallbacks()
    @test DB._curved_near_dd_displacement(high_map,c,hi,lo) === nothing
    @test DB._curved_gcq_dd_anchor_fallbacks() == count+1
    @test all(isfinite,DB._curved_near_big_displacement(high_map,c,hi,lo))

    count = DB._curved_gl_float64_anchors()
    rounded(u::Float64,v::Float64) = (u,v,0.0)
    @test DB._curved_near_big_displacement(rounded,c,hi,lo) === hi .- (c...,0.0) .+ lo
    @test DB._curved_gl_float64_anchors() == count+1
end

@testset "Graded mesh and exact placement use the original patch" begin
    mesh = DB._precompile_sphere_mesh()
    panel = first(P for P in mesh.interface.panels if P.lmap isa DB._CurvedGradedLocalMap)
    chart = DB._curved_gl_self_direct_lift(panel.lmap)
    for c in ((1.0,0.5),(0.9,0.9),(0.002,0.5))
        physical = chart(big.(c)...)
        local_point = physical .- big.(panel.anchor)
        @test panel.lmap(big.(c)...) == local_point
        @test DB._norm3(panel.lmap(c...) .- Float64.(local_point)) <= 4eps(Float64)

        normal = Float64.(physical)
        x = local_point .+ big(1e-9).*physical
        hi = Float64.(x)
        lo = Float64.(x .- big.(hi))
        expected = (big.(hi) .- local_point) .+ big.(lo)
        target = DB._curved_exact_target(panel,c,hi,normal,Val(false);xlow=lo)
        @test target.w == expected
        @test DB._curved_exact_foot_stationary(panel,target)
        @test DB._curved_near_big_displacement(panel.lmap,c,hi,lo) === Float64.(expected)
        dd = DB._curved_near_dd_displacement(panel.lmap,c,hi,lo)
        @test DB._norm3(dd .- Float64.(expected)) <= 8eps(Float64)*DB._norm3(expected)
    end
end

@testset "Float64-only graded offsets stay within chart resolution" begin
    float64(u::Float64) = u
    float64(u::DB.ForwardDiff.Dual) = (float64(DB.ForwardDiff.value(u)); u)
    origin = (0.0,0.0)
    parameters = (u,v) -> (u,v)
    smooth(u,v) = (100+float64(u),float64(v),0.0)
    resolved = DB._CurvedGradedLocalMap(smooth,parameters,origin,smooth(origin...),true)
    @test resolved.lift === Val(:float)
    @test resolved(1e-15,0.3)[1] ≈ 1e-15 rtol=4eps(Float64)

    rippled(u,v) = (float64(u),float64(v),sin(100*float64(u)))
    underresolved = DB._CurvedGradedLocalMap(rippled,parameters,origin,rippled(origin...),true)
    @test underresolved(0.75,0.6) === rippled(0.75,0.6)
end

function weighted_flat_reference(c, h, pw, kernel)
    f(s) = begin
        # With u = s^3, u^pw du is 3s ds when pw = -1/3.
        u = s^3
        q = (u-c[1])^2 + h^2
        a, b = c[2], 1-c[2]
        weight = 3s^(3pw+2)/(4π)
        if kernel === :sl
            return weight*(asinh(a/sqrt(q)) + asinh(b/sqrt(q)))
        end
        return weight*(h/q)*(a/sqrt(q+a^2) + b/sqrt(q+b^2))
    end
    center = cbrt(c[1])
    δ = iszero(center) ? cbrt(abs(h)) : abs(h)/(3center^2)
    cuts = sort!(unique!([0.0,center,1.0,
        [clamp(center+s*2^k*δ,0.0,1.0) for k in 0:28 for s in (-1,1)]...]))
    z, w = gausslegendre(64)
    return sum(zip(cuts[1:end-1],cuts[2:end])) do (a,b)
        (b-a)/2*sum(w[i]*f((a+b)/2+(b-a)*z[i]/2) for i in eachindex(z))
    end
end

@testset "Centred GCQ boxes preserve grazing double-layer rows" begin
    function rotate(y,angle)
        T = typeof(angle)
        axis = (one(angle),T(2),T(3))./sqrt(T(14))
        s,c = sincos(angle)
        return c.*y .+ s.*Tuple(cross(collect(axis),collect(y))) .+
               ((1-c)*dot(axis,y)).*axis
    end
    cylinder(u,v) = (100sin((u-1//2)/100),v-1//2,200sin((u-1//2)/200)^2)
    chart(u,v) = rotate(cylinder(u,v),one(u))
    local_chart(u,v) = chart(u,v) .- chart(zero(u),zero(v))
    geometry = CurvedGeometry(lens_patches(1.0,π/3,π/3,4.0,4.0,1.0))
    mesh = curved_gcq_mesh(geometry;nlev=1,n_quad=12,tol=1e-6)
    template = first(P for P in mesh.interface.panels if !DB.is_gl_panel(P))
    anchor = chart(0.0,0.0)
    panel = DB.CurvedPanel(anchor,local_chart,template.ru,template.rv;kind=:edge)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gcq_near_cache(panel,g)
    u,v = big(0.37),big(1.02)
    target = Float64.(big.(anchor).+local_chart(u,v))
    s,c = sincos((u-1//2)/100)
    normal = Float64.(rotate((-s,zero(u),c),one(u)))
    t = DB._CurvedGLNearTarget(g,cache,target,normal)
    rows = zeros(length(panel.points),32)
    tiers = fill(:unset,32)
    DB._curved_gcq_near_rows!(rows,g,cache,fill(t,32),Val(:dt);tiers)
    @test all(==(:boxes),tiers)
    x = panel.lmap(big.(t.c)...) .+ big.(t.w)
    xhi = Float64.(x)
    xlo = Float64.(x .- big.(xhi))
    reference = zeros(length(panel.points))
    work = DB._CurvedGCQExactWork(panel)
    DB._curved_gcq_exact_near_row!(reference,panel,work,t.c,xhi,normal,Val(:dt);xlow=xlo)
    @test sum(abs,view(rows,:,1)-reference) <= 1e-12sum(abs,reference)
    scalar = similar(rows,length(panel.points),1)
    DB._curved_gcq_near_rows!(scalar,g,cache,[t],Val(:dt))
    @test isequal(vec(scalar),view(rows,:,1))

    far_foot = (0.37,0.5)
    far = local_chart(big.(far_foot)...).+(2big(g.diameter)).*big.(normal)
    for (physical,foot,expected) in ((local_chart(u,v),(0.37,1.0),:boxes),
                                     (far,far_foot,:smooth))
        high = Float64.(physical)
        low = Float64.(physical.-big.(high))
        w = (DB._CurvedCoeff(high)-cache.origin)+DB._CurvedCoeff(low)
        unplaced = DB._curved_gl_near_unplaced_target(w,normal,high,low)
        for kernel in (Val(:sl),Val(:dt))
            DB._curved_gcq_near_rows!(rows,g,cache,fill(unplaced,32),kernel;tiers)
            @test all(==(expected),tiers)
            DB._curved_gcq_near_rows!(scalar,g,cache,[unplaced],kernel)
            @test isequal(vec(scalar),view(rows,:,1))
            DB._curved_gcq_exact_near_row!(reference,panel,work,foot,high,normal,kernel;xlow=low)
            @test sum(abs,vec(scalar).-reference) <= 1e-12sum(abs,reference)
        end
    end

    physical = local_chart(big(0.37),1+big(0.0004))
    hi = Float64.(physical)
    lo = Float64.(physical.-big.(hi))
    w = (DB._CurvedCoeff(hi)-cache.origin)+DB._CurvedCoeff(lo)
    placed = DB._curved_gl_near_unplaced_target(w,normal,hi,lo)
    position_free = DB._CurvedGLNearTarget((0.0,0.0),w,normal;check_foot=false)
    for t in (placed,position_free)
        @test DB._curved_near_deferred_close(cache,t)
        target = DB._curved_gl_near_recover_anchor(cache,t)
        before = DB._curved_near_deferred_stats()
        DB._curved_gcq_near_rows!(scalar,g,cache,[t],Val(:dt))
        @test DB._curved_near_deferred_stats().reanchors == before.reanchors+1
        DB._curved_gcq_near_rows!(view(rows,:,1:1),g,cache,[target],Val(:dt))
        @test isequal(vec(scalar),view(rows,:,1))
    end
end

@testset "Certified exact-chart GCQ rows" begin
    z,w = gausslegendre(6)
    u = vcat((1 .+ z)./4,(3 .+ z)./4)
    segments = [(0.0,0.5),(0.5,1.0)]
    rv = DB.gl_tensor_rule(6)
    chart(s,t) = (s,t,zero(s))
    normal = (0.0,0.0,1.0)

    plain = DB.TensorRule1D(u,zeros(length(u)),segments,z,w,Matrix{Float64}(I,length(u),length(u)),0.0)
    own = DB.CurvedPanel((0.0,0.0,0.0),chart,plain,rv;kind=:edge)
    node = length(rv.x)+2
    c = (u[2],rv.x[2])
    row = zeros(length(own.points))
    DB._curved_gcq_exact_self_row!(row,own,node,Val(:sl))
    primitive(a,b) = a*asinh(b/a)+b*asinh(a/b)
    expected = sum(primitive(a,b) for a in (c[1],1-c[1]), b in (c[2],1-c[2]))/(4π)
    @test sum(row) ≈ expected rtol=1e-12
    DB._curved_gcq_exact_self_row!(row,own,node,Val(:dt))
    @test iszero(row)

    power = -1/3
    weighted = DB.TensorRule1D(u,zeros(length(u)),segments,z,w,Matrix(Diagonal(u.^(-power))),power)
    near = DB.CurvedPanel((0.0,0.0,0.0),chart,weighted,rv;kind=:edge)
    c,h = (0.02,0.41),0.07
    density = repeat(u.^power;inner=length(rv.x))
    for kernel in (:sl,:dt)
        DB._curved_gcq_exact_near_row!(row,near,(c...,h),normal,Val(kernel))
        @test dot(row,density) ≈ weighted_flat_reference(c,h,power,kernel) rtol=1e-12
    end
end

@testset "Graded exact GCQ chords" begin
    evaluations = Ref(0)
    function sphere(u,v)
        evaluations[] += 1
        radius = sqrt(1+u*u+v*v)
        return (1/radius,u/radius,v/radius)
    end
    parameter(u,v) = (u/2,v/2)
    anchor = (1.0,0.0,0.0)
    map = DB._CurvedGradedLocalMap(sphere,parameter,(0.0,0.0),anchor,true)
    rule = DB.gl_tensor_rule(4)
    panel = DB.CurvedPanel(anchor,map,rule,rule;kind=:edge)
    c,n = (0.35,0.27),sphere(parameter(0.35,0.27)...)
    own = DB._curved_exact_target(panel,c,nothing,n,Val(true))
    evaluation = DB._curved_gcq_exact_evaluation(panel,own)
    evaluations[] = 0
    offset = (0x1p-45,-0x1p-44)
    displacement,numerator = DB._curved_exact_displacement(panel,evaluation,offset,Val(:dt))
    @test evaluations[] == 1
    @test sum(abs2,displacement) > 0
    @test numerator ≈ sum(abs2,displacement)/2 rtol=5e-15

    hi = Float64.(own.x) .+ 1e-7 .* n
    lo = (0x1p-68,-0x1p-62,0x1p-61)
    near = DB._curved_exact_target(panel,c,hi,n,Val(false);xlow=lo)
    evaluation = DB._curved_gcq_exact_evaluation(panel,near)
    evaluations[] = 0
    displacement,numerator = DB._curved_exact_displacement(panel,evaluation,(0.0,0.0),Val(:dt))
    @test evaluations[] == 1
    @test displacement === Float64.(near.w)
    @test numerator === Float64(DB._dot3(near.n,near.w))

    # A row reuses its working limbs. Match the allocating operations
    # even when an internal caller changes the active MPFR precision.
    for prec in (128,precision(BigFloat)), rounding in (RoundNearest,RoundUp)
        setprecision(BigFloat,prec) do
            setrounding(BigFloat,rounding) do
                for delta in (offset,(0.003,-0.018),offset)
                    y = evaluation.chart((evaluation.c .+ delta)...)
                    chord = evaluation.w .- (y .- evaluation.origin)
                    for kernel in (Val(:sl),Val(:dt))
                        nd = kernel === Val(:dt) ? Float64(DB._dot3(evaluation.n,chord)) : 0.0
                        @test DB._curved_exact_displacement(panel,evaluation,delta,kernel) ===
                              (Float64.(chord),nd)
                    end
                end
            end
        end
    end

    common = DB._curved_gcq_exact_rectangles(panel,c,1e-7,nothing)
    banded = DB._curved_gcq_exact_rectangles(panel,c,1e-7,nothing;banded=true)
    @test length(banded) < length(common)
    @test sum((r-l)*(t-b) for (_,(l,r,b,t)) in banded) ≈ 1.0 rtol=2e-14
end

@testset "Grazing GCQ row uses the physical chart foot" begin
    function chart(u,v)
        rate = oftype(v,log(20.0))
        angle = (2oftype(v,π)/3)*(expm1(rate*v)/expm1(rate)-1//2)
        return (cos(angle),sin(angle),oftype(u,1//5)*u)
    end
    rv = DB.gl_tensor_rule(12)
    anchor = chart(0.0,0.0)
    local_chart(u,v) = chart(u,v) .- chart(zero(u),zero(v))
    ru = DB.gcq_tensor_rule(DB.edge_gcq_rule([0.5];tol=1e-6))
    kernel = Val(:dt)
    for (u,kind,make_cache,rows!,exact!) in
        ((ru,:edge,DB._curved_gcq_near_cache,DB._curved_gcq_near_rows!,DB._curved_gcq_exact_near_row!),
         (rv,:gl,DB._curved_gl_near_cache,DB._curved_gl_near_rows!,DB._curved_gl_exact_near_row!))
        panel = DB.CurvedPanel(anchor,local_chart,u,rv;kind)
        g = DB._fit_curved_surrogate(panel)
        cache = make_cache(panel,g)
        rows = zeros(length(panel.points),1)
        reference = similar(vec(rows))
        for c in ((0.5,1.0),(1.0,1.0)), gap in (2.5e-3,1e-2)
            u_tangent,v_tangent,normal,_ = DB.curved_frame(panel,c...)
            direction = normalize(collect(v_tangent))
            c[1] == 1.0 && (direction = normalize(direction+normalize(collect(u_tangent))))
            offset = (gap*g.diameter) .* direction
            foot = local_chart(big.(c)...)
            x = ntuple(i -> Float64(BigFloat(anchor[i])+foot[i]+BigFloat(offset[i])),3)
            target = DB._CurvedGLNearTarget(g,cache,x,normal)
            rows!(rows,g,cache,[target],kernel)
            hi,lo = DB._curved_gl_near_local_position(g,x,nothing)
            exact!(reference,panel,hi,normal,kernel;xlow=lo)
            @test sum(abs,vec(rows)-reference) <= 1e-12sum(abs,reference)
            if gap == 2.5e-3
                pending = DB._CurvedGLNearTarget(g,x,normal)
                @test target.chart_anchored && !pending.chart_anchored
                before = copy(rows)
                rows!(rows,g,cache,[pending],kernel)
                @test isequal(before,rows)
            end
        end
        unanchored = DB._CurvedGLNearTarget((0.5,1.0),(1e-3,0.,0.),(0.,0.,1.);chart_anchored=false)
        rejected = DB._curved_gl_unanchored_rejections()
        @test_throws ArgumentError rows!(rows,g,cache,[unanchored],kernel)
        @test DB._curved_gl_unanchored_rejections() == rejected+1
        Threads.atomic_add!(DB._CURVED_GL_UNANCHORED_REJECTIONS,-1)
    end
end

@testset "GCQ grazing normal fallback and rejection" begin
    function removable(u,v)
        r = sqrt((1-u)^2+v^2)
        return u,v,(r*r-1)/8
    end
    regular(u,v) = (u,v,((1-u)^2+v^2-1)/8)
    float_position(u::Float64,v::Float64) = regular(u,v)
    sampled_position(u::Float64,v::Float64) = regular(u,v)
    sampled_position(u::BigFloat,v::BigFloat) = regular(u,v)
    regular_tangent(u,v) = ((one(u),zero(u),(u-1)/4),(zero(v),one(v),v/4))
    float_tangent(u::Float64,v::Float64) = regular_tangent(u,v)
    function rounded_tangent(u,v)
        a,b = regular_tangent(Float64(u),Float64(v))
        # Return a BigFloat derivative with a Float64-sized error.
        return typeof(u).(a .+ (0.0,0.0,eps(Float64))),typeof(u).(b)
    end
    ru = DB.gcq_tensor_rule(DB.edge_gcq_rule([0.5];tol=1e-6))
    rv = DB.gl_tensor_rule(8)
    anchor = (0.0,0.0,0.0)
    reference_panel = DB.CurvedPanel(anchor,regular,ru,rv;kind=:edge)
    panel = DB.CurvedPanel(anchor,removable,ru,rv;kind=:edge)
    with_callbacks(f,d) = DB.CurvedPanel{typeof(f),typeof(d)}(
        reference_panel.anchor,f,d,ru,rv,reference_panel.kind,reference_panel.flip,
        reference_panel.lpoints,reference_panel.points,reference_panel.normals,reference_panel.weights)
    c,w = (1.0,0.0),(2e-4,-2e-4,3e-6)
    normal = Tuple(normalize([0.1,-0.2,0.97]))
    t = DB._CurvedGLNearTarget(c,w,normal)
    kernel = Val(:dt)
    matched = regular(big.(c)...) .+ big.(w)
    hi = Float64.(matched)
    lo = Float64.(matched.-big.(hi))
    reference = zeros(length(panel.points))
    DB._curved_gcq_exact_near_row!(reference,reference_panel,DB._CurvedGCQExactWork(reference_panel),
                                  c,hi,normal,kernel;xlow=lo)
    rows = zeros(length(panel.points),1)
    before = DB._curved_near_normal_stats()
    g = DB._fit_curved_surrogate(reference_panel)
    sources = (panel,reference_panel,with_callbacks(sampled_position,regular_tangent),
               with_callbacks(sampled_position,rounded_tangent))
    for source in sources
        cache = DB._curved_gcq_near_cache(source,g)
        tiers = [:unset]
        DB._curved_gcq_near_rows!(rows,g,cache,[t],kernel;tiers)
        @test only(tiers) === :mixed
        @test sum(abs,vec(rows).-reference) <= 1e-12sum(abs,reference)
    end
    witnessed = DB._curved_near_normal_stats()
    @test witnessed.dmap_witnesses > before.dmap_witnesses
    @test witnessed.stencil_witnesses > before.stencil_witnesses
    before = DB._curved_near_normal_stats()
    warning = Threads.Atomic{Bool}(false)
    @test_logs (:warn,r"position error divided by the target distance.*4e-6 at 1e-7 panel diameters.*closer targets or charts far from the origin") DB._with_curved_normal_warning(warning) do
        for tangent in (float_tangent,nothing,regular_tangent,rounded_tangent)
            source = with_callbacks(float_position,tangent)
            cache = DB._curved_gcq_near_cache(source,g)
            DB._curved_gcq_near_rows!(rows,g,cache,[t],kernel)
            @test sum(abs,vec(rows).-reference) <= 1e-11sum(abs,reference)
        end
    end
    function bad_tangent(u,v)
        a,b = regular_tangent(u,v)
        return a .+ (0.0,0.0,1e-9),b
    end
    bad = DB._curved_gcq_near_cache(with_callbacks(float_position,bad_tangent),g)
    @test_throws "derivatives disagree" DB._curved_gcq_near_rows!(rows,g,bad,[t],kernel)
    @test_throws "targets [2]" DB._curved_near_check_rows([1.0 NaN; 0.0 2.0],panel,[1,2])
    after = DB._curved_near_normal_stats()
    @test after.float_normals == before.float_normals+4
    @test after.jet_normals == before.jet_normals+1
    @test after.float_chart_normals == before.float_chart_normals+4
    @test after.normal_rejections == before.normal_rejections+1
    @test after.nonfinite_rows == before.nonfinite_rows+1

    shift = (1000.0,-100.0,300.0)
    translated = DB.CurvedPanel(shift,float_position,ru,rv;kind=:edge,dmap=float_tangent)
    absolute(u::Float64,v::Float64) = shift .+ float_position(u,v)
    warning[] = true
    DB._with_curved_normal_warning(warning) do
        derivatives = DB._curved_near_float_chart_normal(translated,absolute,g,t,float_tangent(c...))
        @test derivatives === map(a -> DB._curved_near_normal_dot(normal,a),float_tangent(c...))
    end
end

@testset "Float64 grazing stencils allow rounding before the anchor subtraction" begin
    float64(u::Float64) = u
    float64(u::DB.ForwardDiff.Dual) = (float64(DB.ForwardDiff.value(u)); u)
    normal = Tuple(normalize([0.1,-0.2,0.97]))
    warning = Threads.Atomic{Bool}(true)
    function check_derivatives(panel,chart,c,tangents)
        g = DB._fit_curved_surrogate(panel)
        @test g !== nothing
        target = DB._CurvedGLNearTarget(c,1e-6 .* normal,normal)
        expected = map(a -> DB._curved_near_normal_dot(normal,a),tangents)
        @test begin
            derivatives = DB._with_curved_normal_warning(warning) do
                DB._curved_near_float_chart_normal(panel,chart,g,target,tangents)
            end
            collect(derivatives) ≈ collect(expected)
        end
    end

    shift = 100.0 .* (1.0,2.0,2.0) ./ 3
    patches = map(lens_patches(1.0,π/3,π/3,4.0,4.0,1.0)) do patch
        chart(u,v) = patch.map(float64(u),float64(v)) .+ shift
        SurfacePatch(chart;patch.eps_in,patch.eps_out,patch.flip)
    end
    mesh = curved_gcq_mesh(CurvedGeometry(patches);nlev=1,n_quad=8,tol=1e-6)
    panel = first(mesh.interface.panels)
    @test panel.lmap.lift === Val(:float)
    c = (0.0625,0.01937831677418352)
    chart = DB._curved_gl_self_direct_lift(panel.lmap)
    check_derivatives(panel,chart,c,panel.dmap(c...))

    # Form the sphere offset from Float64 world positions at about
    # 8,500 panel diameters from the origin.
    sphere_shift = 100.0 .* (1.0,1.0,1.0) ./ sqrt(3.0)
    function sphere(u,v)
        θ,φ = 0.7+0.01*float64(u),0.4+0.01*float64(v)
        return sphere_shift .+ (sin(θ)*cos(φ),sin(θ)*sin(φ),cos(θ))
    end
    anchor = sphere(0.0,0.0)
    local_sphere(u,v) = sphere(u,v) .- anchor
    rule = DB.gl_tensor_rule(8)
    sphere_panel = CurvedPanel(anchor,local_sphere,rule,rule)
    c = (0.12624048429131196,0.4986983289905619)
    θ,φ = 0.7+0.01*c[1],0.4+0.01*c[2]
    tangents = (0.01 .* (cos(θ)*cos(φ),cos(θ)*sin(φ),-sin(θ)),
                0.01 .* (-sin(θ)*sin(φ),sin(θ)*cos(φ),0.0))
    check_derivatives(sphere_panel,sphere,c,tangents)
end

@testset "Grazing GCQ strips retain original-chart normal derivatives" begin
    geometry = CurvedGeometry(lens_patches(1.0,π/3,π/3,4.0,4.0,1.0))
    for (nlev,p,tol,endpoint) in ((4,12,1e-12,1.0),(1,8,1e-6,0.0))
        mesh = curved_gcq_mesh(geometry;nlev,n_quad=p,tol)
        panel = first(P for P in mesh.interface.panels if !DB.is_gl_panel(P))
        g = DB._fit_curved_surrogate(panel)
        cache = DB._curved_gcq_near_cache(panel,g)
        foot = (endpoint,endpoint)
        a,b,normal,_ = DB.curved_frame(panel,foot...)
        uout = normalize(collect(a .- (sum(a.*b)/sum(abs2,b)).*b))
        vout = normalize(collect(b .- (sum(a.*b)/sum(abs2,a)).*a))
        direction = (2endpoint-1).*normalize(uout+vout)
        x = panel.lmap(big.(foot)...).+big.(Tuple(1e-7g.diameter.*direction))
        hi = Float64.(x)
        lo = Float64.(x.-big.(hi))
        t = DB._curved_gl_near_physical_target(g,hi,lo,normal;remember_position=false)
        target = DB._curved_gl_near_reanchor_target(panel,g,t,hi,lo)
        @test target.c == foot
        kernel = Val(:dt)
        local_target = DB._CurvedGCQLocalTarget(panel,g,target,kernel)
        u,v = big.(foot)
        tu = DB._map_derivative(s -> panel.lmap(s,v),u)
        tv = DB._map_derivative(s -> panel.lmap(u,s),v)
        @test local_target.normal[1] ≈ Float64(sum(big.(normal).*big.(target.w))) rtol=2eps(Float64)
        for (slope,tangent) in zip(local_target.normal[2:3],(tu,tv))
            expected = sum(big.(normal).*tangent)
            @test abs(slope-expected) <= eps(Float64)*norm(tangent)/4
        end
        row = zeros(length(panel.points),1)
        batch = similar(row,length(panel.points),32)
        tier = fill(:unset,1)
        DB._curved_gcq_near_rows!(row,g,cache,[target],kernel;tiers=tier)
        DB._curved_gcq_near_rows!(batch,g,cache,fill(target,32),kernel)
        @test only(tier) === :mixed
        @test batch == repeat(row,1,32)
    end
end

@testset "Compensated exact GCQ near products" begin
    z,w = gausslegendre(6)
    cuts = [0.0,0.02,0.08,0.25,0.5,0.75,0.92,0.98,1.0]
    segments = collect(zip(cuts[1:end-1],cuts[2:end]))
    u = reduce(vcat,[a .+ (b-a)/2 .* (1 .+ z) for (a,b) in segments])
    ru = DB.TensorRule1D(u,zeros(length(u)),segments,z,w,Matrix{Float64}(I,length(u),length(u)),0.0)
    rv = DB.gl_tensor_rule(8)
    warp(s) = s+0.95s*(1-s)*(2s-1)
    panel = DB.CurvedPanel((0.0,0.0,0.0),(s,t) -> (warp(s),warp(t),zero(s)),ru,rv;kind=:edge)
    x,y,h = 0.501,0.499,1e-4
    a,b,_ = DB._curved_closest(panel,(x,y,h))
    c = (a,b)
    target = DB._curved_exact_target(panel,c,(x,y,h),(1.0,0.0,0.0),Val(false))
    rectangles = DB._curved_gcq_exact_rectangles(panel,c,h,nothing)
    work = DB._CurvedGCQExactWork(panel)
    low,high = zeros(length(panel.points)),zeros(length(panel.points))
    refined = similar(high)
    DB._curved_gcq_exact_product!(low,work,panel,target,c,rectangles,Val(:dt),20,1)
    DB._curved_gcq_exact_product!(high,work,panel,target,c,rectangles,Val(:dt),28,1)
    DB._curved_gcq_exact_product!(refined,work,panel,target,c,rectangles,Val(:dt),28,2)
    edge(d) = asinh(y/hypot(d,h))+asinh((1-y)/hypot(d,h))
    @test sum(high) ≈ (edge(1-x)-edge(x))/(4π) atol=1e-13
    @test sum(abs,high.-low) <= 5e-15sum(abs,high)
    @test sum(abs,refined.-high) <= 8e-15sum(abs,refined)
end

@testset "Placed exact GCQ near rows reuse work" begin
    z,w = gausslegendre(6)
    u = vcat((1 .+ z)./4,(3 .+ z)./4)
    power = -1/3
    ru = DB.TensorRule1D(u,zeros(length(u)),[(0.0,0.5),(0.5,1.0)],z,w,
                         Matrix(Diagonal(u.^(-power))),power)
    rv = DB.gl_tensor_rule(6)
    tangents(u::Float64,v::Float64) = ((1.0,0.0,0.0),(0.0,1.0,0.0))
    plane = DB.CurvedPanel((0.0,0.0,0.0),(u,v) -> (u,v,zero(u)),ru,rv;kind=:edge,dmap=tangents)
    c,h = (0.02,0.41),0.07
    x,xlow = (c...,0.0),(0.0,0.0,h)
    normal = (0.0,0.0,1.0)
    ufoot,vfoot,_ = DB._curved_closest(plane,x .+ xlow)
    work = DB._CurvedGCQExactWork(plane)
    row,reference = zeros(length(plane.points)),zeros(length(plane.points))
    density = repeat(u.^power;inner=length(rv.x))
    for kernel in (:sl,:dt)
        DB._curved_gcq_exact_near_row!(reference,plane,x,normal,Val(kernel);xlow)
        @test DB._curved_gcq_exact_near_row!(row,plane,work,(ufoot,vfoot),x,normal,Val(kernel);xlow) === row
        @test isequal(row,reference)
        @test dot(row,density) ≈ weighted_flat_reference(c,h,power,kernel) rtol=1e-12
        repairs = DB._curved_exact_foot_repairs()
        DB._curved_gcq_exact_near_row!(row,plane,work,(ufoot+0.05,vfoot),x,normal,Val(kernel);xlow)
        @test isequal(row,reference)
        @test DB._curved_exact_foot_repairs() == repairs+1
    end
end

@testset "Exact near rows fail when foot repair remains capped" begin
    geometry = CurvedGeometry(lens_patches(1.0,π/3,π/3,4.0,4.0,1.0))
    mesh = curved_gcq_mesh(geometry;nlev=1,n_quad=8,tol=1e-6)
    panels = mesh.interface.panels
    foot = (0.05,0.9)
    first_gl = first(filter(DB.is_gl_panel,panels))
    first_gcq = first(filter(!DB.is_gl_panel,panels))
    for (panel,work,near_row) in
        ((first_gl,DB._CurvedGLExactWork(first_gl),DB._curved_gl_exact_near_row!),
         (first_gcq,DB._CurvedGCQExactWork(first_gcq),DB._curved_gcq_exact_near_row!))
        corners = [panel.lmap(u,v) for u in (0.0,1.0), v in (0.0,1.0)]
        diameter = maximum(norm(a.-b) for a in corners, b in corners)
        _,_,normal,_ = DB.curved_frame(panel,foot...)
        x = panel.lmap(foot...) .+ (1e-5diameter) .* normal
        calls = Ref(0)
        # Reproduce the review's cap at the nearest seed, regardless
        # of the iteration budget of the retry.
        function capped(P,target)
            calls[] += 1
            seed = argmin(i -> sum(abs2,target.-P.lpoints[i]),eachindex(P.lpoints))
            nv = length(P.rv.x)
            return P.ru.x[cld(seed,nv)],P.rv.x[mod1(seed,nv)],norm(target.-P.lpoints[seed])
        end
        u,v,_ = capped(panel,x)
        @test (u,v) != foot
        calls[] = 0
        verified = DB._curved_exact_near_target(panel,foot,x,normal,(0.0,0.0,0.0);closest=capped)
        @test verified.c == foot
        @test calls[] == 0
        row = fill(NaN,length(panel.points))
        other_normal = Tuple(normalize([0.3,-0.5,0.81]))
        for (kernel,n) in ((Val(:sl),normal),(Val(:dt),normal),(Val(:dt),other_normal)),
            supplied_foot in ((u,v),nothing)
            repairs = DB._curved_exact_foot_repairs()
            failures = DB._curved_exact_foot_repair_failures()
            calls[] = 0
            @test_throws "could not verify a stationary foot" near_row(row,panel,work,supplied_foot,x,n,kernel;closest=capped)
            @test calls[] == 1
            @test all(isnan,row)
            @test DB._curved_exact_foot_repairs() == repairs + (supplied_foot !== nothing)
            @test DB._curved_exact_foot_repair_failures() == failures + 1
        end
    end
end

@testset "GCQ default radial order covers mismatched axes" begin
    z,w = gausslegendre(40)
    u = vcat((1 .+ z)./4,(3 .+ z)./4)
    power = -1/3
    ru = DB.TensorRule1D(u,zeros(length(u)),[(0.0,0.5),(0.5,1.0)],z,w,
                         Matrix(Diagonal(u.^(-power))),power)
    rv = DB.gl_tensor_rule(8)
    panel = DB.CurvedPanel((0.0,0.0,0.0),(u,v) -> (u,v,zero(u)),ru,rv;kind=:edge)
    geometry = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gcq_near_cache(panel,geometry)
    @test length(cache.work.radial[1]) == 40
    c,h,normal = (0.02,0.41),0.07,(0.0,0.0,1.0)
    target = DB._CurvedGLNearTarget(c,(0.0,0.0,h),normal)
    row = zeros(length(panel.points),1)
    density = repeat(u.^power;inner=length(rv.x))
    for kernel in (:sl,:dt)
        DB._curved_gcq_near_rows!(row,geometry,cache,[target],Val(kernel))
        @test dot(view(row,:,1),density) ≈ weighted_flat_reference(c,h,power,kernel) rtol=1e-12
    end
end

@testset "Surrogate-only GCQ edge and on-chart rows" begin
    z, wz = gausslegendre(6)
    x = vcat((1 .+ z)./4,(3 .+ z)./4)
    pw = -1/3
    ru = DB.TensorRule1D(x,zeros(12),[(0.0,0.5),(0.5,1.0)],z,wz,Matrix(Diagonal(x.^(-pw))),pw)
    rv = DB.gl_tensor_rule(8)
    chart_enabled = Ref(true)
    chart = function (u,v)
        chart_enabled[] || error("unexpected exact-chart call")
        (u,v,zero(u))
    end
    panel = DB.CurvedPanel((0.0,0.0,0.0),chart,ru,rv;kind=:edge)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gcq_near_cache(panel,g)
    chart_enabled[] = false
    c, n = (0.0,0.61), (0.0,0.0,1.0)
    h = 1e-8
    edge = DB._CurvedGLNearTarget(c,(0.0,0.0,h),n)
    own = DB._CurvedGLNearTarget((0.25,0.61),(0.0,0.0,0.0),n;normal_at_foot=true)
    rows = zeros(length(panel.points),2)
    density = repeat(x.^pw;inner=length(rv.x))
    for kernel in (:sl,:dt)
        passed = try
            DB._curved_gcq_near_rows!(rows,g,cache,[edge,own],Val(kernel))
            true
        catch err
            (err isa ErrorException || err isa ArgumentError) || rethrow()
            false
        end
        @test passed
        if passed
            ref = weighted_flat_reference(c,h,pw,kernel)
            @test dot(rows[:,1],density) ≈ ref rtol=1e-12
            @test kernel === :dt ? iszero(rows[:,2]) : all(isfinite,rows[:,2]) && dot(rows[:,2],density) > 0
        end
    end
end

include("curved_surrogate_gcq_fold.jl")

@testset "GCQ strips retain sub-ulp source intervals" begin
    z,wz = gausslegendre(6)
    rv = DB.gl_tensor_rule(8)
    c,n = (0.1,0.6),(0.0,0.0,1.0)
    h = 1e-4
    target = DB._CurvedGLNearTarget(c,(0.0,0.0,h),n)
    # Both endpoints of the tested interval round to the same offset
    # relative to the target's foot. Its weighted mass is still finite.
    for segments in ([(0.0,2.0^-60),(2.0^-60,0.5),(0.5,1.0)],
                     [(2.0^-60,2.0^-59),(0.25,0.5),(0.5,1.0)])
        x = reduce(vcat,[a .+ (b-a)/2 .* (1 .+ z) for (a,b) in segments])
        ru = DB.TensorRule1D(x,zeros(length(x)),segments,z,wz,Matrix(Diagonal(sqrt.(x))),-0.5)
        panel = DB.CurvedPanel((0.,0.,0.),(u,v)->(u,v,zero(u)),ru,rv;kind=:edge)
        g = DB._fit_curved_surrogate(panel)
        cache = DB._curved_gcq_near_cache(panel,g;max_depth=0)
        rows = zeros(length(panel.points),1)
        DB._curved_gcq_near_rows!(rows,g,cache,[target],Val(:sl))
        a,b = first(segments)
        r = hypot(c[1]-(a+b)/2,h)
        mass = 2(b-a)/(sqrt(b)+sqrt(a))
        ref = mass*(asinh(c[2]/r)+asinh((1-c[2])/r))/(4π)
        measured = sum(rows[(j-1)*length(rv.x)+k,1]/sqrt(x[j])
                       for j in eachindex(z), k in eachindex(rv.x))
        @test measured ≈ ref rtol=8e-13
    end
end

@testset "Nearby GCQ boxes reuse moments across fine segments" begin
    z,w = gausslegendre(6)
    cuts = [0.0,0.25,0.2578125,0.265625,0.28125,0.5,1.0]
    segments = collect(zip(cuts[1:end-1],cuts[2:end]))
    x = reduce(vcat,[a .+ (b-a)/2 .* (1 .+ z) for (a,b) in segments])
    power = -1/3
    ru = DB.TensorRule1D(x,zeros(length(x)),segments,z,w,Matrix(Diagonal(x.^(-power))),power)
    rv = DB.gl_tensor_rule(8)
    panel = DB.CurvedPanel((0.,0.,0.),(u,v) -> (u,v,zero(u)),ru,rv;kind=:edge)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gcq_near_cache(panel,g)
    a,b,c,d = 0.25,0.28125,0.5,0.75
    target = DB._CurvedGLNearTarget((0.86,0.9),(0.0,0.0,0.15),(0.0,0.0,1.0))
    push!(cache.tail,(a,b,c,d))
    row = zeros(length(panel.points))
    density = repeat(x.^power;inner=length(rv.x))
    ref_nodes,ref_weights = gausslegendre(32)
    for kernel in (:sl,:dt)
        fill!(row,0.0)
        DB._curved_gcq_batch_local!(row,cache,target,Val(kernel),false)
        h = target.w[3]
        value(u) = begin
            r2 = (u-target.c[1])^2+h^2
            vc,vd = c-target.c[2],d-target.c[2]
            kernel === :sl ? asinh(vd/sqrt(r2))-asinh(vc/sqrt(r2)) :
                h/r2*(vd/sqrt(r2+vd^2)-vc/sqrt(r2+vc^2))
        end
        ref = (b-a)/(8π)*sum(eachindex(ref_nodes)) do i
            u = a+(b-a)/2*(1+ref_nodes[i])
            ref_weights[i]*u^power*value(u)
        end
        @test dot(row,density) ≈ ref rtol=1e-12
    end
    @test haskey(cache.work.thin_rules,(a,b))
end

@testset "Cached GCQ boxes resolve the transverse chart measure" begin
    z,w = gausslegendre(6)
    x = vcat((1 .+ z)./4,(3 .+ z)./4)
    ru = DB.TensorRule1D(x,zeros(length(x)),[(0.0,0.5),(0.5,1.0)],z,w,
                        Matrix{Float64}(I,length(x),length(x)),0.0)
    rv = DB.gl_tensor_rule(8)
    amplitude = 1.075e-6
    function ripple(u,v)
        s = 2v-1
        a,b = one(s),s
        for _ in 2:18
            a,b = b,2s*b-a
        end
        return (u,v,amplitude*(b-1))
    end
    P = DB.CurvedPanel((0.0,0.0,0.0),ripple,ru,rv;kind=:edge)
    g = DB._fit_curved_surrogate(P)
    cache = DB._curved_gcq_near_cache(P,g)
    x0 = (0.5,0.5,50.0)
    target = DB._CurvedGLNearTarget(g,cache,x0)
    rows = zeros(length(P.points),1)
    DB._curved_gcq_near_rows!(rows,g,cache,[target],Val(:sl))
    function reference(q)
        t,wt = gausslegendre(q)
        return sum(eachindex(t),init=0.0) do j
            angle = acos(t[j])
            y = amplitude*(cos(18angle)-1)
            jac = hypot(1,36amplitude*sin(18angle)/sin(angle))
            r = hypot(t[j]/2,50-y)
            wt[j]*jac*asinh(0.5/r)/(4π)
        end
    end
    @test reference(64) ≈ reference(96) rtol=2e-14
    @test sum(rows) ≈ reference(96) rtol=1e-12
end

@testset "Low-order weighted strips retain their segment rules" begin
    z,w = gausslegendre(6)
    cuts = [0.0,0.5,0.5078125,0.515625,0.5234375,0.53125,1.0]
    segments = collect(zip(cuts[1:end-1],cuts[2:end]))
    x = reduce(vcat,[a .+ (b-a)/2 .* (1 .+ z) for (a,b) in segments])
    ru = DB.TensorRule1D(x,zeros(length(x)),segments,z,w,Matrix(Diagonal(cbrt.(x))),-1/3)
    rv = DB.gl_tensor_rule(6)
    P = DB.CurvedPanel((0.0,0.0,0.0),(u,v) -> (u,v,zero(u)),ru,rv;kind=:edge)
    g = DB._fit_curved_surrogate(P)
    cache = DB._curved_gcq_near_cache(P,g;local_order=6)
    target = DB._CurvedGLNearTarget((0.34375,0.515625),(0.0,0.0,0.001),(0.0,0.0,1.0))
    push!(cache.tail,(0.5,0.53125,0.5,0.53125))
    row = zeros(length(P.points))
    DB._curved_gcq_batch_local!(row,cache,target,Val(:sl),false)
    density = zeros(length(P.points))
    for i in 7:12, j in eachindex(rv.x)
        density[(i-1)*length(rv.x)+j] = inv(cbrt(x[i]))
    end
    t,wt = gausslegendre(64)
    ref = sum(eachindex(t),init=0.0) do i
        u = 0.5+(1+t[i])/256
        r = hypot(u-0.34375,0.001)
        wt[i]*asinh(0.015625/r)/(512π*cbrt(u))
    end
    @test dot(row,density) ≈ ref rtol=1e-12
end

@testset "Cached GCQ rows on a weighted flat panel" begin
    z, wz = gausslegendre(6)
    fine = vcat((1 .+ z)./4,(3 .+ z)./4)
    pw = -1/3
    P = DB.TensorRule1D(fine,zeros(12),[(0.0,0.5),(0.5,1.0)],z,wz,Matrix(Diagonal(fine.^(-pw))),pw)
    V = DB.gl_tensor_rule(8)
    panel = DB.CurvedPanel((0.0,0.0,0.0),(u,v)->(u,v,0.0),P,V; kind=:edge)
    g = DB._fit_curved_surrogate(panel)
    @test isdefined(DB,:_curved_gcq_near_cache)
    if isdefined(DB,:_curved_gcq_near_cache)
        cache = DB._curved_gcq_near_cache(panel,g)
        # The transverse GL rule spends p_v-1 degrees on the density.
        # Its remaining Gauss exponent covers the composed u order.
        nu = size(cache.rules[1].u,1)
        @test size(cache.rules[1].v,1) == cld(nu+length(V.x)-1,2)
        c, n = (0.37,0.61), (0.0,0.0,1.0)
        hs = (1.9, -0.16, 1e-3)
        targets = [DB._CurvedGLNearTarget(c,(0.0,0.0,h),n;normal_at_foot=true) for h in hs]
        rows = fill(NaN,length(panel.points),length(hs))
        tiers = Vector{Symbol}(undef,length(hs))
        density = repeat(P.x.^pw;inner=length(V.x))
        for kernel in (:sl,:dt)
            DB._curved_gcq_near_rows!(rows,g,cache,targets,Val(kernel); tiers)
            @test tiers == [:smooth,:boxes,:mixed]
            for j in eachindex(hs)
                ref = weighted_flat_reference(c,hs[j],pw,kernel)
                @test dot(rows[:,j],density) ≈ ref rtol=8e-13
            end
            placed = DB._CurvedGLNearTarget(g,cache,(c...,first(hs)),n)
            @test placed.c == (0.0,0.0)
            smooth = zeros(size(rows,1),1)
            @test gcq_smooth_allocations(smooth,g,cache,[placed],Val(kernel)) == 0
            @test sum(abs,smooth[:,1].-rows[:,1]) <= 3e-14sum(abs,rows[:,1])
        end
        @test_throws DimensionMismatch DB._curved_gcq_near_rows!(view(rows,1:5,:),g,cache,targets,Val(:sl))
    end
end

@testset "Directional GCQ admission on a weighted flat chart" begin
    z,w = gausslegendre(6)
    x = vcat((1 .+ z)./4,(3 .+ z)./4)
    power = -1/3
    ru = DB.TensorRule1D(x,zeros(12),[(0.0,0.5),(0.5,1.0)],z,w,Matrix(Diagonal(x.^(-power))),power)
    rv = DB.gl_tensor_rule(8)
    panel = DB.CurvedPanel((0.0,0.0,0.0),(u,v)->(u,v,0.0),ru,rv;kind=:edge)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gcq_near_cache(panel,g)
    c,h,n = (0.37,0.61),0.93,(0.0,0.0,1.0)
    target = DB._CurvedGLNearTarget(g,cache,(c...,h),n)
    rows = zeros(length(panel.points),1)
    tiers = [:unset]
    density = repeat(x.^power;inner=length(rv.x))
    for kernel in (:sl,:dt)
        DB._curved_gcq_near_rows!(rows,g,cache,[target],Val(kernel);tiers)
        @test only(tiers) === :smooth
        @test gcq_smooth_allocations(rows,g,cache,[target],Val(kernel)) == 0
        @test dot(vec(rows),density) ≈ weighted_flat_reference(c,h,power,kernel) rtol=1e-12
    end
end

include("curved_surrogate_gcq_self.jl")
include("curved_surrogate_gcq_own_certified.jl")

@testset "GCQ batched boxes preserve row and tier order" begin
    z,w = gausslegendre(6)
    x = vcat((1 .+ z)./4,(3 .+ z)./4)
    power = -1/3
    ru = DB.TensorRule1D(x,zeros(length(x)),[(0.0,0.5),(0.5,1.0)],z,w,
                         Matrix(Diagonal(x.^(-power))),power)
    rv = DB.gl_tensor_rule(8)
    panel = DB.CurvedPanel((0.,0.,0.),(u,v) -> (u,v,zero(u)),ru,rv;kind=:edge)
    g = DB._fit_curved_surrogate(panel)
    target(gap) = DB._CurvedGLNearTarget((0.37,0.61),(0.0,0.0,gap),(0.0,0.0,1.0))
    targets = repeat([target(1.9),target(-0.16),target(1e-3)],24)
    rows = zeros(length(panel.points),length(targets))
    expected = similar(rows)
    tiers = fill(:unset,length(targets))
    scalar_tiers = similar(tiers)
    for kernel in (Val(:sl),Val(:dt))
        cache = DB._curved_gcq_near_cache(panel,g)
        scalar_cache = DB._curved_gcq_near_cache(panel,g)
        for ids in (1:19,20:48,49:72)
            DB._curved_gcq_near_rows!(view(expected,:,ids),g,scalar_cache,view(targets,ids),
                                     kernel;tiers=view(scalar_tiers,ids))
        end
        DB._curved_gcq_near_rows!(rows,g,cache,targets,kernel;tiers)
        @test cache.batch[] !== nothing
        @test tiers == scalar_tiers
        @test rows == expected
    end
end

@testset "Certified close GCQ boxes preserve weighted rows" begin
    z,w = gausslegendre(6)
    u = vcat((1 .+ z)./4,(3 .+ z)./4)
    power = -1/3
    ru = DB.TensorRule1D(u,zeros(length(u)),[(0.0,0.5),(0.5,1.0)],z,w,
                         Matrix(Diagonal(u.^(-power))),power)
    rv = DB.gl_tensor_rule(12)
    panel = DB.CurvedPanel((0.0,0.0,0.0),(s,t) -> (s,t,zero(s)),ru,rv;kind=:edge)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gcq_near_cache(panel,g)
    c,n = (0.0,0.61),(0.0,0.0,1.0)
    gaps = (0.01,-0.01)
    targets = repeat([DB._CurvedGLNearTarget(c,(0.0,0.0,h),n) for h in gaps],16)
    density = repeat(u.^power;inner=length(rv.x))
    rows = zeros(length(panel.points),length(targets))
    split = similar(rows)
    for kernel in (:sl,:dt)
        DB._curved_gcq_near_rows!(rows,g,cache,targets,Val(kernel))
        for cols in (1:16,17:32)
            DB._curved_gcq_near_rows!(view(split,:,cols),g,cache,view(targets,cols),Val(kernel))
        end
        @test reinterpret(UInt64,rows) == reinterpret(UInt64,split)
        for (j,h) in enumerate(gaps)
            @test dot(view(rows,:,j),density) ≈ weighted_flat_reference(c,h,power,kernel) rtol=1e-12
        end
    end
end

@testset "GCQ whole rules exclude unresolved transverse ripples" begin
    arc = _review_arc_ripple(12,16.0,0.0133)
    geometry = CurvedGeometry(lens_patches(1.0,π/3,π/3,4.0,4.0,1.0))
    mesh = curved_gcq_mesh(geometry;nlev=1,n_quad=12,tol=1e-6)
    template = first(P for P in mesh.interface.panels if !DB.is_gl_panel(P))
    chart(u,v) = arc.lmap(v,u)
    panel = CurvedPanel((0.0,0.0,0.0),chart,template.ru,template.rv;kind=:edge)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gcq_near_cache(panel,g)
    @test !cache.root_legacy
    c = (0.5,0.5)
    y = chart(c...)
    _,_,n,_ = DB.curved_frame(panel,c...)
    targets = [DB._CurvedGLNearTarget(g,cache,y .+ (sign*0.6g.diameter).*n,n) for sign in (-1,1)]
    rows = zeros(length(panel.points),length(targets))
    batch = similar(rows,length(panel.points),32)
    tiers = [:unset,:unset]
    for kernel in (Val(:sl),Val(:dt))
        DB._curved_gcq_near_rows!(rows,g,cache,targets,kernel;tiers)
        @test all(==(:boxes),tiers)
        DB._curved_gcq_near_rows!(batch,g,cache,repeat(targets,16),kernel)
        @test reinterpret(UInt64,batch) == reinterpret(UInt64,repeat(rows,1,16))
    end
end

@testset "GCQ smooth rules resolve the short-side double layer" begin
    z,w = gausslegendre(6)
    u = vcat((1 .+ z)./4,(3 .+ z)./4)
    power = -1/3
    ru = DB.TensorRule1D(u,zeros(length(u)),[(0.0,0.5),(0.5,1.0)],z,w,
                         Matrix(Diagonal(u.^(-power))),power)
    rv = DB.gl_tensor_rule(12)
    panel = CurvedPanel((0.0,0.0,0.0),(u,v) -> (v,u/8,zero(u)),ru,rv;kind=:edge)
    g = DB._fit_curved_surrogate(panel)
    cache = DB._curved_gcq_near_cache(panel,g)
    x,n = (-0.25433986891041616,0.0625,0.0),(0.0,1.0,0.0)
    target = DB._CurvedGLNearTarget(g,cache,x,n)
    rows = zeros(length(panel.points),32)
    tiers = fill(:unset,size(rows,2))
    DB._curved_gcq_near_rows!(rows,g,cache,fill(target,size(rows,2)),Val(:dt);tiers)
    @test all(==(:boxes),tiers)
    scalar = similar(rows,size(rows,1),1)
    DB._curved_gcq_near_rows!(scalar,g,cache,[target],Val(:dt))
    @test reinterpret(UInt64,rows) == reinterpret(UInt64,repeat(scalar,1,size(rows,2)))
    function reference(q)
        uu,wu = gaussjacobi(q,0.0,power)
        vv,wv = gausslegendre(q)
        return sum(Iterators.product(eachindex(uu),eachindex(vv))) do (i,j)
            a = x[1]-(1+vv[j])/2
            b = x[2]-(1+uu[i])/16
            wu[i]*wv[j]*b/(64π*2^(1+power)*(a^2+b^2)^(3/2))
        end
    end
    low,high = reference(48),reference(64)
    @test low ≈ high rtol=2e-13
    @test dot(vec(scalar),repeat(ru.x.^power;inner=length(rv.x))) ≈ high rtol=1e-12
end

function anisotropic_flat_reference(c, h, scale, kernel)
    f(s) = begin
        u = s^3
        q = (u-c[1])^2+h^2
        a,b = scale*c[2],scale*(1-c[2])
        factor = 3s/(4π)
        kernel === :sl && return factor*(asinh(a/sqrt(q))+asinh(b/sqrt(q)))
        return factor*h/q*(a/sqrt(q+a^2)+b/sqrt(q+b^2))
    end
    center = cbrt(c[1])
    step = abs(h)/(3center^2)
    cuts = sort!(unique!([0.,center,1.,[clamp(center+s*2^k*step,0.,1.)
                                        for k in 0:24 for s in (-1,1)]...]))
    z,w = gausslegendre(64)
    return sum(zip(cuts[1:end-1],cuts[2:end])) do (a,b)
        (b-a)/2*sum(w[i]*f((a+b)/2+(b-a)*z[i]/2) for i in eachindex(z))
    end
end

@testset "Anisotropic GCQ tree and shared weighted-axis rules" begin
    z,w = gausslegendre(6)
    u = vcat((1 .+ z)./4,(3 .+ z)./4)
    pw = -1/3
    ru = DB.TensorRule1D(u,zeros(length(u)),[(0.,0.5),(0.5,1.)],z,w,
                         Matrix(Diagonal(u.^(-pw))),pw)
    rv = DB.gl_tensor_rule(12)
    P = DB.CurvedPanel((0.,0.,0.),(s,t)->(s,8t,zero(s)),ru,rv;kind=:edge)
    g = DB._fit_curved_surrogate(P)
    c,n = (0.45,0.51),(0.,0.,1.)
    targets = repeat([DB._CurvedGLNearTarget(c,(0.,0.,h),n) for h in (0.11,-0.19)],18)
    density = repeat(u.^pw;inner=length(rv.x))
    block = zeros(length(P.points),length(targets))
    split = similar(block)
    scratch = DB._CurvedGCQNearScratch()
    for kernel in (:sl,:dt)
        cache = DB._curved_gcq_near_cache(P,g;anisotropic=true)
        split_cache = DB._curved_gcq_near_cache(P,g;anisotropic=true,rule_store=cache.rule_store,scratch)
        tiers = fill(:unset,length(targets))
        split_tiers = similar(tiers)
        DB._curved_gcq_near_rows!(block,g,cache,targets,Val(kernel);tiers)
        for cols in (1:17,18:36)
            DB._curved_gcq_near_rows!(view(split,:,cols),g,split_cache,view(targets,cols),Val(kernel);
                                      tiers=view(split_tiers,cols))
        end
        @test reinterpret(UInt64,block) == reinterpret(UInt64,split)
        @test tiers == split_tiers
        @test cache.rules[1] === split_cache.rules[1]
        p1 = DB._curved_gcq_batch_points!(cache,cache.rules[1])
        p2 = DB._curved_gcq_batch_points!(split_cache,split_cache.rules[1])
        @test p1 !== p2 && isequal(p1,p2)
        @test cache.work !== split_cache.work
        @test cache.admission_workspace.measure_jac !== split_cache.admission_workspace.measure_jac
        @test cache.rule_store === split_cache.rule_store
        @test length(cache.rule_store.measures) > 1
        for i in findall(!isnothing,cache.rules)
            @test cache.rules[i] === split_cache.rules[i]
        end
        for (j,h) in enumerate((0.11,-0.19))
            @test dot(view(block,:,j),density) ≈ anisotropic_flat_reference(c,h,8,kernel) rtol=1e-12
        end
        left,right = cache.boxes[2:3]
        @test left.bounds == (0.,1.,0.,0.5)
        @test right.bounds == (0.,1.,0.5,1.)
        @test DB._curved_gcq_batch_get_rule!(cache,left,2).u === DB._curved_gcq_batch_get_rule!(cache,right,3).u
    end
end

@testset "GCQ strips restrict the short axis of elongated tiles" begin
    z,w = gausslegendre(6)
    u = vcat((1 .+ z)./4,(3 .+ z)./4)
    power = -1/3
    ru = DB.TensorRule1D(u,zeros(length(u)),[(0.,0.5),(0.5,1.)],z,w,
                         Matrix(Diagonal(u.^(-power))),power)
    rv = DB.gl_tensor_rule(12)
    P = DB.CurvedPanel((0.,0.,0.),(s,t)->(s,t,0.15(2t-1)^11),ru,rv;kind=:edge)
    g = DB._fit_curved_surrogate(P)
    @test size(g.coeffs,2) > 8
    cache = DB._curved_gcq_near_cache(P,g)
    full = DB._curved_gcq_near_cache(P,g;local_geometry=false)
    c = (0.25,0.28)
    _,_,normal,_ = DB.curved_frame(P,c...)
    t = DB._CurvedGLNearTarget(c,(0.,0.,0.),normal;normal_at_foot=true)
    bounds = (0.,0.5,0.25,0.3125)
    push!(cache.tail,bounds)
    push!(full.tail,bounds)
    for kernel in (Val(:sl),Val(:dt))
        row = zeros(length(P.points))
        expected = similar(row)
        fill!(expected,0.0)
        DB._curved_gcq_batch_local!(row,cache,t,kernel,true)
        DB._curved_gcq_batch_local!(expected,full,t,kernel,true)
        @test haskey(cache.self_work.patches,(0.,1.,0.125,0.4375))
        @test sum(abs,row-expected) <= 1e-12sum(abs,expected)
    end
    saved = cache.self_work.patches[(0.,1.,0.125,0.4375)].geometry.coeffs
    expected = copy(saved)
    DB._curved_gcq_restrict(g,(0.,1.,0.4375,0.75),cache.admission_workspace)
    @test saved == expected
end

@testset "Curved row cost hints" begin
    z,w = gausslegendre(6)
    u = vcat((1 .+ z)./4,(3 .+ z)./4)
    power = -1/3
    gcq = DB.TensorRule1D(u,zeros(length(u)),[(0.,0.5),(0.5,1.)],z,w,
                          Matrix(Diagonal(u.^(-power))),power)
    gl = DB.gl_tensor_rule(12)
    c,n = (0.34,0.5),(0.,0.,1.)
    target(h) = DB._CurvedGLNearTarget(c,(0.,0.,h),n;normal_at_foot=iszero(h))
    for ru in (gcq,gl)
        P = DB.CurvedPanel((0.,0.,0.),(x,y)->(x,y,zero(x)),ru,gl;kind=:edge)
        g = DB._fit_curved_surrogate(P)
        cache = ru === gcq ? DB._curved_gcq_near_cache(P,g) : DB._curved_gl_near_cache(P,g)
        boxes_before = count(!isnothing,cache.boxes)
        for kernel in (Val(:sl),Val(:dt))
            distant = DB._curved_near_cost_hint(cache,target(6.),kernel)
            close = DB._curved_near_cost_hint(cache,target(0.001),kernel)
            own = DB._curved_near_cost_hint(cache,target(0.),kernel)
            @test distant.tier === :smooth
            @test close.tier in (:close,:mixed,:local)
            @test own.tier === :self
            @test 0 < distant.points < close.points <= own.points
        end
        @test count(!isnothing,cache.boxes) == boxes_before
    end
end

@testset "GCQ near leases reject overlapping use" begin
    u = DB.gcq_tensor_rule(DB.edge_gcq_rule([0.5];tol=1e-6))
    v = DB.gl_tensor_rule(8)
    panels = map((0.12,0.24)) do a
        DB.CurvedPanel((0.0,0.0,0.0),(s,t) -> (s,t,a*s*t),u,v;kind=:edge)
    end
    fits = map(DB._fit_curved_surrogate,panels)
    scratch = DB._CurvedGCQNearScratch()
    caches = map((panel,g) -> DB._curved_gcq_near_cache(panel,g;scratch),panels,fits)
    fresh = map(DB._curved_gcq_near_cache,panels,fits)
    targets = map(fits,caches) do g,cache
        [DB._CurvedGLNearTarget(g,cache,(1.08,t,0.3)) for t in range(0.1,0.9;length=36)]
    end
    reference = map(fits,fresh,targets) do g,cache,ts
        rows = zeros(length(panels[1].points),length(ts))
        DB._curved_gcq_near_rows!(rows,g,cache,ts,Val(:sl))
    end
    function attempt(i,cache)
        rows = similar(reference[i])
        try
            DB._curved_gcq_near_rows!(rows,fits[i],cache,targets[i],Val(:sl))
            return isequal(rows,reference[i]) ? :passed : :changed
        catch err
            err isa ArgumentError && occursin("lease is already in use",err.msg) || rethrow()
            return :rejected
        end
    end
    rejected = DB._curved_gcq_near_lease_rejections()
    DB._curved_gcq_acquire_lease(scratch.in_use)
    try
        @test attempt(1,caches[1]) === :rejected
        @test attempt(2,caches[2]) === :rejected
        @test_throws ArgumentError DB._curved_gcq_near_cache(panels[1],fits[1];scratch)
    finally
        scratch.in_use[] = false
    end
    @test DB._curved_gcq_near_lease_rejections() == rejected+3
    @test_throws DimensionMismatch DB._curved_gcq_near_rows!(zeros(1,1),fits[1],caches[1],targets[1],Val(:sl))
    for (i,j,cache1,cache2) in ((1,1,fresh[1],fresh[1]),(1,2,caches...))
        rejected = DB._curved_gcq_near_lease_rejections()
        first = Threads.@spawn [attempt(i,cache1) for _ in 1:4]
        second = Threads.@spawn [attempt(j,cache2) for _ in 1:4]
        results = [fetch(first); fetch(second)]
        @test all(r -> r in (:passed,:rejected),results)
        @test :passed in results
        @test DB._curved_gcq_near_lease_rejections() == rejected+count(==(:rejected),results)
    end
end

@testset "GCQ local rectangle shares a stable source expansion" begin
    u = DB.gcq_tensor_rule(DB.edge_gcq_rule([0.5];tol=1e-6))
    v = DB.gl_tensor_rule(12)
    chart(s,t) = (s,t,0.08sin(5s)*sin(3t))
    panel = DB.CurvedPanel((0.0,0.0,0.0),chart,u,v;kind=:edge)
    g = DB._fit_curved_surrogate(panel)
    @test maximum(size(g.coeffs)) > 8
    store = DB._curved_gcq_rule_store(panel,g)
    first = DB._curved_gcq_near_cache(panel,g;rule_store=store)
    second = DB._curved_gcq_near_cache(panel,g;rule_store=store)
    original = DB._curved_gcq_near_cache(panel,g;local_geometry=false)
    bounds = (0.0,0.0625,0.5,0.5625)
    target = DB._CurvedGLNearTarget((0.0,0.53),(0.0,0.0,1e-4),(0.0,0.0,1.0))
    for kernel in (Val(:sl),Val(:dt))
        for work in (first.work,second.work,original.work)
            fill!(work.fine,0.0)
            fill!(work.grouped,0.0)
            DB._curved_gcq_local_box!(work,g,DB._CurvedGCQLocalTarget(panel,g,target,kernel),bounds,kernel,false)
        end
        @test first.work.fine == second.work.fine
        @test sum(abs,first.work.fine-original.work.fine) <= 1e-12sum(abs,original.work.fine)
    end
    @test count(!isnothing,store.local_patches.slots) == 1
end

@testset "GCQ own-axis construction publishes complete moments" begin
    u = DB.gcq_tensor_rule(DB.edge_gcq_rule([0.5];tol=1e-6))
    v = DB.gl_tensor_rule(12)
    shared = DB._CurvedGCQOwnAxisStore()
    a = DB._CurvedGCQOwnTables(u,v,24,shared)
    b = DB._CurvedGCQOwnTables(u,v,24,shared)
    private = DB._CurvedGCQOwnTables(u,v,24)
    interval = (0.0,0.0625)
    moment(tables) = DB._curved_gcq_own_axis(tables.moments,tables.profiles[1],1,u,interval,true)
    first = Threads.@spawn moment(a)
    second = Threads.@spawn moment(b)
    published = fetch(first)
    expected = moment(private)
    @test published === fetch(second)
    @test (@inferred Nothing moment(a)) === published
    @test published !== a.moments.u[1]
    @test published !== b.moments.u[1]
    @test published.fine == expected.fine
    @test published.lower == expected.lower
end
