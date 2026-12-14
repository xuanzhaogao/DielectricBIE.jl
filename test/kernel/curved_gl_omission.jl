using DielectricBIE, FastGaussQuadrature, LinearAlgebra, Test

@testset "Certified GL-source omission" begin
    DB = DielectricBIE
    p = 12
    rule = DB.gl_tensor_rule(p)
    zero3 = (0.0, 0.0, 0.0)
    quad = DB.BilinearQuad(zero3, (1.0, 0.0, 0.0), (0.0, 0.75, 0.0), zero3)
    chart = DB._BilinearMap(quad, 0.0, 0.0, 1.0, 1.0, false, (0, 0, 0, 0), UInt(0))
    panel = DB.CurvedPanel(zero3, chart, rule, rule)
    region = DB._curved_gl_omission_region(panel)
    @test !DB._curved_gl_omits(region, (0.5, 0.4, 0.01))
    @test !DB._curved_gl_omits(region, (Inf, 0.0, 0.0))
    @test DB._curved_gl_omits(region, (12.0, -6.0, 3.0))
    @test DB._curved_gl_omits(region, (12.0, -6.0, 0.0))
    @test DB._curved_gl_omission_region(panel;tol=NaN) === nothing
    @test DB._curved_gl_omission_region(DB.CurvedPanel(zero3,chart,rule,rule;kind=:edge)) === nothing

    # Agreement at every density node does not enclose the chart between nodes.
    ripple(u, v) = (u, 0.75v, 10prod(u - x for x in rule.x) * v * (1-v))
    unresolved = DB.CurvedPanel(zero3, ripple, rule, rule)
    @test !DB._curved_gl_omits(DB._curved_gl_omission_region(unresolved), (12.0, -6.0, 3.0))

    graph(u,v) = (u,0.75v,u^2/8)
    graph_jacobian(u) = 0.75sqrt(1+(u/4)^2)
    graph_rule = DB.gl_tensor_rule(16)
    spatial = DB.CurvedPanel(zero3,graph,graph_rule,graph_rule)
    graph_center = DB._CurvedCoeff(graph(0.5,0.5))
    # |u-1/2| <= a on either ellipse, and the roots of the extended
    # squared measure are at u=±4i. The control is independent of the fit.
    function graph_bound(rho)
        a = (rho+inv(rho))/4
        a < 4 || return (Inf,Inf)
        return (nextfloat(sqrt(a^2+(0.75a)^2+(a*(1+a)/8)^2)),
                nextfloat(graph_jacobian(0.5+a)))
    end
    dy,dw,slack = zero(BigFloat),zero(BigFloat),zero(BigFloat)
    deltas = Vector{DB._CurvedCoeff}(undef,length(spatial.points))
    for (i,u) in enumerate(graph_rule.x), (j,v) in enumerate(graph_rule.x)
        k = (i-1)*length(graph_rule.x)+j
        delta = graph(big(u),big(v)).-big.(spatial.points[k])
        dy = max(dy,norm(delta))
        deltas[k] = DB._CurvedCoeff(Float64.(delta))
        slack = max(slack,norm(delta.-big.(Tuple(deltas[k]))))
        w = big(graph_rule.w[i])*big(graph_rule.w[j])*graph_jacobian(big(u))
        dw = max(dw,abs(w/big(spatial.weights[k])-1))
    end
    extent = map(graph_bound,DB._CURVED_OMISSION_RADII)
    direction = DB._CurvedCoeff(-0.125,0.0,1.0)
    depth = map(rho -> nextfloat(((rho+inv(rho))/4)^2/8),DB._CURVED_OMISSION_RADII)
    enclosure = DB._CurvedGLOmissionEnclosure(graph_center,graph_bound(1)[1],
        extent,nextfloat(Float64(dy)),nextfloat(Float64(dw)),0,direction,depth,
        deltas,nextfloat(Float64(slack+BigFloat(2)^(-70))))
    spatial_region = DB._curved_gl_omission_region(spatial,enclosure)
    @test !DB._curved_gl_omits(spatial_region,(0.5,0.375,0.02))
    @test DB._curved_gl_omits(spatial_region,(24.0,-8.0,4.0))

    function mode_values(rule)
        x = rule.x
        h = length(x) ÷ 2
        out = ones(length(x),h+1)
        out[:, 2] .= 2 .* x .- 1
        for n in 1:h-1
            out[:, n+2] .= ((2n+1) .* out[:, 2] .* out[:, n+1] .- n .* out[:, n]) ./ (n+1)
        end
        return kron(out, out)
    end

    function reference(chart,jacobian,rule,target,normal,order)
        z, w = gausslegendre(order)
        q = (z .+ 1) ./ 2
        E = [prod((u-rule.x[k]) / (rule.x[i]-rule.x[k]) for k in eachindex(rule.x) if k != i)
             for u in q, i in eachindex(rule.x)]
        L = kron(E, E)
        values = [(target .- chart(u, v), jacobian(u)*wu*wv/4)
                  for (v,wv) in zip(q,w), (u,wu) in zip(q,w)]
        ordered = vec(values)
        sl = [wq / norm(r) for (r,wq) in ordered]
        dt = [wq * dot(r,normal) / norm(r)^3 for (r,wq) in ordered]
        return (transpose(L)*sl, transpose(L)*dt)
    end

    for (source,jacobian,targets) in ((panel,u -> 0.75,((12.0,-6.0,3.0),(12.0,-6.0,0.0))),
                                       (spatial,graph_jacobian,((24.0,-8.0,4.0),)))
        modes = mode_values(source.ru)
        for target in targets
            d = target .- source.lmap(0.5,0.5)
            normals = ((0.0,0.0,1.0),(1.0,0.0,0.0),normalize([d[2],-d[1],0.0]))
            for normal in normals
                coarse, fine = map(q -> reference(source.lmap,jacobian,source.ru,target,normal,q),(32,42))
                r = [target .- y for y in source.points]
                sl = [w/norm(d) for (w,d) in zip(source.weights,r)]
                dt = [w*dot(d,normal)/norm(d)^3 for (w,d) in zip(source.weights,r)]
                for (node, low, high) in zip((sl, dt), coarse, fine)
                    scale = transpose(abs.(modes))*abs.(high)
                    error = abs.(transpose(modes)*(node-high))
                    increment = abs.(transpose(modes)*(low-high))
                    @test all(increment .<= 5e-14 .* scale)
                    @test all(error .<= 1e-12 .* scale)
                end
            end
        end
    end
end
