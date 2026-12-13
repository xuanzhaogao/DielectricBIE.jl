using Test, LinearAlgebra, DielectricBIE
import DielectricBIE as DB
using FastGaussQuadrature: gausslegendre

function gcq_fold_reference(gap, v_target, normal, power)
    nodes, weights = gausslegendre(48)
    # Integrate from the opposite edge using s=1-u to resolve its small gap.
    levels = exponent(0.5) - exponent(gap)
    cuts = [0.0; ldexp.(gap, 0:levels-1); 0.5]
    a_v, b_v = v_target, 1-v_target
    return sum(zip(cuts[1:end-1], cuts[2:end])) do (a,b)
        half = (b-a)/2
        integral = sum(eachindex(nodes)) do i
            s = muladd(half, nodes[i] + 1, a)
            u = 1-s
            x, z = u*(s+gap), u*s*(0.5-s)
            xu, zu = gap-1+2s, (2s-1)*(0.5-s)+u*s
            r = hypot(x,z)
            nd = -normal[1]*x - normal[3]*z
            # The v integral of (r²+(v-v_target)²)^(-3/2) is exact.
            v_integral = (a_v/hypot(r,a_v) + b_v/hypot(r,b_v))/r^2
            weights[i]*u^power*hypot(xu, zu)*nd*v_integral/(4π)
        end
        return half*integral
    end
end

@testset "GCQ double layer across a folded chart" begin
    gap = 2.0^-26
    nodes, weights = gausslegendre(8)
    x = vcat((1 .+ nodes)./4, (3 .+ nodes)./4)
    power = -1/3
    segments = [(0.0,0.5), (0.5,1.0)]
    ru = DB.TensorRule1D(x, zeros(length(x)), segments, nodes, weights,
                         Matrix(Diagonal(x.^(-power))), power)
    rv = DB.gl_tensor_rule(8)
    chart(u,v) = (u*(1-u)+gap*u, v, u*(1-u)*(u-0.5))
    panel = DB.CurvedPanel((0.0,0.0,0.0), chart, ru, rv; kind=:edge)

    # Use the exact polynomial coefficients so fitting error is absent at the gap.
    coeffs = zeros(DB._CurvedCoeff, 4, 2)
    coeffs[:,1] = [DB._CurvedCoeff(1/8+gap/2, 0.5, 0.0),
                   DB._CurvedCoeff(gap/2, 0.0, 1/32),
                   DB._CurvedCoeff(-1/8, 0.0, 0.0),
                   DB._CurvedCoeff(0.0, 0.0, -1/32)]
    coeffs[1,2] = DB._CurvedCoeff(0.0, 0.5, 0.0)
    g = DB._CurvedSurrogate(panel, 1.0, coeffs)
    v_target = 0.6
    scale = hypot(0.5, 1+gap)
    normal = (0.5/scale, 0.0, (1+gap)/scale)
    target = DB._CurvedGLNearTarget((0.0,v_target), (0.0,0.0,0.0), normal; normal_at_foot=true)
    density = repeat([u > 0.5 ? u^power : 0.0 for u in x]; inner=length(rv.x))
    reference = gcq_fold_reference(gap, v_target, normal, power)
    rows = zeros(length(panel.points),1)
    for (name, options) in (("root strips", (; max_depth=0)), ("default depth", (;)))
        @testset "$name" begin
            cache = DB._curved_gcq_near_cache(panel, g; options...)
            DB._curved_gcq_near_rows!(rows, g, cache, [target], Val(:dt))
            @test dot(vec(rows), density) ≈ reference rtol=1e-12
        end
    end
end
