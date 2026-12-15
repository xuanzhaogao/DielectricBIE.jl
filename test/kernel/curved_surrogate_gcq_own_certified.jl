using Test, LinearAlgebra
using FastGaussQuadrature: gaussjacobi, gausslegendre
import DielectricBIE as DB

# Direct Gauss-Jacobi integration at the weighted endpoint and
# ordinary Duffy triangles about the target in its interior rectangle.
# Form the two cardinal polynomials directly from their native nodes.
function gcq_own_fallback_reference(panel,c,power,order)
    a,b = 0.1,0.14
    z,w = gausslegendre(order)
    x,w = (1 .+ z)./2,w./2
    zj,wj = gaussjacobi(order,0.0,power)
    xj,wj = (1 .+ zj)./2,wj./2^(1+power)
    ru,rv = panel.ru,panel.rv
    p,q = length(ru.z0),length(rv.x)
    sl,dt = zeros(p*q*length(ru.segs)),zeros(p*q*length(ru.segs))
    cardinals(t,rule) = [prod((t-rule[j])/(rule[i]-rule[j]) for j in eachindex(rule) if i != j)
                        for i in eachindex(rule)]
    function accumulate(k,du,dv,measure)
        u,v = c[1]+du,c[2]+dv
        l,r = ru.segs[k]
        L = cardinals(2(u-l)/(r-l)-1,ru.z0)
        M = cardinals(v,rv.x)
        h = a*du^2+b*dv^2
        distance = sqrt(du^2+dv^2+h^2)
        jac = sqrt(1+(2a*du)^2+(2b*dv)^2)
        s = measure*jac/(4π*distance)
        d = -s*h/distance^2
        first = (k-1)*p*q
        for i in 1:p,j in 1:q
            idx = first+(i-1)*q+j
            sl[idx] += s*L[i]*M[j]
            dt[idx] += d*L[i]*M[j]
        end
        return nothing
    end
    left = c[1]/2
    for piece in 0:3,i in eachindex(xj),j in eachindex(x)
        v = (piece+x[j])/4
        accumulate(1,left*xj[i]-c[1],v-c[2],left^(1+power)*wj[i]*w[j]/4)
    end
    for (k,(l,r)) in enumerate(ru.segs)
        k == 1 && continue
        for piece in 0:3,i in eachindex(x),j in eachindex(x)
            u = l+(r-l)*x[i]
            v = (piece+x[j])/4
            accumulate(k,u-c[1],v-c[2],(r-l)*w[i]*w[j]*u^power/4)
        end
    end
    right = last(ru.segs[1])
    corners = ((left,0.0),(right,0.0),(right,1.0),(left,1.0))
    for k in eachindex(corners)
        x0,x1 = corners[k].-c,corners[mod1(k+1,4)].-c
        area = abs(x0[1]*x1[2]-x0[2]*x1[1])
        for piece in 0:3,i in eachindex(x),j in eachindex(x)
            theta = (piece+x[j])/4
            du,dv = x[i].*((1-theta).*x0 .+ theta.*x1)
            u = c[1]+du
            accumulate(1,du,dv,area*x[i]*w[i]*w[j]*u^power/4)
        end
    end
    # This fixture's fine nodes are the native weighted nodes.
    scale = repeat(diag(ru.P);inner=q)
    return sl.*scale,dt.*scale
end

@testset "GCQ own moments share published axes across leases" begin
    z,w = gausslegendre(6)
    u = vcat((1 .+ z)./4,(3 .+ z)./4)
    rv = DB.gl_tensor_rule(12)
    function weighted_rule(power)
        return DB.TensorRule1D(u,zeros(length(u)),[(0.0,0.5),(0.5,1.0)],z,w,
                               Matrix(Diagonal(u.^(-power))),power)
    end
    ru = weighted_rule(-1/3)
    shared = DB._CurvedGCQOwnRuleStore()
    leases = ntuple(_ -> DB._CurvedGCQNearScratch(;own_rule_store=shared),2)
    first,second = map(lease -> DB._curved_gcq_own_tables!(lease.own,ru,rv,24),leases)
    baseline = DB._curved_gcq_own_tables!(nothing,ru,rv,24)
    @test first.moments.basis !== second.moments.basis
    for (rule,weighted) in ((ru,true),(rv,false))
        axis(tables) = DB._curved_gcq_own_axis(tables.moments,tables.profiles[1],1,rule,(0.0,0.6),weighted)
        a,b,ref = map(axis,(first,second,baseline))
        @test a === b
        @test isequal(a.fine,ref.fine) && isequal(a.lower,ref.lower)
    end
    unweighted(tables,interval) =
        DB._curved_gcq_own_axis(tables.moments,tables.profiles[1],1,rv,interval,false)
    for i in 1:256
        interval = (i/1024,(i+128)/1024)
        unweighted(first,interval)
        unweighted(baseline,interval)
    end
    interval = (257/1024,385/1024)
    a,b,ref = map(tables -> unweighted(tables,interval),(first,second,baseline))
    @test a === b
    @test isequal(a.fine,ref.fine) && isequal(a.lower,ref.lower)
    @test !haskey(baseline.moments.unweighted,(1,interval))
    changed = DB._curved_gcq_own_tables!(leases[2].own,weighted_rule(1.4),rv,24)
    @test first.moments.shared !== changed.moments.shared
end

@testset "GCQ own-strip budget and exact fallback" begin
    z,w = gausslegendre(6)
    u = vcat((1 .+ z)./4,(3 .+ z)./4)
    rv = DB.gl_tensor_rule(12)
    c = (0.25,0.61)
    chart(s,t) = (s,t,0.1(s-c[1])^2+0.14(t-c[2])^2)
    normal = (0.0,0.0,1.0)
    target = DB._CurvedGLNearTarget(c,(0.0,0.0,0.0),normal;normal_at_foot=true)
    process_before = DB._curved_gcq_own_fallbacks()
    forced = 0
    scratch = DB._CurvedGCQNearScratch()
    for power in (-1/3,1.4,2.0,3.25)
        ru = DB.TensorRule1D(u,zeros(length(u)),[(0.0,0.5),(0.5,1.0)],z,w,
                             Matrix(Diagonal(u.^(-power))),power)
        panel = DB.CurvedPanel((0.0,0.0,0.0),chart,ru,rv;kind=:edge)
        g = DB._fit_curved_surrogate(panel)
        coarse = gcq_own_fallback_reference(panel,c,power,32)
        exact = gcq_own_fallback_reference(panel,c,power,44)
        cache = DB._curved_gcq_near_cache(panel,g)
        for (k,kernel) in enumerate((Val(:sl),Val(:dt)))
            ref = exact[k]
            @test sum(abs,coarse[k]-ref) <= 2e-13sum(abs,ref)
            rows = zeros(length(panel.points),1)
            tiers = [:unset]
            depths = power < 0 ? (0,1) : ()
            for depth in depths
                before = DB._curved_gcq_own_fallbacks(cache)
                DB._curved_gcq_own_rows!(rows,g,cache,[target],kernel,tiers;max_depth=depth)
                @test only(tiers) === :exact_self
                @test DB._curved_gcq_own_fallbacks(cache) == before+1
                @test sum(abs,vec(rows)-ref) <= 1e-12sum(abs,ref)
                forced += 1
            end
            before = DB._curved_gcq_own_fallbacks()
            # A nondefault tree depth uses the scalar walk in the
            # other caller of the checked own-strip routine.
            for walk in (cache,DB._curved_gcq_near_cache(panel,g;max_depth=4,scratch))
                stream_before = DB._curved_gcq_own_fallbacks(walk)
                DB._curved_gcq_near_rows!(rows,g,walk,[target],kernel;tiers)
                @test only(tiers) === :self
                @test DB._curved_gcq_own_fallbacks(walk) == stream_before
                @test sum(abs,vec(rows)-ref) <= 1e-12sum(abs,ref)
            end
            @test DB._curved_gcq_own_fallbacks() == before
        end
    end
    @test DB._curved_gcq_own_fallbacks() == process_before+forced
    Threads.atomic_add!(DB._CURVED_GCQ_OWN_FALLBACKS,-forced)
end

@testset "GCQ own-strip projection on a graded chart" begin
    ru = DB.gcq_tensor_rule(DB.edge_gcq_rule([1.4];tol=1e-6))
    rv = DB.gl_tensor_rule(12)
    function cylinder(u,v)
        rate = typeof(v)(log(20.0))
        θ = (2π/3)*(expm1(rate*v)/expm1(rate)-0.5)
        return cos(θ)-1,sin(θ),0.2u
    end
    panel = DB.CurvedPanel((0.0,0.0,0.0),cylinder,ru,rv;kind=:edge)
    g = DB._fit_curved_surrogate(panel)
    @test g !== nothing
    @test !DB._curved_gcq_monotone_projection(g)
    @test DB._curved_gcq_own_chord_projection(g)

    # The endpoints span the x direction, but x'(u) reverses at
    # the center for the sum of the first and third Chebyshev modes.
    coeffs = fill(zero(DB._CurvedCoeff),4,2)
    coeffs[2,1] = coeffs[4,1] = DB._CurvedCoeff(1,0,0)
    coeffs[1,2] = DB._CurvedCoeff(0,1,0)
    folded = DB._CurvedSurrogate(panel,1.0,coeffs)
    @test !DB._curved_gcq_own_chord_projection(folded)
end
