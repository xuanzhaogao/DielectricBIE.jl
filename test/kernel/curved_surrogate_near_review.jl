_near_review_unit(v) = v ./ norm(v)

# Reparameterize the existing torus chart onto the review's small inner patch.
_review_map(::Val{:small_torus}, u, v) = _review_map(Val(:torus), 1.2u, 24+2v)
_review_displacement(::Val{:small_torus}, (u,v), (du,dv), n) =
    _review_displacement(Val(:torus), (1.2u,24+2v), (1.2du,2dv), n)

_review_map(::Val{:graded_square}, u, v) =
    (u + 0.8*(u-0.5)^2, (v-0.5)*(1-1.6*(u-0.5)), zero(u))

function _review_displacement(::Val{:graded_square}, (u,v), (du,dv), n)
    step = ((1+1.6*(u-0.5)+0.8du)*du,
            (1-1.6*(u-0.5))*dv - 1.6du*(v-0.5+dv), 0.0)
    return step, 0.0
end

function _near_review_solid_angle(x, A, B, C)
    a, b, c = A .- x, B .- x, C .- x
    la, lb, lc = norm(a), norm(b), norm(c)
    return 2atan(dot(a,_review_cross(b,c)),la*lb*lc + dot(a,b)*lc + dot(a,c)*lb + dot(b,c)*la)
end

function _near_review_flat_reference(c, h, e)
    return setprecision(BigFloat,128) do
        u = (big(1),big(0),big(0))
        v = big.(e)
        x = big(c[1]).*u .+ big(c[2]).*v .+ (big(0),big(0),big(h))
        a = (big(0),big(0),big(0))
        b = u .+ v
        angle = _near_review_solid_angle(x,a,u,b) + _near_review_solid_angle(x,a,b,v)
        return Float64(-angle/(4big(π)))
    end
end

@testset "Solid angle of sheared GL panels" begin
    DB = DielectricBIE
    for angle in (30,45), p in (8,12,16)
        e = (cosd(angle),sind(angle),0.0)
        rule = DB.gl_tensor_rule(p)
        panel = DB.CurvedPanel((0.0,0.0,0.0),(u,v) -> (u+e[1]*v,e[2]*v,zero(u)),rule,rule)
        g = DB._fit_curved_surrogate(panel)
        work = DB._CurvedGLNearWorkspace(panel)
        row = zeros(p^2)
        for c in ((0.37,0.61),(1e-3,0.45),(1e-3,0.999)), h in (1e-1,1e-4,1e-8), sign in (-1,1)
            z = sign*h
            t = DB._CurvedGLNearTarget(c,(0.0,0.0,z),(0.0,0.0,1.0))
            DB._curved_gl_near_row!(row,g,work,t,Val(:dt))
            @test abs(sum(row)-_near_review_flat_reference(c,z,e)) <= 1e-13
        end
    end
end

# Use the exact chart's displacement and an independently graded Duffy fan.
# The product Gauss rule covers each triangle without using the near strips.
function _near_review_reference(kind, P, c, w, n, order)
    x = P.ru.x
    p = length(x)
    bw = [inv(prod(x[i]-x[k] for k in eachindex(x) if i != k)) for i in eachindex(x)]
    z, weights = gausslegendre(order)
    t, weights = (z .+ 1)./2, weights./2
    yu, yv = P.dmap(c...)
    physical((a,b)) = a.*yu .+ b.*yv
    corners = ((0.0,0.0),(1.0,0.0),(1.0,1.0),(0.0,1.0))
    gap = norm(w)
    sl, dt = zeros(p^2), zeros(p^2)
    piece_sl, piece_dt = similar(sl), similar(dt)
    rem_sl, rem_dt = zeros(p^2), zeros(p^2)
    L, M = zeros(p), zeros(p)
    for face in 1:4
        a, b = corners[face].-c, corners[mod1(face+1,4)].-c
        area = abs(a[1]*b[2]-a[2]*b[1])
        iszero(area) && continue
        edge = b.-a
        A, E = physical(a), physical(edge)
        foot = clamp(-dot(A,E)/dot(E,E),0.0,1.0)
        acuts = _review_cuts(foot,max(norm(A.+foot.*E)/norm(E),1e-14))
        rcuts = _review_cuts(0.0,gap/max(norm(A),norm(physical(b))))
        for j in 1:length(acuts)-1, i in 1:length(rcuts)-1
            fill!(piece_sl,0.0)
            fill!(piece_dt,0.0)
            a0, r0 = acuts[j], rcuts[i]
            da, dr = acuts[j+1]-a0, rcuts[i+1]-r0
            for l in eachindex(t)
                ray = a .+ (a0+da*t[l]).*edge
                for q in eachindex(t)
                    r = r0+dr*t[q]
                    δ = r.*ray
                    uv = c.+δ
                    step, _ = _review_displacement(kind,c,δ,n)
                    d = w.-step
                    r2 = dot(d,d)
                    tu, tv = P.dmap(uv...)
                    s = r*area*da*dr*weights[l]*weights[q]*norm(_review_cross(tu,tv))/(4π*sqrt(r2))
                    qdt = s*dot(n,d)/r2
                    _review_cardinal!(L,x,bw,uv[1])
                    _review_cardinal!(M,x,bw,uv[2])
                    for u in 1:p
                        offset = (u-1)*p
                        @inbounds @simd for v in 1:p
                            cardinal = L[u]*M[v]
                            piece_sl[offset+v] += cardinal*s
                            piece_dt[offset+v] += cardinal*qdt
                        end
                    end
                end
            end
            for (row,rem,piece) in ((sl,rem_sl,piece_sl),(dt,rem_dt,piece_dt))
                @inbounds for k in eachindex(row)
                    term = piece[k]-rem[k]
                    total = row[k]+term
                    rem[k] = (total-row[k])-term
                    row[k] = total
                end
            end
        end
    end
    return sl, dt
end

_near_review_l1(actual,ref) = sum(abs,actual.-ref)/sum(abs,ref)

function _near_review_check(kind,P,g,t,c,w)
    DB = DielectricBIE
    lo = _near_review_reference(kind,P,c,w,t.n,24)
    hi = _near_review_reference(kind,P,c,w,t.n,36)
    work = DB._CurvedGLNearWorkspace(P)
    row = zeros(length(P.points))
    cache = DB._curved_gl_near_cache(P,g)
    rows = zeros(length(P.points),1)
    for (kernel,old,ref) in zip((Val(:sl),Val(:dt)),lo,hi)
        @test _near_review_l1(old,ref) <= 2e-13
        DB._curved_gl_near_row!(row,g,work,t,kernel)
        @test _near_review_l1(row,ref) <= 1e-12
        DB._curved_gl_near_rows!(rows,g,cache,[t],kernel)
        @test _near_review_l1(vec(rows),ref) <= 1e-12
    end
end

function _near_review_frame(P,c)
    yu, yv = P.dmap(c...)
    n = _near_review_unit(_review_cross(yu,yv))
    τ = _near_review_unit(yu)
    σ = _review_cross(n,τ)
    return yu,yv,n,τ,σ
end

@testset "Curved strips against exact-chart cardinal rows" begin
    DB = DielectricBIE
    # Interior, near-edge and near-corner targets with a non-normal kernel direction.
    for (p,c,h) in ((8,(0.37,0.61),1e-4),(12,(1e-3,0.45),1e-4),(16,(1e-3,0.999),0.1))
        kind = Val(:skew)
        P = _review_panel(DB,kind,p)
        g = DB._fit_curved_surrogate(P)
        _, _, n, τ, σ = _near_review_frame(P,c)
        nt = _near_review_unit(n .+ 0.4.*τ .- 0.3.*σ)
        w = (h*g.diameter).*n
        t = DB._CurvedGLNearTarget(c,w,nt)
        _near_review_check(kind,P,g,t,c,w)
    end

    for (kind,c,h,side) in ((Val(:skew),(0.0,0.45),1e-4,1),
                             (Val(:small_sphere),(0.0,0.0),1e-4,-1))
        P = _review_panel(DB,kind,8)
        g = DB._fit_curved_surrogate(P)
        yu,yv,n,τ,σ = _near_review_frame(P,c)
        outward = c[2] == 0 ? -1 .* _near_review_unit(_near_review_unit(yu).+_near_review_unit(yv)) :
                               -1 .* _near_review_unit(yu.-(dot(yu,yv)/dot(yv,yv)).*yv)
        w = (h*g.diameter).*(cosd(30).*outward .+ (side*sind(30)).*n)
        t = DB._CurvedGLNearTarget(c,w,_near_review_unit(n .+ 0.4.*τ .- 0.3.*σ))
        _near_review_check(kind,P,g,t,c,w)
    end

    # The first GL node of the top neighbour is close to the source corner.
    kind = Val(:skew)
    P = _review_panel(DB,kind,8)
    g = DB._fit_curved_surrogate(P)
    anchor = _review_map(kind,0.0,1.0)
    Q = DB.CurvedPanel(anchor,(u,v) -> _review_map(kind,u,1+v).-anchor,P.ru,P.rv)
    t = DB._CurvedGLNearTarget(g,Q.points[1],Q.normals[1];owner=(Q,1))
    w = Tuple(Float64.(big.(Q.anchor).+big.(Q.lpoints[1]).-_review_map(kind,big.(t.c)...)))
    _near_review_check(kind,P,g,t,t.c,w)

    # A second curvature sign exercises the strip rule on the small torus.
    kind = Val(:small_torus)
    P = _review_panel(DB,kind,12)
    g = DB._fit_curved_surrogate(P)
    c = (0.37,0.61)
    _, _, n, τ, _ = _near_review_frame(P,c)
    w = (-1e-4*g.diameter).*n
    t = DB._CurvedGLNearTarget(c,w,_near_review_unit(n .+ 0.4.*τ))
    _near_review_check(kind,P,g,t,c,w)
end

@testset "Whole GL fallback on a nonuniform planar chart" begin
    DB = DielectricBIE
    kind = Val(:graded_square)
    P = _review_panel(DB,kind,8)
    g = DB._fit_curved_surrogate(P)
    c = (0.02,0.5)
    w = (0.0,0.0,0.01g.diameter)
    n = _near_review_unit((0.3,0.2,1.0))
    t = DB._CurvedGLNearTarget(c,w,n)
    _near_review_check(kind,P,g,t,c,w)
end

@testset "GL near target contracts" begin
    DB = DielectricBIE
    for kind in (Val(:cylinder4),Val(:small_sphere))
        P = _review_panel(DB,kind,12)
        g = DB._fit_curved_surrogate(P)
        work = DB._CurvedGLNearWorkspace(P)
        row = zeros(length(P.points))
        c = (0.4,0.5)
        _, _, n, _, _ = _near_review_frame(P,c)
        x = _review_map(kind,big.(c)...).+big(1e-6*g.diameter).*big.(n)
        for shift in (1e-3,1e-2)
            bad_foot = (c[1]+shift,c[2])
            w = Tuple(Float64.(x.-_review_map(kind,big.(bad_foot)...)))
            @test_throws ArgumentError DB._curved_gl_near_row!(
                row,g,work,DB._CurvedGLNearTarget(bad_foot,w,n),Val(:sl))
        end
    end

    P = _review_panel(DB,Val(:skew),8)
    g = DB._fit_curved_surrogate(P)
    work = DB._CurvedGLNearWorkspace(P)
    row = zeros(length(P.points))
    c = (0.42,0.53)
    _, _, n, _, _ = _near_review_frame(P,c)
    x = P.anchor.+P.lmap(c...)
    @test_throws ArgumentError DB._curved_gl_near_row!(
        row,g,work,DB._CurvedGLNearTarget(g,x,n),Val(:dt))
    @test_throws ArgumentError DB._CurvedGLNearTarget(g,P.points[1],P.normals[1];owner=(P,1))
    exact = DB._CurvedGLNearTarget(c,(0.0,0.0,0.0),n;normal_at_foot=true)
    @test all(isfinite,DB._curved_gl_near_row!(row,g,work,exact,Val(:dt)))

    Q = DB.CurvedPanel((0.0,0.0,1.0),P.lmap,P.ru,P.rv;dmap=P.dmap)
    @test_throws ArgumentError DB._CurvedGLNearTarget(
        g,Q.points[1].+(0.0,0.0,0.01),Q.normals[1];owner=(Q,1))

    _, _, n, τ, _ = _near_review_frame(P,c)
    w = (1e-4*g.diameter).*n
    tilted = _near_review_unit(n .+ 1e-7.*τ)
    uncertified = DB._CurvedGLNearTarget(c,w,tilted)
    certified = DB._CurvedGLNearTarget(c,w,tilted;normal_at_foot=true)
    d = copy(DB._curved_gl_near_row!(row,g,work,uncertified,Val(:dt)))
    @test _near_review_l1(DB._curved_gl_near_row!(row,g,work,certified,Val(:dt)),d) <= 1e-13
end
