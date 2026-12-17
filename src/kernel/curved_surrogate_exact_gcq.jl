# Exact-chart fallback for a GCQ × GL source. Work in the fine
# segment basis and assess convergence after projection to the
# panel's own density cardinals.
struct _CurvedGCQExactWork
    ru::TensorRule1D
    rv::TensorRule1D
    fine::Matrix{Float64}
    fine_error::Matrix{Float64}
    u_cardinals::Vector{Float64}
    v_cardinals::Vector{Float64}
    comparison::Vector{Float64}
    rules::Dict{Int,Tuple{Vector{Float64},Vector{Float64}}}
    weighted_rules::Dict{Int,Tuple{Vector{Float64},Vector{Float64}}}
end

const _CURVED_GCQ_EXACT_COMPOSITE_EXITS = Threads.Atomic{Int}(0)

_curved_gcq_exact_composite_exits() = _CURVED_GCQ_EXACT_COMPOSITE_EXITS[]

# The graded local map integrates a path to preserve tiny Float64
# offsets across the seam. The lifted patch can form their differences
# directly. Keep the placed displacement at the foot and use the same
# patch for the self normal and for every quadrature chord.
struct _CurvedGCQGradedEvaluation{F}
    chart::F
    c::NTuple{2,BigFloat}
    origin::NTuple{3,BigFloat}
    w::NTuple{3,BigFloat}
    n::NTuple{3,BigFloat}
    displacement::NTuple{3,BigFloat}
    numerator::NTuple{2,BigFloat}
end

_curved_gcq_exact_evaluation(panel,target) = target

function _curved_gcq_exact_evaluation(panel,target::_CurvedExactTarget{BigFloat})
    panel.lmap isa _CurvedGradedLocalMap || return target
    chart = _curved_gl_self_direct_lift(panel.lmap)
    u,v = target.c
    origin = chart(u,v)
    n = target.n
    if target.on
        yu = _map_derivative(s -> chart(s,v),u)
        yv = _map_derivative(s -> chart(u,s),v)
        cross = _cross3(yu,yv)
        n = cross ./ _norm3(cross)
        _dot3(n,target.n) < 0 && (n = .-n)
    end
    displacement = ntuple(_ -> BigFloat(),Val(3))
    numerator = ntuple(_ -> BigFloat(),Val(2))
    return _CurvedGCQGradedEvaluation(chart,target.c,BigFloat.(origin),target.w,n,displacement,numerator)
end

# These are the operations Base uses for BigFloat, with row-owned result
# storage. MPFR permits the result to alias an operand of each operation.
for (name,op) in ((:_curved_gcq_mpfr_sub!,:mpfr_sub),(:_curved_gcq_mpfr_mul!,:mpfr_mul),
                  (:_curved_gcq_mpfr_add!,:mpfr_add))
    @eval @inline function $name(result,a,b,rounding)
        ccall(($(QuoteNode(op)),Base.MPFR.libmpfr),Cint,
              (Ref{BigFloat},Ref{BigFloat},Ref{BigFloat},Base.MPFR.MPFRRoundingMode),result,a,b,rounding)
        return nothing
    end
end

@inline function _curved_gcq_graded_numerator!(target,d,::Val{:dt},rounding)
    sum,term = target.numerator
    _curved_gcq_mpfr_mul!(sum,target.n[1],d[1],rounding)
    for i in 2:3
        _curved_gcq_mpfr_mul!(term,target.n[i],d[i],rounding)
        _curved_gcq_mpfr_add!(sum,sum,term,rounding)
    end
    return Float64(sum)
end

_curved_gcq_graded_numerator!(target,d,::Val{:sl},rounding) = 0.0

@inline function _curved_exact_displacement(panel,target::_CurvedGCQGradedEvaluation,Δ,::Val{K}) where K
    y = target.chart(target.c[1]+Δ[1],target.c[2]+Δ[2])
    # Keep scratch out of the chart callback. If its output arithmetic
    # differs from the row's working precision, use the ordinary formula.
    d = target.displacement
    if !(y isa NTuple{3,BigFloat}) || precision(d[1]) != precision(BigFloat)
        chord = target.w .- (y .- target.origin)
        nd = K === :dt ? Float64(_dot3(target.n,chord)) : 0.0
        return Tuple(Float64.(chord)),nd
    end
    rounding = Base.MPFR.rounding_raw(BigFloat)
    for i in 1:3
        _curved_gcq_mpfr_sub!(d[i],y[i],target.origin[i],rounding)
        _curved_gcq_mpfr_sub!(d[i],target.w[i],d[i],rounding)
    end
    return Float64.(d),_curved_gcq_graded_numerator!(target,d,Val(K),rounding)
end

function _CurvedGCQExactWork(panel)
    ru, rv = panel.ru, panel.rv
    fine_size = (length(rv.x),size(ru.P,1))
    return _CurvedGCQExactWork(ru,rv,zeros(fine_size),zeros(fine_size),
        zeros(length(ru.z0)),zeros(length(rv.x)),zeros(length(panel.points)),Dict(),Dict())
end

@inline function _curved_gcq_exact_accumulate!(work,panel,k,u,v,weight,::Val{Compensate}) where Compensate
    ru,rv = panel.ru,panel.rv
    left,right = ru.segs[k]
    L,M = work.u_cardinals,work.v_cardinals
    s = _barycentric!(L,ru.z0,ru.bw,2(u-left)/(right-left)-1)
    t = _barycentric!(M,rv.x,rv.bw,v)
    start = (k-1)*length(L)
    factor = weight/(s*t)
    @inbounds for i in eachindex(L)
        value = factor*L[i]
        col = start+i
        @simd for j in eachindex(M)
            current = work.fine[j,col]
            if Compensate
                term = muladd(value,M[j],-work.fine_error[j,col])
                updated = current+term
                work.fine_error[j,col] = (updated-current)-term
                work.fine[j,col] = updated
            else
                work.fine[j,col] = muladd(value,M[j],current)
            end
        end
    end
    return nothing
end

function _curved_gcq_exact_project!(row,work,panel)
    mul!(reshape(row,length(panel.rv.x),length(panel.ru.x)),work.fine,panel.ru.P)
    return row
end

function _curved_gcq_exact_axis_cuts(center,step,lo,hi)
    cuts = [lo,hi]
    lo < center < hi && push!(cuts,center)
    h = max(step,eps(Float64))
    while h < 1
        for t in (center-h,center+h)
            lo < t < hi && push!(cuts,t)
        end
        h *= 2
    end
    return sort!(unique!(cuts))
end

# Use the actual tangent metric to seed graded cells. The cell-order and
# cell-width comparisons are independent of this choice.
function _curved_gcq_exact_rectangles(panel,c,gap,own_cell;banded=false)
    yu,yv = _surrogate_fit_tangents(panel,c...)
    a,b = _norm3(yu),_norm3(yv)
    angle = _norm3(_cross3(yu,yv))/max(a*b,floatmin(Float64))
    du = max(a*angle,eps(Float64)*a,floatmin(Float64))
    dv = max(b*angle,eps(Float64)*b,floatmin(Float64))
    rectangles = Tuple{Int,NTuple{4,Float64}}[]
    for (k,(left,right)) in enumerate(panel.ru.segs)
        if own_cell !== nothing && k == own_cell[1]
            right = own_cell[2]
        end
        right > left || continue
        distance = max(left-c[1],c[1]-right,0.0)*du
        scale = hypot(gap,distance)
        uc = _curved_gcq_exact_axis_cuts(c[1],scale/du,left,right)
        vc = _curved_gcq_exact_axis_cuts(c[2],scale/dv,0.0,1.0)
        for i in 1:length(uc)-1
            l,r = uc[i],uc[i+1]
            while l < r
                # Away from zero, bound the relative width for u^pw.
                upper = panel.ru.pw != 0 && 0 < l < r/2 ? 2l : r
                # Farther longitudinal intervals need fewer transverse cuts.
                # Each layout still goes through the order and width checks.
                cuts = if banded
                    distance = max(l-c[1],c[1]-upper,0.0)*du
                    _curved_gcq_exact_axis_cuts(c[2],hypot(gap,distance)/dv,0.0,1.0)
                else
                    vc
                end
                for j in 1:length(cuts)-1
                    push!(rectangles,(k,(l,upper,cuts[j],cuts[j+1])))
                end
                l = upper
            end
        end
    end
    return rectangles
end

function _curved_gcq_exact_product!(row,work,panel,target,c,rectangles,kernel,order,pieces)
    fill!(work.fine,0.0)
    # Narrow targets can require millions of terms in one segment. Use
    # compensated sums so refining the grid also improves the comparison.
    fill!(work.fine_error,0.0)
    z,w = get!(() -> _curved_gl_near_gauss01(order),work.rules,order)
    power = panel.ru.pw
    zj,wj = iszero(power) ? (z,w) :
        get!(() -> _curved_gcq_jacobi01(order,power),work.weighted_rules,order)
    for (segment,(l,r,b,t)) in rectangles
        du,dv = (r-l)/pieces,(t-b)/pieces
        for iu in 0:pieces-1, iv in 0:pieces-1
            ua,va = muladd(iu,du,l),muladd(iv,dv,b)
            # Keep each subcell's kernel coordinates relative to the foot.
            # Rounding the absolute subcell origins can move a grazing row
            # when only the certificate's widths change.
            delta_u,delta_v = muladd(iu,du,l-c[1]),muladd(iv,dv,b-c[2])
            edge = iszero(ua) && !iszero(power)
            x,wx = edge ? (zj,wj) : (z,w)
            scale_u = edge ? du^(1+power) : du
            for j in eachindex(z), i in eachindex(x)
                u,v = muladd(du,x[i],ua),muladd(dv,z[j],va)
                offset = (muladd(du,x[i],delta_u),muladd(dv,z[j],delta_v))
                rho = edge || iszero(power) ? 1.0 : u^power
                value = _curved_exact_value(panel,target,c,offset,kernel)
                weight = scale_u*dv*wx[i]*w[j]*rho*value
                _curved_gcq_exact_accumulate!(work,panel,segment,u,v,weight,Val(true))
            end
        end
    end
    return _curved_gcq_exact_project!(row,work,panel)
end

function _curved_gcq_exact_fan!(row,work,panel,target,c,cell,kernel,radial,angular,radial_parts,angular_parts)
    target = _curved_gcq_exact_evaluation(panel,target)
    segment,left = cell
    _,right = panel.ru.segs[segment]
    corners = ((left,0.0),(right,0.0),(right,1.0),(left,1.0))
    yu,yv = _surrogate_fit_tangents(panel,c...)
    zr,wr = get!(() -> _curved_gl_near_gauss01(radial),work.rules,radial)
    za,wa = get!(() -> _curved_gl_near_gauss01(angular),work.rules,angular)
    fill!(work.fine,0.0)
    for k in eachindex(corners)
        a,b = corners[k].-c,corners[mod1(k+1,4)].-c
        edge = b.-a
        area = abs(a[1]*b[2]-a[2]*b[1])
        iszero(area) && continue
        a_phys = a[1].*yu .+ a[2].*yv
        edge_phys = edge[1].*yu .+ edge[2].*yv
        speed2 = _dot3(edge_phys,edge_phys)
        center = speed2 > 0 ? clamp(-_dot3(a_phys,edge_phys)/speed2,0.0,1.0) : 0.0
        scale = speed2 > 0 ? _norm3(a_phys .+ center.*edge_phys)/sqrt(speed2) : 0.0
        lo,hi = scale > 0 ? (asinh(-center/scale),asinh((1-center)/scale)) : (0.0,1.0)
        parts = max(1,ceil(Int,(hi-lo)/1.5))*angular_parts
        angle_width = (hi-lo)/parts
        for it in 0:parts-1, ir in 0:radial_parts-1
            for j in eachindex(za), i in eachindex(zr)
                τ = muladd(angle_width,it+za[j],lo)
                t,dt = scale > 0 ? (muladd(scale,sinh(τ),center),scale*cosh(τ)) : (τ,1.0)
                r = (ir+zr[i])/radial_parts
                offset = (r*muladd(t,edge[1],a[1]),r*muladd(t,edge[2],a[2]))
                u,v = c.+offset
                value = _curved_exact_value(panel,target,c,offset,kernel)
                weight = area*r*dt*angle_width*wr[i]*wa[j]*u^panel.ru.pw*value/radial_parts
                _curved_gcq_exact_accumulate!(work,panel,segment,u,v,weight,Val(false))
            end
        end
    end
    return _curved_gcq_exact_project!(row,work,panel)
end

@inline function _curved_gcq_exact_difference(row,compare)
    return sum(i -> abs(row[i]-compare[i]),eachindex(row))
end

_curved_gcq_exact_norm(row,::Nothing) = sum(abs,row)
_curved_gcq_exact_norm(row,companion) = sum(i -> abs(row[i]+companion[i]),eachindex(row))

# The common rule is compared against a different order at the same
# widths and against finer widths at the same order.
function _curved_gcq_exact_products!(row,work,panel,target,c,rectangles,kernel,
                                    relative=1.25e-13,companion=nothing)
    target = _curved_gcq_exact_evaluation(panel,target)
    comparison = work.comparison
    order = max(target isa _CurvedGCQGradedEvaluation ? 16 : 20,length(panel.rv.x)+4)
    parts = 1
    _curved_gcq_exact_product!(row,work,panel,target,c,rectangles,kernel,order,parts)
    for _ in 1:3
        order += 8
        _curved_gcq_exact_product!(comparison,work,panel,target,c,rectangles,kernel,order,parts)
        order_error = _curved_gcq_exact_difference(row,comparison)
        parts *= 2
        _curved_gcq_exact_product!(row,work,panel,target,c,rectangles,kernel,order,parts)
        width_error = _curved_gcq_exact_difference(row,comparison)
        error = order_error+width_error
        error <= relative*_curved_gcq_exact_norm(row,companion) && return error
    end
    return Inf
end

function _curved_gcq_exact_fan_rows!(row,work,panel,target,c,cell,kernel,relative,regular)
    comparison = work.comparison
    p = length(panel.rv.x)
    radial,angular = p+12,p+12
    order_limit = p+36
    radial_parts = angular_parts = 1
    # The caller evaluated the starting rule to set the product budget.
    for level in 1:8
        if level > 1
            _curved_gcq_exact_fan!(row,work,panel,target,c,cell,kernel,radial,angular,radial_parts,angular_parts)
        end
        budget = relative*_curved_gcq_exact_norm(row,regular)
        allowance = budget/4
        _curved_gcq_exact_fan!(comparison,work,panel,target,c,cell,kernel,radial-6,angular,radial_parts,angular_parts)
        radial_error = _curved_gcq_exact_difference(row,comparison)
        _curved_gcq_exact_fan!(comparison,work,panel,target,c,cell,kernel,radial,angular-6,radial_parts,angular_parts)
        angular_error = _curved_gcq_exact_difference(row,comparison)
        if !(radial_error <= allowance && angular_error <= allowance)
            # Split the failing direction once a single interval has
            # reached its order limit. The new layout gets all four checks.
            if !(radial_error <= allowance)
                radial,radial_parts = radial < order_limit ? (radial+8,radial_parts) : (radial,2radial_parts)
            end
            if !(angular_error <= allowance)
                angular,angular_parts = angular < order_limit ? (angular+8,angular_parts) : (angular,2angular_parts)
            end
            max(radial_parts,angular_parts) > 4 && break
            continue
        end
        _curved_gcq_exact_fan!(comparison,work,panel,target,c,cell,kernel,radial,angular,2radial_parts,angular_parts)
        radial_width_error = _curved_gcq_exact_difference(row,comparison)
        _curved_gcq_exact_fan!(comparison,work,panel,target,c,cell,kernel,radial,angular,radial_parts,2angular_parts)
        angular_width_error = _curved_gcq_exact_difference(row,comparison)
        if radial_width_error <= allowance && angular_width_error <= allowance
            return radial_error+angular_error+radial_width_error+angular_width_error
        end
        radial_width_error <= allowance || (radial_parts *= 2)
        angular_width_error <= allowance || (angular_parts *= 2)
        max(radial_parts,angular_parts) > 4 && break
    end
    _curved_gcq_exact_fan!(row,work,panel,target,c,cell,kernel,radial,angular,max(2,radial_parts),max(2,angular_parts))
    return Inf
end

function _curved_gcq_exact_check(row,panel,kernel::Val{K}) where K
    Base.require_one_based_indexing(row)
    length(row) == length(panel.points) || throw(DimensionMismatch("a curved GCQ row must contain every cardinal"))
    K in (:sl,:dt) || throw(ArgumentError("kernel must be :sl or :dt"))
    iszero(panel.rv.pw) && panel.rv.segs == [(0.0,1.0)] ||
        throw(ArgumentError("the exact curved GCQ row needs an unweighted GL rule in v"))
    return nothing
end

"""Fill one original-chart GCQ self row in the panel's v-fast density order."""
function _curved_gcq_exact_self_row!(row,panel::CurvedPanel,node::Int,kernel::Val,
                                    exits = _CURVED_GCQ_EXACT_COMPOSITE_EXITS)
    checkbounds(panel.points,node)
    nv = length(panel.rv.x)
    c = (panel.ru.x[cld(node,nv)],panel.rv.x[mod1(node,nv)])
    return _curved_gcq_exact_self_row!(row,panel,c,panel.normals[node],kernel,exits)
end

function _curved_gcq_exact_self_row!(row,panel::CurvedPanel,c::NTuple{2,Float64},n,kernel::Val,
                                    exits = _CURVED_GCQ_EXACT_COMPOSITE_EXITS)
    _curved_gcq_exact_check(row,panel,kernel)
    target = _curved_exact_target(panel,c,nothing,n,Val(true))
    segment = findfirst(b -> b[1] <= c[1] <= b[2],panel.ru.segs)
    left = first(panel.ru.segs[segment])
    # Keep the weight singularity in a separate Jacobi rectangle.
    if iszero(left) && panel.ru.pw != 0
        left = c[1]/2
    end
    cell = (segment,left)
    work = _CurvedGCQExactWork(panel)
    regular = similar(row)
    evaluation = _curved_gcq_exact_evaluation(panel,target)
    rectangles = _curved_gcq_exact_rectangles(panel,c,0.0,cell;banded=evaluation isa _CurvedGCQGradedEvaluation)
    p = length(panel.rv.x)
    for relative in (1.25e-13,3e-14)
        # Check each contribution on the scale of the sum and recheck
        # the accumulated error against the completed row below.
        _curved_gcq_exact_fan!(row,work,panel,evaluation,c,cell,kernel,p+12,p+12,1,1)
        product_error = _curved_gcq_exact_products!(regular,work,panel,evaluation,c,rectangles,kernel,relative,row)
        fan_error = _curved_gcq_exact_fan_rows!(row,work,panel,evaluation,c,cell,kernel,relative,regular)
        row .+= regular
        error = fan_error+product_error
        error <= 2.5e-13sum(abs,row) && return _curved_near_check_rows(row,panel,target.x)
        isfinite(error) || break
    end
    Threads.atomic_add!(exits,1)
    return _curved_near_check_rows(row,panel,target.x)
end

"""Fill an off-chart GCQ row for a target in the panel's anchor frame."""
function _curved_gcq_exact_near_row!(row,panel::CurvedPanel,x,n,kernel::Val; xlow=(0.0,0.0,0.0))
    return _curved_gcq_exact_near_row!(row,panel,_CurvedGCQExactWork(panel),nothing,x,n,kernel;xlow)
end

"""
Reuse one GCQ workspace and an original-chart foot. The caller supplies
the nearest foot when known. Pass `nothing` to search the chart. A
supplied foot that fails constrained stationarity is repaired once.
Failure to verify stationarity throws before foot-graded quadrature.
"""
function _curved_gcq_exact_near_row!(row,panel::CurvedPanel,work::_CurvedGCQExactWork,foot,x,n,
                                    kernel::Val; xlow=(0.0,0.0,0.0), closest=_curved_closest)
    _curved_gcq_exact_check(row,panel,kernel)
    work.ru === panel.ru && work.rv === panel.rv ||
        throw(ArgumentError("exact GCQ workspace needs the source density rules"))
    target = _curved_exact_near_target(panel,foot,x,n,xlow;closest)
    _curved_gcq_exact_target_row!(row,panel,work,target,kernel,Val(false))
    return row
end

function _curved_gcq_exact_target_row!(row,panel,work,target,kernel)
    _curved_gcq_exact_target_row!(row,panel,work,target,kernel,Val(false))
    return row
end

function _curved_gcq_exact_target_row!(row,panel,work,target,kernel,::Val{Checked},
                                      exits = _CURVED_GCQ_EXACT_COMPOSITE_EXITS) where Checked
    c = Tuple(Float64.(target.c))
    gap = _norm3(Float64.(target.w))
    evaluation = _curved_gcq_exact_evaluation(panel,target)
    rectangles = _curved_gcq_exact_rectangles(panel,c,gap,nothing;banded=evaluation isa _CurvedGCQGradedEvaluation)
    error = _curved_gcq_exact_products!(row,work,panel,evaluation,c,rectangles,kernel)
    if isfinite(error)
        Checked && !all(isfinite,row) && return false
        _curved_near_check_rows(row,panel,target.x)
        return true
    end
    Checked || Threads.atomic_add!(exits,1)
    Checked || _curved_near_check_rows(row,panel,target.x)
    return false
end
