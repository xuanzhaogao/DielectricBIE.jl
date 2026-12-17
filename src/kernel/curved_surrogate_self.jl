# The edge coordinate of a Duffy triangle is alpha and the coordinate
# across the edge is beta. With r radial and a angular, beta depends
# only on r, and alpha = alpha0 + r*(a - alpha0).
struct _CurvedGLSelfRadial
    density_nodes::Vector{Float64}
    nodes::Vector{Float64}
    weights::Vector{Float64}
    # [density node, radial node, target index, side]
    across::Array{Float64, 4}
    # [density node, edge node, radial node, target index]
    along::Array{Float64, 4}
    gaussian::Bool
end

_CurvedGLSelfRadial(x, nodes, weights, across, along) =
    _CurvedGLSelfRadial(x, nodes, weights, across, along, false)

function _curved_gl_self_radial(p::Int, nr::Int)
    p > 0 || throw(ArgumentError("density order must be positive"))
    nr >= p || throw(ArgumentError("the Duffy radial order must be at least the density order"))
    z, w = gausslegendre(nr)
    return _curved_gl_self_radial(p, (z .+ 1) ./ 2, w ./ 2; gaussian=true)
end

function _curved_gl_self_radial(p::Int, nodes, weights; gaussian=false)
    rule = gl_tensor_rule(p)
    nr = length(nodes)
    along = Array{Float64}(undef, p, p, nr, p)
    across = Array{Float64}(undef, p, nr, p, 2)
    for (i, c) in enumerate(rule.x), (q, r) in enumerate(nodes)
        for (j, a) in enumerate(rule.x)
            L = view(along, :, j, q, i)
            t = muladd(r, a - c, c)
            L ./= _barycentric!(L, rule.x, rule.bw, t)
        end
        for (side, a) in enumerate((0.0, 1.0))
            L = view(across, :, q, i, side)
            t = muladd(r, a - c, c)
            L ./= _barycentric!(L, rule.x, rule.bw, t)
        end
    end
    return _CurvedGLSelfRadial(rule.x, nodes, weights, across, along, gaussian)
end

struct _CurvedGLSelfTriangle
    angular::Vector{Float64}
    weights::Vector{Float64}
    # [angular node, edge interpolation node]
    basis::Matrix{Float64}
end

# Chebyshev coefficients in the along-edge coordinate at fixed across-edge
# quadrature points. Every target with the same across-edge index shares
# these slices. The last two series are divided differences in beta.
struct _CurvedGLSelfSlices
    y::Matrix{_CurvedCoeff}
    ya::Matrix{_CurvedCoeff}
    yb::Matrix{_CurvedCoeff}
    step::Matrix{_CurvedCoeff}
    remainder::Matrix{_CurvedCoeff}
    rows::Int
    columns::Int
end

_CurvedGLSelfSlices(y,ya,yb,step,remainder) =
    _CurvedGLSelfSlices(y,ya,yb,step,remainder,size(y)...)
struct _CurvedGLSelfStencils
    radial::_CurvedGLSelfRadial
    angular::Matrix{_CurvedGLSelfTriangle}
    slices::NTuple{2, _CurvedGLSelfSlices}
    normals::Vector{NTuple{3, Float64}}
    max_angular::Int
    source::Union{Nothing,NTuple{2,NTuple{3,Float64}}}
end

_CurvedGLSelfStencils(radial,angular,slices,normals,max_angular) =
    _CurvedGLSelfStencils(radial,angular,slices,normals,max_angular,nothing)

function _curved_near_source(s::_CurvedGLSelfStencils)
    s.source === nothing && return "self stencils without a source panel"
    anchor, first_point = s.source
    return "panel at $anchor, first node $first_point"
end

function _CurvedGLSelfSlices(m, columns; tangents=true)
    y = Matrix{_CurvedCoeff}(undef,m,columns)
    ya = tangents ? Matrix{_CurvedCoeff}(undef,max(1,m-1),columns) : Matrix{_CurvedCoeff}(undef,0,0)
    yb = tangents ? similar(y) : ya
    return _CurvedGLSelfSlices(y,ya,yb,similar(y),similar(y))
end

function _curved_gl_self_slices(C, Cb, nodes, radial,
                               slices=_CurvedGLSelfSlices(size(C, 2), 2length(nodes)*length(radial.nodes));
                               tangents=true)
    nr, p = length(radial.nodes), length(nodes)
    for side in 1:2, (i, c) in enumerate(nodes), (q, r) in enumerate(radial.nodes)
        k = q + nr*((i - 1) + p*(side - 1))
        x0 = _surrogate_coordinate(c)
        dx = 2r*((side - 1) - c)
        for j in axes(C, 2)
            jet = _surrogate_jet_column(C, x0, dx, j)
            d = jet.linear + jet.remainder
            slices.y[j, k] = jet.base + d
            tangents && (slices.yb[j,k] = _surrogate_cheb_column(Cb,x0+dx,j))
            slices.step[j, k] = d / r
            slices.remainder[j, k] = jet.remainder / r^2
        end
    end
    m = slices.rows
    derivative_rows = 1:max(1,m-1)
    columns = 1:slices.columns
    tangents && (@views _surrogate_cheb_derivative!(slices.ya[derivative_rows,columns],slices.y[1:m,columns]))
    return slices
end

struct _CurvedGLSelfTensor
    basis::Vector{Float64}
    coefficients::Vector{Float64}
    product::Vector{Float64}
    angular_weights::Vector{Float64}
    angular_moments::Vector{Float64}
    measure_u::Vector{Float64}
    measure_v::Vector{Float64}
    measure_slices::Vector{Float64}
end

_CurvedGLSelfTensor() = _CurvedGLSelfTensor(ntuple(_ -> Float64[],Val(8))...)

# Form basis values and divided differences on every radial node. The
# recurrence computes the linear and quadratic parts without subtracting
# values at nearby points. These columns are shared by all coordinate
# fields and both triangle orientations on the source.
function _curved_gl_self_tensor_basis!(tensor,radial,degree)
    nodes = radial.density_nodes
    nr,p = length(radial.nodes),length(nodes)
    columns = 2nr*p
    B = _curved_tensor_matrix!(tensor.basis,degree,3columns)
    @inbounds for side in 1:2, (i,c) in enumerate(nodes), (q,r) in enumerate(radial.nodes)
        column = q+nr*((i-1)+p*(side-1))
        x = _surrogate_coordinate(c)
        dx = 2r*((side-1)-c)
        B[1,column] = 1.0
        B[1,column+columns] = B[1,column+2columns] = 0.0
        base0,base1 = 1.0,x
        linear0,linear1 = 0.0,dx
        remainder0 = remainder1 = 0.0
        for j in 2:degree
            B[j,column] = base1+(linear1+remainder1)
            B[j,column+columns] = (linear1+remainder1)/r
            B[j,column+2columns] = remainder1/r^2
            base0,base1 = base1,muladd(2x,base1,-base0)
            linear0,linear1 = linear1,muladd(2x,linear1,muladd(2dx,base0,-linear0))
            remainder0,remainder1 = remainder1,muladd(2(x+dx),remainder1,muladd(2dx,linear0,-remainder0))
        end
    end
    return B
end

function _curved_gl_self_tensor_coefficients!(tensor,C)
    across,along = size(C)
    packed = _curved_tensor_matrix!(tensor.coefficients,3along,across)
    @inbounds for i in 1:across, j in 1:along
        k = 3(j-1)
        packed[k+1,i],packed[k+2,i],packed[k+3,i] = C[i,j]
    end
    return packed
end

function _curved_gl_self_tensor_apply!(output,coefficients,basis,m)
    # A column of three-component coefficients is already interleaved
    # as required by the contraction. Write into the leased slice.
    dest = reshape(reinterpret(Float64,vec(output)),3size(output,1),size(output,2))
    mul!(view(dest,1:3m,1:size(basis,2)),coefficients,basis)
    return nothing
end

function _curved_gl_self_tensor_slices!(slices,tensor,C,Cb,basis,tangents)
    m,columns = slices.rows,slices.columns
    packed = _curved_gl_self_tensor_coefficients!(tensor,C)
    across = 1:size(C,1)
    _curved_gl_self_tensor_apply!(slices.y,packed,view(basis,across,1:columns),m)
    _curved_gl_self_tensor_apply!(slices.step,packed,view(basis,across,columns+1:2columns),m)
    _curved_gl_self_tensor_apply!(slices.remainder,packed,view(basis,across,2columns+1:3columns),m)
    derivative_rows = 1:max(1,m-1)
    if tangents
        tangent = _curved_gl_self_tensor_coefficients!(tensor,Cb)
        _curved_gl_self_tensor_apply!(slices.yb,tangent,view(basis,1:size(Cb,1),1:columns),m)
        @views _surrogate_cheb_derivative!(slices.ya[derivative_rows,1:columns],slices.y[1:m,1:columns])
    end
    return slices
end

struct _CurvedGLSelfWorkspace
    kernel::Vector{Float64}
    edge::Vector{Float64}
    along::Vector{Float64}
    first::Vector{_CurvedCoeff}
    normal_second::Vector{Float64}
    angular_weights::Vector{Float64}
    angular_moments::Vector{Float64}
end

struct _CurvedGLSelfJacobianSlices
    coeffs::Matrix{Float64}
    degree::Vector{Int}
end

struct _CurvedGLSelfRadialTransfer
    samples::_CurvedGLSelfRadial
    projection::_CurvedGLSelfRadial
    high::Matrix{Float64}
    difference::Matrix{Float64}
    weighted_across::Array{Float64,4}
end

const _CURVED_GL_SELF_COMPACT_MAX_ORDER = 80

struct _CurvedGLSelfAngularTransfer
    samples::Vector{Float64}
    count::Int
    reference::Vector{Float64}
    projection::Matrix{Float64}
    residual::Vector{Float64}
end

_curved_gl_self_angular_transfers() =
    Vector{Union{Nothing,_CurvedGLSelfAngularTransfer}}(nothing,_CURVED_GL_SELF_COMPACT_MAX_ORDER)

struct _CurvedGLSelfAngularScratch
    plans::Vector{Union{Nothing,_CurvedGLSelfAngularTransfer}}
    basis::Vector{Float64}
    coordinate::Vector{Float64}
    denominator::Vector{Float64}
end

_CurvedGLSelfAngularScratch() =
    _CurvedGLSelfAngularScratch(_curved_gl_self_angular_transfers(),Float64[],Float64[],Float64[])

struct _CurvedGLSelfRuleStore
    lock::ReentrantLock
    embedded_radial::Dict{Tuple{Int,Int},Tuple{_CurvedGLSelfRadial,Vector{Float64}}}
    radial_transfer::Dict{Tuple{Int,Int,Int},_CurvedGLSelfRadialTransfer}
    embedded_angular::Dict{Int,NTuple{3,Vector{Float64}}}
    compact_angular::Vector{Union{Nothing,_CurvedGLSelfAngularTransfer}}
end

_CurvedGLSelfRuleStore(lock,radial,transfer) =
    _CurvedGLSelfRuleStore(lock,radial,transfer,Dict(),_curved_gl_self_angular_transfers())
_CurvedGLSelfRuleStore() = _CurvedGLSelfRuleStore(ReentrantLock(),Dict(),Dict())

abstract type _CurvedGLSelfFrameRules end

mutable struct _CurvedGLSelfLocalCache
    source::Union{Nothing,_CurvedSurrogate}
    rules::Union{Nothing,_CurvedGLSelfFrameRules}
    planar::Bool
    composite_exits::Threads.Atomic{Int}
end

_CurvedGLSelfLocalCache() = _CurvedGLSelfLocalCache(nothing,nothing,false,_CURVED_GL_EXACT_COMPOSITE_EXITS)

# A stream takes temporary ownership of these mutable tables for one
# source at a time. The rule tables can be shared as read-only data.
struct _CurvedGLSelfScratch
    radial::Dict{Tuple{Int,Int},_CurvedGLSelfRadial}
    gauss::Dict{Int,Tuple{Vector{Float64},Vector{Float64}}}
    angular::Dict{Tuple{Int,Int},Matrix{_CurvedGLSelfTriangle}}
    slices::Dict{NTuple{3,Int},_CurvedGLSelfSlices}
    measure_slices::Dict{NTuple{3,Int},_CurvedGLSelfJacobianSlices}
    embedded_radial::Dict{Tuple{Int,Int},Tuple{_CurvedGLSelfRadial,Vector{Float64}}}
    embedded_angular::Dict{Int,NTuple{3,Vector{Float64}}}
    radial_transfer::Dict{Tuple{Int,Int,Int},_CurvedGLSelfRadialTransfer}
    reduced_retries::Base.RefValue{Int}
    interpolated_retries::Base.RefValue{Int}
    embedded_retries::Base.RefValue{Int}
    rule_store::Union{Nothing,_CurvedGLSelfRuleStore}
    local_frame::_CurvedGLSelfLocalCache
    tensor::_CurvedGLSelfTensor
    compact_angular::_CurvedGLSelfAngularScratch
end

_CurvedGLSelfScratch(radial, gauss, angular, slices, measure_slices) =
    _CurvedGLSelfScratch(radial, gauss, angular, slices, measure_slices, Dict(), Dict())
_CurvedGLSelfScratch(radial, gauss, angular, slices, measure_slices, embedded_radial, embedded_angular) =
    _CurvedGLSelfScratch(radial, gauss, angular, slices, measure_slices, embedded_radial, embedded_angular,
                        Dict(), Ref(0), Ref(0))

_CurvedGLSelfScratch(radial,gauss,angular,slices,measure_slices,embedded_radial,embedded_angular,
                    radial_transfer,interpolated_retries,embedded_retries) =
    _CurvedGLSelfScratch(radial,gauss,angular,slices,measure_slices,embedded_radial,embedded_angular,
                         radial_transfer,interpolated_retries,embedded_retries,nothing)

_CurvedGLSelfScratch(radial,gauss,angular,slices,measure_slices,embedded_radial,embedded_angular,
                    radial_transfer,interpolated_retries,embedded_retries,rule_store) =
    _CurvedGLSelfScratch(radial,gauss,angular,slices,measure_slices,embedded_radial,embedded_angular,
                         radial_transfer,Ref(0),interpolated_retries,embedded_retries,rule_store,_CurvedGLSelfLocalCache(),
                         _CurvedGLSelfTensor(),_CurvedGLSelfAngularScratch())

"""
    _CurvedGLSelfScratch(; rule_store=nothing)

Lease one scratch to each active GL self stream. Multiple leases can
share a rule store for density-only embedded points and radial transfers.
"""
function _CurvedGLSelfScratch(;rule_store::Union{Nothing,_CurvedGLSelfRuleStore}=nothing)
    rule_store === nothing && return _CurvedGLSelfScratch(Dict(),Dict(),Dict(),Dict(),Dict())
    return _CurvedGLSelfScratch(Dict(),Dict(),Dict(),Dict(),Dict(),rule_store.embedded_radial,Dict(),
                               rule_store.radial_transfer,Ref(0),Ref(0),rule_store)
end

function _curved_gl_self_radial_table!(build,scratch,table,key)
    store = scratch.rule_store
    store === nothing && return get!(build,table,key)
    return lock(store.lock) do
        get!(build,table,key)
    end
end

function _CurvedGLSelfWorkspace(s::_CurvedGLSelfStencils,weights=Float64[],moments=Float64[])
    p = size(s.radial.across, 1)
    m = maximum(t -> t.rows, s.slices)
    return _CurvedGLSelfWorkspace(zeros(s.max_angular), zeros(p), zeros(p),
                                  zeros(_CurvedCoeff, m + 2), zeros(m + 2),weights,moments)
end

struct _CurvedGLSelfAngularEstimate end
struct _CurvedGLSelfAngularRefinement
    increment::Int
end

_curved_gl_self_angular_order(order::Int, p, span) = order
_curved_gl_self_angular_order(::Nothing, p, span) = max(_CURVED_GL_SELF_ANGULAR_ORDER, ceil(Int, 7span + 12))
_curved_gl_self_angular_order(order::_CurvedGLSelfAngularRefinement, p, span) =
    _curved_gl_self_angular_order(nothing, p, span) + order.increment
# The sinh coordinate places the affine denominator's poles a distance
# π/2 from the real axis. Reserve extra Gauss points for the cardinal.
_curved_gl_self_angular_order(::_CurvedGLSelfAngularEstimate, p, span) =
    max(2p, ceil(Int, 37/(2asinh(π/span))) + p÷2)

function _curved_gl_self_angular_metric(alpha0, beta_step, ya, yb)
    # A line in the target's tangent plane spans the edge. Cluster
    # angular samples near the closest point of this line segment.
    center = clamp(alpha0 - beta_step * _dot3(ya, yb) / _dot3(ya, ya), 0.0, 1.0)
    closest = (center - alpha0) .* ya .+ beta_step .* yb
    scale = _norm3(closest) / _norm3(ya)
    isfinite(scale) && scale > 0 || throw(ArgumentError("singular chart metric at a GL self node"))
    lo, hi = asinh(-center / scale), asinh((1 - center) / scale)
    return (; center, scale, lo, hi)
end

function _curved_gl_self_angular(rule, rules, angular_order, alpha0, beta_step, ya, yb,
                                 previous=nothing, L=Vector{Float64}(undef, length(rule.x)))
    metric = _curved_gl_self_angular_metric(alpha0, beta_step, ya, yb)
    # Dᵀ still has complex poles after the sinh change of variables.
    # Increase the order when the transformed interval is long.
    p = length(rule.x)
    order = _curved_gl_self_angular_order(angular_order, p, metric.hi - metric.lo)
    z, w = get!(rules, order) do
        abscissae, weights = gausslegendre(order)
        pad = mod(-order, _CURVED_SELF_LANES)
        return append!(abscissae, fill(abscissae[1], pad)), append!(weights, zeros(pad))
    end
    return _curved_gl_self_angular_values(rule, z, w, alpha0, beta_step, metric, previous, L)
end

function _curved_gl_self_angular_values(rule, z, w, alpha0, beta_step, metric, previous, L)
    (; center, scale, lo, hi) = metric
    p = length(rule.x)
    half = (hi - lo) / 2
    weight_scale = abs(beta_step) * scale * half
    angular, weight = if previous === nothing
        similar(z), similar(w)
    else
        resize!(previous.angular, length(z)), resize!(previous.weights, length(w))
    end
    basis = previous === nothing || size(previous.basis, 1) < length(z) ?
        Matrix{Float64}(undef, length(z), p) : previous.basis
    @inbounds for i in eachindex(z)
        t = lo + (1 + z[i]) * half
        a = center + scale * sinh(t)
        angular[i] = a - alpha0
        weight[i] = weight_scale * w[i] * cosh(t)
        s = _barycentric!(L, rule.x, rule.bw, a)
        for j in 1:p
            basis[i, j] = L[j] / s
        end
    end
    return _CurvedGLSelfTriangle(angular, weight, basis)
end

# With p+8 radial points, whole-panel rays on the sphere and lens top
# charts miss the 1e-12 action bound. The higher default also resolves
# the angular increment on the order-16 quadratic control.
const _CURVED_GL_SELF_RADIAL_PADDING = 16
const _CURVED_GL_SELF_ANGULAR_ORDER = 56

"""
    _curved_gl_self_stencils(panel, g; radial_order=p+16, angular_order=nothing)

Precompute density interpolation and quadrature for own-node GL self rows.
The radial tables depend only on the GL rule and radial order. The angular
tables also use the fitted chart metric at each target. The default angular
order increases with the transformed interval length. Pass a shared
`_curved_gl_self_radial(p, radial_order)` as the third positional argument
to reuse the density-only tables across panels.
"""
function _curved_gl_self_stencils(panel::CurvedPanel, g::_CurvedSurrogate;
                                 radial_order::Int = length(panel.ru.x) + _CURVED_GL_SELF_RADIAL_PADDING,
                                 angular_order::Union{Nothing,Int} = nothing)
    radial = _curved_gl_self_radial(length(panel.ru.x), radial_order)
    return _curved_gl_self_stencils(panel, g, radial; angular_order)
end

const _CURVED_SELF_LANES = 8
const _CurvedSelfLane = SVector{_CURVED_SELF_LANES, Float64}

function _curved_gl_self_stencils(panel::CurvedPanel, g::_CurvedSurrogate, radial::_CurvedGLSelfRadial;
                                 angular_order::Union{Nothing,Int,_CurvedGLSelfAngularEstimate,_CurvedGLSelfAngularRefinement} = nothing,
                                 scratch::Union{Nothing,_CurvedGLSelfScratch} = nothing)
    p = length(panel.ru.x)
    _curved_gl_self_matches_rules(panel, radial) ||
        throw(ArgumentError("the Duffy stencils require the same Gauss–Legendre rule in both directions"))
    angular_order isa Int && angular_order <= 0 && throw(ArgumentError("angular_order must be positive"))
    rules = scratch === nothing ? Dict{Int,Tuple{Vector{Float64},Vector{Float64}}}() : scratch.gauss
    angular = _curved_gl_self_angular_tables(panel.ru, panel.rv, g, angular_order, rules, scratch, 0)
    slices = _curved_gl_self_panel_slices(g, radial, scratch)
    return _CurvedGLSelfStencils(radial, angular, slices, panel.normals,
                                maximum(t -> length(t.weights), angular), (panel.anchor,first(panel.points)))
end

function _curved_gl_self_matches_rules(panel, radial)
    return is_gl_panel(panel) && panel.ru.pw == panel.rv.pw == 0 &&
           isone(panel.ru.P) && isone(panel.rv.P) && panel.ru.x == panel.rv.x == radial.density_nodes
end

function _curved_gl_self_angular_tables(ru, rv, g, angular_order, rules, scratch, level)
    p = length(ru.x)
    angular = if scratch === nothing
        Matrix{_CurvedGLSelfTriangle}(undef, 4, p^2)
    else
        get!(scratch.angular, (p, level)) do
            Matrix{_CurvedGLSelfTriangle}(undef, 4, p^2)
        end
    end
    L = Vector{Float64}(undef, p)
    for (i, u) in enumerate(ru.x), (j, v) in enumerate(rv.x)
        node = (i - 1)*p + j
        yu, yv = _curved_surrogate_tangents(g, (u, v))
        for (edge, rule, alpha, beta, ya, yb) in ((1, ru, u, -v, yu, yv),
                                                 (2, rv, v, -u, yv, yu),
                                                 (3, ru, u, 1-v, yu, yv),
                                                 (4, rv, v, 1-u, yv, yu))
            previous = isassigned(angular, edge, node) ? angular[edge, node] : nothing
            angular[edge, node] = _curved_gl_self_angular(rule, rules, angular_order, alpha, beta, ya, yb, previous, L)
        end
    end
    return angular
end

function _curved_gl_self_panel_slices(g,radial,scratch,jacobians=nothing;contract=false,slot=0)
    nodes = radial.density_nodes
    degree = maximum(size(g.coeffs))
    basis = contract && degree <= 24 ?
        _curved_gl_self_tensor_basis!(scratch.tensor,radial,degree) : nothing
    return ntuple(Val(2)) do axis
        C, Cb = axis == 1 ? (PermutedDimsArray(g.coeffs, (2,1)), PermutedDimsArray(g.cv, (2,1))) : (g.coeffs, g.cu)
        m, columns = size(C,2), 2length(radial.nodes)*length(nodes)
        # The positive degree comes from the lower bound on the actual
        # squared measure. Build the vector tangents if any slice needs
        # their cross product.
        tangents = jacobians === nothing || any(iszero,view(jacobians[axis].degree,1:columns))
        if scratch === nothing
            storage = _CurvedGLSelfSlices(m,columns;tangents)
            return _curved_gl_self_slices(C,Cb,nodes,radial,storage;tangents)
        end
        # The two embedded passes can both be live. Reuse each pass's
        # storage across sources, and keep Gaussian refinements separate.
        key = slot == 0 ? (axis,0,columns) : (axis,slot,0)
        storage = get(scratch.slices,key,nothing)
        old_rows,old_columns = storage === nothing ? (0,0) : size(storage.y)
        if old_rows < m || old_columns < columns
            rows = max(old_rows,4cld(m,4))
            count = max(old_columns,slot == 0 ? columns : 64cld(columns,64))
            storage = _CurvedGLSelfSlices(rows,count;tangents)
        elseif tangents && isempty(storage.ya)
            rows,count = size(storage.y)
            u = Matrix{_CurvedCoeff}(undef,max(1,rows-1),count)
            storage = _CurvedGLSelfSlices(storage.y,u,similar(storage.y),storage.step,storage.remainder)
        end
        scratch.slices[key] = storage
        slices = _CurvedGLSelfSlices(storage.y,storage.ya,storage.yb,storage.step,
                                     storage.remainder,m,columns)
        basis === nothing || return _curved_gl_self_tensor_slices!(slices,scratch.tensor,C,Cb,basis,tangents)
        return _curved_gl_self_slices(C,Cb,nodes,radial,slices;tangents)
    end
end

# Synthetic division by (x - c) in the Chebyshev basis. The constant
# residual is f(c); ignoring it forms the quotient without subtraction.
@inline function _surrogate_quotient!(out, C, m, j, c)
    @inbounds begin
        out[m] = out[m+1] = zero(eltype(out))
        for k in m:-1:3
            out[k-1] = 2muladd(c, out[k], C[k, j]) - out[k+1]
        end
        m > 1 && (out[1] = muladd(c, out[2], C[2, j]) - 0.5out[3])
    end
    return nothing
end

@inline function _surrogate_normal_quotient!(out, first, m, n, c)
    @inbounds begin
        out[m] = out[m+1] = 0.0
        for k in m:-1:3
            out[k-1] = 2muladd(c, out[k], _dot3(n, first[k])) - out[k+1]
        end
        m > 1 && (out[1] = muladd(c, out[2], _dot3(n, first[2])) - 0.5out[3])
    end
    return nothing
end

# Evaluate several angular abscissae per recurrence so the geometry
# arithmetic can vectorize across points.
@inline _surrogate_lane_step(x, a::_CurvedSelfLane, f, b) = muladd.(x, a, f .- b)

@inline function _surrogate_lane_step(x, a::NTuple{3, _CurvedSelfLane}, f, b)
    return ntuple(i -> _surrogate_lane_step(x, a[i], f[i], b[i]), Val(3))
end

@inline _surrogate_lane_zero(::Type{Float64}) = zero(_CurvedSelfLane)
@inline _surrogate_lane_zero(::Type{_CurvedCoeff}) = ntuple(_ -> zero(_CurvedSelfLane), Val(3))

# Keep the recurrence out of the kernel body so its vector state need not
# compete with the kernel's live vectors for registers.
@noinline function _surrogate_cheb_lanes(C, m, offset, x)
    a = b = _surrogate_lane_zero(eltype(C))
    twice = 2x
    # Alternate which accumulator owns the newest coefficient so that
    # the vector registers do not have to move at each recurrence step.
    @inbounds for i in m:-2:3
        b = _surrogate_lane_step(twice,a,C[offset+i],b)
        a = _surrogate_lane_step(twice,b,C[offset+i-1],a)
    end
    if iseven(m)
        @inbounds b = _surrogate_lane_step(twice,a,C[offset+2],b)
        @inbounds return _surrogate_lane_step(x,b,C[offset+1],a)
    end
    @inbounds return _surrogate_lane_step(x,a,C[offset+1],b)
end

@inline _surrogate_cheb_lanes(C::Matrix, j, x) =
    _surrogate_cheb_lanes(C, size(C, 1), (j-1)*size(C, 1), x)

@inline function _surrogate_lane_norm2((u, v, w))
    return @. u*u + v*v + w*w
end

@inline function _surrogate_lane_cross((a, b, c), (u, v, w))
    return (b .* w .- c .* v, c .* u .- a .* w, a .* v .- b .* u)
end

# Generate the parameter derivative coefficient immediately before
# consuming it in Clenshaw. This is the same derivative recurrence as
# _surrogate_cheb_derivative!, without a matrix for every radial slice.
@inline function _curved_gl_self_step_derivative(C,x,j,m)
    a = b = d1 = d2 = zero(_CurvedCoeff)
    @inbounds for k in m-1:-1:2
        d = 4k*C[k+1,j]
        k+2 < m && (d += d2)
        a,b = muladd(2x,a,d-b),a
        d1,d2 = d,d1
    end
    d = m > 1 ? 4*@inbounds(C[2,j]) : zero(_CurvedCoeff)
    m > 3 && (d += d2)
    return muladd(x,a,0.5d-b)
end

@inline function _curved_gl_self_point_weights!(s, work, n, c, ib, tri, side,
                                                ::Val{Swap}, ::Val{K}, jacobian, q) where {Swap,K}
    radial = s.radial
    p = length(work.along)
    nr = length(radial.nodes)
    slices = s.slices[Swap ? 2 : 1]
    m = slices.rows
    ma = max(1,m-1)
    x0 = _surrogate_coordinate(c[Swap ? 2 : 1])
    @inbounds begin
        r = radial.nodes[q]
        kslice = q + nr*((ib - 1) + p*(side - 1))
        jac_degree = jacobian === nothing ? 0 : jacobian.degree[kslice]
        step = _surrogate_cheb_column(slices.step, x0, kslice, m)
        _surrogate_quotient!(work.first, slices.y, m, kslice, x0)
        if K === :dt
            _surrogate_normal_quotient!(work.normal_second, work.first, ma, n, x0)
            mixed = _dot3(n, _curved_gl_self_step_derivative(slices.step,x0,kslice,m))
            rem = _dot3(n, _surrogate_cheb_column(slices.remainder, x0, kslice, m))
        end
        for k in 1:_CURVED_SELF_LANES:length(tri.angular)
            a = _CurvedSelfLane(ntuple(i -> tri.angular[k+i-1], Val(_CURVED_SELF_LANES)))
            x = muladd.(2r, a, x0)
            dq = _surrogate_cheb_lanes(work.first, ma, 0, x)
            d = ntuple(i -> muladd.(2a, dq[i], step[i]), Val(3))
            r2 = _surrogate_lane_norm2(d)
            w = _CurvedSelfLane(ntuple(i -> tri.weights[k+i-1], Val(_CURVED_SELF_LANES)))
            jac2 = if jac_degree > 0
                C = jacobian.coeffs
                _surrogate_cheb_lanes(C, jac_degree, (kslice-1)*size(C,1), x)
            else
                ya = _surrogate_cheb_lanes(slices.ya,ma,(kslice-1)*size(slices.ya,1),x)
                yb = _surrogate_cheb_lanes(slices.yb,m,(kslice-1)*size(slices.yb,1),x)
                _surrogate_lane_norm2(_surrogate_lane_cross(ya, yb))
            end
            scale = radial.weights[q]/(4π)
            inv_r2 = inv.(r2)
            # The displacement square is positive at these interior
            # Duffy points. Reuse its reciprocal in both kernel factors.
            sl = @. w * scale * Core.Intrinsics.sqrt_llvm(jac2 * inv_r2)
            # The exact node normal annihilates the linear term. The
            # Duffy factor r cancels the 1/r in both kernels.
            if K === :dt
                a2 = _surrogate_cheb_lanes(work.normal_second, max(1, m-2), 0, x)
                normal_remainder = @. muladd(4a*a, a2, muladd(a, mixed, rem))
                sl = @. -sl * normal_remainder * inv_r2
            end
            for i in 1:_CURVED_SELF_LANES
                work.kernel[k+i-1] = sl[i]
            end
        end
    end
    return nothing
end

@inline function _curved_gl_self_triangle!(row, s, work, n, c, ia, ib, tri, side, swap::Val{Swap}, kernel, jacobian) where Swap
    radial = s.radial
    p = length(work.along)
    @inbounds for q in eachindex(radial.nodes)
        _curved_gl_self_point_weights!(s, work, n, c, ib, tri, side, swap, kernel, jacobian, q)
        for j in 1:p
            acc = 0.0
            @simd for k in eachindex(tri.weights)
                acc += work.kernel[k] * tri.basis[k, j]
            end
            work.edge[j] = acc
        end
        fill!(work.along, 0.0)
        for j in 1:p
            @simd for i in 1:p
                work.along[i] = muladd(radial.along[i, j, q, ia], work.edge[j], work.along[i])
            end
        end
        for i in 1:p
            @simd for j in 1:p
                a, b = Swap ? (j, i) : (i, j)
                k = (i - 1)*p + j
                row[k] = muladd(work.along[a], radial.across[b, q, ib, side], row[k])
            end
        end
    end
    return nothing
end

"""
    _curved_gl_self_row!(row, stencils, workspace, node, Val(kernel))

Integrate one own-node row into `row` in the panel's u-major node order,
using the existing Laplace SL or Dᵀ sign convention. The caller owns the
workspace and may share the stencils across threads.
"""
function _curved_gl_self_row!(row, s::_CurvedGLSelfStencils, work::_CurvedGLSelfWorkspace,
                              node::Int, kernel::Val, jacobians=nothing; angular_column::Int=node)
    _curved_gl_self_integrate_row!(row,s,work,node,kernel,jacobians;angular_column)
    return _curved_near_check_rows(row,s,node)
end

function _curved_gl_self_integrate_row!(row, s::_CurvedGLSelfStencils, work::_CurvedGLSelfWorkspace,
                              node::Int, kernel::Val{K}, jacobians=nothing; angular_column::Int=node) where K
    K in (:sl, :dt) || throw(ArgumentError("kernel must be :sl or :dt"))
    x = s.radial.density_nodes
    p = length(x)
    length(row) == p^2 || throw(DimensionMismatch("a curved GL self row must have p² entries"))
    m = max(s.slices[1].rows,s.slices[2].rows)
    length(work.edge) == length(work.along) == p && length(work.kernel) >= s.max_angular &&
        length(work.first) >= m+1 && length(work.normal_second) >= m ||
        throw(DimensionMismatch("workspace is too small for the curved GL self stencils"))
    checkbounds(s.normals, node)
    i, j = cld(node, p), mod1(node, p)
    c = (x[i], x[j])
    n = s.normals[node]
    jac_u, jac_v = jacobians === nothing ? (nothing,nothing) : jacobians
    fill!(row, 0.0)
    for side in 1:2
        _curved_gl_self_triangle!(row, s, work, n, c, i, j, s.angular[2side-1, angular_column], side, Val(false), kernel, jac_u)
        _curved_gl_self_triangle!(row, s, work, n, c, j, i, s.angular[2side, angular_column], side, Val(true), kernel, jac_v)
    end
    return row
end
