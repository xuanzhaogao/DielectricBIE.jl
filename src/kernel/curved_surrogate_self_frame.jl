# Weak Dᵀ rows need the small normal component fitted in its own scale.
# Use the exact chart normal at the centre as a frame axis. Positions and
# target normals are projected before rounding to Float64.

_curved_gl_self_direct_lift(chart) = nothing

function _curved_gl_self_local_panel(panel; sample_type=_surrogate_sample_type(panel),
                                     chart=panel.lmap,zero_diameter=nothing)
    sample_type === BigFloat || return nothing
    tangents(u,v) = (_map_derivative(t -> chart(t,v),u),_map_derivative(t -> chart(u,t),v))
    center = (BigFloat(0.5),BigFloat(0.5))
    tangent_u,tangent_v = map(SVector,tangents(center...))
    tangent = normalize(tangent_u)
    normal = normalize(cross(tangent_u,tangent_v))
    axes = (tangent,cross(normal,tangent),normal)
    all(a -> all(isfinite,a),axes) || return nothing
    if zero_diameter !== nothing
        stored_origin = panel.lmap(center...)
        height(u,v) = dot(normal,SVector(panel.lmap(u,v) .- stored_origin))
        _curved_gl_self_zero_samples(height,zero_diameter) || return nothing
    end
    origin = chart(center...)
    project(x) = map(axis -> dot(axis,SVector(x)),axes)
    local_map(u,v) = project(chart(u,v) .- origin)
    function local_tangents(u,v)
        a,b = tangents(BigFloat(u),BigFloat(v))
        return project(a),project(b)
    end
    # Normals from the caller were computed in world coordinates. A
    # rotation of those rounded vectors retains their tangential error.
    return CurvedPanel((0.0,0.0,0.0),local_map,panel.ru,panel.rv;flip=panel.flip,dmap=local_tangents)
end

struct _CurvedGLSelfInputLimited <: _CurvedGLSelfFrameRules
    noise::NTuple{3,Vector{Float64}}
end

_CurvedGLSelfInputLimited(panel::CurvedPanel) = _CurvedGLSelfInputLimited(ntuple(_ -> zeros(length(panel.points)),3))

struct _CurvedGLSelfAbsoluteZero <: _CurvedGLSelfFrameRules end

const _CURVED_GL_SELF_ZERO_HEIGHT = 32eps(Float64)^2
# A double-layer row has dimensionless action. Keep this absolute budget
# below 1e-15 on the unit operator scale, including both fit witnesses.
const _CURVED_GL_SELF_ZERO_ACTION = 1e-15

_curved_gl_self_local_height(g) = sum(c -> abs(c[3]),g.coeffs)

function _curved_gl_self_zero_samples(height,diameter)
    limit = _CURVED_GL_SELF_ZERO_HEIGHT*diameter
    # Check the lifted height off both Lobatto grids before accepting
    # the normal bound from their independently sampled fits.
    return all(abs(height(BigFloat(u),BigFloat(v))) <= limit
               for u in (0.071,0.397,0.913), v in (0.143,0.683,0.977))
end

function _curved_gl_self_zero_bound(local_panel,g)
    _curved_gl_self_local_height(g) <= _CURVED_GL_SELF_ZERO_HEIGHT*g.diameter || return Inf
    u,v = g.cu[1],g.cv[1]
    nu,nv = _norm3(u),_norm3(v)
    du = sum(_norm3,view(vec(g.cu),2:length(g.cu));init=0.0)
    dv = sum(_norm3,view(vec(g.cv),2:length(g.cv));init=0.0)
    # The affine least stretch is at least area/Frobenius norm. Subtract
    # the Lipschitz bound of the nonconstant Jacobian to bound each chord.
    stretch = _norm3(_cross3(u,v))/hypot(nu,nv)-hypot(du,dv)
    stretch > 0 || return Inf
    jacobian = (nu+du)*(nv+dv)
    tilt = maximum(n -> hypot(n[1],n[2]),local_panel.normals)
    curvature = maximum((g.cuu,g.cuv,g.cvv)) do coefficients
        sum(c -> abs(c[3])+tilt*_norm3(c),coefficients)
    end
    # The tangent term cancels against the lifted target normal. Taylor
    # bounds the numerator by curvature*|delta|². Integrating 1/|delta|
    # over the square costs at most 2π√2. With the kernel factor 1/(4π)
    # and the GL Lebesgue factor ≤ p per direction, p² bounds the resulting
    # integral of the weighted cardinal functions.
    p = length(local_panel.ru.x)
    return p^2*jacobian*curvature/stretch^3
end

function _curved_gl_self_local_fit(panel,n,diameter)
    previous = Matrix{SVector{3,BigFloat}}(undef,0,0)
    samples = _surrogate_samples(panel,BigFloat,n,previous)
    all(c -> all(isfinite,c),samples) || return nothing
    coefficients = _surrogate_compensated_coefficients(samples)
    component_scale = ntuple(k -> maximum(c -> abs(c[k]),coefficients),3)
    # Scale each coordinate separately when truncating. A global tail
    # budget would discard the normal modes of near-planar panels.
    scale = map(x -> iszero(x) ? 1.0 : x,component_scale)
    mass = map(c -> maximum(abs.(c)./scale),coefficients)
    u = 1+_surrogate_degree(vec(sum(mass;dims=2)),n,8e-17)
    v = 1+_surrogate_degree(vec(sum(mass;dims=1)),n,8e-17)
    return _CurvedSurrogate(panel,diameter,coefficients[1:u,1:v])
end

struct _CurvedGLSelfLocalGauss
    high::_CurvedGLSelfStencils
    witnesses::NTuple{3,_CurvedGLSelfStencils}
    work::_CurvedGLSelfWorkspace
end

struct _CurvedGLSelfLocalWitness
    stencils::_CurvedGLSelfStencils
    work::_CurvedGLSelfWorkspace
    jacobians::Union{Nothing,NTuple{2,_CurvedGLSelfJacobianSlices}}
end

struct _CurvedGLSelfDirectZero <: _CurvedGLSelfFrameRules
    witnesses::NTuple{2,_CurvedGLSelfLocalWitness}
    row::Vector{Float64}
end

const _CURVED_GL_SELF_REFINED_ORDERS = (
    (52,44,32,24,32,16),
    (68,60,44,34,40,24),
    (84,76,56,44,52,36),
    (100,92,66,54,62,44),
    (116,108,76,64,70,54),
)

mutable struct _CurvedGLSelfLocalRules <: _CurvedGLSelfFrameRules
    panel::CurvedPanel
    fine::_CurvedSurrogate
    coarse_order::Int
    coarse::Union{Nothing,_CurvedSurrogate}
    zero_witnesses::Union{Nothing,NTuple{2,_CurvedGLSelfLocalWitness}}
    embedded::Union{Nothing,_CurvedGLSelfEmbeddedCache}
    witness::Union{Nothing,_CurvedGLSelfLocalWitness}
    gaussian::Union{Nothing,_CurvedGLSelfLocalGauss}
    refined::Vector{Union{Missing,Nothing,_CurvedGLSelfLocalGauss}}
    first_refined::Int
    tried_coarse::Bool
    tried_gaussian::Bool
    row::Vector{Float64}
    comparison::Vector{Float64}
end

function _curved_gl_self_local_rules(panel,g,sample_type=_surrogate_sample_type(panel);direct=true)
    sample_type === BigFloat || return _CurvedGLSelfInputLimited(panel)
    if direct && _curved_gl_self_try_zero_first(g)
        chart = _curved_gl_self_direct_lift(panel.lmap)
        if chart !== nothing
            candidate = try
                local_panel = _curved_gl_self_local_panel(panel;sample_type,chart,zero_diameter=g.diameter)
                local_panel === nothing ? nothing : _curved_gl_self_local_fit_rules(panel,local_panel,g;zero_only=true)
            catch err
                _surrogate_chart_error(err) || rethrow()
                nothing
            end
            candidate !== nothing && return candidate
        end
    end
    local_panel = try
        _curved_gl_self_local_panel(panel;sample_type)
    catch err
        _surrogate_chart_error(err) || rethrow()
        nothing
    end
    local_panel === nothing && return _CurvedGLSelfInputLimited(panel)
    return _curved_gl_self_local_fit_rules(panel,local_panel,g)
end

function _curved_gl_self_local_fit_rules(panel,local_panel,g;zero_only=false)
    coarse_order,fine_order = maximum(size(g.coeffs)) <= 10 ? (12,18) : (20,28)
    fine = _curved_gl_self_local_fit(local_panel,fine_order,g.diameter)
    fine === nothing && return nothing
    coarse = nothing
    zero_witnesses = nothing
    if _curved_gl_self_local_height(fine) <= _CURVED_GL_SELF_ZERO_HEIGHT*fine.diameter
        rule = gl_tensor_rule(length(panel.ru.x))
        standard = _curved_gl_self_matches_rules(panel,(;density_nodes=rule.x)) &&
                   panel.ru.bw == panel.rv.bw == rule.bw
        coarse = standard ? _curved_gl_self_local_fit(local_panel,coarse_order,g.diameter) : nothing
        if coarse !== nothing && _curved_gl_self_local_height(coarse) <= _CURVED_GL_SELF_ZERO_HEIGHT*coarse.diameter &&
           _curved_gl_self_zero_samples((u,v) -> local_panel.lmap(u,v)[3],g.diameter)
            if !zero_only
                bound = _curved_gl_self_zero_bound(local_panel,fine)+_curved_gl_self_zero_bound(local_panel,coarse)
                bound <= _CURVED_GL_SELF_ZERO_ACTION && return _CurvedGLSelfAbsoluteZero()
            end
            p = length(local_panel.ru.x)
            zero_witnesses = (_curved_gl_self_zero_witness(local_panel,fine,p+12,nothing),
                              _curved_gl_self_zero_witness(local_panel,coarse,p+8,_CurvedGLSelfAngularEstimate()))
            zero_only && return _CurvedGLSelfDirectZero(zero_witnesses,zeros(p^2))
        end
    end
    zero_only && return nothing
    embedded = _curved_gl_self_batch_variation(fine) <= 0.85 ?
        _curved_gl_self_embedded_cache(local_panel,fine,_CurvedGLSelfScratch();stream=true) : nothing
    # The world fit supplies a starting order only. Every accepted
    # row still compares independent lifted fits and both quadrature axes.
    degree = maximum(size(g.coeffs))
    first_refined = 1+count(<(degree),(34,46,50,58))
    refined = Vector{Union{Missing,Nothing,_CurvedGLSelfLocalGauss}}(missing,length(_CURVED_GL_SELF_REFINED_ORDERS))
    return _CurvedGLSelfLocalRules(local_panel,fine,coarse_order,coarse,zero_witnesses,embedded,nothing,nothing,
                                  refined,first_refined,false,false,zeros(length(panel.points)),zeros(length(panel.points)))
end

function _curved_gl_self_local_prepare_coarse!(rules)
    rules.tried_coarse && return nothing
    rules.tried_coarse = true
    # Only prepare the independent Lobatto witness when the world fit
    # cannot witness this row. Its geometry has private slice storage.
    try
        if rules.coarse === nothing
            rules.coarse = _curved_gl_self_local_fit(rules.panel,rules.coarse_order,rules.fine.diameter)
        end
        high,coarse = rules.embedded,rules.coarse
        if high !== nothing && coarse !== nothing
            radial = high.stencils.radial
            slices = _curved_gl_self_panel_slices(coarse,radial,nothing)
            stencils = _CurvedGLSelfStencils(radial,high.stencils.angular,slices,high.stencils.normals,0,high.stencils.source)
            measure = maximum(size(coarse.coeffs)) <= 20 ? _curved_gl_self_measure_coefficients(coarse) : nothing
            jacobians = _curved_gl_self_jacobians(measure,radial)
            rules.witness = _CurvedGLSelfLocalWitness(stencils,_CurvedGLSelfWorkspace(stencils),jacobians)
        end
    catch err
        _surrogate_chart_error(err) || rethrow()
    end
    return nothing
end

function _curved_gl_self_local_gauss(rules)
    _curved_gl_self_local_prepare_coarse!(rules)
    panel,coarse_fit,fine_fit = rules.panel,rules.coarse,rules.fine
    coarse_fit === nothing && return nothing
    return _curved_gl_self_checked_gauss(panel,fine_fit,coarse_fit,
        _CURVED_GL_SELF_RADIAL_PADDING+4,_CURVED_GL_SELF_RADIAL_PADDING,24,12)
end

function _curved_gl_self_checked_gauss(panel,fine,coarse,high_radial,low_radial,high_angle,low_angle)
    p = length(panel.ru.x)
    radial = _curved_gl_self_radial(p,p+high_radial)
    lower_radial = _curved_gl_self_radial(p,p+low_radial)
    high = _curved_gl_self_stencils(panel,fine,radial;angular_order=_CurvedGLSelfAngularRefinement(high_angle))
    lower_angles = _curved_gl_self_angular_tables(panel.ru,panel.rv,fine,_CurvedGLSelfAngularRefinement(low_angle),
        Dict{Int,Tuple{Vector{Float64},Vector{Float64}}}(),nothing,0)
    angular = _curved_gl_self_with_angular(high,(lower_angles,maximum(a -> length(a.weights),lower_angles)))
    radial_check = _CurvedGLSelfStencils(lower_radial,high.angular,
        _curved_gl_self_panel_slices(fine,lower_radial,nothing),high.normals,high.max_angular,high.source)
    geometry = _CurvedGLSelfStencils(radial,high.angular,
        _curved_gl_self_panel_slices(coarse,radial,nothing),high.normals,high.max_angular,high.source)
    largest = maximum(s -> s.rows,geometry.slices) > maximum(s -> s.rows,high.slices) ? geometry : high
    return _CurvedGLSelfLocalGauss(high,(radial_check,angular,geometry),_CurvedGLSelfWorkspace(largest))
end

function _curved_gl_self_refined_gauss!(rules,level)
    saved = rules.refined[level]
    saved === missing || return saved
    # A level is built at most once for the active panel lease.
    q,qlo,r,rlo,a,alo = _CURVED_GL_SELF_REFINED_ORDERS[level]
    saved = try
        panel,diameter = rules.panel,rules.fine.diameter
        fine = _curved_gl_self_local_fit(panel,q,diameter)
        coarse = _curved_gl_self_local_fit(panel,qlo,diameter)
        if fine !== nothing && coarse !== nothing
            _curved_gl_self_checked_gauss(panel,fine,coarse,r,rlo,a,alo)
        end
    catch err
        _surrogate_chart_error(err) || rethrow()
        nothing
    end
    rules.refined[level] = saved
    return saved
end

const _CURVED_GL_SELF_LOCAL_ROWS = Threads.Atomic{Int}(0)
const _CURVED_GL_SELF_LOCAL_REJECTS = Threads.Atomic{Int}(0)
const _CURVED_GL_SELF_REFINED_ROWS = Threads.Atomic{Int}(0)
const _CURVED_GL_SELF_PLANAR_ROWS = Threads.Atomic{Int}(0)
const _CURVED_GL_SELF_ANALYTIC_ZERO_ROWS = Threads.Atomic{Int}(0)
const _CURVED_GL_SELF_NUMERICAL_ZERO_ROWS = Threads.Atomic{Int}(0)
const _CURVED_GL_SELF_DIRECT_ZERO_ROWS = Threads.Atomic{Int}(0)
const _CURVED_GL_SELF_INPUT_LIMITED_ROWS = Threads.Atomic{Int}(0)

_curved_gl_self_local_frame_rows() =
    (rows=_CURVED_GL_SELF_LOCAL_ROWS[],rejected=_CURVED_GL_SELF_LOCAL_REJECTS[],planar=_CURVED_GL_SELF_PLANAR_ROWS[])

function _curved_gl_self_weak_routes()
    analytic_zero = _CURVED_GL_SELF_ANALYTIC_ZERO_ROWS[]
    numerical_zero = _CURVED_GL_SELF_NUMERICAL_ZERO_ROWS[]
    direct_zero = _CURVED_GL_SELF_DIRECT_ZERO_ROWS[]
    return (absolute_zero=analytic_zero+numerical_zero+direct_zero,
            input_limited=_CURVED_GL_SELF_INPUT_LIMITED_ROWS[],refined=_CURVED_GL_SELF_REFINED_ROWS[],
            analytic_zero=analytic_zero,numerical_zero=numerical_zero,direct_zero=direct_zero)
end

function _curved_gl_self_local_embedded!(row,cache,node)
    jacobians = cache.jacobians === nothing ? (nothing,nothing) : cache.jacobians
    _curved_gl_self_embedded_node!(row,cache,node,Val(:dt),cache.interpolation,jacobians...)
    allowed = _CURVED_GL_SELF_AGREEMENT*sum(abs,row)
    return isfinite(allowed) && allowed > 0 &&
           sum(abs,cache.radial_error) <= allowed && sum(abs,cache.angular_error) <= allowed
end

function _curved_gl_self_local_gauss!(rules)
    if !rules.tried_gaussian
        rules.tried_gaussian = true
        rules.gaussian = try
            _curved_gl_self_local_gauss(rules)
        catch err
            _surrogate_chart_error(err) || rethrow()
            nothing
        end
    end
    return rules.gaussian
end

function _curved_gl_self_zero_witness(panel,g,order,angular_order)
    radial = _curved_gl_self_radial(length(panel.ru.x),order)
    stencils = _curved_gl_self_stencils(panel,g,radial;angular_order)
    measure = maximum(size(g.coeffs)) <= 20 ? _curved_gl_self_measure_coefficients(g) : nothing
    jacobians = _curved_gl_self_jacobians(measure,radial)
    return _CurvedGLSelfLocalWitness(stencils,_CurvedGLSelfWorkspace(stencils),jacobians)
end

_curved_gl_self_local_zero!(rules::_CurvedGLSelfLocalRules,node) =
    _curved_gl_self_local_zero!(rules.row,rules.zero_witnesses,node)
_curved_gl_self_local_zero!(rules::_CurvedGLSelfDirectZero,node) =
    _curved_gl_self_local_zero!(rules.row,rules.witnesses,node)

function _curved_gl_self_local_zero!(row,witnesses,node)
    witnesses === nothing && return false
    # The two lifts have independent sample grids and different radial
    # and angular rules. Both must give a small dimensionless action.
    for witness in witnesses
        _curved_gl_self_integrate_row!(row,witness.stencils,witness.work,node,Val(:dt),witness.jacobians)
        sum(abs,row) <= _CURVED_GL_SELF_ZERO_ACTION/2 || return false
    end
    return true
end

function _curved_gl_self_local_row!(row,rules::_CurvedGLSelfLocalRules,node,world_checked)
    if rules.embedded !== nothing
        high = rules.embedded
        if _curved_gl_self_local_embedded!(rules.row,high,node)
            # With both orders already checked in each frame, the world
            # fit can witness the local fit. Weak normal rows where the
            # world fit loses precision use the independent local grid.
            if world_checked && _curved_gl_self_excess(row,rules.row) <= 0
                copyto!(row,rules.row)
                return true
            end
            _curved_gl_self_local_prepare_coarse!(rules)
            witness = rules.witness
            if witness !== nothing
                # The high rule has checked both quadrature axes. Fix
                # its angular column and radial nodes for the fit check.
                length(witness.work.kernel) < length(high.work.kernel) &&
                    resize!(witness.work.kernel,length(high.work.kernel))
                _curved_gl_self_integrate_row!(rules.comparison,witness.stencils,witness.work,node,Val(:dt),
                                     witness.jacobians;angular_column=1)
                if _curved_gl_self_excess(rules.comparison,rules.row) <= 0
                    copyto!(row,rules.row)
                    return true
                end
            end
        end
    end
    return _curved_gl_self_checked_row!(row,rules,_curved_gl_self_local_gauss!(rules),node)
end

function _curved_gl_self_checked_row!(row,rules,extended,node)
    extended === nothing && return false
    _curved_gl_self_integrate_row!(rules.row,extended.high,extended.work,node,Val(:dt))
    scale = sum(abs,rules.row)
    isfinite(scale) && scale > 0 || return false
    for witness in extended.witnesses
        _curved_gl_self_integrate_row!(rules.comparison,witness,extended.work,node,Val(:dt))
        _curved_gl_self_excess(rules.comparison,rules.row) <= 0 || return false
    end
    copyto!(row,rules.row)
    return true
end

# This screen schedules the lifted checks before evaluating a world row
# with a large tangential variation. Only the lifted checks can return zero.
function _curved_gl_self_try_zero_first(g)
    u,v = _curved_surrogate_tangents(g,(0.5,0.5))
    normal = _cross3(u,v)
    limit = 256eps(Float64)*g.diameter*_norm3(normal)
    isfinite(limit) && limit > 0 || return false
    modes = g.coeffs
    mass = 0.0
    @inbounds for i in 2:length(modes)
        mass += abs(_dot3(modes[i],normal))
        mass <= limit || return false
    end
    return true
end

# This enclosure of the fitted second derivatives selects a starting
# rule. Even on shallow charts the local fit and both axes are checked
# for the actual node before accepting a row.
function _curved_gl_self_local_first(g)
    curvature = max(sum(_norm3,g.cuu),sum(_norm3,g.cuv),sum(_norm3,g.cvv))
    return curvature <= 0.02g.diameter
end

@noinline function _curved_gl_self_local_frame!(cache,panel,g)
    if cache.source !== g
        cache.source = g
        cache.planar = _curved_gl_chart_is_planar(panel.lmap,g)
        cache.rules = if cache.planar
            nothing
        else
            try
                _curved_gl_self_local_rules(panel,g)
            catch err
                _surrogate_chart_error(err) || rethrow()
                nothing
            end
        end
    end
    return nothing
end

@noinline function _curved_gl_self_recover_weak!(row,panel,g,node,cache,world_checked=false,
                                                original=true,retry_local=true)
    _curved_gl_self_local_frame!(cache,panel,g)
    if cache.planar
        # The symbolic proof applies after the fit has resolved the chart.
        fill!(row,0.0)
        Threads.atomic_add!(_CURVED_GL_SELF_PLANAR_ROWS,1)
        return true
    end
    rules = cache.rules
    if rules isa _CurvedGLSelfDirectZero && !_curved_gl_self_local_zero!(rules,node)
        # A failed direct witness uses the original lifted chart and
        # the same relative checks as a nonzero weak row.
        rules = try
            _curved_gl_self_local_rules(panel,g;direct=false)
        catch err
            _surrogate_chart_error(err) || rethrow()
            nothing
        end
        cache.rules = rules
    end
    zero_counter = if rules isa _CurvedGLSelfAbsoluteZero
        # The analytic row bound applies when the fit resolves the chart.
        _CURVED_GL_SELF_ANALYTIC_ZERO_ROWS
    elseif rules isa _CurvedGLSelfDirectZero
        # The typed zero witness uses a patch fit that must resolve the stored chart.
        _CURVED_GL_SELF_DIRECT_ZERO_ROWS
    elseif rules isa _CurvedGLSelfLocalRules && _curved_gl_self_local_zero!(rules,node)
        # Both numerical witnesses assume the lifted fits resolve the chart.
        _CURVED_GL_SELF_NUMERICAL_ZERO_ROWS
    else
        nothing
    end
    if zero_counter !== nothing
        fill!(row,0.0)
        Threads.atomic_add!(zero_counter,1)
        return true
    end
    if rules isa _CurvedGLSelfInputLimited
        world_checked && Threads.atomic_add!(_CURVED_GL_SELF_INPUT_LIMITED_ROWS,1)
        return world_checked
    end
    if retry_local && rules !== nothing && _curved_gl_self_local_row!(row,rules,node,world_checked)
        Threads.atomic_add!(_CURVED_GL_SELF_LOCAL_ROWS,1)
        return true
    end
    retry_local && Threads.atomic_add!(_CURVED_GL_SELF_LOCAL_REJECTS,1)
    original || return false
    if rules isa _CurvedGLSelfLocalRules
        for level in rules.first_refined:length(_CURVED_GL_SELF_REFINED_ORDERS)
            trial = _curved_gl_self_refined_gauss!(rules,level)
            if _curved_gl_self_checked_row!(row,rules,trial,node)
                Threads.atomic_add!(_CURVED_GL_SELF_REFINED_ROWS,1)
                return true
            end
        end
    end
    return _curved_gl_self_original_chart!(row,panel,node,cache.composite_exits)
end
