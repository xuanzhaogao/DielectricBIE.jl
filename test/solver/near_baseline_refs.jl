# Test-local verbatim copies of the baseline's near selection, for the tests that compare the near predicate, the
# builder, snapping and the potentials with it (product_near_select.jl, product_near_build.jl, product_near_snap.jl,
# product_near_potential.jl): the package tests cannot load the baseline checkouts. nearbase 2e740d4 (tensor_isfar, the
# refiner's directions, snapping, the TensorPanel GCQPotential) and fe502b1 (the planar builder's lists). Functions
# only: including the file twice is harmless.
using DielectricBIE
import DielectricBIE as DB
using LinearAlgebra, SparseArrays

# ---- the reference: nearbase 2e740d4, verbatim but for the names (ref_ prefix) and the DB. of package functions ----

# src/kernel/laplace3d_tensor_near.jl:46-52
# distance from local point xl to the sub-rectangle [ua,ub]×[va,vb] of p
function ref_rect_dist(p::TensorPanel, xl, ua = 0.0, ub = 1.0, va = 0.0, vb = 1.0)
    r = xl .- p.o
    u = dot(r, p.eu) / p.Lu; v = dot(r, p.ev) / p.Lv
    uc = clamp(u, ua, ub); vc = clamp(v, va, vb)
    return norm(r .- (uc * p.Lu) .* p.eu .- (vc * p.Lv) .* p.ev)
end

# src/kernel/laplace3d_tensor_near.jl:344-350
# Bernstein-ellipse parameter of a target at reference coordinate t ∈ R and
# scaled perpendicular distance δ from the segment [-1, 1]
function ref_bernstein_rho(t, δ)
    z = complex(t, δ)
    w = abs(z + sqrt(z - 1) * sqrt(z + 1))
    return max(w, 1 / w)
end

# src/kernel/laplace3d_tensor_near.jl:368-382
function ref_tensor_isfar(p::TensorPanel, xl; quad_tol = 1e-12, η_gcq = 2.0, gcq_far::Symbol = :max)
    if DB.is_gcq(p.ru) || DB.is_gcq(p.rv)
        Lg = gcq_far === :max ? max(p.Lu, p.Lv) :
             gcq_far === :direction ? (DB.is_gcq(p.ru) && DB.is_gcq(p.rv) ? max(p.Lu, p.Lv) : DB.is_gcq(p.ru) ? p.Lu : p.Lv) :
             throw(ArgumentError("gcq_far must be :max or :direction, got :$gcq_far"))
        ref_rect_dist(p, xl) <= η_gcq * Lg && return false
    end
    r = xl .- p.o
    u = dot(r, p.eu) / p.Lu; v = dot(r, p.ev) / p.Lv; h = abs(dot(r, p.normal))
    du = max(0.0, -u, u - 1) * p.Lu; dv = max(0.0, -v, v - 1) * p.Lv
    est = 0.0
    DB.is_gcq(p.ru) || (est += ref_bernstein_rho(2u - 1, 2 * hypot(h, dv) / p.Lu)^(-2 * length(p.ru.x)))
    DB.is_gcq(p.rv) || (est += ref_bernstein_rho(2v - 1, 2 * hypot(h, du) / p.Lv)^(-2 * length(p.rv.x)))
    return est < quad_tol
end

# src/shape/box3d_gcq.jl:270-293
function ref_near_dirs(p::TensorPanel, xl; quad_tol, η_gcq, gcq_far)
    nu = nv = false
    if DB.is_gcq(p.ru) || DB.is_gcq(p.rv)
        both = DB.is_gcq(p.ru) && DB.is_gcq(p.rv)
        Lg = gcq_far === :max || both ? max(p.Lu, p.Lv) : DB.is_gcq(p.ru) ? p.Lu : p.Lv
        if ref_rect_dist(p, xl) <= η_gcq * Lg
            if gcq_far === :max || both
                nu = p.Lu >= p.Lv; nv = p.Lv >= p.Lu
            else
                nu = DB.is_gcq(p.ru); nv = DB.is_gcq(p.rv)
            end
        end
    end
    r = xl .- p.o
    u = dot(r, p.eu) / p.Lu; v = dot(r, p.ev) / p.Lv; h = abs(dot(r, p.normal))
    du = max(0.0, -u, u - 1) * p.Lu; dv = max(0.0, -v, v - 1) * p.Lv
    eu = DB.is_gcq(p.ru) ? 0.0 : ref_bernstein_rho(2u - 1, 2 * hypot(h, dv) / p.Lu)^(-2 * length(p.ru.x))
    ev = DB.is_gcq(p.rv) ? 0.0 : ref_bernstein_rho(2v - 1, 2 * hypot(h, du) / p.Lv)^(-2 * length(p.rv.x))
    if eu + ev >= quad_tol
        eu >= quad_tol / 2 && (nu = true)
        ev >= quad_tol / 2 && (nv = true)
    end
    return nu, nv
end

# src/shape/box3d_gcq.jl:297-312
function ref_target_dirs(p::TensorPanel, X, tree; quad_tol, η_gcq, gcq_far, min_size)
    L = max(p.Lu, p.Lv)
    cc = p.anchor .+ p.o .+ (p.Lu / 2) .* p.eu .+ (p.Lv / 2) .* p.ev
    n = min(length(p.ru.x), length(p.rv.x))
    ρs = quad_tol^(-1 / (2n)); As = (ρs + 1 / ρs) / 2; Bs = (ρs - 1 / ρs) / 2
    R = 1.05 * max(η_gcq * L + hypot(p.Lu, p.Lv) / 2, L / 2 * sqrt(As^2 + (1 + Bs)^2 + Bs^2))
    ok_u = p.Lu >= 2min_size; ok_v = p.Lv >= 2min_size
    nu = nv = false
    for t in DB.inrange(tree, collect(cc), R)
        xl = (X[1, t], X[2, t], X[3, t]) .- p.anchor
        a, b = ref_near_dirs(p, xl; quad_tol, η_gcq, gcq_far)
        nu |= a & ok_u; nv |= b & ok_v
        (nu || !ok_u) && (nv || !ok_v) && break
    end
    return nu, nv
end

# src/shape/box3d_gcq.jl:367-394 (the package's _target_skin, _panel_planes and _gcq_target_split: not the predicate)
function ref_target_refine(groups, X::AbstractMatrix; quad_tol::Real = 1e-10, η_gcq::Real = 2.0,
                           gcq_far::Symbol = :direction, max_depth::Int = 20, min_size::Real = 0.0, skin::Real = 0.0)
    T = Float64
    Xm = skin > 0 ? DB._target_skin(X, DB._panel_planes(p for (ps, _, _) in groups for p in ps), skin) : Matrix{Float64}(X)
    tree = DB.KDTree(Xm)
    out = [TensorPanel{T}[] for _ in groups]
    level = [(g, p) for (g, (ps, _, _)) in enumerate(groups) for p in ps]
    for depth in 0:max_depth
        isempty(level) && break
        dirs = Vector{Tuple{Bool, Bool}}(undef, length(level))
        Threads.@threads :dynamic for i in eachindex(level)
            dirs[i] = depth == max_depth ? (false, false) :
                ref_target_dirs(level[i][2], Xm, tree; quad_tol, η_gcq, gcq_far, min_size)
        end
        next = Tuple{Int, TensorPanel{T}}[]
        for (i, (g, p)) in enumerate(level)
            nu, nv = dirs[i]
            if !(nu || nv)
                push!(out[g], p)
            else
                _, gq, glc = groups[g]
                append!(next, [(g, k) for k in DB._gcq_target_split(p, nu, nv, gq, glc)])
            end
        end
        level = next
    end
    return out
end

# the planar builder's lists at fe502b1 (src/solver/planar_near.jl:124-127 _pn_frame and :308-333 _pn_lists), verbatim
# but for the names (ref_ prefix) and the DB. of package functions: the reference of admission = :planar
function ref_pn_frame(P)
    e3 = collect(P.normals[1]); e1 = normalize(collect(DB.curved_lpoint(P, 1.0, 0.0) .- DB.curved_lpoint(P, 0.0, 0.0)))
    return hcat(e1, cross(e3, e1), e3)
end
function ref_pn_lists(ps, X::Matrix{Float64}, Nrm::Matrix{Float64}, frames, diams::Vector{Float64}, η::Float64,
                      kernel::Symbol)
    np = length(ps)
    tree = DB.KDTree(X)
    tsl = Vector{Vector{Int}}(undef, np); inpl = Vector{BitVector}(undef, np)
    DB._tforeach(sortperm(diams; rev = true)) do k
        P = ps[k]; nP = frames[k][:, 3]; a0 = collect(P.anchor)
        ctr = reduce(.+, P.points) ./ DB.num_points(P)
        rad = maximum(norm(collect(y .- ctr)) for y in P.points)
        lim2 = (η * diams[k])^2
        ts = sort(filter(DB.inrange(tree, collect(ctr), rad + η * diams[k])) do t
            @inbounds x1, x2, x3 = X[1, t], X[2, t], X[3, t]
            any(y -> (x1 - y[1])^2 + (x2 - y[2])^2 + (x3 - y[3])^2 <= lim2, P.points)
        end)
        tsl[k] = ts
        inpl[k] = BitVector(map(ts) do t
            kernel == :dt || return false
            @inbounds x1, x2, x3 = X[1, t], X[2, t], X[3, t]
            @inbounds m1, m2, m3 = Nrm[1, t], Nrm[2, t], Nrm[3, t]
            off = nP[1] * (x1 - a0[1]) + nP[2] * (x2 - a0[2]) + nP[3] * (x3 - a0[3])
            c2 = (nP[2] * m3 - nP[3] * m2)^2 + (nP[3] * m1 - nP[1] * m3)^2 + (nP[1] * m2 - nP[2] * m1)^2
            abs(off) <= 1e-13 * (diams[k] + norm(a0)) && c2 <= 1e-24
        end)
    end
    return tsl, inpl
end


# The structure of nearbase's box Dᵀ correction (laplace3d_DT_tensor_corrections at 2e740d4): the near targets of
# every source panel (the rows of each of its columns). The GCQ source panels: the brute-force pair search of
# src/kernel/laplace3d_tensor_near.jl:441-451, verbatim but for the names (the pairs kept as (target, panel)); the
# GL×GL ones: SCTL's near list with the plane filter of ext/DielectricBIESCTLExt.jl:327-356 (sctl_gl_corrections),
# verbatim but for the names, through the extension's unchanged element and near-list helpers.
function ref_box_dt_structure(interface; quad_tol = 1e-12, η_gcq = 2.0, gcq_far::Symbol = :max)
    panels = interface.panels
    srcs = collect(eachindex(panels))
    gl = unique(filter(k -> is_gl_panel(panels[k]), srcs))
    counts = DB.num_points.(panels)
    offs = cumsum([0; counts])
    rng = [offs[k]+1:offs[k+1] for k in eachindex(panels)]
    Yl = [DB.tensor_local_points(p) for p in panels]
    near = [Tuple{Int, Int}[] for _ in panels]
    is_src = falses(length(panels)); is_src[srcs] .= true; is_src[gl] .= false
    Threads.@threads :dynamic for it in eachindex(panels)
        pt = panels[it]
        for (i, xo) in zip(rng[it], Yl[it])
            for (js, ps) in enumerate(panels)
                is_src[js] || continue
                ps.plane == pt.plane && continue
                xl = (pt.anchor .- ps.anchor) .+ xo
                ref_tensor_isfar(ps, xl; quad_tol, η_gcq, gcq_far) || push!(near[it], (i, js))
            end
        end
    end
    rows = [Int[] for _ in panels]
    for (i, js) in reduce(vcat, near)
        push!(rows[js], i)
    end
    foreach(sort!, rows)
    # the GL×GL panels: SCTL's near list and the plane filter
    ext = Base.get_extension(DielectricBIE, :DielectricBIESCTLExt)
    cols = DB.panel_column_ranges(interface)
    groups = ext._gl_elements(interface, gl, quad_tol, "ref")
    X0, N0 = DB._interface_targets_normals(interface)
    X = Matrix{Float64}(X0); Nrm = Matrix{Float64}(N0)
    Xs = copy(X)
    for g in groups, (e, k) in enumerate(g.ids)
        g.direct[e] && (Xs[:, cols[k]] .= g.X[:, (e - 1) * g.order^2 + 1:e * g.order^2])
    end
    try
        for g in groups
            plane = map(g.ids) do k
                P = panels[k]
                P isa Union{FlatPanel, DB.TensorPanel} || return nothing
                y1 = collect(P.points[1])
                (collect(P.normal), y1, 1e-12 * DB._gl_diam(P) + 8eps() * norm(y1), cols[k])
            end
            nl = ext._gl_near_list(g, Xs, (e, t) -> begin
                plane[e] === nothing && return true
                pn, y1, h, own = plane[e]
                t in own && return false
                x1, x2, x3 = X[1, t], X[2, t], X[3, t]
                abs(pn[1] * (x1 - y1[1]) + pn[2] * (x2 - y1[2]) + pn[3] * (x3 - y1[3])) <=
                    h + 8eps() * sqrt(x1^2 + x2^2 + x3^2) || return true
                abs(pn[1] * Nrm[1, t] + pn[2] * Nrm[2, t] + pn[3] * Nrm[3, t]) < 1 - 1e-12
            end)
            for (e, k) in enumerate(g.ids)
                rows[k] = collect(ext.near_targets(nl, e))
            end
        end
    finally
        foreach(g -> close(g.elist), groups)
    end
    return rows
end

# ---- snapping at 2e740d4 (src/kernel/laplace3d_tensor_near.jl:516-541), verbatim but for the names (ref_ prefix) and
# the DB. of package functions: the reference of the forwarding adapters _snap_to_gl_nodes and _snap_hbox
# (product_near_snap.jl) and of SCTLPotential's unmigrated targets ----

function ref_snap_to_gl_nodes(panels, gl, targets::AbstractMatrix; node = (k, j) -> panels[k].points[j], hit = nothing,
                              hbox = nothing)
    Xs = Matrix{Float64}(targets)
    (isempty(gl) || size(Xs, 2) == 0) && return Xs
    hb = hbox === nothing ? ref_snap_hbox(panels, Xs) : hbox
    tree = DB.NearestNeighbors.KDTree(Matrix{Float64}(targets))
    for k in gl
        P = panels[k]
        h = max(1e-13 * DB._gl_diam(P), hb)
        for (j, y) in enumerate(P.points), t in DB.NearestNeighbors.inrange(tree, collect(y), h)
            Xs[:, t] .= node(k, j)
            hit === nothing || (hit[t] = (k, j))
        end
    end
    return Xs
end

function ref_snap_hbox(panels, targets::AbstractMatrix)
    size(targets, 2) == 0 && return 0.0
    lo = vec(minimum(targets; dims = 2)); hi = vec(maximum(targets; dims = 2))
    for P in panels, y in P.points
        lo .= min.(lo, y); hi .= max.(hi, y)
    end
    return 2.0^-48 * maximum(hi .- lo)
end

# ---- the TensorPanel GCQPotential at 2e740d4 (src/solver/backends.jl:722-771), verbatim but for the names (ref_
# prefix), the DB. of package functions and its far operator (the unmatched one of 2e740d4: FMM3D's lfmm3d as
# laplace3d_pottrg_fmm3d, SCTL's _pottrg_far). The package functions it calls keep their 2e740d4 algorithm:
# tensor_near_row (the old box walk; its fine-grid fallback, for rules without clusters only, is the multiple roots
# now), tensor_isfar, sctl_gl_potential_corrections (its owners now _snap_targets', at max(1e-13 × the panel's size,
# 2^-48 × box), of targets already snapped here). The reference of product_near_potential.jl's pot_vs_old ----

ref_pottrg_far(far::FMM3DFarField, interface, targets) = laplace3d_pottrg_fmm3d(interface, Matrix{Float64}(targets), far.tol)
ref_pottrg_far(far::SCTLFarField, interface, targets) = DB._pottrg_far(far, interface, targets)

function ref_gcq_potential_tensor(ev::GCQPotential, interface::DB.DielectricInterface{TensorPanel{T}, T},
                                  targets::AbstractMatrix) where T
    size(targets, 1) == 3 || throw(DimensionMismatch("targets must be 3 × Nt"))
    panels = interface.panels
    gl = findall(is_gl_panel, panels)
    Xt = ref_snap_to_gl_nodes(panels, eachindex(panels), targets)
    nt = size(Xt, 2)
    offs = cumsum([0; DB.num_points.(panels)])
    Cgl = isempty(gl) ? nothing : sctl_gl_potential_corrections(interface, gl, Xt; tol = ev.quad_tol)
    gcq = findall(!is_gl_panel, panels)
    G(d) = 1 / (4π * sqrt(d[1]^2 + d[2]^2 + d[3]^2))
    tree = DB.NearestNeighbors.KDTree(Xt)
    rows = [Int[] for _ in panels]; cols = [Int[] for _ in panels]; vals = [T[] for _ in panels]
    foreach(k -> (DB._tensor_near_tables(panels[k].ru); DB._tensor_near_tables(panels[k].rv)), gcq)
    DB._blas_single() do
    Threads.@threads :dynamic for k in gcq
        ps = panels[k]
        ws = DB._TensorRowWS([ps])
        L = max(ps.Lu, ps.Lv)
        cc = ps.anchor .+ ps.o .+ (ps.Lu / 2) .* ps.eu .+ (ps.Lv / 2) .* ps.ev
        half_diag = hypot(ps.Lu, ps.Lv) / 2
        n = min(length(ps.ru.x), length(ps.rv.x))
        ρs = ev.quad_tol^(-1 / (2n))
        As = (ρs + 1 / ρs) / 2; Bs = (ρs - 1 / ρs) / 2
        R = 1.05 * max(ev.η_gcq * L + half_diag, L / 2 * sqrt(As^2 + (1 + Bs)^2 + Bs^2))
        for t in DB.NearestNeighbors.inrange(tree, collect(cc), R)
            x = (Xt[1, t], Xt[2, t], Xt[3, t])
            xl = x .- ps.anchor
            DB.tensor_isfar(ps, xl; quad_tol = ev.quad_tol, η_gcq = ev.η_gcq, gcq_far = ev.gcq_far) && continue
            row = DB.tensor_near_row(G, ps, xl; ws)
            for (j, y) in enumerate(ps.points)
                push!(rows[k], t); push!(cols[k], offs[k] + j)
                push!(vals[k], x == y ? row[j] : row[j] - G(x .- y) * ps.weights[j])
            end
        end
    end
    end
    Cgcq = sparse(reduce(vcat, rows), reduce(vcat, cols), reduce(vcat, vals), nt, offs[end])
    C = Cgl === nothing ? Cgcq : DB._add_corrections(Cgcq, Cgl)
    F = ref_pottrg_far(ev.far, interface, Xt)
    return DB.LinearMap{Float64}(σ -> F * σ .+ C * σ, nt, offs[end])
end
