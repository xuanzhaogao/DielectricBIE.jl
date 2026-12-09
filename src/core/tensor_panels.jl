# Tensor-product panels with a separate 1D rule in each direction.
#
# A `TensorRule1D` is a rule on [0,1] with interpolation data: Gauss-Legendre
# (one segment, identity interpolation) or a weighted GCQ edge rule (many fine
# segments, interpolation matrix, singular weight x^pw). A `TensorPanel` is the
# rectangle y(u,v) = anchor + o + u Lu eu + v Lv ev with rule `ru` in u and `rv`
# in v; edge panels use the GCQ rule across the edge (u, with the edge at u = 0)
# and Gauss-Legendre along it, corner panels may use GCQ in both directions.
#
# The panel stores its geometry relative to an exact anchor point (a box
# vertex): GCQ nodes lie within 1e-6 of an edge and their fine grids within
# 1e-16, below the resolution of absolute coordinates. Absolute `points` and
# `weights` are also stored, so the panel works with every routine that
# iterates `eachpoint` (FMM, right-hand sides, fluxes, potentials).

"""
    TensorRule1D

1D rule on [0,1]: nodes/weights `x, w`; fine segments `segs` with `z0, wz`
(Gauss-Legendre on [-1,1]) and barycentric weights `bw`; `P` maps node values
to fine-node values of v = f / x^pw; `fx, fw` (nz × nsegs) are each segment's
nodes and weights on [0,1], the weight x^pw included.
"""
struct TensorRule1D
    x::Vector{Float64}
    w::Vector{Float64}
    segs::Vector{Tuple{Float64, Float64}}
    z0::Vector{Float64}
    wz::Vector{Float64}
    bw::Vector{Float64}
    P::Matrix{Float64}
    pw::Float64
    fx::Matrix{Float64}
    fw::Matrix{Float64}
end

function TensorRule1D(x, w, segs, z0, wz, P, pw)
    fx = reduce(hcat, [sa .+ (sb - sa) / 2 .* (1 .+ z0) for (sa, sb) in segs])
    fw = reduce(hcat, [(sb - sa) / 2 .* wz for (sa, sb) in segs])
    bw = gl_barycentric_weights(z0, wz)
    if pw != 0
        fw .*= fx .^ pw
        # segment touching the edge: product weights ∫ s^pw ℓ_j(s) ds of the Lagrange
        # basis at its nodes (Gauss-Jacobi), exact for the weight however strong
        k = findfirst(sg -> sg[1] == 0, segs)
        if k !== nothing
            sb = segs[k][2]
            tj, wj = gaussjacobi(max(24, 2 * length(z0)), 0.0, pw)
            fw[:, k] .= _tensor_lagrange_mat(z0, bw, tj) * ((sb / 2)^(pw + 1) .* wj)
        end
    end
    return TensorRule1D(x, w, segs, z0, wz, bw, P, pw, fx, fw)
end

"n-point Gauss-Legendre as a `TensorRule1D`."
function gl_tensor_rule(n::Int)
    t, wt = gausslegendre(n)
    return TensorRule1D((1 .+ t) ./ 2, wt ./ 2, [(0.0, 1.0)], t, wt, Matrix(1.0I, n, n), 0.0)
end

"Weighted GCQ edge rule as a `TensorRule1D`."
gcq_tensor_rule(r::EdgeGCQRule) = TensorRule1D(r.x, r.w, r.segs, r.z0, r.wz, r.P, r.pw)

is_gcq(r::TensorRule1D) = length(r.segs) > 1

# (the global interpolation data travel with P: gcq_tensor_rule passes the EdgeGCQRule's own P)
gcq_global_interp(r::TensorRule1D) =
    is_gcq(r) ? gcq_global_interp(r.P, r.x, r.pw) :
                throw(ArgumentError("gcq_global_interp: a Gauss-Legendre rule has no GCQ data (its interpolant is global)"))

"""
    GlobalInterpWorkspace(r, nmax = 512)

Buffers of `global_interp!` for the GCQ rule `r` (points in chunks of `nmax`): one per task or thread, the rule's
data being shared read-only. A Gauss-Legendre rule needs none (`nothing`).
"""
struct GlobalInterpWorkspace
    P::Matrix{Float64}               # the rule's P (the identity of the rule the buffers serve)
    g::GCQGlobalInterp
    FT::Matrix{Float64}              # m × nmax: the powers s^q at a chunk of points
    HT::Matrix{Float64}              # n × nmax
end
function GlobalInterpWorkspace(r::TensorRule1D, nmax::Int = 512)
    g = gcq_global_interp(r)
    return GlobalInterpWorkspace(r.P, g, zeros(length(g.q), nmax), zeros(length(g.x), nmax))
end

# FT[:, a] = s^q at ts[a] (along the integer chains of q, see GCQGlobalInterp; the chain heads by ^)
function _gcq_powers_t!(FT, g::GCQGlobalInterp, ts)
    @inbounds for (a, t) in enumerate(ts)
        L = t > 0 ? log(t) : 0.0
        for k in g.order
            j = g.pred[k]
            if j == 0
                FT[k, a] = t^g.q[k]
            else
                dL = g.δ[k] * L
                FT[k, a] = FT[j, a] * t * (1 + dL * (1 + dL / 2))
            end
        end
    end
    return FT
end

_global_interp_check(g::GCQGlobalInterp, t) =
    (0 < t <= 1 || t == 0 && g.pw >= 0) ||
    throw(ArgumentError("global_interp!: the point $t is not in (0, 1] (the density is s^$(g.pw) times a smooth factor)"))

"""
    global_interp!(E, r, ts, ws) -> E

(length(ts) × n) map from the full nodal density σ(x) of the rule `r` to its values at the points `ts`: σ(ts) = E σ(x).
A GCQ rule (workspace `ws = GlobalInterpWorkspace(r)`): the global interpolant of `GCQGlobalInterp`, one formula on
(0, 1] that does not look at the fine segments, E = diag(ts^pw) h(ts) Hn⁻¹ diag(x^-pw) (by an LU solve, never an
inverse); s = 0 only for pw ≥ 0 (else an ArgumentError, the density being infinite there). A Gauss-Legendre rule
(`ws = nothing`): polynomial interpolation through its nodes on [0, 1] (the identity at the nodes). No allocation.
"""
function global_interp!(E::AbstractMatrix, r::TensorRule1D, ts::AbstractVector, ws)
    size(E) == (length(ts), length(r.x)) ||
        throw(DimensionMismatch("global_interp!: E must be $(length(ts)) × $(length(r.x)), got $(size(E))"))
    is_gcq(r) || return _gl_interp!(E, r, ts)
    ws isa GlobalInterpWorkspace && ws.P === r.P ||
        throw(ArgumentError("global_interp!: the workspace was not made for this rule"))
    g = ws.g; nmax = size(ws.FT, 2)
    for t in ts
        _global_interp_check(g, t)
    end
    for c0 in 1:nmax:length(ts)
        rows = c0:min(c0 + nmax - 1, length(ts)); nc = length(rows)
        FT = view(ws.FT, :, 1:nc); HT = view(ws.HT, :, 1:nc)
        _gcq_powers_t!(FT, g, view(ts, rows))
        mul!(HT, transpose(g.V), FT)                          # h(t)ᵀ = Vᵀ f(t)ᵀ
        ldiv!(transpose(g.lu), HT)                            # (h(t) Hn⁻¹)ᵀ
        @inbounds for (i, a) in enumerate(rows)
            st = g.pw == 0 ? 1.0 : ts[a]^g.pw
            for j in axes(E, 2)
                E[a, j] = HT[j, i] * st * g.xpw[j]
            end
        end
    end
    return E
end

# Gauss-Legendre (one segment [0, 1], nodes z0 on [-1, 1]): barycentric Lagrange, exact at the nodes
function _gl_interp!(E, r::TensorRule1D, ts)
    @inbounds for (a, t) in enumerate(ts)
        τ = 2t - 1
        j = findfirst(==(t), r.x)
        j === nothing && (j = findfirst(==(τ), r.z0))
        if j !== nothing
            for i in axes(E, 2)
                E[a, i] = i == j ? 1.0 : 0.0
            end
            continue
        end
        sm = 0.0
        for i in axes(E, 2)
            c = r.bw[i] / (τ - r.z0[i]); E[a, i] = c; sm += c
        end
        for i in axes(E, 2)
            E[a, i] /= sm
        end
    end
    return E
end

"""
    tensor_rule_interp(r, ts)

(length(ts) × n) matrix mapping node values of a function in the rule's span to
its values at the points `ts` ∈ (0,1): Lagrange interpolation on the fine
segment containing t, through the interpolation matrix `P`, times t^pw.
"""
function tensor_rule_interp(r::TensorRule1D, ts)
    E = zeros(length(ts), length(r.x))
    for (a, t) in enumerate(ts)
        k = clamp(searchsortedlast([sa for (sa, _) in r.segs], t), 1, length(r.segs))
        sa, sb = r.segs[k]
        τ = 2 * (t - sa) / (sb - sa) - 1
        j = findfirst(==(τ), r.z0)
        ℓ = j === nothing ? (c = r.bw ./ (τ .- r.z0); c ./ sum(c)) :
                            [i == j ? 1.0 : 0.0 for i in eachindex(r.z0)]
        nz = length(r.z0)
        E[a, :] .= (r.P[(k - 1) * nz .+ (1:nz), :]' * ℓ) .* (r.pw == 0 ? 1.0 : t^r.pw)
    end
    return E
end

"""
    TensorPanel{T}

Flat rectangular panel with tensor-product rules (see the file header). `kind`
is :gl, :edge (GCQ × GL) or :corner. Nodes are ordered (i_u, j_v) ->
(i-1) n_v + j.
"""
struct TensorPanel{T} <: AbstractPanel
    normal::NTuple{3, T}
    corners::Vector{NTuple{3, T}}
    is_edge::Bool
    kind::Symbol
    anchor::NTuple{3, T}
    o::NTuple{3, T}
    eu::NTuple{3, T}
    ev::NTuple{3, T}
    Lu::T
    Lv::T
    ru::TensorRule1D
    rv::TensorRule1D
    plane::Int
    points::Vector{NTuple{3, T}}
    weights::Vector{T}
end

tensor_lpoint(p::TensorPanel, u, v) = p.o .+ (u * p.Lu) .* p.eu .+ (v * p.Lv) .* p.ev

function TensorPanel(normal, anchor, o, eu, ev, Lu, Lv, ru::TensorRule1D, rv::TensorRule1D,
                     kind::Symbol, plane::Int)
    lp(u, v) = o .+ (u * Lu) .* eu .+ (v * Lv) .* ev
    corners = [anchor .+ lp(u, v) for (u, v) in ((0, 0), (1, 0), (1, 1), (0, 1))]
    points = [anchor .+ lp(u, v) for u in ru.x for v in rv.x]
    weights = [Lu * Lv * wu * wv for wu in ru.w for wv in rv.w]
    return TensorPanel{Float64}(normal, corners, kind != :gl, kind, anchor, o, eu, ev, Lu, Lv,
                                ru, rv, plane, points, weights)
end

Base.show(io::IO, p::TensorPanel) =
    print(io, "TensorPanel ($(p.kind)) with $(length(p.ru.x))×$(length(p.rv.x)) points")

num_points(p::TensorPanel) = length(p.points)
tensor_local_points(p::TensorPanel) = [tensor_lpoint(p, u, v) for u in p.ru.x for v in p.rv.x]

eachpoint(p::TensorPanel{T}) where T =
    (FlatPanelPointInfo{T, 3}(p.points[i], p.normal, p.weights[i], i) for i in eachindex(p.points))

# The box surface interpolator uses one Gauss-Legendre rule in both directions.
function _panel_rhs_rule(p::TensorPanel{T}) where T
    !is_gcq(p.ru) && !is_gcq(p.rv) && p.ru.z0 == p.rv.z0 ||
        throw(ArgumentError("box surface interpolation needs the same Gauss-Legendre rule in both directions"))
    return T === Float64 ? (p.ru.z0, p.ru.bw) : (T.(p.ru.z0), T.(p.ru.bw))
end

interface_approx(itf::DielectricInterface{TensorPanel{T},T}, values::AbstractVector{T}; tol::T = sqrt(eps(T))) where T =
    _interface_approx(itf, values, tol)

rhs_approx(itf::DielectricInterface{TensorPanel{T},T}, rhs::Function; tol::T = sqrt(eps(T))) where T =
    _rhs_approx(itf, rhs, tol)

interface_uniform_samples(itf::DielectricInterface{TensorPanel{T},T}, values::AbstractVector{<:Real};
                          n_sample::Int = 20, tol::T = sqrt(eps(T))) where T =
    _interface_uniform_samples(itf, values; n_sample, tol)
