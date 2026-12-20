# From the repo root, run OMP_NUM_THREADS=6 julia --project="$E" -t 6 test/references/split_sphere_reference.jl > test/references/split_sphere_rows.jl (set E to the curved120 project).
using DielectricBIE, LinearAlgebra, Printf
using FastGaussQuadrature: gausslegendre, gaussjacobi
import DielectricBIE as BI
isdefined(@__MODULE__, :lens_patches) || include("../shape/lens_patches.jl")

function chart_frame(f, u, v)
    FD = BI.ForwardDiff
    D = FD.Dual{typeof(FD.Tag(f, typeof(u)))}
    y = f(D(u, one(u), zero(u)), D(v, zero(v), one(v)))
    return FD.value.(y), FD.partials.(y, 1), FD.partials.(y, 2)
end

# Algebraic evaluation of the same first upper cap lmap. Exact sphere
# coordinates plus the Gauss rule-minus-integral moments of its offset.
struct SplitSphereChart
    anchor::NTuple{3, BigFloat}
    radial::Vector{BigFloat}
    vertical::Vector{BigFloat}
end

function SplitSphereChart(P)
    nodes, weights = BI._OFFSET_GL
    t = BigFloat.((1 .+ nodes) ./ 2)
    w = BigFloat.(weights ./ 2)
    err(k) = sum(w .* t.^k) - inv(BigFloat(k + 1))
    factor = one(BigFloat)
    a, b = BigFloat[], BigFloat[]
    for k in 0:27
        push!(a, factor * err(2k + 1))
        push!(b, factor * err(2k))
        factor *= -BigFloat(2k + 3) / (2k + 2)
    end
    return SplitSphereChart(BigFloat.(P.anchor), a, b)
end

function horner_derivative(c, t)
    f, df = c[end], zero(t)
    for i in length(c)-1:-1:1
        df = muladd(df, t, f)
        f = muladd(f, t, c[i])
    end
    return f, df
end

function chart_frame(f::SplitSphereChart, u::BigFloat, v::BigFloat)
    U, y = u / 8, v - 1
    s2 = 1 + y^2
    s = sqrt(s2)
    p = U^2 / s2
    a, da = horner_derivative(f.radial, p)
    b, db = horner_derivative(f.vertical, p)
    invr = inv(sqrt(s2 + U^2))
    r = invr - p * a / s
    z = U * (invr + b / s)
    dU_p = 2U / s2
    dy_p = -2p * y / s2
    dU_r = -U * invr^3 - (a + p * da) * dU_p / s
    dy_r = -y * invr^3 - ((a + p * da) * dy_p - p * a * y / s2) / s
    dU_z = invr - U^2 * invr^3 + (b + U * db * dU_p) / s
    dy_z = -U * y * invr^3 + U * (db * dy_p - b * y / s2) / s
    return (r, y * r, z - BigFloat(cos(π / 2))) .- f.anchor,
           (dU_r, y * dU_r, dU_z) ./ 8, (dy_r, r + y * dy_r, dy_z)
end

function kernel_pair(f, x, n, u, v)
    y, yu, yv = chart_frame(f, u, v)
    J = norm(cross(collect(yu), collect(yv)))
    d = x .- y
    r2 = dot(d, d)
    sl = J / (4 * big(pi) * sqrt(r2))
    return Float64(dot(n, d) * sl / r2), Float64(sl)
end

function graded_breaks(a, b, c, step)
    cuts = [a, b]
    a < c < b && push!(cuts, c)
    for side in (-1, 1)
        h = step
        while h < max(abs(c - a), abs(c - b))
            x = c + side * h
            a < x < b && push!(cuts, x)
            h *= 4
        end
    end
    return sort!(unique!(cuts))
end

intervals(cuts) = zip(cuts[1:end-1], cuts[2:end])
function segment_basis(r, k, u; weighted = true)
    a, b = r.segs[k]
    t = 2 * (u - a) / (b - a) - 1
    i = findfirst(==(t), r.z0)
    if i !== nothing
        basis = zeros(length(r.z0))
        basis[i] = 1
    else
        basis = r.bw ./ (t .- r.z0)
        basis ./= sum(basis)
    end
    return weighted ? u^r.pw .* basis : basis
end

# Integrate over triangles with vertex at the target. Grade the side
# parameter near the closest point of the side in the local tangent metric.
function polar!(dt, sl, P, on, x, n, k, rect, G, nodes, weights)
    u, v = on
    ua, ub, va, vb = rect
    corners = ((ua, va), (ub, va), (ub, vb), (ua, vb))
    E, F, H = G
    u0, v0 = BigFloat.(on)
    for i in 1:4
        p = corners[i] .- on
        e = corners[mod1(i + 1, 4)] .- corners[i]
        det = abs(p[1] * e[2] - p[2] * e[1])
        iszero(det) && continue
        a = E * e[1]^2 + 2F * e[1] * e[2] + H * e[2]^2
        b = E * p[1] * e[1] + F * (p[1] * e[2] + p[2] * e[1]) + H * p[2] * e[2]
        foot = -b / a
        width = sqrt(E * H - F^2) * det / a
        for (lo, hi) in intervals(graded_breaks(0.0, 1.0, foot, width)), j in eachindex(nodes)
            t = lo + (hi - lo) * nodes[j]
            d = p .+ t .* e
            for iρ in eachindex(nodes)
                ρ = nodes[iρ]
                du, dv = ρ .* d
                kd, ks = kernel_pair(P.fast, x, n, u0 + du, v0 + dv)
                eu = segment_basis(P.ru, k, u + du)
                ev = segment_basis(P.rv, 1, v + dv)
                w = det * (hi - lo) * weights[j] * ρ * weights[iρ]
                for b in eachindex(ev), a in eachindex(eu)
                    wb = w * eu[a] * ev[b]
                    dt[a, b] += wb * kd
                    sl[a, b] += wb * ks
                end
            end
        end
    end
end

# Composite Gauss rules away from the target with strips graded in both
# parameter directions. The strip abutting u=0 uses the density weight.
function exterior!(dt, sl, P, on, x, n, k, urange, vranges, ratio, gl, gj)
    u, v = on
    t, w = gl
    tj, wj = gj
    a, b = urange
    pw = P.ru.pw
    jacobi = iszero(a) && !iszero(pw)
    gap = max(a - u, u - b, 0.0)
    ucuts = jacobi || gap == 0 ? [a, b] : graded_breaks(a, b, u, max(gap, (b - a) / 64))
    for (ua, ub) in intervals(ucuts)
        us = jacobi ? ub .* tj : ua .+ (ub - ua) .* t
        wu = jacobi ? ub^(1 + pw) .* wj : (ub - ua) .* w
        U = stack([wi .* segment_basis(P.ru, k, ui; weighted = !jacobi) for (ui, wi) in zip(us, wu)])
        ubig = jacobi ? BigFloat(ub) .* tj : BigFloat(ua) .+ (BigFloat(ub) - ua) .* t
        width = max(ub - ua, ua - u, u - ub) * ratio
        for (l, r) in vranges
            l < r || continue
            for (va, vb) in intervals(graded_breaks(l, r, v, width))
                vs = va .+ (vb - va) .* t
                V = stack([((vb - va) * wi) .* segment_basis(P.rv, 1, vi) for (vi, wi) in zip(vs, w)])
                kd = zeros(length(us), length(vs))
                ks = similar(kd)
                # Place the nodes in extended precision as well. Close to v₀,
                # rounding a node to Float64 can perturb its separation.
                vbig = BigFloat(va) .+ (BigFloat(vb) - va) .* t
                for (j, vi) in enumerate(vbig), i in eachindex(us)
                    kd[i, j], ks[i, j] = kernel_pair(P.fast, x, n, ubig[i], vi)
                end
                dt .+= U * kd * V'
                sl .+= U * ks * V'
            end
        end
    end
end

function reference_fine_row(P, on, order)
    u, v = on
    x, yu, yv = chart_frame(P.fast, BigFloat.(on)...)
    n = cross(collect(yu), collect(yv))
    n = Tuple(n ./ ((P.flip ? -1 : 1) * norm(n)))
    G = Float64.((dot(yu, yu), dot(yu, yv), dot(yv, yv)))
    ratio = sqrt(G[1] / G[3])
    t, w = gausslegendre(order)
    tj, wj = gaussjacobi(order, 0.0, P.ru.pw)
    gl = ((1 .+ t) ./ 2, w ./ 2)
    gj = ((1 .+ tj) ./ 2, wj ./ 2^(1 + P.ru.pw))
    ru, rv = P.ru, P.rv
    nz, mz = length(ru.z0), length(rv.z0)
    dt = zeros(nz, mz, length(ru.segs))
    sl = zero(dt)
    for (k, (a, b)) in enumerate(ru.segs)
        dt_fine, sl_fine = view(dt, :, :, k), view(sl, :, :, k)
        if a <= u <= b
            # At s1, keep the singular rectangle away from the weighted
            # endpoint and integrate that endpoint by Gauss–Jacobi.
            if iszero(a) && !iszero(ru.pw)
                exterior!(dt_fine, sl_fine, P, on, x, n, k, (a, b / 2), ((0.0, 1.0),), ratio, gl, gj)
                a = b / 2
            end
            h = (b - a) * ratio
            lo, hi = max(0.0, v - h), min(1.0, v + h)
            polar!(dt_fine, sl_fine, P, on, x, n, k, (a, b, lo, hi), G, gl...)
            vranges = ((0.0, lo), (hi, 1.0))
        else
            vranges = ((0.0, 1.0),)
        end
        exterior!(dt_fine, sl_fine, P, on, x, n, k, (a, b), vranges, ratio, gl, gj)
    end
    return dt, sl, sign(dot(n, P.anchor .+ x))
end

# Map the fine-node integrals to the density basis of the current panel.
function contract_fine_row(P, fine)
    ru, rv = P.ru, P.rv
    nz = length(ru.z0)
    segments = reshape(fine, nz, length(rv.z0), length(ru.segs))
    row = zeros(length(rv.x), length(ru.x))
    for k in eachindex(ru.segs)
        U = view(ru.P, (k - 1) * nz .+ (1:nz), :)
        row .+= rv.P' * view(segments, :, :, k)' * U
    end
    return vec(row)
end

function reference_row(P, on, order)
    dt, sl, orientation = reference_fine_row(P, on, order)
    return contract_fine_row(P, dt), contract_fine_row(P, sl), orientation
end

function print_row(name, row)
    println("        ", name, " = [")
    for chunk in Iterators.partition(row, 4)
        println("            ", join(repr.(chunk), ", "), ",")
    end
    println("        ],")
end

function main()
    BLAS.set_num_threads(1)
    g = CurvedGeometry(lens_patches(1.0, π / 2, π / 2, 2.0, 8.0, 1.0))
    mesh = curved_gcq_mesh(g; nlev = 3, n_quad = 8, tol = 1e-12)
    panels = mesh.interface.panels
    k = findfirst(i -> mesh.panel_patch[i] <= 5 && panels[i].kind == :edge, eachindex(panels))
    P = panels[k]
    s1, s5 = P.ru.segs[1][2], P.ru.segs[5][2]
    targets = ((1.5s1, 0.37), (s1, 0.37), (s5, 0.0))
    fast = SplitSphereChart(P)

    # Check the algebraic chart against direct differentiation of the meshed lmap.
    for u in BigFloat.([0.0, s1, s5, 0.02, 0.5, 0.75, 0.9999, 1.0]), v in BigFloat.([0.0, 0.1, 0.37, 1.0])
        direct = chart_frame(P.lmap, u, v)
        estimate = chart_frame(fast, u, v)
        @assert maximum(norm(a .- b) for (a, b) in zip(direct, estimate)) < big"1e-45"
    end

    orders = (24, 36)
    jobs = [(i, order) for i in eachindex(targets) for order in orders]
    refs = Vector{Tuple{Array{Float64, 3}, Array{Float64, 3}, BigFloat}}(undef, length(jobs))
    chart = (; P.ru, P.rv, P.flip, P.anchor, fast)
    Threads.@threads for j in eachindex(jobs)
        i, order = jobs[j]
        refs[j] = reference_fine_row(chart, targets[i], order)
    end

    D = BI._gcq_curved_diam(P)
    println("# Order-36 same-chart fine-node rows generated by split_sphere_reference.jl.")
    println("const SPLIT_SPHERE_NEAR_EDGE_ROWS = (")
    for (j, on) in pairs(targets)
        coarse_dt, coarse_sl = map(fine -> contract_fine_row(P, fine), refs[2j - 1][1:2])
        dt_fine, sl_fine, orientation = refs[2j]
        dt, sl = contract_fine_row(P, dt_fine), contract_fine_row(P, sl_fine)
        scale = max(sum(abs, dt), sum(abs, sl) / D)
        defect = sum(abs, dt .- Float64(orientation) .* sl ./ 2) / sum(abs, sl)
        dt_gap = sum(abs, dt .- coarse_dt) / scale
        sl_gap = sum(abs, sl .- coarse_sl) / sum(abs, sl)
        @printf stderr "target=%s identity defect=%.9e Dᵀ order gap=%.9e SL order gap=%.9e\n" string(on) defect dt_gap sl_gap
        println("    (; on = ", on, ",")
        print_row(:dt, vec(dt_fine))
        print_row(:sl, vec(sl_fine))
        println("    ),")
    end
    println(")")
end

if abspath(PROGRAM_FILE) == @__FILE__
    setprecision(BigFloat, 192) do
        main()
    end
end
