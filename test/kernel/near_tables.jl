# The near tables of a rule (src/kernel/product_near.jl): their Gauss-Jacobi rules, built in BigFloat without touching
# the process-wide precision and published safely to concurrent readers, and the cached clusters' moments, which are the
# moment builder's (_moment_map!, src/kernel/near_leaf.jl) maps, against integrals of a subdivision of their own
# (independent of that one integrator) on dyadic and non-dyadic grids. Standalone (it also runs under Julia 1.10).
using DielectricBIE
import DielectricBIE as DB
using LinearAlgebra
using Test

include(joinpath(@__DIR__, "near_reference.jl"))

# a rule with the given fine segments whose nodes are the fine nodes (P the identity, weight s^pw)
function ntb_rule(segs; nz = 14, pw = 0.0)
    z0, wz = DB.gausslegendre(nz)
    x = reduce(vcat, [sa .+ (sb - sa) .* (1 .+ z0) ./ 2 for (sa, sb) in segs])
    w = reduce(vcat, [(sb - sa) / 2 .* wz for (sa, sb) in segs])
    return DB.TensorRule1D(x, w, segs, z0, wz, Matrix(1.0I, length(x), length(x)), pw)
end
# a contiguous non-dyadic grid from 0: ends from 1 down, divided alternately by 1.2 and by 3 (`pairs` times), then
# [lo, last end] (one extreme segment when lo is far below it) and [0, lo]
function ntb_nondyadic(pairs, lo)
    e = [1.0]
    for _ in 1:pairs
        push!(e, e[end] / 1.2, e[end] / 3.6)
    end
    e = reverse(push!(e, lo, 0.0))
    return [(e[k], e[k + 1]) for k in 1:length(e) - 1]
end

# the Lagrange basis of the nodes z at t, by products (not the package's barycentric evaluation)
ntb_lagrange(z, t) = [prod(((t - z[m]) / (z[i] - z[m]) for m in eachindex(z) if m != i); init = 1.0) for i in eachindex(z)]

# G[j, q] = ∫_lo^hi φ_j ℓ_q (φ_j the basis of r: s^pw times each segment's Lagrange polynomials through r.P; ℓ_q the
# Lagrange polynomials of the TENSOR_NEAR_Q Gauss-Legendre points of [lo, hi]) and A[j, q] = ∫ s^pw |P| |ℓ_i| |ℓ_q| (the
# scale of the rounding), by n points per piece of a subdivision of its own: a piece of a segment from s = 0 by the
# reference's Gauss-Jacobi rule (near_reference.jl), any other piece of a weighted segment cut at α, 2α, 4α, … from its
# left end α (the builder halves from the right end), so that s^pw is analytic around each
function ntb_moments_ref(r, lo, hi; n = 64)
    nz = length(r.z0); nb = size(r.P, 2); Q = DB.TENSOR_NEAR_Q
    zq = DB.gausslegendre(Q)[1]
    G = zeros(nb, Q); A = zeros(nb, Q)
    for (k, (sa, sb)) in enumerate(r.segs)
        pa, pb = max(lo, sa), min(hi, sb)
        pb > pa || continue
        Pk = r.P[(k - 1) * nz .+ (1:nz), :]
        cuts = [pa]
        if r.pw != 0 && pa > 0
            while 2 * cuts[end] < pb
                push!(cuts, 2 * cuts[end])
            end
        end
        push!(cuts, pb)
        for i in 1:length(cuts) - 1
            α, β = cuts[i], cuts[i + 1]
            jac = r.pw != 0 && α == 0
            t, w = jac ? _near_ref_gq(n, r.pw) : DB.gausslegendre(n)
            for (tj, wj) in zip(t, w)
                # (the coordinates from the offset δ: exact relative to a short segment, unlike s - s_a)
                δ = (β - α) * (1 + tj) / 2
                ws = jac ? ((β - α) / 2)^(r.pw + 1) * wj : (β - α) / 2 * wj * (r.pw == 0 ? 1.0 : (α + δ)^r.pw)
                Li = ntb_lagrange(r.z0, 2 * ((α - sa) + δ) / (sb - sa) - 1)
                Lq = ntb_lagrange(zq, 2 * ((α - lo) + δ) / (hi - lo) - 1)
                G .+= (ws .* (Pk' * Li)) .* Lq'
                A .+= (abs(ws) .* (abs.(Pk)' * abs.(Li))) .* abs.(Lq)'
            end
        end
    end
    return G, A
end

@testset "gauss_jacobi_accurate: the near tables' Gauss-Jacobi rules integrate (1 + x)^pw x^m to rounding" begin
    for pw in (-0.99, -0.9, -0.6, -0.27, 0.3), n in (12, 28, 32, 33, 64)
        x, w = DB._gauss_jacobi(n, pw)
        # ∫_{-1}^{1} (1 + x)^pw ((1 + x)/2)^m dx = 2^(pw + 1) / (pw + m + 1)
        @test maximum(m -> abs(sum(w .* ((1 .+ x) ./ 2) .^ m) * (pw + m + 1) / 2^(pw + 1) - 1), 0:8) <= 8 * eps()
        xr, wr = _near_ref_gj(n, pw)                                       # the reference's own refinement
        @test maximum(abs.(x .- xr) ./ (1 .+ xr)) <= 2 * eps() && maximum(abs.(w .- wr) ./ wr) <= 2 * eps()
    end
end

@testset "gauss_jacobi_near_minus_one: weights (1 + x)^pw up to the Float64 next to -1, at the near tables' orders" begin
    # As pw → -1 the first node nears -1 (1 + x₁ ≈ 0.014 (pw + 1) at 12 points, 0.002 (pw + 1) at 32) and carries nearly
    # all the mass, where 1 + x₁ is ill-conditioned in a node near -1: the rules at 12, 16 and 32 points (TENSOR_NEAR_M,
    # NEAR_PART_M and nz + Q at nz = 14, the orders of the default tables) equal the reference's 160-bit refinement, the
    # nodes bitwise (x₁ rounds to -1 below 1 + x₁ ≈ 1e-16) and the weights to 2 eps, and their sum is ∫ (1 + x)^pw to
    # rounding. pw = -0.999999 first cold, with a rule's tables, under a 64-bit ambient precision.
    pw0 = -0.999999
    r = ntb_rule(ntb_nondyadic(2, 1e-3); nz = 14, pw = pw0)          # its tables need (12, pw0), (16, pw0), (32, pw0)
    cold, tb = setprecision(BigFloat, 64) do
        (Dict(n => DB._gauss_jacobi(n, pw0) for n in (12, 16, 32)), DB._tensor_near_tables(r))
    end
    @test tb.gj == cold[12] && tb.pgj == cold[16] && tb.mgj == cold[32]
    for pw in (pw0, -1 + 1e-9, -1 + 1e-12, -1 + 1e-14, -1 + 1e-15, nextfloat(-1.0)), n in (12, 16, 32)
        x, w = pw == pw0 ? cold[n] : DB._gauss_jacobi_build(n, pw)
        xr, wr = _near_ref_gj(n, pw)
        @test x == xr
        @test maximum(abs.(w .- wr) ./ wr) <= 2 * eps()
        @test abs(sum(w) * (pw + 1) / 2^(pw + 1) - 1) <= 8 * eps()
    end
    @test_throws ArgumentError DB._gauss_jacobi_build(12, -1.0)
end

@testset "gauss_jacobi_central_root: an odd order's root near x = 0 (pw near 0), at the tables' order for nz = 15" begin
    # 33 = nz + Q at nz = 15 (ninterp = 15): the central root of P_33^(0, pw) tends to 0 with pw, where Newton's last
    # step is the recurrence's absolute rounding (~5e-34), not a fraction of |x|. pw = -1e-10 built cold through a
    # weighted rule's tables (their mgj), then pw = 1e-11; the nodes bitwise and the weights to 2 eps of the reference
    r = ntb_rule(ntb_nondyadic(2, 1e-3); nz = 15, pw = -1e-10)
    tb = DB._tensor_near_tables(r)
    @test length(tb.mgj[1]) == 33
    for (pw, (x, w)) in ((-1e-10, tb.mgj), (1e-11, DB._gauss_jacobi_build(33, 1e-11)))
        xr, wr = _near_ref_gj(33, pw)
        @test x == xr
        @test maximum(abs.(w .- wr) ./ wr) <= 2 * eps()
    end
end

@testset "gauss_jacobi_precision: the rules do not depend on the caller's BigFloat precision, nor change it" begin
    # (a refinement at the caller's precision would depend on it, and setprecision is process-wide on Julia 1.10: the
    # rules are refined in double-double arithmetic, without BigFloat). Under a 64-bit ambient precision: a cold rule,
    # a warm rule rebuilt, and a new rule's tables (their Gauss-Jacobi rules cold too) equal the default-precision ones
    p0 = precision(BigFloat)
    warm = DB._gauss_jacobi(28, -0.4321)                                # cached at the default precision
    r = ntb_rule(ntb_nondyadic(2, 1e-3); nz = 9, pw = -0.2468)         # (pw values used by no other test)
    cold, rebuilt, cached, tb = setprecision(BigFloat, 64) do
        (DB._gauss_jacobi(40, -0.3579), DB._gauss_jacobi_build(28, -0.4321), DB._gauss_jacobi(28, -0.4321),
         DB._tensor_near_tables(r))
    end
    @test precision(BigFloat) == p0
    @test cold == DB._gauss_jacobi_build(40, -0.3579)
    @test rebuilt == warm && cached === warm
    ts = DB._tensor_near_tables_build(r)
    @test all(f -> getfield(tb, f) == getfield(ts, f), fieldnames(DB._TensorNearTables))
end

@testset "near_tables_cold_concurrent: Gauss-Jacobi rules and tables built by several tasks at once" begin
    # Rules and (n, pw) new to this process, built by tasks spawned together, while one task watches BigFloat's
    # precision and others read existing tables: the precision never changes, the readers always get the published
    # tables, and every result equals a serial build
    p0 = precision(BigFloat)
    pws = [-0.8765 + 0.0617 * i for i in 0:5]                         # (used by no other test)
    rules = [ntb_rule(ntb_nondyadic(3, 1e-4); nz = 10, pw) for pw in pws]
    olds = [DB.gl_tensor_rule(8), ntb_rule(ntb_nondyadic(2, 1e-3); nz = 8, pw = -0.5)]
    told = [DB._tensor_near_tables(r) for r in olds]
    stop = Threads.Atomic{Bool}(false)
    watcher = Threads.@spawn begin
        lo = hi = precision(BigFloat); nobs = 0
        while !stop[]
            p = precision(BigFloat); lo = min(lo, p); hi = max(hi, p); nobs += 1
            yield()
        end
        (lo, hi, nobs)
    end
    readers = [Threads.@spawn begin
                   ok = true; nr = 0
                   while !stop[]
                       ok &= DB._tensor_near_tables(r) === t; nr += 1
                       yield()
                   end
                   ok && nr > 0
               end for (r, t) in zip(olds, told)]
    builders = [Threads.@spawn (DB._gauss_jacobi(64, pw), DB._tensor_near_tables(r)) for (pw, r) in zip(pws, rules)]
    res = fetch.(builders)
    stop[] = true
    lo, hi, nobs = fetch(watcher)
    @test (lo, hi) == (p0, p0)
    @test nobs > 0
    @test all(fetch.(readers))
    for (i, (pw, r)) in enumerate(zip(pws, rules))
        @test res[i][1] == DB._gauss_jacobi_build(64, pw)
        tb, ts = res[i][2], DB._tensor_near_tables_build(r)
        @test all(f -> getfield(tb, f) == getfield(ts, f), fieldnames(DB._TensorNearTables))
        @test DB._tensor_near_tables(r) === tb
    end
end

@testset "cluster_moments_nondyadic: Codex's grid, the cached clusters' constant moments ∫_0^{s_k} s^pw" begin
    # [0, 2^-30], [2^-30, 0.5], [0.5, 1] with pw = -0.9: one Gauss-Legendre pass on the whole positive segment
    # [2^-30, 0.5] (s^pw far from a polynomial there) gave 7.66409 for the cluster [0, 1], the moment builder 10
    r = ntb_rule([(0.0, 2.0^-30), (2.0^-30, 0.5), (0.5, 1.0)]; pw = -0.9)
    tb = DB._tensor_near_tables(r)
    G = zeros(size(r.P, 2), DB.TENSOR_NEAR_Q)
    DB._moment_map!(G, r, tb, 0.0, 0.0, 1.0, DB._NearWS().u)
    for (k, (_, sb)) in enumerate(r.segs)
        exact = big(sb)^(big(r.pw) + 1) / (big(r.pw) + 1)            # Σ_j φ_j = s^pw, Σ_q ℓ_q = 1
        _, A = ntb_moments_ref(r, 0.0, sb)
        @test abs(sum(tb.clu[k]) - exact) <= 16 * eps() * sum(A)
        k == 3 && @test abs(sum(G) - exact) <= 16 * eps() * sum(A)
    end
end

@testset "cluster_moments_vs_reference: cached clusters and live leaves vs integrals of a subdivision of their own" begin
    # The cluster tables are the moment builder's maps (one integrator, bitwise), and both match ntb_moments_ref to
    # max|Δ| ≤ 2e-14 max|G| + 16 eps max A. The moments are exact but for rounding, which reaches 1.0e-14 of the largest
    # moment against a 256-bit computation of the same integrals (the builder's, and the former tables' alike: the
    # leaf's ℓ_2 at the edge segment's points, which lie below the leaf's first node, where the second barycentric form
    # extrapolates; this reference's 1.3e-15 to 2.3e-15). An integrator's error is far above it: 0.4 of the largest
    # moment for the former tables on the grids with an extreme segment.
    ws = DB._NearWS()
    rules = [DB.gcq_tensor_rule(edge_gcq_rule(10.0, 1.0; tol = 1e-8)),
             DB.gcq_tensor_rule(DB.edge_gcq_rule([-0.6]; tol = 1e-10)),
             DB.gcq_tensor_rule(DB.edge_gcq_rule([-0.9]; tol = 1e-10)),
             DB.gcq_tensor_rule(edge_gcq_rule(11.9, 1.0; tol = 1e-12)),
             DB.gcq_tensor_rule(DB.edge_gcq_rule([-0.5]; tol = 1e-8, ninterp = 20)),   # nz = 20
             DB.gcq_tensor_rule(DB.edge_gcq_rule([-0.6]; tol = 1e-10, grid_tol = 1e-10)),   # halved cells (ratio 1.5)
             ntb_rule(vcat([(0.0, 2.0^-12)], [(2.0^-k, 2.0^(1 - k)) for k in 12:-1:1]); nz = 8),   # unweighted
             ntb_rule(ntb_nondyadic(4, 2.0^-30); nz = 10, pw = -0.9),                 # ratios 3 and 1.2, one extreme
             ntb_rule(ntb_nondyadic(10, 1e-6); nz = 12, pw = -0.6)]                 # ratios 1.2 and 3 to 3.6
    for r in rules
        tb = DB._tensor_near_tables(r)
        nb = size(r.P, 2); Q = DB.TENSOR_NEAR_Q
        for k in eachindex(r.segs)
            G = zeros(nb, Q)
            pts, G2 = DB._moment_map!(G, r, tb, 0.0, 0.0, r.segs[k][2], ws.u)
            @test G2 === G && pts == tb.cx[k] && G == tb.clu[k]
            Gr, A = ntb_moments_ref(r, 0.0, r.segs[k][2])
            @test maximum(abs, tb.clu[k] .- Gr) <= 2e-14 * maximum(abs, Gr) + 16 * eps() * maximum(A)
        end
        # live leaves [lo, hi] across segments, from a positive lower bound (as the traversal calls the builder: the
        # points offsets from lo)
        ns = length(r.segs)
        for (ka, kb) in ((2, ns), (max(2, ns - 3), ns), (2, min(ns, 4)))
            ka < kb || continue
            lo = (r.segs[ka][1] + r.segs[ka][2]) / 2; hi = (r.segs[kb][1] + 2 * r.segs[kb][2]) / 3
            G = zeros(nb, Q)
            DB._moment_map!(G, r, tb, lo, 0.0, hi - lo, ws.u)
            Gr, A = ntb_moments_ref(r, lo, hi)
            @test maximum(abs, G .- Gr) <= 2e-14 * maximum(abs, Gr) + 16 * eps() * maximum(A)
        end
    end
end
