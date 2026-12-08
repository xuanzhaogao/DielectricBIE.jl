# The one near builder (src/solver/near_blocks.jl) and what it pairs with: the node-rule policy (one pair decision
# for the far sum and the subtraction, backends.jl), the one CSC writer (_blocks_to_csc), the builder's blocks for
# TensorPanels (box Dᵀ), polyhedron panels (planar Dᵀ and single layer) and SCTL's GL×GL panels, against the
# independent references (near_reference.jl), the BigFloat direct sum, and test-local verbatim copies of the baseline's
# structure where the package tests cannot load nearbase (a script outside the suite compares with nearbase itself:
# results/polyhedra3d/110_near_quad_throughput/t32/). Absorbs planar_near_assembly.jl.
using DielectricBIE
import DielectricBIE as DB
using LinearAlgebra, SparseArrays, Random
using Logging: NullLogger, with_logger
using Test
using SCTL                  # the GL×GL panels' blocks (gl = :sctl) are SCTL's
include(joinpath(@__DIR__, "..", "kernel", "near_reference.jl"))     # _near_row_ref, _near_row_abs_ref
include("near_baseline_refs.jl")                                       # ref_pn_lists, ref_box_dt_structure

# ---- the node-rule policy and the CSC writer ----

# the baseline's sparse(::BlockCorrection) (src/core/block_corrections.jl:133-140 at fe502b1), verbatim but for the name
function ref_block_sparse(B::DB.BlockCorrection{T}) where T
    I = Int[]; J = Int[]; V = T[]
    for (rs, cs, M) in zip(B.rows, B.cols, B.blocks), (jc, c) in enumerate(cs), (l, r) in enumerate(rs)
        iszero(M[l, jc]) && continue
        push!(I, r); push!(J, c); push!(V, M[l, jc])
    end
    return sparse(I, J, V, B.m, B.n)
end

# B[r, j] -= the node-rule term of node j (points, weights; source normals for :d) at target ts[r], a scalar loop that
# skips the pairs with r² = 0 or r² < rcut²: the reference of _sub_node_rule!. Returns the pairs skipped.
function pnb_scalar_rule!(B, pts, wts, ts, X, Nrm, kind, rcut; normals = nothing)
    nskip = 0
    @inbounds for j in eachindex(pts)
        y = pts[j]; wj = wts[j]
        for (r, i) in enumerate(ts)
            d1, d2, d3 = X[1, i] - y[1], X[2, i] - y[2], X[3, i] - y[3]
            r2 = d1^2 + d2^2 + d3^2
            (r2 == 0 || r2 < rcut^2) && (nskip += 1; continue)
            B[r, j] -= kind == :dt ? wj * (Nrm[1, i] * d1 + Nrm[2, i] * d2 + Nrm[3, i] * d3) / (4π * r2 * sqrt(r2)) :
                       kind == :sl ? wj / (4π * sqrt(r2)) :
                       wj * (normals[j][1] * -d1 + normals[j][2] * -d2 + normals[j][3] * -d3) / (4π * r2 * sqrt(r2))
        end
    end
    return nskip
end

@testset "node-rule policy: one decision for the far sum and the subtraction" begin
    # one source at the origin, targets at r = rcut (1 ∓ 2 eps) along each axis and at r = 0: the direct far sum
    # (_close_direct!, the source in `close`) and the subtraction (_sub_node_rule!, an exact row of 0) skip the same
    # pairs, so far + correction is 0 bit for bit, and the decision is the policy's: below rcut skipped, above kept
    # (rcut = 0: r = 0 skipped, r = 1e-100 kept)
    for rcut in (2.0^-54 * 3.7, 1e-17, 0.0), ax in 1:3
        r1, r2 = rcut > 0 ? (rcut * (1 - 2eps()), rcut * (1 + 2eps())) : (0.0, 1e-100)
        X = zeros(3, 4); X[ax, 2] = r1; X[ax, 3] = r2; X[ax, 4] = 1.0                   # node 1 the source, at 0
        Nrm = zeros(3, 4); Nrm[ax, :] .= 1.0
        w = [0.37, 1.0, 1.0, 1.0]
        Y = DB._close_direct!(zeros(4, 1), reshape([1.0, 0.0, 0.0, 0.0], 4, 1), X, Nrm, w, [1], rcut)
        pol = DB._NodeRulePolicy(rcut)
        B = DB._sub_node_rule!(zeros(4, 1), [(0.0, 0.0, 0.0)], [0.37], [1, 2, 3, 4], X, Nrm, :dt, pol)
        @test Y[:, 1] .+ B[:, 1] == zeros(4)                         # the same pairs on both sides
        @test Y[1, 1] == 0 && Y[2, 1] == 0                            # coincident and below rcut: skipped
        @test Y[3, 1] != 0 && Y[4, 1] != 0                            # above: kept
        @test DB._skip_pair(r1^2, pol.rcut2) && !DB._skip_pair(r2^2, pol.rcut2)
    end
    @test_throws ArgumentError DB._NodeRulePolicy(-1.0)
    @test DB._NodeRulePolicy(0.3).rcut2 == 0.3^2
    @test_throws MethodError DB._NodeRulePolicy(0.3, 0.0)               # rcut2 is never set apart from rcut

    # the subtraction against the scalar loop it replaces, bit for bit, for the three kinds, coincident pairs among the
    # targets, and a policy that skips the close pairs (r < 0.3 here)
    rng = MersenneTwister(11); Xr = randn(rng, 3, 400); Nr = randn(rng, 3, 400); ts = sort(randperm(rng, 400)[1:150])
    pts = [Tuple(Xr[:, t]) for t in ts[1:7]]; append!(pts, [Tuple(randn(rng, 3)) for _ in 1:9]); wts = rand(rng, 16)
    sn = [Tuple(normalize(randn(rng, 3))) for _ in 1:16]
    for kind in (:dt, :sl, :d), rcut in (0.0, 0.3)
        B0 = randn(MersenneTwister(12), 150, 16); B1 = copy(B0)
        nskip = pnb_scalar_rule!(B0, pts, wts, ts, Xr, Nr, kind, rcut; normals = sn)
        DB._sub_node_rule!(B1, pts, wts, ts, Xr, Nr, kind, DB._NodeRulePolicy(rcut); normals = sn)
        @test reinterpret(UInt64, B1) == reinterpret(UInt64, B0)
        @test nskip >= (rcut > 0 ? 8 : 7)
    end
    @test_throws ArgumentError DB._sub_node_rule!(zeros(1, 1), pts[1:1], wts[1:1], [1], Xr, nothing, :dt, DB._NodeRulePolicy(0.0))
    @test_throws ArgumentError DB._sub_node_rule!(zeros(1, 1), pts[1:1], wts[1:1], [1], Xr, Nr, :x, DB._NodeRulePolicy(0.0))

    # the policies of the far fields: SCTL's and direct sums rcut = 0; FMM3D's 2^-54 × the nodes' extent
    X = [0.0 1.5 -0.25; 0.0 0.5 2.0; 1.0 -3.0 0.0]                     # extents 1.75, 2.0, 4.0
    @test DB.node_rule_policy(SCTLFarField(), X).rcut == 0
    @test DB.node_rule_policy(:direct, X).rcut == 0
    @test DB.node_rule_policy(FMM3DFarField(1e-12), X).rcut == 2.0^-54 * 4.0
    @test_throws ArgumentError DB.node_rule_policy(:fmm, X)
    # an FMM3D operator's: a matched one its rcut, a direct sum (every node in close) too; an unmatched one (rcut 0)
    # FMM3D's guaranteed skip without directly summed nodes, and none with some (its direct sum skips coincident pairs
    # only, the FMM ~2^-51 × box)
    w3 = ones(3); N3 = [0.0 0.0 0.0; 0.0 0.0 0.0; 1.0 1.0 1.0]
    @test DB.node_rule_policy(DB.FMM3DDTFar(X, w3, N3, 1e-12, [1, 2], 0.25)).rcut == 0.25
    @test DB.node_rule_policy(DB.FMM3DDTFar(X, w3, N3, 1e-12, [1, 2, 3], 0.0)).rcut == 0
    @test DB.node_rule_policy(DB.FMM3DDTFar(X, w3, N3, 1e-12, Int[], 0.0)).rcut == 2.0^-54 * 4.0
    @test_throws ArgumentError DB.node_rule_policy(DB.FMM3DDTFar(X, w3, N3, 1e-12, [1], 0.0))
end

@testset "_blocks_to_csc: the one CSC writer; sparse(::BlockCorrection)" begin
    rng = MersenneTwister(3)
    m, n = 40, 23
    cols = [1:4, 5:5, 9:15, 16:16, 17:23]                               # columns 6:8 held by no block
    tsl = [sort(randperm(rng, m)[1:k]) for k in (7, 0, 12, 1, 40)]
    blocks = [randn(rng, length(ts), length(c)) for (ts, c) in zip(tsl, cols)]
    blocks[1][2, :] .= 0.0; blocks[3][:, 2] .= 0.0; blocks[3][5, 4] = -0.0; blocks[4][1, 1] = 0.0
    I = Int[]; J = Int[]; V = Float64[]
    for (ts, c, B) in zip(tsl, cols, blocks), (jc, j) in enumerate(c), (r, t) in enumerate(ts)
        push!(I, t); push!(J, j); push!(V, B[r, jc])
    end
    C = DB._blocks_to_csc(m, n, tsl, cols, blocks; keep_zeros = true)
    @test C isa SparseMatrixCSC{Float64, Int} && size(C) == (m, n)
    @test nnz(C) == sum(length, blocks)                                 # every entry stored, zeros too
    @test Matrix(C) == Matrix(sparse(I, J, V, m, n))
    @test all(j -> rowvals(C)[nzrange(C, j)] == something(get(Dict(j => tsl[k] for k in eachindex(cols) for j in cols[k]), j, nothing), Int[]), 1:n)
    Cz = DB._blocks_to_csc(m, n, tsl, cols, blocks; keep_zeros = false)
    @test Cz == dropzeros(C) && nnz(Cz) == count(!iszero, V)
    @test rowvals(Cz) == rowvals(dropzeros(C)) && Cz.colptr == dropzeros(C).colptr
    # BlockCorrection from these blocks: sparse() is the writer without zeros, equal to the baseline's
    Bc = DB._block_correction(m, n, tsl, cols, blocks)
    Sb = sparse(Bc)
    @test Sb == ref_block_sparse(Bc) && nnz(Sb) == nnz(ref_block_sparse(Bc)) && rowvals(Sb) == rowvals(ref_block_sparse(Bc))
    @test Sb.colptr == ref_block_sparse(Bc).colptr
    # malformed input: rows not increasing, a block's size, overlapping columns, columns out of range
    @test_throws ArgumentError DB._blocks_to_csc(m, n, [[3, 2]], [1:1], [zeros(2, 1)]; keep_zeros = true)
    @test_throws ArgumentError DB._blocks_to_csc(m, n, [[2, 2]], [1:1], [zeros(2, 1)]; keep_zeros = true)
    @test_throws DimensionMismatch DB._blocks_to_csc(m, n, [[2, 3]], [1:2], [zeros(2, 1)]; keep_zeros = true)
    @test_throws ArgumentError DB._blocks_to_csc(m, n, [[1], [2]], [1:2, 2:3], [zeros(1, 2), zeros(1, 2)]; keep_zeros = true)
    @test_throws ArgumentError DB._blocks_to_csc(m, n, [[1]], [n:n+1], [zeros(1, 2)]; keep_zeros = true)
    @test_throws ArgumentError DB._blocks_to_csc(m, n, [[m + 1]], [1:1], [zeros(1, 1)]; keep_zeros = true)
    @test nnz(DB._blocks_to_csc(m, n, Vector{Int}[], UnitRange{Int}[], Matrix{Float64}[]; keep_zeros = true)) == 0
end

include("near_builder_meshes.jl")      # pnb_boxes, pnb_octahedron, pnb_hash_builds

# the planar configuration of GCQNearQuad (Task 6.1's translation of PlanarProductNearQuad)
pnb_planar(; kw...) = GCQNearQuad(; gl = :product, admission = :planar, η_gcq = 1.5, assume_flat = true, max_depth = 80, kw...)

# the builder's blocks with no node rule subtracted (the policy skips every pair: rcut = Inf): the exact rows
pnb_rows(itf, kernel, q; sources = eachindex(itf.panels)) =
    (X = DB._node_coords(itf); DB._near_panel_blocks(itf, kernel, X[1], kernel == :dt ? X[2] : nothing, DB._node_owners(itf);
                                                     sources, q, policy = DB._NodeRulePolicy(Inf)))

# ---- the builder ----

@testset "near_sources_subsets: sources positional, any subset, full dimensions" begin
    for (itf, q) in ((pnb_boxes(), GCQNearQuad(reuse = false)), (pnb_boxes(), GCQNearQuad(reuse = false, gl = :product)),
                     (pnb_octahedron(), pnb_planar(reuse = false)))
        ps = itf.panels; n = DB.num_points(itf); cols = panel_column_ranges(itf)
        gl = findall(is_gl_panel, ps); gcq = findall(!is_gl_panel, ps)
        @test !isempty(gl) && !isempty(gcq)
        C = near_corrections(q, itf)
        @test size(C) == (n, n) && C == near_corrections(q, itf, eachindex(ps))
        on(s) = (m = falses(n); foreach(k -> m[cols[k]] .= true, s); m)
        for s in (Int[], [gcq[1]], [gl[1]], [gcq[2], gl[1], gcq[2], gl[1]], reverse(vcat(gl[1:2], gcq[1:3])), gl, gcq)
            Cs = near_corrections(q, itf, s)                              # positional
            m = on(s)
            @test size(Cs) == (n, n)
            @test nnz(Cs[:, .!m]) == 0                                    # the other columns empty
            @test Cs[:, m] == C[:, m]                                     # these columns as in the whole build
            @test nnz(Cs) == sum(k -> length(cols[k]) * length(rowvals(C[:, cols[k][1]])), unique(s); init = 0)
        end
        @test near_corrections(q, itf, gl) + near_corrections(q, itf, gcq) == C
        @test_throws ArgumentError near_corrections(q, itf, [length(ps) + 1])
    end
end

# The rows of the builder's blocks (rcut = Inf: nothing subtracted) at sampled near targets against _near_row_ref, in
# the Global Constraints' metrics, on the threads: `npan` source panels of each kind (GL×GL, edge, corner), each with
# its `per` nearest near targets and `per` random ones. Returns the worst values and the count of rows over the bound.
function pnb_rows_vs_ref(itf, B, tsl; npan = 6, per = 2, rng = MersenneTwister(5))
    ps = itf.panels; X, Nrm = DB._node_coords(itf)
    owner = reduce(vcat, [fill(k, DB.num_points(P)) for (k, P) in enumerate(ps)])
    lpts = reduce(vcat, [DB.tensor_local_points(P) for P in ps])
    work = Tuple{Int, Int}[]
    for kind in unique(P.kind for P in ps)
        ks = filter(k -> ps[k].kind == kind && !isempty(tsl[k]), eachindex(ps))
        for k in ks[randperm(rng, length(ks))[1:min(npan, end)]]
            d = [minimum(norm(X[:, t] .- collect(y)) for y in ps[k].points) for t in tsl[k]]
            foreach(r -> push!(work, (k, r)), unique(vcat(sortperm(d)[1:min(per, end)], rand(rng, eachindex(tsl[k]), per))))
        end
    end
    res = Vector{NTuple{3, Float64}}(undef, length(work))
    Threads.@threads :dynamic for i in eachindex(work)
        k, r = work[i]; P = ps[k]; t = tsl[k][r]; nt = (Nrm[1, t], Nrm[2, t], Nrm[3, t])
        xl = (ps[owner[t]].anchor .- P.anchor) .+ lpts[t]
        kern(dd) = (nt[1] * dd[1] + nt[2] * dd[2] + nt[3] * dd[3]) / (4π * norm(dd)^3)
        ref = _near_row_ref(kern, P, xl); A = _near_row_abs_ref(kern, P, xl)
        Δ = B[k][r, :] .- ref
        card = maximum(abs, Δ) / sum(abs, ref)
        ok = card <= 1e-13 + 16 * eps() * maximum(A) / sum(abs, ref)
        dens = 0.0
        for σ in (cos.(1:length(ref)), sin.(3 .* (1:length(ref))) .+ 0.2)
            den = dot(abs.(ref), abs.(σ)); e = abs(dot(Δ, σ)) / den
            ok &= e <= 1e-13 + 16 * eps() * dot(A, abs.(σ)) / den
            dens = max(dens, e)
        end
        res[i] = (card, dens, ok ? 0.0 : 1.0)
    end
    kinds = unique(ps[k].kind for (k, _) in work)
    return (card = maximum(first, res), dens = maximum(x -> x[2], res), n = length(res), fails = Int(sum(last, res)), kinds)
end

@testset "near_blocks_vs_reference: the box blocks' rows against _near_row_ref" begin
    itf = pnb_boxes(nlev = 1)                         # GL×GL, edge and corner panels
    # every panel by the traversal (gl = :product)
    q = GCQNearQuad(gl = :product, reuse = false)
    tsl, B, st = pnb_rows(itf, :dt, q)
    w = pnb_rows_vs_ref(itf, B, tsl)
    @info "box blocks vs _near_row_ref (2-box mesh, nlev 1)" rows = w.n w.kinds worst_cardinal = w.card worst_density = w.dens
    @test w.n >= 50 && Set(w.kinds) == Set([:gl, :edge, :corner]) && w.fails == 0
    # reuse on: the same lists, rows shared exactly (bit for bit) or by the gated tier (the boxes differ in size and
    # place: within its bound, 1e-12 of a row's absolute term sum)
    tsr, Br, sr = pnb_rows(itf, :dt, GCQNearQuad(gl = :product, reuse = true))
    @info "box rows with reuse" sr.computed sr.exact sr.gated sr.uncertified
    @test tsr == tsl && sr.exact > 0 && sr.computed + sr.exact + sr.gated == st.computed
    @test all(k -> isempty(B[k]) || maximum(abs, Br[k] .- B[k]) <= 1e-11 * maximum(abs, B[k]), eachindex(B))
    # the box builder this replaced (the nearbase algorithm, deleted in Task 3.3) made each entry of a GCQ panel's column
    # -tensor_near_row(∂_{n_x} G)_j - plain_j (nodes in the anchor frame): on a sample of the near pairs, the values
    # differing by the old quadrature's error (reported, not asserted [R5-6]; the real nearbase and the deleted builder
    # are compared outside the suite: results/.../110_near_quad_throughput/t32, structure identical, values ≤ 7.7e-14 of
    # a column's largest entry), and the sign of the correction (Codex Phase 1 item 7): Val(:dt) − plain has the sign of
    # the old -_tensor_dnG − plain wherever an entry is above 1e-3 of the sample's largest
    C = near_corrections(GCQNearQuad(), itf; policy = DB.node_rule_policy(FMM3DFarField(1e-12), first(DB._node_coords(itf))))
    X, Nrm = DB._node_coords(itf); ps = itf.panels; cols = panel_column_ranges(itf)
    own = [(k, i) for k in eachindex(ps) for i in eachindex(cols[k])]
    rng = MersenneTwister(5); new = Float64[]; old = Float64[]
    for k in findall(!is_gl_panel, ps)[1:3:end]
        P = ps[k]; ts = rowvals(C)[nzrange(C, first(cols[k]))]
        for t in ts[randperm(rng, length(ts))[1:min(3, end)]]
            kt, it = own[t]; nx = Tuple(Nrm[:, t]); x = Tuple(X[:, t])
            row = DB.tensor_near_row(d -> DB._tensor_dnG(nx, d), P, (ps[kt].anchor .- P.anchor) .+ DB.tensor_local_points(ps[kt])[it])
            append!(old, [-row[j] - DB.laplace3d_grad(P.points[j], x, nx) * P.weights[j] for j in eachindex(cols[k])])
            append!(new, [C[t, c] for c in cols[k]])
        end
    end
    @info "box Dᵀ correction vs the old box builder's entries (2-box mesh, nlev 1, sample)" entries = length(old) max_abs_diff = maximum(abs, new .- old) max_entry = maximum(abs, old)
    big = findall(>(1e-3 * maximum(abs, old)), abs.(old))
    @test length(old) > 1000 && !isempty(big) && all(sign.(new[big]) .== sign.(old[big]))
end

@testset "csc_structure: the public CSC is nearbase's, sparse(::BlockCorrection) the zero-dropped one" begin
    itf = pnb_boxes(nlev = 1)
    n = DB.num_points(itf); cols = panel_column_ranges(itf)
    C = near_corrections(GCQNearQuad(), itf)
    ref = ref_box_dt_structure(itf)
    @test nnz(C) == sum(k -> length(ref[k]) * length(cols[k]), eachindex(cols))
    @test all(k -> all(j -> rowvals(C)[nzrange(C, j)] == ref[k], cols[k]), eachindex(cols))
    @test count(iszero, nonzeros(C)) == 0          # (no zero rows to keep: the targets on a panel's plane get none)
    # the operator's BlockCorrection, built from the blocks without the CSC: sparse() drops the zeros
    _, Bc = DB._dt_parts(SCTLFarField(tol = 1e-12), GCQNearQuad(), itf)
    @test Bc isa BlockCorrection
    S = sparse(Bc)
    @test S == dropzeros(C) && rowvals(S) == rowvals(dropzeros(C)) && nnz(S) == nnz(dropzeros(C))
    @test S == ref_block_sparse(Bc)
    @test BlockCorrection(Bc, itf) === Bc
    x = randn(MersenneTwister(2), n)
    @test norm(Bc * x - C * x, Inf) <= 1e-14 * norm(C * x, Inf)
end

# ---- the assembled action under the node-rule policy ----

# (far + C) σ in BigFloat: at each target the exact rows (the builder's blocks with no rule subtracted, Bx) of the
# panels it is near times σ, and every other panel's node terms (Dᵀ w_j n_i·(x_i - y_j) / (4π r³)); a pair whose node
# is the target itself (r = 0) adds nothing. With the scale of the terms S_i (their absolute sum) and K_i, the absolute
# sum of the node terms of the near pairs the policy keeps (rcut2: its rcut²), which the far sum adds and the
# correction subtracts: their cancellation costs rounding of that size (limitation L1), nothing more if both sides
# keep the same pairs, the whole term where one side skips a pair the other keeps.
function pnb_ref_action(itf, tsl, Bx, σ, rcut2)
    X, Nrm = DB._node_coords(itf); ps = itf.panels; cols = panel_column_ranges(itf); n = size(X, 2)
    w = DB.all_weights(itf)
    y = zeros(BigFloat, n); S = zeros(n); K = zeros(n)
    near = [Set{Int}() for _ in 1:n]
    for k in eachindex(ps), (r, t) in enumerate(tsl[k])
        push!(near[t], k)
        y[t] += sum(BigFloat(Bx[k][r, j]) * σ[cols[k][j]] for j in axes(Bx[k], 2))
        S[t] += sum(abs(Bx[k][r, j] * σ[cols[k][j]]) for j in axes(Bx[k], 2))
    end
    Threads.@threads for i in 1:n
        acc = BigFloat(0); sc = 0.0; kc = 0.0
        for (k, P) in enumerate(ps), j in cols[k]
            d = BigFloat.(X[:, i]) .- BigFloat.(X[:, j]); r2 = sum(d .^ 2)
            r2 == 0 && continue
            v = w[j] * dot(BigFloat.(Nrm[:, i]), d) / (4 * BigFloat(π) * r2 * sqrt(r2)) * σ[j]
            if k in near[i]
                DB._skip_pair(sum(abs2, X[:, i] .- X[:, j]), rcut2) || (kc += abs(Float64(v)))
            else
                acc += v; sc += abs(Float64(v))
            end
        end
        y[i] += acc; S[i] += sc; K[i] = kc
    end
    return Float64.(y), S, K
end

# far + C at σ, C the builder's blocks under the far operator's policy (or `pol`), against the BigFloat sum: the
# absolute errors, S and K (pnb_ref_action), and the policy
function pnb_action(itf, F, q, σ; pol = DB.node_rule_policy(F))
    X, Nrm = DB._node_coords(itf)
    tsl, B, _ = DB._near_panel_blocks(itf, :dt, X, Nrm, DB._node_owners(itf); q, policy = pol)
    n = size(X, 2)
    C = DB._block_correction(n, n, tsl, panel_column_ranges(itf), B)
    Y = DB.apply_far!(zeros(n, 1), F, reshape(σ, n, 1))[:, 1] .+ C * σ
    txs, Bx, _ = pnb_rows(itf, :dt, q)
    @assert txs == tsl
    yr, S, K = pnb_ref_action(itf, txs, Bx, σ, pol.rcut2)
    return (err = abs.(Y .- yr), S, K, pol)
end
pnb_action_err(itf, F, q, σ) = (a = pnb_action(itf, F, q, σ); (maximum(a.err ./ (a.S .+ a.K)), a.pol))

# A stack of small TensorPanels (side 1/16, GL(3): a middle node at the centre exactly) over the origin, normal +z:
# A at z = 0 and its exact duplicate A2 (the same plane), B at z = δ (= 2^-55 × box: every node of A has one of B
# δ above it, a pair below rcut = 2^-54 × box whose node term w / (4π δ²), w ≈ 8e-4 along the target's normal, is
# ~1e29), D at z = 1e-15 (pairs with A and B in the band [2^-54, 2^-48] × box: A's nodes are sources with one target
# below rcut and another in the band), Cc at z = -1e-13 (a distinct parallel face 1e-13 away: product rows, no zero),
# these two smaller (sides s/32 and s/4, their middle nodes over the origin still: their node terms, cancelled to
# rounding, stay far below the skipped one's); and two panels elsewhere, offset and tilted against the stack (no
# symmetry; one a GCQ edge panel), that set box
function pnb_stack()
    s = 1 / 16; g3 = DB.gl_tensor_rule(3); gq = edge_gcq_rule(10.0, 1.0; tol = 1e-6)
    sq(z, plane, a = s) = TensorPanel((0.0, 0.0, 1.0), (0.0, 0.0, z), (-a / 2, -a / 2, 0.0), (1.0, 0.0, 0.0),
                                      (0.0, 1.0, 0.0), a, a, g3, g3, :gl, plane)
    rq = DB.gcq_tensor_rule(gq)
    E = TensorPanel((1.0, 0.0, 0.0), (0.21, -0.03, 0.02), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 0.11, 0.09,
                    rq, g3, :edge, 5)
    F = TensorPanel((0.0, -1.0, 0.0), (0.83, 0.47, 0.71), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.05, 0.07,
                    g3, g3, :gl, 6)
    base = [sq(0.0, 1), sq(0.0, 1), sq(1e-15, 3, s / 32), sq(-1e-13, 4, s / 4), E, F]
    box = DB._coord_box(first(DB._node_coords(DielectricInterface(base, fill(2.0, 6), fill(1.0, 6)))))
    δ = 2.0^-55 * box
    ps = vcat(base[1:2], [sq(δ, 2)], base[3:end])
    return DielectricInterface(ps, fill(2.0, length(ps)), fill(1.0, length(ps))), δ, box
end

@testset "assembled_action_policy: far + C against the BigFloat sum with the exact rows" begin
    itf, δ, box = pnb_stack()
    X, Nrm = DB._node_coords(itf); n = size(X, 2); w = DB.all_weights(itf)
    @test DB._coord_box(X) == box && 0.5 in DB.gl_tensor_rule(3).x
    cols = panel_column_ranges(itf)
    mid = cols[1][5]; above = cols[3][5]                                 # A's middle node, at the origin; B's above it
    @test X[:, mid] == [0.0, 0.0, 0.0] && X[:, above] == [0.0, 0.0, δ] && X[:, cols[2][5]] == X[:, mid]
    term = w[mid] / (4π * δ^2)
    @test term > 1e28                                                    # the node term the policy must skip
    rcut = 2.0^-54 * box
    @test δ < rcut && rcut < 1e-15 < 2.0^-48 * box && 1e-13 > 2.0^-48 * box
    σ = 1 .+ 0.5 .* sin.(1:n)
    q = GCQNearQuad(gl = :product, reuse = false)
    # the direct far sum and FMM3D (`close` off and on), each with its policy: A's middle node is a source with a target
    # below rcut and one in the band, so the matched FMM3D never sums it. The error within rounding of the terms both
    # sides carry (S + K): a pair one side skips and the other keeps would leave its whole term (~1/eps of that)
    direct = DB.FMM3DDTFar(X, w, Nrm, 1e-15, collect(1:n), rcut)
    for (F, bound) in ((direct, 64eps()), (DB._matched_fmm3d_far(itf, FMM3DFarField(1e-15)), 1e-13),
                       (DB._matched_fmm3d_far(itf, FMM3DFarField(1e-15; close = 0.05)), 1e-13))
        F !== direct && @test mid in F.close && F.rcut == rcut
        a = pnb_action(itf, F, q, σ)
        e = maximum(a.err ./ (a.S .+ a.K))
        @test a.pol.rcut == rcut
        @info "assembled action vs BigFloat, stack" close = length(F.close) err_rel_S_plus_K = e err_at_B_node = a.err[above]
        @test e < bound
        # the ~1e29 term is skipped on both sides: it is in neither K nor the error at B's node above A
        @test a.K[above] < 1e-6 * term && a.err[above] < 1e-4 * eps() * term
    end
    # without the cutoff on both sides (rcut = 0, the direct sum and the correction alike): consistent too, but the ~1e29
    # term enters both, and its cancellation leaves an error of its rounding at B's node, ~eps × 1e29
    F0 = DB.FMM3DDTFar(X, w, Nrm, 1e-15, collect(1:n), 0.0)
    a0 = pnb_action(itf, F0, q, σ; pol = DB._NodeRulePolicy(0.0))
    a1 = pnb_action(itf, direct, q, σ)
    @info "assembled action at B's node above A: rcut = 0 on both sides against the policy" err_rcut0 = a0.err[above] err_policy = a1.err[above] term
    @test a0.K[above] > term / 2 && a0.err[above] > 1e6 * a1.err[above]
    @test maximum(a0.err ./ (a0.S .+ a0.K)) < 64eps()
    # the mismatch the policy and the matched far rule out: the far sum keeps the pair (its close sum at rcut = 0, as the
    # unmatched FMM3D operator's) while the correction skips it (FMM3D's policy): the whole term is left
    am = pnb_action(itf, F0, q, σ; pol = DB.node_rule_policy(FMM3DFarField(1e-15), X))
    @info "assembled action, far sum and correction skipping different pairs" err_at_B_node = am.err[above]
    @test am.err[above] > term / 2
    # the sign convention, independent of the rows' code (Codex Phase 1 item 7): B's node δ above A's centre, normal +z,
    # sees A under half the solid angle, n·(x - y) > 0: its row sums to +1/2 (DielectricBIE's Dᵀ, w n·(x - y) / (4π r³));
    # A's node δ below B's centre to -1/2
    tsl, Bx, _ = pnb_rows(itf, :dt, q)
    @test abs(sum(Bx[1][findfirst(==(above), tsl[1]), :]) - 0.5) < 1e-12
    @test abs(sum(Bx[3][findfirst(==(mid), tsl[3]), :]) + 0.5) < 1e-12
    # the exact duplicates (A and A2, one plane): no rows between them (Dᵀ vanishes in the plane, the plane id says so)
    @test isempty(intersect(tsl[1], cols[2])) && isempty(intersect(tsl[2], cols[1]))
    @test issubset(cols[4], tsl[1]) && issubset(cols[5], tsl[1])        # the 1e-15 and 1e-13 faces: product rows
end

# Tilted coplanar flat panels (callable maps, assume_flat): P1, a neighbour P2 sharing its side (parallel normal),
# P3 beside them with the opposite normal (flip), Q across the plane, its middle row of nodes in it (a non-parallel
# normal); and a panel off the plane
function pnb_tilted()
    R = Matrix(qr([0.8 0.1 0.3; -0.2 0.9 0.4; 0.1 -0.3 0.7]).Q)
    s = 0.25; g3 = DB.gl_tensor_rule(3); gq = DB.gcq_tensor_rule(edge_gcq_rule(10.0, 1.0; tol = 1e-6))
    pan(f, ru, rv; flip = false, kind = :gl) = CurvedPanel((0.1, -0.2, 0.3), (u, v) -> Tuple(R * f(u, v)), ru, rv; kind, flip)
    P1 = pan((u, v) -> [(u - 0.5) * s, (v - 0.5) * s, 0.0], gq, g3; kind = :edge)
    P2 = pan((u, v) -> [(u + 0.5) * s, (v - 0.5) * s, 0.0], g3, g3)
    P3 = pan((u, v) -> [(u - 0.5) * s, (v + 0.6) * s, 0.0], g3, g3; flip = true)
    Q = pan((u, v) -> [1.6 * s, (u - 0.5) * s, (v - 0.5) * s], g3, g3)
    O = pan((u, v) -> [(u - 0.3) * s, (v - 0.4) * s, 0.4 * s], g3, g3)
    ps = [P1, P2, P3, Q, O]
    return DielectricInterface{CurvedPanel, Float64}(ps, fill(2.0, 5), fill(1.0, 5)), R
end

@testset "assembled_action_policy: tilted coplanar panels, parallel and non-parallel target normals" begin
    itf, R = pnb_tilted()
    ps = itf.panels; cols = panel_column_ranges(itf)
    X, Nrm = DB._node_coords(itf); n = size(X, 2)
    q = pnb_planar(reuse = false)
    tsl, B, st = DB._near_panel_blocks(itf, :dt, X, Nrm, DB._node_owners(itf); q, policy = DB._NodeRulePolicy(0.0))
    txs, Bx, _ = pnb_rows(itf, :dt, q)
    # on P1: the coplanar nodes of P2 and P3 (parallel normals, P3's opposite) are analytic zero rows, so block =
    # -(node rule); Q's middle row (in the plane, normal along it) gets a product row
    zrows(k, c) = [findfirst(==(t), tsl[k]) for t in cols[c] if t in tsl[k]]
    @test !isempty(zrows(1, 2)) && !isempty(zrows(1, 3))
    @test all(r -> all(iszero, Bx[1][r, :]), vcat(zrows(1, 2), zrows(1, 3)))
    inq = [t for t in cols[4] if abs(dot(R[:, 3], X[:, t] .- collect(ps[1].points[1]))) < 1e-14]
    @test length(inq) == 3 && issubset(inq, tsl[2])
    @test all(t -> maximum(abs, Bx[2][findfirst(==(t), tsl[2]), :]) > 1e-3, inq)
    # those product rows against an independent reference: P2 as the TensorPanel it is (its frame R)
    P2t = TensorPanel(Tuple(R[:, 3]), (0.1, -0.2, 0.3), Tuple(R * [0.25 / 2, -0.25 / 2, 0.0]), Tuple(R[:, 1]), Tuple(R[:, 2]),
                      0.25, 0.25, ps[2].ru, ps[2].rv, :gl, 1)
    for t in inq
        nt = Tuple(Nrm[:, t]); kern(dd) = (nt[1] * dd[1] + nt[2] * dd[2] + nt[3] * dd[3]) / (4π * norm(dd)^3)
        xl = Tuple(X[:, t]) .- (0.1, -0.2, 0.3)
        ref = _near_row_ref(kern, P2t, xl); A = _near_row_abs_ref(kern, P2t, xl)
        Δ = Bx[2][findfirst(==(t), tsl[2]), :] .- ref
        @test maximum(abs, Δ) / sum(abs, ref) <= 1e-13 + 16 * eps() * maximum(A) / sum(abs, ref)
    end
    @test st.analytic_zero > 0
    # far + C, the direct far sum with its policy (rcut = 0), against the BigFloat sum with the exact rows (0 for the
    # coplanar parallel pairs): the far sum's terms of those pairs (~1e-17 / r³ from the rounding of the tilted nodes)
    # are cancelled by the blocks, bit for bit
    σ = 1 .+ 0.5 .* cos.(1:n)
    e, _ = pnb_action_err(itf, DB.FMM3DDTFar(X, DB.all_weights(itf), Nrm, 1e-15, collect(1:n), 0.0), q, σ)
    @info "assembled action vs BigFloat, tilted coplanar panels" err_rel_S_plus_K = e
    @test e < 64eps()
end

# blocks B1 (under rcut = rc) against B0 (rcut = 0): B1 = B0 + the node term (one rounding each) for 0 < r < rc,
# bitwise equal elsewhere; returns the pairs skipped and whether all agree
function pnb_cutoff_diff(itf, gl, t0, B0, B1, X, Nrm, rc)
    nsk = 0; ok = true
    for k in gl, (r, t) in enumerate(t0[k]), (j, y) in enumerate(itf.panels[k].points)
        d1, d2, d3 = X[1, t] - y[1], X[2, t] - y[2], X[3, t] - y[3]; r2 = d1^2 + d2^2 + d3^2
        if r2 < rc^2 && r2 > 0
            nsk += 1
            v = itf.panels[k].weights[j] * (Nrm[1, t] * d1 + Nrm[2, t] * d2 + Nrm[3, t] * d3) / (4π * r2 * sqrt(r2))
            ok &= abs(B1[k][r, j] - (B0[k][r, j] + v)) <= 4eps() * (abs(B0[k][r, j]) + abs(v))   # one rounding each
        else
            ok &= B1[k][r, j] == B0[k][r, j]
        end
    end
    return nsk, ok
end

@testset "assembled_action_policy: SCTL's GL×GL blocks subtract the node rule under the policy" begin
    itf = pnb_boxes()
    X, Nrm = DB._node_coords(itf); owners = DB._node_owners(itf)
    gl = findall(is_gl_panel, itf.panels)
    t0, B0 = DB._sctl_gl_blocks(itf, gl, :dt, X, Nrm, owners; tol = 1e-12, policy = DB._NodeRulePolicy(0.0))
    rc = 0.05                                                             # a cutoff that skips real pairs here
    t1, B1 = DB._sctl_gl_blocks(itf, gl, :dt, X, Nrm, owners; tol = 1e-12, policy = DB._NodeRulePolicy(rc))
    @test t0 == t1
    nsk, ok = pnb_cutoff_diff(itf, gl, t0, B0, B1, X, Nrm, rc)
    @test nsk > 0 && ok
    # the public adapter is these blocks under rcut = 0, every entry stored
    C = sctl_gl_corrections(itf, gl; tol = 1e-12)
    cols = panel_column_ranges(itf)
    @test all(k -> all(j -> rowvals(C)[nzrange(C, cols[k][j])] == t0[k] && nonzeros(C)[nzrange(C, cols[k][j])] == B0[k][:, j],
                       eachindex(cols[k])), gl)
end

# ---- the box Dᵀ users' pairing: the matched build and the legacy raw pairing ----

# Three equal squares (side 1/16) with a GCQ rule in u, so that their columns are the traversal's under gl = :sctl too
# (SCTL leaves out a GL panel's targets within 1e-12 of its size of its plane), stacked over the origin, normal +z: A at
# z = 0, B at z = δ = 2^-55 × box, D at z = 2^-52 × box. Every node of A has B's node δ above it (below rcut = 2^-54 ×
# box: its node term w / (4π δ²), 2e25 and more, must be skipped on both sides) and D's 2^-52 × box above it (in the band
# [2^-54, 2^-48] × box, and below FMM3D's own cutoff, 2^-51 × its box: FMM3D skips the pair, which a correction that
# keeps it must not meet unmatched): each node of A is a source with one target below rcut and another in the band.
# pnb_stack's GCQ edge panel (here its GCQ side the shorter, so that gcq_far = :direction measures another length than
# :max) and GL panel elsewhere, offset and tilted against the stack, set box. Every panel ε_in inside, ε_out = 1 outside.
function pnb_gcq_stack(; eps_in = 2.0)
    s = 1 / 16; g3 = DB.gl_tensor_rule(3); rq = DB.gcq_tensor_rule(edge_gcq_rule(10.0, 1.0; tol = 1e-6))
    sq(z, plane) = TensorPanel((0.0, 0.0, 1.0), (0.0, 0.0, z), (-s / 2, -s / 2, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                               s, s, rq, g3, :edge, plane)
    E = TensorPanel((1.0, 0.0, 0.0), (0.21, -0.03, 0.02), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 0.09, 0.11,
                    rq, g3, :edge, 5)
    F = TensorPanel((0.0, -1.0, 0.0), (0.83, 0.47, 0.71), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.05, 0.07,
                    g3, g3, :gl, 6)
    A = sq(0.0, 1)
    box = DB._coord_box(first(DB._node_coords(DielectricInterface([A, E, F], fill(2.0, 3), fill(1.0, 3)))))
    δ = 2.0^-55 * box; h = 2.0^-52 * box                       # (B and D, inside A's z extent, leave box as it is)
    ps = [A, sq(δ, 2), sq(h, 3), E, F]
    return DielectricInterface(ps, fill(Float64(eps_in), length(ps)), fill(1.0, length(ps))), δ, h, box
end

@testset "matched_fmm_pairing: the box operators (FMM3D and dense) and dielectric_operator(FMM3DFarField) against BigFloat" begin
    # ε_in = -1, ε_out = 1: τ = 0 (-0.0), so A σ is (far + C) σ itself, with no rounding of a diagonal term (|τ σ| ~ 1
    # against S + K ~ 1e-3 at F's nodes would hide the far sum's accuracy there)
    itf, δ, h, box = pnb_gcq_stack(eps_in = -1.0)
    @test all(iszero, DB._tensor_tau(itf))
    X, _ = DB._node_coords(itf); n = size(X, 2); cols = panel_column_ranges(itf); w = DB.all_weights(itf)
    rcut = 2.0^-54 * box
    @test DB._coord_box(X) == box && δ < rcut < h < 2.0^-48 * box
    @test all(j -> X[:, cols[2][j]] == X[:, cols[1][j]] .+ [0, 0, δ] && X[:, cols[3][j]] == X[:, cols[1][j]] .+ [0, 0, h],
              eachindex(cols[1]))
    @test !any(k -> is_gl_panel(itf.panels[k]), 1:3) && is_gl_panel(itf.panels[5])
    term = minimum(j -> w[j] / (4π * δ^2), cols[1])           # A's node terms at B's nodes, the least of them
    σ = 1 .+ 0.5 .* sin.(1:n)
    # the references: the exact rows without and with reuse (symmetric_dense_operator's GCQNearQuad shares rows)
    q = GCQNearQuad(reuse = false)                             # gl = :sctl: F's columns SCTL's, A's, B's, D's the traversal's
    tsl, Bx, _ = pnb_rows(itf, :dt, q)
    ref = pnb_ref_action(itf, tsl, Bx, σ, rcut^2)
    tsr, Bxr, _ = pnb_rows(itf, :dt, GCQNearQuad())
    refr = pnb_ref_action(itf, tsr, Bxr, σ, rcut^2)
    A, st = lhs_dielectric_box3d_gcq_fmm3d(itf, 1e-15; reuse = false)
    Aop = dielectric_operator(itf; far = FMM3DFarField(1e-15), near = q)
    Ad = lhs_dielectric_box3d_gcq_dense(itf; reuse = false)
    M = symmetric_dense_operator(itf, 1:n, 1:n)                # every node its own orbit: the dense operator itself
    # the statistics kept: the near pairs of the GCQ source panels, every row computed
    np = sum(k -> length(tsl[k]), findall(!is_gl_panel, itf.panels))
    @test st == (pairs = np, unique = np)
    # (far + C) σ within rounding of the terms both sides carry (S + K), the ≥ 2e25 terms of the pairs below rcut in
    # neither: the matched FMM3D operator sums A's, B's and D's nodes directly under the policy, as the blocks subtract;
    # the dense sums leave those pairs out of the node rule as their corrections do (without that, the whole term at B's
    # nodes: 5.0e28)
    for (what, y, (yr, S, K)) in (("lhs_dielectric_box3d_gcq_fmm3d", A * σ, ref), ("dielectric_operator", Aop * σ, ref),
                                  ("lhs_dielectric_box3d_gcq_dense", Ad * σ, ref), ("symmetric_dense_operator", M * σ, refr))
        err = abs.(y .- yr)
        r = err ./ (S .+ K)
        @info "assembled action vs BigFloat, GCQ stack: $what" err_rel_S_plus_K = maximum(r) err_at_B = maximum(err[cols[2]]) term
        @test maximum(r) < 64eps()
        @test maximum(err[cols[2]]) < 1e-6 * term
    end
end

@testset "legacy_raw_pairing: laplace3d_DT_fmm3d + laplace3d_DT_tensor_corrections keep the legacy contract" begin
    itf, _, _, box = pnb_gcq_stack()
    X, _ = DB._node_coords(itf); n = size(X, 2); cols = panel_column_ranges(itf)
    rcut = 2.0^-54 * box; legacy = DB._NodeRulePolicy(rcut)
    @test default_far_field() isa SCTLFarField && DB.node_rule_policy(default_far_field(), X).rcut == 0     # (using SCTL)
    # the band pairs (A's and B's nodes under D's) are counted and warned about
    C, st = @test_logs (:warn, r"closer than 2\^-48 × box size") match_mode = :any laplace3d_DT_tensor_corrections(itf; reuse = false)
    # the builder's CSC under the legacy cutoff 2^-54 × box, whatever default_far_field() says
    q = GCQNearQuad(reuse = false)
    Cb = near_corrections(q, itf; policy = legacy)
    @test C.colptr == Cb.colptr && C.rowval == Cb.rowval && reinterpret(UInt64, C.nzval) == reinterpret(UInt64, Cb.nzval)
    # the plain term skipped below the cutoff only: against the default policy's CSC (rcut = 0), C differs exactly in the
    # entries of the pairs closer than rcut, and there it is the exact row's entry (no node term subtracted)
    tsl, Bx, _ = pnb_rows(itf, :dt, q)
    C0 = near_corrections(q, itf)
    I, J, V = findnz(C); I0, J0, V0 = findnz(C0)
    @test I == I0 && J == J0
    below = Set((t, j) for (t, j) in zip(I, J) if 0 < sum(abs2, X[:, t] .- X[:, j]) < rcut^2)
    @test length(below) == length(cols[1]) + length(cols[2])          # A's nodes under B's, B's over A's
    @test Set(zip(I[V .!= V0], J[V .!= V0])) == below
    @test all(j -> C[cols[2][j], cols[1][j]] == Bx[1][findfirst(==(cols[2][j]), tsl[1]), j], eachindex(cols[1]))
    # (pairs, unique): the near pairs of the GCQ source panels and the rows computed, with and without reuse
    np = sum(k -> length(tsl[k]), findall(!is_gl_panel, itf.panels))
    @test st == (pairs = np, unique = np)
    _, sr = with_logger(() -> laplace3d_DT_tensor_corrections(itf), NullLogger())
    _, _, br = DB._near_panel_blocks(itf, :dt, X, DB._node_coords(itf)[2], DB._node_owners(itf); q = GCQNearQuad(),
                                     policy = legacy)
    @test sr == (pairs = np, unique = br.computed) && br.computed < np
    # every keyword reaches the builder: the same CSC as near_corrections with it, and another than without it (η_gcq and
    # gcq_far at quad_tol 1e-3: at 1e-12 the GL direction's reach puts every node near every panel of the stack)
    legacy_csc(kw) = first(with_logger(() -> laplace3d_DT_tensor_corrections(itf; reuse = false, kw...), NullLogger()))
    for (base, kw) in (((;), (quad_tol = 1e-6,)), ((quad_tol = 1e-3,), (η_gcq = 6.0,)), ((quad_tol = 1e-3,), (gcq_far = :direction,)),
                       ((;), (reuse = true,)), ((;), (sources = [1, 4, 5],)))
        k = only(keys(kw))
        Ck = legacy_csc(merge(base, kw))
        qk = GCQNearQuad(; reuse = false, base..., (k == :sources ? (;) : kw)...)
        ref = near_corrections(qk, itf, k == :sources ? kw.sources : eachindex(itf.panels); policy = legacy)
        @test Ck.colptr == ref.colptr && Ck.rowval == ref.rowval && reinterpret(UInt64, Ck.nzval) == reinterpret(UInt64, ref.nzval)
        @test k == :reuse || Ck != legacy_csc(base)
    end
    # the raw pairing's action: at the nodes without band pairs (E's and F's) the BigFloat sum within FMM3D's accuracy.
    # At the stack's, the band's hazard the warning names, reported, not asserted: it rests on FMM3D's internal cutoff
    # (~2^-51 × its box in FMM3D 1.0.1), below which it skips D's pairs while C subtracts their node terms, leaving the
    # whole term (1.0 of S + K at A's nodes with 1.0.1; the matched build of the test above rules it out)
    σ = 1 .+ 0.5 .* sin.(1:n)
    yr, S, K = pnb_ref_action(itf, tsl, Bx, σ, rcut^2)
    r = abs.(laplace3d_DT_fmm3d(itf, 1e-15) * σ .+ C * σ .- yr) ./ (S .+ K)
    @info "raw pairing vs BigFloat, GCQ stack" err_rel_S_plus_K_EF = maximum(r[vcat(cols[4], cols[5])]) err_rel_S_plus_K_A = maximum(r[cols[1]])
    @test maximum(r[vcat(cols[4], cols[5])]) < 64eps()
end

# The stack of pnb_gcq_stack as Gauss-Legendre CurvedPanels with callable maps (order 4: SCTL's own elements): A at
# z = 0, B at 2^-55 × box, D at 2^-52 × box, every node of A a source with one target below rcut = 2^-54 × box and
# another in the band below FMM3D's own cutoff (a CurvedPanel has no in-plane filter in SCTL's near list: B's and D's
# nodes get SCTL rows on A), and a GL panel elsewhere that sets box. SCTLNearCorrection's interface, and GCQNearQuad's
# legacy curved branch (CurvedPanels under admission = :tensor), whose GL×GL panels are SCTL's too. (Its curved engine
# cannot take these pairs: a target within 1e-13 of a GCQ panel's diameter is on the panel for it, an error for another
# panel's node, and one 2.5e-11 of the panel's size above it costs seconds a row.)
function pnb_curved_stack(; eps_in = 2.0)
    s = 1 / 16; g4 = DB.gl_tensor_rule(4)
    sq(z) = CurvedPanel((0.0, 0.0, z), (u, v) -> ((u - 0.5) * s, (v - 0.5) * s, 0.0), g4, g4; kind = :gl)
    F = CurvedPanel((0.83, 0.47, 0.71), (u, v) -> (0.05 * u, 0.0, 0.07 * v), g4, g4; kind = :gl)
    A = sq(0.0)
    box = DB._coord_box(first(DB._node_coords(DielectricInterface{CurvedPanel, Float64}([A, F], [2.0, 2.0], [1.0, 1.0]))))
    δ = 2.0^-55 * box; h = 2.0^-52 * box
    ps = [A, sq(δ), sq(h), F]
    return DielectricInterface{CurvedPanel, Float64}(ps, fill(Float64(eps_in), 4), fill(1.0, 4)), δ, h, box
end

# Two parallel GCQ CurvedPanels (GCQ in u, Gauss-Legendre in v), one 0.3 of its side above the other and shifted: the
# curved engine's rows at ordinary distances
function pnb_curved_gcq_pair(; eps_in = 2.0)
    s = 0.25; ru = DB.gcq_tensor_rule(edge_gcq_rule(10.0, 1.0; tol = 1e-3)); rv = DB.gl_tensor_rule(2)
    G1 = CurvedPanel((0.1, -0.2, 0.3), (u, v) -> (u * s, v * s, 0.0), ru, rv; kind = :edge)
    G2 = CurvedPanel((0.1 + 0.37 * s, -0.2 + 0.21 * s, 0.3 + 0.3 * s), (u, v) -> (u * s, v * s, 0.0), ru, rv; kind = :edge)
    return DielectricInterface{CurvedPanel, Float64}([G1, G2], fill(Float64(eps_in), 2), fill(1.0, 2)), s
end

# per panel its targets (the rows of its first column) and its block, from a correction stored with every entry
function pnb_csc_blocks(C, itf)
    cols = panel_column_ranges(itf)
    tsl = [rowvals(C)[nzrange(C, first(c))] for c in cols]
    return tsl, [Matrix(C[t, c]) for (t, c) in zip(tsl, cols)]
end

@testset "matched_fmm_pairing: SCTLNearCorrection and the curved GCQNearQuad with FMM3DFarField against BigFloat" begin
    # ε_in = -1: τ = 0, so A σ is (far + C) σ itself (as in the box test above)
    itf, δ, h, box = pnb_curved_stack(eps_in = -1.0)
    X, Nrm = DB._node_coords(itf); n = size(X, 2); cols = panel_column_ranges(itf); w = DB.all_weights(itf)
    rcut = 2.0^-54 * box
    @test all(iszero, DB._tensor_tau(itf)) && DB._coord_box(X) == box && δ < rcut < h < 2.0^-48 * box
    @test all(j -> X[:, cols[2][j]] == X[:, cols[1][j]] .+ [0, 0, δ] && X[:, cols[3][j]] == X[:, cols[1][j]] .+ [0, 0, h],
              eachindex(cols[1]))
    term = minimum(j -> w[j] / (4π * δ^2), cols[1])            # A's node terms at B's nodes, the least of them
    σ = 1 .+ 0.5 .* sin.(1:n)
    # the exact rows: SCTL's blocks with no node rule (rcut = Inf), the same for both quadratures (tol 1e-12)
    tsl, Bx = DB._sctl_gl_blocks(itf, eachindex(itf.panels), :dt, X, Nrm, DB._node_owners(itf); tol = 1e-12,
                                 policy = DB._NodeRulePolicy(Inf))
    @test issubset(cols[2], tsl[1]) && issubset(cols[3], tsl[1])                # B's and D's nodes: rows on A
    yr, S, K = pnb_ref_action(itf, tsl, Bx, σ, rcut^2)
    for (what, q) in (("SCTLNearCorrection", SCTLNearCorrection(tol = 1e-12)),
                      ("GCQNearQuad, the curved branch", GCQNearQuad(quad_tol = 1e-12)))
        Aop = dielectric_operator(itf; far = FMM3DFarField(1e-15), near = q)
        @test Aop.far isa DB.FMM3DDTFar && Aop.far.rcut == rcut && issubset(cols[1], Aop.far.close)   # matched
        err = abs.(Aop * σ .- yr); r = err ./ (S .+ K)
        @info "assembled action vs BigFloat, curved GL stack: $what" err_rel_S_plus_K = maximum(r) err_at_B = maximum(err[cols[2]]) term
        @test maximum(r) < 64eps()
        @test maximum(err[cols[2]]) < 1e-6 * term
    end
end

@testset "the curved branch of GCQNearQuad: the curved engine's subtraction under the policy, matched FMM3D" begin
    itf, s = pnb_curved_gcq_pair(eps_in = -1.0)
    X, Nrm = DB._node_coords(itf); n = size(X, 2); cols = panel_column_ranges(itf)
    q = GCQNearQuad(quad_tol = 1e-12)
    # an explicit policy reaches the curved engine's subtraction: under rcut = 0.6 s (G2 0.3 s above G1) the entries of
    # the pairs closer than it are the default's (rcut = 0, SCTL's far field) plus their node term, one rounding (zero
    # for a panel's own coplanar nodes, not for G2's over G1), the others bit for bit
    C0 = near_corrections(q, itf)
    @test C0 == near_corrections(q, itf; policy = DB._NodeRulePolicy(0.0))
    rc = 0.6 * s
    C1 = near_corrections(q, itf; policy = DB._NodeRulePolicy(rc))
    t0, B0 = pnb_csc_blocks(C0, itf)
    t1, B1 = pnb_csc_blocks(C1, itf)
    @test t0 == t1 && C1 != C0
    nsk, ok = pnb_cutoff_diff(itf, eachindex(itf.panels), t0, B0, B1, X, Nrm, rc)
    @test nsk > 0 && ok
    # through dielectric_operator with FMM3D: the matched far operator, far + C against the BigFloat sum with the exact
    # rows (rcut = Inf)
    Aop = dielectric_operator(itf; far = FMM3DFarField(1e-15), near = q)
    @test Aop.far isa DB.FMM3DDTFar && Aop.far.rcut == DB._fmm3d_rcut(X)
    tsl, Bx = pnb_csc_blocks(near_corrections(q, itf; policy = DB._NodeRulePolicy(Inf)), itf)
    σ = 1 .+ 0.5 .* sin.(1:n)
    yr, S, K = pnb_ref_action(itf, tsl, Bx, σ, Aop.far.rcut^2)
    r = abs.(Aop * σ .- yr) ./ (S .+ K)
    @info "assembled action vs BigFloat, two curved GCQ panels" err_rel_S_plus_K = maximum(r) skipped_below_rc = nsk
    @test maximum(r) < 64eps()
end

# A self-defined far field with the two hooks of the FarField contract only (far_field_operator, apply_far!): the node
# rule summed directly over the pairs at nonzero separation (distinct nodes at one position skipped too)
struct PnbDirectFar <: DB.FarField end
struct PnbDirectOp
    X::Matrix{Float64}
    Nrm::Matrix{Float64}
    w::Vector{Float64}
end
DB.far_field_operator(::PnbDirectFar, itf) = (c = DB._node_coords(itf); PnbDirectOp(c[1], c[2], DB.all_weights(itf)))
function DB.apply_far!(Y::AbstractMatrix, F::PnbDirectOp, Xd::AbstractMatrix)
    fill!(Y, 0.0)
    for k in axes(Xd, 2), i in axes(F.X, 2), j in axes(F.X, 2)
        d = F.X[:, i] .- F.X[:, j]
        sum(abs2, d) == 0 && continue
        Y[i, k] += F.w[j] * dot(F.Nrm[:, i], d) / (4π * norm(d)^3) * Xd[j, k]
    end
    return Y
end

@testset "a self-defined FarField (the two hooks only): the operator builds, far + C against BigFloat" begin
    # its pair decision is the documented default, the pairs at zero separation (rcut = 0), which the blocks leave out
    # too; the stack, and the stack with an alias of A (A2: its exact duplicate, one plane: each node of A2 at the
    # position of A's, a distinct node at zero separation, left out by the far sum, the blocks and the exact sum alike)
    for alias in (false, true)
        itf, _, _, _ = pnb_gcq_stack(eps_in = -1.0)
        if alias
            ps = itf.panels
            itf = DielectricInterface([ps[1]; ps], fill(-1.0, length(ps) + 1), fill(1.0, length(ps) + 1))
            X = first(DB._node_coords(itf)); cols = panel_column_ranges(itf)
            @test X[:, cols[1]] == X[:, cols[2]]
        end
        F = DB.far_field_operator(PnbDirectFar(), itf)
        @test DB.node_rule_policy(F).rcut == 0
        q = GCQNearQuad(reuse = false)
        Aop = dielectric_operator(itf; far = PnbDirectFar(), near = q)
        n = size(Aop, 1); σ = 1 .+ 0.5 .* sin.(1:n)
        tsl, Bx, _ = pnb_rows(itf, :dt, q)
        yr, S, K = pnb_ref_action(itf, tsl, Bx, σ, 0.0)
        y = Aop * σ
        r = abs.(y .- yr) ./ (S .+ K)
        @info "assembled action vs BigFloat, a self-defined direct far field" alias err_rel_S_plus_K = maximum(r)
        @test all(isfinite, y) && maximum(r) < 64eps()
    end
end

# ---- the planar builds on the builder (absorbs planar_near_assembly.jl and the planar blocks test) ----

# the blocks from the rows of _near_pair_rows: each pair's row in its list's place, 0 in the zero rows, minus the node
# rule by the scalar loop
function pnb_blocks_from_rows(ps, rl, inpl, Rs, X, Nrm, kernel)
    return map(eachindex(ps)) do k
        P = ps[k]
        E = zeros(length(rl[k]), DB.num_points(P))
        for (t, r) in enumerate(findall(.!inpl[k]))
            E[r, :] .= vec(permutedims(Rs[k][:, t, :]))
        end
        pnb_scalar_rule!(E, P.points, P.weights, rl[k], X, Nrm, kernel, 0.0)
        E
    end
end

@testset "planar blocks: fe502b1's lists, the rows of _near_pair_rows bit for bit, the node rule subtracted" begin
    itf = pnb_octahedron(; n_quad = 4)
    ps = itf.panels; X, Nrm = DB._node_coords(itf); owners = DB._node_owners(itf)
    gs = map(DB._pn_geom, ps); diams = [g.diam for g in gs]
    # the defaults, and a non-default η_leaf and max_depth, which must reach the traversal: the blocks differ from the
    # defaults' (as rows, not only bits) and equal the rows _near_pair_rows computes with them
    for kernel in (:sl, :dt), reuse in (true, false), (η_leaf, max_depth) in ((1.0, 80), (2.5, 3))
        q = PlanarProductNearQuad(; symmetry = reuse, η_leaf, max_depth)
        tsl, B, st = DB._near_panel_blocks(itf, kernel, X, kernel == :dt ? Nrm : nothing, owners; q,
                                          policy = DB._NodeRulePolicy(0.0))
        rl, inpl = ref_pn_lists(ps, X, Nrm, ref_pn_frame.(ps), diams, 1.5, kernel == :dt ? :dt : :slp)
        @test tsl == rl
        Ts = [DB._panel_targets(ps, gs, k, rl[k][.!inpl[k]], X, Nrm, owners, kernel) for k in eachindex(ps)]
        Rs, plan = DB._near_pair_rows(ps, gs, Ts, kernel; reuse, η_leaf, max_depth)
        @test pnb_blocks_from_rows(ps, rl, inpl, Rs, X, Nrm, kernel) == B
        @test st.computed == plan.computed && st.eligible == plan.eligible && st.analytic_zero == sum(count, inpl)
        @test reuse ? plan.computed < plan.eligible : plan.computed == plan.eligible
        kernel == :dt && @test any(any, inpl)                                       # in-plane rows (exact zeros) present
        if η_leaf != 1.0
            B1 = DB._near_panel_blocks(itf, kernel, X, kernel == :dt ? Nrm : nothing, owners;
                                       q = PlanarProductNearQuad(symmetry = reuse), policy = DB._NodeRulePolicy(0.0))[2]
            @test maximum(k -> maximum(abs, B1[k] .- B[k]; init = 0.0), eachindex(ps)) > 1e-8 * maximum(k -> maximum(abs, B[k]; init = 0.0), eachindex(ps))
        end
    end
end

@testset "PlanarProductNearQuad assembly: deterministic, rows shared between congruent panels" begin
    # the octahedron at nlev 1: GL × GL, GCQ × GL and GCQ × GCQ panels, three congruent quadrilaterals per triangle
    itf = pnb_octahedron()
    for kernel in (:dt, :slp)
        C1 = DB._pn_corrections(PlanarProductNearQuad(), itf, kernel)
        @test DB._pn_corrections(PlanarProductNearQuad(), itf, kernel) == C1
        # each distinct row computed once and shared: as every row computed for its own panel
        C0 = DB._pn_corrections(PlanarProductNearQuad(symmetry = false), itf, kernel)
        @test norm(C1 - C0, Inf) < 1e-12 * norm(C0, Inf)
        @test sparse(BlockCorrection(C1, itf)) == dropzeros(C1)
        # assembled as blocks directly (dielectric_operator's and planar_slp_nodes' path): the same correction
        Bk = DB._pn_corrections(PlanarProductNearQuad(), itf, kernel; blocks = true)
        @test Bk isa BlockCorrection
        @test sparse(Bk) == dropzeros(C1)
        @test BlockCorrection(Bk, itf) === Bk
        x = randn(size(C1, 2))
        @test norm(Bk * x - C1 * x, Inf) <= 1e-14 * norm(C1 * x, Inf)
        # GCQNearQuad under the planar configuration is the same build
        kernel == :dt && @test near_corrections(pnb_planar(), itf) == C1
    end
    # dielectric_operator with PlanarProductNearQuad: its correction is the blocks of near_corrections
    A = dielectric_operator(itf; far = FMM3DFarField(1e-12; close = 1e-4), near = PlanarProductNearQuad())
    @test A.corrections isa BlockCorrection
    @test sparse(A.corrections) == dropzeros(DB.near_corrections(PlanarProductNearQuad(), itf))
    @test A.far.rcut == 2.0^-54 * DB._coord_box(first(DB._node_coords(itf)))  # the matched FMM3D operator
end

@testset "PlanarProductNearQuad Dᵀ: zero between two points of one flat face" begin
    # Dᵀ vanishes between two points of a flat face, but the far field's node rule does not: the nodes of a tilted face
    # lie ~1e-17 off its plane, so a pair r apart adds ~1e-17 / r³ (study 80). The correction keeps the targets in a
    # panel's plane, with an exact row of 0, and so cancels that term: on one face of the octahedron (the exact Dᵀ is
    # 0 everywhere), node rule + correction is 0 to rounding. Without those rows: 5.7e-13 of the terms' size
    itf = pnb_octahedron(; nlev = 2, n_quad = 6, tol = 1e-8)
    sel = findall(P -> norm(collect(P.normals[1]) .- [1.0, 1.0, 1.0] ./ sqrt(3)) < 1e-12, itf.panels)
    face = DielectricInterface(itf.panels[sel], itf.eps_in[sel], itf.eps_out[sel])
    X, Nrm = Matrix{Float64}.(DB._interface_targets_normals(face))
    w = Vector{Float64}(DB.all_weights(face)); N = length(w)
    σ = 1 .+ 0.5 .* sin.(1:N)
    Y = vec(DB._close_direct!(zeros(N, 1), reshape(σ, N, 1), X, Nrm, w, collect(1:N)))   # the direct far field
    Y .+= DB._pn_corrections(PlanarProductNearQuad(), face, :dt; blocks = true) * σ
    # the size of the terms at each node: Σ_j w_j |σ_j| / (4π r²)
    S = [sum(j -> (r2 = sum(abs2, view(X, :, i) .- view(X, :, j)); r2 == 0 ? 0.0 : w[j] * abs(σ[j]) / (4π * r2)), 1:N)
         for i in 1:N]
    @test maximum(abs.(Y) ./ S) < 1e-15
end

# ---- shared_side_verified, rerun through the builder (deferred from Task 1.3) ----

@testset "shared_side_verified through the builder: rows beside an exact common line against _near_row_ref" begin
    # TensorPanels of a translated box edge along x (shared_side_verified's): a coarse panel P on the face z = z0 and a
    # fine one Pt on y = y0 holding part of P's side, GCQ in u toward the edge; their targets are placed through the
    # side (one exact line, the across-line residual dropped). In the anchor frame (both anchors equal) the targets'
    # offsets across the line are exact products, so _near_row_ref gets the exact targets too. A twin Ps of Pt shifted
    # 1e-13 off the line keeps its offset: its rows are those of the shifted targets.
    off = (0.1, 0.3, 0.7)
    gq = DB.gcq_tensor_rule(edge_gcq_rule(Inf, 1.0; tol = 1e-10)); gl = DB.gl_tensor_rule(6)
    c = (off[1] - 0.5, off[2] + 0.5, off[3] + 0.5)
    P = TensorPanel((0.0, 0.0, 1.0), c, (0.0, 0.0, 0.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), 0.25, 0.7, gq, gl, :edge, 1)
    Pt = TensorPanel((0.0, 1.0, 0.0), c, (0.2, 0.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0), 0.125, 0.3, gq, gl, :edge, 2)
    Ps = TensorPanel((0.0, 1.0, 0.0), c .+ (0.0, 1e-13, 0.0), (0.2, 0.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0), 0.125, 0.3,
                     gq, gl, :edge, 3)
    for Tp in (Pt, Ps)
        itf = DielectricInterface([P, Tp], [2.0, 2.0], [1.0, 1.0])
        X, Nrm = DB._node_coords(itf); cols = panel_column_ranges(itf)
        tsl, Bx, _ = pnb_rows(itf, :dt, GCQNearQuad(gl = :product, reuse = false))
        rows = 0; worst = 0.0
        for i in 1:length(Tp.rv.x)                                      # the nodes of Tp's first GCQ column
            t = cols[2][i]; r = findfirst(==(t), tsl[1])
            r === nothing && continue
            nt = Tuple(Nrm[:, t]); kern(dd) = (nt[1] * dd[1] + nt[2] * dd[2] + nt[3] * dd[3]) / (4π * norm(dd)^3)
            xl = (Tp.anchor .- P.anchor) .+ DB.tensor_lpoint(Tp, Tp.ru.x[1], Tp.rv.x[i])
            ref = _near_row_ref(kern, P, xl); A = _near_row_abs_ref(kern, P, xl)
            Δ = Bx[1][r, :] .- ref
            card = maximum(abs, Δ) / sum(abs, ref)
            @test card <= 1e-13 + 16 * eps() * maximum(A) / sum(abs, ref)
            worst = max(worst, card); rows += 1
        end
        @test rows == length(Tp.rv.x)
        @info "shared side through the builder vs _near_row_ref" twin = Tp === Ps rows worst
    end
end

# ---- determinism ----

@testset "the blocks are the same on any number of threads" begin
    # pnb_hash_builds (near_builder_meshes.jl): the box Dᵀ (SCTL's GL panels, reuse on) and the octahedron's planar Dᵀ
    # and single layer (reuse on), as CSC and as BlockCorrection, hashed here (the suite's threads) and in fresh
    # processes on 1 and 3 threads
    h = pnb_hash_builds()
    helper = joinpath(@__DIR__, "near_builder_meshes.jl")
    procs = map((1, 3)) do nt
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -t $nt -e "include(\"$helper\"); println(\"HASH \", pnb_hash_builds())"`
        err = tempname()                               # (stderr kept: shown when the process fails)
        (open(pipeline(addenv(cmd, "OMP_NUM_THREADS" => "1"); stderr = err)), err)
    end
    outs = map(((pr, _),) -> read(pr, String), procs)
    for (pr, err) in procs
        success(pr) || println(stderr, "determinism subprocess failed; its stderr:\n", read(err, String))
        rm(err; force = true)
    end
    @test all(((pr, _),) -> success(pr), procs)
    hs = [(m = match(r"HASH (\d+)", o); m === nothing ? nothing : parse(UInt32, m.captures[1])) for o in outs]
    @info "builder hashes by thread count" threads = (Threads.nthreads(), 1, 3) hashes = (h, hs...)
    @test hs == [h, h]
end

# ---- the rectangular build (potentials: targets that are not the nodes) ----

@testset "rectangular build: single-layer rows at any targets; Dᵀ needs owners" begin
    # one rectangle [0, A] × [0, B] of the plane z = 0 (a GL × GL TensorPanel, gl = :product) and targets without owners:
    # above it at heights 0.3 … 1e-6, beside it, and one on it at no node (the walk splits around its foot to the depth
    # cap; the single layer is continuous there); the rows times σ = 1 against the closed form rect_sl_big
    A, B = 0.7, 0.45; g = DB.gl_tensor_rule(8)
    P = TensorPanel((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), A, B, g, g, :gl, 1)
    itf = DielectricInterface([P], [2.0], [1.0])
    T = [0.31 0.2 0.05 0.66 0.69 0.8 -0.05 0.33;
         0.17 0.3 0.41 0.02 0.40 0.2 0.22 0.123;
         0.3 1e-2 1e-4 1e-6 1e-3 0.05 1e-3 0.0]
    owners = [DB._Owner[] for _ in axes(T, 2)]
    q = GCQNearQuad(gl = :product, reuse = false)
    tsl, Bx, st = DB._near_panel_blocks(itf, :sl, T, nothing, owners; q, policy = DB._NodeRulePolicy(Inf))
    @test tsl[1] == collect(axes(T, 2)) && st.targets == size(T, 2) && st.analytic_zero == 0
    for (r, t) in enumerate(tsl[1])
        x = T[:, t]
        ref = Float64(rect_sl_big(x[3] == 0 ? [x[1], x[2], 1e-300] : x, A, B, :one))
        @test abs(sum(Bx[1][r, :]) - ref) <= 1e-13 * abs(ref)
    end
    # the node rule under the policy: rcut = 0 (the direct sum's), every pair at r > 0 subtracted
    _, B0, _ = DB._near_panel_blocks(itf, :sl, T, nothing, owners; q, policy = DB._NodeRulePolicy(0.0))
    E = copy(Bx[1]); DB._sub_node_rule!(E, P.points, P.weights, tsl[1], T, nothing, :sl, DB._NodeRulePolicy(0.0))
    @test B0[1] == E
    # Dᵀ at targets that lie on no panel node: an explicit error, not a row (Task 4.x)
    @test_throws ArgumentError DB._near_panel_blocks(itf, :dt, T, zeros(3, size(T, 2)), owners; q,
                                                     policy = DB._NodeRulePolicy(0.0))
end

# ---- curved panels on the builder (Task 5.1: the builder's storage, placement and traversal take _CurvedGeom) ----
include(joinpath(@__DIR__, "..", "shape", "lens_patches.jl"))

@testset "curved_panels_on_builder: a curved mesh's blocks, Dᵀ and single layer at the nodes, are the curved rows'" begin
    gm = CurvedGeometry(lens_patches(1.0, π / 3, π / 3, 4.0, 4.0, 1.0))
    itf = curved_gcq_mesh(gm; nlev = 0, n_quad = 8, tol = 1e-6).interface
    ps = itf.panels; np = length(ps)
    q = GCQNearQuad(gl = :product)                         # admission :tensor: every panel of the lens is curved
    cf = DB._near_config(q); pol = DB._NodeRulePolicy(0.0)
    @test all(P -> DB._builder_geom(P, cf) isa DB._CurvedGeom, ps)
    @test !DB._on_builder(q, itf)                          # (the public route stays the curved engine's until Task 5.2)
    @test_throws ArgumentError DB._builder_geom(ps[1], DB._near_config(GCQNearQuad(admission = :planar)))
    # Dᵀ at the nodes, two edge panels and a GL panel (own nodes' rows on the panel included): the builder's CSC is the
    # curved engine's (its own list and CSC writer, gcq_curved_row's rows on the same traversal), entry for entry
    src = [findall(p -> p.kind == :edge, ps)[1:2]; findfirst(DB.is_gl_panel, ps)]
    Cb = DB._near_csc(q, itf, :dt; policy = pol, sources = src)
    Ce = DB._gcq_curved_corrections(itf, src; η_gcq = q.η_gcq, gcq_far = q.gcq_far, policy = pol)
    @test Cb == Ce && findnz(Cb)[1:2] == findnz(Ce)[1:2]
    @test count(!iszero, Cb) > 0
    # the single layer at the nodes, exact rows (node_rule = false) of an edge panel and a GL panel: gcq_curved_row's
    X, _ = DB._node_coords(itf); owners = DB._node_owners(itf)
    offs = cumsum([0; DB.num_points.(ps)])
    ks = [findfirst(p -> p.kind == :edge, ps), findfirst(DB.is_gl_panel, ps)]
    tsl, blocks, st = DB._near_panel_blocks(itf, :sl, X, nothing, owners; sources = ks, q, policy = pol,
                                            node_rule = false)
    @test st.self_rows == sum(k -> DB.num_points(ps[k]), ks)
    for k in ks
        P = ps[k]; nv = length(P.rv.x)
        @test !isempty(tsl[k])
        rows = map(tsl[k]) do t
            o = searchsortedlast(offs, t - 1); j = t - offs[o]
            o == k || return DB.gcq_curved_row(:sl, P, (ps[o].anchor .- P.anchor) .+ ps[o].lpoints[j])
            DB.gcq_curved_row(:sl, P, P.lpoints[j]; on = (P.ru.x[(j - 1) ÷ nv + 1], P.rv.x[(j - 1) % nv + 1]))
        end
        @test reduce(vcat, permutedims.(rows)) == blocks[k]
    end
end

# ---- certified coplanarity (Codex P3 item 2, rulings R-jj, R-nn): a resolved gap keeps its rows wherever the mesh is
# ---- Two parallel unit squares a resolved gap apart (B 1e-6 above A, shifted along the plane by (0.3, 0.2)) and C
# coplanar with A beside it, the whole placed at T: B's nodes on A get product (SCTL) rows, C's are A's certified zero
# rows. The old plane tests scaled their tolerance by the absolute position: at T = 1e8 (product) and 1e10 (SCTL) they
# took B for coplanar (Codex: the zero row there, and SCTL's dropped correction, left 2.41e9 of node rule). The
# certificate is now the mesh's floor, 2^-48 × the coordinates' magnitude at most (R-rr): 3.6e-7 at 1e8, below the
# gap; at 1e10 (3.6e-5, 16 ulps there, outside the scope's 1e3 diameters) a 1e-6 gap is the coordinates' rounding, in
# the plane by design (R-nn), so the SCTL pair is checked at 1e8
function pnb_gap_pair(T, gap; flat = true, n = 4)
    ru = DB.gl_tensor_rule(n)
    if flat                                     # flat CurvedPanels (the product path's, with assume_flat)
        pan(o) = CurvedPanel(T .+ o, (u, v) -> (u, v, 0.0), ru, ru)
        ps = [pan((0.0, 0.0, 0.0)), pan((0.3, 0.2, gap)), pan((1.0, 0.0, 0.0))]
        return DielectricInterface{CurvedPanel, Float64}(ps, fill(2.0, 3), fill(1.0, 3))
    end
    # GL×GL TensorPanels (SCTL elements)
    tp(o, plane) = TensorPanel((0.0, 0.0, 1.0), T .+ o, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0, 1.0,
                               ru, ru, :gl, plane)
    ps = [tp((0.0, 0.0, 0.0), 1), tp((0.3, 0.2, gap), 2), tp((1.0, 0.0, 0.0), 1)]
    return DielectricInterface{TensorPanel{Float64}, Float64}(ps, fill(2.0, 3), fill(1.0, 3))
end
# the exact Dᵀ row sums (constant density) of B's nodes above A's interior: closed form -n·∇S of the unit square at
# the node as the rows see it, in A's frame: for the product rows (`absolute = false`) from B's anchor and local point
# ((anchor_B - anchor_A) + the local point, less A's origin; the absolute node is rounded to the ulp of T, 1.5e-8 at
# 1e8, which moves the closed form by 1e-12), for SCTL's (`absolute = true`) the absolute node less T
function pnb_gap_sums(itf, T, gap, tsA, BA; absolute::Bool = false)
    cols = panel_column_ranges(itf); X, Nrm = DB._node_coords(itf)
    A, B = itf.panels[1], itf.panels[2]
    out = Tuple{Float64, Float64}[]
    for (j, t) in enumerate(cols[2])
        xl = absolute ? X[:, t] .- collect(T) :
             B isa CurvedPanel ? collect((B.anchor .- A.anchor) .+ B.lpoints[j]) :
             collect((B.anchor .- A.anchor) .+ DB.tensor_local_points(B)[j] .- A.o)
        (0 < xl[1] < 1 && 0 < xl[2] < 1) || continue
        r = findfirst(==(t), tsA)
        r === nothing && return nothing
        ref = -Float64(sum(Nrm[:, t] .* collect(rect_dt_big(Tuple(xl), 1.0, 1.0, :one))))
        push!(out, (sum(BA[r, :]), ref))
    end
    return out
end

@testset "coplanar_certified: a translated pair a resolved gap apart keeps its rows; truly coplanar targets are zero rows" begin
    gap = 1e-6
    # the product path (flat CurvedPanels, the planar admission): exact rows (node_rule = false)
    for T in ((0.0, 0.0, 0.0), (1e8, 0.0, 0.0), (1e3, -2e3, 5e2))
        itf = pnb_gap_pair(T, gap)
        X, Nrm = DB._node_coords(itf); cols = panel_column_ranges(itf)
        tsl, B, st = DB._near_panel_blocks(itf, :dt, X, Nrm, DB._node_owners(itf); q = pnb_planar(reuse = false),
                                           policy = DB._NodeRulePolicy(0.0), node_rule = false)
        # A's list: B's nodes (product rows) and C's (zero rows, coplanar); B's list: no zero row
        zA = [all(iszero, B[1][r, :]) for r in eachindex(tsl[1])]
        @test all(t -> t in tsl[1], cols[2]) && all(r -> !zA[r], findall(in(cols[2]), tsl[1]))
        @test any(in(cols[3]), tsl[1]) && all(r -> zA[r], findall(in(cols[3]), tsl[1]))
        @test st.analytic_zero == count(in(cols[3]), tsl[1]) + count(in(cols[1]), tsl[3]) +
                                  sum(k -> count(in(cols[k]), tsl[k]), 1:3)     # (and each panel's own nodes)
        sums = pnb_gap_sums(itf, T, gap, tsl[1], B[1])
        @test sums !== nothing && length(sums) >= 4
        @test maximum(((s, r),) -> abs(s - r) / abs(r), sums) <= 3e-14        # ~0.4999996, the solid angle: 3e-15
    end
    # SCTL's GL×GL blocks (Dᵀ, exact − node rule under rcut = 0): B's nodes get SCTL rows on A, C's and A's own are left
    # out (an axis-aligned panel: their node-rule terms are exactly zero); at T = 1e8 SCTL's rows carry the
    # coordinates' rounding (1.5e-8 along the plane: 4.1e-13 measured), at T = 0 2.2e-16
    for T in ((0.0, 0.0, 0.0), (1e8, 0.0, 0.0))
        itf = pnb_gap_pair(T, gap; flat = false)
        X, Nrm = DB._node_coords(itf); cols = panel_column_ranges(itf); pol = DB._NodeRulePolicy(0.0)
        tsl, B = DB._sctl_gl_blocks(itf, 1:3, :dt, X, Nrm, DB._node_owners(itf); tol = 1e-12, policy = pol)
        @test all(t -> t in tsl[1], cols[2]) && !any(in(cols[3]), tsl[1]) && !any(in(cols[1]), tsl[1])
        P = itf.panels[1]
        Bx = copy(B[1]); Nr = zeros(size(Bx)); DB._sub_node_rule!(Nr, P.points, P.weights, tsl[1], X, Nrm, :dt, pol)
        Bx .-= Nr                                       # the exact rows: block + node rule
        sums = pnb_gap_sums(itf, T, gap, tsl[1], Bx; absolute = true)
        @test sums !== nothing && length(sums) >= 4
        @test maximum(((s, r),) -> abs(s - r) / abs(r), sums) <= (T[1] == 0 ? 1e-13 : 5e-12)
    end
    # tilted coplanar GL×GL TensorPanels (SCTL): their nodes' Dᵀ rows on each other are zero, but the node-rule terms
    # are not (~1e-17 / r³ from the rounding of the tilted nodes): the rows stay, each -(node rule), so that the far
    # sum's terms of those pairs are cancelled; an own node likewise
    R = Matrix(qr([0.8 0.1 0.3; -0.2 0.9 0.4; 0.1 -0.3 0.7]).Q)
    g4 = DB.gl_tensor_rule(4)
    tt(o) = TensorPanel(Tuple(R[:, 3]), (0.1, -0.2, 0.3), Tuple(R * o), Tuple(R[:, 1]), Tuple(R[:, 2]), 0.25, 0.25,
                        g4, g4, :gl, 1)
    itf = DielectricInterface{TensorPanel{Float64}, Float64}([tt([0.0, 0.0, 0.0]), tt([0.25, 0.0, 0.0])], fill(2.0, 2),
                                                             fill(1.0, 2))
    X, Nrm = DB._node_coords(itf); cols = panel_column_ranges(itf); pol = DB._NodeRulePolicy(0.0)
    tsl, B = DB._sctl_gl_blocks(itf, 1:2, :dt, X, Nrm, DB._node_owners(itf); tol = 1e-12, policy = pol)
    P = itf.panels[1]
    Nr = zeros(length(tsl[1]), DB.num_points(P)); DB._sub_node_rule!(Nr, P.points, P.weights, tsl[1], X, Nrm, :dt, pol)
    @test any(in(cols[2]), tsl[1]) && any(in(cols[1]), tsl[1])
    @test any(!iszero, Nr) && B[1] == Nr
end

# ---- the mesh's floor far from the origin and TensorPanels' in-plane rows (ruling R-rr; Codex P3 item 2) ----
# The coplanarity certificate's floor is 2^-48 × the larger of the nodes' coordinate extent and magnitude: a mesh moved
# away from the origin has coplanar nodes ~eps × |x| off each other's planes, which the extent alone (3.6e-15 × it)
# would take for gaps

# the regular octahedron as a PEC (polyhedron panels: slanted faces), its vertices moved by o
function pnb_octa_pec(o; nlev = 1, n_quad = 8, tol = 1e-8)      # (n_quad an SCTL order: its GL panels are elements)
    V = [1.0 -1.0 0.0 0.0 0.0 0.0; 0.0 0.0 1.0 -1.0 0.0 0.0; 0.0 0.0 0.0 0.0 1.0 -1.0] .+ o
    F0 = reduce(hcat, [(i == 1 ? 1 : -1) * (j == 3 ? 1 : -1) * (k == 5 ? 1 : -1) > 0 ? [i, j, k] : [i, k, j]
                       for i in (1, 2), j in (3, 4), k in (5, 6)])
    patches, quads = polyhedron_patches(V, orient_outward(V, F0)[1]; eps_in = Inf)
    return DB._blas_single(() -> polyhedron_mesh(CurvedGeometry(patches), quads; nlev, n_quad, tol, corner = :gcq)[1])
end
# its PEC capacitance (study 79's pipeline at this size: Q = 1 by the constraint, the Thomson energy)
function pnb_capacitance(itf, near)
    N = DB.num_points(itf); w = DB.all_weights(itf); far = SCTLFarField(tol = 1e-12)
    σ, _ = solve_dielectric_box3d_gcq(dielectric_operator(itf; far, near), zeros(N), itf; rtol = 1e-13, itmax = 300,
                                      constraints = [(1:N, 1.0)])
    u = planar_slp_nodes(itf, σ; far)
    return dot(w, σ)^2 / (4π * dot(w .* σ, u))
end
# the rows of panel k's targets in its own face's plane (their height above it within 1e-9 of the body: the faces are
# O(1) apart), and whether each such row of B is -(node rule) exactly (Nr: zeros minus the node rule over tsl[k])
function pnb_inplane_rows(itf, k, tsl, B, X, Nrm, pol)
    P = itf.panels[k]
    n = P.normals[1]; y1 = P.points[1]
    rows = [r for (r, t) in enumerate(tsl[k])
            if abs(dot(n, X[:, t] .- collect(y1))) < 1e-9 && abs(dot(n, Nrm[:, t])) > 1 - 1e-12]
    Nr = zeros(length(tsl[k]), DB.num_points(P)); DB._sub_node_rule!(Nr, P.points, P.weights, tsl[k], X, Nrm, :dt, pol)
    return rows, all(r -> B[k][r, :] == Nr[r, :], rows)
end

@testset "coplanar_far_from_origin: an octahedron 1e2 and 1e3 diameters out keeps its in-plane zero rows and its C" begin
    dir = [0.6, -0.48, 0.64]                                  # (a unit vector)
    pol = DB._NodeRulePolicy(0.0)
    res = map((0.0, 1e2, 1e3)) do s
        itf = pnb_octa_pec((2s) .* dir)
        X, Nrm = DB._node_coords(itf); owners = DB._node_owners(itf)
        # the product route: the analytic zero rows (in-plane targets with parallel normals), each -(node rule)
        tsl, B, st = DB._near_panel_blocks(itf, :dt, X, Nrm, owners; q = pnb_planar(reuse = false), policy = pol)
        okp = all(k -> pnb_inplane_rows(itf, k, tsl, B, X, Nrm, pol)[2], eachindex(itf.panels))
        # SCTL's GL×GL panels: their in-plane targets get -(node rule), never SCTL's row
        gl = findall(DB.is_gl_panel, itf.panels)
        ts2, B2 = DB._sctl_gl_blocks(itf, gl, :dt, X, Nrm, owners; tol = 1e-12, policy = pol)
        ins = [pnb_inplane_rows(itf, k, ts2, B2, X, Nrm, pol) for k in gl]
        (; s, zero = st.analytic_zero, okp, nsctl = sum(r -> length(r[1]), ins), oks = all(last, ins),
         C = pnb_capacitance(itf, PlanarProductNearQuad()))
    end
    for r in res
        @test r.okp && r.oks
        @test r.zero > 0 && r.nsctl > 0          # (counts may differ by a borderline candidate of the rounded meshes)
    end
    # C (0.72048161257 at this size) within the solved quantities' tolerance b = 1e-12 of the centred mesh's: measured
    # -7.8e-16 at 1e2 and -1.4e-14 at 1e3 diameters, the rounding of the moved mesh (with the SCTL route's GL rows the
    # same; at nlev 2, n_quad 8 bb6e929 and this give the same C bit for bit at all three offsets: t51/fix1)
    C0 = res[1].C
    @test all(r -> abs(r.C / C0 - 1) <= 1e-12, res[2:3])
end

@testset "coplanar_tensor_product: TensorPanels on the product route, a translated pair and turned coplanar panels" begin
    gap = 1e-6; pol = DB._NodeRulePolicy(0.0)
    # GL×GL TensorPanels (plane ids 1, 2, 1) on the product route at T = 0 and 1e8: B's nodes get product rows on A
    # (their sums the closed form at the node in A's frame: 3.0e-15 and 1.7e-15 measured; against the absolute node
    # less T, rounded at 1e8, 1.0e-12), C's and A's own are left out (axis-aligned: their node-rule terms are exactly
    # zero)
    for T in ((0.0, 0.0, 0.0), (1e8, 0.0, 0.0))
        itf = pnb_gap_pair(T, gap; flat = false)
        X, Nrm = DB._node_coords(itf); cols = panel_column_ranges(itf)
        tsl, B, st = DB._near_panel_blocks(itf, :dt, X, Nrm, DB._node_owners(itf); q = GCQNearQuad(gl = :product),
                                           policy = pol, node_rule = false)
        @test all(t -> t in tsl[1], cols[2]) && !any(in(cols[3]), tsl[1]) && !any(in(cols[1]), tsl[1])
        @test st.analytic_zero == 0
        sums = pnb_gap_sums(itf, T, gap, tsl[1], B[1])
        @test sums !== nothing && length(sums) >= 4
        @test maximum(((s, r),) -> abs(s - r) / abs(r), sums) <= 3e-14
    end
    # two turned coplanar GL TensorPanels of one plane id: their nodes' node-rule terms on each other are the rounding
    # of the turned coordinates, not zero: the rows stay, -(node rule) (the next task moves such panels to this route)
    R = Matrix(qr([0.8 0.1 0.3; -0.2 0.9 0.4; 0.1 -0.3 0.7]).Q)
    g4 = DB.gl_tensor_rule(4)
    tt(o) = TensorPanel(Tuple(R[:, 3]), (0.1, -0.2, 0.3), Tuple(R * o), Tuple(R[:, 1]), Tuple(R[:, 2]), 0.25, 0.25,
                        g4, g4, :gl, 1)
    itf = DielectricInterface{TensorPanel{Float64}, Float64}([tt([0.0, 0.0, 0.0]), tt([0.25, 0.0, 0.0])], fill(2.0, 2),
                                                             fill(1.0, 2))
    X, Nrm = DB._node_coords(itf); cols = panel_column_ranges(itf)
    tsl, B, st = DB._near_panel_blocks(itf, :dt, X, Nrm, DB._node_owners(itf); q = GCQNearQuad(gl = :product),
                                       policy = pol)
    P = itf.panels[1]
    Nr = zeros(length(tsl[1]), DB.num_points(P)); DB._sub_node_rule!(Nr, P.points, P.weights, tsl[1], X, Nrm, :dt, pol)
    @test any(in(cols[2]), tsl[1]) && st.analytic_zero == sum(length, tsl) > 0
    @test any(!iszero, Nr) && B[1] == Nr
end
