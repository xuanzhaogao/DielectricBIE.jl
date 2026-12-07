# The one near builder (src/solver/near_blocks.jl) and what it pairs with: the node-rule policy (one pair decision
# for the far sum and the subtraction, backends.jl), the one CSC writer (_blocks_to_csc), the builder's blocks for
# TensorPanels (box Dᵀ), polyhedron panels (planar Dᵀ and single layer) and SCTL's GL×GL panels, against the
# independent references (near_reference.jl), the BigFloat direct sum, and test-local verbatim copies of the baseline's
# structure where the package tests cannot load nearbase (a script outside the suite compares with nearbase itself:
# results/polyhedra3d/110_near_quad_throughput/t32/). Absorbs planar_near_assembly.jl.
using DielectricBIE
import DielectricBIE as DB
using LinearAlgebra, SparseArrays, Random
using Test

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

    # the subtraction against the scalar loop it replaces, bit for bit, for the three kinds, coincident pairs among the
    # targets, and a policy that skips the close pairs (r < 0.3 here)
    rng = MersenneTwister(11); Xr = randn(rng, 3, 400); Nr = randn(rng, 3, 400); ts = sort(randperm(rng, 400)[1:150])
    pts = [Tuple(Xr[:, t]) for t in ts[1:7]]; append!(pts, [Tuple(randn(rng, 3)) for _ in 1:9]); wts = rand(rng, 16)
    sn = [Tuple(normalize(randn(rng, 3))) for _ in 1:16]
    for kind in (:dt, :sl, :d), rcut in (0.0, 0.3)
        B0 = randn(MersenneTwister(12), 150, 16); B1 = copy(B0)
        nskip = 0
        @inbounds for j in eachindex(pts)
            y = pts[j]; wj = wts[j]
            for (r, i) in enumerate(ts)
                d1, d2, d3 = Xr[1, i] - y[1], Xr[2, i] - y[2], Xr[3, i] - y[3]
                r2 = d1^2 + d2^2 + d3^2
                (r2 == 0 || r2 < rcut^2) && (nskip += 1; continue)
                B0[r, j] -= kind == :dt ? wj * (Nr[1, i] * d1 + Nr[2, i] * d2 + Nr[3, i] * d3) / (4π * r2 * sqrt(r2)) :
                            kind == :sl ? wj / (4π * sqrt(r2)) :
                            wj * (sn[j][1] * -d1 + sn[j][2] * -d2 + sn[j][3] * -d3) / (4π * r2 * sqrt(r2))
            end
        end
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
