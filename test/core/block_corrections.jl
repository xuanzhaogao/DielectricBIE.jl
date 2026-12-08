using DielectricBIE
import DielectricBIE as BI
using LinearAlgebra, SparseArrays, Random
using SCTL
using Test

# the rows of C with a nonzero in each panel's columns (sorted)
eachrow_lists(C, cols) = [sort!(unique(rowvals(C[:, c]))) for c in cols]

@testset "BlockCorrection" begin
    rng = MersenneTwister(2)
    cols = [1:4, 5:9, 10:10, 11:16]                  # panels of different sizes
    n = 16; m = 23
    # a correction with rows near some panels only, one panel with no rows
    C = spzeros(m, n)
    for (k, cs) in enumerate(cols)
        k == 3 && continue
        rs = randperm(rng, m)[1:rand(rng, 3:12)]
        C[rs, cs] = randn(rng, length(rs), length(cs))
    end
    for chunk in (2, 256)                            # chunked work units and whole blocks
        B = BI.BlockCorrection(C, cols; chunk)
        @test size(B) == (m, n)
        @test sparse(B) == C
        @test BI.nstored(B) == nnz(C)
        x = randn(rng, n); X = randn(rng, n, 5)
        @test B * x ≈ C * x
        @test B * X ≈ C * X
        Y = randn(rng, m, 5); Y0 = copy(Y)
        mul!(Y, B, X, 2.0, 0.5)
        @test Y ≈ 0.5 * Y0 + 2.0 * (C * X)
        @test B * X[:, 1:2] ≈ C * X[:, 1:2]          # buffer resized for another number of columns
    end
    @test_throws DimensionMismatch BI.BlockCorrection(C, [1:4, 5:9])
    # from an interface: one block per panel
    itf = BI.single_dielectric_box3d(1.0, 1.0, 1.0, 4, 0.5, 4.0, 1.0, Float64)
    Cd = BI.near_corrections(SCTLNearCorrection(tol = 1e-8), itf)
    Bd = BlockCorrection(Cd, itf)
    xd = randn(rng, BI.num_points(itf))
    @test Bd * xd ≈ Cd * xd
    @test all(cs -> cs in panel_column_ranges(itf), Bd.cols)
end

@testset "BlockCorrection: concurrent applications, row-wise products" begin
    # A BlockCorrection keeps its products' buffer across applications (GMRES applies one many times): the applications
    # of one run one at a time (its lock), so four tasks applying it at once get the serial values (Codex P4 2(a): its
    # shared buffer corrupted them), for vectors and blocks of columns
    rng = MersenneTwister(5)
    m, n = 3000, 2000
    cols = [(i - 1) * 50 + 1:i * 50 for i in 1:40]
    C = sprand(rng, m, n, 0.05)
    for rowwise in (false, true)
        B = BI._block_correction(m, n, [Vector{Int}(r) for r in eachrow_lists(C, cols)], cols,
                                 [Matrix(C[r, c]) for (r, c) in zip(eachrow_lists(C, cols), cols)]; rowwise)
        @test B * ones(n) ≈ C * ones(n)
        for S in ([randn(rng, n) for _ in 1:4], [randn(rng, n, 3) for _ in 1:4])
            ref = [B * s for s in S]
            @test [B * s for s in S] == ref
            nbad = 0
            for _ in 1:20
                ts = [Threads.@spawn(B * s) for s in S]
                nbad += count(i -> fetch(ts[i]) != ref[i], 1:4)
            end
            @test nbad == 0
        end
    end
    # row-wise (the potentials'): each row's product over its panel's nodes in node order (_row_dots), alone: the same
    # bits whatever rows a work unit holds (chunk), and those of the row contracted by itself; a BLAS product's rounding
    # of a row depends on the rows beside it
    rs = eachrow_lists(C, cols); bl = [Matrix(C[r, c]) for (r, c) in zip(rs, cols)]
    x = randn(rng, n); X = randn(rng, n, 3)
    y2 = BI._block_correction(m, n, rs, cols, bl; chunk = 2, rowwise = true) * x
    y256 = BI._block_correction(m, n, rs, cols, bl; chunk = 256, rowwise = true) * x
    @test y2 == y256 && y2 ≈ C * x
    ref = zeros(m)
    for k in eachindex(cols), (i, r) in enumerate(rs[k])
        ref[r] += BI._row_dots(bl[k][i:i, :], x[cols[k]])[1]
    end
    @test y2 == ref
    @test BI._block_correction(m, n, rs, cols, bl; chunk = 2, rowwise = true) * X ==
          BI._block_correction(m, n, rs, cols, bl; chunk = 256, rowwise = true) * X
end
