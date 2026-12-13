# Near corrections as dense blocks, one per source panel, stored and applied as SCTL's BoundaryIntegralOp does its
# near interactions (K_near, ComputeNearInterac): the correction builders return sparse matrices; the operators convert
# them with BlockCorrection(C, interface). An application computes every block's product (rows chunked for load
# balance, in parallel) into one contiguous buffer, then each target row sums its contributions from the buffer (in
# parallel, no two threads write one row) -- SCTL's GEMM per near block, then sort-scatter and accumulate by target.

"""
    BlockCorrection(C, interface)

A near correction `C` (sparse, `Nt × N`: targets × interface nodes) stored as dense blocks, one per source panel:
block `k` maps the nodal values of panel `k` (columns `cols[k]`) to the targets near it (`rows[k]`, the rows with a
nonzero in those columns). `mul!(Y, B, X, α, β)`, `B * x` and `B * X` apply it to a vector or an `N × K` block with
Julia threads; `sparse(B)` converts back. Dense blocks hold each (panel, near target) row in full, like the builders
produce them, and need no index per entry. Applications of one BlockCorrection run one at a time (it keeps its
products' buffer): tasks applying it at once wait for each other and get the serial values.
"""
mutable struct BlockCorrection{T}
    m::Int
    n::Int
    rows::Vector{Vector{Int}}
    cols::Vector{UnitRange{Int}}
    blocks::Vector{Matrix{T}}
    # work units, as SCTL's near_blk: rows chk_lo[u]:chk_hi[u] of block chk_blk[u], so that panels with many near
    # targets are split for load balance; their products go to rows off[b] + (chk_lo:chk_hi) of one contiguous buffer
    chk_blk::Vector{Int32}
    chk_lo::Vector{Int32}
    chk_hi::Vector{Int32}
    off::Vector{Int}
    # contributions to target row r: buffer rows src[j] for j in ptr[r]:ptr[r+1]-1 (SCTL's sort-scatter by target)
    ptr::Vector{Int}
    src::Vector{Int}
    # the products of the work units: BLAS's (false), or each row contracted alone (true: _row_dots!, the potentials',
    # whose rows' bits must not depend on the rows beside them in a work unit, as a BLAS product's do)
    rowwise::Bool
    # held by an application from start to end [Codex P4 2(a)]: the buffer below is the BlockCorrection's, kept across
    # applications (GMRES applies one many times), so concurrent applications queue on this lock rather than share it
    # (each is threaded inside already: queueing costs them no parallelism, and the serial path one uncontended lock)
    lock::ReentrantLock
    buf::Matrix{T}              # all block products, reused while the number of columns is unchanged
end

"""
    panel_column_ranges(interface) -> Vector{UnitRange{Int}}

The node indices of each panel of `interface` (columns of a correction matrix).
"""
function panel_column_ranges(interface::DielectricInterface)
    offs = cumsum([0; [num_points(p) for p in interface.panels]])
    return [offs[k]+1:offs[k+1] for k in eachindex(interface.panels)]
end

# (convert, not the SparseMatrixCSC constructor: that copies a SparseMatrixCSC, 50 GB for the Dᵀ correction of a cube
# with N = 254k)
BlockCorrection(C::AbstractSparseMatrix, interface::DielectricInterface; chunk::Integer = 256) =
    BlockCorrection(convert(SparseMatrixCSC, C), panel_column_ranges(interface); chunk)

function BlockCorrection(C::SparseMatrixCSC{T}, cols::Vector{UnitRange{Int}}; chunk::Integer = 256) where T
    m, n = size(C)
    (isempty(cols) ? n == 0 : (first(cols[1]) == 1 && last(cols[end]) == n)) ||
        throw(DimensionMismatch("the panels' columns 1:$(isempty(cols) ? 0 : last(cols[end])) do not match the $n columns"))
    np = length(cols)
    rows = Vector{Vector{Int}}(undef, np)
    blocks = Vector{Matrix{T}}(undef, np)
    rv = rowvals(C); nzv = nonzeros(C)
    # the panels one at a time, the largest first (their sizes differ by orders of magnitude)
    _tforeach(sortperm([C.colptr[last(cs) + 1] - C.colptr[first(cs)] for cs in cols]; rev = true)) do k
        # fast path: every column of the panel has the same rows (as the builders produce), copied column by column
        c1 = first(cols[k], 1)
        r1 = isempty(c1) ? Int[] : rv[nzrange(C, c1[1])]
        if !isempty(c1) && issorted(r1; lt = <=) &&
           all(c -> length(nzrange(C, c)) == length(r1) && view(rv, nzrange(C, c)) == r1, cols[k])
            B = Matrix{T}(undef, length(r1), length(cols[k]))
            for (jc, c) in enumerate(cols[k])
                copyto!(view(B, :, jc), view(nzv, nzrange(C, c)))
            end
            rows[k] = r1; blocks[k] = B
            return
        end
        rs = Int[]
        for c in cols[k], idx in nzrange(C, c)
            push!(rs, rv[idx])
        end
        sort!(unique!(rs))
        B = zeros(T, length(rs), length(cols[k]))
        for (jc, c) in enumerate(cols[k]), idx in nzrange(C, c)
            B[searchsortedfirst(rs, rv[idx]), jc] += nzv[idx]
        end
        rows[k] = rs; blocks[k] = B
    end
    return _block_correction(m, n, rows, cols, blocks; chunk)
end

# A correction that is already blocks (the builders that assemble per-panel blocks directly, as GCQNearQuad
# does for dielectric_operator) is kept as it is.
BlockCorrection(B::BlockCorrection, ::DielectricInterface; chunk::Integer = 256) = B

# A BlockCorrection from its blocks: block k (rows[k] × cols[k]) of every panel, rows[k] strictly increasing; the
# panels without rows dropped, the work units (`chunk` rows of a block) and the scatter by target row set up; `rowwise`
# the work units' products (see the struct)
function _block_correction(m::Int, n::Int, rows::Vector{Vector{Int}}, cols::Vector{UnitRange{Int}},
                           blocks::Vector{Matrix{T}}; chunk::Integer = 256, rowwise::Bool = false) where T
    np = length(cols)
    all(rs -> issorted(rs; lt = <=), rows) || throw(ArgumentError("_block_correction: the rows of a block must increase"))
    keep = findall(k -> !isempty(rows[k]), 1:np)
    kept_rows = rows[keep]
    kept_blocks = blocks[keep]
    bcols = cols[keep]
    off = cumsum([0; length.(kept_rows)])
    chk_blk = Int32[]; chk_lo = Int32[]; chk_hi = Int32[]
    for (b, rs) in enumerate(kept_rows), lo in 1:chunk:length(rs)
        push!(chk_blk, b); push!(chk_lo, lo); push!(chk_hi, min(lo + chunk - 1, length(rs)))
    end
    # the buffer rows of each target row, in CSR order (block by block). The target rows are split among the threads,
    # each range found in every block's rows (sorted) by bisection, so that no two threads write one entry
    nr = clamp(4 * Threads.nthreads(), 1, max(m, 1))
    bnd = [round(Int, m * i / nr) for i in 0:nr]
    cnt = zeros(Int, m + 1)
    _tforeach(nr) do i
        lo, hi = bnd[i] + 1, bnd[i + 1]
        for rs in kept_rows, l in searchsortedfirst(rs, lo):searchsortedlast(rs, hi)
            cnt[rs[l] + 1] += 1
        end
    end
    ptr = cnt
    ptr[1] = 1
    @inbounds for r in 2:length(ptr)
        ptr[r] += ptr[r - 1]
    end
    src = Vector{Int}(undef, ptr[end] - 1)
    fill_at = ptr[1:m]
    _tforeach(nr) do i
        lo, hi = bnd[i] + 1, bnd[i + 1]
        for (b, rs) in enumerate(kept_rows), l in searchsortedfirst(rs, lo):searchsortedlast(rs, hi)
            r = rs[l]
            src[fill_at[r]] = off[b] + l; fill_at[r] += 1
        end
    end
    return BlockCorrection{T}(m, n, kept_rows, bcols, kept_blocks, chk_blk, chk_lo, chk_hi, off, ptr, src, rowwise,
                              ReentrantLock(), Matrix{T}(undef, 0, 0))
end

Base.size(B::BlockCorrection) = (B.m, B.n)
Base.size(B::BlockCorrection, d::Integer) = d == 1 ? B.m : d == 2 ? B.n : 1
Base.eltype(::BlockCorrection{T}) where T = T

"Number of stored entries (the sum of the block sizes)."
nstored(B::BlockCorrection) = sum(length, B.blocks; init = 0)

# the zeros dropped, as a sparse matrix of the blocks always was (the near-correction APIs keep them: _blocks_to_csc)
SparseArrays.sparse(B::BlockCorrection) = _blocks_to_csc(B.m, B.n, B.rows, B.cols, B.blocks; keep_zeros = false)

"""
    _blocks_to_csc(m, n, tsl, cols, blocks; keep_zeros) -> SparseMatrixCSC{T, Int}

The one CSC writer of near corrections [R4-4]: block k (its rows tsl[k], strictly increasing in 1:m, × the columns
cols[k], ranges in 1:n that no two blocks share) of every panel into one m × n matrix; a column no block holds is
empty. `keep_zeros = true` stores every block entry (the near-correction APIs: their structure is the near pairs, as
always); `false` drops the zeros (`sparse(::BlockCorrection)`). The panels go over the threads, each into its own
columns' range of the arrays (their counts first, then the entries): the matrix is the same on any number of threads.
"""
function _blocks_to_csc(m::Integer, n::Integer, tsl::AbstractVector{<:AbstractVector{<:Integer}},
                        cols::AbstractVector{<:UnitRange{<:Integer}}, blocks::AbstractVector{<:AbstractMatrix{T}};
                        keep_zeros::Bool) where T
    np = length(cols)
    length(tsl) == np && length(blocks) == np ||
        throw(DimensionMismatch("_blocks_to_csc: $np column ranges, $(length(tsl)) row lists, $(length(blocks)) blocks"))
    held = falses(n)
    for k in 1:np
        c, ts, B = cols[k], tsl[k], blocks[k]
        size(B) == (length(ts), length(c)) ||
            throw(DimensionMismatch("_blocks_to_csc: block $k is $(size(B)), its rows and columns $((length(ts), length(c)))"))
        isempty(c) && continue
        1 <= first(c) && last(c) <= n || throw(ArgumentError("_blocks_to_csc: block $k's columns $c outside 1:$n"))
        any(view(held, c)) && throw(ArgumentError("_blocks_to_csc: block $k's columns $c overlap another block's"))
        held[c] .= true
        isempty(ts) || (issorted(ts; lt = <=) && 1 <= first(ts) && last(ts) <= m) ||
            throw(ArgumentError("_blocks_to_csc: the rows of block $k must increase strictly within 1:$m"))
    end
    order = sortperm([length(B) for B in blocks]; rev = true)
    cnt = zeros(Int, n)
    _tforeach(order) do k
        B = blocks[k]
        for (jc, j) in enumerate(cols[k])
            cnt[j] = keep_zeros ? size(B, 1) : count(!iszero, view(B, :, jc))
        end
    end
    colptr = Vector{Int}(undef, n + 1); colptr[1] = 1
    for j in 1:n
        colptr[j + 1] = colptr[j] + cnt[j]
    end
    rowval = Vector{Int}(undef, colptr[end] - 1); nzval = Vector{T}(undef, colptr[end] - 1)
    _tforeach(order) do k
        ts = tsl[k]; B = blocks[k]
        for (jc, j) in enumerate(cols[k])
            o = colptr[j]
            if keep_zeros
                copyto!(rowval, o, ts, 1, length(ts))
                copyto!(view(nzval, o:o + length(ts) - 1), view(B, :, jc))
            else
                @inbounds for r in eachindex(ts)
                    v = B[r, jc]
                    iszero(v) && continue
                    rowval[o] = ts[r]; nzval[o] = v; o += 1
                end
            end
        end
    end
    return SparseMatrixCSC(Int(m), Int(n), colptr, rowval, nzval)
end

# Julia's BLAS at one thread while the per-panel products run on Julia's threads (several threads calling a
# multi-threaded BLAS at once oversubscribe the cores)
function _blas_single(f)
    nt = BLAS.get_num_threads()
    nt == 1 && return f()
    BLAS.set_num_threads(1)
    try
        return f()
    finally
        BLAS.set_num_threads(nt)
    end
end

"""
    _row_dots!(v, B, x) -> v

v[r] = Σ_j B[r, j] x[j], each row summed alone in the order of j (column by column over the rows: one multiply and one
add per term): a row's bits are the same whatever rows B holds beside it, which a BLAS product's are not (its kernels
block the rows, and the remainder rows round otherwise). The potentials' contraction of their near rows: a target's
value is its own row's, in any batch, materialized (a row-wise BlockCorrection) or streamed (the one-shot wrappers).
"""
function _row_dots!(v::AbstractVector, B::AbstractMatrix, x::AbstractVector)
    size(B) == (length(v), length(x)) ||
        throw(DimensionMismatch("_row_dots!: B is $(size(B)), v $(length(v)), x $(length(x))"))
    fill!(v, zero(eltype(v)))
    @inbounds for j in axes(B, 2)
        xj = x[j]
        @simd for r in axes(B, 1)
            v[r] += B[r, j] * xj
        end
    end
    return v
end
_row_dots(B::AbstractMatrix, x::AbstractVector) =
    _row_dots!(Vector{promote_type(eltype(B), eltype(x))}(undef, size(B, 1)), B, x)

# The near part at m targets of per-pair values: vals[k][r] of target tsl[k][r] (a row of panel k contracted, a
# streamed build's values), summed per target over the panels in panel order from zero: a row-wise BlockCorrection's
# sum of the same rows, bit for bit (its scatter adds a target's block products in block order)
function _sum_pairs(m::Integer, tsl::AbstractVector{<:AbstractVector{Int}}, vals::AbstractVector{<:AbstractVector})
    u = zeros(m)
    for k in eachindex(tsl), (r, t) in enumerate(tsl[k])
        u[t] += vals[k][r]
    end
    return u
end

function LinearAlgebra.mul!(Y::AbstractMatrix, B::BlockCorrection, X::AbstractMatrix, α::Number, β::Number)
    size(X, 1) == B.n && size(Y, 1) == B.m && size(Y, 2) == size(X, 2) || throw(DimensionMismatch())
    lock(() -> _mul_blocks!(Y, B, X, α, β), B.lock)         # one application at a time (the struct's `lock`)
    return Y
end

function _mul_blocks!(Y::AbstractMatrix, B::BlockCorrection{T}, X::AbstractMatrix, α::Number, β::Number) where T
    K = size(X, 2)
    size(B.buf) == (B.off[end], K) || (B.buf = Matrix{T}(undef, B.off[end], K))
    buf = B.buf
    # 1. each work unit: (its rows of a panel's block) * (the panel's nodal values), into the contiguous buffer.
    # Row-wise (_row_dots!) calls no BLAS, so it leaves the process-wide BLAS thread count alone (_blas_single changes
    # it, and another map's application on another task may be running BLAS meanwhile); the BLAS products at one thread
    # each
    if B.rowwise
        Threads.@threads :dynamic for u in eachindex(B.chk_blk)
            b = B.chk_blk[u]; lo = B.chk_lo[u]; hi = B.chk_hi[u]
            for k in 1:K
                _row_dots!(view(buf, B.off[b]+lo:B.off[b]+hi, k), view(B.blocks[b], lo:hi, :), view(X, B.cols[b], k))
            end
        end
    else
        _blas_single() do
            Threads.@threads :dynamic for u in eachindex(B.chk_blk)
                b = B.chk_blk[u]; lo = B.chk_lo[u]; hi = B.chk_hi[u]
                mul!(view(buf, B.off[b]+lo:B.off[b]+hi, :), view(B.blocks[b], lo:hi, :), view(X, B.cols[b], :))
            end
        end
    end
    # 2. each target row sums its contributions
    Threads.@threads for r in 1:B.m
        @inbounds for k in 1:K
            s = zero(T)
            for j in B.ptr[r]:B.ptr[r+1]-1
                s += buf[B.src[j], k]
            end
            Y[r, k] = iszero(β) ? α * s : β * Y[r, k] + α * s
        end
    end
    return Y
end

LinearAlgebra.mul!(Y::AbstractMatrix, B::BlockCorrection, X::AbstractMatrix) = mul!(Y, B, X, true, false)
LinearAlgebra.mul!(y::AbstractVector, B::BlockCorrection, x::AbstractVector, α::Number, β::Number) =
    (mul!(reshape(y, :, 1), B, reshape(x, :, 1), α, β); y)
LinearAlgebra.mul!(y::AbstractVector, B::BlockCorrection, x::AbstractVector) = mul!(y, B, x, true, false)
Base.:*(B::BlockCorrection{T}, x::AbstractVector) where T = mul!(Vector{T}(undef, B.m), B, x)
Base.:*(B::BlockCorrection{T}, X::AbstractMatrix) where T = mul!(Matrix{T}(undef, B.m, size(X, 2)), B, X)

# The sum of two near corrections with disjoint column sets (the GCQ and the GL×GL source panels' columns): one of
# them as it is when the other has no entries, where a sparse sum would copy and merge every entry of both.
function _add_corrections(A::SparseMatrixCSC, B::SparseMatrixCSC)
    size(A) == size(B) || throw(DimensionMismatch("corrections of sizes $(size(A)) and $(size(B))"))
    T = promote_type(eltype(A), eltype(B))
    nnz(B) == 0 && eltype(A) == T && return A
    nnz(A) == 0 && eltype(B) == T && return B
    return A + B
end
