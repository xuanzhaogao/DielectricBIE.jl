using DielectricBIE
import DielectricBIE as DB
using LinearAlgebra, Test

isdefined(@__MODULE__, :pnb_rows) || include("near_builder_meshes.jl")
isdefined(@__MODULE__, :rect_dt_big) || include("../kernel/near_reference.jl")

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
    box = pnb_coord_box(first(DB._node_coords(DielectricInterface(base, fill(2.0, 6), fill(1.0, 6)))))
    δ = 2.0^-55 * box
    ps = vcat(base[1:2], [sq(δ, 2)], base[3:end])
    return DielectricInterface(ps, fill(2.0, length(ps)), fill(1.0, length(ps))), δ, box
end

# the largest coordinate extent of the points (columns of X)
pnb_coord_box(X) = maximum(d -> maximum(X[d, :]) - minimum(X[d, :]), 1:3)

# A direct far sum that skips the pairs closer than rcut too, as an evaluator of the caller's would declare by its own
# node_rule_policy (the FarField contract): the node rule of every pair with r² ≥ rcut² and r² > 0 (_close_direct!)
struct PnbCutOp
    X::Matrix{Float64}
    Nrm::Matrix{Float64}
    w::Vector{Float64}
    rcut::Float64
end
pnb_cut_op(itf, rcut) = (c = DB._node_coords(itf); PnbCutOp(c[1], c[2], DB.all_weights(itf), rcut))
DB.apply_far!(Y::AbstractMatrix, F::PnbCutOp, Xd::AbstractMatrix) =
    DB._close_direct!(fill!(Y, 0.0), Xd, F.X, F.Nrm, F.w, collect(axes(F.X, 2)), F.rcut)
DB.node_rule_policy(F::PnbCutOp) = DB._NodeRulePolicy(F.rcut)

@testset "assembled_action_policy: far + C against the BigFloat sum with the exact rows" begin
    itf, δ, box = pnb_stack()
    X, Nrm = DB._node_coords(itf); n = size(X, 2); w = DB.all_weights(itf)
    @test pnb_coord_box(X) == box && 0.5 in DB.gl_tensor_rule(3).x
    cols = panel_column_ranges(itf)
    mid = cols[1][5]; above = cols[3][5]                                 # A's middle node, at the origin; B's above it
    @test X[:, mid] == [0.0, 0.0, 0.0] && X[:, above] == [0.0, 0.0, δ] && X[:, cols[2][5]] == X[:, mid]
    term = w[mid] / (4π * δ^2)
    @test term > 1e28                                                    # the node term the policy must skip
    rcut = 2.0^-54 * box
    @test δ < rcut && rcut < 1e-15 < 2.0^-48 * box && 1e-13 > 2.0^-48 * box
    σ = 1 .+ 0.5 .* sin.(1:n)
    q = GCQNearQuad(reuse = false)
    # a direct far sum with the cutoff rcut (an evaluator of the caller's declaring it: node_rule_policy), the blocks
    # under its policy: A's middle node is a source with a target below rcut. The error within rounding of the terms
    # both sides carry (S + K): a pair one side skips and the other keeps would leave its whole term (~1/eps of that)
    direct = pnb_cut_op(itf, rcut)
    a1 = pnb_action(itf, direct, q, σ)
    e = maximum(a1.err ./ (a1.S .+ a1.K))
    @test a1.pol.rcut == rcut
    @info "assembled action vs BigFloat, stack" err_rel_S_plus_K = e err_at_B_node = a1.err[above]
    @test e < 64eps()
    # the ~1e29 term is skipped on both sides: it is in neither K nor the error at B's node above A
    @test a1.K[above] < 1e-6 * term && a1.err[above] < 1e-4 * eps() * term
    # With rcut = 0, both copies of the node below B contribute to K. Their cancellation in the action
    # can be exact, so bound its error by rounding of S + K without requiring a nonzero residual.
    F0 = pnb_cut_op(itf, 0.0)
    a0 = pnb_action(itf, F0, q, σ)
    @info "assembled action at B's node above A: rcut = 0 on both sides against the policy" err_rcut0 = a0.err[above] err_policy = a1.err[above] term
    @test a0.K[above] - a1.K[above] ≈ term * (σ[mid] + σ[cols[2][5]]) rtol = 16eps()
    @test maximum(a0.err ./ (a0.S .+ a0.K)) < 64eps()
    # the mismatch one pair decision rules out: the far sum keeps the pair (rcut = 0) while the correction skips it (a
    # cutoff rcut): the whole term is left
    am = pnb_action(itf, F0, q, σ; pol = DB._NodeRulePolicy(rcut))
    @info "assembled action, far sum and correction skipping different pairs" err_at_B_node = am.err[above]
    @test am.err[above] > term / 2
    # B's height δ is below the mesh floor, so both accurate rows are zero. The retained corrections still
    # cancel the node terms when the far policy includes them.
    tsl, Bx, _ = pnb_rows(itf, :dt, q)
    @test all(iszero, @view Bx[1][findfirst(==(above), tsl[1]), :])
    @test all(iszero, @view Bx[3][findfirst(==(mid), tsl[3]), :])
    # Check both signs at the resolved gap between A and Cc against the rectangle's normal derivative.
    below = cols[5][5]
    for (k, t) in ((1, below), (5, mid))
        P = itf.panels[k]
        xl = (P.Lu / 2, P.Lv / 2, X[3, t] - P.anchor[3])
        ref = -Float64(rect_dt_big(xl, P.Lu, P.Lv, :one)[3])
        row_sum = sum(Bx[k][findfirst(==(t), tsl[k]), :])
        @info "resolved stack row sign" row_sum ref
        @test abs(row_sum - ref) < 1e-12
    end
    @test isempty(intersect(tsl[1], cols[2])) && isempty(intersect(tsl[2], cols[1]))
    @test issubset(cols[4], tsl[1]) && issubset(cols[5], tsl[1])        # retained subfloor and resolved faces
end
