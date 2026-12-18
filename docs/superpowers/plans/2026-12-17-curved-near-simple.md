# Curved Near and Self Quadrature, Simplified: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> In this project the implementer is Codex (`codex exec`, a fresh thread per task with a self-contained prompt).
> Claude reviews each task before the next one starts.

**Goal:** Replace dev's curved near/self engine (and PR #46's builder) with one small Float64 module: a shared box
tree per source panel, exact 1D density moments, a polar self rule, and a polynomial chart copy for same-panel
distances.

**Architecture:**
- **Box tree:** each source panel walks a lazily built tree of parameter boxes for a batch of targets. A box is
  accepted for a target when |x − c| ≥ η·R. Kernel × Jacobian is interpolated at the box's Q×Q Gauss points, and
  the density basis is integrated exactly by two 1D moment matrices (row = M_uᵀ G M_v).
- **Self rows:** `duffy_rule` on a small rectangle R around the target, plus the same walk over the four rectangles
  around R.
- **Geometry:** same-panel geometry comes from a Chebyshev copy of the chart with a difference recurrence; all other
  targets use the chart.

**Tech Stack:** Julia 1.13 (juliaup; never `module load julia`), DielectricBIE.jl, FastGaussQuadrature
(`gausslegendre`, `gaussjacobi`), NearestNeighbors, and SCTL.jl (tests and the GL default only).

**Spec:** `docs/superpowers/specs/2026-12-17-curved-near-simple-design.md` (read it first; this plan argues from it).

## Global Constraints

- **Precision:** package code is Float64 throughout. No BigFloat, `setprecision`, double-double, intervals,
  certificates, fit retries or fallback tiers in the new curved code. Study-side and test-side references may use
  BigFloat.
- **Dependencies:** no new package dependencies (owner approval needed). `IntervalArithmetic` stays out.
- **Public API:** signatures unchanged: `near_corrections`, `dielectric_operator`, `potential_operator`,
  `GCQNearQuad`, `GCQPotential`. `gcq_curved_row(kind, P, x; n, on, η, maxdepth, ws)` keeps its name and keywords.
- **Kernels:** `:dt` is K = n·(x − y)/(4π|x − y|³), with n the target normal; `:sl` is K = 1/(4π|x − y|).
  Rows are over P's nodes in the order (i_u − 1)·n_v + j_v.
- **Planar:** results stay bitwise equal to `dev` 9a103c6 (digests recorded in Task 1).
- **GL panels:** SCTL stays the public default for curved GL panels. The new engine is opt-in there
  (`curved_gl = :julia`).
- **Gates (spec §7):**
  - G1: α change ≤ 1e-12 relative; weighted density ≤ 1e-11; potentials ≤ 1e-12.
  - G2: rows ≤ 1e-12 for gap ≥ 1e-3 D; self rows ≤ 1e-12.
  - G3: t53 serial ≤ 34.2 s, 96 threads ≤ 2.28 s.
  - G4: new curved source ≤ 2,500 lines.
- **Dᵀ row metric:** Σ|row − ref| / max(Σ|ref|, Σ|ref_SL| / D), with D = `_curved_diam(P, 0, 1, 0, 1)`. Other
  rows: Σ|row − ref| / Σ|ref|.
- **Cluster law:**
  - Any recursive search (`grep -r`, `find`, `rg`) must be scoped to the worktree or the study repo, wrapped in
    `timeout 120`, with max depth 7.
  - Never `sbatch`, `salloc` or an allocating `srun` without owner approval.
  - Slurm queries no more often than every 30 s, scoped to `-u $USER`.
- **Paths:**
  - Package worktree: `/mnt/home/xgao1/project/edge_singularity/DielectricBIE-curved-simple` (branch
    `refactor/curved-near-simple`, no upstream; never push without owner approval).
  - Study repo: `/mnt/home/xgao1/project/edge_singularity/dielectric_edge_singularity`.
  - Env: `$E = /mnt/home/xgao1/project/edge_singularity/dielectric_edge_singularity/envs/curved120`.
- **Run commands:** a test file runs from the worktree root as
  `OMP_NUM_THREADS=8 julia --project=$E -t 8 test/<file>.jl` (each test file has its own `using` lines).
  - Quick suite: `BI_TEST_LEVEL=quick OMP_NUM_THREADS=8 julia --project=$E -t 8 test/runtests.jl`.
  - Default suite: the same without `BI_TEST_LEVEL`.
  - Strict precompile: `julia --project=$E -e 'using Pkg; Pkg.precompile(; strict = true)'`.
  - Never set `TKM3D_FINUFFT_NTHREADS=96`.
- **Large data:** study outputs above 1 MB go to `/mnt/ceph/users/xgao1/dielectric_edge_singularity/results/curved3d/120_curved_simple/`,
  symlinked back and gitignored.

## Review Focus

1. **Elongated or strongly varying parametrizations:** GL aspect up to `GL_MAX_ASPECT = 4`, or a flat annulus
   sector with lmap = ((0.5 + 0.5u)cos(πv/4), (0.5 + 0.5u)sin(πv/4), 0). Rows and self rows must still meet
   1e-12. → Task 4 test (g), Task 5 test (annulus).
2. **On-panel targets on a panel side or a fine-segment boundary** (`on = (u0, 1.0)`, `on = (s_k, v0)`). R is
   clipped, and a `duffy_rule` side passes through c; the row must be as accurate as for an interior target.
   → Task 5 test (boundary).
3. **Meshes translated far from the origin (by 1000):** self rows unchanged to 1e-12, because the copy works in the
   anchor frame. Cross rows finite, no exception. → Task 5 test (translated).
4. **A target within 1e-15·D of a panel's interior passed without `on`:** a finite row, `ws.caps ≥ 1`, no
   exception, and within 1e-8 of the `on` row. → Task 4 test (i), Task 5 test (cap vs on).
5. **Thread count:** rows identical (`==`) whether built with 1 task or many. → Task 6 test (tasks).

---

### Task 1: Study 120 setup and baselines (before any package change)

**Files:**
- Create: `dielectric_edge_singularity/envs/curved120/Project.toml`. Copy `envs/curved119/Project.toml` with
  `[sources] DielectricBIE = {path = ".../DielectricBIE-curved-simple"}`, then `Pkg.resolve(); Pkg.instantiate()`.
- Create: `dielectric_edge_singularity/scripts/curved3d/120_common.jl` holding:
  - `CASES`, the G1 fixtures (spec §7):
    - copied from `119_omission_solves.jl`'s `CASES`: `control` (precompile sphere p4), `sphere8`, `sphere12`,
      `sphere16`, `lens8`, `split12` and `t53`;
    - `lens12`: `lens_case(:lens12, π/3, 4.0, 4.0, 1, 12, 1e-10)` of `119_accuracy.jl:448`;
    - `cubic_sphere8` and `cubic_sphere12`: the `sphere8`/`sphere12` mesh built from patch maps composed with the
      warp t ↦ t + 0.95t(1 − t)(2t − 1) in each patch parameter (rescaled to the patch's parameter interval; the
      warp of PR #46's test "Lifted p8 cubic sphere", `DielectricBIE-curved/test/kernel/curved_surrogate_batch.jl:929`).
      The surface is unchanged, so the exact α is still 2π;
    - `rot_lens12`: `lens12` with every patch map rotated by `b24_rotation` of `119_geom_b24_rotated_mesh.jl`
      (axis (1, 2, 3)/√14, angle 1 rad, in Float64). Its exact α is ẑᵀ R diag(α_xx, α_xx, α_zz) Rᵀ ẑ with the
      lens values below;
  - `A4_REFERENCES`, `A4_TRANSVERSE_REFERENCES` and `A4_LEGACY_SOLVES`, copied from
    `119_batch_builder_solves.jl`;
  - `solve_mesh` and a solve helper;
  - `potential_points(mesh)`: along the normals of 20 fixed nodes (every ⌈N/20⌉-th node), at 1e-3, 1e-2, 0.1, 1
    and 3 × that node's panel diameter, on the outer side.

  Copy the code, don't `include` it, so the file loads under both envs.
- Create: `scripts/curved3d/120_baseline_pr46.jl` (runs under env `curved119`, PR #46 at 44c2757). Per case:
  α_zz, α_xx, weighted densities, node coordinates, the solve residual, and the potentials of both solved densities
  at `potential_points(mesh)` (`potential_operator` with `GCQPotential`). Build everything with PR #46's builder
  exactly as `119_batch_builder_solves.jl` does.
- Create: `scripts/curved3d/120_baseline_dev.jl` (runs under env `curved120`, still dev 9a103c6). It records:
  - G1b: α through the public default (`dielectric_operator` with `GCQNearQuad()`) for `lens8`, `lens12`, `t53`
    and `split12`;
  - planar digests: SHA-256 of `colptr`, `rowval` and `nzval` of `near_corrections(GCQNearQuad(), itf; kernel)` for
    `kernel in (:dt, :sl)` on `single_dielectric_box3d_gcq(1.0, 1.0, 1.0, 10.0, 1.0; nlev = 2, n_quad = 8)`,
    and of a `GCQPotential` potential operator applied to `ones` at 20 fixed off-surface points of the same box.
- Output: `results/curved3d/120_curved_simple/baseline/` (`.jls` on ceph, plus a small `baseline.md` table).

**Interfaces:**
- Produces: `baseline_pr46_<case>.jls` with fields `(alpha_zz, alpha_xx, density_z, density_x, weights, X,
  residual, phi_points, phi_z, phi_x)`; `baseline_dev_public_<case>.jls` with `(alpha_zz, alpha_xx)`;
  `planar_digests.txt`, one `name sha256` per line.

- [ ] **Step 1:** Create the env and run `julia --project=$E -e 'using DielectricBIE, SCTL'`.
  Expected: loads with no error.
- [ ] **Step 2:** Write `120_common.jl` and the two baseline scripts. Run the small cases on the workstation with
  ≤ 16 threads (`control`, `sphere8`, `lens8`, `split12`, `cubic_sphere8`).
  Expected: each prints α and writes its file.
- [ ] **Step 3:** Ask the owner to approve a genoa node for `sphere12`, `sphere16`, `lens12`, `cubic_sphere12`,
  `rot_lens12` and `t53`,
  for example `sbatch -p ccm -C "rocky9&genoa" --exclusive -t 12:00:00`. Run them there after approval.
  Expected: all baseline files present. PR #46's α matches `A4_LEGACY_SOLVES` within 1e-12 where both exist.
- [ ] **Step 4:** Commit in the study repo: `git add scripts/curved3d/120_* results/curved3d/120_curved_simple/baseline/baseline.md envs/curved120/Project.toml && git commit -m "Study 120: baselines before the curved near rewrite"`.

### Task 2: Polynomial chart copy

**Files:**
- Create: `src/kernel/curved_copy.jl`, included in `src/DielectricBIE.jl` after `kernel/duffy.jl`.
- Test: `test/kernel/curved_copy.jl`, added to `test/runtests.jl` in the quick block after `kernel/duffy.jl`.

**Interfaces:**
- Produces:
  - `struct _ChartCopy; A::Array{Float64, 3}; err::Float64; end`: n × n × 3 Chebyshev coefficients of `P.lmap`
    on [0, 1]² (x = 2u − 1, y = 2v − 1); `err` = max |copy − lmap| at check points / D.
  - `const CURVED_COPY_DEGREE = 24` (coefficients per direction; Task 5 may raise it, never lower it below 20).
  - `_chart_copy(P::CurvedPanel; n::Int = CURVED_COPY_DEGREE) -> _ChartCopy`
  - `_copy_point(c::_ChartCopy, u::Float64, v::Float64) -> NTuple{3, Float64}`
  - `_copy_tangents(c::_ChartCopy, u::Float64, v::Float64) -> Tuple{NTuple{3, Float64}, NTuple{3, Float64}}`
    (∂/∂u, ∂/∂v on [0, 1])
  - `_copy_diff(c::_ChartCopy, u0, v0, u, v) -> NTuple{3, Float64}` = copy(u, v) − copy(u0, v0)
  - `_copy_grid_diff!(D::Array{Float64, 3}, c, u0, v0, us::Vector{Float64}, vs::Vector{Float64})`: the same
    on a tensor grid, D of size (3, length(us), length(vs)), done by 1D vectors and two contractions.

- [ ] **Step 1: Write the failing tests** in `test/kernel/curved_copy.jl`. Meshes:
  - lens p8: `curved_gcq_mesh(CurvedGeometry(lens_patches(1.0, π/3, π/3, 4.0, 4.0, 1.0)); nlev = 0, n_quad = 8, tol = 1e-6)`;
  - sphere: `curved_gcq_mesh(CurvedGeometry(lens_patches(1.0, π/2, π/2, 2.0, 8.0, 1.0)); nlev = 3, n_quad = 8, tol = 1e-12)`.

  ```julia
  @testset "copy_matches_chart" begin        # every panel of both meshes
      c = BI._chart_copy(P)
      @test c.err <= 1e-13                   # spec §6.2's warning threshold
      # 50 fixed pseudo-random (u, v) per panel:
      @test maximum(norm(BI._copy_point(c, u, v) .- BI.curved_lpoint(P, u, v))) <= 1e-13 * D
      # tangents against curved_frame's y_u, y_v:
      @test maximum(norm(yu_copy .- yu) / norm(yu)) <= 1e-12
  end
  @testset "copy_diff_relative" begin
      # p0 = (P.ru.x[1], P.rv.x[2]) on the sphere's edge panel nearest u = 0; Δ = 10.0 .^ (-12:3:-3) ∪ 0.3,
      # 4 directions. ref = the same coefficients evaluated in BigFloat at both points, then subtracted.
      @test norm(d .- ref) <= 1e-14 * norm(ref)
      @test abs(dot(n0, d) - dot(n0, ref)) <= 1e-14 * norm(ref)  # n0 from _copy_tangents at p0
  end
  @testset "copy_grid_diff" begin           # _copy_grid_diff! == pointwise _copy_diff within 2eps·|d|
  end
  ```
- [ ] **Step 2:** Run `OMP_NUM_THREADS=8 julia --project=$E -t 8 test/kernel/curved_copy.jl`.
  Expected: FAIL with `UndefVarError: _chart_copy`.
- [ ] **Step 3: Implement** in `src/kernel/curved_copy.jl`.
  - **Fit:** sample `P.lmap` at n × n Chebyshev points of the first kind, then use a direct n × n transform per
    direction (no FFTW, no checks).
  - **err:** the max deviation at the (n + 1) × (n + 1) Gauss–Legendre points of [0, 1]², divided by D.
  - **Difference recurrence** (spec §6.2), per direction:
    D₀ = 0, D₁ = x − y, D_{k+1} = 2x·D_k + 2(x − y)·T_k(y) − D_{k−1}; then
    d = Σ_ij A_ij (D_i^u T_j(v) + T_i(u0) D_j^v). Remember x = 2u − 1, so D carries a factor 2.
- [ ] **Step 4:** Run the test file. Expected: PASS. If `err` or the tangent bound fails on a panel, raise `n`
  (not the bound) and record the value used in the commit message.
- [ ] **Step 5:** Commit: `git add src/kernel/curved_copy.jl src/DielectricBIE.jl test/kernel/curved_copy.jl test/runtests.jl && git commit -m "Add the polynomial chart copy for same-panel geometry"`.

### Task 3: Exact 1D density moments

**Files:**
- Create: `src/kernel/curved_moments.jl` (included after `curved_copy.jl`).
- Test: `test/kernel/curved_moments.jl` (quick block).

**Interfaces:**
- Produces: `_curved_moments(r::TensorRule1D, a::Float64, b::Float64, Q::Int) -> Matrix{Float64}` (Q × length(r.x)).
  M[α, j] = ∫_a^b ℓ_α(u) f_j(u) du, where:
  - ℓ_α are the Lagrange polynomials of the Q Gauss–Legendre points of [a, b] (`_gl01(Q)` mapped);
  - f_j is the rule's basis: what `tensor_rule_interp(r, [u])[1, j]` returns.

- [ ] **Step 1: Write the failing tests.** Use rules `gl_tensor_rule(12)`, the lens p8 edge panel's `P.ru`
  (pw ≠ 0) and `edge_gcq_rule(10.0, 1.0; tol = 1e-8)` → `gcq_tensor_rule`. Brute reference:
  - per fine-segment piece of [a, b], 48-point Gauss–Legendre;
  - on a piece starting at 0 with pw ≠ 0, 48-point Gauss–Jacobi(0, pw), with f_j / u^pw;
  - this is `gcq_brute_rows`' scheme in `test/kernel/gcq_curved_near.jl`.

  Intervals: [0, 1]; [0, s_k] for every k (clusters); a piece inside one segment; a piece straddling two segments;
  [0, s₁/3] inside the weighted edge segment.

  ```julia
  @testset "moments_constant" begin
      @test norm(vec(sum(M; dims = 1)) .- brute_int_f) <= 1e-14 * sum(abs, brute_int_f)
  end
  @testset "moments_polynomial" begin   # g(u) = ((u - a)/(b - a) - 0.3)^(Q - 1)
      @test norm(M' * g.(uα) .- brute_int_gf) <= 1e-13 * sum(abs, brute_int_gf)
  end
  ```
- [ ] **Step 2:** Run the test file. Expected: FAIL (`UndefVarError: _curved_moments`).
- [ ] **Step 3: Implement.** For each piece [s0, s1] of [a, b] within fine segment k:
  - Use m = cld(nz + Q, 2) + 4 points.
  - Use `gaussjacobi(m, 0.0, r.pw)` on [0, s1] when s0 == 0 and r.pw ≠ 0, and `gausslegendre(m)` otherwise.
  - The basis values on segment k are `ℓ(τ)' * r.P[(k-1)nz+1:k*nz, :]` (times t^pw off the Jacobi piece).
  - Accumulate `M += ℓ_box(t_q) * (w_q f(t_q))'`.
- [ ] **Step 4:** Run the test file. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -m "Add exact 1D density moments for curved boxes"` (with the two files and the
  runtests line).

### Task 4: Box tree and off-panel rows

**Files:**
- Create: `src/kernel/curved_tree.jl` (after `curved_moments.jl`).
- Modify: `src/kernel/gcq_curved_near.jl`. The off-panel branch of `gcq_curved_row` (no `on`) calls the new
  engine, with `ws` when it is a `_CurvedNearWS`, else a fresh one. The on-panel branch and `_GCQCurvedWS` stay on
  dev's engine until Task 5. Keep `_gcq_check_vrule`, `_gcq_check_edge_segment`, `_gcq_curved_diam` and
  `_gcq_on_tol` as they are.
- Test: `test/kernel/gcq_curved_near.jl`. Replace the testset "gcq_curved_row: off-panel targets"; keep its
  fixtures (a), (b), (c) and (e), and add (f)–(i).

**Interfaces:**
- Consumes: `_ChartCopy` and `_chart_copy` (Task 2); `_curved_moments` (Task 3).
- Produces:
  - Constants (starting values, tuned here by measurement and recorded in the commit):
    `const CURVED_NEAR_Q = 18`, `const CURVED_NEAR_ETA = 3.0`, `const CURVED_NEAR_MAXDEPTH = 60`,
    `const CURVED_BALL_MARGIN = 0.05`.
  - `mutable struct _CurvedNearWS`, with fields:
    - `P`, `copy::_ChartCopy`, `Q::Int`, `η::Float64`, `maxdepth::Int`, `diam::Float64`;
    - `boxes::Dict{NTuple{4, Float64}, _CurvedBox}`;
    - `moments::Dict{Tuple{Int, Float64, Float64}, Matrix{Float64}}`, keyed by (direction 1 = u or 2 = v, a, b);
    - `caps::Int` and `nboxes::Int`;
    - scratch buffers.
  - `_CurvedNearWS(P::CurvedPanel; Q = CURVED_NEAR_Q, η = CURVED_NEAR_ETA, maxdepth = CURVED_NEAR_MAXDEPTH)`.
    It warns once per process (`@warn ... maxlog = 1`) when `copy.err > 1e-13`.
  - `struct _CurvedBox`, with fields:
    - `rect::NTuple{4, Float64}` (ua, ub, va, vb);
    - `u`, `v`: the Q Gauss nodes per direction;
    - `Y::Array{Float64, 3}` (3, Q, Q): chart `lmap`;
    - `JW::Matrix{Float64}` (Q, Q): J = |y_u × y_v| from `curved_frame`;
    - `center::NTuple{3, Float64}` and `radius::Float64`;
    - `Mu` and `Mv`.
  - `_curved_panel_rows(ws::_CurvedNearWS, kind::Symbol, X::AbstractVector{NTuple{3, Float64}}, N::Union{Nothing, AbstractVector{NTuple{3, Float64}}}, on::AbstractVector{NTuple{2, Float64}}) -> Matrix{Float64}`
    (length(X) × num_points(P)). X is in P's anchor frame; `on[i] = (NaN, NaN)` marks an off-panel target. Task 5
    adds on-panel targets; until then they throw `ArgumentError("on-panel rows: Task 5")`.

- [ ] **Step 1: Write the failing tests.** Keep (a), (b), (c) and (e) from the current file, with bounds 1e-12.
  Delete (d), the throw for an on-panel x without `on`: the new engine returns a finite row and counts a cap
  instead (test (i)). Add:

  ```julia
  # (f) the lens top-cap GL panel (kind :gl), 8 targets 0.05–1 D away (4 neighbour nodes, 4 off-surface) vs gcq_brute_rows
  @test worst_dt <= 1e-12 && worst_sl <= 1e-12
  # (g) an elongated GL CurvedPanel, lmap(u, v) = (4u, v, 0.1(4u)^2 + 0.05v^2), gl_tensor_rule(8) both ways,
  #     targets at 0.05, 0.3 and 1 D along +long, +short and oblique, both sides; brute = gcq_brute_rows
  @test worst_dt <= 1e-12 && worst_sl <= 1e-12
  # (h) batch vs single target: 20 targets of (b) in one _curved_panel_rows call vs one call each
  @test maximum(abs, Rbatch .- Rsingle) <= 1e-15 * maximum(abs, Rsingle)
  # (i) depth cap: x = lmap(0.4, 0.6) + 1e-15 D n (lens edge panel), no `on`
  r = BI.gcq_curved_row(:sl, P, x; ws); @test all(isfinite, r) && ws.caps >= 1
  ```
- [ ] **Step 2:** Run `OMP_NUM_THREADS=8 julia --project=$E -t 8 test/kernel/gcq_curved_near.jl`.
  Expected: FAIL on the new testset (`UndefVarError: _CurvedNearWS`).
- [ ] **Step 3: Implement** `_curved_panel_rows` (off-panel) as one breadth-first walk per call. The walk is not
  determined by the signature:

  ```
  walk(box, T):                        # T: the targets still active at this box
      A = {t ∈ T : |x_t − box.center| ≥ η·box.radius}
      if depth == maxdepth or box cannot be halved: A = T; caps += |T|
      for t in A:                      # rows[t, :] += vec(permute(Mu' * G_t * Mv))
          G_t[α, β] = K(x_t − Y[:, α, β]) · JW[α, β]
      T′ = T \ A; T′ empty → return
      for child in split(box): walk(child, T′)
  split: physical side lengths Lu = |y_u|(ub − ua), Lv = |y_v|(vb − va) at the box centre;
         halve both if within a factor 2, else the longer.
         u-cut: if [ua, ub] holds a fine-segment break of P.ru strictly inside, cut at the break nearest the midpoint;
         else the midpoint. v likewise with P.rv.
  ball:  center = lmap(box centre); radius = (1 + CURVED_BALL_MARGIN) · max distance to the Q² nodes, 4 corners and 4 edge midpoints.
  ```

  Box geometry and moments are cached in `ws`, so all targets of the panel share them. Rows of a target never
  depend on which other targets are in the batch (h).
- [ ] **Step 4:** Run the test file. Expected: PASS. Then tune Q and η for speed with every bound still met:
  time 2,000 lens p8 neighbour rows for (Q, η) ∈ {16, 18, 20} × {2.5, 3, 4} and record the table in the commit
  message.
- [ ] **Step 5:** Commit: `git commit -m "Add the shared box tree and off-panel curved rows"`.

### Task 5: Self rows (targets on the panel)

**Files:**
- Create: `src/kernel/curved_self.jl` (after `curved_tree.jl`).
- Modify: `src/kernel/gcq_curved_near.jl`. Route the on-panel branch to it, keeping the existing checks: `on` in
  [0, 1]², `_gcq_check_vrule`, `_gcq_check_edge_segment`, and x within `_gcq_on_tol` of `curved_lpoint(P, on...)`.
  Replace dev's `_GCQCurvedWS` with `const _GCQCurvedWS = _CurvedNearWS`, so `backends.jl`'s
  `_GCQCurvedWS(P)` builds the new workspace.
- Test: `test/kernel/gcq_curved_near.jl`. Replace the testset "gcq_curved_row: targets on the panel"; keep (a),
  (c), (d) and (e) with bounds 1e-12, and add the tests below. Delete the testsets on dev internals:
  "curved_hess_fresh_session", "gcq_curved_row: allocation", "curved_walk_tiles" and
  "curved_rows_batch_independent".

**Interfaces:**
- Consumes: `_copy_diff`, `_copy_grid_diff!` and `_copy_tangents` (Task 2); `_CurvedNearWS` and the walk
  (Task 4); `duffy_rule(c, rect, G; nρ, nside) -> (du, dv, w)` (existing, `src/kernel/duffy.jl`).
- Produces:
  - `const CURVED_SELF_FRAC = 0.25`, `const CURVED_SELF_NRHO = 16`, `const CURVED_SELF_NSIDE = 16` (starting
    values; tuned here). The radial order used is `max(CURVED_SELF_NRHO, m + 4)`, with m the larger number of
    basis nodes per direction on R (spec §6.5 asks for ≥ p; dev's radial Duffy fix, PR #33, uses m + 4).
  - `_curved_self_rects(ws::_CurvedNearWS, u0::Float64, v0::Float64) -> Vector{NTuple{4, Float64}}`: the self
    region, one rectangle, or two when u0 lies on a fine-segment break (|u0 − s_k| ≤ 4eps): then one on each
    side, each with the target on its side. Each rectangle is centred at (u0, v0) where clipping allows, with
    parameter half-widths s/|y_u| and s/|y_v| at (u0, v0), clipped to its fine u-segment and to [0, 1] in v.
    s = CURVED_SELF_FRAC × min(physical width of the u-segment, physical length of the panel in v). Without the
    second rectangle, the walk boxes next to a target on a break could never be admitted and would refine to the
    depth cap.
  - `_curved_panel_rows` now accepts `on[i] = (u0, v0)`. For an on-panel `:dt` target, the copy's normal at
    (u0, v0) replaces `N[i]` (spec §6.2).

- [ ] **Step 1: Write the failing tests.** Keep:
  - (a): the split-sphere identity K_dt = ±K_sl/2. Add on-points at the right end of the 1st fine u-segment with
    v = 0.37, and at the right end of the 5th with v = 0;
  - (c): affine-panel self rows;
  - (d): lens edge own nodes vs `gcq_ref_row`;
  - (e): throws in the weighted edge segment.

  Change their bounds to 1e-12, except where the reference itself is limited (`e_flat3t`, keep 2e-11). Add:

  ```julia
  # (boundary) lens edge panel: on = (P.ru.x[5], 1.0), (P.ru.segs[3][2], 0.4) (a fine-segment break), (0.7, 0.0);
  #     SL and Dᵀ vs gcq_ref_row
  @test worst <= 1e-12
  @test ws.caps == 0                                          # no depth-cap hits for on-panel targets
  # (annulus) flat sector panel lmap = ((0.5 + 0.5u)cos(πv/4), (0.5 + 0.5u)sin(πv/4), 0), gl_tensor_rule(8) both ways:
  #     SL self rows of 4 nodes (corner, edge, middle) vs an hcubature reference on R plus 48-point Gauss elsewhere
  @test worst_sl <= 1e-12
  @test maximum(Σ|Dᵀ row|) <= 1e-13 * Σ|SL row| / D          # zero up to rounding (Dᵀ floor)
  # (GL own nodes) the lens top-cap GL panel: corner node and middle node, SL and Dᵀ vs gcq_ref_row
  @test worst <= 1e-12
  # (translated) the lens p8 mesh with every patch map shifted by (1000, 0, 0):
  #     own-node Dᵀ rows of (d)'s nodes equal the untranslated rows within 1e-12 relative
  # (cap vs on) Task 4 (i)'s row vs gcq_curved_row(:sl, P, lmap(0.4, 0.6); on = (0.4, 0.6))
  @test Σ|r_cap - r_on| <= 1e-8 * Σ|r_on|
  ```
- [ ] **Step 2:** Run the test file. Expected: FAIL (`ArgumentError: on-panel rows: Task 5`).
- [ ] **Step 3: Implement.** For an on-panel target at (u0, v0) with x = copy(u0, v0):
  - **Self region:** for each rectangle R of `_curved_self_rects`, `duffy_rule(c, R, G)`, with G from
    `_copy_tangents` at c. At each rule point, d = `_copy_diff`, J from `_copy_tangents`, n_x from the copy at c,
    and basis values from `tensor_rule_interp` (the segment's polynomial on R).
  - **Complement:** [0, 1]² minus the self region, cut into at most 4 rectangles (left and right full height;
    bottom and top between them), are walk roots. Their boxes use copy geometry, d from `_copy_grid_diff!` and J
    from the copy, and are not cached across targets.
  - No other separation formula anywhere in the self row (spec §6.5).
- [ ] **Step 4:** Run the test file. Expected: PASS. Tune `CURVED_SELF_FRAC`, `NRHO`, `NSIDE` and
  `CURVED_COPY_DEGREE` for time per self row with every bound still met, and record the table in the commit.
- [ ] **Step 5:** Commit: `git commit -m "Add curved self rows: polar rule on R with the chart copy, walk on the rest"`.

### Task 6: Public routes and the GL opt-in

**Files:**
- Modify: `src/solver/backends.jl`:
  - `GCQNearQuad` and `GCQPotential` get a trailing field `curved_gl::Symbol` and keyword
    `curved_gl::Symbol = :sctl` (`:sctl` or `:julia`, else `ArgumentError`). The positional constructors default it
    to `:sctl`.
  - `_gcq_curved_near_corrections` and the curved branch of the `GCQPotential` operator put GL panels into the
    `gcq` set when `curved_gl === :julia`.
  - `_gcq_curved_rows` is replaced by `_curved_rows_threaded`.
  - With `verbose = true`, the curved build logs one line per kernel: rows, boxes visited, depth-cap hits and
    seconds (spec §6.6).
- Test: `test/kernel/gcq_curved_near.jl` (testset "tasks") and `test/ext/sctl_curved.jl` (testset
  "curved_gl opt-in"); the rest of `test/ext/sctl_curved.jl` must pass unchanged.

**Interfaces:**
- Consumes: `_CurvedNearWS` and `_curved_panel_rows` (Tasks 4–5).
- Produces: `_curved_rows_threaded(P::CurvedPanel, kind::Symbol, X, N, on; ntasks::Int = Threads.nthreads()) -> Matrix{Float64}`.
  Targets are cut into fixed chunks of `CURVED_NEAR_CHUNK = 64`, independent of `ntasks`. Each task builds one
  `_CurvedNearWS(P)` and takes chunks dynamically.

- [ ] **Step 1: Write the failing tests:**

  ```julia
  # test/kernel/gcq_curved_near.jl
  @testset "tasks" begin       # lens p8: an edge panel and a GL panel, all their near targets, own nodes included
      @test BI._curved_rows_threaded(P, :dt, X, N, on; ntasks = 1) == BI._curved_rows_threaded(P, :dt, X, N, on; ntasks = 8)
  end
  # test/ext/sctl_curved.jl
  @testset "curved_gl opt-in" begin
      @test_throws ArgumentError GCQNearQuad(curved_gl = :foo)
      # the sphere point-charge solve of the testset "curved solves" (sphere_series reference), with
      # near = GCQNearQuad(curved_gl = :julia): SCTL's order-8 elements limit the default route to 4.5e-5
      @test maximum(abs, u_ind(m.interface, σ, T) .- uref) / maximum(abs, uref) < 1e-6
  end
  ```
- [ ] **Step 2:** Run both files. Expected: FAIL (`UndefVarError: _curved_rows_threaded`, or the keyword is
  missing).
- [ ] **Step 3: Implement** the field, keyword, routing, stats line and `_curved_rows_threaded`. Node-rule
  subtraction, selection (`_gcq_curved_radius`, `_gcq_curved_nearest`, `_gcq_curved_sl_targets`) and assembly
  stay as on dev.
- [ ] **Step 4:** Run `test/kernel/gcq_curved_near.jl` and `test/ext/sctl_curved.jl`. Expected: both PASS. A
  bound in `sctl_curved.jl` that fails may be changed only with the measured value and its cause in the commit
  message. Otherwise fix the engine.
- [ ] **Step 5:** Commit: `git commit -m "Route curved panels to the new engine; add the curved_gl opt-in"`.

### Task 7: Delete dev's curved traversal engine

**Files:**
- Modify:
  - `src/kernel/near_walk.jl`, `src/kernel/near_leaf.jl`, `src/kernel/near_self.jl` and
    `src/kernel/near_geometry.jl`: remove `_CurvedGeom` and every method on it. Planar methods stay byte for byte
    where possible.
  - `src/solver/near_blocks.jl`: `_builder_geom(P::CurvedPanel, c)` under `:tensor` throws
    `ArgumentError("curved panels under admission = :tensor use the curved engine (gcq_curved_row)")`; delete
    the other `_CurvedGeom` branches.
  - `src/kernel/curved_geometry_ops.jl`: keep only `_cross3`, `_dot3`, `_norm3`, `_tangents`, `_curved_closest`,
    `_curved_diam`, `GCQ_CURVED_ON` and what they call. Delete `_curved_target`, `_curved_step`,
    `_curved_step_nd`, `_curved_nd_hess`, `_curved_nd2`, `_curved_check_normal`, `_DIFF_GL`, `GCQ_CURVED_ETA`,
    `GCQ_CURVED_PLAIN` and `GCQ_CURVED_HESS`.
  - `src/kernel/gcq_curved_near.jl`: docstring of `gcq_curved_row` updated to the new method and the Float64
    contract (spec §2).
  - `src/core/curved_panels.jl`: the `CurvedPanel` docstring drops its BigFloat and grazing-row claims and
    states the Float64 contract of spec §2.
  - `src/precompile.jl:78-79`: keep the `gcq_curved_row` calls; they must still run.
- Test:
  - `test/kernel/product_near_geometry.jl:193`: replace with an `@test_throws ArgumentError` on `_builder_geom`.
  - `test/solver/product_near_build.jl` (the curved-builder testset from line 628): replace with the same
    assertion.
  - `test/kernel/curved_geometry_ops.jl`: drop tests of the deleted functions.

- [ ] **Step 1:** Delete, then run `julia --project=$E -e 'using Pkg; Pkg.precompile(; strict = true)'`.
  Expected: success, no method-overwrite warnings.
- [ ] **Step 2:** Rerun `120_baseline_dev.jl`'s planar digest part. Expected: `planar_digests.txt` identical to
  Task 1's.
- [ ] **Step 3:** Run the quick suite, then the default suite. Expected: all pass. The only broken tests are the 2
  already broken on dev.
- [ ] **Step 4:** G4 check:
  - `grep -nE "BigFloat|setprecision|_DD|Interval|twosum|two_sum" src/kernel/curved_copy.jl src/kernel/curved_moments.jl src/kernel/curved_tree.jl src/kernel/curved_self.jl src/kernel/gcq_curved_near.jl`
    → no output;
  - `wc -l` of those five files → total ≤ 2,500;
  - `git diff --stat origin/dev -- src` recorded for the report.
- [ ] **Step 5:** Commit: `git commit -m "Remove the curved traversal engine; curved panels use the new module"`.

### Task 8: Study 120 gates and report

**Files:**
- Create in the study repo:
  - `scripts/curved3d/120_solves.jl` (G1, G1b);
  - `scripts/curved3d/120_rows.jl` (G2);
  - `scripts/curved3d/120_timing.jl` (G3: the t53 mixed build with `curved_gl = :julia` at 1 and 96 threads, plus
    the same-pairs SCTL ratio, following `119_build_cost.jl`);
  - `results/curved3d/120_curved_simple/README.md`.

**Interfaces:**
- Consumes: Task 1 baselines; the package at the Task 7 commit.

- [ ] **Step 1: G1/G1b.** All `CASES` with `curved_gl = :julia` against `baseline_pr46_*`; the public default
  against `baseline_dev_public_*`. Expected:
  - |Δα|/|α| ≤ 1e-12;
  - weighted density ≤ 1e-11 where node coordinates agree to ≤ 1e-14, and within the solve residual;
  - error against the independent α ≤ PR #46's + 1e-12·|α|;
  - potentials at `phi_points` within 1e-12 relative of `phi_z` and `phi_x`;
  - legacy α change reported.
- [ ] **Step 2: G2.** Row audits:
  - t53 GCQ panels (all rows), lens p12, sphere p12, `control`, `cubic_sphere8`, `rot_lens12` and the lens p8
    translated by 1000;
  - references: same-Float64-input brute force for cross rows, and `119_accuracy_reference.jl`-style BigFloat
    geometry for self rows and for the input-rounding report.

  Expected:
  - cross rows ≤ 1e-12 for gap ≥ 1e-3 D;
  - self rows ≤ 1e-12 (Dᵀ metric above);
  - gap < 1e-3 D: an error-vs-gap table, with rows above 1e-14·D/gap listed.
- [ ] **Step 3: G3.** Ask the owner to approve a genoa node, then time the t53 build compile-free: 3 warm builds
  at 96 threads and 1 at 1 thread per kernel. Expected: serial ≤ 34.2 s, 96 threads ≤ 2.28 s. Report against
  PR #46 (25.1 / 22.8 s and 1.09 / 1.08 s) and against dev's `gcq_curved_row` on the GCQ panels (Task 1 or 119
  baseline).
- [ ] **Step 4:** Write `README.md` (tables for G1–G4, recovery and cap counts, the copy `err` distribution) and
  commit it in the study repo. Then send the owner the push + PR proposal (`refactor/curved-near-simple` → `dev`,
  replacing PR #46). Push nothing without approval.
