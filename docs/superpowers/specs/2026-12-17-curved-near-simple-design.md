# Curved near and self quadrature, simplified: design

Date: 2026-12-17. Branch `refactor/curved-near-simple` (worktree `DielectricBIE-curved-simple`, from `origin/dev`
9a103c6, no upstream set). Study 120.

## 1. Intent

The curved-panel near and self quadrature in PR #46 (`feat/curved-near`, 44c2757) is fast and accurate. However,
its method is a stack of special cases, and the owner finds the code hard to follow. The stack includes:

- a Float64 surrogate fitted to each chart;
- double-double target positions and BigFloat chart lifts;
- interval-arithmetic certificates for choosing cheap rules;
- per-tier a-posteriori checks, each with its own fallback;
- an exact-chart recovery path.

The owner wants the **method itself** simplified, not only the line count, with Inti.jl as the model.
Inti's `adaptive_correction` handles near and singular entries with one adaptive cubature per (target, element)
pair and a polar rule for on-node targets. It runs in Float64, with no closest-point solve and no certificates.

Codex started a line-count pass on 2026-12-17 (−4,100 lines net, unfinished). It kept every precision and
certificate layer. That pass is saved on the local branch `wip/codex-curved-simplify-20261217` (921934c) for
reference only. This design starts over from `dev`.

## 2. Accuracy contract (owner decision, 2026-12-17: option A)

- Package code is **Float64 throughout**. No BigFloat, `setprecision`, double-double or compensated
  positions, interval arithmetic or exact-chart recovery.
- Rows are accurate to about 1e-12 (relative row error, see §7) unless a target nearly grazes a panel. For
  grazing targets, rows may lose digits roughly as (rounding error of the inputs) / gap. This is the Float64
  input limit, and it is accepted.
- The **acceptance criterion is the solved results**. Densities σ, polarizabilities α, capacitances and
  potentials on the standard fixtures must keep the digits they have today (§7, G1).

The evidence that this is safe: on t53, replacing the GCQ factorization moved some GCQ rows by 4.2e-6, while
both polarizabilities agreed within 9e-16 (Codex, 2026-12-17). Study 119 A12 found the same: BLAS-dependent row
changes up to 5e-8 moved solve outputs by ≤ 4.4e-16.

## 3. Goals, non-goals, anti-goals

**Goals**

- One small curved near/self module, built on the method in §5. It serves curved GCQ (edge) panels and
  curved Gauss–Legendre panels with the same code path.
- The module is easy to read: one way to place boxes, one admission rule, one self rule, one row contraction.
- It replaces dev's curved engine (`gcq_curved_row` and the curved branch of the planar traversal) in the
  public routes for curved GCQ panels.
- Speed stays in PR #46's range (§7, G3).
- The `IntervalArithmetic` dependency stays out. `dev` does not have it, and PR #46 added it.

**Non-goals**

- The planar pipeline (`TensorPanel`, flat `CurvedPanel` under `admission = :planar`, `_AffineGeom`).
  Planar results must stay bitwise identical to `dev`.
- The public default for curved **GL** panels. SCTL stays the default there, and the new module is an
  opt-in for them.
- Mesher geometry, for example `curved_gcq_mesh`'s graded local maps.
- Near-list policy. The legacy η × chord radius list stays. The omission work is closed.
- Bitwise reproducibility across BLAS libraries or thread counts. Rows should still come out deterministic,
  because each row is computed independently.
- Tuning beyond the speed gates, for example 96-thread GC work.

**Anti-goals** (failure even if the code works)

- Growing certificates, per-row checks or fallback tiers back to chase single extreme rows. Rare bad rows at
  grazing gaps are reported, not patched with new machinery.
- Any extended precision in package code. Study-side reference scripts may use it.
- Silent wrong rows. The only cap, the tree depth cap, is counted in the build stats.

## 4. Constraints

- Public signatures stay as they are: `near_corrections`, `dielectric_operator`, `potential_operator`,
  `GCQNearQuad` and `GCQPotential`.
- `gcq_curved_row(kernel, P, x; n, on)` keeps its name and signature as a single-row wrapper. Docs,
  precompile and tests use it.
- `CurvedPanel` is unchanged: `y = anchor + lmap(u, v)` with tangents from `dmap` or ForwardDiff.
  `TensorRule1D` is unchanged: a GL rule, or a GCQ edge rule in u whose density is u^pw × a piecewise
  polynomial on fine segments, with `P` mapping node values to fine-node values. A GCQ rule has no node in
  its weighted edge segment, and the new code keeps that restriction.
- Kernels are `:dt` (Dᵀ, needs the target normal) and `:sl`.
- The output format is unchanged: per source panel, sorted near targets and a block equal to the exact row
  minus the node rule under the caller's `_NodeRulePolicy`, assembled to CSC as `dev` does today.
- New package dependencies need owner approval.
- Cluster rules: timing runs need a genoa node, and any `sbatch`/`salloc` needs owner approval first.
  Recursive searches in prompts must follow the 120 s timeout and depth-7 law.

## 5. Approaches considered (owner picked 2)

1. **Straight Inti port.** For every near (target, panel) pair, run an adaptive cubature of
   kernel × basis × Jacobian on [0, 1]², with polar coordinates for on-node targets. Edge cells use the GCQ
   rule rescaled to the cell.
   - For: simplest code (~600–900 lines), and every row carries its own error estimate.
   - Against: each of t53's ~1.86M near pairs re-evaluates the chart and adapts from scratch. Estimated
     10–50× slower serial than PR #46.
2. **One shared box tree per source panel (chosen).** Boxes carry fixed tensor rules with cached geometry
   and density moments. A target walks the tree with a single distance rule. A self row is a polar rule on a
   rectangle around the node, plus the same walk on the rest of the panel.
   - For: about PR #46's speed, because this is its fast core without the certificates, in an estimated
     1.5–2.5k lines.
   - Against: no per-row error estimate. η and the rule orders are fixed once and validated on the standard
     meshes.
3. **Send curved panels through dev's planar traversal**, deleting PR #46's builder.
   - For: least new code.
   - Against: it keeps the 2k-line traversal with its 8-term origins, the structure the owner wants gone.
     Dev's curved route through it took ~150 s on t53.

## 6. The design (approach 2)

### 6.1 Where it plugs in

- `near_corrections(::GCQNearQuad, curved interface; kernel = :dt)` and `_dt_parts` currently call
  `_gcq_curved_corrections`, which calls `gcq_curved_row`. Their curved GCQ panels now use the new module.
  GL panels keep SCTL (`_curved_gl_near_blocks`) unless the new opt-in is set (name left to the builder).
- `potential_operator` with `GCQPotential` on curved interfaces: the curved GCQ panels' single-layer rows,
  for off-surface targets and for targets snapped onto a panel (`on` parameters), now use the new module.
  GL panels behave as above.
- The internal generic builder (`near_blocks.jl`) routes curved panels under `admission = :tensor` to the
  new module, or throws an `ArgumentError` as the public routes do today.
- Kept from `dev` as they are: the near-target selection (`_gcq_curved_radius`, `_gcq_curved_nearest`), the
  snapping and owner logic, and the assembly.

### 6.2 Geometry

Everything is Float64. There is no closest-point (foot) solve.

**Targets that are not on the source panel** (other panels' nodes, potential targets):
- d = x_rel − lmap(u, v), with x_rel = x − P.anchor, and for a node j of panel Pt,
  x_rel = (Pt.anchor − P.anchor) + Pt.lpoints[j]. These positions come from the chart as given.
- This is input-limited. In dev's mesher, `lmap` forms its along-edge part as `f(C(v)) .- anchor`, a plain
  difference of absolute coordinates. So near-tangent Dᵀ rows of targets on neighbouring panels of the same
  smooth surface carry about ε·|x_abs| / (n·(x − y)). Dev's own engine floors there at 1.7e-11 to 1.7e-10
  of max|row| on the lens (`GCQ_CURVED_PLAIN` comment).
- Contract A accepts this, and these rows are judged through G1.

**Targets on the source panel** (self rows, and the walk around them):
- Plain differences do not work here. Inside the self region of a GCQ node 1e-6 to 1e-12 from an edge,
  n·(x − y) ~ κr²/2 is smaller than the rounding of the positions, so the Dᵀ self rows would be rounding
  noise. Dev's `GCQ_CURVED_HESS` comment measures 8.2e-13 of max|row| from plain differences even at
  1e-2 to 1e-1 × the diameter.
- These rows are not the grazing case contract A forgives: the target is a point of the panel itself, and
  nothing about it is uncertain.
- **Owner decision D1 (2026-12-17): option (a).** Same-panel geometry comes from a fixed-degree
  polynomial copy of the panel's chart, the way Inti's elements are polynomials:
  - **The copy:** a tensor Chebyshev interpolant of `lmap` on [0, 1]², built once per panel from Float64
    chart samples. The degree is fixed per mesh, at or above the panel's quadrature order plus a margin
    (builder's call).
  - **Same-panel separations:** d = ỹ(p₀) − ỹ(p) uses the Chebyshev difference recurrence
    D₀ = 0, D₁ = x − y, D_{n+1} = 2x·D_n + 2(x − y)·T_n(y) − D_{n−1}, applied per direction in tensor form
    (T_i(u)T_j(v) − T_i(u₀)T_j(v₀) = D_i^u·T_j(v) + T_i(u₀)·D_j^v). Every term carries the factor
    (p₀ − p), so d keeps its relative accuracy however close the points are, with no extended precision.
  - **Dᵀ numerator:** the target normal used in n_x · d, and the tangents and J of same-panel points, are
    taken from the copy as well, so the first-order cancellation in n_x · d is exact up to rounding.
  - **No other machinery:** no fit checks, retries or degree escalation. One number per panel is
    recorded, the copy's largest deviation from `lmap` at off-grid check points relative to the panel
    diameter, and the build warns once if it exceeds a threshold (builder's call, about 1e-13).
  - **Only for same-panel targets:** targets on other panels keep using the chart as above. Near an edge
    the copy's absolute error (~ε·D) would swamp the tiny offsets `lmap` represents exactly. The builder may
    propose using the copy for cross-panel boxes too, but only with G1 and G2 evidence.
- The copy also makes self rows cheap: polynomial evaluation instead of about 17 patch-map evaluations per
  point.
- How it differs from PR #46's surrogate: it is used only for same-panel geometry, it has a fixed degree, and
  it has no validation, refit, lift or fallback layers.

**Jacobian:** J = |y_u × y_v| from `curved_frame`. Dᵀ needs only the target normal.

**Chart cost:** one `lmap` call on an edge panel of dev's mesher costs 1 plain plus 16 ForwardDiff
evaluations of the patch map, and `dmap` costs 2 more. Box geometry is cached and shared by all targets of
a source panel, so cross-panel rows pay that cost once per box node. Self rows do not share points between
targets.

### 6.3 Density basis and 1D moments (one mechanism for GL and GCQ)

For a box [a, b] × [c, d] in parameter space, the smooth factor g(u, v) = K(x, y(u, v)) · J(u, v) is
interpolated at the box's Q_u × Q_v tensor Gauss–Legendre nodes. The density basis is integrated exactly
against that interpolant:

    row[j, k] = Σ_{α,β} g(u_α, v_β) · M_u[α, j] · M_v[β, k],
    M_u[α, j] = ∫_a^b ℓ_α(u) f_j(u) du,   M_v[β, k] = ∫_c^d ℓ_β(v) h_k(v) dv

- ℓ_α are the box's 1D Lagrange polynomials.
- f_j are the panel's u basis functions. For a GL rule these are the Lagrange polynomials at the panel
  nodes. For a GCQ rule they are u^pw × the fine-segment interpolant through `P`.
- h_k are the v basis functions.
- The contraction is M_uᵀ G M_v, with G the Q_u × Q_v matrix of g values.

The 1D moments are computed exactly piece by piece: one Gauss rule on each fine-segment piece overlapping
[a, b], Gauss–Jacobi with weight u^pw on a piece starting at u = 0, and Gauss–Legendre elsewhere. A box may
span several fine segments (clusters near the edge), because the moments carry the basis's piecewise
structure and its u^pw factor. Only g has to be smooth on the box.

Moments depend only on the 1D rule and the interval, not on the geometry. They can be cached and shared by all
panels that use the same rule.

### 6.4 Box tree and admission

- Each source panel has a quadtree of parameter boxes, built lazily and shared by all targets of that panel
  within a task.
- A box caches its node images, J values and a bounding ball. The ball's centre is the image of the box
  centre. Its radius is the largest distance from the centre to the images of the box's nodes, corners and
  edge midpoints, times a small safety margin.
- **Admission is one rule:** accept the box for target x if |x − c| ≥ η · R. Otherwise split it.
- **Splitting:** halve the physically longer direction, or both directions when their physical lengths are
  within a factor of 2. This matches the planar walk.
- **Depth cap:** at the cap, accept the box and count it. There is no other fallback.
- Q and η are chosen together so that the tensor interpolation error of g is ~1e-14 for every admitted box.
  A Bernstein-ellipse estimate gives the starting point, and measurement on the fixtures settles it.
- Targets near the panel refine automatically toward their closest region. This covers on-surface targets
  owned by neighbouring panels, including GCQ nodes very close to a shared edge, and close off-surface
  potential targets. The depth grows like log₂(D / gap).

### 6.5 Self rows (target on the panel)

These apply to the panel's own nodes and to potential targets snapped onto the panel (`on`).

- Choose a rectangle R around the target's parameters (u₀, v₀). The density basis must be smooth on R (R
  inside one fine u-segment), and the target must sit well inside R. Dev's self rows do the same with the
  node's fine segment × a v-interval of matching physical length.
- On R, use the polar (Duffy-type) rule. Start from the existing `duffy_rule`. Radial and angular orders are
  fixed per rule, chosen by measurement. Study 119 found SCTL's radial order 2 + (p+1)/2 too low; the radial
  order needs to be ≥ p.
- On [0, 1]² \ R, use the walk of §6.4 with R as an exclusion: boxes inside R are dropped, and boxes that
  overlap R split for this target.
- Every same-panel separation x − y, and n_x · (x − y) for Dᵀ, comes from the single mechanism of D1 (§6.2).
  This applies to the polar nodes in R and to the walk boxes around R. No other cancellation handling is
  allowed.

### 6.6 Assembly, threads, output

- Work is distributed in tasks over source panels, with large panels split into target chunks. Each task
  owns its box cache.
- Each row is computed independently, with no shared accumulation, so rows are the same at any thread
  count.
- Blocks equal the exact row minus the node rule, assembled with `dev`'s existing code.
- Build stats report: rows, boxes visited, depth-cap hits and timing.

### 6.7 What is deleted or not brought over

- From `dev`:
  - the traversal engine behind `gcq_curved_row` (`kernel/gcq_curved_near.jl`), leaving only the wrapper;
  - the `_CurvedGeom` methods in `near_walk.jl`, `near_leaf.jl`, `near_self.jl` and `near_geometry.jl`;
  - the curved-row helpers in `curved_geometry_ops.jl` that nothing else uses;
  - the `_CurvedGeom` route in `near_blocks.jl`.

  The planar methods are untouched.
- From PR #46, nothing is brought over:
  - no `curved_surrogate_*`, `curved_exact_*`, `curved_chart_precision`, `curved_planar_certificate` or
    `curved_gl_admission`;
  - no deterministic-P change to `edge_gcq.jl`;
  - no `IntervalArithmetic`.

  Its fixtures and study scripts (in `dielectric_edge_singularity/scripts/curved3d/119_*`) are reused from the
  study side.
- The `CurvedPanel` docstring loses its BigFloat and grazing-row claims and states the Float64 contract of
  §2 instead.

## 7. Acceptance gates

Relative row error is Σ|row − ref| / Σ|ref|. For Dᵀ rows that should nearly vanish (flat or nearly flat
panels), the denominator gets an absolute floor, so that rounding-size rows are not failed on a relative
basis. The builder defines and documents the floor.

- **G1, solved results (the main gate).**
  - **Fixtures:** t53 mixed lens, lens p8 and p12, sphere p8, p12 and p16, split12, the precompile
    sphere p4, cubic sphere p8 and p12, and the rotated lens p12.
  - **References** (revised at planning, 2026-12-17). Dev's exact GL traversal needed the owner-local
    placement, seam and pole fixes from `fef69d6`, and study 119 already holds the values below, so dev's
    traversal is not rerun.
    - the independent α values in `119_batch_builder_solves.jl`: sphere 2π; lens α_zz 2.445389040840206 and
      α_xx 3.446721876687387; split 5.607182531725627 and 6.625368304005697;
    - the exact-chart legacy α values (`A4_LEGACY_SOLVES`);
    - PR #46's α and weighted densities (44c2757, env `curved119`), recorded per fixture before any change.
  - **Configuration:** the new module runs with the GL opt-in on, so all-GL fixtures such as the spheres
    actually exercise it.
  - **Per fixture:**
    - α relative change from PR #46 ≤ 1e-12, and the error against the independent α no larger than PR #46's
      plus 1e-12 · |α|;
    - area-weighted density relative change from PR #46 ≤ 1e-11 and within the solve residual. This applies
      where the two packages' node coordinates agree to ≤ 1e-14 relative; elsewhere α only, because PR #46
      changed the mesher's graded maps;
    - off-surface potentials at distances from 1e-3 D to a few D within 1e-12 relative.
  - The exact-chart legacy α change is reported.
- **G1b, public default.** SCTL on GL panels plus the new module on GCQ panels, compared with `dev`'s public
  route (SCTL plus `gcq_curved_row`) on the fixtures with GCQ panels (lens p8 and p12, t53, split12): α
  relative change ≤ 1e-12. Both routes share SCTL, so this isolates the replaced GCQ engine.
- **G2, rows.** Relative row error against independent references.
  - **Cross-panel and off-surface rows:** the reference uses the same Float64 inputs, meaning stored target
    coordinates and chart positions evaluated in Float64. It integrates them with a much finer quadrature,
    so it measures quadrature error only. SL and Dᵀ rows ≤ 1e-12 for gap ≥ 1e-3 D (D = source panel
    diameter).
  - **Input-rounding effect:** reported separately and not gated. This is the same-input reference against
    a high-precision-geometry reference (study-side BigFloat, for example `119_accuracy_reference.jl`).
  - **Self rows:** ≤ 1e-12 against a high-precision exact-chart reference, with the Dᵀ floor. This is
    binding even when G1 passes, because self rows are not input-limited.
  - **Gap < 1e-3 D:** report the error against the gap. Flag rows above 1e-14 · D / gap; the builder may
    adjust the constant with evidence. There is no pass/fail on these rows beyond G1.
- **G3, speed** (genoa node, compile-free, legacy list). For the t53 mixed build with the new module on GL
  and GCQ panels:
  - serial ≤ 34.2 s and 96 threads ≤ 2.28 s (the owner's ceilings);
  - the aim is PR #46's 25.1 / 22.8 s serial and 1.09 / 1.08 s at 96 threads (Dᵀ / SL).

  Also report the same-pairs ratio against SCTL and the ratio against `dev`'s `gcq_curved_row` on curved
  GCQ panels.
- **G4, simplicity.**
  - New curved near/self source of about 2,500 lines or fewer, excluding unchanged `dev` code. The
    comparison is PR #46's 13,537 source lines.
  - Against `dev` this is likely a net addition of about 1–2k lines. Dev's curved engine is only about
    700 lines of curved-specific methods on the planar traversal, but it is 20–40× slower. That is
    acceptable. Readability is the measure: one admission rule, one self rule, one row contraction, and
    one place where same-panel separations are formed.
  - No BigFloat, `setprecision`, double-double, intervals, certificates or fallback tiers in package code.
  - `IntervalArithmetic` is not a dependency.
- **G5, tests.**
  - The quick and default suites pass, and strict precompile passes.
  - Planar fixtures are bitwise equal to `dev`.
  - New tests check behaviour, not internal names: rows against a reference on a few charts (sphere patch,
    lens GCQ edge panel, flat panel, an elongated panel), self rows, close potentials, solves, and equal
    rows at 1 and N threads.

## 8. Process

- Codex implements (the standing rule since 2026-12-08). Claude writes the briefs, reviews and gates, and
  keeps the ledger in `.superpowers/sdd/curved_simple/` of the new worktree.
- Study 120 lives in `scripts/curved3d/120_*.jl`, `results/curved3d/120_curved_simple/`, and a new env
  `envs/curved120` pointing at `DielectricBIE-curved-simple`.
- When the gates pass, a PR goes from `refactor/curved-near-simple` to `dev`. It replaces PR #46, which is
  closed in its favour once the new PR is ready. Pushes and PRs need owner approval.

## 9. Owner decisions and calls made by Claude

**Owner decisions (2026-12-17):**
- Accuracy contract A (§2).
- Approach 2 (§5).
- D1 (a): a polynomial chart copy for same-panel geometry (§6.2).

**Calls made by Claude (owner to check):**

- The new module also replaces `dev`'s curved GCQ engine in the public routes, not only PR #46's builder.
- SCTL stays the public default for curved GL panels; the new module is opt-in there.
- Start from `dev`, not from PR #46. Nothing of PR #46's package code carries over.
- The G1 thresholds (α 1e-12, weighted density 1e-11, potentials 1e-12) and the G2 grazing threshold
  (gap 1e-3 D).
- The G1 references are study 119's independent and exact-chart α values plus PR #46's recorded solves (revised at
  planning: dev's exact GL traversal needed fef69d6's fixes).
- Cross-panel row references use the same Float64 inputs, so G2 measures quadrature error. Input rounding
  is reported, not gated. Self rows are gated against high precision.
- Near-tangent Dᵀ rows of targets on neighbouring panels may stay at dev's input-limited level (~1e-10 of
  max|row|) under contract A.
- G4 compares against PR #46. A net addition of about 1–2k lines against `dev` is acceptable.
- Keep the `gcq_curved_row` name as a wrapper.

## 10. Left to the builder

- Q, η, the ball margin and the depth cap.
- The self rectangle R and the polar rule orders.
- The moment caching scheme, batching or GEMM grouping of targets per box, and task scheduling.
- The Dᵀ row-error floor.
- The name of the GL opt-in.
- File layout.
- How much of `dev`'s selection and snapping code to reuse as is versus simplify within the constraints.
