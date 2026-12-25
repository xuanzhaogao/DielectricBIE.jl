```@meta
CurrentModule = DielectricBIE
```

# User guide

This page covers the solver features beyond the [quickstart](index.md): FMM acceleration, boxes
with GCQ edge panels, several bodies and conductors, volume sources, many-right-hand-side solves,
and visualization. For general polyhedra, see [Polyhedra](polyhedra.md); for large distributed
four-index runs, see [Lattice campaigns](campaign.md).

## FMM-accelerated solves

For larger problems, replace the dense operator with an FMM-accelerated `LinearMap` and
solve with GMRES. [`dielectric_operator`](@ref) combines an FMM far field with near-field
corrections for accuracy close to the surface.

```julia
using DielectricBIE

interface = single_dielectric_box3d(1.2, 0.8, 0.6, 4, 0.2, 4.0, 1.0)
lhs_fmm = dielectric_operator(interface; far = SCTLFarField(tol = 1e-12))
rhs = rhs_dielectric_box3d(interface, PointSource((0.1, 0.1, 0.1), 1.0), 4.0)

# solve_gmres(A, b, atol, rtol)
sigma = solve_gmres(lhs_fmm, rhs, 1e-12, 1e-12)
```

## Boxes with GCQ edge panels

At the edges of a dielectric box the surface density is singular,
σ ~ Σₖ cₖ s^{pₖ} in the distance s to the edge. The powers pₖ come from the 2D wedge
determinant (`edge_density_powers`, `junction_powers`), and `edge_gcq_rule` builds a
weighted generalized Chebyshev quadrature (GCQ) on [0,1] that integrates the expansion
times smooth functions. `single_dielectric_box3d_gcq` uses it on `TensorPanel`s: GCQ
across each edge × Gauss–Legendre along it, GCQ × GCQ at the vertices, and dyadic
refinement toward the vertices only. Near-singular interactions are a sparse correction
added to the FMM operator.

```julia
using DielectricBIE, LinearAlgebra
import DielectricBIE as BI

eps_in = 10.0
rule = edge_gcq_rule(eps_in, 1.0; tol = 1e-12)          # 28 nodes
interface = single_dielectric_box3d_gcq(1.0, 1.0, 1.0, eps_in, 1.0;
                                        nlev = 3, n_quad = 8, rule)
A = dielectric_operator(interface; far = SCTLFarField(tol = 1e-12))   # SCTL's FMM + GCQNearQuad()
rhs = rhs_dielectric_box3d(interface, PointSource((0.1, 0.15, 0.2), 1.0), eps_in)
sigma, _ = solve_dielectric_box3d_gcq(A, rhs, interface; rtol = 1e-12)
dot(BI.all_weights(interface), sigma) - (1 - 1 / eps_in)   # ≈ 5e-9
```

The error then falls by about 3× per vertex level, the rate of the vertex
singularity (σ ~ ρ^{−0.397} for ε = 10). Use a Gauss–Legendre order of at least 6:
lower orders cannot resolve the part of σ driven by the source.

The rule integrates the edge expansion up to a largest exponent `qmax`. The density alone is
resolved with `qmax ≈ 10`, but the far-field rows integrate the density *times* the kernel,
which adds smooth content: for targets one to two panel widths away the error is about 1e-9
at `qmax = 10` and reaches 1e-12 at `qmax ≈ 20–24`, for 4–5 more nodes per edge panel.

## Several bodies, high contrast and perfect conductors

Several boxes are meshed separately (one `single_dielectric_box3d_gcq` per body, placed with
`center`) and solved together. `solve_dielectric_boxes_gcq` joins the bodies, assembles the
FMM operator and the right-hand side (each point charge scaled by the permittivity of the
region containing it), and solves with one total-charge constraint per body:

```julia
using DielectricBIE, LinearAlgebra

R = 1e4                                                   # contrast; Inf = perfect conductor
rule = edge_gcq_rule(R, 1.0; tol = 1e-12, qmax = 24.0)
parts = [single_dielectric_box3d_gcq(1.0, 1.0, 1.0, R, 1.0; nlev = 4, n_quad = 8, rule, center = c)
         for c in ((-0.75, 0.0, 0.0), (0.75, 0.0, 0.0))]
sol = solve_dielectric_boxes_gcq(parts, PointSource((0.0, 0.9, 0.1), 1.0))
sol.σ, sol.interface, sol.bodies                          # density, joined interface, node ranges
```

**The total-charge constraint.** At high contrast (and for `eps_in = Inf`) the plain system
does not pin down each body's total charge: its error grows like ε_in/ε_out. Gauss's law fixes
the total charge of every body,

    Q_c = Σ_{charges q inside c} q (1/ε_out − 1/ε_in(c))      (0 for a body without charge),

and the solver imposes it through a rank-one term per body, keeping the system square:

    (A − ½ Σ_c u_c w_cᵀ) σ = b − ½ Σ_c u_c Q_c,    u_c = 1_c / |∂c|,

with w_c the quadrature weights of body c. `deflate = false` gives the plain system;
`box_charge_constraints` builds the constraints for `solve_dielectric_box3d_gcq` when the
operator is assembled by hand.

**Perfect conductors.** Pass `eps_in = Inf`: `dielectric_tau` gives τ = −1/2, and
`edge_density_powers(Inf, 1.0)` gives the conductor edge powers γ_k = kπ/(2π − α) (for a right
angle p = −1/3, 1/3, 1, 5/3, …, the limit of the dielectric roots). A source inside a conductor
is rejected.

**Several conductors.** Every closed conductor surface is a left null vector of the operator (Gauss's
law inside the conductor), so each conductor needs a row of its own: a cluster total cannot fix two
conductors joined through a dielectric box. For a `MultiBoxGCQ` mesh, `box_charge_constraints` gives
each conductor (`mesh.conductors`) the row of its free charge, Σ_d ε_d ∫ σ over its faces (ε_d the
permittivity across the face), as a [`ChargeConstraint`](@ref); clusters without a conductor keep
their total charge. Perfectly conducting boxes joined by a face or along an edge form one conductor
(at different potentials an edge contact would cost infinite energy, and the conductor junction rule
assumes one potential), with one row for their total. Boxes touching only at a vertex stay separate
conductors, each neutral: a point contact does not fix their potentials, and a row on their sum alone
would leave the system singular.

**Block GMRES for charge excitations.** Use [`solve_dielectric_box3d_gcq_block_constrained`](@ref)
when several charge excitations share an operator and constraint rows. It normalizes each
weighted right-hand side and checks its residual after the solve. The default
`preconditioner = nothing` applies the inverse contrast diagonal. Pass
`preconditioner = LinearAlgebra.I` for an unpreconditioned solve. Build the
[`build_dielectric_box3d_gcq_preconditioner`](@ref) result once and reuse it for solves with the
same operator and charge rows. The following example assumes `mesh` has three isolated
conductors in a unit-permittivity host and uses the last conductor as ground.

```julia
interface = mesh.interface
A = dielectric_operator(interface; far = SCTLFarField(tol = 1e-8),
                        near = GCQNearQuad(quad_tol = 1e-6, η_gcq = 0.35, gcq_far = :direction, reuse = false))
rows = box_charge_constraints(mesh, [])
Q = zeros(length(rows), 2)
Q[end-2:end, :] .= [1.0 0.0; 0.0 1.0; -1.0 -1.0]
M = build_dielectric_box3d_gcq_preconditioner(A, interface; constraints = rows)
sol = solve_dielectric_box3d_gcq_block_constrained(A, zeros(size(A, 1), 2), interface;
                                                  constraints = rows, charges = Q, preconditioner = M, rtol = 1e-6)
sol.sigma, sol.residuals, dielectric_preconditioner_stats(M)
```

The capped RAS smoother resolves nearby interactions and the panel coarse solve handles
corrections across the mesh. Use `smoother = :diag` to reduce local factor storage. The coarse
LU still needs about `8 * panels^2` bytes in either case, and its work grows cubically in the
panel count. The default RAS overlap of `0.02` is in geometry units and assumes micrometer-scale
coordinates.

**Touching boxes.** Where two boxes share an edge, that edge is a junction of four sectors and
needs its own rule, e.g. for two boxes of permittivity R meeting along the z-axis edge with
vacuum in the other two quadrants (p₁ = (4/π) atan(1/√R) − 1 → −1 as R grows):

```julia
r_shared = edge_gcq_rule(junction_powers(fill(pi / 2, 4), [R, 1.0, R, 1.0]; gmax = 2.5) .- 1;
                         tol = 1e-12, qmax = 24.0)
shared(m, axis) = (axis == 3 && abs(m[1]) < 1e-12 && abs(m[2]) < 1e-12) ? r_shared : nothing
parts = [single_dielectric_box3d_gcq(1.0, 1.0, 1.0, R, 1.0; nlev = 4, n_quad = 8, rule,
                                     edge_rule = shared, center = c)
         for c in ((0.5, 0.5, 0.5), (-0.5, -0.5, 0.5))]
```

The shared edge itself adds no local error at any contrast; the remaining limit is the vertex
at its end, whose exponent also tends to 0 as R grows. Touching perfect conductors (p₁ = −1)
are not supported: the density is no longer integrable.

**Boxes sharing faces.** Meshing boxes separately is exact only while they touch along edges
or at vertices. A face shared by two boxes must be meshed once, as an ε_A | ε_B interface,
not as two coincident box-to-exterior surfaces. `multi_dielectric_box3d_gcq` takes the same box
list as `multi_dielectric_box3d`:
- It puts the boxes on the grid of all their face coordinates and meshes every interface
  rectangle once.
- It gives every edge the GCQ rule of its own junction, from `junction_powers`. These are the
  cube edges, the triple junctions (vacuum π, ε_A π/2, ε_B π/2) where a shared face meets the
  outside, and four-sector edges; equal junctions share one rule.
- It refines toward true vertices only.

```julia
boxes = [(center = (-0.5, 0.0, 0.0), Lx = 1.0, Ly = 1.0, Lz = 1.0),
         (center = (0.5, 0.0, 0.0), Lx = 1.0, Ly = 1.0, Lz = 1.0)]
mesh = multi_dielectric_box3d_gcq(boxes, [2.0, 10.0], 1.0; nlev = 4, n_quad = 8,
                                  tol = 1e-12, qmax = 24.0)
sol = solve_dielectric_boxes_gcq(mesh, PointSource((-0.4, 0.1, 0.15), 1.0))
```

The total-charge constraints are imposed per cluster of boxes joined by shared faces
(`mesh.clusters`, node ranges `mesh.bodies`), the charge inside a closed surface around the
cluster. A surface around one box of a face-sharing pair would cut through its neighbour.
At high contrast the constraint is less effective for such a cluster than for a single box.
The near-null mode's left vector is weighted by the permittivity jumps across the shared
face, not constant over the cluster. A cluster can also have further near-null modes: two
high-contrast boxes joined through a low-contrast one carry a +q/−q mode, which the cluster's
total charge does not fix. Treat high-contrast face-sharing clusters with care.

**Capacitance of a box.** `box_capacitance_gcq` computes C / (4πε₀) of a conducting box. It
solves for the equilibrium density with total charge 1, using the conductor equation with the
total-charge constraint and the exact conductor edge powers. The density and the mesh share the
box's symmetry group: 48 elements for a cube, 16 for a square prism, 8 otherwise. So the system
is reduced to one unknown per node orbit, using `box_node_orbits` and
`symmetric_dense_operator`. It is assembled without FMM (direct node sums plus the near
corrections) and solved by LU. For the unit cube with N = 150k nodes that is 3.2k unknowns.

```julia
using DielectricBIE

c = box_capacitance_gcq(1.0, 1.0, 1.0)       # nlev = 8, n_quad = 12, tol = 1e-14
c.C          # 0.660678154099568: the Thomson energy Q² / (4π ∫σ Sσ)
c.C_point    # Q / (4π U) at interior points (`targets`), less accurate
```

Two estimates of C are returned:
- `C` comes from the Thomson energy. The energy is stationary at the equilibrium density, so its
  error is second order in the error of σ. It converges by `nlev = 8` for `n_quad ≥ 12`, and
  agrees to about 2e-15 with Helsing & Perfekt's 0.66067815409957 (2013, stated error 1e-13).
- `C_point` divides by the potential at interior points. Its error is first order and levels off
  between 3e-15 and 3e-14.

With `n_quad = 10` the energy estimate stalls about 3.5e-14 too high: the limit there is the GL
order along the edges.

## Volume sources and precomputed fields

A `VolumeSource` is a volume charge density sampled on a quadrature grid: positions
(`3 × N`), quadrature weights, and density values. Its free-space Laplace potential can
drive the right-hand side of a dielectric problem on an interface that is adaptively
refined to resolve that source:

```julia
using DielectricBIE

# A Gaussian charge sampled on a uniform midpoint grid: positions (3×N), weights, density.
n, h = 24, 1.2 / 24
xs = range(-0.6 + h / 2, 0.6 - h / 2; length = n)
positions = reduce(hcat, [[x, y, z] for x in xs for y in xs for z in xs])
density = [exp(-sum(abs2, p) / (2 * 0.08^2)) for p in eachcol(positions)]
vs = VolumeSource(positions, fill(h^3, n^3), density)

# single_dielectric_box3d_rhs_adaptive(Lx, Ly, Lz, n_quad, source,
#                                       eps_src, l_ec, rhs_atol, eps_in, eps_out[, T])
interface = single_dielectric_box3d_rhs_adaptive(
    1.0, 1.0, 1.0, 4, vs, 1.0, 0.25, 1e-3, 4.0, 1.0, Float64)

rhs = rhs_dielectric_box3d_hybrid(interface, vs, 1.0, 1e-6)
```

When the same source is reused for many target batches or assemblies, build the field
once and reuse it. `PrecomputedVolumeField` stores a truncated spectral representation;
in-box targets are evaluated with a type-2 NUFFT and out-of-box targets with the FMM:

```julia
field = PrecomputedVolumeField(vs; tol = 1e-6)

phi  = volume_field_potential(field, targets)   # targets: 3×n  ->  length-n potential
grad = volume_field_gradient(field, targets)    #              ->  3×n gradient
rhs  = rhs_dielectric_box3d_field(interface, field, 1.0)
```

`volume_field_hessian(field, targets)` returns the Hessian (6×n: ∂xx, ∂yy, ∂zz, ∂xy, ∂xz, ∂yz). By default every
derivative is evaluated spectrally: each component is its own type-2 NUFFT of `ik`- or `-kk`-multiplied
coefficients, so every batch pays one full FFT per component.

`window_derivatives = true` (opt-in) builds one real scalar fine grid instead. Every derivative then comes from
differentiating the gathering window, and repeated batches only gather:

```julia
field = PrecomputedVolumeField(vs; tol = 1e-10, window_derivatives = true)   # window_sigma = 1.5, window_tol = tol * 1e-4
r = volume_field_derivatives(field, targets)                    # (; pot, grad, hess) in one pass
r = volume_field_derivatives(field, targets; pot = false)       # any subset
```

- **The window.** The ES window tapered as `exp(β(√(1−z²) − 1))·(1 − z²)³`, evaluated analytically together with its
  first two derivatives.
- **Why analytic.** A fitted, piecewise-polynomial window, as in FINUFFT, loses about N² of its accuracy per
  derivative. The untruncated ES has singular derivatives at the support ends, where stencils change.
- **Accuracy.** At equal `tol` it matches the spectral route on smooth fields, because both are then limited by the
  TKM field itself.
- **Limitation.** Modes at the edge of the mode box are about 100× less accurate (the window's Fourier correction is
  largest there); the TKM `kmax` keeps the spectrum decayed there.
- **Far field.** Out-of-box targets take the same point-charge far field (`far`) as the other evaluators.

In the GCQ campaign mode, `gcq_four_index(c; field_derivs = :window)` uses one such field per shape for the bare
potential and gradient at the nodes, and for ψ and H of the surface corrections.

## Many right-hand sides and four-index integrals

For several sources sharing one interface, assemble and block-solve all right-hand sides at once, then contract
into the four-index Coulomb matrix `V[a, b]`. Both operations take the boxes and permittivities used to build
the interface.

```julia
using DielectricBIE

# vss::Vector{VolumeSource} on a shared interface that resolves all of them
# (e.g. built with multi_dielectric_box3d_rhs_adaptive using boxes, epses and eps_out)
screening = (; screen_boxes = boxes, screen_epses = epses, screen_eps_out = eps_out)
sigma, stats = solve_dielectric_box3d_block(interface, vss; screening..., rtol = 1e-6)
V = four_index_matrix(interface, vss, sigma; screening..., lhs_tol = 1e-6, volume_tol = 1e-6)
```

Pass explicit geometry even for a single box. If you screen a source directly, use
[`screened_volume_source`](@ref)`(boxes, epses, eps_out, vs, mode)` with the boxes' centers
and side lengths, or `screened_volume_source(Lx, Ly, Lz, vs, eps_in, eps_out, mode)` for one box centered at
the origin.

## Far field and near-field quadrature

[`dielectric_operator`](@ref)`(interface; far, near)` assembles `τ I + Dᵀ`.
The far field evaluates Dᵀ with the mesh's quadrature nodes and weights, and the near
quadrature adds the difference between the accurate rows and that node rule.
[`SCTLFarField`](@ref) is the only supplied far-field backend, and
[`default_far_field()`](@ref default_far_field) returns `SCTLFarField()` with `tol = 1e-10`.
It uses SCTL.jl's PVFMM with OpenMP and keeps its octree across GMRES iterations.

Use [`GCQNearQuad`](@ref) for the operator's near corrections and [`GCQPotential`](@ref)
for single-layer potentials. Both default to `admission = :auto`, which selects the planar
engine for polyhedron meshes whose panels all have the mesher's typed flat maps. It selects
`:tensor` for `TensorPanel` meshes and curved maps. Automatic planar admission defaults to
`η_gcq = 1.5` and `max_depth = 80`. The constructor defaults for explicit admission and for
automatic tensor admission are `2.0` and `120`. Both constructors default to `η_leaf = 1.0`
and `quad_tol = 1e-12`. For a flat callable map, specify `admission = :planar, assume_flat = true`
to verify the map and use the planar engine.

The shared builder covers the Gauss–Legendre and GCQ rows of `TensorPanel` meshes and planar
polyhedra. `dielectric_operator` keeps the near rows in per-panel blocks, and
`near_corrections(q, interface)` returns a sparse matrix matched to `default_far_field()`.

The result, a [`DielectricOperator`](@ref), supports `A * x` and `A * X` for an `N × K` block, so it serves
both `Krylov.gmres` and `Krylov.block_gmres`.

```julia
using DielectricBIE, Krylov

interface = single_dielectric_box3d(1.2, 0.8, 0.6, 8, 0.05, 4.0, 1.0, Float64)
rhs = rhs_dielectric_box3d(interface, PointSource((0.1, 0.1, 0.1), 1.0), 4.0)

A = dielectric_operator(interface; far = SCTLFarField(tol = 1e-10), near = GCQNearQuad(quad_tol = 1e-10))
sigma, stats = Krylov.gmres(A, rhs; rtol = 1e-8)
```

- **Accuracy.** With 40,000 or more targets and a PVFMM-enabled build, SCTL uses PVFMM, whose gradients
  lose about 1.5 digits.
  So `SCTLFarField(tol = t)` runs PVFMM with two extra digits. PVFMM reaches about 1e-11 at best.
  With fewer targets or a build without PVFMM, it uses a full-precision direct sum.
- **Close pairs.** When `SCTL.has_feature(:EXACT_NEAR)` is true, SCTL sums near interactions using the
  original coordinates. Rescaling very close pairs into PVFMM's unit box can round their separation enough
  to spoil cancellation with the node-rule term subtracted by the near correction. SCTL builds without
  `EXACT_NEAR` use a direct sum for close interactions by default.
- **Precomputation.** The first use for a given number of digits precomputes PVFMM's translation operators
  and caches them (see `SCTL.fmm_cache_dir()`). This takes seconds for these Laplace kernels. Before starting
  many parallel jobs, run one small solve first.
- **Threads.** SCTL uses OpenMP (`OMP_NUM_THREADS`). While SCTL runs, Julia's BLAS is limited to one thread.
  Krylov's vector operations are also faster with `BLAS.set_num_threads(1)` on many cores.

### Batch mode

[`solve_dielectric_box3d_block`](@ref) and `solve_dielectric_lattice_batch` accept `far` and `near`.
Block GMRES applies the chosen operator to all `K` right-hand sides of an iteration:

```julia
sigma, stats = solve_dielectric_box3d_block(interface, vss; rtol = 1e-8,
    screen_boxes = boxes, screen_epses = epses, screen_eps_out = eps_out,
    far = SCTLFarField(tol = 1e-10), near = GCQNearQuad(quad_tol = 1e-10))
```

The box meshers used here return `TensorPanel`s with `:gl` rules. Their default block solve uses SCTL's far field
at `fmm_tol` and `GCQNearQuad(quad_tol = up_tol)`. SCTL's FMM evaluates the `K` densities one after another on
the same octree. In a [lattice campaign](campaign.md), `[backend]` may specify `far = "sctl"` (see
[`campaign_backend`](@ref)).

### Self-defined near quadratures (e.g. for GCQ panels)

A near quadrature only has to produce the sparse correction. Any of these work as `near`:

- a sparse matrix `C`;
- a function `interface -> C`;
- a subtype of [`NearQuadrature`](@ref) with a [`near_corrections`](@ref) method.

The rows of `C` are targets and the columns are sources, both in the node order of the interface.
`C[i, j]` is the accurate value of `Dᵀ[i, j]` minus the node-rule value
`w_j n_i·(x_i − y_j) / (4π|x_i − y_j|³)`, for the pairs the far field sums (a pair it skips keeps no node-rule term
on either side). Pairs that are not near get no entry.

`dielectric_operator` adds such a `C` to the selected far evaluator as it is: unlike the built-in quadratures, whose
far operator and correction are built together, a self-defined `C` carries no pair decision, so it must omit the
node-rule term for exactly those pairs whose node-rule term the evaluator omits (a near pair keeps its accurate
quadrature value either way). `SCTLFarField` (and a direct sum) omits it only for pairs at zero separation, distinct
nodes at one position included: a coincident-only correction, one that subtracts the node rule of every other near
pair (as [`dt_node_rule_block`](@ref) does), pairs with it safely; a far evaluator of your own that skips other pairs
declares it (see [`FarField`](@ref)), and a correction for it must skip the same ones. `GCQNearQuad`'s
correction, which the example below wraps, follows the pair decision of `default_far_field()`: SCTL's, as the
example's far field.

```julia
struct MyGCQ <: DielectricBIE.NearQuadrature
    quad_tol::Float64
end
DielectricBIE.near_corrections(q::MyGCQ, interface) =
    near_corrections(GCQNearQuad(; quad_tol = q.quad_tol), interface)   # or your own rule

interface = single_dielectric_box3d_gcq(1.0, 1.0, 1.0, 10.0, 1.0; nlev = 2, n_quad = 6)
A = dielectric_operator(interface; far = SCTLFarField(tol = 1e-12), near = MyGCQ(1e-12))
```

A quadrature that can compute only some panels' columns can implement
`near_corrections(q, interface, sources)`, as `GCQNearQuad` does. Otherwise the default computes all columns and
drops the others.

The GCQ solvers take the same keywords:
`solve_dielectric_boxes_gcq(parts, sources; far = SCTLFarField(tol = 1e-12), near = MyGCQ(1e-12))`.

### Curved surfaces

Build a [`CurvedGeometry`](@ref) from oriented [`SurfacePatch`](@ref) maps on the unit square.
Shared sides form curves. A side that maps to one point represents a tip or a smooth pole and has
`side_curve[s, k] == 0`. The list `g.vertices` contains these points and the ends of non-smooth
edges. A chart seam crossing a continuing edge, such as the rim of a lens, adds no vertex.
Each [`CurvedVertex`](@ref) records its position, incident corners and collapsed sides.

By default [`curved_gcq_mesh`](@ref) computes the density powers at each vertex.
It intersects the tangent cone with the unit sphere. An ordinary patch corner gives
a great-circle arc. At a collapsed side the rays are the normalized inward derivatives
along that side. Smooth seams join the arcs, including those of an entire circular or
elliptic cone. The periodic trapezoid rule applies to a smooth closed curve.
Two half circles at a pole on a continuing edge give the edge powers and their
integer shifts. A smooth pole needs only ordinary Gauss–Legendre quadrature.

The Mellin search covers noninteger potential powers ``0 < γ < 7``. Integer powers
are included separately by default. Very close roots or roots near integer poles
can be missed in double precision. To override the search, pass
`vertex_powers = c -> density_powers[c]`, where each key is a position
(a 3-tuple) and each value is a vector of **density** powers ``γ-1``.
An empty vector selects Gauss–Legendre. The four charts below have smooth poles.

```julia
function sphere_patch(j)
    f(u, v) = (sinpi(u) * cospi((v+j)/2), sinpi(u) * sinpi((v+j)/2), cospi(u))
    SurfacePatch(f; eps_in = 10.0, eps_out = 1.0)
end
g = CurvedGeometry(sphere_patch.(0:3))
mesh = curved_gcq_mesh(g; nlev = 1, m = 1, n_quad = 12)
```

The mesh grades both coordinates at a corner, including corners reached through smooth seams.
Each final corner rectangle splits along its diagonal into two curved Duffy triangles.
The radial rule uses the vertex powers, with GCQ nodes at normalized radii ≥ `vertex_floor`
(default `1e-6`). At a collapsed side the patch is already radial and the first strip takes
this rule directly. The angular rule resolves the adjacent edge at angular coordinate zero,
or uses Gauss–Legendre along a smooth seam. For a varying edge angle use
`CurvedGeometry(patches; varying = true)` and supply an `edge_rule` valid along the edge.
Accuracy results for constant angles do not extend to varying angles.

With `admission = :tensor`, curved GCQ and Gauss–Legendre panels use a Float64 box tree and a polar rule for self rows
via [`DielectricBIE.gcq_curved_row`](@ref). Either coordinate can have a weighted, segmented rule.
On-panel targets must lie at or beyond the first break of each weighted rule.
At grazing incidence, roundoff in the normal component of a displacement limits
the accuracy of individual adjoint double-layer rows. In particular, a solve can
give an accurate total charge even when some rows have larger relative errors.
`quad_tol`, `η_leaf` and `max_depth` do not affect these rows.

### Deprecated wrappers

- Replace `PlanarProductNearQuad(; η, η_leaf, max_depth, symmetry, verbose)` with
  `GCQNearQuad(; admission = :planar, assume_flat = true, η_gcq = η, reuse = symmetry, η_leaf, max_depth, verbose)`.
  The wrapper's defaults are `η = 1.5`, `η_leaf = 1.0`, `max_depth = 80`, `symmetry = true` and
  `verbose = false`. The retired `endpoint_rule`, `self`, `split` and `duffy` keywords raise `ArgumentError`.
- Replace `planar_slp_corrections(itf; q)` with `near_corrections(q, itf; kernel = :sl)` using the translated planar `q`.
- Replace `planar_slp_nodes(itf, σ; q, far)` with `potential_operator(ev, itf, X) * σ`, where `X` is the
  3 × N matrix of interface nodes. Set `ev = GCQPotential(admission = :planar, assume_flat = true,
  η_gcq = 1.5, max_depth = 80, scope = :all, far = :direct, reuse = true)` for the defaults.
  For a custom `q`, forward its quadrature settings, including `reuse = q.reuse`, and the requested `far`.
- Replace `planar_slp_potential(itf, σ, targets; q, far, fmm_tol, chunk)` with
  `potential_operator(ev, itf, targets) * σ`. Start with the node evaluator above and set
  `scope = :none, reuse = false`, even for a custom `q`. Translate `far = :fmm` to
  `SCTLFarField(tol = fmm_tol)` (historically `fmm_tol = 1e-13`). To retain a caller's
  `chunk` bound, evaluate target columns in groups of at most `min(chunk, 64)`.
- Replace `tensor_near_row` with `GCQNearQuad` and `near_corrections` for Laplace Dᵀ, or
  `GCQPotential` and `potential_operator` for the Laplace single layer. Code that needs the
  low-level row traversal for a custom kernel can use the internal `DielectricBIE._near_rows!`.
- Replace `laplace3d_DT_tensor_corrections` with
  `near_corrections(GCQNearQuad(; reuse, quad_tol, η_gcq, gcq_far), itf, sources)`.
  Omit `sources` to use every source panel. The new call returns the sparse matrix alone.
- Replace `potential_tensor` with `potential_operator(ev, itf, X) * σ` and
  `ev = GCQPotential(; quad_tol, η_gcq, gcq_far, far = :direct, scope = :gl, summation = :replace)`.
  Pass targets as a 3 × Nt matrix `X`. The `:gl` scope preserves Gauss–Legendre-only snapping.
- Replace `SCTLCurvedNearQuad(tol = t)` with `GCQNearQuad(quad_tol = t)`. Under curved tensor admission,
  `quad_tol` does not affect the rows.

### Removed APIs

- Box meshers such as `single_dielectric_box3d` and `multi_dielectric_box3d` now produce `TensorPanel`s
  with `:gl` rules in place of `FlatPanel`s.
- `GCQNearQuad` replaces `SCTLNearCorrection` and `SCTLNearQuad`. `GCQPotential` replaces `SCTLPotential`.
- Use the shared near builder through `near_corrections(q, itf, sources)` in place of `sctl_gl_corrections`
  for Dᵀ. The former source-normal `kernel = :D` has no public successor.
- When migrating `sctl_gl_potential_corrections`, replace the entire node sum plus correction with
  `potential_operator(ev, itf, targets) * σ`. The operator includes both terms.
- Use `DielectricBIE.gcq_near` for pair admission in place of `sctl_near_list`.
- The 2D functions, including `laplace2d_*`, the `*box2d*` solvers and meshers, and `viz_2d`, were removed
  without replacements.
- Replace the removed FMM3D backend with `SCTLFarField()`.
- Implicit screening from interface bounds was removed. Pass `screen_boxes`, `screen_epses` and,
  for an exterior permittivity other than 1, `screen_eps_out`.

## Flat-faced polyhedra

[`polyhedron_mesh`](@ref) meshes bodies with polygonal faces, with one or several materials or perfect conductors. See
[Polyhedra](polyhedra.md).

## Potentials off the surface

Potentials at points off the interface are needed for `evaluate_batch_potential`, `four_index_matrix` and a
campaign's eval phase. They are computed by a [`PotentialEvaluator`](@ref) through
[`potential_operator`](@ref)`(ev, interface, targets)`.

[`GCQPotential`](@ref) evaluates the single layer both off and on the surface. The batch helpers
default to `GCQPotential(quad_tol = lhs_tol, far = SCTLFarField(tol = lhs_tol))`.
The default `summation = :correction` adds accurate-minus-node-rule rows to the node sum.
With `far = :direct, summation = :replace` on `TensorPanel` and planar meshes, the evaluator
sums integrated rows for near panels and uses the node rule only for far panels. This avoids
cancellation between a close node's contribution and its correction.

```jldoctest
julia> using DielectricBIE

julia> box = single_dielectric_box3d(1.0, 1.0, 1.0, 4, 0.25, 2.0, 1.0);

julia> ev = GCQPotential(far = :direct, summation = :replace);

julia> P = potential_operator(ev, box, reshape([0.51, 0.0, 0.0], 3, 1));

julia> only(P * ones(size(P, 2))) > 0
true
```

On the shared builder, the mesh sets the snapping radius. Which node a target snaps to and
which panels own that target are independent of the other targets in the batch. `reuse` shares
rows within a certified bound and defaults to `true` for `GCQNearQuad` and `false` for
`GCQPotential`. With potential reuse enabled, adding or reordering targets can select a
different representative row within that bound.

```julia
using DielectricBIE

screening = (; screen_boxes = boxes, screen_epses = epses, screen_eps_out = eps_out)
Φ = evaluate_batch_potential(interface, Σ, sources, targets; screening..., lhs_tol = 1e-8, volume_tol = 1e-8)
V = four_index_matrix(interface, sources, Σ; screening..., lhs_tol = 1e-8, volume_tol = 1e-8,
                      potential = GCQPotential(quad_tol = 1e-10)) # TensorPanel box interface
```

A campaign's eval phase builds a `GCQPotential` with SCTL's far field, both at `lhs_tol` (see [`campaign_potential`](@ref)).

## Visualization

Plotting helpers (`viz_3d`, `viz_3d_surface`, `viz_3d_interface_solution`,
`viz_3d_zslice`, `plot_campaign_geometry`) live in a Makie package extension. Install Makie
and a backend, then load the backend alongside `DielectricBIE`:

```julia
using Pkg
Pkg.add(["Makie", "CairoMakie"])
```

```julia
using CairoMakie
using DielectricBIE

interface = single_dielectric_box3d(1.2, 0.8, 0.6, 4, 0.2, 4.0, 1.0, Float64)
fig = viz_3d(interface)
```
