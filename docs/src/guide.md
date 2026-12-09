```@meta
CurrentModule = DielectricBIE
```

# User guide

This page covers the solver features beyond the [quickstart](index.md): FMM acceleration,
volume sources, many-right-hand-side solves, and visualization. For large distributed
four-index runs, see [Lattice campaigns](campaign.md).

## FMM-accelerated solves

For larger problems, replace the dense operator with an FMM-accelerated `LinearMap` and
solve with GMRES. In 3D, [`dielectric_operator`](@ref) combines an FMM far field with SCTL.jl's
near-field correction, which is needed for accuracy near the surface (see the operator backends
below).

```julia
using DielectricBIE

interface = single_dielectric_box2d(1.0, 1.0, 8, 0.2, 0.05, 5.0, 1.0, Float64)
lhs_fmm = lhs_dielectric_box2d_fmm2d(interface, 1e-12)
rhs = rhs_dielectric_box2d(interface, PointSource((0.1, 0.1), 1.0), 5.0)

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

c = box_capacitance_gcq(1.0, 1.0, 1.0)       # nlev = 8, n_quad = 12, tol = 1e-14: ~25 s on 8 threads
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

Implicit interface screening has been removed. Pass explicit geometry even for a single box. If you screen
a source directly, use [`screened_volume_source`](@ref)`(boxes, epses, eps_out, vs, mode)` with the boxes' centers
and side lengths, or `screened_volume_source(Lx, Ly, Lz, vs, eps_in, eps_out, mode)` for one box centered at
the origin.

## Operator backends: SCTL.jl and self-defined quadratures

The 3D operator `τ I + Dᵀ` is assembled from two interchangeable parts:
[`dielectric_operator`](@ref)`(interface; far, near)`.

- **`far`, a [`FarField`](@ref)**, evaluates the adjoint double layer with the smooth node rule (the
  interface's quadrature points and weights):
  - [`SCTLFarField`](@ref)`(tol = …)` is SCTL.jl's FMM, the one far field and the default. It uses PVFMM with
    OpenMP and no MPI, and keeps its octree across GMRES iterations. (FMM3D, the former alternative, was removed.)
- **`near`, a [`NearQuadrature`](@ref)**, returns the sparse correction `C` (accurate minus node rule) for
  nearby panel pairs:
  - [`SCTLNearCorrection`](@ref) is the default for `FlatPanel` interfaces: SCTL's near and singular quadrature
    of every panel ([`sctl_gl_corrections`](@ref)), with any far field (in `dielectric_operator` the far field and the
    correction omit the node-rule term for the same pairs, as for `GCQNearQuad` below);
  - [`GCQNearQuad`](@ref) is the default for GCQ `TensorPanel` and `CurvedPanel` interfaces: product integration in
    Julia for every panel, the GCQ edge and corner panels and the Gauss–Legendre × Gauss–Legendre ones alike
    ([`DielectricBIE.gcq_curved_row`](@ref) on a curved panel's exact map, whose Gauss–Legendre panels are still
    SCTL's at its `quad_tol`, 1e-12 by default; the deprecated [`SCTLCurvedNearQuad`](@ref)`(tol = t)`, the former
    curved default at 1e-10, is `GCQNearQuad(quad_tol = t)`).
    On `TensorPanel` interfaces (and flat `CurvedPanel` ones with `admission = :planar`) the correction comes from
    one builder of per-panel blocks: `dielectric_operator` keeps the blocks, and the far field and the correction
    omit the node-rule term for the same pairs (the coincident ones only: SCTL's far field and direct sums have no
    cutoff); `near_corrections(q, interface)` subtracts the node rule as `default_far_field()` sums it;
  - [`SCTLNearQuad`](@ref) is SCTL's whole operator (its own FMM and singular quadrature), for `FlatPanel`
    interfaces with `n_quad` in 4, 8, 12, 16 or 20, combined with `SCTLFarField`;
  - your own quadrature works too, as described below.

On `TensorPanel` interfaces, the product builder computes the near and self corrections for Gauss–Legendre ×
Gauss–Legendre panels. SCTL provides those corrections for `FlatPanel` interfaces and for the curved path
(`CurvedPanel` with `admission = :tensor`).

The result, a [`DielectricOperator`](@ref), supports `A * x` and `A * X` for an `N × K` block, so it serves
both `Krylov.gmres` and `Krylov.block_gmres`.

SCTL.jl is a dependency of DielectricBIE, an unregistered package with a C++ part: install it once, before
DielectricBIE (`using DielectricBIE` then loads it):

```julia
using Pkg
Pkg.develop(url = "https://github.com/xuanzhaogao/SCTL.jl")   # Pkg.add(url) fails on its git submodules
Pkg.build("SCTL")                                             # compiles the C++ shim (a few minutes)
```

```julia
using DielectricBIE, Krylov

interface = single_dielectric_box3d(1.2, 0.8, 0.6, 8, 0.05, 4.0, 1.0, Float64)
rhs = rhs_dielectric_box3d(interface, PointSource((0.1, 0.1, 0.1), 1.0), 4.0)

A = dielectric_operator(interface; far = SCTLFarField(tol = 1e-10), near = GCQNearQuad(quad_tol = 1e-10))
sigma, stats = Krylov.gmres(A, rhs; rtol = 1e-8)
```

The former FlatPanel mesh of this box was timed with `SCTLNearQuad` on 32 cores of an AMD EPYC 9474F, at tolerance 1e-8,
with Julia's BLAS at one thread and the right-hand side `rhs` from the example above. The error is the
maximum relative error of `Dᵀσ` for a smooth density. The GMRES runs took 14–15 iterations.

| nodes (`n_quad`, `l_ec`) | backend (`far` + `near`) | setup | one apply | GMRES solve | error |
|:--|:--|:--|:--|:--|:--|
| 80,896 (8, 0.05) | SCTL + `SCTLNearQuad` | 0.34 s | 0.050 s | 0.73 s | 1.2e-10 |
| 288,256 (8, 0.02) | SCTL + `SCTLNearQuad` | 1.3 s | 0.128 s | 1.97 s | 1.1e-10 |

In the same runs an application with the FMM3D far field (removed since) and DielectricBIE's former near correction
took 0.49 s and 2.0 s. `SCTLNearCorrection` uses SCTL's near and self quadrature too, stored as a sparse correction,
and combines with any far field.

Things to know about the SCTL backends:

- **Accuracy.** With 40,000 or more nodes SCTL's far field is PVFMM, whose gradients lose about 1.5 digits.
  So `SCTLFarField(tol = t)` runs PVFMM with two extra digits, and `SCTLNearQuad` builds SCTL's operator at
  accuracy `t / 100`. PVFMM reaches about 1e-11 at best. Below 40,000 nodes the far field is an exact direct
  sum.
- **Precomputation.** The first use for a given number of digits precomputes PVFMM's translation operators
  and caches them (see `SCTL.fmm_cache_dir()`). This takes seconds for these Laplace kernels. Before starting
  many parallel jobs, run one small solve first.
- **Threads.** SCTL uses OpenMP (`OMP_NUM_THREADS`). While SCTL runs, Julia's BLAS is limited to one thread.
  Krylov's vector operations are also faster with `BLAS.set_num_threads(1)` on many cores. On 96 cores the
  SCTL solve of the 288,256-node box took 0.6 s that way, against 7.3 s with 96 BLAS threads.

### Batch mode

[`solve_dielectric_box3d_block`](@ref) and `solve_dielectric_lattice_batch` accept `far` and `near`.
Block GMRES applies the chosen operator to all `K` right-hand sides of an iteration:

```julia
sigma, stats = solve_dielectric_box3d_block(interface, vss; rtol = 1e-8,
    screen_boxes = boxes, screen_epses = epses, screen_eps_out = eps_out,
    far = SCTLFarField(tol = 1e-10), near = GCQNearQuad(quad_tol = 1e-10))
```

The box meshers return Gauss–Legendre `TensorPanel` interfaces. Their default block solve uses SCTL's far field
at `fmm_tol` and `GCQNearQuad(quad_tol = up_tol)`. SCTL's FMM evaluates the `K` densities one after another on
the same octree. In a [lattice campaign](campaign.md), `[backend]` may specify `far = "sctl"` (see
[`campaign_backend`](@ref)). Remove legacy `near` and `potential` keys from campaign TOML files.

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
pair (as `dt_node_rule_block` below), pairs with it safely; a far evaluator of your own that skips other pairs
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

### Building a near quadrature on SCTL's pieces

SCTL.jl exposes the steps of its own near correction as Julia data (see its manual page "Near-field pieces"). In
DielectricBIE they are available as follows:

- [`SCTLNearCorrection`](@ref)`(tol = …)` is SCTL's complete correction as a sparse `C`, usable with either far field.
- [`sctl_near_list`](@ref)`(interface; tol, radius)` is SCTL's classification alone: which interface nodes are
  near which panel. It works for any panel type when you pass the radii.
- [`dt_node_rule_block`](@ref)`(interface, k, targets)` is the node-rule block that a correction subtracts.

So a quadrature written in Julia only has to produce the accurate rows. This example uses SCTL's classification
with a dense composite Gauss rule for the rows: 4 × 4 squares of 24 × 24 points on each panel, times the panel's
Lagrange basis, so that the rows act on nodal values. That is accurate for targets at least one node offset from
the panel, as are the targets of a box off the panel's plane. Targets in the panel's plane keep the node rule,
since `Dᵀ` vanishes there:

```julia
using DielectricBIE, SCTL                    # SCTL's functions are called directly here
import DielectricBIE as BI
using LinearAlgebra

interface = single_dielectric_box3d(1.0, 1.0, 1.0, 4, 0.5, 4.0, 1.0, Float64)
nl = sctl_near_list(interface; tol = 1e-10)              # SCTL's near test
X, Nrm = BI._interface_targets_normals(interface)
owner = reduce(vcat, [fill(k, BI.num_points(p)) for (k, p) in enumerate(interface.panels)])

coplanar(p, q) = abs(dot(p.normal, q.normal)) > 1 - 1e-12 && abs(dot(p.normal, q.points[1] .- p.points[1])) < 1e-12

# Dᵀ rows of panel p at targets Xt with normals Nt (3 × m): your quadrature goes here
function dense_rows(p, Xt, Nt; m = 4, q = 24)
    a, b, c, d = p.corners
    cc = (a .+ b .+ c .+ d) ./ 4; bma = b .- a; dma = d .- a
    g, w = BI.gausslegendre(q)
    us = [(-1 + (2s - 1 + g[i]) / m, w[i] / m) for s in 1:m for i in 1:q]   # composite rule on [-1, 1]
    B = zeros(size(Xt, 2), p.n_quad^2)
    for (u, wu) in us, (v, wv) in us
        ℓ = kron(BI.barycentric_row(p.gl_xs, p.bary_weights, u), BI.barycentric_row(p.gl_xs, p.bary_weights, v))
        y = cc .+ bma .* (u / 2) .+ dma .* (v / 2)
        for t in axes(Xt, 2)
            r = Xt[:, t] .- y
            B[t, :] .+= wu * wv * norm(bma) * norm(dma) / 4 * dot(Nt[:, t], r) / (4π * norm(r)^3) .* ℓ
        end
    end
    return B
end

accurate = map(eachindex(interface.panels)) do k
    p = interface.panels[k]
    ts = SCTL.near_targets(nl, k)
    B = dt_node_rule_block(interface, k, ts)               # start from the node rule
    for k2 in unique(owner[ts])
        coplanar(p, interface.panels[k2]) && continue      # Dᵀ = 0 in the panel's plane
        rows = findall(t -> owner[t] == k2, ts)
        B[rows, :] = dense_rows(p, X[:, ts[rows]], Nrm[:, ts[rows]])
    end
    B
end
plain = [dt_node_rule_block(interface, k, SCTL.near_targets(nl, k)) for k in eachindex(interface.panels)]
C = SCTL.assemble_near_correction(nl, accurate, [BI.num_points(p) for p in interface.panels]; subtract = plain)

A = dielectric_operator(interface; far = SCTLFarField(tol = 1e-12), near = C)
```

On this box, `A` agrees with `near = SCTLNearCorrection(tol = 1e-12)` to 1e-13. That comparison is part of the
tests and is a quick check of a new rule. For panels that are not `FlatPanel`s, give the radii:
`sctl_near_list(interface; radius = r)`, with one radius per node or one for all.

### SCTL's quadrature for Gauss–Legendre panels

The Gauss–Legendre × Gauss–Legendre panels ([`is_gl_panel`](@ref)) of `FlatPanel` interfaces get their near and self
corrections from SCTL: [`SCTLNearCorrection`](@ref) calls [`sctl_gl_corrections`](@ref)`(interface, panels; tol)`,
and the single-layer potential [`sctl_gl_potential_corrections`](@ref) ([`SCTLPotential`](@ref) uses SCTL's elements
alike). So do the Gauss–Legendre panels of `CurvedPanel` interfaces under `GCQNearQuad`'s `admission = :tensor`. On a
`TensorPanel` interface every panel is [`GCQNearQuad`](@ref)'s and [`GCQPotential`](@ref)'s product integration, the
Gauss–Legendre ones too (their single-layer self rows: the Duffy rectangle in the node's cell plus the traversal of
the rest; SCTL's self rows were exact for smooth densities but off by up to 1e-2 of a row on the cardinal functions),
and the SCTL routines refuse it with an `ArgumentError`.

Each panel is one SCTL element over its parameter square:
- **Elements.** When the panel's node count per direction is one of SCTL's orders 4, 8, 12, 16 or 20, the element
  is the panel itself. Otherwise, for a `FlatPanel` only, it is a proxy element of the next
  order, with the density interpolated from the panel's nodes (exact for its polynomial); a target is near the
  panel within the near radius of the panel's own node rule. A `CurvedPanel` needs the same SCTL order in u and v
  (4, 8, 12, 16 or 20 nodes per direction): any other count is an `ArgumentError`.
- **Self rows.** When the element is the panel, the panel's own nodes are passed to SCTL with the element nodes'
  exact coordinates, so they get SCTL's Duffy rule (the singular self rows), not a one-sided near-singular limit. A
  proxy element has no self rows at the panel's nodes (`Dᵀ` vanishes there on a flat panel): the single-layer
  potential at such a node is an `ArgumentError`.
- **Curved panels.** A curved panel's element is SCTL's interpolant of its map at the element's order, so the
  accuracy also depends on the panel's size and order: on the unit sphere with 40 panels `Dᵀ1` is off by 2e-4 at
  8 nodes per direction, 5e-9 at 16 and 9e-12 at 20.
- **Aspect ratio.** SCTL's rule on one element is accurate for moderate aspect ratios only. The meshers split GL
  panels to aspect ratio at most [`GL_MAX_ASPECT`](@ref) = 4 ([`panel_aspect`](@ref)), and the near quadrature
  refuses a larger one with an `ArgumentError` naming the panel ([`check_gl_aspect`](@ref)). GCQ panels have no
  such limit.

```julia
C = sctl_gl_corrections(flat_interface, eachindex(flat_interface.panels); tol = 1e-12) # Existing FlatPanel interface
```

A quadrature that can compute only some panels' columns can implement
`near_corrections(q, interface, sources)`, as `GCQNearQuad` does. Otherwise the default computes all columns and
drops the others.

The GCQ solvers take the same keywords:
`solve_dielectric_boxes_gcq(parts, sources; far = SCTLFarField(tol = 1e-12), near = MyGCQ(1e-12))`.

## Flat-faced polyhedra

A closed triangle mesh, for example from an OBJ file, is meshed with `CurvedPanel`s. Each
triangle is split into three quadrilaterals, one per vertex. `CurvedGeometry` finds the junction
of every edge (its sector angles and permittivities) and so the edge's density powers. Each
quadrilateral is then graded `nlev` times toward its vertex, like a face quadrant of
`single_dielectric_box3d_gcq`:
- the panels along an edge get the edge's GCQ rule across it and Gauss–Legendre along it;
- with `corner = :gcq`, the panel at the vertex gets the GCQ rule in both directions.

```julia
V, F = read_obj("model.obj"; snap = [(1 + sqrt(5)) / 2])    # snap six-digit coordinates to exact values
F, vol = orient_outward(V, F)                                 # closed and consistently oriented, outward
patches, quads = polyhedron_patches(V, F; eps_in = 2.0)
itf, rules, powers = polyhedron_mesh(CurvedGeometry(patches), quads; nlev = 2, n_quad = 8, tol = 1e-8,
                                     corner = :gcq)
A = dielectric_operator(itf; far = SCTLFarField(tol = 1e-12))
σ, st = solve_dielectric_box3d_gcq(A, rhs_dielectric_box3d(itf, PointSource((0.1, 0.2, 0.15), 1.0), 2.0), itf)
ev = GCQPotential(admission = :planar, far = :direct, scope = :none, η_gcq = 1.5, max_depth = 80)
u = potential_operator(ev, itf, T) * σ                       # Sσ at the targets T (3 × m)
```

**The default pipeline (study 73).** All in Float64:
1. `polyhedron_mesh` builds its GCQ rules with `grid_tol = tol` (its default): `edge_gcq_rule` refines the graded fine
   grid until every component of the family is interpolated to `tol`, then takes the singular-value rank, the
   pivoted-QR nodes, the weights and the Float64 map P from the node values to the fine grid. (`edge_gcq_rule` alone,
   and the box and curved meshes, keep the bare dyadic grid.)
2. Near rows (the planar configuration of `GCQNearQuad`): P maps the node values to the fine grid, every fine cell carries its local
   polynomial, and the near traversal integrates that basis against the kernel: clusters of the cells at an edge and
   intervals across cells by a moment builder (the kernel interpolated at 18 points, the basis's moments exact),
   parts of one cell by max(16, ⌈(n + 18)/2⌉) Gauss points (n the cell's interpolation points).
3. Single-layer self rows: one Duffy rule over a rectangle in the node's own fine cell (the cell's polynomial there);
   the rest of the panel by the traversal with that rectangle left out.

As a perfect conductor (Dᵀ solve with Q = 1, direct far field, Thomson energy Q²/(4πE)), the unit cube's capacitance
came to −2.7e-15 of the reference at n_quad = 12, nlev = 12 (study 73, with the near rules of that time), and the
octahedron conv(±e_i) to C = 0.72048161272881. The floor is set by n_quad (2.9e-12, 3e-14, ≤ 3e-15 at 8, 10, 12),
not by the edge rules or the self rows (`dielectric_edge_singularity/results/polyhedra3d/73_pec_capacitance_simple`).

**Near quadrature.** `GCQNearQuad()` and `GCQPotential()` resolve to planar admission on a polyhedron mesh,
with `η_gcq = 1.5` and `max_depth = 80` unless set explicitly. The planar builder supports GCQ in both directions. For a flat panel described by a
callable map, pass `admission = :planar, assume_flat = true` to verify the map and use the planar rule.
- Dᵀ vanishes for targets in a panel's plane, so on-surface rows need no singular quadrature.
- A target off the plane gets the exact row of the panel's interpolation space, by adaptive
  refinement over clusters of the GCQ segments and parts of segments.
- Separations come from parameter differences of the panel's bilinear map, and a node beside an
  edge is placed by its own panel's parameters, so its distance from the edge is exact however
  small (nodes come within ~1e-7 of the panel size of a GCQ edge).
- Rows are shared between congruent pairs (`reuse = true`): pairs whose inputs are equal bit for bit in a
  canonical frame (a signed permutation of the axes), or rotated pairs at least 1e-2 panel diameters apart whose
  inputs agree to rounding, whose traversals provably take the same leaves (the representative's walk records how
  far each of its decisions was from its threshold), and whose computed rows a rigorous bound keeps within 1e-12 of
  the row's absolute term sum Σ|terms| (the kernel, the Dᵀ numerator, the Jacobian, and the rounding of both rows),
  within a floating-point range that excludes overflow, so a symmetric polyhedron costs about one symmetry orbit.

**One rule.** Every near row integrates the panel's interpolation space, not only the densities of the GCQ family:
cardinal rows, densities of the family and random densities of the span alike (the package tests assert 1e-13 of
the row against independent references). A box is a leaf for the targets `η_leaf` box diameters away (or
`max_depth` halvings deep). An endpoint cluster [0, s_k] of a GCQ direction and an interval across fine cells take
the moment builder; a part of one cell takes max(16, ⌈(n + 18)/2⌉) Gauss points, n the cell's interpolation points
(Gauss–Jacobi for the weight s^p at the edge), with the cell's Lagrange basis (12 points left up to ~1e-11 of a
cardinal row of a 12-node Gauss–Legendre cell at the admission distance).

**Migrating planar calls.** Use `GCQNearQuad(admission = :planar, assume_flat = true, η_gcq = η,
reuse = symmetry, η_leaf = η_leaf, max_depth = max_depth, verbose = verbose)` in place of
`PlanarProductNearQuad`. Its defaults were `η = 1.5`, `η_leaf = 1.0`, `max_depth = 80` and `symmetry = true`.
The retired `endpoint_rule`, `self`, `split` and `duffy` keywords raise an `ArgumentError` that describes the builder’s quadrature rule.

Replace `planar_slp_corrections(itf; q)` with `near_corrections(q, itf; kernel = :sl)` at the interface nodes.
For `planar_slp_potential`, apply the following evaluator to the targets `T` with
`potential_operator(ev, itf, T) * σ`:

```julia
ev = GCQPotential(admission = :planar, assume_flat = true, scope = :none, far = :direct,
                  η_gcq = 1.5, max_depth = 80, reuse = false)
```

`assume_flat = true` allows a verified flat callable map. Use `far = SCTLFarField(tol = fmm_tol)` for the old
`far = :fmm`. The deprecated wrapper still honors `chunk` as a batch bound of at most 64 targets.

**On the surface.** For `planar_slp_nodes`, use `scope = :all` at the interface's nodes and enable reuse by default.

```julia
X, _ = BI._node_coords(itf)
ev = GCQPotential(admission = :planar, assume_flat = true, scope = :all, far = :direct,
                  η_gcq = 1.5, max_depth = 80, reuse = true)
u = potential_operator(ev, itf, X) * σ
E = dot(BI.all_weights(itf) .* σ, u)                          # ∫σ Sσ for the Thomson energy
```

With a custom translated `q`, pass its `quad_tol`, `η_gcq`, `gcq_far`, `η_leaf`, `max_depth` and `verbose`
to the evaluator. Use `reuse = q.reuse` at the nodes and `reuse = false` for arbitrary probes.

A node's own panel is integrated by one sinh-mapped Duffy rule over a rectangle in the node's own fine cell (the
cell's shorter side whole, along the longer an interval as long, centred on the node), where the density is one
polynomial, and by the traversal elsewhere with that rectangle left out: exact for every density of the span. A node
in the weighted segment at a GCQ edge has no self row (no rule's node lies there).

The planar `GCQPotential` accepts on-surface targets inside a panel, along a shared side or at a vertex. The
traversal places the target on each nearby panel by its projection and halves the boxes around it up to
`max_depth` times. At depth 80 the remaining tail with a GCQ edge factor s^p scales as (2^-80)^(1 + p). A target that falls on a leaf's
quadrature point is an error, not a skipped term.

On the small stellated dodecahedron (ε = 2, all 90 edges at 116.57°/243.43°), GCQ × GCQ corners
take ∫σ to a relative error of 2e-11 at N = 417k. GL × GL corners stall near 1e-5. As a perfect
conductor, its capacitance from the energy Q²/(4πE) self-converges to about 5e-13. The potential
at its centre gives about 5e-11.

**Three tolerances (and `ninterp`).** A GCQ rule has three separate accuracies.
- **Training tolerance (`tol`):** the rank of the weighted SVD and the depth of the dyadic grid. It sets the far-field
  node rule's accuracy on the trained family in a weighted norm. It is not a pointwise bound: the octahedron's
  40-power family (tol 1e-12) represents its own members to only ~1e-11 pointwise.
- **Interpolation accuracy:** how well the near-field density (a polynomial on each fine cell through `P`) follows the
  rule's continuous interpolant. With the default 14 points per dyadic cell, measured against a 128-bit evaluation
  (regularized density, relative to its maximum):
  - ~1e-12 for a one-power family at tol 1e-12;
  - ~2e-11 for the octahedron's family;
  - up to 1e-4 in the last cell [0.5, 1] for a solved corner density, with jumps of 2e-7 at u = 0.5.

  `polyhedron_mesh(...; ninterp = 28)` (or `edge_gcq_rule(...; ninterp)`) samples `P` from the continuous
  interpolant at 28 points per cell. That brings these to ≤ 5e-13 without changing the nodes or weights.
  - Twenty points suffice only for densities in the trained family.
  - The cardinal functions of a 40-power family need ~36 points.
  - Cost: ~9 s per 840-exponent rule to build, and 30–70% more per self row.
  - On the octahedron the solved potentials moved by 5e-11, with no gain in the total charge. The default is unchanged.
- **Integration accuracy:** the quadrature of a row for the chosen representation. It stays at rounding
  (≤ 1e-15 on physical densities) for either interpolation order.

Study 62 has the audit (`dielectric_edge_singularity/results/polyhedra3d/62_gcq_interpolation_audit`).

**Family accuracy (`grid_tol`, `density_tol`).** These options control accuracy on a rule's own
training family f_j(s) = s^q_j (the regularized original components, maximum 1 on [0, 1]). Five separate layers set it:
- **Training grid.** The bare 14-point dyadic cells (`edge_gcq_rule`'s default, `grid_tol = nothing`) resolve the
  octahedron family's components only to 7.5e-5, and even a single-power family's high powers only to ~1e-8.
  `grid_tol = tol` (`polyhedron_mesh`'s default) halves cells until every component resolves to tol (49 cells for the
  conductor cube and octahedron at tol 1e-12). A grid that is not resolved also misjudges the norms of weak singular
  directions (by 800–3400×).
- **Compression rank.** The weighted SVD tolerance is not a pointwise bound. At the singular-value rank, a resolved
  840-component rule reconstructs its family to only ~1e-10.
  - `density_tol` (which sets `grid_tol = density_tol / 10` unless given) takes the smallest rank meeting
    density_tol / 4 in the selected-node range. The gate is met by the rule's own evaluator (Lagrange per fine cell
    through its P, measured on the built rule) and by the retained global model. That rank must also keep a Lebesgue
    constant ≤ `lebesgue_max` (100), a negative share of the regularized weights ≤ `negative_weight_max` (1e-4), and
    stay within the numerical rank.
  - The 840-component family takes rank 34 instead of 28 (1.2e-13). The ranks in between often carry
    sign-alternating weights (shares of 1e-3 to 3e-2) or Lebesgue constants near 200.
  - `gcq_certificate(rule)` holds the record: certified or not, the evaluator and model errors, the limits and a
    per-rank trace.
  - Uncertified domains are reported, not certified: all positive cells, including below the first node (7e-12);
    and the terminal element, where the evaluator's polynomial misses s^q pointwise by 1e-5 to 1e-2, as for the
    default rules.
- **Map precision.** At these ranks the Float64 FV/S map misses cardinal directions (nodal identity error 4e-2), so
  `density_tol` rules sample P in 128-bit arithmetic: ~9 s for an 840-exponent rule. A stable nodal solve, cond(U_selected)
  ~10, does not make the Float64 basis construction accurate.
- **Local order:** `ninterp`, as above.
- **Endpoint integrals:** checked by integrals, not pointwise.
  - Near and self single-layer integrals of exact family products improve from ~1e-11 (self rows beside a fine
    boundary: 6e-7) to ≤ 4e-14.
  - Dᵀ just above an edge (d = 1e-6), relative to max|σ| ∫|K|, improves from 9e-11 to ≤ 1.3e-13 on family powers.
  - σ = 1 (regularized s^-p) is the exception: the terminal element leaves 3.9e-12 with the `:moment` endpoint in
    both variants, and 8.7e-13 with `:gcq` on the improved rules (5e-14 on the defaults).

A solved corner density is a useful stability test, but not an exact-family test. Its model error (vertex behaviour
is not a tensor of edge families) can exceed every layer above.

End to end, the options did not pay on the tested meshes (study 67: the octahedron at ε = 2 and 10, a cube at ε = 10):
- 33–38% more unknowns;
- +1 to +3 GMRES iterations;
- no consistent change in total charge (from 22% better to 2.5× worse);
- a worse achievable residual of the assembled operator, by 10× to 320×.

The residual floor does not depend on the FMM tolerance (1e-13 and 1e-15 give the same result). Within each
configuration it is proportional to the near-correction norm ‖C‖_F, which grows as the higher-rank nodes approach the
edge. With `floor = 2.5e-7`, ‖C‖_F and the residual fall, but the octahedron rules are then not certified and the
charge does not improve. The defaults are unchanged.
(`dielectric_edge_singularity/results/polyhedra3d/67_gcq_family_accuracy`.)

## Potentials off the surface

Potentials at points off the interface are needed for `evaluate_batch_potential`, `four_index_matrix` and a
campaign's eval phase. They are computed by a [`PotentialEvaluator`](@ref) through
[`potential_operator`](@ref)`(ev, interface, targets)`:

- **[`SCTLPotential`](@ref)`(tol = …)`**, the `FlatPanel` default (with `tol = lhs_tol`), is SCTL's
  `BoundaryIntegralOp` for the single layer with the targets set:
  1. a near test per node (the Bernstein radius at `tol`);
  2. for each near target, the panel split at the target's closest point and refined dyadically toward it;
  3. PVFMM for the far field, with the octree built once for all densities.

  It accepts Gauss–Legendre × Gauss–Legendre `FlatPanel` and `CurvedPanel` interfaces ([`is_gl_panel`](@ref)).
  A panel whose node count is not one of SCTL's orders is a proxy element of the next order, as above. A target on
  a node of a panel that is its own element (4, 8, 12, 16 or 20 nodes per direction) gets SCTL's Duffy self row.
- **[`GCQPotential`](@ref)`(quad_tol = …)`** is the evaluator for GCQ (`TensorPanel` and `CurvedPanel`) interfaces,
  off and on the surface. On `TensorPanel` interfaces, both batch helpers default to
  `GCQPotential(quad_tol = lhs_tol, far = SCTLFarField(tol = lhs_tol))`. It evaluates the node rule by SCTL's
  PVFMM (default) or the direct sum (`far = :direct`) under the same pair decision as its near corrections.
  The default `admission = :auto` selects `:tensor` on TensorPanels and `:planar` on polyhedron meshes.
  Both routes use the shared builder's rows for the single layer and Dᵀ (a target
  on a node gets the Duffy self row of its panel, and a target elsewhere on a `TensorPanel` gets the Duffy row at
  its foot). In the curved path, [`DielectricBIE.gcq_curved_row`](@ref) evaluates targets on a panel at their
  parameters (and SCTL's corrections for their GL×GL panels). On the shared builder, snapping and ownership
  are batch-independent. With `reuse = true`, adding or reordering targets can change the near correction
  within the certified reuse bound. In correction mode, the far sum and correction cancel a close node's
  contribution ~wσ/δ (δ the distance) to about 40 eps of the node's term. The direct sum and SCTL with
  `SCTL.has_feature(:EXACT_NEAR)` use the original coordinates. Other SCTL builds sum close sources directly by default.

For [`potential_tensor`](@ref), use `GCQPotential(far = :direct, scope = :gl, summation = :replace)` with
`potential_operator(ev, itf, X) * σ`. Pass the targets as a 3 × Nt matrix and forward any custom `quad_tol`,
`η_gcq` or `gcq_far`. Replacement mode uses the integrated rows of near panels and keeps their node terms
out of the sum. `scope = :gl` keeps the GL-only snapping.

```julia
using DielectricBIE

screening = (; screen_boxes = boxes, screen_epses = epses, screen_eps_out = eps_out)
Φ = evaluate_batch_potential(interface, Σ, sources, targets; screening..., lhs_tol = 1e-8, volume_tol = 1e-8)
V = four_index_matrix(interface, sources, Σ; screening..., lhs_tol = 1e-8, volume_tol = 1e-8,
                      potential = GCQPotential(quad_tol = 1e-10)) # TensorPanel box interface
```

A campaign's eval phase builds a `GCQPotential` with SCTL's far field, both at `lhs_tol` (see [`campaign_potential`](@ref)).

`SCTLPotential` replaced an evaluator that corrected the FMM by adaptive cubature for targets within
`5 × (panel size) / n_quad` of a panel's center. Here is a comparison on a box of 80,896 nodes (`n_quad = 8`,
`l_ec = 0.05`), with 1.1 million targets: a cloud around the box, plus 100,000 points between 1e-4 and 1e-1 from the
surface. The run used 32 threads at tolerance 1e-8. Errors are against a tight adaptive cubature over every panel.

| evaluator | setup | per density | max error (cloud) | max error (closest 20 targets) |
|:--|:--|:--|:--|:--|
| HCubature-corrected FMM (removed) | 10.1 s | 6.5 s | 7e-10 | 8e-4 |
| `SCTLPotential` | 1.0 s | 0.14 s | 8e-12 | 2e-12 |

The removed evaluator's correction radius was measured from panel centers and didn't depend on the tolerance:
targets close to the surface near panel edges or corners got no correction (the 8e-4 above), and interfaces with
large panels relative to `n_quad` could be wrong even far from the surface (5e-4 at the grid points of the coarse
24-panel box in the tests).

## Visualization

Plotting helpers (`viz_2d`, `viz_3d`, `viz_3d_surface`, `viz_3d_interface_solution`,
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
