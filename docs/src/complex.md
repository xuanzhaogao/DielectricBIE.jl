```@meta
CurrentModule = DielectricBIE
```

# Complex permittivity

For a lossy dielectric, the edge density can oscillate as a function of log distance
to the edge. [`edge_density_powers_complex`](@ref) finds the powers for a two-sector
wedge. Option R, implemented by [`complex_edge_gcq_rule`](@ref), integrates the real
and imaginary parts of the power functions with one real quadrature rule.
The geometry, weights and near corrections stay real. The operator applies them
to both parts of the density and adds a complex diagonal.

## Unit cube in a uniform field

Compute the dipole along the applied field for a unit cube in vacuum at
ε = −6 + 0.3i. The incident potential is −z, so the right-hand side is −n_z.
Each face has four quadrants, each parametrized from a vertex towards the centre.

```julia
using DielectricBIE

function cube_quadrants()
    x, y, z = (0.5, 0., 0.), (0., 0.5, 0.), (0., 0., 0.5)
    quads = DielectricBIE.BilinearQuad[]
    for (n, u, v) in ((x, y, z), (y, z, x), (z, x, y))
        for s in (-1, 1), t in (-1, 1), r in (-1, 1)
            c = s .* n .+ t .* u .+ r .* v
            a, b = -t .* u, -r .* v
            if t * r != s
                a, b = b, a  # outward normal
            end
            push!(quads, DielectricBIE.BilinearQuad(c, a, b, (0., 0., 0.)))
        end
    end
    return quads
end

ε = -6 + 0.3im
quads = cube_quadrants()
patches = [SurfacePatch(q; eps_in = 2.0, eps_out = 1.0) for q in quads]
powers = edge_density_powers_complex(ε, 1.0)  # every edge has opening π/2
itf, _, _ = polyhedron_mesh(CurvedGeometry(patches), quads;
    edge_powers = c -> powers, corner = :gcq, nlev = 1, n_quad = 6, tol = 1e-8)
np = length(itf.panels)
A = complex_dielectric_operator(itf, fill(ε, np), ones(np);
                                far = SCTLFarField(tol = 1e-12))
rhs = [-n[3] for p in itf.panels for n in p.normals]
σ, stats = solve_complex_dielectric(A, rhs, itf)
@assert stats.solved && stats.wres <= 1e-11
z = [x[3] for p in itf.panels for x in p.points]
αzz = sum(z .* DielectricBIE.all_weights(itf) .* σ)
```

On this coarse mesh, expect αzz ≈ 11.4191 + 1.6668i.

The real values 2 and 1 label the sectors for geometry construction. Supply the
physical permittivities to the power finder and to [`complex_dielectric_operator`](@ref)
in panel order. For other polyhedra, pass the interior opening in radians as
`angle` for each edge. With the same labels, the opening is
`c.angles[only(findall(==(2.0), c.eps))]` in the [`polyhedron_mesh`](@ref) callback.

See [Polyhedra](polyhedra.md) for mesh construction and grading. The mesh
keywords `qmax` and `gmax` apply only where the callback returns `nothing`.
For supplied powers the mesher uses the complex rule's default shifts 0 through 20.

## Checking accuracy

- [`solve_complex_dielectric`](@ref) uses charge scaling and full GMRES by default.
  Check both the solver flag and the recomputed weighted residual. The dipole
  uses signed weights. Small weighted residuals can coexist with large pointwise errors.
- The example is coarse. Option R resolves the edge powers. Vertices rely on dyadic
  grading with products of two edge rules on the corner panels. Increase `nlev` and
  compare successive dipoles before quoting digits. At low loss even a well-resolved
  edge can meet a strongly singular vertex.
- The maximum dyadic depth is **K ≤ 1000**. Near ε = −1 at a right angle and
  `tol = 1e-12`, the approximate requirement is **Im ε ≳ 0.068 |Re ε + 1|** for
  positive loss. This estimates the depth limit alone. Use
  [`complex_gcq_diagnostics`](@ref) on the rule and original powers to check the
  quadrature. A small member error can coincide with large Lebesgue constants,
  especially below the smallest node. Exactly complementary media and lossless in-band edges are excluded.
