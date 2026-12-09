```@meta
CurrentModule = DielectricBIE
```

# API reference

Use [`GCQNearQuad`](@ref) with [`dielectric_operator`](@ref) or [`near_corrections`](@ref) for near-field
corrections, and [`GCQPotential`](@ref) with [`potential_operator`](@ref) for single-layer evaluation.
[`default_far_field`](@ref) returns [`SCTLFarField`](@ref), the supplied far-field backend.
See [Deprecated wrappers](@ref) for replacements and [Removed APIs](@ref) for migration notes.

```@index
```

```@autodocs
Modules = [DielectricBIE]
```

## Internals: truncated-kernel method

`DielectricBIE.TKM3D` evaluates the free-space Laplace potential of volume sources
with a truncated-kernel spectral method. It is used internally by the volume-source
right-hand sides and by [`PrecomputedVolumeField`](@ref).

```@autodocs
Modules = [DielectricBIE.TKM3D]
```
