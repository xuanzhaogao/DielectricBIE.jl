# Each parity of a two-sector wedge has a scalar equation
# g(z, μ) = sin(πz) - μ sin(bz), b = π - angle, μ = ±λ.
# Evaluating det(M - I) instead loses precision exponentially in |Im z|.
function _wedge_step(z, b, μ, dμ, μnext, dt)
    s, c = sincos(b * z)
    tangent = dμ * s / (π * cospi(z) - μ * b * c)
    p = z + dt * tangent
    abs(p - z) <= 0.25 || return nothing
    for _ in 1:12
        s, c = sincos(b * p)
        u, v = sincospi(p)
        h = (u - μnext * s) / (π * v - μnext * b * c)
        p -= h
        abs(p - z) <= 0.25 || return nothing
        abs(h) <= 8eps(Float64) * max(1, abs(p)) && return p
    end
    return nothing
end

# Continue the whole set together, including the fixed track z = 0. Reject
# steps that let two starting integers converge to the same Newton root.
function _wedge_tracks(b, λ, n, θ)
    roots = ComplexF64.(-n:n)
    trial = similar(roots)
    t, dt = 0.0, 0.125
    while t < 1
        tn = min(1.0, t + dt)
        phase = λ * cis(θ * (1 - t))
        μ, dμ = t * phase, (1 - im * θ * t) * phase
        μnext = tn * λ * cis(θ * (1 - tn))
        ok = true
        for i in eachindex(roots)
            p = _wedge_step(roots[i], b, μ, dμ, μnext, tn - t)
            if p === nothing || any(j -> abs(trial[j] - p) < 1e-6, 1:i-1)
                ok = false
                break
            end
            trial[i] = p
        end
        if ok
            roots, trial = trial, roots
            t = tn
            dt = min(0.125, 2dt)
        else
            dt /= 2
            dt >= 1e-13 || return nothing
        end
    end
    return roots
end

# Bound the initial spacing as well as the observed phase and modulus
# changes. A long step can alias a whole rotation into a small phase change.
function _wedge_phase(g, z, w, u, v, depth = 0)
    isfinite(u) && isfinite(v) && !iszero(u) && !iszero(v) ||
        throw(ArgumentError("unresolved wedge root contour"))
    ratio = v / u
    φ = angle(ratio)
    if abs(w - z) <= 1/16 && abs(φ) <= π/8 && 0.25 <= abs(ratio) <= 4
        return φ
    end
    depth < 48 || throw(ArgumentError("wedge root too close to count contour"))
    m = (z + w) / 2
    h = g(m)
    return _wedge_phase(g, z, m, u, h, depth + 1) + _wedge_phase(g, m, w, h, v, depth + 1)
end

function _wedge_count(b, μ, x0, right, Y)
    g(z) = sinpi(z) - μ * sin(b * z)
    corners = (x0 - im*Y, right - im*Y, right + im*Y, x0 + im*Y, x0 - im*Y)
    phase = 0.0
    for i in 1:4
        z, w = corners[i], corners[i+1]
        phase += _wedge_phase(g, z, w, g(z), g(w))
    end
    return round(Int, phase / (2π))
end

function _wedge_roots(b, μ, gmax, x0, Y)
    roots = _wedge_tracks(b, μ, ceil(Int, gmax) + 2, 0.0)
    # Detour around a collision on the straight path in the contrast plane.
    if roots === nothing
        roots = _wedge_tracks(b, μ, ceil(Int, gmax) + 2, 0.3)
    end
    roots === nothing && throw(ArgumentError("could not separate wedge root tracks"))
    _wedge_axis_check(roots, x0)
    # At a common zero of both sines, rounding b can move both parity
    # tracks just beyond an inclusive integer cutoff. Restore that integer.
    for i in eachindex(roots)
        n = round(real(roots[i]))
        if abs(roots[i] - n) <= 8eps(n) && abs(sin(b * n)) <= 8eps(π * n)
            roots[i] = n
        end
    end
    # Shift the counting edge past gmax, which can itself be a root.
    for δ in 0.25:0.01:0.49
        right = gmax + δ
        any(z -> abs(real(z) - right) <= 1e-3, roots) && continue
        expected = _wedge_count(b, μ, x0, right, Y)
        found = count(z -> x0 <= real(z) <= right && abs(imag(z)) <= Y, roots)
        found == expected || throw(ArgumentError("wedge continuation found $found roots, contour counted $expected"))
        return roots
    end
    throw(ArgumentError("could not place wedge root count contour"))
end

function _wedge_axis_check(roots, x0)
    any(z -> !iszero(z) && abs(real(z)) < x0, roots) &&
        throw(ArgumentError("wedge root too close to the imaginary axis (loss too small, x0 = $x0)"))
end

"""
    edge_density_powers_complex(eps_in, eps_out; angle=π/2, gmax=20.0, x0=1e-3)

Distinct density powers γ - 1 with 0 < Re γ ≤ gmax for a two-sector
dielectric wedge. The opening of the interior sector is `angle`. Returns
a vector of ComplexF64 sorted by real part, then imaginary part.

Both permittivities must be finite and nonzero. Equal or complementary
media, the lossless plasmonic band (including its endpoints), and nonzero
roots with |Re γ| < x0 are rejected. General openings use continuation
checked by a contour count and throw if the roots cannot be resolved.
"""
function edge_density_powers_complex(eps_in::Number, eps_out::Number;
                                     angle::Real = π/2, gmax::Real = 20.0, x0::Real = 1e-3)
    ei, eo = ComplexF64(eps_in), ComplexF64(eps_out)
    a, gm, xmin = Float64(angle), Float64(gmax), Float64(x0)
    0 < a < 2π || throw(ArgumentError("angle must be in (0, 2π)"))
    isfinite(gm) && gm > 0 && 0 < xmin < 1 || throw(ArgumentError("need finite gmax > 0 and 0 < x0 < 1"))
    all(e -> isfinite(e) && !iszero(e), (ei, eo)) ||
        throw(ArgumentError("permittivities must be finite and nonzero"))
    ei != eo && ei != -eo || throw(ArgumentError("equal or complementary permittivities"))
    λ = (ei - eo) / (ei + eo)
    b = π - a
    # Allow for rounding in λ at an endpoint (e.g. eps_in = -1/3).
    isreal(λ) && abs(λ) * abs(b) >= π - 4eps(Float64(π)) &&
        throw(ArgumentError("lossless plasmonic band or endpoint"))
    roots = ComplexF64[]
    if abs(a - π/2) <= 1e-15 || abs(a - 3π/2) <= 1e-15
        q = 2 / π * asin((b > 0 ? λ : -λ) / 2)
        real(q) < 0 && (q = -q)
        for m in 0:ceil(Int, gm / 2)
            push!(roots, 2m + 1 - q, 2m + 1 + q, 2m + 2)
        end
        _wedge_axis_check(roots, xmin)
    else
        Y = log(max(abs(λ), 1.0)) / min(a, 2π - a) + 2
        for μ in (λ, -λ)
            append!(roots, _wedge_roots(b, μ, gm, xmin, Y))
        end
    end
    filter!(z -> 0 < real(z) <= gm, roots)
    sort!(roots; by = z -> (real(z), imag(z)))
    distinct = ComplexF64[]
    for z in roots
        any(w -> abs(z - w) <= 1e-9 * max(1, abs(z)), distinct) || push!(distinct, z)
    end
    return distinct .- 1
end
