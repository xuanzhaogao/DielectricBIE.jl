"""
    _curved_moments(r::TensorRule1D, a::Float64, b::Float64, Q::Int) -> Matrix{Float64}

Integrate each density basis function of `r` against the `Q` Gauss–Legendre
Lagrange polynomials on `[a, b]`. Rows index box nodes and columns index `r.x`.
"""
function _curved_moments(r::TensorRule1D, a::Float64, b::Float64, Q::Int)
    qz, qw = gausslegendre(Q)
    qbw = gl_barycentric_weights(qz, qw)
    nz = length(r.z0)
    m = cld(nz + Q, 2) + 4
    tz, tw = gausslegendre(m)
    M = zeros(Q, length(r.x))
    for (k, (sa, sb)) in enumerate(r.segs)
        s0, s1 = max(a, sa), min(b, sb)
        s0 < s1 || continue
        half_width = (s1 - s0) / 2
        jacobi = s0 == 0 && r.pw != 0
        z, w = jacobi ? gaussjacobi(m, 0.0, r.pw) : (tz, tw)
        offsets = half_width .* (1 .+ z)
        weights = (jacobi ? half_width^(r.pw + 1) : half_width) .* w
        if !jacobi && r.pw != 0
            weights .*= (s0 .+ offsets) .^ r.pw
        end

        # Map directly between reference intervals to preserve the local offsets on small pieces.
        box_points = 2 .* ((s0 - a) .+ offsets) ./ (b - a) .- 1
        fine_points = 2 .* ((s0 - sa) .+ offsets) ./ (sb - sa) .- 1
        L_box = _tensor_lagrange_mat(qz, qbw, box_points)
        L_fine = _tensor_lagrange_mat(r.z0, r.bw, fine_points)
        L_box .*= transpose(weights)
        rows = ((k - 1) * nz + 1):(k * nz)
        mul!(M, L_box * transpose(L_fine), view(r.P, rows, :), 1.0, 1.0)
    end
    return M
end
