struct _CurvedMomentWS
    qz::Vector{Float64}
    qbw::Vector{Float64}
    gl::Tuple{Vector{Float64}, Vector{Float64}}
    gj::Tuple{Vector{Float64}, Vector{Float64}}
    L_box::Matrix{Float64}
    L_fine::Matrix{Float64}
    piece::Matrix{Float64}
end

function _CurvedMomentWS(r::TensorRule1D, qz, qbw)
    Q, nz = length(qz), length(r.z0)
    # The product has degree nz + Q − 2, with four extra points to resolve a smooth weight away from the edge.
    m = cld(nz + Q, 2) + 4
    gl = gausslegendre(m)
    gj = iszero(r.pw) ? gl : gaussjacobi(m, 0.0, r.pw)
    return _CurvedMomentWS(qz, qbw, gl, gj, zeros(Q, m), zeros(nz, m), zeros(Q, nz))
end

"""
    _curved_moments(r::TensorRule1D, a::Float64, b::Float64, Q::Int) -> Matrix{Float64}

Integrate each density basis function of `r` against the `Q` Gauss–Legendre
Lagrange polynomials on `[a, b]`. Rows index box nodes and columns index `r.x`.
"""
function _curved_moments(r::TensorRule1D, a::Float64, b::Float64, Q::Int)
    qz, qw = gausslegendre(Q)
    return _curved_moments(r, a, b, _CurvedMomentWS(r, qz, gl_barycentric_weights(qz, qw)))
end

function _curved_moments(r::TensorRule1D, a::Float64, b::Float64, ws::_CurvedMomentWS)
    M = zeros(length(ws.qz), length(r.x))
    nz = length(r.z0)
    L_box, L_fine = ws.L_box, ws.L_fine
    for (k, (sa, sb)) in enumerate(r.segs)
        s0, s1 = max(a, sa), min(b, sb)
        s0 < s1 || continue
        half_width = (s1 - s0) / 2
        jacobi = s0 == 0 && r.pw != 0
        z, w = jacobi ? ws.gj : ws.gl
        scale = jacobi ? half_width^(r.pw + 1) : half_width
        for j in eachindex(z)
            offset = half_width * (1 + z[j])
            weight = scale * w[j]
            if !jacobi && r.pw != 0
                weight *= (s0 + offset)^r.pw
            end
            # Preserve local offsets when mapping to the box and fine segment.
            box_point = 2 * ((s0 - a) + offset) / (b - a) - 1
            fine_point = 2 * ((s0 - sa) + offset) / (sb - sa) - 1
            box_basis = view(L_box, :, j)
            fine_basis = view(L_fine, :, j)
            _barycentric!(box_basis, ws.qz, ws.qbw, box_point)
            _barycentric!(fine_basis, r.z0, r.bw, fine_point)
            box_basis .= (box_basis ./ sum(box_basis)) .* weight
            fine_basis ./= sum(fine_basis)
        end
        rows = ((k - 1) * nz + 1):(k * nz)
        mul!(ws.piece, L_box, transpose(L_fine))
        mul!(M, ws.piece, view(r.P, rows, :), 1.0, 1.0)
    end
    return M
end
