function laplace3d_pot(src::NTuple{3, T}, trg::NTuple{3, T}) where T
    r2 = sum((src .- trg).^2)
    r = sqrt(r2)
    inv_r = one(T) / r

    return inv_r / 4π
end

function laplace3d_grad(src::NTuple{3, T}, trg::NTuple{3, T}, norm::NTuple{3, T}) where T
    r2 = sum((src .- trg).^2)
    r = sqrt(r2)
    inv_r = one(T) / r

    return dot(norm, inv_r^3 .* (trg .- src))  / 4π
end

# direct evaluation of S, D and DT
function laplace3d_S(interface::DielectricInterface{P, T}) where {P <: AbstractPanel, T}
    n_points = num_points(interface)
    S = zeros(T, n_points, n_points)
    for (i, pointi) in enumerate(eachpoint(interface))
        for (j, pointj) in enumerate(eachpoint(interface))
            i == j && continue
            @inbounds S[i, j] = laplace3d_pot(pointj.panel_point.point, pointi.panel_point.point) * pointj.panel_point.weight
        end
    end
    return S
end

function laplace3d_DT(interface::DielectricInterface{P, T}) where {P <: AbstractPanel, T}
    n_points = num_points(interface)
    DT = zeros(T, n_points, n_points)
    for (i, pointi) in enumerate(eachpoint(interface))
        for (j, pointj) in enumerate(eachpoint(interface))
            i == j && continue
            @inbounds DT[i, j] = laplace3d_grad(pointj.panel_point.point, pointi.panel_point.point, pointi.panel_point.normal) * pointj.panel_point.weight
        end
    end
    return DT
end

function laplace3d_D(interface::DielectricInterface{P, T}) where {P <: AbstractPanel, T}
    n_points = num_points(interface)
    D = zeros(T, n_points, n_points)
    for (i, pointi) in enumerate(eachpoint(interface))
        for (j, pointj) in enumerate(eachpoint(interface))
            i == j && continue
            @inbounds D[j, i] = laplace3d_grad(pointj.panel_point.point, pointi.panel_point.point, pointi.panel_point.normal) * pointi.panel_point.weight
        end
    end
    return D
end

function laplace3d_D_trg(interface::DielectricInterface{P, T}, targets::Matrix{T}) where {P <: AbstractPanel, T}
    n_points = num_points(interface)
    n_targets = size(targets, 2)
    weights = all_weights(interface)
    D = zeros(T, n_points, n_targets)
    for (i, pointi) in enumerate(eachpoint(interface))
        w_i = weights[i]
        for j in 1:n_targets
            target = (targets[1, j], targets[2, j], targets[3, j])
            @inbounds D[i, j] = laplace3d_grad(pointi.panel_point.point, target, pointi.panel_point.normal) * w_i
        end
    end
    return D'
end

function laplace3d_pottrg(interface::DielectricInterface{P, T}, targets::Matrix{T}) where {P <: AbstractPanel, T}
    n_points = num_points(interface)
    n_targets = size(targets, 2)
    weights = all_weights(interface)
    pot = zeros(T, n_points, n_targets)
    for (i, pointi) in enumerate(eachpoint(interface))
        w_i = weights[i]
        for j in 1:n_targets
            target = (targets[1, j], targets[2, j], targets[3, j])
            @inbounds pot[i, j] = laplace3d_pot(pointi.panel_point.point, target) * w_i
        end
    end
    return pot'
end
