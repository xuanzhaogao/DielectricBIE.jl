module ComplexPolyhedra

using DielectricBIE
import DielectricBIE as DB

# Study 100, one quadrilateral per face corner, outward-oriented vertices.
function corner_quads!(quads, patches, P, eps_in, eps_out)
    m = size(P, 2); g = vec(sum(P, dims = 2)) ./ m
    for a in 1:m
        c = P[:, a]; A = (P[:, mod1(a + 1, m)] .- c) ./ 2; B = (P[:, mod1(a - 1, m)] .- c) ./ 2
        q = DB.BilinearQuad(Tuple(c), Tuple(A), Tuple(B), Tuple(g .- c .- A .- B))
        push!(quads, q); push!(patches, SurfacePatch(q; eps_in, eps_out))
    end
end
function unit_cube(ε)
    quads = DB.BilinearQuad[]; patches = SurfacePatch[]
    for a in 1:3, s in (-1, 1)
        b, c = mod1(a + 1, 3), mod1(a + 2, 3)
        P = zeros(3, 4)
        for (k, (β, γ)) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1)))   # e_b × e_c = e_a: normal +e_a
            P[a, k] = s / 2; P[b, k] = β / 2; P[c, k] = γ / 2
        end
        s < 0 && (P = P[:, [1, 4, 3, 2]])
        corner_quads!(quads, patches, P, Float64(ε), 1.0)
    end
    return patches, quads
end

function tetrahedron(ε)
    vertices = [0.0 1.0 0.3 0.2; 0.0 0.0 0.9 0.3; 0.0 0.0 0.0 0.8]
    quads = DB.BilinearQuad[]
    patches = SurfacePatch[]
    for face in ([1, 3, 2], [1, 2, 4], [2, 3, 4], [3, 1, 4])
        corner_quads!(quads, patches, vertices[:, face], Float64(ε), 1.0)
    end
    return patches, quads
end

end
