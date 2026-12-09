# SCTL's legacy quadrature tests need a FlatPanel fixture with the box mesh's exact discretization.
function flat_box_fixture(itf)
    panels = [FlatPanel(p.normal, p.corners, p.is_edge, length(p.ru.z0), p.ru.z0, p.ru.wz, p.points, p.weights)
              for p in itf.panels]
    return DielectricInterface(panels, itf.eps_in, itf.eps_out)
end
