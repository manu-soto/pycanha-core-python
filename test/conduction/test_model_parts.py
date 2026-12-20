"""The model's own network corrections, built by the core: through-thickness
settings, nodes without geometry, temperature tables, edge interfaces and
lumped solids."""

import math

import numpy as np
import pytest

import pycanha_core as pcc

cond = pcc.conduction
gmm = pcc.gmm


def _bulk(conductivity=1.0):
    return gmm.BulkMaterial("bulk", 2.0, conductivity, 3.0)


def _plate(name, mesh, origin=(0.0, 0.0, 0.0), e1=(1.0, 0.0, 0.0), e2=(0.0, 1.0, 0.0)):
    o = np.asarray(origin, dtype=float)
    return gmm.GeometryItem(
        name, gmm.Rectangle(o, o + np.asarray(e1), o + np.asarray(e2)), mesh
    )


def _two_sides(mode):
    mesh = gmm.ThermalMesh()
    mesh.side1_material = _bulk(2.0)
    mesh.side2_material = _bulk(5.0)
    mesh.side1_thick = 0.1
    mesh.side2_thick = 0.2
    mesh.node1_start = 1
    mesh.node2_start = 2
    mesh.through_thickness = mode
    return mesh


def test_bulk_joins_sides_that_only_radiate():
    model = pcc.tmm.ThermalModel("bulk")
    mesh = _two_sides(gmm.ThroughThickness.BULK)
    mesh.conductive_active_side = gmm.ActiveSide.NONE
    model.gmm.add(_plate("plate", mesh))
    model.build_tmm_from_gmm()
    assert model.tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(
        1.0 / 0.09
    )


def test_effective_gives_a_radiative_conductor():
    model = pcc.tmm.ThermalModel("effective")
    mesh = _two_sides(gmm.ThroughThickness.EFFECTIVE)
    mesh.through_conductance = 0.04
    mesh.through_emittance = 0.03
    model.gmm.add(_plate("plate", mesh))
    report = model.build_tmm_from_gmm()
    assert report.radiative_conductors_created == 1
    assert model.tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(
        0.04
    )
    assert model.tmm.radiative_couplings.get_coupling_value(1, 2) == pytest.approx(0.03)
    assert cond.through_thickness_radiative(mesh, 2.0) == pytest.approx(0.06)


def test_nodes_without_geometry_and_tables():
    model = pcc.tmm.ThermalModel("non_geometric")
    model.gmm.add_non_geometric_node(
        gmm.NonGeometricNode(
            "unit", 900, capacitance=7.0, position=np.array([1.0, 2.0, 3.0])
        )
    )
    table = pcc.tmm.LookupTable1D(np.array([0.0, 1.0]), np.array([1.0, 1.0]))
    model.gmm.set_temperature_table("k_of_T", table)
    report = model.build_tmm_from_gmm()
    assert report.non_geometric_nodes == 1
    assert model.tmm.nodes.get_C(900) == pytest.approx(7.0)
    assert model.tmm.parameters.has_table("k_of_T")
    assert [node.name for node in model.gmm.non_geometric_nodes] == ["unit"]
    with pytest.raises(ValueError, match="already exists"):
        model.gmm.add_non_geometric_node(gmm.NonGeometricNode("unit", 901))


def _strip(start, conductivity, dir2=(0.0, 1.0)):
    mesh = gmm.ThermalMesh([0.0, 1.0], list(dir2))
    mesh.side1_material = _bulk(conductivity)
    mesh.side1_thick = 0.1
    mesh.node1_start = start
    mesh.node1_step = 1
    mesh.radiative_active_side = gmm.ActiveSide.SIDE1
    mesh.conductive_active_side = gmm.ActiveSide.SIDE1
    return mesh


def test_an_edge_interface_joins_two_plates():
    model = pcc.tmm.ThermalModel("joint")
    model.gmm.add(_plate("a", _strip(1, 2.0)))
    model.gmm.add(
        _plate("b", _strip(10, 4.0), (1.0, 0.0, 0.0), (0.0, 0.0, 0.5), (0.0, 1.0, 0.0))
    )
    model.gmm.add_edge_interface(
        gmm.EdgeInterface(
            "fold", "a", "b", np.array([1.0, 0.0, 0.0]), np.array([1.0, 1.0, 0.0])
        )
    )
    report = model.build_tmm_from_gmm()
    assert report.interface_conductors == 1
    expected = 1.0 / (1.0 / 0.4 + 1.0 / 1.6)
    assert model.tmm.conductive_couplings.get_coupling_value(1, 10) == pytest.approx(
        expected
    )


def test_a_lumped_box_in_its_group_frame():
    model = pcc.tmm.ThermalModel("solid")
    solid = gmm.LumpedSolid.box(
        "block",
        np.zeros(3),
        np.array([2.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 0.5]),
        [2, 1, 1],
        100,
        1,
        _bulk(),
    )
    solid.frame = "block_faces"
    group = solid.surface_group()
    group.transform = gmm.CoordinateTransformation.from_translation(
        np.array([0.0, 0.0, 10.0])
    )
    model.gmm.add(group)
    model.gmm.add_lumped_solid(solid)
    report = model.build_tmm_from_gmm()
    assert report.volume_nodes == 2
    assert model.tmm.nodes.get_C(101) == pytest.approx(3.0)
    assert model.tmm.nodes.get_fz(101) == pytest.approx(10.25)
    assert len(solid.surfaces()) == 10
    links = cond.lumped_solid_links(solid)
    assert any({link.node_a, link.node_b} == {100, 101} for link in links)


def test_a_solid_cylinder_takes_the_exact_far_field():
    solid = gmm.LumpedSolid.cylinder(
        "rod",
        np.zeros(3),
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 0.0, 0.0]),
        [1, 1, 1],
        1,
        1,
        _bulk(),
    )
    exact = cond.lumped_solid_links(solid)[0]
    assert exact.node_b == solid.first_surface_node
    # A disc heated at its centre: twice its angle.
    assert exact.factor == pytest.approx(4.0 * math.pi)
    solid.section_divisions = 12
    coarse = cond.lumped_solid_links(solid)[0].factor
    assert 4.0 * math.pi < coarse < 1.02 * 4.0 * math.pi
    assert cond.sector_arc_conductance(math.pi, 0.0, True) == pytest.approx(
        2.0 * math.pi
    )


def test_the_cells_along_an_edge():
    mesh = _strip(1, 1.0)
    shape = gmm.Rectangle(
        np.zeros(3), np.array([2.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    )
    cells = cond.boundary_edge_cells(shape, mesh, 1, True)
    assert len(cells) == 1
    assert cells[0].factor == pytest.approx(1.0)
    assert cells[0].flat
    assert len(cells[0].corners) == 4


def test_the_far_field_of_a_flat_cell():
    # A skewed cell; the value of an independent solve of the same grid.
    corners = [
        np.array([-0.4, 0.8, 0.0]),
        np.array([1.0, 1.1, 0.0]),
        np.array([1.5, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0]),
    ]
    assert cond.cell_far_field(corners) == pytest.approx(2.856293816268818, rel=1e-9)
    # Part of the edge conducts less than all of it.
    assert cond.cell_far_field(corners, 0.0, 0.5) < cond.cell_far_field(corners)
    with pytest.raises(ValueError):
        cond.cell_far_field(corners, 0.5, 0.5)
