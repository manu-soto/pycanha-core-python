"""``item.thermal_mesh.node1_start = 5`` edits the item, and its model is told.

An item gives its parts by reference, so an edit of one calls no setter of the
item: the shell had the new value and the mesh of the model the old one.
"""

import numpy as np
import pytest

import pycanha_core as pcc

gmm = pcc.gmm

_X = np.array([1.0, 0.0, 0.0])
_Y = np.array([0.0, 1.0, 0.0])
_Z = np.array([0.0, 0.0, 1.0])
_O = np.zeros(3)

_SHAPES = [
    gmm.Triangle(_O, _X, _Y),
    gmm.Rectangle(_O, _X, _Y),
    gmm.Quadrilateral(_O, _X, _X + _Y, _Y),
    gmm.Disc(_O, _Z, _X, 0.1, 1.0, 0.0, 3.0),
    gmm.Cylinder(_O, _Z, _X, 1.0, 0.0, 3.0),
    gmm.Cone(_O, _Z, _X, 1.0, 0.5, 0.0, 3.0),
    gmm.Sphere(_O, _Z, _X, 1.0, -0.5, 0.5, 0.0, 3.0),
    gmm.Paraboloid(_O, _Z, _X, 1.0, 0.0, 3.0),
    gmm.Cube(_O, np.ones(3)),
]

_BULK = gmm.BulkMaterial("bulk", 2700.0, 100.0, 900.0)
_PAINT = gmm.OpticalMaterial("paint", 0.8, 0.3)
_MESH_EDITS = {
    "dir1_mesh": [0.0, 0.4, 1.0],
    "dir2_mesh": [0.0, 0.4, 1.0],
    "radiative_active_side": gmm.ActiveSide.SIDE1,
    "conductive_active_side": gmm.ActiveSide.SIDE1,
    "through_thickness": gmm.ThroughThickness.BULK,
    "through_conductance": 2.0,
    "through_emittance": 0.5,
    "side1_thick": 0.01,
    "side2_thick": 0.01,
    "side1_color": gmm.Color(1, 2, 3),
    "side2_color": gmm.Color(1, 2, 3),
    "side1_material": _BULK,
    "side2_material": _BULK,
    "side1_optical": _PAINT,
    "side2_optical": _PAINT,
    "node1_start": 5,
    "node1_step": 7,
    "node2_start": 5,
    "node2_step": 7,
    "node1_dir2_step": 9,
    "node2_dir2_step": 9,
}


def _model(shape=None):
    model = gmm.GeometryModel("m")
    shape = _SHAPES[1] if shape is None else shape
    model.add(gmm.GeometryItem("item", shape, gmm.ThermalMesh()))
    return model, model.get_item("item")


def _writable(cls):
    return [name for name, value in vars(cls).items() if getattr(value, "fset", None)]


@pytest.mark.parametrize("shape", _SHAPES, ids=lambda shape: type(shape).__name__)
def test_every_dimension_of_a_shape(shape):
    model, item = _model(shape)
    names = _writable(type(shape))
    assert names
    for name in names:
        version = model.get_structure_version()
        value = getattr(item.primitive, name)
        setattr(item.primitive, name, value * 0.75 + 0.01)
        assert model.get_structure_version() == version + 1, name
        assert model.get_structure_version() == version + 1, name


@pytest.mark.parametrize("name", _MESH_EDITS)
def test_every_attribute_of_a_thermal_mesh(name):
    model, item = _model()
    version = model.get_structure_version()
    setattr(item.thermal_mesh, name, _MESH_EDITS[name])
    assert model.get_structure_version() == version + 1
    # The same value again is no edit.
    setattr(item.thermal_mesh, name, _MESH_EDITS[name])
    assert model.get_structure_version() == version + 1


def test_no_attribute_of_a_thermal_mesh_is_left_out():
    assert set(_writable(gmm.ThermalMesh)) == set(_MESH_EDITS)


def test_the_mesh_of_the_model_has_the_new_nodes():
    model, item = _model()
    item.thermal_mesh.node1_start = 1
    item.thermal_mesh.node2_start = 1
    assert set(np.asarray(model.mesh.node_numbers)) == {1}
    item.thermal_mesh.node1_start = 101
    item.thermal_mesh.node2_start = 101
    assert set(np.asarray(model.mesh.node_numbers)) == {101}
    assert len(model.faces_of_node(101)) == 2
    assert len(model.faces_of_node(1)) == 0


def test_a_group_and_an_item_moved_in_place():
    model, item = _model()
    model.add(gmm.GeometryGroup("rig"))
    model.reparent("item", "rig")
    lowest = lambda: np.asarray(model.mesh.vertices).min(axis=0)  # noqa: E731
    np.testing.assert_allclose(lowest(), [0.0, 0.0, 0.0], atol=1e-6)
    item.transform.translation = np.array([5.0, 0.0, 0.0])
    np.testing.assert_allclose(lowest(), [5.0, 0.0, 0.0], atol=1e-6)
    model.get_group("rig").transform.translation = np.array([0.0, 3.0, 0.0])
    np.testing.assert_allclose(lowest(), [5.0, 3.0, 0.0], atol=1e-6)


def test_the_mesh_options_of_an_item():
    model, item = _model(_SHAPES[4])
    item.mesh_options_override = gmm.MeshOptions()
    coarse = len(model.mesh.triangles)
    item.mesh_options_override.deviation_tolerance = 1e-5
    assert len(model.mesh.triangles) > coarse
