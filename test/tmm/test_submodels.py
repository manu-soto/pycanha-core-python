"""Test bindings for submodels: nodes as (number, submodel), couplings between submodels, flatten."""

import numpy as np
import pytest

import pycanha_core as pcc

tmm = pcc.tmm
ROOT = tmm.ROOT_SUBMODEL


def _model() -> tuple[tmm.ThermalMathematicalModel, int, int]:
    """Node 1 in ROOT and nodes 1, 2 in each of two submodels, joined by couplings."""
    model = tmm.ThermalMathematicalModel("submodels")
    panel = model.add_submodel("Panel")
    box = model.add_submodel("box")
    model.add_node(1)
    for submodel, temperature in ((panel, 300.0), (box, 280.0)):
        for number in (1, 2):
            node = tmm.Node(number)
            node.T = temperature + number
            node.C = 10.0 * number
            model.add_node(node, submodel)
    model.nodes.set_T(1, 290.0)
    conductive = model.conductive_couplings
    conductive.add_coupling(1, 2, 0.5, panel, panel)
    conductive.add_coupling(1, 1, 0.25, panel, box)
    conductive.add_coupling(1, 2, 0.75, ROOT, box)
    model.radiative_couplings.add_coupling(2, 2, 0.1, panel, box)
    return model, panel, box


def test_registry() -> None:
    model, panel, box = _model()
    assert ROOT == 0
    assert (panel, box) == (1, 2)
    assert model.submodel_ids() == [0, 1, 2]
    assert model.submodel_name(panel) == "panel"
    assert model.submodel_id("PANEL") == panel
    assert model.submodel_id("root") == ROOT
    assert model.submodel_id("wing") is None
    assert model.nodes.has_submodel_nodes()
    model.rename_submodel(box, "cabinet")
    assert model.submodel_id("cabinet") == box
    with pytest.raises(ValueError, match="(?i)submodel"):
        model.add_submodel("panel")


def test_the_same_number_in_two_submodels() -> None:
    model, panel, box = _model()
    nodes = model.nodes
    assert nodes.num_nodes == 5
    assert nodes.is_node(1)
    assert nodes.is_node(1, panel)
    assert nodes.is_node(2, box)
    assert not nodes.is_node(2)
    assert nodes.get_T(1) == pytest.approx(290.0)
    assert nodes.get_T(1, panel) == pytest.approx(301.0)
    assert nodes.get_T(1, box) == pytest.approx(281.0)
    assert nodes.get_C(2, box) == pytest.approx(20.0)
    assert nodes.set_qi(2, 7.0, box)
    assert nodes.get_qi(2, box) == pytest.approx(7.0)
    assert nodes.get_qi(2, panel) == pytest.approx(0.0)
    assert nodes.get_type(1, panel) == tmm.NodeType.DIFFUSIVE
    labels = {nodes.node_label_from_idx(i) for i in range(nodes.num_nodes)}
    assert labels == {"1", "panel:1", "panel:2", "box:1", "box:2"}
    numbers, submodels = nodes.node_numbers_sm()
    assert sorted(zip(submodels, numbers, strict=True)) == [
        (0, 1), (1, 1), (1, 2), (2, 1), (2, 2)
    ]
    assert nodes.get_node_num_sm_from_idx(nodes.get_idx_from_node_num(2, box)) == (2, box)
    keys = nodes.node_keys()
    assert tmm.node_key(1, ROOT) in keys
    assert tmm.node_key(2, box) in keys
    assert tmm.node_key_number(tmm.node_key(2, box)) == 2
    assert tmm.node_key_submodel(tmm.node_key(2, box)) == box


def test_couplings_between_submodels() -> None:
    model, panel, box = _model()
    conductive = model.conductive_couplings
    assert conductive.get_coupling_value(1, 2, panel, panel) == pytest.approx(0.5)
    assert conductive.get_coupling_value(1, 1, box, panel) == pytest.approx(0.25)
    assert conductive.get_coupling_value(2, 1, box, ROOT) == pytest.approx(0.75)
    assert model.radiative_couplings.get_coupling_value(2, 2, box, panel) == pytest.approx(0.1)
    conductive.set_coupling_value(1, 1, 0.4, panel, box)
    assert conductive.get_coupling_value(1, 1, panel, box) == pytest.approx(0.4)
    seen = {}
    matrices = conductive.matrices()
    nodes = model.nodes
    for k in range(matrices.num_total_couplings):
        idx1, idx2, value = matrices.get_idxs_and_coupling_value_from_coupling_idx(k)
        labels = frozenset((nodes.node_label_from_idx(idx1), nodes.node_label_from_idx(idx2)))
        seen[labels] = value
    assert seen[frozenset(("panel:1", "box:1"))] == pytest.approx(0.4)
    first, second, values, sub_1, sub_2 = conductive.to_arrays_sm()
    rows = {
        frozenset(((int(s1), int(n1)), (int(s2), int(n2)))): float(v)
        for n1, n2, v, s1, s2 in zip(first, second, values, sub_1, sub_2, strict=True)
    }
    assert rows[frozenset(((panel, 1), (box, 1)))] == pytest.approx(0.4)
    assert rows[frozenset(((ROOT, 1), (box, 2)))] == pytest.approx(0.75)
    assert len(rows) == 3
    with pytest.raises(RuntimeError):
        conductive.to_arrays()


def test_entities_of_submodel_nodes() -> None:
    model, panel, box = _model()
    network = model.network
    entity = pcc.parameters.Entity.t(network, 1, panel)
    assert entity.get_value() == pytest.approx(301.0)
    coupling = pcc.parameters.Entity.gl(network, 1, 2, ROOT, box)
    assert coupling.get_value() == pytest.approx(0.75)
    parsed = pcc.parameters.Entity.from_string(network, "T:box:2")
    assert parsed is not None
    assert parsed.get_value() == pytest.approx(282.0)


def test_flatten_and_back() -> None:
    model, panel, box = _model()
    mapping = model.flatten()
    nodes = model.nodes
    assert not nodes.has_submodel_nodes()
    assert sorted(mapping.numbers) == mapping.numbers
    assert len(mapping.numbers) == 4
    flat_panel_1 = mapping.numbers[mapping.keys.index(tmm.node_key(1, panel))]
    assert nodes.get_T(flat_panel_1) == pytest.approx(301.0)
    model.unflatten(mapping)
    assert nodes.get_T(1, panel) == pytest.approx(301.0)
    assert model.conductive_couplings.get_coupling_value(1, 1, panel, box) == pytest.approx(0.25)


def test_unflatten_a_mapping_made_by_hand() -> None:
    """A model read with plain numbers goes to its submodels with a mapping of one's own."""
    model = tmm.ThermalMathematicalModel("by_hand")
    model.add_node(1)
    model.add_node(101)
    model.add_node(102)
    model.conductive_couplings.add_coupling(101, 102, 2.0)
    model.conductive_couplings.add_coupling(1, 101, 3.0)
    panel = model.add_submodel("panel")
    mapping = tmm.FlattenMapping([101, 102], [tmm.node_key(1, panel), tmm.node_key(2, panel)])
    model.unflatten(mapping)
    nodes = model.nodes
    assert nodes.is_node(1)
    assert nodes.is_node(1, panel)
    assert nodes.is_node(2, panel)
    assert not nodes.is_node(101)
    conductive = model.conductive_couplings
    assert conductive.get_coupling_value(1, 2, panel, panel) == pytest.approx(2.0)
    assert conductive.get_coupling_value(1, 1, ROOT, panel) == pytest.approx(3.0)


def test_flattened_copy_leaves_the_model() -> None:
    model, panel, _box = _model()
    copy, mapping = model.flattened("flat")
    assert model.nodes.is_node(1, panel)
    assert not copy.nodes.has_submodel_nodes()
    assert len(mapping.keys) == 4


def test_a_submodel_id_out_of_range_is_refused() -> None:
    model, _panel, _box = _model()
    with pytest.raises(TypeError):
        model.nodes.get_T(1, 40000)
    with pytest.raises(TypeError):
        model.nodes.get_T(1, -1)


def test_flattened_copy_with_offsets() -> None:
    model, panel, box = _model()
    copy, mapping = model.flattened([panel, box], [100, 200], "flat")
    assert copy.nodes.is_node(1)
    for number in (101, 102, 201, 202):
        assert copy.nodes.is_node(number)
    assert copy.nodes.get_T(102) == pytest.approx(302.0)
    assert mapping.numbers == [101, 102, 201, 202]
    assert model.nodes.is_node(2, box)


def test_copy_keeps_the_submodels() -> None:
    model, panel, box = _model()
    copy = model.copy()
    assert copy.name == "submodels_copy"
    assert copy.submodel_ids() == [0, 1, 2]
    assert copy.nodes.get_T(2, box) == pytest.approx(282.0)
    assert copy.conductive_couplings.get_coupling_value(1, 1, panel, box) == pytest.approx(0.25)
    copy.nodes.set_T(1, 400.0, panel)
    assert model.nodes.get_T(1, panel) == pytest.approx(301.0)


def test_a_node_knows_its_submodel() -> None:
    model, panel, _box = _model()
    assert model.nodes.get_node_from_node_num(2, panel).submodel == panel
    assert model.nodes.get_node_from_node_num(1).submodel == ROOT
    assert tmm.Node(7).submodel == ROOT


def test_thermal_model_flatten_copy_and_back() -> None:
    model = tmm.ThermalModel("whole")
    panel = model.tmm.add_submodel("panel")
    node = tmm.Node(1)
    node.T = 310.0
    model.tmm.add_node(node, panel)
    model.tmm.add_node(1)
    copy = model.copy("other")
    assert copy.name == "other"
    assert copy.tmm.nodes.is_node(1, panel)
    flat, mapping = model.flattened([panel], [100])
    assert flat.tmm.nodes.get_T(101) == pytest.approx(310.0)
    assert model.tmm.nodes.has_submodel_nodes()
    mapping = model.flatten([panel], [100])
    assert not model.tmm.nodes.has_submodel_nodes()
    model.unflatten(mapping)
    assert model.tmm.nodes.get_T(1, panel) == pytest.approx(310.0)


def test_data_model_columns_of_submodels() -> None:
    data = tmm.DataModel([1, 1, 2], [0, 1, 1], ["root", "panel"])
    assert data.node_numbers == [1, 1, 2]
    assert data.node_submodels == [0, 1, 1]
    assert data.submodel_names == ["root", "panel"]
    data.set_node_numbers([3], [2], ["root", "", "box"])
    assert data.node_submodels == [2]
    with pytest.raises(ValueError):
        tmm.DataModel([1, 2], [0], ["root"])
    with pytest.raises(ValueError):
        tmm.DataModel([1], [3], ["root"])


def test_transient_output_names_the_submodel_of_each_column() -> None:
    model, panel, box = _model()
    model.nodes.set_C(1, 5.0)
    solver = pcc.solvers.transient.CrankNicolson(model)
    settings = pcc.solvers.Settings()
    settings.tolerance = 1e-8
    settings.max_iterations = 100
    solver.set_settings(settings)
    solver.set_simulation_time(0.0, 100.0, 10.0, 50.0)
    solver.initialize()
    solver.solve()
    output = solver.output_model
    columns = list(zip(output.node_numbers, output.node_submodels, strict=True))
    assert sorted(columns) == [(1, ROOT), (1, panel), (1, box), (2, panel), (2, box)]
    assert output.submodel_names[panel] == "panel"
    assert output.submodel_names[box] == "box"


def test_bulk_values_of_submodel_nodes() -> None:
    model, panel, box = _model()
    nodes = model.nodes
    numbers = np.array([1, 2], dtype=np.int64)
    np.testing.assert_allclose(nodes.get_values(tmm.NodeAttribute.T, numbers, panel), [301.0, 302.0])
    report = nodes.set_values(tmm.NodeAttribute.QI, numbers, np.array([4.0, 5.0]), box)
    assert report.accepted == 2
    assert nodes.get_qi(2, box) == pytest.approx(5.0)
    assert nodes.get_qi(2, panel) == pytest.approx(0.0)
    mixed = np.array([1, 1, 2], dtype=np.int64)
    submodels = np.array([ROOT, panel, box], dtype=np.uint16)
    np.testing.assert_allclose(
        nodes.get_values(tmm.NodeAttribute.T, mixed, submodels), [290.0, 301.0, 282.0]
    )
    report = nodes.set_values(tmm.NodeAttribute.T, mixed, np.array([1.0, 2.0, 3.0]), submodels)
    assert report.accepted == 3
    assert nodes.get_T(1) == pytest.approx(1.0)
    assert nodes.get_T(1, panel) == pytest.approx(2.0)
    assert nodes.get_T(2, box) == pytest.approx(3.0)
    read = nodes.get_values(tmm.NodeAttribute.T, np.array([3], dtype=np.int64), panel)
    assert np.isnan(read[0])
    short = nodes.set_values(tmm.NodeAttribute.T, mixed, np.array([1.0, 2.0, 3.0]), submodels[:2])
    assert short.rejected == 3


def test_to_arrays_sm_lists_couplings_just_added() -> None:
    """No read of the matrices in between: the couplings still pending are listed too."""
    model = tmm.ThermalMathematicalModel("pending")
    model.add_node(1)
    model.add_node(2)
    model.conductive_couplings.add_coupling(1, 2, 0.5)
    model.radiative_couplings.add_coupling(1, 2, 0.1)
    for couplings, value in ((model.conductive_couplings, 0.5), (model.radiative_couplings, 0.1)):
        first, second, values, sub_1, sub_2 = couplings.to_arrays_sm()
        assert sorted((int(first[0]), int(second[0]))) == [1, 2]
        assert list(values) == pytest.approx([value])
        assert (int(sub_1[0]), int(sub_2[0])) == (ROOT, ROOT)


def _loaded_model(scale: float) -> tuple[tmm.ThermalMathematicalModel, int]:
    """The chain 1 - 2 - 3 (boundary) of ROOT and of "panel", the panel's load `scale` times."""
    model = tmm.ThermalMathematicalModel("loaded")
    panel = model.add_submodel("panel")
    model.parameters.add_parameter("q", 10.0)
    for submodel in (ROOT, panel):
        for number in (1, 2, 3):
            node = tmm.Node(number)
            node.T = 250.0
            node.C = 20.0
            if number == 3:
                node.type = tmm.NodeType.BOUNDARY
            model.add_node(node, submodel)
        model.conductive_couplings.add_coupling(1, 2, 2.0, submodel, submodel)
        model.conductive_couplings.add_coupling(2, 3, 1.0, submodel, submodel)
    model.formulas.add_formula("QI1", "q")
    model.formulas.add_formula("QI:panel:1", f"{scale} * q")
    model.formulas.apply_formulas()
    return model, panel


def _settings() -> pcc.solvers.Settings:
    settings = pcc.solvers.Settings()
    settings.tolerance = 1e-10
    settings.max_iterations = 100
    settings.threads = 1
    return settings


def test_steady_jacobian_of_the_same_number_in_two_submodels() -> None:
    model, panel = _loaded_model(3.0)
    model.formulas.parameters_with_derivatives.add_parameter("q")
    solver = pcc.solvers.steady.SteadyState(model)
    solver.set_settings(_settings())
    solver.initialize()
    solver.solve()
    rows = solver.jacobian()[:, 0].tolist()
    found = dict(zip(model.nodes.node_keys(), rows, strict=False))  # diffusive nodes first
    assert found[tmm.node_key(1, ROOT)] == pytest.approx(1.5)
    assert found[tmm.node_key(2, ROOT)] == pytest.approx(1.0)
    assert found[tmm.node_key(1, panel)] == pytest.approx(4.5)
    assert found[tmm.node_key(2, panel)] == pytest.approx(3.0)


def test_periodic_report_names_the_submodel() -> None:
    model, panel = _loaded_model(3.0)
    solver = pcc.solvers.transient.PeriodicState(model)
    solver.set_settings(_settings())
    solver.set_simulation_time(0.0, 100.0, 1.0, 10.0)
    solver.initialize()
    solver.solve()
    report = solver.periodic_report
    assert (report.change_node, report.change_submodel) == (1, panel)
    assert report.change_submodel_name == "panel"
    assert report.to_dict()["change_submodel"] == "panel"
    assert "node panel:1" in str(report)


def test_a_case_set_of_models_with_submodels() -> None:
    models = [_loaded_model(scale)[0] for scale in (1.0, 3.0)]
    cases = pcc.solvers.transient.CrankNicolsonSet(models)
    cases.set_settings(_settings())
    cases.set_simulation_time(0.0, 100.0, 1.0, 10.0)
    cases.initialize()
    cases.solve()
    alone = pcc.solvers.transient.CrankNicolson(_loaded_model(3.0)[0])
    alone.set_settings(_settings())
    alone.set_simulation_time(0.0, 100.0, 1.0, 10.0)
    alone.initialize()
    alone.solve()
    together = cases.output_model(1)
    assert together.node_submodels == alone.output_model.node_submodels
    assert together.T.values == pytest.approx(alone.output_model.T.values, abs=1e-7)
