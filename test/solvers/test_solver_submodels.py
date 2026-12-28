"""The solvers of the sets and the derivatives on models with submodels."""

import numpy as np
import pycanha_core as pcc
import pytest

tmm = pcc.tmm
transient = pcc.solvers.transient
ROOT = tmm.ROOT_SUBMODEL


def loaded_model(scale):
    """The chain 1 - 2 - 3 (boundary) of ROOT and of "panel", the panel's load `scale` times."""
    model = tmm.ThermalMathematicalModel("loaded")
    panel = model.add_submodel("panel")
    model.parameters.add_parameter("q", 10.0)
    for submodel in (ROOT, panel):
        ends = {"submodel_1": submodel, "submodel_2": submodel}
        model.add_nodes(
            np.array([1, 2]), T=np.full(2, 250.0), C=np.full(2, 20.0), submodel=submodel
        )
        model.add_nodes(
            np.array([3]), type=tmm.NodeType.BOUNDARY, T=np.array([250.0]), submodel=submodel
        )
        model.add_conductive_coupling(1, 2, 2.0, **ends)
        model.add_conductive_coupling(2, 3, 1.0, **ends)
    model.formulas.add_formula("QI1", "q")
    model.formulas.add_formula("QI:panel:1", f"{scale} * q")
    return model, panel


def configure(solver):
    solver.set_settings(pcc.solvers.Settings(tolerance=1e-10, max_iterations=100, threads=1))


def test_the_steady_jacobian_of_a_number_in_two_submodels():
    model, panel = loaded_model(3.0)
    model.formulas.parameters_with_derivatives.add_parameter("q")
    solver = pcc.solvers.steady.SteadyState(model)
    configure(solver)
    solver.initialize()
    solver.solve()
    rows = solver.jacobian()[:, 0].tolist()
    # The diffusive nodes come first.
    found = dict(zip(model.nodes.node_keys().tolist(), rows, strict=False))
    assert found[tmm.node_key_make(1, ROOT)] == pytest.approx(1.5)
    assert found[tmm.node_key_make(2, ROOT)] == pytest.approx(1.0)
    assert found[tmm.node_key_make(1, panel)] == pytest.approx(4.5)
    assert found[tmm.node_key_make(2, panel)] == pytest.approx(3.0)


def test_the_periodic_report_names_the_submodel():
    model, panel = loaded_model(3.0)
    solver = transient.PeriodicState(model)
    configure(solver)
    solver.set_simulation_time(0.0, 100.0, 1.0, 10.0)
    solver.initialize()
    solver.solve()
    report = solver.periodic_report
    assert (report.change_node, report.change_submodel) == (1, panel)
    assert report.change_submodel_name == "panel"
    assert report.to_dict()["change_submodel"] == "panel"
    assert "node panel:1" in str(report)


def test_a_set_of_models_with_submodels():
    cases = transient.CrankNicolsonSet([loaded_model(scale)[0] for scale in (1.0, 3.0)])
    alone = transient.CrankNicolson(loaded_model(3.0)[0])
    for solver in (cases, alone):
        configure(solver)
        solver.set_simulation_time(0.0, 100.0, 1.0, 10.0)
        solver.initialize()
        solver.solve()
    together = cases.output_model(1)
    assert list(together.node_submodels) == list(alone.output_model.node_submodels)
    np.testing.assert_allclose(together.T.values, alone.output_model.T.values, atol=1e-7)
