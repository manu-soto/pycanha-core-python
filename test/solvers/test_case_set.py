"""CrankNicolsonSet: several transients of models with the same nodes on shared factors."""

import numpy as np
import pycanha_core as pcc
import pytest

solvers = pcc.solvers
CrankNicolson = solvers.transient.CrankNicolson
CrankNicolsonSet = solvers.transient.CrankNicolsonSet

END_TIME = 20000.0
TIME_STEP = 1000.0


def settings():
    s = solvers.Settings()
    s.tolerance = 1e-8
    s.max_iterations = 100
    return s


@pytest.fixture
def make_case(basic_tmm_factory):
    """The basic radiative network with `load` W into node 15."""

    def make(load):
        model = basic_tmm_factory()
        model.nodes.set_qi(15, load)
        return model

    return make


@pytest.fixture
def run_alone(make_case):
    """The temperatures of the case with `load` run alone by CrankNicolson."""

    def run(load):
        solver = CrankNicolson(make_case(load))
        solver.set_settings(settings())
        solver.set_simulation_time(0.0, END_TIME, TIME_STEP, TIME_STEP)
        solver.initialize()
        solver.solve()
        return np.array(solver.output_model.T.values)

    return run


def test_each_case_ends_where_its_own_run_ends(make_case, run_alone):
    loads = [100.0, 500.0, 900.0]
    cases = [make_case(load) for load in loads]
    case_set = CrankNicolsonSet(cases)
    assert len(case_set) == 3
    case_set.set_settings(settings())
    case_set.set_simulation_time(0.0, END_TIME, TIME_STEP, TIME_STEP)
    case_set.initialize()
    case_set.solve()
    assert case_set.converged
    report = case_set.set_report
    assert report.factorizations >= 1
    assert report.shared_radiation
    assert "factorizations" in str(report)
    for index, load in enumerate(loads):
        together = np.array(case_set.output_model(index).T.values)
        np.testing.assert_allclose(together, run_alone(load), rtol=0.0, atol=1e-6)
        assert case_set.report(index).steps == int(END_TIME / TIME_STEP)


def test_refuses_an_empty_list_and_a_repeated_model(make_case):
    with pytest.raises(ValueError):
        CrankNicolsonSet([])
    model = make_case(100.0)
    with pytest.raises(ValueError):
        CrankNicolsonSet([model, model])


def test_gpu_or_cpu_factors_give_the_same_temperatures(make_case, run_alone):
    cases = [make_case(load) for load in (100.0, 900.0)]
    case_set = CrankNicolsonSet(cases)
    case_set.set_settings(settings())
    case_set.set_simulation_time(0.0, END_TIME, TIME_STEP, TIME_STEP)
    case_set.use_gpu(True)
    case_set.initialize()
    case_set.solve()
    assert case_set.converged
    assert case_set.set_report.factor_device != ""
    np.testing.assert_allclose(
        np.array(case_set.output_model(1).T.values), run_alone(900.0), rtol=0.0, atol=1e-6
    )
