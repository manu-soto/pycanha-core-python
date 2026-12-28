"""RadiativeRetracer: what starts a retrace, and the recompute from one trace."""

import numpy as np
import pycanha_core as pcc
import pytest

from .test_retracer import (  # noqa: F401
    SPACE,
    STEFAN_BOLTZMANN,
    coupling,
    device,
    emissivity,
    lone_plate,
    make_tmm,
    model,
    one_sided,
    options,
    pytestmark,
)

gmm = pcc.gmm
rad = pcc.radiative
solvers = pcc.solvers


def grey_plate():
    """The plate of lone_plate() with an emissivity that names no table."""
    geometry = gmm.GeometryModel("plate")
    rectangle = gmm.Rectangle(np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    grey = gmm.OpticalMaterial("grey", 0.5, 0.3)
    geometry.add(gmm.GeometryItem("plate", rectangle, one_sided(grey, 1)))
    return geometry


def solve_steady(tmm, retracer):
    solver = solvers.steady.SteadyState(tmm)
    solver.max_iterations = 100
    solver.tolerance = 1e-6
    solver.set_retracer(retracer)
    solver.initialize()
    solver.solve()
    assert solver.converged
    return solver


class TestOptions:
    def test_defaults(self):
        defaults = rad.RetracerOptions()
        assert defaults.method == rad.RetraceMethod.TRACE
        assert defaults.retrace_d_emissivity == 0.0
        assert {m.name for m in rad.RetraceMethod} == {"TRACE", "GEBHART"}

    def test_the_emissivity_threshold_may_be_none(self):
        changed = options(retrace_d_emissivity=None)
        assert changed.retrace_d_emissivity is None
        changed.retrace_d_emissivity = 0.01
        assert changed.retrace_d_emissivity == pytest.approx(0.01)
        changed.retrace_d_emissivity = None
        assert changed.retrace_d_emissivity is None

    def test_a_negative_threshold_is_refused(self, device, model):  # noqa: F811
        with pytest.raises(ValueError):
            rad.RadiativeRetracer(
                device, lone_plate(), model, SPACE, options(retrace_d_emissivity=-0.01)
            )

    def test_only_tabled_faces_are_checked_by_default(self, device):  # noqa: F811
        def checked(geometry, **changes):
            retracer = rad.RadiativeRetracer(
                device, geometry, make_tmm([300.0]), SPACE, options(**changes)
            )
            retracer.initialize()
            return retracer.statistics().checked_nodes

        assert checked(lone_plate()) == 1
        # Without a table the couplings cannot follow the temperature.
        assert checked(grey_plate()) == 0
        # None checks every node owning an active face on its temperature.
        assert checked(grey_plate(), retrace_d_emissivity=None) == 1


def test_the_recompute_follows_the_table_with_one_trace(device, model):  # noqa: F811
    retracer = rad.RadiativeRetracer(
        device, lone_plate(), model, SPACE, options(method=rad.RetraceMethod.GEBHART)
    )
    retracer.initialize()
    statistics = retracer.statistics()
    assert statistics.initialize_traces == 1
    assert statistics.variable_faces == 1
    assert statistics.eliminated_faces == 0
    assert statistics.initialize_time > 0.0

    solver = solve_steady(model, retracer)
    assert solver.report().retraces > 0
    statistics = retracer.statistics()
    assert statistics.traces == 1
    assert statistics.recomputes == solver.report().retraces
    temperature = model.nodes.get_T(1)
    radiated = STEFAN_BOLTZMANN * emissivity(temperature) * (temperature**4 - 3.0**4)
    assert radiated == pytest.approx(200.0, rel=1e-5)
    assert coupling(model) == pytest.approx(emissivity(temperature), rel=1e-5)


def test_the_sensitivity_solver_refuses_a_retracer(device, model):  # noqa: F811
    retracer = rad.RadiativeRetracer(device, lone_plate(), model, SPACE, options())
    with pytest.raises(ValueError):
        pcc.solvers.sensitivity.JacobianPropagation(model).set_retracer(retracer)
