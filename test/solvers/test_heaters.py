"""Test the bindings of the native heaters (pycanha_core.tmm.Heaters)."""

import numpy as np
import pycanha_core as pcc
import pytest

tmm = pcc.tmm
solvers = pcc.solvers

SINK = 270.0


def plate_and_sink(start=300.0):
    """Node 1 (100 J/K) coupled by 1 W/K to the boundary node 2."""
    tm = tmm.ThermalModel("heaters")
    plate = tmm.Node(1)
    plate.T = start
    plate.capacity = 100.0
    sink = tmm.Node(2)
    sink.type = pcc.NodeType.BOUNDARY
    sink.T = SINK
    tm.tmm.add_node(plate)
    tm.tmm.add_node(sink)
    tm.tmm.add_conductive_coupling(1, 2, 1.0)
    return tm


def thermostat(sensors, loads, on, off, power):
    heater = tmm.ThermostatHeater()
    heater.nodes.sensors = sensors
    heater.nodes.loads = loads
    heater.on_temperature = on
    heater.off_temperature = off
    heater.power = power
    return heater


def solve_steady(tm):
    solver = tm.solvers.steady.steady_state
    solver.set_settings(solvers.Settings(tolerance=1e-10, max_iterations=5000))
    solver.initialize()
    solver.solve()
    solver.deinitialize()


def solve_transient(tm, end, step):
    solver = tm.solvers.transient.crank_nicolson
    solver.set_settings(solvers.Settings(tolerance=1e-10, max_iterations=50))
    solver.set_simulation_time(0.0, end, step, end)
    solver.initialize()
    solver.solve()
    solver.deinitialize()


class TestAcrossSolves:
    def test_the_duty_cycle_counts_the_steps_of_every_solve(self):
        tm = plate_and_sink(start=282.0)
        tm.heaters.define("h", thermostat([1], [1], 280.0, 285.0, 40.0))
        for _ in range(3):
            solve_transient(tm, 200.0, 1.0)
        status = tm.heaters.status("h")
        assert 0.0 < status.duty_cycle < 1.0
        assert status.duty_cycle == pytest.approx(status.time_on / 600.0)

    def test_a_periodic_state_keeps_the_integral_of_a_controller(self):
        def model():
            tm = plate_and_sink(start=290.0)
            tm.parameters.add_table(
                "load",
                tmm.LookupTable1D(np.linspace(0.0, 400.0, 5), np.array([0.0, 8.0, 0.0, 4.0, 0.0])),
                evaluated_at="time",
            )
            tm.formulas.add_formula("QS1", "load")
            pid = tmm.PidHeater()
            pid.nodes.sensors = pid.nodes.loads = [1]
            pid.set_point = 290.0
            pid.proportional_gain, pid.integral_gain = 1.0, 0.01
            tm.heaters.define("pid", pid)
            return tm

        tm = model()
        solver = tm.solvers.transient.periodic_state
        solver.set_settings(solvers.Settings(tolerance=1e-7, max_iterations=100))
        solver.set_simulation_time(0.0, 400.0, 2.0, 400.0)
        solver.initialize()
        solver.solve()
        assert solver.converged
        # The mean of the load is 3 W and the sink takes 20 W: the controller
        # settles around 17 W, which only its integral can give at the set point.
        status = tm.heaters.status("pid")
        assert status.integral == pytest.approx(17.0, abs=1.5)
        assert tm.tmm.nodes.get_T(1) == pytest.approx(290.0, abs=2.0)


class TestHeaters:
    def test_defaults_and_registry(self):
        tm = plate_and_sink()
        heater = tmm.ThermostatHeater()
        assert heater.nodes.measure == tmm.MeasureMethod.AVERAGE
        assert heater.nodes.load == tmm.HeaterLoad.QI
        assert heater.transient_mode == tmm.TransientMode.ON_OFF
        assert heater.steady_mode == tmm.SteadyMode.PROPORTIONAL
        assert heater.power_dependence == tmm.PowerDependence.CONSTANT
        assert tmm.PidHeater().max_power == float("inf")

        tm.heaters.define("a", thermostat([1], [1], 280.0, 285.0, 40.0))
        tm.heaters.define("b", thermostat([1], [1], 1.0, 2.0, 1.0))
        assert tm.heaters.active
        assert not tm.heaters.status("a").evaluated
        assert len(tm.heaters) == 2
        assert "a" in tm.heaters
        assert tm.heaters.names == ["a", "b"]
        assert tm.heaters.thermostat("a").off_temperature == 285.0
        assert tm.heaters.pid("a") is None
        assert tm.tmm.heaters.names == ["a", "b"]
        assert tm.heaters.remove("b")
        assert not tm.heaters.remove("b")

    def test_refusals(self):
        tm = plate_and_sink()
        with pytest.raises(ValueError):
            tm.heaters.define("h", thermostat([1], [1], 3.0, 2.0, 1.0))
        with pytest.raises(IndexError):
            tm.heaters.status("h")
        tm.formulas.add_formula("QI1", 3.0)
        tm.heaters.define("h", thermostat([1], [1], 1.0, 2.0, 1.0))
        with pytest.raises(ValueError, match="formula"):
            solve_steady(tm)

    def test_native_on_off_thermostat_matches_a_callback(self):
        native = plate_and_sink()
        native.heaters.define("h", thermostat([1], [1], 280.0, 285.0, 40.0))
        solve_transient(native, 600.0, 1.0)

        callback = plate_and_sink()
        state = {"on": False}

        def law(context):
            measured = context.tmm.nodes.get_T(1)
            if measured <= 280.0:
                state["on"] = True
            elif measured >= 285.0:
                state["on"] = False
            context.tmm.nodes.set_qi(1, 40.0 if state["on"] else 0.0)

        callback.callbacks.solver_loop = law
        solve_transient(callback, 600.0, 1.0)

        status = native.heaters.status("h")
        assert native.tmm.nodes.get_T(1) == pytest.approx(callback.tmm.nodes.get_T(1), abs=1e-12)
        assert status.on == state["on"]
        assert status.switch_ons > 1
        assert 0.0 < status.duty_cycle < 1.0

    def test_steady_fixed_and_set_point(self):
        tm = plate_and_sink()
        heater = thermostat([1], [1], 100.0, 101.0, 20.0)
        heater.steady_mode = tmm.SteadyMode.FIXED
        heater.steady_fraction = 0.25
        tm.heaters.define("h", heater)
        solve_steady(tm)
        assert tm.tmm.nodes.get_T(1) == pytest.approx(275.0, abs=1e-9)

        heater.steady_mode = tmm.SteadyMode.SET_POINT
        heater.steady_set_point = 290.0
        tm.heaters.define("h", heater)
        solve_steady(tm)
        assert tm.tmm.nodes.get_T(1) == 290.0
        assert tm.heaters.status("h").power == pytest.approx(20.0, abs=1e-9)

    def test_pid_holds_its_set_point(self):
        tm = plate_and_sink()
        pid = tmm.PidHeater()
        pid.nodes.sensors = [1]
        pid.nodes.loads = [1]
        pid.set_point = 290.0
        pid.proportional_gain = 5.0
        pid.integral_gain = 0.2
        pid.max_power = 100.0
        tm.heaters.define("pid", pid)
        solve_transient(tm, 3000.0, 1.0)
        status = tm.heaters.status("pid")
        assert tm.tmm.nodes.get_T(1) == pytest.approx(290.0, abs=1e-4)
        assert status.power == pytest.approx(20.0, abs=1e-3)
        assert status.integral == pytest.approx(20.0, abs=1e-2)

        tm.heaters.reset("pid", 0.0)
        assert tm.heaters.status("pid").switch_ons == 0

    def test_a_restored_model_solves_again_as_the_first_time(self):
        tm = plate_and_sink(start=282.0)
        tm.heaters.define("h", thermostat([1], [1], 280.0, 285.0, 40.0))
        state = tmm.ModelState(tm.tmm)
        solve_transient(tm, 33.0, 1.0)
        first = tm.tmm.nodes.get_T(1), tm.heaters.status("h").time_on
        assert tm.heaters.status("h").on

        state.restore(tm.tmm)
        assert (tm.tmm.time, tm.tmm.nodes.get_T(1), tm.tmm.nodes.get_qi(1)) == (0.0, 282.0, 0.0)
        assert not tm.heaters.status("h").evaluated
        solve_transient(tm, 33.0, 1.0)
        assert (tm.tmm.nodes.get_T(1), tm.heaters.status("h").time_on) == first

        with pytest.raises(ValueError, match="another model"):
            state.restore(plate_and_sink().tmm)
        tm.tmm.add_node(tmm.Node(3))
        with pytest.raises(ValueError, match="added"):
            state.restore(tm.tmm)

    def test_a_driver_can_evaluate_the_heaters_itself(self):
        tm = plate_and_sink(start=275.0)
        tm.heaters.define("h", thermostat([1], [1], 280.0, 285.0, 40.0))
        tm.heaters.begin_solve(tm.tmm, False)
        assert not tm.heaters.status("h").evaluated
        tm.heaters.update(tm.tmm)
        status = tm.heaters.status("h")
        assert status.evaluated and status.on and status.measured_temperature == 275.0
        assert tm.tmm.nodes.get_qi(1) == 40.0


def heated_chain(load, heater):
    """Nodes 1 (heater, 100 J/K) and 2 (load qx, 50 J/K) in series to the sink."""
    tm = tmm.ThermalModel("chain")
    for number, start, capacity in ((1, 282.0, 100.0), (2, 280.0, 50.0), (9, SINK, 0.0)):
        node = tmm.Node(number)
        node.T, node.capacity = start, capacity
        if number == 9:
            node.type = pcc.NodeType.BOUNDARY
        tm.tmm.add_node(node)
    tm.tmm.add_conductive_coupling(1, 2, 2.0)
    tm.tmm.add_conductive_coupling(2, 9, 1.0)
    tm.parameters.add_parameter("qx", load)
    tm.formulas.add_formula("QI2", "qx")
    tm.formulas.parameters_with_derivatives.add_parameter("qx")
    tm.heaters.define("h", heater)
    return tm


def temperatures(tm):
    return np.array([tm.tmm.nodes.get_T(1), tm.tmm.nodes.get_T(2)])


class TestSensitivities:
    """The derivatives follow the heaters: against differences of whole solves."""

    @staticmethod
    def proportional():
        heater = thermostat([1], [1], 280.0, 285.0, 20.0)
        heater.transient_mode = tmm.TransientMode.PROPORTIONAL
        heater.steady_mode = tmm.SteadyMode.PROPORTIONAL
        return heater

    @staticmethod
    def controller():
        heater = tmm.PidHeater()
        heater.nodes.sensors = heater.nodes.loads = [1]
        heater.set_point = 283.0
        heater.proportional_gain, heater.integral_gain = 2.0, 0.02
        return heater

    @pytest.mark.parametrize("kind", ["proportional", "set_point"])
    def test_steady(self, kind):
        def solved(load):
            heater = self.proportional()
            if kind == "set_point":
                heater.steady_mode = tmm.SteadyMode.SET_POINT
                heater.steady_set_point = 283.0
            tm = heated_chain(load, heater)
            solver = tm.solvers.steady.steady_state
            solver.set_settings(solvers.Settings(tolerance=1e-11, max_iterations=5000))
            solver.initialize()
            solver.solve()
            return tm, solver

        expected = (temperatures(solved(5.1)[0]) - temperatures(solved(4.9)[0])) / 0.2
        _, solver = solved(5.0)
        np.testing.assert_allclose(solver.jacobian()[:, 0], expected, atol=1e-6)
        np.testing.assert_allclose(solver.linear_response(np.array([0.0, 1.0])), expected, atol=1e-6)
        if kind == "set_point":
            assert abs(expected[0]) < 1e-6

    @pytest.mark.parametrize("kind", ["proportional", "controller"])
    def test_transient(self, kind):
        def solved(load):
            tm = heated_chain(load, getattr(self, kind)())
            solver = tm.solvers.sensitivity.jacobian_propagation
            solver.set_settings(solvers.Settings(tolerance=1e-11, max_iterations=200))
            solver.set_simulation_time(0.0, 100.0, 1.0, 100.0)
            solver.initialize()
            solver.solve()
            return tm, solver

        expected = (temperatures(solved(5.1)[0]) - temperatures(solved(4.9)[0])) / 0.2
        _, solver = solved(5.0)
        series = solver.output_model.jacobian
        got = series.at(series.num_timesteps - 1)[:, 0]
        np.testing.assert_allclose(got, expected, atol=1e-5)
