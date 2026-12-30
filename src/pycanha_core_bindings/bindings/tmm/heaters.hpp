#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include "pycanha-core/tmm/heaters.hpp"
#include "pycanha-core/tmm/modelstate.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

namespace nb = nanobind;
using namespace nanobind::literals; // NOLINT(build/namespaces)

namespace pycanha::bindings::tmm {

inline void register_heater_enums(nb::module_ &m) {
  using pycanha::HeaterLoad;
  using pycanha::MeasureMethod;
  using pycanha::PowerDependence;
  using pycanha::SteadyMode;
  using pycanha::TransientMode;

  nb::enum_<MeasureMethod>(m, "MeasureMethod",
                           "How a heater turns the temperatures of its sensor nodes into one value.")
      .value("AVERAGE", MeasureMethod::AVERAGE, "The arithmetic mean (not weighted by capacity).")
      .value("MINIMUM", MeasureMethod::MINIMUM, "The lowest temperature.")
      .value("MAXIMUM", MeasureMethod::MAXIMUM, "The highest temperature.");

  nb::enum_<HeaterLoad>(m, "HeaterLoad", "The node load a heater writes.")
      .value("QI", HeaterLoad::QI, "The internal load.")
      .value("QR", HeaterLoad::QR, "The other load.");

  nb::enum_<TransientMode>(m, "TransientMode", "How a thermostat heater works in a transient.")
      .value("ON_OFF", TransientMode::ON_OFF,
             "Full power at or below the on temperature, none at or above the off temperature, and "
             "between them the state of the heater's previous evaluation.")
      .value("PROPORTIONAL", TransientMode::PROPORTIONAL,
             "Full power at or below the on temperature, none at or above the off temperature, "
             "linear between them.");

  nb::enum_<SteadyMode>(m, "SteadyMode", "How a thermostat heater works in a steady state.")
      .value("FIXED", SteadyMode::FIXED, "A constant fraction of the power, whatever the temperatures.")
      .value("PROPORTIONAL", SteadyMode::PROPORTIONAL,
             "The proportional law of the transient, damped: each evaluation moves the load by "
             "steady_damping times its distance to the law's value.")
      .value("SET_POINT", SteadyMode::SET_POINT,
             "The load nodes are held at steady_set_point and each takes the load it needs to stay "
             "there.");

  nb::enum_<PowerDependence>(m, "PowerDependence", "What the nominal power of a thermostat heater follows.")
      .value("CONSTANT", PowerDependence::CONSTANT, "The power.")
      .value("TIME", PowerDependence::TIME, "The table power_table at the model time.")
      .value("LOAD_TEMPERATURE", PowerDependence::LOAD_TEMPERATURE,
             "The table power_table at the temperature of each load node, for that node.");
}

inline void register_heater_types(nb::module_ &m) {
  using pycanha::HeaterNodes;
  using pycanha::HeaterStatus;
  using pycanha::PidHeater;
  using pycanha::ThermostatHeater;

  nb::class_<HeaterNodes>(m, "HeaterNodes", "The nodes a heater reads and the nodes it heats.")
      .def(nb::init<>(), "Empty node lists, AVERAGE, QI.")
      .def_rw("sensors", &HeaterNodes::sensors, "The sensor nodes; diffusive or boundary.")
      .def_rw("measure", &HeaterNodes::measure, "How the sensors are read.")
      .def_rw("loads", &HeaterNodes::loads, "The load nodes.")
      .def_rw("factors", &HeaterNodes::factors,
              "One factor per load node: node i takes factor i times the heater's power. Empty: "
              "equal shares.")
      .def_rw("load", &HeaterNodes::load, "The node load written: QI or QR.");

  nb::class_<ThermostatHeater>(m, "ThermostatHeater",
                               "A heater switched or modulated by a thermostat. Temperatures in kelvin.")
      .def(nb::init<>(), "A heater with the default values.")
      .def_rw("nodes", &ThermostatHeater::nodes, "Sensor and load nodes.")
      .def_rw("on_temperature", &ThermostatHeater::on_temperature, "[K]")
      .def_rw("off_temperature", &ThermostatHeater::off_temperature, "[K], not below on_temperature.")
      .def_rw("power", &ThermostatHeater::power, "Nominal power [W] (CONSTANT).")
      .def_rw("power_dependence", &ThermostatHeater::power_dependence, "What the power follows.")
      .def_rw("power_table", &ThermostatHeater::power_table,
              "The table of the model's parameters the power follows.")
      .def_rw("power_period", &ThermostatHeater::power_period,
              "With TIME and a positive period [s], the table is read at the time modulo the period.")
      .def_rw("multiplier", &ThermostatHeater::multiplier, "Factor on the power.")
      .def_rw("transient_mode", &ThermostatHeater::transient_mode, "ON_OFF or PROPORTIONAL.")
      .def_rw("initially_on", &ThermostatHeater::initially_on,
              "The ON_OFF state when the first measurement falls between the on and off temperatures.")
      .def_rw("steady_mode", &ThermostatHeater::steady_mode, "FIXED, PROPORTIONAL or SET_POINT.")
      .def_rw("steady_fraction", &ThermostatHeater::steady_fraction, "FIXED: the fraction of the power.")
      .def_rw("steady_damping", &ThermostatHeater::steady_damping, "PROPORTIONAL: in (0, 1].")
      .def_rw("steady_set_point", &ThermostatHeater::steady_set_point, "SET_POINT: [K].");

  nb::class_<PidHeater>(m, "PidHeater",
                        "A heater driven by a proportional-integral-derivative controller of the measured "
                        "temperature (kelvin). In a transient the integral and the derivative are taken "
                        "over each time step and kept when the step ends; the integral does not grow while "
                        "the power is saturated in the direction the error pushes. In a steady state each "
                        "evaluation is one unit of pseudo-time. Every solve starts the terms from zero; "
                        "a PeriodicState carries them from each period to the next.")
      .def(nb::init<>(), "A controller with the default values.")
      .def_rw("nodes", &PidHeater::nodes, "Sensor and load nodes.")
      .def_rw("set_point", &PidHeater::set_point, "[K]")
      .def_rw("proportional_gain", &PidHeater::proportional_gain, "kp [W/K]")
      .def_rw("integral_gain", &PidHeater::integral_gain, "ki [W/(K s)]")
      .def_rw("derivative_gain", &PidHeater::derivative_gain, "kd [W s/K]")
      .def_rw("min_power", &PidHeater::min_power,
              "A power whose magnitude is below this threshold [W] is not applied.")
      .def_rw("max_power", &PidHeater::max_power, "The saturation [W] of the power's magnitude.")
      .def_rw("allow_cooling", &PidHeater::allow_cooling, "Whether the power may be negative.")
      .def_rw("dead_band", &PidHeater::dead_band,
              "Inside this band [K] around the set point the error counts as zero.");

  nb::class_<HeaterStatus>(m, "HeaterStatus", "What a heater did at its last evaluation, and its totals.")
      .def(nb::init<>(), "A zero status.")
      .def_ro("evaluated", &HeaterStatus::evaluated,
              "Whether the heater was evaluated since it was defined; until then the rest is zero.")
      .def_ro("measured_temperature", &HeaterStatus::measured_temperature,
              "The measured temperature [K] of the last evaluation.")
      .def_ro("on", &HeaterStatus::on,
              "ON_OFF: the switch; PID: whether the power is not zero; otherwise whether it is positive.")
      .def_ro("power", &HeaterStatus::power, "The power [W] over all its load nodes.")
      .def_ro("switch_ons", &HeaterStatus::switch_ons, "Transient: switch-ons at the ends of time steps.")
      .def_ro("time_on", &HeaterStatus::time_on,
              "Transient: the time [s] of the steps that ended with the heater on.")
      .def_ro("duty_cycle", &HeaterStatus::duty_cycle,
              "Transient: time_on over the length of the time steps counted since the first solve or "
              "the last reset. Steady state: the power over the power available.")
      .def_ro("proportional", &HeaterStatus::proportional, "PID: the proportional term [W].")
      .def_ro("integral", &HeaterStatus::integral, "PID: the integral term [W].")
      .def_ro("derivative", &HeaterStatus::derivative, "PID: the derivative term [W].");
}

inline void register_heaters(nb::module_ &m) {
  using pycanha::Heaters;
  using pycanha::PidHeater;
  using pycanha::ThermostatHeater;

  register_heater_enums(m);
  register_heater_types(m);

  nb::class_<Heaters>(m, "Heaters",
                      "The model's native heaters, evaluated by the solvers with no callback: at every "
                      "solver_loop callback, right after the formulas and before the user callbacks, each "
                      "heater measures its sensor nodes, sets its state and overwrites the QI (or QR) of "
                      "its load nodes; two heaters on one node add. A steady state evaluates them once "
                      "more before its first linear solve; the after_timestep callback adds the step to "
                      "their totals. A formula may not give a load a heater writes.")
      .def_rw("active", &Heaters::active,
              "When False the solvers do not evaluate the heaters: their loads keep their last values. "
              "The time steps still count in their totals.")
      .def("define", nb::overload_cast<const std::string &, ThermostatHeater>(&Heaters::define),
           "name"_a, "heater"_a,
           "Define a thermostat heater, or redefine one of that name (its state and totals stay).")
      .def("define", nb::overload_cast<const std::string &, PidHeater>(&Heaters::define), "name"_a,
           "heater"_a, "Define a PID heater, or redefine one of that name (its state and totals stay).")
      .def("remove", &Heaters::remove, "name"_a,
           "Remove a heater; the loads it wrote keep their last values. False if there was none.")
      .def("__contains__", &Heaters::contains, "name"_a)
      .def("__len__", &Heaters::size)
      .def_prop_ro("names", &Heaters::names, "The names, in the order the heaters were defined.")
      .def("status", &Heaters::status, "name"_a,
           "The heater's last evaluation and totals; raises IndexError for an unknown name.")
      .def(
          "thermostat",
          [](const Heaters &self, std::string_view name) -> std::optional<ThermostatHeater> {
            const ThermostatHeater *heater = self.find_thermostat(name);
            return heater == nullptr ? std::nullopt : std::optional<ThermostatHeater>(*heater);
          },
          "name"_a, "A copy of the thermostat heater of that name, or None.")
      .def(
          "pid",
          [](const Heaters &self, std::string_view name) -> std::optional<PidHeater> {
            const PidHeater *heater = self.find_pid(name);
            return heater == nullptr ? std::nullopt : std::optional<PidHeater>(*heater);
          },
          "name"_a, "A copy of the PID heater of that name, or None.")
      .def("reset", &Heaters::reset, "name"_a, "time"_a,
           "Zero the switch-ons, the time on and the duty cycle of one heater; its duty cycle starts "
           "again at `time` [s].")
      .def("reset_all", &Heaters::reset_all, "time"_a, "reset() for every heater.")
      .def("begin_solve", &Heaters::begin_solve, "model"_a, "steady"_a,
           "What a solver does at the start of a solve: check the heaters against the model (raises "
           "ValueError naming the heater) and start the PID terms and the steady damping again. It does "
           "not evaluate the heaters: a steady state calls update() after its formulas. For a driver "
           "that runs operations outside the solvers.")
      .def("update", &Heaters::update, "model"_a,
           "Evaluate every heater at the model's temperatures and time and write the loads, as the "
           "solvers do at each solver_loop callback. For a driver that runs operations outside the "
           "solvers.");

  nb::class_<pycanha::ModelState>(
      m, "ModelState",
      "A copy of what solving a model changes in it: the temperatures, capacities and loads of the "
      "nodes, the values of the couplings, the model time, the values of the parameters, which a "
      "callback may set, and what the heaters remember. For an analysis that solves a model many "
      "times: restored before each solve, every solve starts from the same place, and at the end the "
      "model is as it was found. Not in it: the tables and the formulas, and what a callback keeps "
      "outside the model.")
      .def(nb::init<ThermalMathematicalModel &>(), "model"_a, "Copy the state of `model`.")
      .def("restore", &pycanha::ModelState::restore, "model"_a,
           "Put the values back in the model they were copied from. Unlike a value set by hand this "
           "removes no formula, and the value is again of who made it then, so the geometry or the orbital "
           "loads may write theirs again. A value that a compiled formula of a generator or a file gives now keeps its maker, and a heater or "
           "a parameter defined since its own. Raises ValueError, and changes nothing, for another model "
           "or after a node or a coupling was added, removed or moved.");
}

} // namespace pycanha::bindings::tmm
