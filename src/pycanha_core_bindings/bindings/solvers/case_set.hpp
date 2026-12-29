#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "bindings/utils/logger.hpp"
#include "pycanha-core/solvers/crank_nicolson_set.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

namespace nb = nanobind;
using namespace nanobind::literals; // NOLINT(build/namespaces)

namespace pycanha::bindings::solvers {

inline void register_case_set_report(nb::module_ &m) {
  using pycanha::solvers::transient::CrankNicolsonSetReport;
  using Report = CrankNicolsonSetReport;
  nb::class_<Report>(m, "CrankNicolsonSetReport",
                     "What the last CrankNicolsonSet.solve() did with its shared factors.")
      .def_ro("factorizations", &Report::factorizations, "Factorizations of the shared matrix.")
      .def_ro("applications", &Report::applications,
              "Times the factors were applied, each to the right-hand sides of "
              "every case "
              "still iterating.")
      .def_ro("right_hand_sides", &Report::right_hand_sides,
              "Right-hand sides those applications solved, all cases together.")
      .def_ro("inner_failures", &Report::inner_failures,
              "Linear solves whose Krylov iteration ended at max_inner_steps "
              "above the "
              "relative residual.")
      .def_ro("max_inner_steps", &Report::max_inner_steps,
              "Most Krylov steps one linear solve took.")
      .def_ro("factorization_time", &Report::factorization_time, "[s]")
      .def_ro("application_time", &Report::application_time, "[s]")
      .def_ro("solve_time", &Report::solve_time, "[s] the whole solve().")
      .def_ro("factor_bytes", &Report::factor_bytes, "Memory of the shared factors [bytes].")
      .def_ro("gpu", &Report::gpu, "The shared factors are on a GPU.")
      .def_ro("factor_device", &Report::factor_device,
              "Where the shared factors were at initialize(): \"CPU\" or a "
              "GPU's name.")
      .def_ro("gpu_refusals", &Report::gpu_refusals,
              "Factorizations the GPU refused (the factors then moved to the CPU).")
      .def_ro("gpu_radiation", &Report::gpu_radiation,
              "The shared radiative products are computed on the GPU.")
      .def_ro("gpu_exact_products", &Report::gpu_exact_products,
              "The products that enter the Newton residuals are computed on "
              "the GPU in FP64.")
      .def_ro("shared_radiation", &Report::shared_radiation,
              "The cases share their radiative couplings.")
      .def_ro("radiation_products", &Report::radiation_products,
              "Products of the shared radiative matrix, each for every case at "
              "once.")
      .def_ro("radiation_time", &Report::radiation_time, "[s]")
      .def_ro("radiation_bytes", &Report::radiation_bytes,
              "Memory of the shared radiative matrix [bytes].")
      .def("__str__", &Report::to_string);
}

inline void register_case_set(nb::module_ &m) {
  using pycanha::DataModel;
  using pycanha::ThermalMathematicalModel;
  using pycanha::bindings::utils::LogDrainGuard;
  using pycanha::solvers::Settings;
  using pycanha::solvers::SolverReport;
  using pycanha::solvers::transient::CrankNicolsonSet;
  using Models = std::vector<std::shared_ptr<ThermalMathematicalModel>>;

  register_case_set_report(m);
  nb::class_<CrankNicolsonSet>(
      m, "CrankNicolsonSet",
      "Several Crank-Nicolson transients of models with the same nodes, "
      "stepped "
      "together and solved on one factorization.\n\n"
      "Each case is a model of its own with everything a CrankNicolson run of "
      "it "
      "reads (temperatures, capacities, loads, coupling values, formulas, "
      "callbacks) and its output model in its own thermal data. Each iterates "
      "as "
      "CrankNicolson does, except for the linear solve of each iteration: a "
      "flexible GMRES on the case's own matrix, preconditioned with factors "
      "that "
      "all cases share; the Krylov steps of the cases run together, so the "
      "factors are applied to every case still iterating at once. When every "
      "case has the same radiative couplings and no formula sets one, the "
      "cases "
      "share them too. All cases take one Settings and step together; the "
      "storage, backend and factorization are those of the shared factors. "
      "use_gpu() keeps those factors on a Vulkan device.")
      .def(nb::init<Models>(), "cases"_a,
           "A set of the models in `cases`, each given once. Raises ValueError "
           "for an "
           "empty list, a None or a model given twice.")
      .def("__len__", &CrankNicolsonSet::size)
      .def("settings", &CrankNicolsonSet::settings, "The settings of every case.")
      .def("set_settings", &CrankNicolsonSet::set_settings, "settings"_a,
           "Set the settings of every case.")
      .def("set_simulation_time", &CrankNicolsonSet::set_simulation_time, "start_time"_a,
           "end_time"_a, "time_step"_a, "output_interval"_a,
           "Set start_time, end_time, time_step and output_interval [s] of "
           "every case.")
      .def("use_gpu", &CrankNicolsonSet::use_gpu, "enabled"_a, "device"_a = -1,
           "Keep the shared factors on a GPU from the next initialize() "
           "(device: a "
           "position in pycanha_core.radiative.enumerate_devices(), or -1 for "
           "the best "
           "hardware device). Without a usable device they stay on the CPU.")
      .def("initialize", &CrankNicolsonSet::initialize, nb::call_guard<LogDrainGuard>(),
           "Initialize every case and create the shared factors. Raises "
           "ValueError when "
           "the cases differ in their nodes or for settings a case refuses.")
      .def("solve", &CrankNicolsonSet::solve, nb::call_guard<LogDrainGuard>(),
           "Run every case from start_time to end_time.")
      .def("deinitialize", &CrankNicolsonSet::deinitialize)
      .def("is_initialized", &CrankNicolsonSet::is_initialized,
           "Whether solve() can run without another initialize(): initialize() "
           "completed, and what it built still fits the model of every case.")
      .def_prop_ro("converged", &CrankNicolsonSet::converged,
                   "The last solve() converged in every step of every case.")
      .def(
          "report",
          [](const CrankNicolsonSet &self, std::size_t index) -> SolverReport {
            return self.report(index);
          },
          "index"_a, "What the last solve() did for case `index`.")
      .def_prop_ro(
          "set_report", [](const CrankNicolsonSet &self) { return self.set_report(); },
          "What the last solve() did with the shared factors.")
      .def(
          "output_model",
          [](const CrankNicolsonSet &self, std::size_t index) {
            return self.output_model_ptr(index);
          },
          "index"_a,
          "The results of case `index` in the last solve(), which its own "
          "thermal data have too. They stay as they are while you hold them; "
          "see CrankNicolson.output_model.")
      .def_ro_static("max_inner_steps", &CrankNicolsonSet::max_inner_steps,
                     "Krylov steps at most in one linear solve.")
      .def_ro_static("refactor_inner_steps", &CrankNicolsonSet::refactor_inner_steps,
                     "A solve that takes more Krylov steps than this renews the factors.");
}

} // namespace pycanha::bindings::solvers
