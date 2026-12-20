#pragma once

#include <functional>
#include <initializer_list>
#include <memory>
#include <string>

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include "bindings/parameters/parameters.hpp"
#include "bindings/tmm/bulk.hpp"
#include "bindings/tmm/couplings.hpp"
#include "bindings/tmm/submodels.hpp"
#include "bindings/utils/logger.hpp"
#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/io/esatan.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/callback_registry.hpp"
#include "pycanha-core/solvers/solver_registry.hpp"
#include "pycanha-core/thermaldata/dense_time_series.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/thermaldata/sparse_time_series.hpp"
#include "pycanha-core/thermaldata/thermaldata.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/coupling.hpp"
#include "pycanha-core/tmm/heaters.hpp"
#include "pycanha-core/tmm/onewaycouplings.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"

namespace nb = nanobind;
using namespace nanobind::literals; // NOLINT(build/namespaces)

namespace pycanha::bindings::tmm {

inline void register_thermal_data(nb::module_ &m) {
  using pycanha::DataModelStore;
  using pycanha::DataTableStore;
  using pycanha::ThermalData;
  using pycanha::ThermalNetwork;

  nb::class_<ThermalData>(
      m, "ThermalData",
      "Storage for simulation data models and auxiliary lookup tables.")
      .def(nb::init<>(), "Create an empty ThermalData store.")
      .def(nb::init<std::shared_ptr<ThermalNetwork>>(), "network"_a,
           "Create a ThermalData store associated with a network.")
      .def("associate", &ThermalData::associate, "network"_a,
           "Associate this ThermalData with a ThermalNetwork.")
      .def_prop_ro("network_ptr", &ThermalData::network_ptr,
                   "Shared pointer to the associated ThermalNetwork.")
      .def_prop_ro(
          "network",
          [](ThermalData &self) -> ThermalNetwork & { return *self.network(); },
          nb::rv_policy::reference_internal,
          "Reference to the associated ThermalNetwork.")
      .def_prop_ro("size", &ThermalData::size,
                   "Total number of stored data objects.")
      .def_prop_ro(
          "tables",
          [](ThermalData &self) -> DataTableStore & { return self.tables(); },
          nb::rv_policy::reference_internal,
          "Reference to the lookup-table store.")
      .def_prop_ro(
          "models",
          [](ThermalData &self) -> DataModelStore & { return self.models(); },
          nb::rv_policy::reference_internal,
          "Reference to the transient output model store.");
}

inline void register_entities_helper(nb::module_ &m) {
  using pycanha::EntitiesHelper;

  nb::class_<EntitiesHelper>(
      m, "EntitiesHelper",
      "Structured helper for constructing thermal entities\n"
      "without manually passing the network.")
      .def("attribute",
           nb::overload_cast<std::string_view, pycanha::NodeNum>(
               &EntitiesHelper::attribute, nb::const_),
           "token"_a, "node_num"_a,
           "Create an entity from an attribute token and node number.")
      .def("attribute",
           nb::overload_cast<std::string_view, pycanha::NodeNum,
                             pycanha::SubmodelId>(&EntitiesHelper::attribute,
                                                  nb::const_),
           "token"_a, "node_num"_a, "submodel"_a,
           "Create an entity from an attribute token, for a node of a submodel.")
      .def("temperature",
           nb::overload_cast<pycanha::NodeNum>(&EntitiesHelper::temperature,
                                               nb::const_),
           "node_num"_a, "Create a temperature entity for a node.")
      .def("temperature",
           nb::overload_cast<pycanha::NodeNum, pycanha::SubmodelId>(
               &EntitiesHelper::temperature, nb::const_),
           "node_num"_a, "submodel"_a,
           "Create a temperature entity for a node of a submodel.")
      .def("capacity",
           nb::overload_cast<pycanha::NodeNum>(&EntitiesHelper::capacity,
                                               nb::const_),
           "node_num"_a, "Create a thermal-capacity entity for a node.")
      .def("capacity",
           nb::overload_cast<pycanha::NodeNum, pycanha::SubmodelId>(
               &EntitiesHelper::capacity, nb::const_),
           "node_num"_a, "submodel"_a,
           "Create a thermal-capacity entity for a node of a submodel.")
      .def("solar_heat",
           nb::overload_cast<pycanha::NodeNum>(&EntitiesHelper::solar_heat,
                                               nb::const_),
           "node_num"_a, "Create a solar-heat entity for a node.")
      .def("solar_heat",
           nb::overload_cast<pycanha::NodeNum, pycanha::SubmodelId>(
               &EntitiesHelper::solar_heat, nb::const_),
           "node_num"_a, "submodel"_a,
           "Create a solar-heat entity for a node of a submodel.")
      .def("albedo_heat",
           nb::overload_cast<pycanha::NodeNum>(&EntitiesHelper::albedo_heat,
                                               nb::const_),
           "node_num"_a, "Create a albedo-heat entity for a node.")
      .def("albedo_heat",
           nb::overload_cast<pycanha::NodeNum, pycanha::SubmodelId>(
               &EntitiesHelper::albedo_heat, nb::const_),
           "node_num"_a, "submodel"_a,
           "Create a albedo-heat entity for a node of a submodel.")
      .def("earth_ir",
           nb::overload_cast<pycanha::NodeNum>(&EntitiesHelper::earth_ir,
                                               nb::const_),
           "node_num"_a, "Create a Earth-IR entity for a node.")
      .def("earth_ir",
           nb::overload_cast<pycanha::NodeNum, pycanha::SubmodelId>(
               &EntitiesHelper::earth_ir, nb::const_),
           "node_num"_a, "submodel"_a,
           "Create a Earth-IR entity for a node of a submodel.")
      .def("internal_heat",
           nb::overload_cast<pycanha::NodeNum>(&EntitiesHelper::internal_heat,
                                               nb::const_),
           "node_num"_a, "Create a internal-heat entity for a node.")
      .def("internal_heat",
           nb::overload_cast<pycanha::NodeNum, pycanha::SubmodelId>(
               &EntitiesHelper::internal_heat, nb::const_),
           "node_num"_a, "submodel"_a,
           "Create a internal-heat entity for a node of a submodel.")
      .def("other_heat",
           nb::overload_cast<pycanha::NodeNum>(&EntitiesHelper::other_heat,
                                               nb::const_),
           "node_num"_a, "Create a other-heat entity for a node.")
      .def("other_heat",
           nb::overload_cast<pycanha::NodeNum, pycanha::SubmodelId>(
               &EntitiesHelper::other_heat, nb::const_),
           "node_num"_a, "submodel"_a,
           "Create a other-heat entity for a node of a submodel.")
      .def("conductive_coupling",
           nb::overload_cast<pycanha::NodeNum, pycanha::NodeNum>(
               &EntitiesHelper::conductive_coupling, nb::const_),
           "node_num_1"_a, "node_num_2"_a, "Create a conductive-coupling entity.")
      .def("conductive_coupling",
           nb::overload_cast<pycanha::NodeNum, pycanha::NodeNum,
                             pycanha::SubmodelId, pycanha::SubmodelId>(
               &EntitiesHelper::conductive_coupling, nb::const_),
           "node_num_1"_a, "node_num_2"_a, "submodel_1"_a, "submodel_2"_a,
           "Create a conductive-coupling entity between nodes of any submodels.")
      .def("radiative_coupling",
           nb::overload_cast<pycanha::NodeNum, pycanha::NodeNum>(
               &EntitiesHelper::radiative_coupling, nb::const_),
           "node_num_1"_a, "node_num_2"_a, "Create a radiative-coupling entity.")
      .def("radiative_coupling",
           nb::overload_cast<pycanha::NodeNum, pycanha::NodeNum,
                             pycanha::SubmodelId, pycanha::SubmodelId>(
               &EntitiesHelper::radiative_coupling, nb::const_),
           "node_num_1"_a, "node_num_2"_a, "submodel_1"_a, "submodel_2"_a,
           "Create a radiative-coupling entity between nodes of any submodels.")
      .def("one_way_coupling", &EntitiesHelper::one_way_coupling,
           "upstream"_a, "downstream"_a,
           "Create a one-way-coupling entity GF(upstream, downstream); the "
           "order of the nodes is kept.");
}

// ThermalMathematicalModel stores Python callables inside C++ std::function
// members, and its formulas may call Python functions (callable formulas),
// holding strong references that Python's cyclic garbage collector cannot
// see. A callback that (directly or through other objects) refers back to the
// model creates an uncollectable cycle, so the model and everything it pins
// would stay alive until interpreter shutdown, where nanobind reports them as
// leaked. These GC hooks expose (tp_traverse) and release (tp_clear) those
// hidden references so such cycles are collected normally.
//
// Each reference is visited by exactly one Python object, the one that owns
// the C++ object holding it: a model created from Python visits its own; the
// model a ThermalModel created is visited by the ThermalModel (its wrappers,
// ThermalModel.tmm, own nothing); the functions of a Formulas created from
// Python are visited by that Formulas (see python_formulas.hpp). Visiting a
// reference twice would let the collector free objects still in use.
namespace model_gc {

template <typename Visit>
int visit_model_functions(pycanha::ThermalMathematicalModel &model, Visit &&visit) {
  using FunctionCaster = nb::detail::type_caster<std::function<void()>>;
  for (const std::function<void()> *slot :
       {&model.python_extern_callback_solver_loop,
        &model.python_extern_callback_transient_time_change,
        &model.python_extern_callback_transient_after_timestep}) {
    if (const auto *wrapper = slot->target<FunctionCaster::pyfunc_wrapper_t>()) {
      if (const int result = visit(wrapper->f); result != 0) {
        return result;
      }
    }
  }
  if (!pycanha::bindings::parameters::held_from_python(model.formulas_ptr())) {
    return pycanha::bindings::parameters::for_each_python_function(model.formulas(), visit);
  }
  return 0;
}

inline void release_model_functions(pycanha::ThermalMathematicalModel &model) {
  model.python_extern_callback_solver_loop = []() {};
  model.python_extern_callback_transient_time_change = []() {};
  model.python_extern_callback_transient_after_timestep = []() {};
  if (!pycanha::bindings::parameters::held_from_python(model.formulas_ptr())) {
    pycanha::bindings::parameters::release_python_functions(model.formulas());
  }
}

// The model a ThermalModel created in C++, or null for one created from
// Python (which its own Python object owns).
inline pycanha::ThermalMathematicalModel *created_model(pycanha::ThermalModel &tm) {
  const auto model = tm.solvers().tmm_ptr();
  if (model == nullptr || pycanha::bindings::parameters::held_from_python(model)) {
    return nullptr;
  }
  return model.get();
}

} // namespace model_gc

inline int tmm_tp_traverse(PyObject *self, visitproc visit, void *arg) {
  Py_VISIT(Py_TYPE(self));
  if (!nb::inst_ready(self) || !pycanha::bindings::parameters::owns_its_object(self)) {
    return 0;
  }
  return model_gc::visit_model_functions(*nb::inst_ptr<pycanha::ThermalMathematicalModel>(self),
                                       [visit, arg](PyObject *function) {
                                         Py_VISIT(function);
                                         return 0;
                                       });
}

inline int tmm_tp_clear(PyObject *self) {
  if (nb::inst_ready(self) && pycanha::bindings::parameters::owns_its_object(self)) {
    model_gc::release_model_functions(*nb::inst_ptr<pycanha::ThermalMathematicalModel>(self));
  }
  return 0;
}

inline PyType_Slot tmm_gc_slots[] = {
    {Py_tp_traverse, reinterpret_cast<void *>(tmm_tp_traverse)},
    {Py_tp_clear, reinterpret_cast<void *>(tmm_tp_clear)},
    {0, nullptr}};

// GC hooks of ThermalModel: the Python callables of the model it created.
inline int thermal_model_tp_traverse(PyObject *self, visitproc visit, void *arg) {
  Py_VISIT(Py_TYPE(self));
  if (!nb::inst_ready(self) || !pycanha::bindings::parameters::owns_its_object(self)) {
    return 0;
  }
  auto *model = model_gc::created_model(*nb::inst_ptr<pycanha::ThermalModel>(self));
  if (model == nullptr) {
    return 0;
  }
  return model_gc::visit_model_functions(*model, [visit, arg](PyObject *function) {
    Py_VISIT(function);
    return 0;
  });
}

inline int thermal_model_tp_clear(PyObject *self) {
  if (nb::inst_ready(self) && pycanha::bindings::parameters::owns_its_object(self)) {
    if (auto *model = model_gc::created_model(*nb::inst_ptr<pycanha::ThermalModel>(self))) {
      model_gc::release_model_functions(*model);
    }
  }
  return 0;
}

inline PyType_Slot thermal_model_gc_slots[] = {
    {Py_tp_traverse, reinterpret_cast<void *>(thermal_model_tp_traverse)},
    {Py_tp_clear, reinterpret_cast<void *>(thermal_model_tp_clear)},
    {0, nullptr}};

inline void register_thermal_model(nb::module_ &m) {
  using pycanha::CallbackRegistry;
  using pycanha::Formulas;
  using pycanha::Parameters;
  using pycanha::ThermalData;
  using pycanha::ThermalMathematicalModel;
  using pycanha::ThermalModel;
  using pycanha::solvers::SolverRegistry;
  using pycanha::gmm::GeometryModel;

  nb::class_<ThermalModel>(
      m, "ThermalModel",
      "Top-level owner for the thermal model workflow.\n\n"
      "Owns the thermal model, geometry model, parameters,\n"
      "formulas, thermal data, solvers, and callbacks.",
      nb::type_slots(thermal_model_gc_slots))
      .def(nb::init<const std::string &>(), "model_name"_a,
           "Create a ThermalModel with default-owned subsystems.")
      .def(nb::init<std::string, std::shared_ptr<ThermalMathematicalModel>,
                    std::shared_ptr<GeometryModel>>(),
           "model_name"_a, "tmm"_a, "gmm"_a, nb::keep_alive<1, 2>(),
           nb::keep_alive<1, 3>(),
           "Create a ThermalModel from existing TMM and GMM instances.")
      .def_prop_ro(
          "name",
          [](const ThermalModel &self) -> const std::string & {
            return self.name();
          },
          nb::rv_policy::reference_internal, "Model name.")
      .def_prop_ro(
          "tmm",
          [](ThermalModel &self) -> ThermalMathematicalModel & {
            return self.tmm();
          },
          nb::rv_policy::reference_internal,
          "Reference to the owned ThermalMathematicalModel.")
      .def_prop_ro(
          "gmm",
          [](ThermalModel &self) -> GeometryModel & { return self.gmm(); },
          nb::rv_policy::reference_internal,
          "Reference to the owned GeometryModel.")
      .def_prop_ro(
          "parameters",
          [](ThermalModel &self) -> Parameters & { return self.parameters(); },
          nb::rv_policy::reference_internal,
          "Reference to the owned Parameters store.")
      .def_prop_ro(
          "formulas",
          [](ThermalModel &self) -> Formulas & { return self.formulas(); },
          nb::rv_policy::reference_internal,
          "Reference to the owned Formulas collection.")
      .def_prop_ro(
          "thermal_data",
          [](ThermalModel &self) -> ThermalData & {
            return self.thermal_data();
          },
          nb::rv_policy::reference_internal,
          "Reference to the owned ThermalData store.")
      .def_prop_ro(
          "heaters",
          [](ThermalModel &self) -> pycanha::Heaters & { return self.heaters(); },
          nb::rv_policy::reference_internal,
          "Reference to the native heaters of the tmm, evaluated by the solvers.")
      .def_prop_ro(
          "solvers",
          [](ThermalModel &self) -> SolverRegistry & { return self.solvers(); },
          nb::rv_policy::reference_internal,
          "Reference to the owned SolverRegistry.")
      .def_prop_ro(
          "callbacks",
          [](ThermalModel &self) -> CallbackRegistry & {
            return self.callbacks();
          },
          nb::rv_policy::reference_internal,
          "Reference to the owned CallbackRegistry.")
      .def("build_tmm_from_gmm", &ThermalModel::build_tmm_from_gmm,
           "options"_a = pycanha::conduction::TmmBuildOptions{}, nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(),
           "Populate the tmm from the gmm: one node per ACTIVE face that "
           "carries a node number - active meaning it takes part in "
           "conduction, radiation or both - plus the in-plane and "
           "through-thickness conductors the conductively active ones imply. "
           "Capacities are exact for the geometry; nothing is triangulated "
           "unless an item is cut. The node area is not set: see "
           "pycanha_core.conduction.assign_node_areas. Requires an empty tmm; "
           "returns a TmmBuildReport. See pycanha_core.conduction.")
      .def("flatten", nb::overload_cast<>(&ThermalModel::flatten),
           "Move every submodel node to ROOT, see "
           "ThermalMathematicalModel.flatten. Returns the FlattenMapping that "
           "unflatten takes.")
      .def(
          "flatten",
          [](ThermalModel &self,
             const std::vector<pycanha::SubmodelId> &submodels,
             const std::vector<pycanha::NodeNum> &offsets) {
            return self.flatten(submodels, offsets);
          },
          "submodels"_a, "offsets"_a,
          "flatten with explicit offsets: node n of submodels[i] becomes "
          "offsets[i] + n.")
      .def("unflatten", &ThermalModel::unflatten, "mapping"_a,
           "Return to its submodel every ROOT node whose number the mapping "
           "lists, see ThermalMathematicalModel.unflatten.")
      .def("copy", &ThermalModel::copy, "new_name"_a = nb::none(),
           "with_thermal_data"_a = false,
           "An independent copy of the model and its geometry, see "
           "ThermalMathematicalModel.copy. The copy has no solvers and no "
           "callbacks.")
      .def(
          "flattened",
          [](const ThermalModel &self,
             const std::optional<std::string> &new_name,
             bool with_thermal_data) {
            return self.flattened(new_name, with_thermal_data);
          },
          "new_name"_a = nb::none(), "with_thermal_data"_a = false,
          "A flattened copy of the model and its geometry, and its "
          "FlattenMapping; this model is not changed.")
      .def(
          "flattened",
          [](const ThermalModel &self,
             const std::vector<pycanha::SubmodelId> &submodels,
             const std::vector<pycanha::NodeNum> &offsets,
             const std::optional<std::string> &new_name,
             bool with_thermal_data) {
            return self.flattened(submodels, offsets, new_name,
                                  with_thermal_data);
          },
          "submodels"_a, "offsets"_a, "new_name"_a = nb::none(),
          "with_thermal_data"_a = false,
          "A flattened copy with the offset of each submodel given, and its "
          "FlattenMapping; this model is not changed.");
}

inline void register_thermal_mathematical_model(nb::module_ &m) {
  using pycanha::ConductiveCouplings;
  using pycanha::Coupling;
  using pycanha::EntitiesHelper;
  using pycanha::ESATANReader;
  using pycanha::Formulas;
  using pycanha::Index;
  using pycanha::Node;
  using pycanha::Nodes;
  using pycanha::OneWayCouplings;
  using pycanha::Parameters;
  using pycanha::RadiativeCouplings;
  using pycanha::ThermalData;
  using pycanha::ThermalMathematicalModel;
  using pycanha::ThermalNetwork;
  using pycanha::solvers::SolverRegistry;

  using PairFlowMethod =
      double (ThermalMathematicalModel::*)(pycanha::Index, pycanha::Index);
  using GroupFlowMethod = double (ThermalMathematicalModel::*)(
      const std::vector<pycanha::Index> &, const std::vector<pycanha::Index> &);

  register_entities_helper(m);

  nb::class_<ESATANReader>(m, "ESATANReader",
                           "Reader for ESATAN TMD thermal model files.")
      .def(nb::init<ThermalMathematicalModel &>(), "model"_a,
           nb::keep_alive<1, 2>(),
           "Create a reader bound to a ThermalMathematicalModel.")
      .def("read_tmd", &ESATANReader::read_tmd, "filepath"_a, nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(),
           "Read an ESATAN TMD file into the associated model.")
      .def_rw("verbose", &ESATANReader::verbose,
              "Enable verbose logging during file reading.");

  nb::class_<ThermalMathematicalModel> cls(
      m, "ThermalMathematicalModel",
      "Top-level thermal mathematical model.\n\n"
      "Aggregates a thermal network (nodes and couplings),\n"
      "parameters, formulas, thermal data tables, and\n"
      "solver callbacks. Non-copyable.",
      nb::type_slots(tmm_gc_slots));
  cls.def(nb::init<std::string>(), "model_name"_a,
           "Create a model with an empty network.")
      .def(nb::init<std::string, std::shared_ptr<ThermalNetwork>,
                    std::shared_ptr<Parameters>, std::shared_ptr<Formulas>,
                    std::shared_ptr<ThermalData>>(),
           "model_name"_a, "network"_a, "parameters"_a, "formulas"_a,
           "thermal_data"_a, "Create a model from all existing components.")
      .def_prop_rw(
          "name",
          [](ThermalMathematicalModel &self) -> std::string & {
            return self.name;
          },
          [](ThermalMathematicalModel &self, const std::string &v) {
            self.name = v;
          },
          nb::rv_policy::reference_internal, "Model name.")
      .def_prop_rw(
          "time",
          [](ThermalMathematicalModel &self) -> double & { return self.time; },
          [](ThermalMathematicalModel &self, double value) {
            self.time = value;
          },
          nb::rv_policy::reference_internal, "Current simulation time [s].")
      .def_prop_ro(
          "network",
          [](ThermalMathematicalModel &self) -> ThermalNetwork & {
            return self.network();
          },
          nb::rv_policy::reference_internal, "Reference to the ThermalNetwork.")
      .def_prop_rw(
          "stefan_boltzmann",
          [](const ThermalMathematicalModel &self) {
            return self.stefan_boltzmann();
          },
          [](ThermalMathematicalModel &self, double value) {
            self.set_stefan_boltzmann(value);
          },
          "Stefan-Boltzmann constant [W m^-2 K^-4] of the network, see "
          "ThermalNetwork.stefan_boltzmann.")
      .def_prop_ro(
          "network_ptr",
          [](ThermalMathematicalModel &self) { return self.network_ptr(); },
          "Shared pointer to the ThermalNetwork.")
      .def_prop_ro(
          "nodes",
          [](ThermalMathematicalModel &self) -> Nodes & {
            return self.nodes();
          },
          nb::rv_policy::reference_internal,
          "Reference to the Nodes container.")
      .def_prop_ro(
          "nodes_ptr",
          [](ThermalMathematicalModel &self) { return self.nodes_ptr(); },
          "Shared pointer to the Nodes container.")
      .def_prop_ro(
          "conductive_couplings",
          [](ThermalMathematicalModel &self) -> ConductiveCouplings & {
            return self.conductive_couplings();
          },
          nb::rv_policy::reference_internal,
          "Reference to the ConductiveCouplings.")
      .def_prop_ro(
          "radiative_couplings",
          [](ThermalMathematicalModel &self) -> RadiativeCouplings & {
            return self.radiative_couplings();
          },
          nb::rv_policy::reference_internal,
          "Reference to the RadiativeCouplings.")
      .def_prop_ro(
          "one_way_couplings",
          [](ThermalMathematicalModel &self) -> OneWayCouplings & {
            return self.one_way_couplings();
          },
          nb::rv_policy::reference_internal,
          "Reference to the OneWayCouplings.")
      .def_prop_ro(
          "parameters",
          [](ThermalMathematicalModel &self) -> Parameters & {
            return self.parameters();
          },
          nb::rv_policy::reference_internal,
          "Reference to the Parameters store.")
      .def_prop_ro(
          "formulas",
          [](ThermalMathematicalModel &self) -> Formulas & {
            return self.formulas();
          },
          nb::rv_policy::reference_internal,
          "Reference to the Formulas collection.")
      .def_prop_ro(
          "thermal_data",
          [](ThermalMathematicalModel &self) -> ThermalData & {
            return self.thermal_data();
          },
          nb::rv_policy::reference_internal,
          "Reference to the ThermalData store.")
      .def_prop_ro(
          "heaters",
          [](ThermalMathematicalModel &self) -> pycanha::Heaters & {
            return self.heaters();
          },
          nb::rv_policy::reference_internal,
          "Reference to the native heaters, evaluated by the solvers.")
      .def_prop_ro(
          "solvers",
          [](ThermalMathematicalModel &self) -> SolverRegistry & {
            return self.solvers();
          },
          nb::rv_policy::reference_internal,
          "Reference to the associated SolverRegistry.")
      .def("structure_versions", &ThermalMathematicalModel::structure_versions,
           "Structure versions of the nodes and of the conductive, radiative "
           "and one-way couplings (see StructureVersions). Solvers compare "
           "them with the snapshot taken by initialize().")
      .def_prop_ro(
          "entities",
          [](ThermalMathematicalModel &self) -> EntitiesHelper & {
            return self.entities();
          },
          nb::rv_policy::reference_internal,
          "Structured helper for thermal entity lookup.")
      .def(
          "add_node",
          [](ThermalMathematicalModel &self, const Node &node) {
            self.add_node(node);
          },
          "node"_a, "Add a Node object to the model.")
      .def(
          "add_node",
          [](ThermalMathematicalModel &self, pycanha::NodeNum node_num) {
            self.add_node(static_cast<Index>(node_num));
          },
          "node_num"_a, "Add a default node by user node number.")
      .def(
          "add_node",
          [](ThermalMathematicalModel &self, const Node &node,
             pycanha::SubmodelId submodel) { self.add_node(node, submodel); },
          "node"_a, "submodel"_a,
          "Add a Node object to a submodel (0 is ROOT).")
      .def(
          "add_node",
          [](ThermalMathematicalModel &self, pycanha::NodeNum node_num,
             pycanha::SubmodelId submodel) {
            self.add_node(node_num, submodel);
          },
          "node_num"_a, "submodel"_a,
          "Add a default node to a submodel by its number there.")
      .def("add_submodel", &ThermalMathematicalModel::add_submodel, "name"_a,
           "Add an empty submodel and return its id (1, 2, ...). Names are "
           "case-insensitive and stored in lower case; they start with a "
           "letter and hold only letters, digits and '_'; 'root' is ROOT's.")
      .def("rename_submodel", &ThermalMathematicalModel::rename_submodel,
           "submodel"_a, "name"_a, "Rename a submodel; its id and nodes stay.")
      .def("remove_submodel", &ThermalMathematicalModel::remove_submodel,
           "submodel"_a,
           "Remove a submodel with all its nodes and their couplings.")
      .def("submodel_id", &ThermalMathematicalModel::submodel_id, "name"_a,
           "The id of a submodel name (any case), or None; 'root' gives 0.")
      .def("submodel_name", &ThermalMathematicalModel::submodel_name,
           "submodel"_a, "The stored (lower-case) name of a submodel.")
      .def("submodel_ids", &ThermalMathematicalModel::submodel_ids,
           "Every existing submodel id, ROOT (0) first.")
      .def("flatten",
           nb::overload_cast<>(&ThermalMathematicalModel::flatten),
           "Move the nodes of every submodel to ROOT, for tools without "
           "submodels: node n of the j-th submodel becomes j * 10**k + n, k "
           "the number of digits of the largest |number|. Couplings and "
           "formulas follow their nodes; the submodels stay registered, "
           "empty. Returns the FlattenMapping that unflatten takes.")
      .def(
          "flatten",
          [](ThermalMathematicalModel &self,
             const std::vector<pycanha::SubmodelId> &submodels,
             const std::vector<pycanha::NodeNum> &offsets) {
            return self.flatten(submodels, offsets);
          },
          "submodels"_a, "offsets"_a,
          "flatten with explicit offsets: node n of submodels[i] becomes "
          "offsets[i] + n. Every submodel with nodes needs an offset.")
      .def("unflatten", &ThermalMathematicalModel::unflatten, "mapping"_a,
           "Return to its submodel every ROOT node whose number the mapping "
           "lists (couplings and formulas follow).")
      .def(
          "flattened",
          [](const ThermalMathematicalModel &self,
             const std::optional<std::string> &new_name,
             bool with_thermal_data) {
            return self.flattened(new_name, with_thermal_data);
          },
          "new_name"_a = nb::none(), "with_thermal_data"_a = false,
          "A flattened copy of the model and its FlattenMapping; this model "
          "is not changed.")
      .def(
          "flattened",
          [](const ThermalMathematicalModel &self,
             const std::vector<pycanha::SubmodelId> &submodels,
             const std::vector<pycanha::NodeNum> &offsets,
             const std::optional<std::string> &new_name,
             bool with_thermal_data) {
            return self.flattened(submodels, offsets, new_name,
                                  with_thermal_data);
          },
          "submodels"_a, "offsets"_a, "new_name"_a = nb::none(),
          "with_thermal_data"_a = false,
          "A flattened copy with the offset of each submodel given (see "
          "flatten) and its FlattenMapping; this model is not changed.")
      .def("copy", &ThermalMathematicalModel::copy, "new_name"_a = nb::none(),
           "with_thermal_data"_a = false,
           "An independent copy of the model (name + '_copy' by default): "
           "nodes, couplings, submodels, parameters, tables, expression "
           "formulas and heater definitions; the thermal data only with "
           "with_thermal_data. Callable formulas and solvers are not "
           "copied.")
      .def(
          "add_conductive_coupling",
          [](ThermalMathematicalModel &self, pycanha::NodeNum node_1, pycanha::NodeNum node_2,
             double value) {
            self.add_conductive_coupling(static_cast<Index>(node_1),
                                         static_cast<Index>(node_2), value);
          },
          "node_1"_a, "node_2"_a, "value"_a,
          "Add a conductive coupling [W/K] between two nodes.")
      .def(
          "add_conductive_coupling",
          [](ThermalMathematicalModel &self, const Coupling &coupling) {
            self.add_conductive_coupling(coupling);
          },
          "coupling"_a, "Add a conductive coupling from a Coupling object.")
      .def(
          "add_radiative_coupling",
          [](ThermalMathematicalModel &self, pycanha::NodeNum node_1, pycanha::NodeNum node_2,
             double value) {
            self.add_radiative_coupling(static_cast<Index>(node_1),
                                        static_cast<Index>(node_2), value);
          },
          "node_1"_a, "node_2"_a, "value"_a,
          "Add a radiative coupling [m^2] between two nodes.")
      .def(
          "add_radiative_coupling",
          [](ThermalMathematicalModel &self, const Coupling &coupling) {
            self.add_radiative_coupling(coupling);
          },
          "coupling"_a, "Add a radiative coupling from a Coupling object.")
      .def("add_one_way_coupling", &ThermalMathematicalModel::add_one_way_coupling,
           "upstream"_a, "downstream"_a, "value"_a,
           "Add the one-way coupling [W/K] from upstream to downstream (see "
           "OneWayCouplings), overwriting the value of an existing one.")
      .def("flow_conductive",
           static_cast<PairFlowMethod>(
               &ThermalMathematicalModel::flow_conductive),
           "node_num_1"_a, "node_num_2"_a,
           "Compute conductive heat flow [W] between two nodes.")
      .def("flow_conductive",
           static_cast<GroupFlowMethod>(
               &ThermalMathematicalModel::flow_conductive),
           "node_nums_1"_a, "node_nums_2"_a,
           "Compute total conductive heat flow [W] between two node groups.")
      .def("flow_radiative",
           static_cast<PairFlowMethod>(
               &ThermalMathematicalModel::flow_radiative),
           "node_num_1"_a, "node_num_2"_a,
           "Compute radiative heat flow [W] between two nodes.")
      .def("flow_radiative",
           static_cast<GroupFlowMethod>(
               &ThermalMathematicalModel::flow_radiative),
           "node_nums_1"_a, "node_nums_2"_a,
           "Compute total radiative heat flow [W] between two node groups.")
      .def("flow_one_way", &ThermalMathematicalModel::flow_one_way,
           "upstream"_a, "downstream"_a,
           "Heat [W] the one-way coupling from upstream carries into "
           "downstream, G (T_upstream - T_downstream): advected, so the "
           "upstream node does not lose it.")
      .def("find_entity", &ThermalMathematicalModel::find_entity, "text"_a,
           "Resolve an entity string to an Entity, or None if invalid.")
      .def("entity", &ThermalMathematicalModel::entity, "text"_a,
           "Resolve an entity string to an Entity, raising if invalid.")
      // ── Callbacks ───────────────────────────────────────────────────
      .def("callback_solver_loop",
           &ThermalMathematicalModel::callback_solver_loop,
           "Execute all registered solver-loop callbacks.")
      .def("callback_transient_time_change",
           &ThermalMathematicalModel::callback_transient_time_change,
           "Execute all registered time-change callbacks.")
      .def("callback_transient_after_timestep",
           &ThermalMathematicalModel::callback_transient_after_timestep,
           "Execute all registered after-timestep callbacks.")
      .def(
          "read_tmd",
          [](ThermalMathematicalModel &self, const std::string &filepath,
             bool verbose) {
            ESATANReader reader(self);
            reader.verbose = verbose;
            reader.read_tmd(filepath);
          },
          "filepath"_a, "verbose"_a = false,
          "Read an ESATAN TMD file into this model.")
      .def_rw("callbacks_active", &ThermalMathematicalModel::callbacks_active,
              "Turn the user callbacks (C and Python) on or off. The model "
              "time and the formulas are updated in every callback "
              "regardless; the formulas have their own switch, "
              "Formulas.active.")
      .def_rw("c_callbacks_active",
              &ThermalMathematicalModel::c_callbacks_active,
              "Enable/disable C function-pointer callbacks.")
      .def_rw("python_callbacks_active",
              &ThermalMathematicalModel::python_callbacks_active,
              "Enable/disable Python callbacks.")
      .def_rw("python_extern_callback_solver_loop",
              &ThermalMathematicalModel::python_extern_callback_solver_loop,
              "Python callable invoked each solver iteration.")
      .def_rw("python_extern_callback_transient_time_change",
              &ThermalMathematicalModel::
                  python_extern_callback_transient_time_change,
              "Python callable invoked when simulation time changes.")
      .def_rw("python_extern_callback_transient_after_timestep",
              &ThermalMathematicalModel::
                  python_extern_callback_transient_after_timestep,
              "Python callable invoked after each transient timestep.");

  bind_add_nodes(cls, [](ThermalMathematicalModel &self, const NodeBatch &batch) {
    return self.add_nodes(batch);
  });
  // The same bulk calls as conductive_couplings.add_couplings and
  // radiative_couplings.add_couplings; the int64 overloads come first, see
  // bind_add_nodes.
  cls.def(
         "add_conductive_couplings",
         [](ThermalMathematicalModel &self, const InArray<std::int64_t> &node_1,
            const InArray<std::int64_t> &node_2, const DoubleArray &values, CouplingMerge merge) {
           return self.conductive_couplings().add_couplings(span_of(node_1), span_of(node_2),
                                                            span_of(values), merge);
         },
         "node_1"_a, "node_2"_a, "values"_a, "merge"_a = CouplingMerge::OVERWRITE,
         nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(), add_couplings_doc)
      .def(
          "add_conductive_couplings",
          [](ThermalMathematicalModel &self, const InArray<NodeNum> &node_1,
             const InArray<NodeNum> &node_2, const DoubleArray &values, CouplingMerge merge) {
            return self.add_conductive_couplings(span_of(node_1), span_of(node_2),
                                                 span_of(values), merge);
          },
          "node_1"_a, "node_2"_a, "values"_a, "merge"_a = CouplingMerge::OVERWRITE,
          nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(), add_couplings_doc)
      .def(
          "add_radiative_couplings",
          [](ThermalMathematicalModel &self, const InArray<std::int64_t> &node_1,
             const InArray<std::int64_t> &node_2, const DoubleArray &values, CouplingMerge merge) {
            return self.radiative_couplings().add_couplings(span_of(node_1), span_of(node_2),
                                                            span_of(values), merge);
          },
          "node_1"_a, "node_2"_a, "values"_a, "merge"_a = CouplingMerge::OVERWRITE,
          nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(), add_couplings_doc)
      .def(
          "add_radiative_couplings",
          [](ThermalMathematicalModel &self, const InArray<NodeNum> &node_1,
             const InArray<NodeNum> &node_2, const DoubleArray &values, CouplingMerge merge) {
            return self.add_radiative_couplings(span_of(node_1), span_of(node_2),
                                                span_of(values), merge);
          },
          "node_1"_a, "node_2"_a, "values"_a, "merge"_a = CouplingMerge::OVERWRITE,
          nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(), add_couplings_doc)
      .def(
          "add_one_way_couplings",
          [](ThermalMathematicalModel &self, const InArray<std::int64_t> &upstream,
             const InArray<std::int64_t> &downstream, const DoubleArray &values,
             CouplingMerge merge) {
            return add_one_way_couplings_int64(self.one_way_couplings(), upstream, downstream,
                                               values, merge);
          },
          "upstream"_a, "downstream"_a, "values"_a, "merge"_a = CouplingMerge::OVERWRITE,
          nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(), add_one_way_couplings_doc)
      .def(
          "add_one_way_couplings",
          [](ThermalMathematicalModel &self, const InArray<NodeNum> &upstream,
             const InArray<NodeNum> &downstream, const DoubleArray &values, CouplingMerge merge) {
            return self.add_one_way_couplings(span_of(upstream), span_of(downstream),
                                              span_of(values), merge);
          },
          "upstream"_a, "downstream"_a, "values"_a, "merge"_a = CouplingMerge::OVERWRITE,
          nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(), add_one_way_couplings_doc);

  register_thermal_model(m);
}

} // namespace pycanha::bindings::tmm
