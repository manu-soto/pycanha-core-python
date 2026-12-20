#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/tmm/couplings.hpp"
#include "pycanha-core/tmm/submodels.hpp"

// A submodel id is a plain int in Python: 0 is ROOT, the named submodels
// 1..32767 (ThermalMathematicalModel.add_submodel gives them).
namespace nanobind::detail {

template <>
struct type_caster<pycanha::SubmodelId> {
  NB_TYPE_CASTER(pycanha::SubmodelId, const_name("int"))

  bool from_python(handle src, uint8_t flags,
                   cleanup_list *cleanup) noexcept {
    make_caster<std::uint16_t> raw;
    if (!raw.from_python(src, flags, cleanup)) {
      return false;
    }
    if (raw.value > pycanha::MAX_SUBMODEL_ID) {
      return false;
    }
    value = static_cast<pycanha::SubmodelId>(raw.value);
    return true;
  }

  static handle from_cpp(pycanha::SubmodelId id, rv_policy policy,
                         cleanup_list *cleanup) noexcept {
    return make_caster<std::uint16_t>::from_cpp(std::to_underlying(id), policy,
                                                cleanup);
  }
};

}  // namespace nanobind::detail

namespace nb = nanobind;
using namespace nanobind::literals;  // NOLINT(build/namespaces)

namespace pycanha::bindings::tmm {

inline void register_submodels(nb::module_ &m) {
  m.attr("ROOT_SUBMODEL") = 0;
  m.attr("MAX_SUBMODEL_ID") = pycanha::MAX_SUBMODEL_ID;
  m.attr("MAX_NODE_NUM") = pycanha::MAX_NODE_NUM;
  m.attr("MIN_NODE_NUM") = pycanha::MIN_NODE_NUM;

  m.def(
      "node_key",
      [](NodeNum number, SubmodelId submodel) {
        return node_key::make(number, submodel);
      },
      "number"_a, "submodel"_a = pycanha::ROOT_SUBMODEL,
      "The 64-bit key of node `number` of `submodel`: the number itself for "
      "ROOT, submodel * 2**48 + number + 2**47 for a named submodel.");
  m.def(
      "node_key_number", [](NodeKey key) { return node_key::number(key); },
      "key"_a, "The node number a node key holds.");
  m.def(
      "node_key_submodel",
      [](NodeKey key) { return node_key::submodel(key); }, "key"_a,
      "The submodel a node key holds (0 for ROOT).");

  nb::class_<FlattenMapping>(
      m, "FlattenMapping",
      "What ThermalMathematicalModel.flatten did: for every node it moved to "
      "ROOT, the number it got there and the key it had before, sorted by "
      "number. ThermalMathematicalModel.unflatten takes it to move the nodes "
      "back.")
      .def(nb::init<>(), "An empty mapping.")
      .def(
          "__init__",
          [](FlattenMapping *self, std::vector<NodeNum> numbers,
             std::vector<NodeKey> keys) {
            new (self) FlattenMapping{std::move(numbers), std::move(keys)};
          },
          "numbers"_a, "keys"_a,
          "A mapping of ROOT numbers to the node keys they go back to "
          "(node_key gives a key); sorted by number.")
      .def_rw("numbers", &FlattenMapping::numbers,
              "The ROOT number of each moved node.")
      .def_rw("keys", &FlattenMapping::keys,
              "The key each moved node had (and goes back to).");

  nb::class_<CouplingSm>(m, "CouplingSm",
                         "A coupling between two nodes of any submodel.")
      .def(nb::init<>(), "An empty coupling.")
      .def_rw("node_1", &CouplingSm::node_1, "Number of the first node.")
      .def_rw("node_2", &CouplingSm::node_2, "Number of the second node.")
      .def_rw("value", &CouplingSm::value, "Conductance value.")
      .def_rw("submodel_1", &CouplingSm::submodel_1,
              "Submodel of the first node.")
      .def_rw("submodel_2", &CouplingSm::submodel_2,
              "Submodel of the second node.");
}

}  // namespace pycanha::bindings::tmm
