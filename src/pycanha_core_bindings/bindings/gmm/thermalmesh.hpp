#pragma once
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include <utility>
#include <vector>

#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"

namespace nb = nanobind;
using namespace nanobind::literals;
using namespace pycanha::gmm;

// Per-primitive thermal discretization: the two UV cut vectors, the two
// per-physics active-side selectors, plus per-side (front = side1, back =
// side2) thickness, color, bulk/optical material, and the four node number fields
// plus an optional direction-2 step per side driving face -> tmm-node
// assignment.
// Validation is enforced in the C++ setters (invalid state throws).

inline void ActiveSide_b(nb::module_& m) {
  nb::enum_<ActiveSide>(
      m, "ActiveSide",
      "Which sides of a shell take part in one physics. A ThermalMesh carries "
      "one selector for radiation and one for conduction, so a side can "
      "radiate, conduct, do both or do neither.")
      .value("NONE", ActiveSide::None, "Neither side.")
      .value("SIDE1", ActiveSide::Side1, "Front side only.")
      .value("SIDE2", ActiveSide::Side2, "Back side only.")
      .value("BOTH", ActiveSide::Both, "Both sides.");
  m.def("active_side_includes", &active_side_includes, "sides"_a, "side"_a,
        "Whether side 1 or 2 is one of `sides`; False for any other side.");
}

inline void ThroughThickness_b(nb::module_& m) {
  nb::enum_<ThroughThickness>(
      m, "ThroughThickness",
      "How the conduction build joins the two sides of a face pair whose "
      "sides carry different nodes (ESATAN's through_cond).")
      .value("CONDUCTIVE_SIDES", ThroughThickness::ConductiveSides,
             "The two half-slabs in series, A / (t1/k1 + t2/k2), when both "
             "sides conduct; nothing otherwise. The default.")
      .value("BULK", ThroughThickness::Bulk,
             "The two half-slabs in series whenever both sides are active, "
             "also when a side only radiates.")
      .value("NONE", ThroughThickness::None, "No conductor through the thickness.")
      .value("EFFECTIVE", ThroughThickness::Effective,
             "A conductor of through_conductance * A and a radiative conductor "
             "of through_emittance * A, each only when not zero, whenever both "
             "sides are active.");
}

inline void ThermalMesh_b(nb::module_& m) {
  nb::class_<ThermalMesh>(
      m, "ThermalMesh",
      "Per-primitive thermal discretization (UV cuts + per-side properties + "
      "tmm-node assignment).")
      .def(nb::init<>(), "Default unit square with one face pair.")
      .def(nb::init<std::vector<double>, std::vector<double>>(), "dir1_mesh"_a,
           "dir2_mesh"_a, "Build directly from the two UV cut vectors.")
      // --- UV cuts ---
      // TODO(pycanha-core): the C++ getters return std::span<const double>;
      // copy to a list here until a binding-native accessor exists in core.
      .def_prop_rw(
          "dir1_mesh",
          [](const ThermalMesh& self) {
            const auto span = self.get_dir1_mesh();
            return std::vector<double>(span.begin(), span.end());
          },
          [](ThermalMesh& self, std::vector<double> mesh) {
            self.set_dir1_mesh(std::move(mesh));
          },
          "UV cut positions along parametric direction 1.")
      .def_prop_rw(
          "dir2_mesh",
          [](const ThermalMesh& self) {
            const auto span = self.get_dir2_mesh();
            return std::vector<double>(span.begin(), span.end());
          },
          [](ThermalMesh& self, std::vector<double> mesh) {
            self.set_dir2_mesh(std::move(mesh));
          },
          "UV cut positions along parametric direction 2.")
      .def("is_valid", &ThermalMesh::is_valid,
           "Whether the mesh definition is valid.")
      .def_prop_ro("num_face_pairs", &ThermalMesh::get_number_of_pair_faces,
                   "(len(dir1_mesh) - 1) * (len(dir2_mesh) - 1) face pairs.")
      // --- Activity, one selector per physics ---
      .def_prop_rw("radiative_active_side",
                   &ThermalMesh::get_radiative_active_side,
                   &ThermalMesh::set_radiative_active_side,
                   "Sides taking part in the radiative path (view factors, "
                   "optical properties).")
      .def_prop_rw("conductive_active_side",
                   &ThermalMesh::get_conductive_active_side,
                   &ThermalMesh::set_conductive_active_side,
                   "Sides taking part in conduction (capacitance, conductor "
                   "generation). Independent of the radiative selector.")
      .def("is_radiative_active", &ThermalMesh::is_radiative_active, "side"_a,
           "Whether side 1 or 2 takes part in the radiative path.")
      .def("is_conductive_active", &ThermalMesh::is_conductive_active, "side"_a,
           "Whether side 1 or 2 takes part in conduction.")
      .def("is_side_active", &ThermalMesh::is_side_active, "side"_a,
           "Whether side 1 or 2 takes part in either physics.")
      // --- Through the thickness ---
      .def_prop_rw("through_thickness", &ThermalMesh::get_through_thickness,
                   &ThermalMesh::set_through_thickness,
                   "How the build joins the two sides through the thickness "
                   "(ThroughThickness).")
      .def_prop_rw("through_conductance", &ThermalMesh::get_through_conductance,
                   &ThermalMesh::set_through_conductance,
                   "ThroughThickness.EFFECTIVE: conductance per unit area "
                   "[W/(m^2 K)].")
      .def_prop_rw("through_emittance", &ThermalMesh::get_through_emittance,
                   &ThermalMesh::set_through_emittance,
                   "ThroughThickness.EFFECTIVE: effective emittance of the gap, "
                   "the radiative conductor per unit area.")
      // --- Per-side thickness ---
      .def_prop_rw("side1_thick", &ThermalMesh::get_side1_thick,
                   &ThermalMesh::set_side1_thick, "Front-side thickness [m].")
      .def_prop_rw("side2_thick", &ThermalMesh::get_side2_thick,
                   &ThermalMesh::set_side2_thick, "Back-side thickness [m].")
      // --- Per-side color ---
      .def_prop_rw("side1_color", &ThermalMesh::get_side1_color,
                   &ThermalMesh::set_side1_color, "Front-side color.")
      .def_prop_rw("side2_color", &ThermalMesh::get_side2_color,
                   &ThermalMesh::set_side2_color, "Back-side color.")
      // --- Per-side bulk material (nullable / None) ---
      .def_prop_rw(
          "side1_material", &ThermalMesh::get_side1_material, &ThermalMesh::set_side1_material,
          nb::for_getter(nb::sig("def side1_material(self) -> BulkMaterial | None")),
          nb::for_setter(nb::arg("material").none()),
          "Front-side bulk material (None if unassigned).")
      .def_prop_rw(
          "side2_material", &ThermalMesh::get_side2_material, &ThermalMesh::set_side2_material,
          nb::for_getter(nb::sig("def side2_material(self) -> BulkMaterial | None")),
          nb::for_setter(nb::arg("material").none()),
          "Back-side bulk material (None if unassigned).")
      // --- Per-side optical material (nullable / None) ---
      .def_prop_rw(
          "side1_optical", &ThermalMesh::get_side1_optical, &ThermalMesh::set_side1_optical,
          nb::for_getter(nb::sig("def side1_optical(self) -> OpticalMaterial | None")),
          nb::for_setter(nb::arg("optical").none()),
          "Front-side optical material (None if unassigned).")
      .def_prop_rw(
          "side2_optical", &ThermalMesh::get_side2_optical, &ThermalMesh::set_side2_optical,
          nb::for_getter(nb::sig("def side2_optical(self) -> OpticalMaterial | None")),
          nb::for_setter(nb::arg("optical").none()),
          "Back-side optical material (None if unassigned).")
      // --- Per-face-pair optical material ---
      .def("get_face_optical", &ThermalMesh::get_face_optical, "face_pair"_a, "side"_a,
           nb::sig("def get_face_optical(self, face_pair: int, side: int) -> "
                   "OpticalMaterial | None"),
           "The optical material of one side (1 or 2) of one face pair (direction 1 "
           "fastest): its own if one was set, else the side's. Raises ValueError for a "
           "side that is not 1 or 2.")
      .def("set_face_optical", &ThermalMesh::set_face_optical, "face_pair"_a, "side"_a,
           "optical"_a.none(),
           "Give one side (1 or 2) of one face pair its own optical material; None "
           "returns it to the side's. Raises ValueError for a side that is not 1 or 2 "
           "or a face pair outside the grid.")
      .def_prop_ro("num_face_opticals", &ThermalMesh::num_face_opticals,
                   "How many face sides have an optical material of their own.")
      // --- Per-side tmm-node assignment ---
      .def_prop_rw("node1_start", &ThermalMesh::get_node1_start,
                   &ThermalMesh::set_node1_start,
                   "Front-side base node number (-1 = no node).")
      .def_prop_rw("node1_step", &ThermalMesh::get_node1_step,
                   &ThermalMesh::set_node1_step,
                   "Front-side per-face node increment (along direction 1 "
                   "when node1_dir2_step is set).")
      .def_prop_rw("node2_start", &ThermalMesh::get_node2_start,
                   &ThermalMesh::set_node2_start,
                   "Back-side base node number (-1 = no node).")
      .def_prop_rw("node2_step", &ThermalMesh::get_node2_step,
                   &ThermalMesh::set_node2_step,
                   "Back-side per-face node increment (along direction 1 "
                   "when node2_dir2_step is set).")
      .def_prop_rw(
          "node1_dir2_step", &ThermalMesh::get_node1_dir2_step,
          &ThermalMesh::set_node1_dir2_step,
          "Front-side node increment along direction 2; None (default) = "
          "node1_step * (n1 - 1), the faces numbered consecutively.")
      .def_prop_rw(
          "node2_dir2_step", &ThermalMesh::get_node2_dir2_step,
          &ThermalMesh::set_node2_dir2_step,
          "Back-side node increment along direction 2; None (default) = "
          "node2_step * (n1 - 1), the faces numbered consecutively.")
      .def("node_step", &ThermalMesh::node_step, "direction"_a, "side"_a,
           "Node increment between neighbouring faces along direction 1 or 2 "
           "on side 1 or 2, as node_of applies it.")
      .def("node_of", &ThermalMesh::node_of, "i"_a, "j"_a, "side"_a,
           "Node number for the face at subdivision (i, j) on side 1 or 2: "
           "start + i * (direction-1 step) + j * (direction-2 step).");
}
