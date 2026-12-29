#pragma once
#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "bindings/gmm/trimesh.hpp"
#include "bindings/utils/logger.hpp"
#include "pycanha-core/gmm/edge_interface.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/lumped_solid.hpp"
#include "pycanha-core/gmm/non_geometric_node.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"

namespace nb = nanobind;
using namespace nanobind::literals;
using namespace pycanha::gmm;

// Object-centric scene container. HAS-A root GeometryGroup; group-style methods
// forward to it. Registration assigns ids/owning-model and enforces name
// uniqueness. Lookups return the concrete Python subclass (Geometry is
// polymorphic).

// What a geometry model holds beside its scene tree, which the conduction
// build adds to the network: nodes without geometry, fused edge interfaces and
// lumped solids.
inline void ModelEntities_b(nb::module_& m) {
  nb::class_<NonGeometricNode>(
      m, "NonGeometricNode",
      "A thermal node with no geometry (ESATAN's NON_GEOMETRIC_THERMAL_NODE): "
      "the build adds it as a diffusive node with its capacity, at its "
      "position, with no area. Its capacity is volume x the bulk's density x "
      "specific heat when it has a bulk (following the bulk's specific-heat "
      "table), capacitance otherwise.")
      .def(
          "__init__",
          [](NonGeometricNode* self, std::string name, pycanha::NodeNum node_number,
             double capacitance, double volume,
             std::shared_ptr<BulkMaterial> bulk, const pycanha::Point3D& position,
             std::string label) {
            new (self) NonGeometricNode{.name = std::move(name),
                                        .node_number = node_number,
                                        .capacitance = capacitance,
                                        .volume = volume,
                                        .bulk = std::move(bulk),
                                        .position = position,
                                        .label = std::move(label)};
          },
          "name"_a, "node_number"_a, "capacitance"_a = 0.0, "volume"_a = 0.0,
          "bulk"_a = nb::none(), "position"_a = pycanha::Point3D::Zero().eval(),
          "label"_a = "")
      .def_rw("name", &NonGeometricNode::name)
      .def_rw("node_number", &NonGeometricNode::node_number)
      .def_rw("capacitance", &NonGeometricNode::capacitance, "[J/K], without a bulk.")
      .def_rw("volume", &NonGeometricNode::volume, "[m^3], with the bulk.")
      .def_rw("bulk", &NonGeometricNode::bulk, "BulkMaterial or None.")
      .def_rw("position", &NonGeometricNode::position,
              "Where the node is shown and reported [m].")
      .def_rw("label", &NonGeometricNode::label)
      .def("capacity", &NonGeometricNode::capacity,
           "The capacity [J/K] from the numbers.")
      .def("__repr__", [](const NonGeometricNode& node) {
        return "<NonGeometricNode '" + node.name + "' " +
               std::to_string(node.node_number) + ">";
      });

  nb::class_<EdgeInterface>(
      m, "EdgeInterface",
      "A fused joint between two items along a straight stretch of an edge "
      "they share (ESATAN's DEFINE_CONDUCTIVE_INTERFACE, connect_type FUSED). "
      "start and end are in the frame of `first`; every pair of edge cells "
      "whose segments along the stretch overlap gets one conductor, their "
      "halves in series.")
      .def(
          "__init__",
          [](EdgeInterface* self, std::string name, std::string first,
             std::string second, const pycanha::Point3D& start,
             const pycanha::Point3D& end) {
            new (self) EdgeInterface{.name = std::move(name),
                                     .first = std::move(first),
                                     .second = std::move(second),
                                     .start = start,
                                     .end = end};
          },
          "name"_a, "first"_a, "second"_a, "start"_a, "end"_a)
      .def_rw("name", &EdgeInterface::name)
      .def_rw("first", &EdgeInterface::first)
      .def_rw("second", &EdgeInterface::second)
      .def_rw("start", &EdgeInterface::start)
      .def_rw("end", &EdgeInterface::end)
      .def("__repr__", [](const EdgeInterface& joint) {
        return "<EdgeInterface '" + joint.name + "' " + joint.first + " - " +
               joint.second + ">";
      });

  nb::class_<LumpedSolid> solid(
      m, "LumpedSolid",
      "A lumped-parameter box or solid cylinder (or sector) cut into cells "
      "(ESATAN's SOLID_RECTANGLE_POINTS / SOLID_CYLINDER_POINTS). Each cell is "
      "a volume node; each boundary cell face a surface node, a shell of the "
      "scene (surface_group makes them). Volume nodes first from first_node "
      "by node_step, then the surface nodes. The points are in the frame of "
      "the scene geometry named `frame` (the root's when none).");
  nb::enum_<LumpedSolid::Shape>(solid, "Shape")
      .value("BOX", LumpedSolid::Shape::Box)
      .value("CYLINDER", LumpedSolid::Shape::Cylinder);
  nb::class_<LumpedSolid::Cell>(solid, "Cell", "One volume cell.")
      .def_ro("node", &LumpedSolid::Cell::node)
      .def_ro("volume", &LumpedSolid::Cell::volume, "[m^3]")
      .def_ro("centre", &LumpedSolid::Cell::centre, "In the solid's frame [m].");
  nb::class_<LumpedSolid::Surface>(solid, "Surface", "One boundary face.")
      .def_ro("node", &LumpedSolid::Surface::node)
      .def_ro("primitive", &LumpedSolid::Surface::primitive,
              "The face, its outward normal on side 1, in the solid's frame.");
  solid
      .def_static("box", &LumpedSolid::box, "name"_a, "corner"_a, "end_1"_a,
                  "end_2"_a, "end_3"_a, "cells"_a, "first_node"_a, "node_step"_a,
                  "bulk"_a,
                  "A box: a corner and the ends of its three orthogonal edges "
                  "from it (directions 1, 2, 3).")
      .def_static("cylinder", &LumpedSolid::cylinder, "name"_a, "base_centre"_a,
                  "top_centre"_a, "radius_point"_a, "cells"_a, "first_node"_a,
                  "node_step"_a, "bulk"_a, "end_point"_a = nb::none(),
                  "A solid cylinder; with end_point, the sector from the radius "
                  "point to it, counter-clockwise about the axis.")
      .def_prop_ro("name", &LumpedSolid::name)
      .def_prop_ro("shape", &LumpedSolid::shape)
      .def_prop_ro("points", &LumpedSolid::points)
      .def_prop_ro("cells", &LumpedSolid::cells)
      .def_prop_ro("first_node", &LumpedSolid::first_node)
      .def_prop_ro("node_step", &LumpedSolid::node_step)
      .def_prop_rw("bulk", &LumpedSolid::bulk, &LumpedSolid::set_bulk)
      .def_prop_rw("frame", &LumpedSolid::frame, &LumpedSolid::set_frame)
      .def_prop_rw("section_divisions", &LumpedSolid::section_divisions,
                   &LumpedSolid::set_section_divisions,
                   "0: a cylinder's cells conduct by the exact far field; N: by "
                   "ESATAN-TMS's discretisation of it (N = 12), for a reader that "
                   "must give its results.")
      .def_prop_ro("is_sector", &LumpedSolid::is_sector)
      .def_prop_ro("sweep", &LumpedSolid::sweep, "Cylinder angle [rad].")
      .def_prop_ro("volume_count", &LumpedSolid::volume_count)
      .def("volume_node", &LumpedSolid::volume_node, "i"_a, "j"_a, "k"_a)
      .def_prop_ro("first_surface_node", &LumpedSolid::first_surface_node)
      .def("volume_cells", &LumpedSolid::volume_cells, "Every volume cell.")
      .def("surfaces", &LumpedSolid::surfaces, "Every boundary face.")
      .def("surface_group", &LumpedSolid::surface_group, "optical"_a = nb::none(),
           "The scene group of the surfaces, to add to the model.")
      .def("__repr__", [](const LumpedSolid& value) {
        return "<LumpedSolid '" + value.name() + "' " +
               std::to_string(value.volume_count()) + " cells>";
      });
}

inline void GeometryModel_b(nb::module_& m) {
  nb::class_<GeometryModel>(
      m, "GeometryModel",
      "Top-level scene container: registers geometry, resolves names, owns the "
      "world mesh.")
      .def(nb::init<std::string>(), "name"_a, "Create a named geometry model.")
      .def_prop_ro("name", &GeometryModel::name, "Model name.")
      .def("add", &GeometryModel::add, "object"_a, "parent_name"_a = "",
           "Register an object (and its subtree) under parent_name (root when "
           "empty).")
      .def(
          "contains",
          [](const GeometryModel& self, const std::string& name) {
            return self.contains(name);
          },
          "name"_a, "Whether a geometry with this name is registered.")
      .def(
          "contains",
          [](const GeometryModel& self,
             const std::shared_ptr<Geometry>& object) {
            return self.contains(object);
          },
          "object"_a, "Whether this object is registered.")
      .def("get", &GeometryModel::get, "name"_a,
           nb::sig("def get(self, name: str) -> Geometry | None"),
           "Get a geometry by name (None if absent).")
      .def("get_item", &GeometryModel::get_item, "name"_a,
           nb::sig("def get_item(self, name: str) -> GeometryItem | None"),
           "Get a GeometryItem by name (None if absent or wrong kind).")
      .def("get_group", &GeometryModel::get_group, "name"_a,
           nb::sig("def get_group(self, name: str) -> GeometryGroup | None"),
           "Get a GeometryGroup by name (None if absent or wrong kind).")
      .def("get_cut_group", &GeometryModel::get_cut_group, "name"_a,
           nb::sig("def get_cut_group(self, name: str) -> GeometryGroupCutted | None"),
           "Get a GeometryGroupCutted by name (None if absent or wrong kind).")
      .def(
          "remove",
          [](GeometryModel& self, const std::string& name) {
            self.remove(name);
          },
          "name"_a, "Remove a geometry (and its subtree) by name.")
      .def(
          "remove",
          [](GeometryModel& self, const std::shared_ptr<Geometry>& object) {
            self.remove(object);
          },
          "object"_a, "Remove a geometry (and its subtree).")
      .def("rename", &GeometryModel::rename, "current_name"_a, "new_name"_a,
           "Rename a registered geometry.")
      .def("reparent", &GeometryModel::reparent, "name"_a, "new_parent_name"_a,
           "Move a geometry under a new parent group.")
      .def_prop_ro(
          "children",
          [](const GeometryModel& self) {
            nb::list out;
            for (const auto& child : self.children()) {
              out.append(child);
            }
            return out;
          },
          "Immediate children of the root group.")
      .def("children_recursive", &GeometryModel::children_recursive,
           "All geometries in the tree (depth-first).")
      .def_prop_rw("default_mesh_options", &GeometryModel::default_mesh_options,
                   &GeometryModel::set_default_mesh_options,
                   "Default MeshOptions applied to items without an override.")
      .def("get_structure_version", &GeometryModel::get_structure_version,
           "Monotonic version bumped on every structural / content change.")
      .def("notify_content_changed", &GeometryModel::notify_content_changed,
           "Mark caches dirty after an external content edit.")
      .def_prop_ro(
          "mesh", [](const GeometryModel& self) { return pycanha::bindings::gmm::detail::shared_mesh(self.mesh_ptr()); },
          "World mesh as float32 (TriMeshF); lazily built and cached. A mesh "
          "you hold, or an array of it, stays as it is after an edit: ask for "
          "the mesh again to get the new one.")
      .def("create_mesh", &GeometryModel::create_mesh, nb::call_guard<pycanha::bindings::utils::LogDrainGuard>(),
           "Force a full rebuild of the world mesh.")
      .def("invalidate_mesh", &GeometryModel::invalidate_mesh,
           "Mark the world mesh dirty without rebuilding.")
      .def_prop_ro(
          "root_group_mesh",
          [](const GeometryModel& self) { return pycanha::bindings::gmm::detail::shared_mesh(self.root_group()->mesh_ptr()); },
          "Float64 root-group mesh (TriMeshD), before float32 cast.")
      .def_prop_ro("root_group", &GeometryModel::root_group,
                   "The root GeometryGroup.")
      .def(
          "faces_of_node",
          [](const GeometryModel& self, pycanha::NodeNum node_num) {
            // TODO(pycanha-core): span<const FaceId> copied to a list of ints;
            // a binding-native accessor in core would remove this.
            nb::list out;
            for (const auto& face_id : self.faces_of_node(node_num)) {
              out.append(static_cast<pycanha::MeshIndex>(face_id));
            }
            return out;
          },
          "node_num"_a,
          "Face ids assigned to a node number (built at mesh build).")
      .def(
          "mesh_parts",
          [](const GeometryModel& self,
             const std::vector<std::string>& split) {
            return self.mesh_parts(std::span<const std::string>(split));
          },
          "split"_a = std::vector<std::string>{},
          "Split the model mesh into rigid ScenePart pieces for the raytracer: "
          "one part per named geometry in `split` (its subtree, in its local "
          "frame) plus a remainder part in the world frame. Face ids stay "
          "global across parts. Built from the same resolution walk as mesh(), "
          "so a cut group inside a part is cut by exactly the cutters it would "
          "be in the model, and a split target may sit inside a cut group. A "
          "cutter reaching across a part boundary is baked into the part it "
          "cuts -- right for a fixed configuration, wrong for an articulated "
          "one -- so it is logged.")
      .def("material_table", &GeometryModel::material_table,
           "Build the per-face MaterialTable (optical material + activity) "
           "from the per-side ThermalMesh data.")
      // --- What the conduction build adds beside the scene ---
      .def("add_non_geometric_node", &GeometryModel::add_non_geometric_node,
           "node"_a, "Add a node without geometry (names are unique).")
      .def_prop_ro(
          "non_geometric_nodes",
          [](const GeometryModel& self) {
            const auto nodes = self.non_geometric_nodes();
            return std::vector<NonGeometricNode>(nodes.begin(), nodes.end());
          },
          "The nodes without geometry (copies; add or remove through the "
          "model).")
      .def("remove_non_geometric_node", &GeometryModel::remove_non_geometric_node,
           "name"_a)
      .def("add_edge_interface", &GeometryModel::add_edge_interface, "joint"_a,
           "Add a fused edge interface (names are unique).")
      .def_prop_ro(
          "edge_interfaces",
          [](const GeometryModel& self) {
            const auto joints = self.edge_interfaces();
            return std::vector<EdgeInterface>(joints.begin(), joints.end());
          },
          "The fused edge interfaces (copies).")
      .def("remove_edge_interface", &GeometryModel::remove_edge_interface,
           "name"_a)
      .def("add_lumped_solid", &GeometryModel::add_lumped_solid, "solid"_a,
           "Add a lumped solid (names are unique); its surfaces are added to "
           "the scene apart (LumpedSolid.surface_group).")
      .def_prop_ro(
          "lumped_solids",
          [](const GeometryModel& self) {
            const auto solids = self.lumped_solids();
            return std::vector<LumpedSolid>(solids.begin(), solids.end());
          },
          "The lumped solids (copies).")
      .def("remove_lumped_solid", &GeometryModel::remove_lumped_solid, "name"_a)
      .def("set_temperature_table", &GeometryModel::set_temperature_table,
           "name"_a, "table"_a,
           "A table of a property against the temperature [K], given to the "
           "tmm's parameters by the build unless they hold one of that name.")
      .def_prop_ro("temperature_tables", &GeometryModel::temperature_tables,
                   "The temperature tables by name (a copy).")
      .def("remove_temperature_table", &GeometryModel::remove_temperature_table,
           "name"_a);
}
