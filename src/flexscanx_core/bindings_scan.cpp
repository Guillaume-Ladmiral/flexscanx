#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>

#include "bindings_scan_internal.hpp"

namespace flexscanx_pybind {

namespace {

// Public scans supply int32/float64 arrays, and simulation code also uses
// ordinary lists. Keep those paths cheap and check other scalar types before casting.
template <typename T> std::vector<T> scan_values(py::sequence values, const py::dict &settings) {
  using Array = py::array_t<T, py::array::c_style>;
  if (Array::check_(values)) {
    const auto array = py::reinterpret_borrow<Array>(values);
    if (array.ndim() != 1)
      throw py::value_error("observed and expected must be one-dimensional");
    return {array.data(), array.data() + array.size()};
  }
  const bool is_counts = std::is_same_v<T, int>;
  if (PyList_CheckExact(values.ptr()) &&
      std::all_of(values.begin(), values.end(), [=](py::handle item) {
        return PyLong_CheckExact(item.ptr()) || (!is_counts && PyFloat_CheckExact(item.ptr()));
      }))
    return values.cast<std::vector<T>>();
  auto utils = py::module_::import("flexscanx._utils");
  py::object array;
  if constexpr (std::is_same_v<T, int>) {
    array = utils.attr("validate_observed_array")(values);
  } else {
    array = scan_model(settings) == "BINOMIAL" ? utils.attr("validate_binomial_population")(values)
                                               : utils.attr("_as_real_array")(values, "expected");
  }
  if (array.attr("ndim").cast<int>() != 1)
    throw py::value_error("observed and expected must be one-dimensional");
  return array.cast<std::vector<T>>();
}

} // namespace

void register_scan_bindings(py::module_ &m) {
  m.def(
      "ScanSlice",
      [](py::capsule cap, py::sequence observed, py::sequence expected, py::dict settings) {
        auto *handle = cap.get_pointer<PreHandle>();
        return execute_scan_slice(handle, scan_values<int>(observed, settings),
                                  scan_values<double>(expected, settings), settings);
      },
      py::arg("handle"), py::arg("observed"), py::arg("expected"), py::arg("settings"));
}

} // namespace flexscanx_pybind
