#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

namespace nb = nanobind;

namespace pycanha::bindings::tmm {

template <typename T>
using PlainArray = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// An array of integers. numpy converts another dtype by cutting decimals off
// and by wrapping what does not fit: node 1.7 would be node 1. The caster below
// notes what the conversion changed, and span_of() refuses the array for it.
template <typename T> class IntegerArray : public PlainArray<T> {
public:
  IntegerArray() = default;
  explicit IntegerArray(const PlainArray<T> &array, std::optional<std::string> changed = {})
      : PlainArray<T>(array), _changed(std::move(changed)) {}

  void check() const {
    if (_changed.has_value()) {
      throw std::invalid_argument(
          std::format("expected an array of {}-bit integers, got {}", 8 * sizeof(T), *_changed));
    }
  }

private:
  std::optional<std::string> _changed;
};

// Arrays read in place: a C-contiguous 1-D array of the exact dtype passes
// without a copy; anything else is converted once by nanobind.
template <typename T>
using InArray = std::conditional_t<std::integral<T>, IntegerArray<T>, PlainArray<T>>;
using DoubleArray = InArray<double>;
using OptionalDoubleArray = std::optional<DoubleArray>;

template <typename T> [[nodiscard]] std::span<const T> span_of(const PlainArray<T> &array) {
  return {array.data(), array.shape(0)};
}

template <typename T> [[nodiscard]] std::span<const T> span_of(const IntegerArray<T> &array) {
  array.check();
  return {array.data(), array.shape(0)};
}

[[nodiscard]] inline std::span<const double> span_of(const OptionalDoubleArray &array) {
  return array.has_value() ? span_of(*array) : std::span<const double>{};
}

// Whether `value` is an integer that T holds.
template <std::integral T, typename Source> [[nodiscard]] bool holds(Source value) {
  if constexpr (std::floating_point<Source>) {
    return std::trunc(value) == value &&
           value >= static_cast<Source>(std::numeric_limits<T>::min()) &&
           value < std::ldexp(Source{1}, std::numeric_limits<T>::digits);
  } else {
    return std::in_range<T>(value);
  }
}

// The first value of an array of Source that T does not hold.
template <std::integral T, typename Source, typename Array>
[[nodiscard]] std::optional<std::string> first_changed(const Array &array) {
  const auto *data = static_cast<const Source *>(array.data());
  for (std::size_t i = 0; i < array.shape(0); ++i) {
    const Source value = data[static_cast<std::int64_t>(i) * array.stride(0)];
    if (!holds<T>(value)) {
      return std::format("{}", value);
    }
  }
  return std::nullopt;
}

// Whether an array holds floats that are not a double or a float, as float16.
template <typename Array> [[nodiscard]] bool holds_other_floats(const Array &array) {
  return array.dtype().code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float) &&
         array.dtype() != nb::dtype<double>() && array.dtype() != nb::dtype<float>();
}

// The same as first_changed() for an array of any other dtype.
template <std::integral T, typename Array>
[[nodiscard]] std::optional<std::string> first_changed_of_any(const Array &array) {
  std::optional<std::string> changed;
  const auto check = [&]<typename... Sources>(std::type_identity<Sources>...) {
    return ((array.dtype() == nb::dtype<Sources>() &&
             (changed = first_changed<T, Sources>(array), true)) ||
            ...);
  };
  const bool known =
      check(std::type_identity<double>{}, std::type_identity<float>{},
            std::type_identity<std::int64_t>{}, std::type_identity<std::uint64_t>{},
            std::type_identity<std::int32_t>{}, std::type_identity<std::uint32_t>{},
            std::type_identity<std::int16_t>{}, std::type_identity<std::uint16_t>{},
            std::type_identity<std::int8_t>{}, std::type_identity<std::uint8_t>{});
  if (!known && array.shape(0) > 0 &&
      array.dtype().code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool)) {
    return "numbers of a type that is not read";
  }
  return changed;
}

// A numpy array that owns `values`.
template <typename T>
[[nodiscard]] nb::ndarray<nb::numpy, T, nb::ndim<1>> to_numpy(std::vector<T> values) {
  auto *owned = new std::vector<T>(std::move(values));
  nb::capsule owner(owned, [](void *pointer) noexcept {
    delete static_cast<std::vector<T> *>(pointer);
  });
  const std::size_t shape[1] = {owned->size()};
  return nb::ndarray<nb::numpy, T, nb::ndim<1>>(owned->data(), 1, shape, owner);
}

// A read-only numpy view of values that live as long as the Python object
// `owner`.
template <typename T>
[[nodiscard]] nb::ndarray<nb::numpy, const T, nb::ndim<1>> view_of(std::span<const T> values,
                                                                    nb::handle owner) {
  const std::size_t shape[1] = {values.size()};
  return nb::ndarray<nb::numpy, const T, nb::ndim<1>>(values.data(), 1, shape, owner);
}

template <typename T>
[[nodiscard]] nb::ndarray<nb::numpy, const T, nb::ndim<1>> view_of(const std::vector<T> &values,
                                                                    nb::handle owner) {
  return view_of(std::span<const T>(values), owner);
}

} // namespace pycanha::bindings::tmm

template <typename T>
struct nanobind::detail::type_caster<pycanha::bindings::tmm::IntegerArray<T>> {
  using Plain = pycanha::bindings::tmm::PlainArray<T>;
  using Any = nanobind::ndarray<nanobind::ro, nanobind::ndim<1>, nanobind::device::cpu>;
  NB_TYPE_CASTER(pycanha::bindings::tmm::IntegerArray<T>, make_caster<Plain>::Name)

  bool from_python(handle source, std::uint32_t flags, cleanup_list *cleanup) noexcept {
    make_caster<Plain> plain;
    if (plain.from_python(source, flags & ~static_cast<std::uint32_t>(cast_flags::convert),
                          cleanup)) {
      value = Value(plain.value);
      return true;
    }
    make_caster<Any> any;
    if (!any.from_python(source, 0, cleanup) || !plain.from_python(source, flags, cleanup)) {
      return false;
    }
    if (pycanha::bindings::tmm::holds_other_floats(any.value)) {
      make_caster<pycanha::bindings::tmm::PlainArray<double>> doubles;
      if (!doubles.from_python(source, flags, cleanup)) {
        return false;
      }
      value = Value(plain.value, pycanha::bindings::tmm::first_changed<T, double>(doubles.value));
      return true;
    }
    value = Value(plain.value, pycanha::bindings::tmm::first_changed_of_any<T>(any.value));
    return true;
  }
};
