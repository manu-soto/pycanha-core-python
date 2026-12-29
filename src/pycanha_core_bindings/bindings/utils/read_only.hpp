#pragma once

#include <cstddef>
#include <memory>

#include <Eigen/Core>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

namespace pycanha::bindings::utils {

// A const matrix as nanobind has to be given it to make a numpy view that
// Python cannot write to: from the matrix itself it makes one that it can.
template <typename Matrix>
[[nodiscard]] Eigen::Map<const Matrix> read_only(const Matrix &matrix) {
  return {matrix.data(), matrix.rows(), matrix.cols()};
}

// A numpy array with a copy of the matrix, which Python cannot write to: it
// stays as it is when the matrix changes or its memory goes. A property that
// returns it needs rv_policy::automatic: the array has its owner already.
template <typename Matrix> [[nodiscard]] auto read_only_copy(const Matrix &matrix) {
  namespace nb = nanobind;
  constexpr std::size_t dimensions = Matrix::IsVectorAtCompileTime ? 1 : 2;
  static_assert(dimensions == 1 || Matrix::IsRowMajor);
  auto copy = std::make_unique<Matrix>(matrix);
  const nb::capsule owner(copy.get(), [](void *pointer) noexcept {
    delete static_cast<Matrix *>(pointer);
  });
  const Matrix &owned = *copy.release();
  const std::size_t shape[2] = {static_cast<std::size_t>(owned.rows()),
                                static_cast<std::size_t>(owned.cols())};
  return nb::ndarray<nb::numpy, const typename Matrix::Scalar, nb::ndim<dimensions>>(
      owned.data(), dimensions, shape, owner);
}

} // namespace pycanha::bindings::utils
