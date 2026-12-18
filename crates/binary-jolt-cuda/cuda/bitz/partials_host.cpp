#include "partials.cuh"

extern "C" void binary_jolt_bitz_partial_host(const BitzTensorSubsetArgs* subsets,
                                              const BitzResidentColumnArgs* columns) {
  for (uint64_t group = 0; group < subsets->rows / subsets->width; ++group)
    bjc::bitz_tensor_subsets(*subsets, group);
  for (uint64_t column = 0; column < columns->columns; ++column)
    bjc::bitz_store_partial(*columns, column);
}
