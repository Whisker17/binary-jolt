#include "witness.cuh"

extern "C" void binary_jolt_bitz_witness_host(const bjc_witness::Args* args) {
  for (uint64_t i = 0; i < args->count; ++i) bjc_witness::pack(*args, i);
}
