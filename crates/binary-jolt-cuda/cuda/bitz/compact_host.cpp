#include "compact.cuh"

extern "C" void binary_jolt_bitz_compact_host(const BitzCompactArgs* request) {
  using namespace bjc_compact;
  if (!request || !slot_valid(*request)) return;
  const auto& a = *request;
  if (a.operation == CompactOperation::FirstRound || a.operation == CompactOperation::Round) {
    for (uint64_t block = 0; block < a.n[7]; ++block) {
      PrimeWord sums[2]{};
      for (uint64_t i = block; i < a.n[0]; i += a.n[7]) {
        PrimeWord values[2];
        round_task(a, i, values);
        for (unsigned k = 0; k < 2; ++k) sums[k] = prime_add(sums[k], values[k], a.constants);
      }
      for (unsigned k = 0; k < 2; ++k) {
        if (a.n[7] == 1)
          writable(a.p[9])[k] = bjc::prime_decode(sums[k], a.constants);
        else
          writable(a.p[8])[2 * block + k] = sums[k];
      }
    }
  } else if (a.operation == CompactOperation::Reduce) {
    PrimeWord sums[2]{};
    for (uint64_t block = 0; block < a.n[7]; ++block)
      for (unsigned k = 0; k < 2; ++k)
        sums[k] = prime_add(sums[k], fields(a.p[8])[2 * block + k], a.constants);
    for (unsigned k = 0; k < 2; ++k) writable(a.p[9])[k] = bjc::prime_decode(sums[k], a.constants);
  } else {
    for (uint64_t i = 0; i < a.n[0]; ++i) task(a, i);
  }
}
