#include "query.cuh"

extern "C" void binary_jolt_bitz_query_host(const BitzQueryArgs* request) {
  using namespace bjc_query;
  if (!request || !slot_valid(*request)) return;
  const auto& a = *request;
  if (a.operation == 1) {
    uint64_t column = 0;
    for (uint64_t k = 0; k < a.rectangles; ++k) {
      const auto* r = rectangle(a, k);
      const auto* c = cls(a, r[0]);
      const auto* cache = fields(a.p[6]) + cache_offset(a, r[0]);
      const uint64_t width = uint64_t(1) << r[2];
      for (uint64_t bit = 0; bit < width; ++bit) {
        for (uint64_t tile = 0; tile < a.tiles; ++tile) {
          PrimeBitSum even{}, odd{};
          for (uint64_t row = tile; row < c[2]; row += a.tiles) {
            const bool set = ((row_byte(a, c, r, row, bit / 8) >> (bit % 8)) & 1) != 0;
            (((row / a.tiles) & 1) ? odd : even).add_masked(cache[row], set);
          }
          if (tile == 0) {
            const bool set = ((row_byte(a, c, r, c[2], bit / 8) >> (bit % 8)) & 1) != 0;
            even.add_masked(cache[c[2] + 1], set);
          }
          even.merge(odd);
          scratch(a)[tile * a.columns + column + bit] = even.reduce(a.constants);
        }
      }
      column += width;
    }
  } else if (a.operation == 5) {
    for (uint64_t packet = 0; packet <= a.rectangles*a.tiles; ++packet) {
      PrimeWord sums[2]{};
      round_packet(a, packet, 0, 1, sums);
      for (unsigned j = 0; j < 2; ++j) scratch(a)[2*packet+j] = sums[j];
    }
  } else if (a.operation == 6) {
    PrimeWord sums[2]{};
    for (uint64_t packet = 0; packet < a.rectangles * a.tiles + 1; ++packet)
      for (unsigned j = 0; j < 2; ++j)
        sums[j] = prime_add(sums[j], scratch(a)[2 * packet + j], a.constants);
    for (unsigned j = 0; j < 2; ++j)
      writable(a.p[9])[j] = bjc::prime_decode(sums[j], a.constants);
  } else if (a.operation == 0) {
    for (uint64_t k = 0; k < a.classes; ++k) {
      const auto* c = cls(a, k);
      const uint64_t offset = cache_offset(a, k);
      for (uint64_t i = 0; i < c[2] + 2; ++i) weight_task(a, k, c, offset, i);
    }
  } else if (a.operation == 3) {
    for (uint64_t i = 0; i < prepare_tasks(a); ++i) prepare_task(a, i);
  } else if (a.operation == 7) {
    terminal(a);
  } else {
    for (uint64_t k = 0; k < a.rectangles; ++k) {
      const auto view = piece(a, k);
      for (uint64_t i = 0; i < piece_tasks(a, view); ++i) piece_task(a, view, i);
    }
  }
}
