#pragma once
#include "resident.cuh"
#include "records/header.cuh"

namespace bjk::k2 {
#include "records/ranked.cuh"

// Z retains four u32s per rank (cycle | call << 26, three word bases)
// and a record-major payload of old words followed by writer deltas.
struct Source {
  uint64_t ranked, history;
};
struct Port {
  uint8_t offset, first, reads, writes, old;
};
struct Partition {
  uint64_t init[2][25];
  Port ports[3];
  uint8_t call[2], count[2], stride, delta, writer;
};
struct Padding {
  uint64_t middle[32], output[32];
  Partition parts[2];
};
struct Records {
  Source source[2];
  uint64_t headers, s12, evaluations, nonce, completion_magic;
  uint32_t live[2], bits[2], trace_bits, ram_bits, difficulty[2];
  Padding pad;
  uint64_t fault, completion, invocation;
  uint16_t counters[2][2];
};
static_assert(sizeof(Padding) == 1360 && sizeof(Records) == 1496);

struct Population {
  uint64_t invocation;
  uint32_t live[2];
};

BJK_LOCAL Population population(const Records& r) {
  Population p{r.invocation, {r.live[0], r.live[1]}};
  current(p);
  return p;
}

namespace records {
using bjc::f128_add;
using bjc::f128_mul;
constexpr uint32_t cycle_mask = (1u << 30) - 1;
enum Failure : unsigned { Rank = 101, Flavour, Coverage, Address, Alias, Delta, DuplexState };

BJK_LOCAL void fail(uint32_t* status, Failure code) {
#ifdef __CUDACC__
  atomicCAS(status, 0u, unsigned(code));
#else
  if (!*status) *status = code;
#endif
}

BJK_LOCAL const uint64_t* payload(const Records& j, unsigned p, unsigned i) {
  return at<const uint64_t>(j.source[p].history) + uint64_t(i) * j.pad.parts[p].stride;
}

BJK_LOCAL unsigned span(const Port& port) { return port.reads ? port.reads : port.writes; }

BJK_LOCAL void project(const Records& j, unsigned first, unsigned row) {
  auto& out = at<Header>(j.headers)[row];
  const unsigned p = row >= first, i = row - p * first;
  const auto* ranks = at<const Header>(j.source[p].ranked);
  const Header rank = ranks[i];
  const unsigned cycle = ranked::cycle(rank.cycle_flags);
  if (cycle >= (1u << j.trace_bits) ||
      (i && ranked::cycle(ranks[i-1].cycle_flags) >= cycle)) {
    out = Header{Rank, {}}; return;
  }
  const auto& layout = j.pad.parts[p];
  const unsigned call = ranked::flavour(rank.cycle_flags);
  const unsigned f = call != layout.call[0];
  if (call != layout.call[f]) { out = Header{Flavour, {}}; return; }
  Header h{cycle | (1u << (30 + f)), {}};
  for (unsigned port = 0; port < 3; ++port) {
    const unsigned base = rank.bases[port];
    if (port >= layout.count[f]) {
      if (base) { out = Header{Coverage, {}}; return; }
      continue;
    }
    const unsigned words = span(layout.ports[port]);
    if (uint64_t(base) + words > (uint64_t(1) << j.ram_bits)) {
      out = Header{Address, {}}; return;
    }
    h.bases[port] = base;
  }
  out = h;
}

BJK_LOCAL bool consistent(const Header& h, const Partition& layout, const uint64_t* words) {
  // Compare only overlapping ranges. All ports of this instruction see the
  // same old memory, including a Short destination aliased with either input.
  for (unsigned b = 1; b < layout.count[h.cycle_flags >> 31]; ++b)
    for (unsigned a = 0; a < b; ++a) {
      const unsigned lo = h.bases[a] > h.bases[b] ? h.bases[a] : h.bases[b];
      const auto& pa = layout.ports[a];
      const auto& pb = layout.ports[b];
      const uint64_t na = span(pa), nb = span(pb);
      for (uint64_t x = lo; x < h.bases[a] + na && x < h.bases[b] + nb; ++x)
        if (words[pa.old + (x - h.bases[a])] != words[pb.old + (x - h.bases[b])])
          return false;
    }
  return true;
}

BJK_LOCAL void input(uint64_t* a, const uint64_t* words, const Partition& layout, unsigned f) {
#pragma unroll
  for (unsigned k = 0; k < LANES; ++k) {
    a[k] = layout.init[f][k];
#pragma unroll
    for (unsigned i = 0; i < 3; ++i) {
      const Port& port = layout.ports[i];
      const unsigned lane = k - port.first;
      if (i < layout.count[f] && lane < port.reads) a[k] ^= words[port.old + lane];
    }
  }
}

BJK_LOCAL void rounds(uint64_t* a, unsigned start) {
  uint64_t tmp[LANES];
  for (unsigned k = 1; k <= 12; ++k) {
    linear(a, tmp);
    chi_iota(tmp, a, start + k);
  }
}

BJK_LOCAL void checkpoint(const Records& j, unsigned first, unsigned row, uint32_t* status) {
  const unsigned p = row >= first, i = row - p * first;
  const auto h = at<const Header>(j.headers)[row];
  if (!(h.cycle_flags >> 30)) return fail(status, Failure(h.cycle_flags));
  const auto* words = payload(j, p, i);
  const Partition& layout = j.pad.parts[p];
  const unsigned f = h.cycle_flags >> 31;
  for (unsigned b = layout.count[f]; b < 3; ++b) {
    const auto& port = layout.ports[b];
    for (unsigned k = 0; k < span(port); ++k)
      if (words[port.old + k]) return fail(status, Coverage);
  }
  if (!consistent(h, layout, words)) return fail(status, Alias);
  uint64_t a[LANES];
  input(a, words, layout, f);
  rounds(a, 0);
#pragma unroll
  for (unsigned k = 0; k < LANES; ++k) at<uint64_t>(j.s12)[row * LANES + k] = a[k];
  rounds(a, 12);
  const auto& writer = layout.ports[layout.writer];
  for (unsigned k = 0; k < writer.writes; ++k)
    if ((words[writer.old + k] ^ a[k]) != words[layout.delta + k])
      return fail(status, Delta);
}
} // namespace records
} // namespace bjk::k2

#include "records/seed.cuh"
#include "records/launch.cuh"
#include "records/placement.cuh"
