#pragma once
#include "protocol/state.cuh"
#ifdef __CUDACC__
#include "device/sponge.cu"
#include "whir/grind.cuh"
#include "columns.cuh"
#include <cooperative_groups.h>
#define BJK_LOCAL static __device__ inline
#else
#define BJK_LOCAL inline
#endif

namespace bjk {
#ifdef __CUDACC__
using Duplex = bjg::Sponge;
BJK_LOCAL unsigned tid() { return threadIdx.x; }
BJK_LOCAL unsigned width() { return blockDim.x; }
BJK_LOCAL void sync() { __syncthreads(); }
BJK_LOCAL uint64_t timestamp() {
  uint64_t v;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
  return v;
}
#else
struct Duplex { uint64_t lanes[25]; uint32_t absorb_pos, squeeze_pos; };
BJK_LOCAL unsigned tid() { return 0; }
BJK_LOCAL unsigned width() { return 1; }
BJK_LOCAL void sync() {}
BJK_LOCAL uint64_t timestamp() { return 0; }
#endif
static_assert(sizeof(Duplex) == 208);

} // namespace bjk
#include "records/progress.cuh"
namespace bjk {
struct DrawSpec {
  uint32_t fields, count, bits, attempts;
};
struct Draw {
  DrawSpec spec;
  uint32_t reserved[12];
};
static_assert(sizeof(Draw)==64);
struct Cursor {
  uint32_t status, fields, flushed, draws, nonces, best, samples, common;
  uint64_t trials;
  uint64_t frame[3 * 65];
};

struct Binding {
  Extent extent;
  uint64_t rows[2], embed, point, weights, constants, powers, nibbles, eq, out, sums;
  uint64_t opening_eq, opening, control, duplex, instance, lanes, common;
  uint32_t y_vars, ones, ticked, fields, draws, nonces, diagnostics, fault;
  uint64_t progress, invocation;
};
static_assert(sizeof(Binding) == 224);

// T installs a device function from the same linked device image. One CTA
// participates in the callback. It publishes one challenge or a nonzero
// status. Only the first y rounds have an equality factor.
struct JointDriver {
  void* context;
  void (*bind)(void*, Duplex*, uint32_t layer, uint32_t round, const F128* coeff,
               const F128* factor, F128* challenge, uint32_t* status);
};
static_assert(sizeof(JointDriver) == 16);

struct Resident {
  Extent extent;
  uint32_t y_vars, ones, ticked;
  F128 *weights, *constants, *powers, *nibbles, *point, *eq, *rows[2], *out, *sums;
  F128 *partials, *opening, *opening_eq, *instance, *lanes;
  uint32_t *embed, *status;
  State* state;
  Cursor* cursor;
  Duplex* duplex;
  const uint64_t* labels;
  const Draw* draws;
  F128 *messages, *samples, *common, *members;
  uint16_t* nonces;
  uint64_t* times;
  uint32_t field_count, draw_count, nonce_count, fault;
  const DrawSpec* cached;
  unsigned draw_base;
  k2::Progress* progress;
  uint64_t invocation;
};

inline Resident bind_job(const Binding& b) {
  const auto base = b.control;
  auto* c = at<Cursor>(base + 524288);
  auto* wire = at<F128>(base + 7 * 1048576);
  return {b.extent, b.y_vars, b.ones, b.ticked, at<F128>(b.weights), at<F128>(b.constants),
          at<F128>(b.powers), at<F128>(b.nibbles), at<F128>(b.point), at<F128>(b.eq),
          {at<F128>(b.rows[0]), at<F128>(b.rows[1])}, at<F128>(b.out), at<F128>(b.sums),
          at<F128>(base + 1048576), at<F128>(b.opening), at<F128>(b.opening_eq),
          at<F128>(b.instance), at<F128>(b.lanes), at<uint32_t>(b.embed), &c->status,
          at<State>(base + 528384), c, at<Duplex>(b.duplex), at<uint64_t>(base),
          at<Draw>(base + 128), wire, b.diagnostics ? at<F128>(base + 540672) : nullptr,
          at<F128>(b.common), at<F128>(base + 573440),
          reinterpret_cast<uint16_t*>(wire + b.fields),
          b.diagnostics ? at<uint64_t>(base + 8 * 1048576 - 65536) : nullptr,
          b.fields, b.draws, b.nonces, b.fault, nullptr, 0, at<k2::Progress>(b.progress), b.invocation};
}
static_assert(sizeof(Cursor) <= 4096);

#ifdef __CUDACC__
// Only a standalone CTA may retain the cursor across rounds. Each such
// phase starts and ends at a frame boundary. The peer always receives the
// actual session duplex. Frames and the minimum search scratch are ephemeral.
struct RoundCache {
  Cursor cursor;
  Duplex duplex;
  DrawSpec sites[32];

  __device__ static void transfer(Cursor& dst, Duplex& out, const Cursor& src, const Duplex& in) {
    if (tid() < 25) out.lanes[tid()] = in.lanes[tid()];
    if (!tid()) {
      out.absorb_pos = in.absorb_pos;
      out.squeeze_pos = in.squeeze_pos;
      dst.status = src.status;
      dst.fields = src.fields;
      dst.flushed = src.flushed;
      dst.draws = src.draws;
      dst.nonces = src.nonces;
      dst.samples = src.samples;
      dst.common = src.common;
      dst.trials = src.trials;
    }
  }

  __device__ Resident load(Resident r) {
    // Fetch the immutable descriptors in parallel before the dependent draws.
    // The longest standalone sequence is the table suffix (y_vars - 4).
    r.draw_base = r.cursor->draws;
    if (tid() < 32 && r.draw_base + tid() < r.draw_count)
      sites[tid()] = r.draws[r.draw_base + tid()].spec;
    r.cached = sites;
    transfer(cursor, duplex, *r.cursor, *r.duplex);
    sync();
    r.cursor = &cursor;
    r.status = &cursor.status;
    r.duplex = &duplex;
    return r;
  }

  __device__ void publish(Resident r) {
    sync();
    transfer(*r.cursor, *r.duplex, cursor, duplex);
  }
};
#endif

// Two final reductions, three incoming stripe resets and one table origin
// per layer, followed by start/end pairs for the table transcript.
constexpr unsigned RESETS = 24;
constexpr unsigned TABLE_ORIGINS = RESETS + 3 * 12;
constexpr unsigned TABLE_INTERVALS = TABLE_ORIGINS + 12;

BJK_LOCAL void table_begin(Resident r, uint32_t layer) {
  if (r.times) r.times[TABLE_ORIGINS + layer] = timestamp();
}

BJK_LOCAL void table_mark(Resident r, uint32_t layer, uint32_t round, bool end) {
  if (r.times && tid() == 0) {
    const unsigned i = layer * (r.y_vars - 4) + round - 4;
    r.times[TABLE_INTERVALS + 2 * i + unsigned(end)] = timestamp() - r.times[TABLE_ORIGINS + layer];
  }
}

// Use after publishing any earlier status, before a callback or send can
// overwrite it. Every warp must finish its read before any warp continues.
BJK_LOCAL bool block_failed(const uint32_t* status) {
#ifdef __CUDACC__
  return __syncthreads_or(*status != 0);
#else
  return *status != 0;
#endif
}

BJK_LOCAL void frame(Resident r, unsigned i, F128 f) {
  auto* dst = r.cursor->frame + 3 * i;
  dst[0] = 2;
  dst[1] = f.lo;
  dst[2] = f.hi;
}

template <typename CursorRead = Cursor>
BJK_LOCAL void send(Resident r, F128 value) {
  auto& c = *r.cursor;
  const CursorRead& owner = c;
  if (owner.status) return;
  const unsigned index = owner.fields;
  if (index >= r.field_count) {
    c.status = 1;
    return;
  }
  const unsigned pending = index - c.flushed;
  if (pending >= 65) {
    c.status = 4;
    return;
  }
  frame(r, pending, value);
  r.messages[index] = value;
  c.fields = index + 1;
}

// Product and slice messages each start a fresh frame. Publish the proof
// and the overwrite words together, without reading the proof back.
template <unsigned Count>
BJK_LOCAL void send_span(Resident r, const F128* values) {
  static_assert(Count <= 65);
  auto& c = *r.cursor;
  if (!tid() && !c.status) {
    if (c.fields != c.flushed) c.status = 4;
    else if (c.fields > r.field_count || Count > r.field_count - c.fields) c.status = 1;
  }
  sync();
  if (c.status) return;
  for (unsigned i = tid(); i < Count; i += width()) {
    const F128 f = values[i];
    frame(r, i, f);
    r.messages[c.flushed + i] = f;
  }
  if (!tid()) c.fields += Count;
  sync();
}

#ifndef __CUDACC__
inline void permute(uint64_t* a) {
  for (unsigned round = 1; round <= 24; ++round) {
    uint64_t u[25];
    linear(a, u);
    chi_iota(u, a, round);
  }
}
#endif

BJK_LOCAL void absorb(Duplex& s, const uint64_t* words, unsigned n) {
#ifdef __CUDACC__
  if (tid() < 32) bjg::sponge_absorb(s, words, n);
#else
  for (unsigned i = 0; i < n; ++i) {
    if (s.absorb_pos == 128) s.absorb_pos = 0;
    s.lanes[s.absorb_pos / 8] = words[i];
    s.absorb_pos += 8;
    if (s.absorb_pos == 128) permute(s.lanes);
    s.squeeze_pos = 128;
  }
#endif
  sync();
}

BJK_LOCAL F128 squeeze(Duplex& s) {
#ifdef __CUDACC__
  if (tid() < 32) {
    const auto f = bjg::sponge_squeeze(s, 2);
    return {f.lo, f.hi};
  }
  return zero();
#else
  uint64_t words[2];
  for (auto& word : words) {
    if (s.squeeze_pos == 128) {
      if (s.absorb_pos != 128) permute(s.lanes);
      s.squeeze_pos = 0;
    }
    word = s.lanes[s.squeeze_pos / 8];
    s.squeeze_pos += 8;
    s.absorb_pos = 0;
  }
  return {words[0], words[1]};
#endif
}

BJK_LOCAL void begin_proof(Resident r) {
  auto& c = *r.cursor;
  if (!tid()) {
    c.fields = c.flushed = c.draws = c.nonces = c.samples = c.common = 0;
    c.trials = 0;
    c.status = 0;
    if (r.duplex->absorb_pos > 128 || r.duplex->squeeze_pos > 128 ||
        ((r.duplex->absorb_pos | r.duplex->squeeze_pos) & 7)) c.status = 2;
  }
  sync();
  if (c.status) return;
  absorb(*r.duplex, r.labels, r.labels[14]);
  for (unsigned i = tid(); i < r.y_vars + 3; i += width()) {
    c.frame[2 * i] = r.instance[i].lo;
    c.frame[2 * i + 1] = r.instance[i].hi;
  }
  sync();
  absorb(*r.duplex, c.frame, 2 * (r.y_vars + 3));
  absorb(*r.duplex, r.labels + 7, r.labels[15]);
  for (unsigned i = tid(); i < 27; i += width())
    frame(r, i, i < 2 ? F128{i == 0 ? r.y_vars + 3 : 12u, 0} : r.lanes[i - 2]);
  sync();
  absorb(*r.duplex, c.frame, 81);
}

// Each candidate overwrites the nonce word of the same pre-grind duplex.
// Commit only after every lower candidate in the batch has finished.
BJK_LOCAL void grind(Resident r, unsigned bits) {
  auto& c = *r.cursor;
  auto& s = *r.duplex;
  const unsigned pos = (s.absorb_pos % 128) / 8;
  const unsigned bound = 1u << (bits + 7);
  const unsigned mask = (1u << bits) - 1;
  if (!tid()) c.best = bound;
  sync();
  for (unsigned base = 0; base < bound; base += width()) {
    const unsigned candidate = base + tid();
    if (candidate < bound) {
      uint64_t a[25];
#pragma unroll
      for (unsigned j = 0; j < 25; ++j) a[j] = j == pos ? candidate : s.lanes[j];
#ifdef __CUDACC__
      if (!(bjc::grind_digest(a) & mask)) atomicMin(&c.best, candidate);
#else
      permute(a);
      if (!(a[0] & mask)) c.best = candidate;
#endif
    }
    sync();
    const unsigned best = c.best;
    sync();
    if (best < bound) break;
  }
  if (!tid() && (c.best == bound || c.nonces >= r.nonce_count)) c.status = 3;
  sync();
  if (c.status) return;
  if (!tid()) {
    r.nonces[c.nonces++] = uint16_t(c.best);
    c.frame[0] = c.best;
    c.trials += (c.best / width() + 1) * width() > bound ? bound : (c.best / width() + 1) * width();
  }
  sync();
  absorb(s, c.frame, 1);
#ifdef __CUDACC__
  if (tid() < 32) bjg::sponge_squeeze(s, 1);
#else
  if (s.absorb_pos != 128) permute(s.lanes);
  s.absorb_pos = 0;
  s.squeeze_pos = 8;
#endif
  sync();
}

#ifdef __CUDACC__
namespace local {
BJK_LOCAL F128 warp_sum(F128 v) {
  const unsigned a = __reduce_xor_sync(0xffffffffu, unsigned(v.lo));
  const unsigned b = __reduce_xor_sync(0xffffffffu, unsigned(v.lo >> 32));
  const unsigned c = __reduce_xor_sync(0xffffffffu, unsigned(v.hi));
  const unsigned d = __reduce_xor_sync(0xffffffffu, unsigned(v.hi >> 32));
  return {uint64_t(a) | (uint64_t(b) << 32), uint64_t(c) | (uint64_t(d) << 32)};
}
}  // namespace local
#endif

// Column i is (X^i)^(2^64) + X^i in the polynomial basis of f128.cuh.
// Compose with squaring by taking the even powers, extending the basis
// with X^128 = X^7 + X^2 + X + 1 before each step.
struct SubfieldMap {
  F128 column[128];
};

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr SubfieldMap subfield_map() {
  SubfieldMap basis{};
  for (unsigned i = 0; i < 64; ++i) {
    basis.column[i].lo = uint64_t(1) << i;
    basis.column[i + 64].hi = uint64_t(1) << i;
  }
  SubfieldMap map = basis;
  for (unsigned step = 0; step < 64; ++step) {
    F128 powers[255]{};
    for (unsigned i = 0; i < 128; ++i) powers[i] = map.column[i];
    for (unsigned i = 0; i < 127; ++i) {
      const auto a = powers[i], b = powers[i + 1], c = powers[i + 2], d = powers[i + 7];
      powers[i + 128] = {a.lo ^ b.lo ^ c.lo ^ d.lo, a.hi ^ b.hi ^ c.hi ^ d.hi};
    }
    for (unsigned i = 0; i < 128; ++i) map.column[i] = powers[2 * i];
  }
  for (unsigned i = 0; i < 128; ++i) {
    map.column[i].lo ^= basis.column[i].lo;
    map.column[i].hi ^= basis.column[i].hi;
  }
  return map;
}

#ifdef __CUDACC__
static __device__ const SubfieldMap subfield_test = subfield_map();
#else
constexpr SubfieldMap subfield_test = subfield_map();
#endif

// sponge_squeeze broadcasts the same scalar to the first warp.
BJK_LOCAL bool subfield(F128 s) {
#ifdef __CUDACC__
  constexpr unsigned stride = 32;
#else
  constexpr unsigned stride = 1;
#endif
  F128 sum{};
#pragma unroll 4
  for (unsigned i = tid(); i < 128; i += stride) {
    const uint64_t mask = 0ull - (((i < 64 ? s.lo : s.hi) >> (i % 64)) & 1);
    sum.lo ^= subfield_test.column[i].lo & mask;
    sum.hi ^= subfield_test.column[i].hi & mask;
  }
#ifdef __CUDACC__
  sum = local::warp_sum(sum);
#endif
  return !(sum.lo | sum.hi);
}

// The lowest successful column group already holds the full
// next duplex, including the check word and both challenge words.
BJK_LOCAL void short_draw(Resident r, unsigned bits, unsigned pending, F128* dest) {
  auto& c = *r.cursor;
  auto& s = *r.duplex;
  const unsigned start = (s.absorb_pos % 128) / 8;
  const unsigned pos = start + 3 * pending;
  const unsigned bound = 1u << (bits + 7);
  const unsigned mask = (1u << bits) - 1;
#ifdef __CUDACC__
  constexpr unsigned batch = 8;
  const unsigned group = tid() / 8, lane = tid() % 8;
  const unsigned x = lane < 5 ? lane : 0;
  columns::Five seed{};
  if (group < batch) {
#pragma unroll
    for (unsigned k = 0; k < 5; ++k) {
      const unsigned j = 5 * k + x;
      seed.v[k] = j >= start && j < pos ? c.frame[j - start] : s.lanes[j];
    }
  }
#else
  constexpr unsigned batch = 1;
#endif
  for (unsigned base = 0; base < bound; base += batch) {
#ifdef __CUDACC__
    const unsigned candidate = base + group;
    columns::Five a = seed;
    bool hit = false;
    if (group < batch) {
#pragma unroll
      for (unsigned k = 0; k < 5; ++k)
        if (5 * k + x == pos) a.v[k] = candidate;
      a = columns::permute(a, x);
      hit = !lane && !(a.v[0] & mask);
      if (hit) atomicMin(&c.best, candidate);
    }
    if (!__syncthreads_or(hit)) continue;
    if (group >= batch) return;
    const F128 rho{columns::read(a.v[0], 1), columns::read(a.v[0], 2)};
    if (candidate != c.best || lane >= 5) return;
#pragma unroll
    for (unsigned k = 0; k < 5; ++k) s.lanes[5 * k + lane] = a.v[k];
    if (lane) return;
#else
    const unsigned candidate = base;
    uint64_t a[25];
    for (unsigned j = 0; j < 25; ++j) {
      const uint64_t word = j >= start && j < pos ? c.frame[j - start] : s.lanes[j];
      a[j] = j == pos ? candidate : word;
    }
    permute(a);
    if (a[0] & mask) continue;
    for (unsigned j = 0; j < 25; ++j) s.lanes[j] = a[j];
    const F128 rho{a[1], a[2]};
#endif
    s.absorb_pos = 0;
    s.squeeze_pos = 24;
    r.nonces[c.nonces++] = uint16_t(candidate);
    c.trials += base + batch;
    c.flushed = c.fields;
    ++c.draws;
    if (r.samples) r.samples[c.samples++] = rho;
    *dest = rho;
    return;
  }
  if (!tid()) {
    c.status = 3;
    *dest = zero();
  }
}

// Thread zero samples only at existing synchronization points. Keep the
// device clock separate from event time and drain in the same diagnostic copy.
constexpr unsigned DRAW_WORDS = 6;
struct DrawTrace {
  uint64_t *dst, begin, trials, search, squeezed;

#ifdef __CUDACC__
  __device__
#endif
  void finish(const Cursor& c) const {
    if (dst) {
      const uint64_t end = timestamp();
      dst[0] = begin;
      dst[1] = search;
      dst[2] = squeezed ? squeezed : end;
      dst[3] = end;
      dst[4] = c.trials - trials;
#ifdef __CUDACC__
      dst[5] = gridDim.x;
#else
      dst[5] = 1;
#endif
    }
  }
};

BJK_LOCAL void draw(Resident r, F128* dest, unsigned count) {
  sync();
  auto& c = *r.cursor;
  DrawTrace trace{};
  if (!tid() && r.times && !r.ticked && count && c.draws < r.draw_count) {
    trace.dst = r.times + TABLE_INTERVALS + 24 * (r.y_vars - 4) + DRAW_WORDS * c.draws;
    trace.begin = timestamp();
    trace.trials = c.trials;
  }
  const unsigned pending = c.fields - c.flushed;
  DrawSpec op{};
  if (count && c.draws < r.draw_count) {
    const unsigned offset = c.draws - r.draw_base;
    op = r.cached && offset < 32 ? r.cached[offset] : r.draws[c.draws].spec;
  }
  if (!tid()) {
    if (!c.status && (pending > 65 || (count && (c.draws >= r.draw_count ||
        op.fields != c.fields || op.count != count)))) c.status = 4;
    c.best = ~0u;
  }
  sync();
  const bool small = count == 1 && !c.status && pending <= 3 && c.nonces < r.nonce_count &&
      (r.duplex->absorb_pos % 128) / 8 + 3 * pending < 16 &&
      op.attempts == 1 && op.bits > 0 && op.bits <= 2;
  if (small) {
    if (trace.dst) trace.search = timestamp();
    // The hit vote in short_draw completes all eligibility and seed reads.
    short_draw(r, op.bits, pending, dest);
    sync();
    trace.finish(c);
    return;
  }
  // The slow path can advance absorb_pos as soon as its first warp enters.
  sync();
  if (!c.status && pending) {
    absorb(*r.duplex, c.frame, 3 * pending);
    if (!tid()) c.flushed = c.fields;
    sync();
  }
  if (!count) return;
  if (!c.status) {
    if (trace.dst) trace.search = timestamp();
    if (op.bits) grind(r, op.bits);
    if (trace.dst) trace.squeezed = timestamp();
    for (unsigned i = 0; i < count && !c.status; ++i) {
      for (unsigned attempt = 0; attempt < op.attempts; ++attempt) {
        F128 f = squeeze(*r.duplex);
        sync();
        if (op.attempts > 1 && r.fault <= 4 && attempt < r.fault) f = zero();
        const bool reject = op.attempts > 1 && tid() < 32 && subfield(f);
        if (!tid()) {
          if (r.samples) r.samples[c.samples++] = f;
          dest[i] = f;
          c.best = !reject;
          if (!c.best && attempt + 1 == op.attempts) c.status = 5;
        }
        sync();
        const bool accepted = c.best;
        sync();
        if (accepted) break;
      }
    }
    if (!tid()) ++c.draws;
    sync();
  }
  if (c.status && !tid()) for (unsigned i = 0; i < count; ++i) dest[i] = zero();
  sync();
  trace.finish(c);
}

BJK_LOCAL void common_round(Resident r, uint32_t layer, uint32_t round, const F128* coeff,
                            F128* dest) {
  sync();
  auto& c = *r.cursor;
  const F128* factor = round < r.y_vars ? r.state->factor : nullptr;
  if (!tid()) {
    unsigned first = 0;
    while (first < 12 && !(r.ticked & (1u << first))) ++first;
    if (!r.common || layer < first || c.common != (layer - first) * (r.y_vars + 11) + round)
      c.status = 6;
  }
  sync();
  if (block_failed(r.status)) return;
  if (r.samples) {
    if (!tid()) {
      auto* member = r.members + 6 * c.common;
      for (unsigned i = 0; i < 4; ++i) member[i] = coeff[i];
      for (unsigned i = 0; i < 2; ++i) member[4 + i] = factor ? factor[i] : zero();
      *dest = r.common[c.common];
    }
  } else {
    const auto& driver = *reinterpret_cast<const JointDriver*>(r.common);
    if (driver.bind)
      driver.bind(driver.context, r.duplex, layer, round, coeff, factor, dest, r.status);
    else if (!tid())
      c.status = 6;
  }
  sync();
  if (!tid()) ++c.common;
  sync();
}

BJK_LOCAL void finish_proof(Resident r) {
  sync();
  auto& c = *r.cursor;
  unsigned rounds = 0;
  for (unsigned mask = r.ticked; mask; mask >>= 1) rounds += (mask & 1) * (r.y_vars + 11);
  if (!tid() && !c.status && (c.common != rounds || c.draws != r.draw_count || c.fields != r.field_count ||
      c.flushed != c.fields || c.nonces != r.nonce_count)) c.status = 7;
  if (!tid() && r.progress && !c.status) {
    auto& p = *r.progress;
    if (p.phase != k2::Native || !k2::fresh(p,r.invocation)) c.status = k2::invalid;
    else { ++p.native; p.phase = k2::Opened; }
  }
}
}  // namespace bjk

#include "protocol.cuh"
