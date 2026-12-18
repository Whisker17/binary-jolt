#pragma once
#include <cstddef>
#include "bitz/schedule.cuh"
#include "f128.cuh"
#ifdef __CUDACC__
#include "whir/grind.cuh"
#define BJC_TAPE __device__ inline
#else
#define BJC_TAPE inline
#endif

namespace bjc_bitz {
// The prefix matches the schedule EndState, including its pre-permuted full rate.
struct Duplex {
  uint64_t lanes[25];
  unsigned absorbed, squeezed;
  static constexpr unsigned rate = 8*bjc::DUPLEX_RATE_LANES;
  BJC_TAPE void put(uint64_t x) {
    if (absorbed == rate) absorbed = 0;
    lanes[absorbed/8] = x;
    absorbed += 8;
    squeezed = rate;
    if (absorbed == rate) bjc::keccak_f1600(lanes);
  }
  BJC_TAPE uint64_t take() {
    if (squeezed == rate) {
      if (absorbed != rate) bjc::keccak_f1600(lanes);
      squeezed = 0;
    }
    absorbed = 0;
    squeezed += 8;
    return lanes[squeezed/8-1];
  }
};
static_assert(sizeof(Duplex) == 208);

struct NonceSearch {
  template<class T>
  BJC_TAPE Status least(const T& tape, uint64_t first, Site site, SearchResult& hit) const {
    if (!site.bits || site.bits >= 64 || !site.end) return Status::BadPlan;
    for (auto n = first; n < site.end; ++n) {
      auto probe = tape.state;
      probe.put(n);
      ++hit.queries;
      if (!(probe.take() & ((uint64_t(1)<<site.bits)-1))) {
        hit.nonce = n;
        hit.found = true;
        break;
      }
    }
    return Status::Ok;
  }
};

struct Tape {
  using Field = bjc::F128;
  Duplex state;
  Field* messages;
  uint64_t capacity, written, sequence;
  const Field* sites;
  uint64_t draws, next, nonce;
  AbsorbedClaims packet;

  BJC_TAPE uint64_t position() const { return sequence; }
  BJC_TAPE const AbsorbedClaims& absorbed() const { return packet; }
  BJC_TAPE Status save(Field v) {
    if (!messages || written >= capacity) return Status::BadPlan;
    messages[written++] = v;
    return Status::Ok;
  }
  template<class T>
  BJC_TAPE Status send(const T* values, unsigned n, bool record = true) {
    if ((n && !values) || written > capacity || (record && n > capacity-written)) return Status::BadPlan;
    for (unsigned i = 0; i < n; ++i) {
      const auto v = values[i];
      state.put(v.lo);
      state.put(v.hi);
      if (record && save({v.lo,v.hi}) != Status::Ok) return Status::BadPlan;
    }
    ++sequence;
    return Status::Ok;
  }
  BJC_TAPE Status check_nonce(unsigned bits, uint64_t n) {
    state.put(n);
    if (state.take() & ((uint64_t(1)<<bits)-1)) return Status::GrindFailed;
    nonce = n;
    ++sequence;
    return Status::Ok;
  }
  BJC_TAPE Status draw(PrimeWord& v) {
    v = {state.take(),state.take()};
    ++sequence;
    return Status::Ok;
  }
  BJC_TAPE Status bind(PrimeWord q) {
    if (save({nonce,0}) != Status::Ok) return Status::BadPlan;
    // The host checks the selected prime in the receipt.
    return save({q.lo,q.hi});
  }
  BJC_TAPE Status value(PrimeWord x) { return send(&x,1); }
  BJC_TAPE Status absorb_claims(uint64_t epoch, const PrimeWord* x, unsigned n) {
    if (n > 3*AbsorbedClaims::MaxEquations) return Status::BadPlan;
    const auto status = send(x,n);
    if (status != Status::Ok) return status;
    packet = {epoch,sequence,n,{}};
    for (unsigned i = 0; i < n; ++i) packet.canonical[i] = x[i];
    return Status::Ok;
  }
  template<class Search>
  BJC_TAPE Status grind(Site site, Search& search) {
    if (!site.bits) return Status::Ok;
    SearchResult hit{};
    const auto result = search.least(*this,0,site,hit);
    if (result != Status::Ok) return result;
    if (!hit.found) return Status::GrindFailed;
    const auto status = check_nonce(site.bits,hit.nonce);
    return status == Status::Ok ? save({nonce,0}) : status;
  }
  BJC_TAPE Status grind(Site site) {
    NonceSearch search{};
    return grind(site,search);
  }
  BJC_TAPE Status challenge_vector(PrimeWord* x, unsigned n, const PrimeConstants& p) {
    for (unsigned i = 0; i < n; ++i) {
      const bjc::PrimeWide wide{{state.take(),state.take()},{state.take(),state.take()},state.take()};
      x[i] = bjc::prime_encode(bjc::prime_challenge(wide,p),p);
    }
    ++sequence;
    return Status::Ok;
  }
  template<class Search>
  BJC_TAPE Status round(const PrimeWord* wire, Site site, const PrimeConstants& p, PrimeWord* x,
                        Search& search) {
    auto status = send(wire,2);
    if (status == Status::Ok) status = grind(site,search);
    return status == Status::Ok ? challenge_vector(x,1,p) : status;
  }
  BJC_TAPE Status round(const PrimeWord* wire, Site site, const PrimeConstants& p, PrimeWord* x) {
    NonceSearch search{};
    return round(wire,site,p,x,search);
  }
  BJC_TAPE Status point(Field* x, unsigned n) {
    if (!n) return Status::Ok;
    if (!x || !sites || next >= draws) return Status::Order;
    const auto site = sites[next++];
    const auto status = grind({unsigned(site.lo),site.hi});
    if (status != Status::Ok) return status;
    for (unsigned i = 0; i < n; ++i) x[i] = {state.take(),state.take()};
    ++sequence;
    return Status::Ok;
  }
  BJC_TAPE Status head(const PrimeWord* terminal, unsigned count, Field* columns, unsigned n) {
    const auto status = send(terminal,count,false);
    if (status != Status::Ok) return status;
    return point(columns,n);
  }
  BJC_TAPE Status roots(const Field* roots, unsigned count, Field* slots, unsigned n) {
    const auto status = send(roots,count);
    return status == Status::Ok ? point(slots,n) : status;
  }
  BJC_TAPE Status quartic(const Field* wire, unsigned n, Field* out) {
    const auto status = send(wire,n);
    return status == Status::Ok ? point(out,1) : status;
  }
  BJC_TAPE Status children(const Field* values, Field* out) {
    const auto status = send(values,4);
    return status == Status::Ok ? point(out,2) : status;
  }
  BJC_TAPE Status leaves(const Field* values, unsigned count, Field* x, unsigned n) {
    if (next != draws || send(values,count) != Status::Ok) return Status::Order;
    for (unsigned i = 0; i < n; ++i) x[i] = {state.take(),state.take()};
    ++sequence;
    return Status::Ok;
  }
  BJC_TAPE Status splits(const Field* values, unsigned count) { return send(values,count); }
};
static_assert(offsetof(Tape,packet)==272 && sizeof(Tape)==488);
} // namespace bjc_bitz
#undef BJC_TAPE
