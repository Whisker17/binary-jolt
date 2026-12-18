#pragma once

#include "prime/prime.cuh"

#ifdef __CUDACC__
#define BITZ_PRIME __device__ inline
#else
#define BITZ_PRIME inline
#endif

namespace bjc_bitz {
using bjc::PrimeWord;
using bjc::PrimeConstants;

enum class Status : unsigned {
  Ok, BadPlan = 0x10001, Work, RawDraws, Candidates, Range, NonceOutOfRange, Transcript, Stale, Order, Residual,
  RetryExhausted, GrindFailed, SearchFailed, SingleAttempt
};

BITZ_PRIME unsigned width(PrimeWord x) {
  unsigned n = 0;
  while (x.hi) { ++n; x.hi >>= 1; }
  if (n) return n + 64;
  while (x.lo) { ++n; x.lo >>= 1; }
  return n;
}

BITZ_PRIME PrimeWord shr(PrimeWord x) {
  return {(x.lo >> 1) | (x.hi << 63), x.hi >> 1};
}

BITZ_PRIME PrimeConstants constants(PrimeWord q) {
  uint64_t inv = 1;
  for (unsigned i = 0; i < 6; ++i) inv *= 2 - q.lo * inv;
  PrimeConstants p{q, {}, {}, -inv};
  // 2^64 is below every admitted modulus.
  p.r = {0, 1};
  for (unsigned i = 0; i < 64; ++i) p.r = prime_add(p.r, p.r, p);
  p.r2 = p.r;
  for (unsigned i = 0; i < 128; ++i) p.r2 = prime_add(p.r2, p.r2, p);
  return p;
}

struct Price {
  PrimeWord start;
  unsigned bits[4];
};

struct PrimePlan {
  PrimeWord low, high;
  unsigned bases, candidates, raw_draws, attempts;
  Price prices[13];
  uint64_t nonce_limit;
  unsigned max_bits, rate, primes[55], projection, price_count, products[129];

  BITZ_PRIME uint64_t bound(unsigned bits) const {
    return bits ? nonce_limit >> (max_bits-bits) : 0;
  }
};

BITZ_PRIME bool sieved(PrimeWord n, const PrimePlan& plan) {
  for (auto d : plan.primes) {
    if (!d) break;
    const auto radix = (UINT64_MAX % d + 1) % d;
    if ((n.hi % d * radix + n.lo % d) % d == 0) return true;
  }
  return false;
}

// Four-bit sliding windows keep the number of products inside the meter's bound.
BITZ_PRIME PrimeWord power(PrimeWord base, PrimeWord exponent, const PrimeConstants& p) {
  PrimeWord odd[8];
  odd[0] = base;
  const auto square = prime_mul(base, base, p);
  for (unsigned i = 1; i < 8; ++i) odd[i] = prime_mul(odd[i-1], square, p);
  auto value = p.r;
  const auto bit = [&](unsigned i) {
    return unsigned(((i < 64 ? exponent.lo : exponent.hi) >> (i % 64)) & 1);
  };
  unsigned top = width(exponent);
  while (top) {
    unsigned low = top - 1;
    if (bit(low)) {
      low = top > 4 ? top - 4 : 0;
      while (!bit(low)) ++low;
    }
    unsigned window = 0;
    while (top > low) {
      window = 2 * window + bit(--top);
      value = prime_mul(value, value, p);
    }
    if (window) value = prime_mul(value, odd[window / 2], p);
  }
  return value;
}

BITZ_PRIME bool strong_test(const PrimeConstants& p, PrimeWord base) {
  auto odd = prime_sub_raw(p.q, {1,0});
  unsigned s = 0;
  while (!(odd.lo & 1)) { odd = shr(odd); ++s; }
  auto x = power(prime_encode(base, p), odd, p);
  if (prime_zero(prime_sub_raw(x, p.r))) return true;
  const auto minus_one = prime_neg(p.r,p);
  for (unsigned i = 0; i < s; ++i) {
    if (prime_zero(prime_sub_raw(x, minus_one))) return true;
    if (i + 1 < s) x = prime_mul(x,x,p);
  }
  return false;
}

// The writer supplies the scaled P5 reservation and costs at entry.
// The sieve cost includes all small primes, including 2.
struct PrimeMeter {
  PrimeWord remaining, sieve, product, permutation;
  unsigned absorbed, squeezed, rate;

  BITZ_PRIME bool debit(PrimeWord weight, unsigned count = 1) {
    auto amount = bjc::prime_mul64(weight.lo,count);
    const auto high = bjc::prime_mul64(weight.hi,count);
    if (high.hi || amount.hi > UINT64_MAX - high.lo) return false;
    amount.hi += high.lo;
    if (!prime_ge(remaining,amount)) return false;
    remaining = prime_sub_raw(remaining,amount);
    return true;
  }

  BITZ_PRIME bool advance(bool absorb, unsigned bytes) {
    const auto end = (absorb ? absorbed : squeezed) + bytes - 1;
    absorbed = absorb ? end % rate + 1 : 0;
    squeezed = absorb ? rate : end % rate + 1;
    return debit(permutation,end / rate);
  }
};

template<class Cursor>
BITZ_PRIME Status below(Cursor& cursor, PrimeMeter& meter, PrimeWord bound, unsigned attempts,
                        unsigned& remaining, PrimeWord& value) {
  if (prime_zero(bound)) return Status::BadPlan;
  const auto bits = width(prime_sub_raw(bound, {1,0}));
  for (unsigned i = 0; i < attempts; ++i) {
    if (!remaining) return Status::RawDraws;
    --remaining;
    if (!meter.advance(false,16)) return Status::Work;
    const auto status = cursor.draw(value);
    if (status != Status::Ok) return status;
    if (bits < 64) value.lo &= (uint64_t(1) << bits) - 1;
    if (bits <= 64) value.hi = 0;
    else if (bits < 128) value.hi &= (uint64_t(1) << (bits - 64)) - 1;
    if (!prime_ge(value,bound)) return Status::Ok;
  }
  return Status::Range;
}

template<class Cursor>
BITZ_PRIME Status sample(Cursor& cursor, PrimeMeter& meter, const PrimePlan& plan,
                         PrimeConstants& result) {
  if (!plan.low.hi || (plan.low.lo & 1) || (plan.high.lo & 1) ||
      prime_ge(plan.low, plan.high) || !plan.bases || !plan.attempts) return Status::BadPlan;
  const auto odds = shr(prime_sub_raw(plan.high,plan.low));
  unsigned remaining = plan.raw_draws;
  for (unsigned i = 0; i < plan.candidates; ++i) {
    PrimeWord v;
    auto status = below(cursor, meter, odds, plan.attempts, remaining, v);
    if (status != Status::Ok) return status;
    auto q = prime_add_raw(plan.low, prime_add_raw(v,v));
    q.lo |= 1;
    if (!meter.debit(meter.sieve)) return Status::Work;
    if (sieved(q,plan)) continue;
    const auto p = constants(q);
    const auto bits = width(q);
    for (unsigned j = 0; j < plan.bases; ++j) {
      status = below(cursor, meter, prime_sub_raw(q,{3,0}), plan.attempts, remaining, v);
      if (status != Status::Ok) return status;
      if (!plan.products[bits]) return Status::BadPlan;
      if (!meter.debit(meter.product,plan.products[bits])) return Status::Work;
      if (!strong_test(p,prime_add_raw(v,{2,0}))) break;
      if (j + 1 == plan.bases) {
        result = p;
        return Status::Ok;
      }
    }
  }
  return Status::Candidates;
}

struct Site {
  unsigned bits;
  uint64_t end;
};

struct Selection {
  PrimeConstants prime;
  Site joint, outer, lambda, inner;
  uint64_t nonce;
  bool has_nonce;
};

struct SearchResult {
  uint64_t queries, nonce;
  bool found;
};

struct QueryLedger {
  uint64_t nonce_queries, discarded;

  BITZ_PRIME bool charge(uint64_t count) {
    if (count > UINT64_MAX - nonce_queries) return false;
    nonce_queries += count;
    return true;
  }
};

BITZ_PRIME Status select_prime_check(const PrimeMeter& meter, const PrimePlan& plan,
                                     bool& fixed, Site& projection) {
  fixed = prime_zero(prime_sub_raw(plan.low,plan.high));
  if (!plan.rate || !plan.max_bits || plan.max_bits >= 64 || !plan.nonce_limit ||
      plan.projection > plan.max_bits || (fixed && plan.projection) ||
      meter.absorbed > plan.rate || meter.squeezed > plan.rate) return Status::BadPlan;
  projection = {plan.projection,plan.bound(plan.projection)};
  return Status::Ok;
}

template<class Cursor>
BITZ_PRIME Status select_prime_try(Cursor& bound, PrimeMeter& meter, const PrimePlan& plan,
                                   bool fixed, Site projection, uint64_t& first,
                                   const SearchResult* hit, QueryLedger& ledger, Selection& out,
                                   Status& single_cause, bool& retry) {
  retry = false;
  Cursor trial = bound;
  PrimeMeter budget = meter;
  budget.rate = plan.rate;
  Selection next{};
  next.has_nonce = projection.bits != 0;
  Status status = Status::Ok;
  if (next.has_nonce) {
    if (!hit || !hit->found) return Status::RetryExhausted;
    if (hit->nonce < first || hit->nonce >= projection.end) return Status::NonceOutOfRange;
    next.nonce = hit->nonce;
    if (!budget.advance(true,8) || !budget.advance(false,8)) {
      status = Status::Work;
    } else {
      if (!ledger.charge(1)) return Status::SearchFailed;
      status = trial.check_nonce(projection.bits,next.nonce);
      if (status != Status::Ok) return status;
    }
  }
  if (status == Status::Ok) {
    if (fixed) {
      if (!plan.low.hi || !(plan.low.lo & 1)) return Status::BadPlan;
      next.prime = constants(plan.low);
    } else {
      status = sample(trial,budget,plan,next.prime);
    }
  }
  if (status == Status::Ok) status = trial.bind(next.prime.q);
  if (status == Status::Ok) {
    Site* sites[] = {&next.joint,&next.outer,&next.lambda,&next.inner};
    if (plan.price_count > 13) return Status::BadPlan;
    unsigned n = plan.price_count;
    while (n && !prime_ge(next.prime.q,plan.prices[n-1].start)) --n;
    if (!n) return Status::BadPlan;
    for (unsigned i = 0; i < 4; ++i) {
      const auto bits = plan.prices[n-1].bits[i];
      if (bits > plan.max_bits) return Status::BadPlan;
      *sites[i] = {bits,plan.bound(bits)};
    }
    out = next;
    bound = trial;
    meter = budget;
    return Status::Ok;
  }
  if (status != Status::Work && status != Status::Candidates &&
      status != Status::Range && status != Status::RawDraws) return status;
  if (!next.has_nonce) {
    single_cause = status;
    return Status::SingleAttempt;
  }
  ++ledger.discarded;
  first = next.nonce + 1;
  retry = first < projection.end;
  return retry ? Status::Ok : Status::RetryExhausted;
}

// Search reads the entry snapshot. Its query count includes speculative
// lanes. Only a successful public trial commits its cursor and work debit.
template<class Cursor, class Search>
BITZ_PRIME Status select_prime(Cursor& bound, PrimeMeter& meter, Search& search,
                              const PrimePlan& plan, QueryLedger& ledger, Selection& out,
                              Status& single_cause) {
  ledger = {};
  single_cause = Status::Ok;
  bool fixed = false;
  Site projection{};
  const auto checked = select_prime_check(meter,plan,fixed,projection);
  if (checked != Status::Ok) return checked;
  uint64_t first = 0;
  for (;;) {
    SearchResult hit{};
    if (projection.bits) {
      const auto searched = search.least(static_cast<const Cursor&>(bound),first,projection,hit);
      if (!ledger.charge(hit.queries)) return Status::SearchFailed;
      if (searched != Status::Ok) return searched;
    }
    bool retry = false;
    const auto status = select_prime_try(bound,meter,plan,fixed,projection,first,
                                         projection.bits ? &hit : nullptr,
                                         ledger,out,single_cause,retry);
    if (!retry) return status;
  }
}
} // namespace bjc_bitz
#undef BITZ_PRIME
