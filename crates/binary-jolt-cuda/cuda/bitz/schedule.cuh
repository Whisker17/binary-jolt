#pragma once
#include "prime.cuh"
#include "round/recipe_fields.cuh"

#ifdef __CUDACC__
#define BITZ_STEP __device__ inline
#else
#define BITZ_STEP inline
#endif

namespace bjc_bitz {
enum class Phase { Outer, Lambdas, Inner, Done, Failed };

// One nonzero constant from a block's form and the block's equality
// mass at rho. Both operands are Montgomery residues.
struct FormConstant {
  unsigned claim;
  PrimeWord value, mass;
};

// The M catalogue has one main and at most three guard equations. The
// bigint catalogue has two equations. Each contributes an ordered A/B/C.
struct AbsorbedClaims {
  static constexpr unsigned MaxEquations = 4;
  uint64_t generation, sequence;
  unsigned count;
  PrimeWord canonical[3 * MaxEquations];
};

template<class Writer>
struct DirectGrind {
  Writer& writer;
  BITZ_STEP Status operator()(Site site) const { return writer.grind(site); }
};

template<class Writer, class Search>
struct SearchGrind {
  Writer& writer;
  Search& search;
  BITZ_STEP Status operator()(Site site) const { return writer.grind(site,search); }
};

// All working fields are Montgomery residues. Only statistics, terminals and
// the three wire coefficients cross the canonical encoding boundary.
struct Rounds {
  PrimeConstants p;
  uint64_t generation;
  Phase phase;
  unsigned index, count;
  PrimeWord polynomial[3];
  unsigned equations;
  AbsorbedClaims claims{};
  const void* owner = nullptr;
  PrimeWord inner_point[48]{};
  Site lambda{};

  BITZ_STEP PrimeWord evaluate(PrimeWord r) const {
    return prime_add(polynomial[0], prime_mul(r, prime_add(polynomial[1],
        prime_mul(r,polynomial[2],p),p),p),p);
  }

  BITZ_STEP Status round(uint64_t epoch, Phase expected, unsigned i, const PrimeWord* previous,
                         const PrimeWord* tau, const PrimeWord* statistics, PrimeWord* wire) {
    if (generation != epoch) return Status::Stale;
    if (phase != expected || (phase != Phase::Outer && phase != Phase::Inner) ||
        i != index || i >= count ||
        bool(previous) != bool(i) || bool(tau) != (phase == Phase::Outer)) return Status::Order;
    if (!statistics || !wire || prime_ge(statistics[0],p.q) || prime_ge(statistics[1],p.q) ||
        (tau && prime_ge(*tau,p.q)) || (previous && prime_ge(*previous,p.q))) return Status::BadPlan;
    const bjc_recipe::PrimeOps ops{p};
    const auto claim = previous ? evaluate(*previous) : polynomial[0];
    const PrimeWord sums[] = {prime_encode(statistics[0],p), prime_encode(statistics[1],p)};
    if (!tau) {
      if (i >= 48) return Status::BadPlan;
      if (previous) inner_point[i-1] = *previous;
      bjc_recipe::fq_query(ops, &claim, sums, polynomial);
    } else if (prime_zero(*tau)) {
      const PrimeWord zero{};
      bjc_recipe::fq_zerocheck_one(ops,tau,&claim,sums,&zero,sums+1,polynomial);
    } else {
      const auto inverse = power(*tau,prime_sub_raw(p.q,{2,0}),p);
      if (!prime_zero(prime_sub_raw(prime_mul(inverse,*tau,p),p.r))) return Status::Residual;
      bjc_recipe::fq_zerocheck_zero(ops,tau,&claim,sums,&inverse,sums+1,polynomial);
    }
    wire[0] = prime_decode(polynomial[tau ? 1 : 0],p);
    wire[1] = prime_decode(polynomial[2],p);
    wire[2] = prime_decode(polynomial[tau ? 0 : 1],p);
    ++index;
    return Status::Ok;
  }

  BITZ_STEP Status finish(uint64_t epoch, Phase expected, const PrimeWord* last,
                          PrimeWord residual) const {
    if (generation != epoch) return Status::Stale;
    if (phase != expected || index != count || bool(last) != bool(count)) return Status::Order;
    if (last && prime_ge(*last,p.q)) return Status::BadPlan;
    const auto claim = last ? evaluate(*last) : polynomial[0];
    return prime_zero(prime_sub_raw(claim,residual)) ? Status::Ok : Status::Residual;
  }

  template<class Writer>
  BITZ_STEP bool current(const Writer& writer) const {
    const auto& receipt = writer.absorbed();
    if (owner != &writer || claims.generation != generation ||
        receipt.generation != generation || receipt.sequence != claims.sequence ||
        writer.position() != claims.sequence || claims.count != 3*equations ||
        receipt.count != claims.count || equations > AbsorbedClaims::MaxEquations) return false;
    for (unsigned i = 0; i < claims.count; ++i)
      if (!prime_zero(prime_sub_raw(receipt.canonical[i],claims.canonical[i]))) return false;
    return true;
  }

  template<class Writer>
  BITZ_STEP Status outer(uint64_t epoch, const PrimeWord* last, const PrimeWord* abc,
                         unsigned terms, const PrimeWord* eta, unsigned guards, Writer& writer) {
    if (epoch != generation) return Status::Stale;
    if (phase != Phase::Outer || index != count || bool(last) != bool(count)) return Status::Order;
    if (!equations || equations > AbsorbedClaims::MaxEquations || !abc || !eta ||
        terms != 3 * equations || guards != equations || (last && prime_ge(*last,p.q)) ||
        !prime_zero(prime_sub_raw(eta[0],p.r))) return Status::BadPlan;
    for (unsigned i = 0; i < terms; ++i) {
      if (prime_ge(abc[i],p.q) || prime_ge(eta[i/3],p.q)) return Status::BadPlan;
      claims.canonical[i] = abc[i];
    }
    // Absorb the exact canonical packet before the residual check. A failed
    // write or residual consumes this attempt and must never advance to a draw.
    const auto previous = writer.position();
    const auto absorbed = writer.absorb_claims(epoch,claims.canonical,terms);
    if (absorbed != Status::Ok) { phase = Phase::Failed; return absorbed; }
    owner = &writer;
    claims.generation = epoch;
    claims.sequence = writer.position();
    claims.count = terms;
    if (claims.sequence <= previous || !current(writer)) {
      phase = Phase::Failed;
      return Status::Stale;
    }
    const auto* values = claims.canonical;
    PrimeWord residual{};
    for (unsigned i = 0; i < terms; i += 3) {
      const PrimeWord triple[]{prime_encode(values[i],p),prime_encode(values[i+1],p),prime_encode(values[i+2],p)};
      bjc_recipe::fq_residual(bjc_recipe::PrimeOps{p},&residual,triple,eta+i/3,&residual);
    }
    const auto status = finish(epoch,Phase::Outer,last,residual);
    if (status != Status::Ok) { phase = Phase::Failed; return status; }
    phase = Phase::Lambdas;
    return Status::Ok;
  }

  template<class Writer, class Grind>
  BITZ_STEP Status start_inner_impl(uint64_t epoch, Writer& writer, Grind grind_fn,
                                    PrimeWord* lambdas, unsigned length,
                                    const FormConstant* constants, unsigned entries,
                                    unsigned bits) {
    if (epoch != generation) return Status::Stale;
    if (phase != Phase::Lambdas) return Status::Order;
    if (!current(writer)) { phase = Phase::Failed; return Status::Stale; }
    if (bits > 48 || !lambdas || length != claims.count || (entries && !constants))
      return Status::BadPlan;
    for (unsigned i = 0; i < entries; ++i) {
      const auto& term = constants[i];
      if (term.claim >= length || prime_ge(term.value,p.q) || prime_ge(term.mass,p.q))
        return Status::BadPlan;
    }
    if (!lambda.bits) return Status::BadPlan;
    // A failed draw may already have advanced the writer. Never replay it.
    phase = Phase::Failed;
    auto status = grind_fn(lambda);
    if (status == Status::Ok) status = writer.challenge_vector(lambdas,length,p);
    if (status != Status::Ok) return status;

    PrimeWord claim{};
    for (unsigned i = 0; i < length; ++i) {
      if (prime_ge(lambdas[i],p.q)) return Status::Transcript;
      const auto value = prime_encode(claims.canonical[i],p);
      bjc_recipe::fq_accumulate(bjc_recipe::PrimeOps{p},&claim,lambdas+i,&value,&claim);
    }
    for (unsigned i = 0; i < entries; ++i) {
      const auto& term = constants[i];
      bjc_recipe::fq_correct(bjc_recipe::PrimeOps{p},&claim,lambdas+term.claim,&term.value,&term.mass,&claim);
    }
    owner = nullptr;
    phase = Phase::Inner;
    count = bits;
    index = 0;
    polynomial[0] = claim;
    polynomial[1] = polynomial[2] = {};
    return Status::Ok;
  }

  template<class Writer>
  BITZ_STEP Status start_inner(uint64_t epoch, Writer& writer, PrimeWord* lambdas,
                               unsigned length, const FormConstant* constants,
                               unsigned entries, unsigned bits) {
    return start_inner_impl(epoch,writer,DirectGrind<Writer>{writer},lambdas,length,constants,entries,bits);
  }

  template<class Writer, class Search>
  BITZ_STEP Status start_inner(uint64_t epoch, Writer& writer, Search& search, PrimeWord* lambdas,
                               unsigned length, const FormConstant* constants,
                               unsigned entries, unsigned bits) {
    return start_inner_impl(epoch,writer,SearchGrind<Writer,Search>{writer,search},lambdas,length,constants,entries,bits);
  }

  BITZ_STEP Status inner(uint64_t epoch, const PrimeWord* last, PrimeWord weight,
                         PrimeWord value) {
    if (epoch != generation) return Status::Stale;
    if (prime_ge(value,p.q) || prime_ge(weight,p.q)) return Status::BadPlan;
    const auto status = finish(epoch,Phase::Inner,last,prime_mul(weight,prime_encode(value,p),p));
    if (status == Status::Ok) phase = Phase::Done;
    return status;
  }
};
} // namespace bjc_bitz
#undef BITZ_STEP
