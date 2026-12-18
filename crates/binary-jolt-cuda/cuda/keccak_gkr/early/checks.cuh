#pragma once
#include "../records/header.cuh"
#include "../resident.cuh"

namespace bjk::early {

constexpr unsigned chunks = 6, outputs = 22, members = 5, degree = 8;
constexpr unsigned slots = members * (degree + 1);
using bjc::f128_add;
using bjc::f128_mul;

struct Input {
  F128 cycle[30], record[24], bit[6], ports[3], lane, weights[2], count, link;
  uint32_t live, reserved;
};

struct Endpoint {
  F128 address, draws[15], inputs[5], point[24], wire[outputs], linear[outputs];
  // Per packed cell: direct, mirror (if certified), padding. The two flag reads
  // are unit columns. The plan maps each cell to its segment and output IDs.
  F128 weights[192][3];
};

struct Plan {
  uint64_t lowest;
  uint32_t corner, records, capacity, offset, columns, digits, max_degree, draw_count;
  uint32_t masks[2];
  uint8_t shift[chunks], radix[chunks], direct[chunks], mirror[chunks], alpha[chunks], beta[chunks];
  uint8_t flags[2], degrees[members], certified, first_padding, padding[192];
  uint8_t ends[members], inputs[members][2][2];
  uint32_t terms[40];
};

struct Part {
  Plan plan;
  const k2::Header* headers;
  const Input* input;
  Endpoint* result;
  F128* banks[2];
  F128* workspace;
  uint64_t receipt;
};

struct Batch {
  Part parts[2];
  uint32_t count, rounds;
  uint32_t* status;
  uint64_t driver;
  const F128 *r_bit, *r_3;
  uint64_t receipt, invocation;
  F128 inverse[16];
};

constexpr unsigned stripes = 128;
struct Scratch {
  F128 window[2][8192], lift[64], direct[chunks][32], constant, prefix;
  F128 partial[stripes][slots];
  F128 claims[members], samples[members][degree+1];
};
static_assert(sizeof(Scratch) <= 368 * 1024);
static_assert(sizeof(Input) == 68 * 16 + 8);
static_assert(sizeof(Endpoint) == 665 * 16);
static_assert(sizeof(Plan) == 472);
static_assert(sizeof(Part) == 528 && sizeof(Batch) == 1368);

BJK_LOCAL const k2::Header& header(const Part& p, unsigned i) {
  const unsigned start = p.receipt && p.plan.corner ? k2::live(p.receipt,0) : 0;
  return p.headers[start + i];
}

BJK_LOCAL bool valid_input(const Batch& b, const Part& p) {
  const auto& q = p.plan;
  const unsigned expected = p.receipt ? k2::live(p.receipt,q.corner) : q.capacity;
  if (expected > q.capacity || p.input->live != expected) return false;
  for (unsigned i=0; i<6; ++i) {
    const F128 diff = f128_add(p.input->bit[i],b.r_bit[i]);
    if (diff.lo || diff.hi) return false;
  }
  for (unsigned d=0; d<q.digits; ++d)
    for (unsigned j=0; (1u << j)<q.radix[d]; ++j) {
      const unsigned i = q.shift[d] + j;
      const F128 diff = f128_add(p.input->cycle[i],b.r_3[i]);
      if (diff.lo || diff.hi) return false;
    }
  return true;
}

BJK_LOCAL Scratch& scratch(const Part& p) {
  return *reinterpret_cast<Scratch*>(p.workspace);
}

BJK_LOCAL F128 add_one(F128 a) { return {a.lo ^ 1, a.hi}; }

BJK_LOCAL unsigned suffix(unsigned n, unsigned k) {
  return (2u << n) - (2u << (n-k));
}

BJK_LOCAL F128 equality(const Part& p, unsigned k, unsigned row) {
  const unsigned n = p.plan.records, low = n / 2;
  const auto& w = scratch(p).window;
  if (k >= low) return w[1][suffix(n-low, k-low) + row];
  return f128_mul(w[0][suffix(low,k) + (row & ((1u << (low-k))-1))],
                  w[1][row >> (low-k)]);
}

BJK_LOCAL void setup(const Part& p, unsigned i, unsigned stride, bool keep_draws = false) {
  auto& s = scratch(p);
  for (unsigned j=i; j<64; j+=stride) s.lift[j] = eq_entry(p.input->bit,0,6,j);
  const unsigned low = p.plan.records / 2;
  for (unsigned h=0; h<2; ++h) {
    const unsigned n = h ? p.plan.records-low : low;
    for (unsigned k=0; k<=n; ++k)
      for (unsigned j=i; j < (1u << (n-k)); j+=stride)
        s.window[h][suffix(n,k)+j] = eq_entry(p.input->record,h*low+k,n-k,j);
  }
#ifdef __CUDACC__
  auto* out = reinterpret_cast<F128*>(p.result);
  for (unsigned j=i; j<sizeof(Endpoint)/sizeof(F128); j+=stride) {
    if (!keep_draws || j == 0 || j >= 16) out[j] = zero();
  }
#else
  if (!i) {
    F128 saved[15];
    if (keep_draws) {
      for (unsigned k=0; k<15; ++k) saved[k] = p.result->draws[k];
    }
    *p.result = Endpoint{};
    if (keep_draws) {
      for (unsigned k=0; k<15; ++k) p.result->draws[k] = saved[k];
    }
  }
#endif
}

BJK_LOCAL bool address(const Part& p, unsigned row, F128& sum) {
  const auto& h = header(p,row);
  const unsigned flags = h.cycle_flags >> 30;
  const auto& q = p.plan;
  if ((flags != 1 && flags != 2) || !q.masks[flags-1] ||
      (h.cycle_flags & 0x3fffffffu) >> (q.shift[q.digits-1]) >= q.radix[q.digits-1])
    return false;
  F128 share = zero();
  for (unsigned port=0; port<3; ++port) {
    if (!(q.masks[flags-1] & (1u << port))) continue;
    const uint64_t word = q.lowest + 8ull * h.bases[port];
    if (word < q.lowest) return false;
    F128 lift = zero();
    for (unsigned j=0; j<64; ++j)
      if ((word >> j)&1) lift = f128_add(lift, scratch(p).lift[j]);
    share = f128_add(share, f128_mul(lift,p.input->ports[port]));
  }
  sum = f128_add(sum,f128_mul(equality(p,0,row),share));
  return true;
}

BJK_LOCAL F128 coefficient(const Part& p, unsigned selector) {
  if (selector == 0) return p.input->lane;
  if (selector == 1) return {1,0};
  if (selector == 2) return scratch(p).constant;
  return p.result->draws[selector-3];
}

BJK_LOCAL void tables(const Part& p) {
  const auto& q = p.plan;
  auto& s = scratch(p);
  auto& r = *p.result;
  for (unsigned d=0; d<q.digits; ++d) {
    unsigned bits = 0;
    while ((1u << bits) < q.radix[d]) ++bits;
    for (unsigned j=tid(); j<q.radix[d]; j+=width())
      s.direct[d][j] = eq_entry(p.input->cycle,q.shift[d],bits,j);
  }
  sync();
  unsigned base = 0;
  F128 constant = zero();
  for (unsigned d=0; d<q.digits; ++d) {
    const auto* a = s.direct[d];
    const unsigned mask = q.radix[d]-1;
    if (!tid() && (q.certified & (1u << d)))
      constant = f128_add(constant, f128_mul(r.draws[q.alpha[d]], f128_mul(a[0],a[mask])));
    for (unsigned j=tid()+1; j<=mask; j+=width()) {
      auto* w = r.weights[base+j-1];
      w[0] = f128_add(a[j],a[0]);
      w[1] = (q.certified & (1u << d)) ? f128_add(a[mask^j],a[mask]) : zero();
      w[2] = r.draws[q.beta[d]];
    }
    base += mask;
  }
  if (!tid()) {
    s.constant = constant;
    s.prefix = {1,0};
    const auto& in = *p.input;
    const F128 source[] = {zero(),in.weights[0],in.weights[1],in.count,in.link,r.address};
    for (unsigned m=0; m<members; ++m) {
      F128 input = zero();
      for (const auto& term : q.inputs[m])
        if (term[0]) input = f128_add(input,f128_mul(coefficient(p,term[1]),source[term[0]]));
      s.claims[m] = r.inputs[m] = input;
    }
  }
  for (unsigned j=tid(); j<slots; j+=width()) s.samples[j/9][j%9] = zero();
  for (unsigned j=tid(); j<stripes*slots; j+=width()) s.partial[j/slots][j%slots] = zero();
  sync();
}

struct Row { F128 x[outputs]; };

BJK_LOCAL void decode(const Part& p, unsigned flags, Row& r) {
  const auto& q = p.plan;
  for (unsigned i=q.first_padding; i<q.columns; ++i) r.x[i] = zero();
  r.x[q.flags[0]] = {(flags >> 30)&1u,0};
  r.x[q.flags[1]] = {flags >> 31,0};
  unsigned base = 0;
  for (unsigned d=0; d<q.digits; ++d) {
    const unsigned mask = q.radix[d]-1, digit = (flags >> q.shift[d]) & mask;
    const auto* a = scratch(p).direct[d];
    r.x[q.direct[d]] = a[digit];
    if (q.certified & (1u << d)) r.x[q.mirror[d]] = a[mask^digit];
    if (digit) {
      auto& g = r.x[q.padding[base+digit-1]];
      g = f128_add(g,p.result->draws[q.beta[d]]);
    }
    base += mask;
  }
}

BJK_LOCAL unsigned rows(unsigned live, unsigned k) {
  return (live + (1u << k)-1) >> k;
}

BJK_LOCAL void load(const Part& p, unsigned k, unsigned i, Row& r) {
  const auto live = p.input->live;
  if (i >= rows(live,k)) return decode(p,0,r);
  if (!k) return decode(p,header(p,i).cycle_flags,r);
  const auto* src = p.banks[(k-1)&1];
  const auto stride = rows(p.plan.capacity,1+((k-1)&1));
  for (unsigned j=0; j<p.plan.columns; ++j) r.x[j] = src[j*stride+i];
}

BJK_LOCAL void bind_row(const Part& p, unsigned k, unsigned i, Row& r) {
  if (!k || i >= rows(p.input->live,k)) return load(p,k,i,r);
  Row b;
  load(p,k-1,2*i,r);
  load(p,k-1,2*i+1,b);
  const unsigned bank = (k-1)&1;
  auto* dst = p.banks[bank];
  const unsigned stride = rows(p.plan.capacity,1+bank);
  for (unsigned j=0; j<p.plan.columns; ++j) {
    auto& v = r.x[j];
    v = f128_add(v,f128_mul(p.result->point[k-1],f128_add(v,b.x[j])));
    dst[j*stride+i] = v;
  }
}

// Raw nodes are polynomial-basis integers, not powers or repeated additions.
BJK_LOCAL F128 small(F128 a, unsigned x) {
  return f128_mul(a, F128{x, 0});
}

// Newton interpolation at the polynomial-basis nodes 0 through d.
BJK_LOCAL void coefficients(const Batch& b, const Part& p, unsigned m, F128* c) {
  const unsigned d = p.plan.degrees[m];
  for (unsigned j=0; j<=d; ++j) c[j] = scratch(p).samples[m][j];
  for (unsigned k=1; k<=d; ++k)
    for (unsigned j=d; j>=k; --j)
      c[j] = f128_mul(f128_add(c[j],c[j-1]),b.inverse[j^(j-k)]);
  for (unsigned k=d; k>1; --k)
    for (unsigned j=k-1; j<d; ++j)
      c[j] = f128_add(c[j],small(c[j+1],k-1));
}

BJK_LOCAL void evaluate(const Part& p, const Row& v, F128 e, unsigned node, F128* sum) {
  const auto& q = p.plan;
  unsigned start = 0;
  for (unsigned m=0; m<members; ++m) {
    const unsigned end = q.ends[m];
    if (node <= q.degrees[m]) {
      for (unsigned j=start; j<end; ++j) {
        const unsigned term = q.terms[j];
        F128 value = coefficient(p,term >> 24);
        if (term & (1u << 23)) value = f128_mul(value,e);
        for (unsigned mask=term & 0x7fffffu; mask; mask &= mask-1) {
#ifdef __CUDACC__
          const unsigned k = unsigned(__ffs(int(mask))-1);
#else
          const unsigned k = unsigned(__builtin_ctz(mask));
#endif
          value = f128_mul(value,v.x[k]);
        }
        sum[m] = f128_add(sum[m],value);
      }
    }
    start = end;
  }
}

struct Samples { F128 value[slots]; };

BJK_LOCAL void pair(const Part& p, unsigned k, unsigned i, Samples& sum) {
  Row a, b;
  bind_row(p,k,2*i,a);
  bind_row(p,k,2*i+1,b);
  const F128 scale = f128_mul(scratch(p).prefix,equality(p,k+1,i));
  const F128 e = f128_mul(scale,add_one(p.input->record[k]));
  evaluate(p,a,e,0,sum.value);
  for (unsigned t=2; t<=p.plan.max_degree; ++t) {
    Row v;
    for (unsigned j=0; j<p.plan.columns; ++j)
      v.x[j] = f128_add(a.x[j],small(f128_add(a.x[j],b.x[j]),t));
    evaluate(p,v,f128_add(e,small(scale,t)),t,sum.value+t*members);
  }
}

BJK_LOCAL void interpolate(const Batch& b, const Part& p, unsigned k) {
  auto& s = scratch(p);
  const auto x = p.result->point[k];
  for (unsigned m=tid(); m<members; m+=width()) {
    const auto d = p.plan.degrees[m];
    F128 y = zero();
    for (unsigned i=0; i<=d; ++i) {
      F128 term = s.samples[m][i];
      for (unsigned j=0; j<=d; ++j) {
        if (i == j) continue;
        term = f128_mul(term,f128_mul(F128{x.lo ^ j,x.hi},b.inverse[i^j]));
      }
      y = f128_add(y,term);
      s.samples[m][i] = zero();
    }
    s.claims[m] = y;
  }
  if (!tid()) s.prefix = f128_mul(s.prefix,add_one(f128_add(x,p.input->record[k])));
}

BJK_LOCAL bool finish(const Part& p) {
  Row endpoint, dead;
  bind_row(p,p.plan.records,0,endpoint);
  decode(p,0,dead);
  F128 check[members]{};
  evaluate(p,endpoint,scratch(p).prefix,0,check);
  for (unsigned m=0; m<members; ++m) {
    auto v = f128_add(check[m],scratch(p).claims[m]);
    if (v.lo || v.hi) return false;
  }
  for (unsigned j=0; j<p.plan.columns; ++j) {
    p.result->wire[j] = endpoint.x[j];
    p.result->linear[j] = f128_add(endpoint.x[j],dead.x[j]);
  }
  return true;
}

} // namespace bjk::early
