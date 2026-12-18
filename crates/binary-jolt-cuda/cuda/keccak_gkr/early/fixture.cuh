#pragma once

// The bounded oracle installs a real driver before capture. The four callbacks
// use the same indirect calls and barriers as the enclosing Bytecode host.
namespace bjk::early {
// The admitted oracle runs a standalone batch of equally sized K members.
// The wider synthetic cases still exercise the host's peer-only rounds.
struct Tape {
  uint64_t duplex, open_bits[2], round_bits;
  uint16_t nonces[32];
  F128 wire[24][degree], coefficients[2][members];
  Cursor cursor;
};
static_assert(offsetof(Tape, wire)==96 && sizeof(Tape)<=5120);

struct Fixture {
  F128 draws[15], point[32], samples[2][24][members][degree+1];
  unsigned opened, mixed, bound, closed;
  Tape* tape;
};
static_assert(offsetof(Fixture, tape) == (15 + 32 + 2*24*slots + 1)*16);

BJK_LOCAL Resident writer(Tape& tape) {
  Resident r{};
  r.duplex = at<Duplex>(tape.duplex);
  r.status = &tape.cursor.status;
  r.cursor = &tape.cursor;
  r.nonces = tape.nonces;
  r.nonce_count = 32;
  return r;
}

BJK_LOCAL void open(void* context, const Plan& plan, F128 address, F128* draws, unsigned* status) {
  auto& f = *static_cast<Fixture*>(context);
  if (f.tape) {
    auto r = writer(*f.tape);
    if (!tid() && !f.opened) r.cursor->nonces = r.cursor->status = 0;
    sync();
    k2::records::vector_draw(r, f.tape->open_bits[plan.corner], draws, plan.draw_count);
    if (!tid() && (*r.status || plan.offset)) *status = missing;
    k2::split::append(r,&address,1);
  } else {
    for (unsigned j=tid(); j<plan.draw_count; j+=width()) draws[j] = f.draws[j];
  }
  if (!tid()) ++f.opened;
}

BJK_LOCAL void mix(void* context, const Batch& b) {
  auto& f = *static_cast<Fixture*>(context);
  if (!tid() && (f.opened != b.count || f.mixed++)) *b.status = missing;
  if (!f.tape) return;
  auto r = writer(*f.tape);
  for (unsigned i=0; i<b.count; ++i)
    k2::split::append(r,b.parts[i].result->inputs,members);
  for (unsigned i=0; i<b.count; ++i)
    k2::records::vector_draw(r,0,f.tape->coefficients[i],members);
}

// Newton divided differences on the verifier's integer nodes. The
// compressed round sends the constant and all terms above degree one.
BJK_LOCAL void combine(const Batch& b, Tape& tape, unsigned round, unsigned& width) {
  F128* dst = tape.wire[round];
  if (!tid()) for (unsigned j=0; j<degree; ++j) dst[j] = zero();
  for (unsigned i=0; i<b.count; ++i) {
    const auto& p = b.parts[i];
    for (unsigned m=0; m<members; ++m) {
      const unsigned d = p.plan.degrees[m];
      width = d > width ? d : width;
      if (tid()) continue;
      F128 a[degree+1];
      for (unsigned j=0; j<=d; ++j) a[j] = scratch(p).samples[m][j];
      for (unsigned k=1; k<=d; ++k)
        for (unsigned j=d; j>=k; --j)
          a[j] = f128_mul(f128_add(a[j],a[j-1]),b.inverse[j^(j-k)]);
      for (unsigned k=d; k>1; --k)
        for (unsigned j=k-1; j<d; ++j) a[j] = f128_add(a[j],small(a[j+1],k-1));
      for (unsigned j=0; j<d; ++j)
        dst[j] = f128_add(dst[j],f128_mul(tape.coefficients[i][m],a[j ? j+1 : 0]));
    }
  }
  sync();
}

BJK_LOCAL void bind(void* context, const Batch& b, unsigned t, F128* x) {
  auto& f = *static_cast<Fixture*>(context);
  if (!tid() && (!f.mixed || t != f.bound++ || t >= 32)) *b.status = missing;
  if (f.tape) {
    auto r = writer(*f.tape);
    unsigned d = 0;
    combine(b,*f.tape,t,d);
    k2::split::append(r,f.tape->wire[t],d);
    k2::records::vector_draw(r,f.tape->round_bits,x,1);
    if (!tid() && *r.status) *b.status = missing;
    return;
  }
  if (!tid()) *x = f.point[t];
  for (unsigned i=0; i<b.count; ++i) {
    const Part& p = b.parts[i];
    const unsigned k = t - p.plan.offset;
    if (k >= p.plan.records) continue;
    for (unsigned j=tid(); j<slots; j+=width())
      f.samples[p.plan.corner][k][j/9][j%9] = scratch(p).samples[j/9][j%9];
  }
}

BJK_LOCAL void close(void* context, const Batch& b) {
  auto& f = *static_cast<Fixture*>(context);
  if (!tid() && (f.bound != b.rounds || f.closed++)) *b.status = missing;
  if (f.tape) for (unsigned i=0; i<b.count; ++i)
    k2::split::append(writer(*f.tape),b.parts[i].result->wire,b.parts[i].plan.columns);
}

BJK_LOCAL void install(Driver* driver, Fixture* f) {
  if (!tid()) *driver = {f,open,mix,bind,close};
}

#ifdef __CUDACC__
__global__ void install_fixture(Driver* driver, Fixture* f) { install(driver,f); }
extern "C" int bjk_early_driver_cuda(uint64_t stream, uint64_t driver, uint64_t fixture) {
  install_fixture<<<1,32,0,stream_of(stream)>>>(at<Driver>(driver),at<Fixture>(fixture));
  return int(cudaGetLastError());
}
#else
extern "C" void bjk_early_driver_host(uint64_t driver, uint64_t fixture) {
  install(at<Driver>(driver),at<Fixture>(fixture));
}
#endif
} // namespace bjk::early
