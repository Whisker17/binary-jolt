#pragma once
namespace bjk::k2::large {

// Each wave has two samples per partition, with LANES checkpoint words
// immediately after each unpadded history.
constexpr unsigned slots = 1u << 18;
__device__ const uint64_t* sample(const Records& r, const uint64_t* oracle, unsigned p, unsigned i) {
  const auto* parts = r.pad.parts;
  const unsigned first = parts[0].stride + LANES;
  const unsigned wave = 2 * (first + parts[1].stride + LANES);
  return oracle + (i/slots)*wave + 2*p*first + (i&1)*(parts[p].stride + LANES);
}

// Within a slot the ports are disjoint. Only the writer wraps its output
// to the next wave, preserving the same old words as the host oracle.
__device__ unsigned base_word(const Partition& layout, unsigned p, unsigned i, unsigned port) {
  return port < layout.count[i&1] ? 64*(p*slots + i%slots) + layout.ports[port].old : 0;
}

__global__ void generate(const __grid_constant__ Records r, const uint64_t* oracle) {
  const unsigned row = blockIdx.x*blockDim.x+threadIdx.x;
  if (row >= r.live[0]+r.live[1]) return;
  const unsigned p = row >= r.live[0], i = row-p*r.live[0];
  const auto& layout = r.pad.parts[p];
  auto& h = at<Header>(r.source[p].ranked)[i];
  h.cycle_flags = ranked::call_header(row+1, layout.call[i&1]);
  for (unsigned port=0; port<3; ++port) h.bases[port] = base_word(layout,p,i,port);
  const auto* history = sample(r,oracle,p,i);
  auto* dst = at<uint64_t>(r.source[p].history) + uint64_t(i)*layout.stride;
  for (unsigned k=0; k<layout.stride; ++k) dst[k] = history[k];
}

__global__ void inspect(const __grid_constant__ Records r, const uint64_t* oracle,
                        const unsigned* status, unsigned* error) {
  const unsigned row = blockIdx.x*blockDim.x+threadIdx.x;
  if (*status || row >= r.live[0]+r.live[1]) return;
  const unsigned p = row >= r.live[0], i = row-p*r.live[0], f = i&1;
  const auto& layout = r.pad.parts[p];
  const auto h = at<const Header>(r.headers)[row];
  bool ok = h.cycle_flags == ((1u << (30+f)) | (row+1));
  for (unsigned k=0; k<3; ++k) ok &= h.bases[k] == base_word(layout,p,i,k);
  const auto* expected = sample(r,oracle,p,i) + layout.stride;
  for (unsigned k=0; k<LANES; ++k)
    ok &= at<const uint64_t>(r.s12)[uint64_t(row)*LANES+k] == expected[k];
  if (!ok) atomicCAS(error,0u,row+1);
}

extern "C" int bjk_large_records(uint64_t stream, const Records* r, uint64_t oracle,
                                  uint64_t status, uint64_t error) {
  const auto blocks = (r->live[0]+r->live[1]+255)/256;
  if (!blocks) return 0;
  const auto s = stream_of(stream);
  const auto* expected = at<const uint64_t>(oracle);
  if (error)
    inspect<<<blocks,256,0,s>>>(*r,expected,at<const unsigned>(status),at<unsigned>(error));
  else generate<<<blocks,256,0,s>>>(*r,expected);
  return int(cudaGetLastError());
}
} // namespace bjk::k2::large
