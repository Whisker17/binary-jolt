#pragma once
#include "resident.cuh"

namespace bjk::k2 {
namespace split {
using bjc::f128_add;
using bjc::f128_mul;

struct Job {
  uint32_t bits[2], live[2];
  uint64_t headers, s12, evaluations, receipt;
  uint32_t vector, nonce;
  uint16_t weights, tensors;
};
struct Weight {
  uint32_t provider, offset, endpoint, point;
  F128 factor;
};
struct Tensor {
  uint32_t provider, kind, point, bits;
  F128 value;
};
struct Receipt {
  uint32_t fields, endpoints, weights, tensors;
  uint32_t bits[2], n, registered;
  F128 proof[8], value[4], point[3][44], lanes[3][32];
  Weight weight[129];
  Tensor tensor[10];
  F128 coefficient[4], gather[2], scaled[129];
  Invocation stamp;
};
static_assert(sizeof(Job) == 64);
static_assert(sizeof(Receipt) == 10528);

// A 32x32 transpose exchanges the off-diagonal quadrants at each scale.
// Every lane participates even on the last, partially occupied word.
BJK_LOCAL uint64_t unpack(const uint64_t* src, unsigned i) {
#ifdef __CUDACC__
  const unsigned row = i % 32;
  uint32_t a = uint32_t(src[WORDS * row] >> (i & 32));
  uint32_t b = uint32_t(src[WORDS * (row + 32)] >> (i & 32));
#pragma unroll
  for (unsigned d = 1; d < 32; d *= 2) {
    const uint32_t mask = 0xffffffffu / ((1u << d) + 1);
    const uint32_t x = __shfl_xor_sync(0xffffffffu, a, d);
    const uint32_t y = __shfl_xor_sync(0xffffffffu, b, d);
    if ((row & d) == 0) {
      a = (a & mask) | ((x & mask) << d);
      b = (b & mask) | ((y & mask) << d);
    } else {
      a = (a & ~mask) | ((x >> d) & mask);
      b = (b & ~mask) | ((y >> d) & mask);
    }
  }
  return a | (uint64_t(b) << 32);
#else
  uint64_t word = 0;
  for (unsigned z = 0; z < 64; ++z)
    word |= ((src[WORDS * z] >> (i % 64)) & 1) << z;
  return word;
#endif
}

struct Tables {
  F128 lane[3][32], bit[2][64], lift[2][256];
#ifdef __CUDACC__
  __device__
#endif
  void init(const State& s, unsigned n) {
    const F128* points[] = {s.middle_point, s.input_point, s.output_point};
    for (unsigned t = tid(); t < 96; t += width())
      lane[t / 32][t % 32] = eq_entry(points[t / 32], n, 5, t % 32);
    for (unsigned t = tid(); t < 128; t += width())
      bit[t / 64][t % 64] = eq_entry(points[t / 64], n + 6, 6, t % 64);
    sync();
    for (unsigned t = tid(); t < 512; t += width()) {
      F128 value = zero();
      for (unsigned j = 0; j < 4; ++j)
        if ((t >> j) & 1) value = f128_add(value, bit[t / 256][4 * ((t / 16) % 16) + j]);
      lift[t / 256][t % 256] = value;
    }
    sync();
  }
#ifdef __CUDACC__
  __device__
#endif
  F128 word(unsigned p, uint64_t x) const {
    F128 value = zero();
#pragma unroll
    for (unsigned i = 0; i < 16; ++i)
      value = f128_add(value, lift[p][16 * i + ((x >> (4 * i)) & 15)]);
    return value;
  }
};

// Each block contributes input, checkpoint, live mass for both points,
// followed by the two Short flag sums at the input point.
BJK_LOCAL void project(Resident r, Job job, const Tables& lut, unsigned part,
                       unsigned block, unsigned blocks) {
  const unsigned first = part ? job.live[0] : 0;
  const unsigned group = part && job.bits[0] ? r.extent.groups.first : 0;
  const auto* header = at<const Header>(job.headers);
  auto* restored = at<uint64_t>(job.s12);
  const unsigned count = job.live[part];
  F128 sums[8]{};
  for (unsigned i = block * width() + tid(); i < ((count + 31) & ~31u); i += width() * blocks) {
    const unsigned g = group + i / BLOCK;
    const auto* input = slice(r.extent, g) + (i / 64) % WORDS;
    const auto* middle = slice(r.extent, g + r.extent.groups.stored) + (i / 64) % WORDS;
    F128Accumulator acc[4];
    for (unsigned j = 0; j < LANES; ++j) {
      const uint64_t x = unpack(input + 64 * j * WORDS, i);
      const uint64_t y = unpack(middle + 64 * j * WORDS, i);
      if (i < count) restored[LANES * (first + i) + j] = y;
      for (unsigned p = 0; p < 2; ++p) {
        acc[2 * p].add(lut.lane[p][j], lut.word(p, x));
        acc[2 * p + 1].add(lut.lane[p][j], lut.word(p, y));
      }
    }
    if (i >= count) continue;
    for (unsigned p = 0; p < 2; ++p) {
      const F128* point = p ? r.state->input_point : r.state->middle_point;
      const F128 scale = eq_entry(point, 0, job.bits[part], i);
      for (unsigned j = 0; j < 2; ++j)
        sums[3 * p + j] = f128_add(sums[3 * p + j], f128_mul(scale, acc[2 * p + j].reduce()));
      sums[3 * p + 2] = f128_add(sums[3 * p + 2], scale);
      if (part == 0 && p == 1) {
        const auto flags = header[i].cycle_flags;
        for (unsigned f = 0; f < 2; ++f)
          if ((flags >> (30 + f)) & 1) sums[6 + f] = f128_add(sums[6 + f], scale);
      }
    }
  }
  local::sum_many(sums);
  if (!tid())
    for (unsigned j = 0; j < 8; ++j) r.partials[16 * block + 8 * part + j] = sums[j];
}

#include "split/route.cuh"

BJK_LOCAL void run(Resident r, Job job, const Padding& pad, unsigned block, unsigned blocks) {
  if (*r.status) return;
  if (r.progress) {
    const auto& p = *r.progress;
    if (p.phase != Opened || !fresh(p,r.invocation) ||
        p.id.live[0] > job.live[0] || p.id.live[1] > job.live[1]) {
      if (!block && !tid()) *r.status = invalid;
      return;
    }
    for (unsigned i=0; i<2; ++i) job.live[i] = p.id.live[i];
  }
#ifdef __CUDACC__
  __shared__ Tables lut;
#else
  Tables lut;
#endif
  lut.init(*r.state, r.y_vars + 3);
  for (unsigned part = 0; part < 2; ++part)
    if (job.bits[part]) project(r, job, lut, part, block, blocks);
#ifdef __CUDACC__
  cooperative_groups::this_grid().sync();
#endif
  if (block != 0) return;
  auto& out = *at<Receipt>(job.receipt);
  F128 sums[16]{};
  for (unsigned b = tid(); b < blocks; b += width())
    for (unsigned i = 0; i < 16; ++i)
      if (job.bits[i / 8]) sums[i] = f128_add(sums[i], r.partials[16 * b + i]);
  local::sum_many(sums);
#ifdef __CUDACC__
  auto* clear = at<uint64_t>(job.receipt);
  for (unsigned i = tid(); i < sizeof(Receipt) / sizeof(uint64_t); i += width()) clear[i] = 0;
  sync();
#else
  out = Receipt{};
#endif
  if (!tid()) route(r, job, lut, pad, sums, out);
  sync();
  if (*r.status) return;
  append(r, out.proof, out.fields);
  sync();
  if (!tid() && r.progress && !*r.status) {
    auto& p = *r.progress;
    out.stamp = p.id;
    p.vector = job.vector;
    p.nonce = job.nonce;
    ++p.split;
    p.phase = Pending;
  }
}

inline bool compatible(const Binding& b, const Job& j) {
  const auto g = b.extent.groups;
  const bool both = j.bits[0] && j.bits[1];
  const unsigned low = j.bits[0] > j.bits[1] ? j.bits[0] : j.bits[1];
  const unsigned total = (j.live[0] + j.live[1] + BLOCK - 1) / BLOCK;
  if (b.y_vars + 3 != low + unsigned(both) || b.extent.segments != 2 ||
      b.extent.depth != 12 || g.first + g.second > g.stored) return false;
  if (!both) return total == g.first + g.second;
  return g.first == (j.live[0] + BLOCK - 1) / BLOCK &&
         g.second == (j.live[1] + BLOCK - 1) / BLOCK;
}

#ifdef __CUDACC__
__global__ void split_kernel(Resident r, Job job, const __grid_constant__ Padding pad) {
  run(r, job, pad, blockIdx.x, gridDim.x);
}
__global__ void register_kernel(Resident r, Job job) {
  combine(r, job);
}

extern "C" int bjk_cuda_split(const Binding* binding, const Job* job, const Padding* pad,
                              uint64_t stream, uint32_t registration) {
  if (!compatible(*binding, *job)) return -1;
  auto r = bind_job(*binding);
  auto s = reinterpret_cast<cudaStream_t>(stream);
  if (registration) {
    register_kernel<<<1, 160, 0, s>>>(r, *job);
    return cudaGetLastError();
  }
  constexpr unsigned threads = 256;
  int device, sms, active;
  auto result = cudaGetDevice(&device);
  if (result != cudaSuccess) return result;
  result = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (result != cudaSuccess) return result;
  result = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, split_kernel, threads, 0);
  if (result != cudaSuccess) return result;
  if (!active || !sms) return cudaErrorLaunchOutOfResources;
  const unsigned requested = 1 + (job->live[0] + job->live[1]) / threads;
  const unsigned resident = unsigned(sms * active);
  const unsigned limit = resident < 4096 ? resident : 4096;
  auto j = *job;
  auto p = *pad;
  void* args[] = {&r, &j, &p};
  return cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(split_kernel),
      requested < limit ? requested : limit, threads, args, 0, s);
}
#else
extern "C" int bjk_host_split(const Binding* binding, const Job* job, const Padding* pad,
                                uint32_t registration) {
  if (!compatible(*binding, *job)) return -1;
  auto r = bind_job(*binding);
  if (registration) combine(r, *job);
  else run(r, *job, *pad, 0, 1);
  return 0;
}
#endif
}  // namespace split
}  // namespace bjk::k2
