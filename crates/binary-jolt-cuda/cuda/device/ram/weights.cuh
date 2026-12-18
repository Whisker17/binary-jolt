struct PortWeight {
  const uint64_t *events;
  const uint32_t* cycles;
  const uint64_t* records;
  const uint32_t* rules;
  const F128 *lift, *point, *prefix;
  F128 *reads, *target;
  uint64_t scale[2];
  uint32_t count, family, bits, compare;
  uint64_t prefix_len;
};

__device__ void port_add(F128* out, F128 v) {
  atomicXor(reinterpret_cast<unsigned long long*>(&out->lo), v.lo);
  atomicXor(reinterpret_cast<unsigned long long*>(&out->hi), v.hi);
}

template<class Emit>
__device__ void crossing_weights(const F128Mul& mul, const F128* point, unsigned bits,
                                 unsigned record, F128 coefficient, Emit emit) {
  for (unsigned bit = 1; bit < bits; ++bit)
    coefficient = mul(coefficient, add(point[bit], F128{1u ^ ((record >> (bit - 1)) & 1u), 0}));
  const F128 high = mul(coefficient, point[0]);
  emit(0, add(coefficient, high));
  emit(1, high);
}

__device__ __forceinline__ void virtual_weights(const F128Mul& mul, const F128* prefix, uint64_t fields, F128 scale,
                                const uint32_t* rule, unsigned record, F128* reads, const HistoryStreams& streams) {
  for (unsigned p = 0; p < 3; ++p)
    for (unsigned lane = 0; lane < (rule[4 + p] & 255u); ++lane)
      *reads++ = mul(scale, port_weight(mul, prefix, rule[1], p, lane, record, false, fields, rule[3], streams));
}

__global__ void port_weights(PortWeight a, F128Mul mul) {
  F128 sum[1] = {};
  const F128 scale{a.scale[0], a.scale[1]};
  for (uint64_t i = global_thread(); i < a.count; i += grid_stride()) {
    const auto* d = a.cycles + 4 * i;
    const auto* rule = a.rules + 8ull * d[3];
    const unsigned record = uint32_t(a.records[i]);
    if (a.compare) {
      if (rule[1] != a.family) continue;
      crossing_weights(mul, a.point, a.bits, record, mul(scale, a.point[a.bits]), [&](unsigned lane, F128 w) {
        if (a.target) sum[0] = add(sum[0], mul(w, lift(a.lift, a.events[6*i+2+lane])));
        else a.reads[d[1] + lane] = w;
      });
    } else {
      virtual_weights(mul, a.prefix, a.prefix_len, scale, rule, record, a.reads + d[1], {});
    }
  }
  if (a.target) {
    block_reduce<1>(sum);
    if (threadIdx.x == 0) port_add(a.target, sum[0]);
  }
}

extern "C" int bjg_ram_ports_weight(const PortWeight* a, void* stream) {
  const auto s = cudaStream_t(stream);
  if (a->target) {
    const auto err = cudaMemsetAsync(a->target, 0, sizeof(F128), s);
    if (err != cudaSuccess) return err;
  }
  port_weights<<<grid_for(a->count), kBlockThreads, 0, s>>>(*a, multiplier());
  return cudaGetLastError();
}
