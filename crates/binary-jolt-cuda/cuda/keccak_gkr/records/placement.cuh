#pragma once

namespace bjk::k2::placement {

struct Segment {
  uint32_t row, column, first;
  uint8_t log_columns, local_bits, kind, corner;
};

struct Projection {
  Records records;
  uint64_t table, status;
  uint32_t count;
  uint8_t cycle[32], base[32];
  Segment segments[128];
};
static_assert(sizeof(Segment) == 16 && sizeof(Projection) == 3632);

BJK_LOCAL uint64_t digit_window(const uint8_t* widths, unsigned value, unsigned start) {
  unsigned offset = 0;
  uint64_t packed = 0;
  for (unsigned i=0; i<32 && widths[i] && offset<start+64; ++i) {
    const unsigned width = widths[i], mask = (1u << width)-1;
    const unsigned digit = value & mask;
    const unsigned bit = offset+digit-1-start;
    if (digit && bit < 64) packed |= uint64_t(1) << bit;
    value >>= width;
    offset += mask;
  }
  return packed;
}

// The output view stays virtual after commitment. Late readers use the same
// local word order as the allocator, including each span's low coordinates.
BJK_LOCAL uint64_t packed_word(const Projection& job, const Population& rows, const Segment& s, uint64_t word) {
  const auto& r = job.records;
  const unsigned p = s.corner;
  const unsigned stride = 1u << s.local_bits;
  const unsigned record = unsigned((word << 6) >> s.local_bits);
  const unsigned start = s.first + (unsigned(word << 6) & (stride-1));
  const unsigned row = record + (p ? rows.live[0] : 0);
  if (s.kind == 0) {
    const unsigned lane = start >> 6;
    return record < rows.live[p] ? at<const uint64_t>(r.s12)[uint64_t(row)*LANES+lane]
                             : r.pad.middle[lane];
  }
  if (record >= rows.live[p]) return 0;
  if (s.kind == 6) return records::payload(r,p,record)[r.pad.parts[p].delta + (start >> 6)];
  const auto* headers = at<const Header>(r.headers);
  const uint64_t mask = stride >= 64 ? ~uint64_t(0) : (uint64_t(1) << stride)-1;
  uint64_t packed = 0;
  for (unsigned i=0; i*stride<64 && record+i<rows.live[p]; ++i) {
    const Header h = headers[row+i];
    const uint64_t v = s.kind == 5 ? h.cycle_flags >> 30 :
        s.kind == 1 ? digit_window(job.cycle,h.cycle_flags & records::cycle_mask,start) :
                      digit_window(job.base,h.bases[s.kind-2],start);
    packed |= (v & mask) << (i*stride);
  }
  return packed;
}

BJK_LOCAL void project(const Projection& job, const Population& rows, const Segment& s, uint64_t word) {
  uint64_t v = packed_word(job,rows,s,word);
  const unsigned width = 1u << s.log_columns;
  const uint64_t row = s.row + ((word << 6) >> s.log_columns);
  const unsigned column = s.column + (unsigned(word << 6) & (width-1));
  auto* dst = at<uint64_t>(job.table)+4*row+column/64;
  if (width >= 64) {
    *dst = v;
    return;
  }
  // Disjoint narrow rectangles can share the same committed word. Replace
  // only these bits, including zeros, even when scratch contains stale data.
  const unsigned shift = column & 63;
  const uint64_t mask = ((uint64_t(1) << width)-1) << shift;
  for (unsigned i=0; i<64; i+=width) {
    const uint64_t bits = (v << shift) & mask;
#ifdef __CUDACC__
    auto* ptr = reinterpret_cast<unsigned long long*>(dst);
    atomicAnd(ptr,~mask);
    if (bits) atomicOr(ptr,bits);
#else
    *dst = (*dst & ~mask) | bits;
#endif
    if (i+width<64) dst += 4;
    v >>= width;
  }
}

BJK_LOCAL uint64_t word_count(const Projection& job, const Segment& s) {
  return uint64_t(1) << (job.records.bits[s.corner]+s.local_bits-6);
}

#ifdef __CUDACC__
__global__ void merge(const __grid_constant__ Projection job) {
  if (*at<const uint32_t>(job.status)) return;
  const auto rows = population(job.records);
  if (!blockIdx.x && !blockIdx.y && !tid()) placed(job.records);
  const auto& s = job.segments[blockIdx.y];
  const uint64_t n = word_count(job,s);
  for (uint64_t i=blockIdx.x*width()+tid(); i<n; i+=gridDim.x*width()) project(job,rows,s,i);
}

extern "C" int bjk_place_records_cuda(uint64_t stream, const Projection* job) {
  if (auto error = cudaGetLastError()) return int(error);
  if (!job->count) return 0;
  uint64_t longest = 0;
  for (unsigned i=0; i<job->count; ++i) {
    const auto& s = job->segments[i];
    const auto words = uint64_t(1) << (job->records.bits[s.corner]+s.local_bits-6);
    if (words > longest) longest = words;
  }
  const unsigned blocks = longest >= 256*1024 ? 1024 : unsigned((longest+255)/256);
  merge<<<dim3(blocks,job->count),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(*job);
  return int(cudaGetLastError());
}
#else
extern "C" void bjk_place_records_host(const Projection* job) {
  if (*at<const uint32_t>(job->status)) return;
  const auto rows = population(job->records);
  placed(job->records);
  for (unsigned i=0; i<job->count; ++i) {
    const auto& s = job->segments[i];
    for (uint64_t w=0; w<word_count(*job,s); ++w) project(*job,rows,s,w);
  }
}
#endif
} // namespace bjk::k2::placement
