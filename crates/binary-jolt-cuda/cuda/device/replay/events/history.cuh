#pragma once

// These hooks run in the common fragment replay, before the seam pass publishes or
// patches a row. Boundary cursors are absolute. Mask and record cycles start
// at zero in each proof, independently of the first checkpoint's row.
namespace z_history {
using binary_fragment::Boundary;
using binary_fragment::Text;

#include "../../ram/stream.cuh"
#include "../../../keccak_gkr/records/ranked.cuh"
using ranked::MaxStreams;
using Stream = ranked::Stream<uint32_t,uint64_t>;

struct Outputs {
  Stream streams[MaxStreams];
  uint32_t count, groups;
};
struct PortRecord { U cycle, post_start, post_count; };
static_assert(sizeof(Stream) == 48 && sizeof(Outputs) == 776 && sizeof(PortRecord) == 24);

template<class T>
struct Slab {
  const T* data;
  U first, count;
  DEVICE_TRACE_FN bool covers(U start, U stop) const {
    return (!count || data) && stop >= start && start >= first && stop - first <= count &&
        count <= ~U(0) - first;
  }
  DEVICE_TRACE_FN const T& at(U i) const { return data[i-first]; }
};

struct Source {
  Slab<U> tape, overflow;
  Slab<PortRecord> ports;
  Slab<U> posts;
  U origin, rows, x32;
  // The device scan supplies one exclusive family prefix per fragment
  // and a final sentinel, in the same order as the output streams.
  const uint32_t* prefixes;
  const uint32_t* rules;
  uint32_t fragments, rule_count;

  DEVICE_TRACE_FN bool covers(U first, U stop) const {
    if (tape.count > ~U(0)-tape.first) return false;
    const U split = tape.first + tape.count;
    if (!overflow.count) return tape.covers(first,stop);
    return overflow.first == split && tape.covers(first < split ? first : split, split) &&
        overflow.covers(split, stop > split ? stop : split) && stop >= first;
  }
  DEVICE_TRACE_FN U word(U i) const {
    return i - tape.first < tape.count ? tape.at(i) : overflow.at(i);
  }
};

static_assert(sizeof(Source) == 144);

DEVICE_TRACE_FN bool valid_ram(const DeviceTraceGeometry& g) {
  return g.kr && g.kr <= 25 && !(g.lowest & 7) &&
      g.lowest <= ~U(0) - ((U(8) << g.kr) - 1);
}

DEVICE_TRACE_FN void reject(U* receipt) {
#ifdef __CUDA_ARCH__
  atomicOr(reinterpret_cast<unsigned long long*>(receipt+1), 1ull);
#else
  receipt[1] = 1;
#endif
}

class Cursor {
  const Source& src;
  const Outputs& out;
  U tape, port, post, next_cycle;
  uint32_t next[MaxStreams];
  const uint32_t* stop = nullptr;
  bool valid;

  DEVICE_TRACE_FN bool prefixes(U i, U stride) const {
    if (!src.rows || src.rows > (U(1)<<26) || src.origin > ~U(0)-src.rows ||
        src.fragments != 1 + (src.origin%1024 + src.rows-1)/1024 ||
        !ranked::valid(out,src.rule_count,unsigned(src.rows)) ||
        (out.count && (!src.prefixes || !src.rules))) return false;
    for (; i < U(src.fragments)*out.count; i += stride) {
      const unsigned s = i%out.count;
      const unsigned left = src.prefixes[i], right = src.prefixes[i+out.count];
      if (left > right || right > out.streams[s].live || (i < out.count && left) ||
          (i+out.count >= U(src.fragments)*out.count && right != out.streams[s].live))
        return false;
    }
    return true;
  }

public:
  // A decreasing interval lets two other fragments claim the same rank.
  // Every worker must validate its share before any worker starts replay.
  template<class Group>
  DEVICE_TRACE_FN Cursor(Group grid, const Source& source, const Outputs& outputs, U* receipt)
      : src(source), out(outputs) {
    if (!prefixes(grid.thread_rank(),grid.size())) reject(receipt);
    grid.sync();
    valid = !receipt[1];
  }

  DEVICE_TRACE_FN bool begin(unsigned lane, const Boundary& left, const Boundary& right,
                             U hidden_writes = 0) {
    stop = nullptr;
    const bool first = lane == 0, last = lane + 1 == src.fragments;
    if (!valid || lane >= src.fragments ||
        left.row < src.origin || right.row <= left.row || right.row - src.origin > src.rows ||
        ((left.pc | right.pc) & 3) || hidden_writes ||
        left.x[31] != src.x32 || right.x[31] != src.x32 ||
        // A cut clips only its two outer edges of the absolute scout grid.
        (first ? left.row != src.origin : left.row % 1024 != 0) ||
        (last ? right.row != src.origin + src.rows : right.row % 1024 != 0) ||
        left.row / 1024 - src.origin / 1024 != lane ||
        left.row / 1024 != (right.row - 1) / 1024 ||
        !src.covers(left.tape,right.tape) || !src.ports.covers(left.ports,right.ports) ||
        !src.posts.covers(left.posts,right.posts) ||
        (first && (left.tape != src.tape.first || left.ports != src.ports.first ||
                   left.posts != src.posts.first)) ||
        (last && (right.tape != src.tape.first + src.tape.count + src.overflow.count ||
                  right.ports != src.ports.first + src.ports.count ||
                  right.posts != src.posts.first + src.posts.count)) ||
        right.ports-left.ports > right.row-left.row) return false;
    next_cycle = left.row - src.origin;
    tape = left.tape;
    port = left.ports;
    post = left.posts;
    stop = out.count ? src.prefixes + (lane + 1) * out.count : nullptr;
    for (unsigned s = 0; s < out.count; ++s) next[s] = src.prefixes[lane*out.count+s];
    return true;
  }

  DEVICE_TRACE_FN bool finish(const Boundary& right,
      U pc, U zero, U x0, U x32, U hidden_writes = 0) const {
    if (tape != right.tape || port != right.ports || post != right.posts ||
        pc != right.pc || zero != right.zero || x0 || x32 != right.x[31] || hidden_writes)
      return false;
    for (unsigned s = 0; s < out.count; ++s) if (next[s] != stop[s]) return false;
    return true;
  }

  // The same admitted rule selects the RAM reader and the compact pair
  // ordinal. A claimed record belongs to just this fragment's rank interval.
  DEVICE_TRACE_FN const Stream* claim(unsigned category, U code, U instruction,
                                      unsigned& rank, const uint32_t*& recipe) {
    if (!stop) return nullptr;
    for (unsigned s = 0; s < out.count; ++s) {
      const auto& stream = out.streams[s];
      if (stream.category() != category) continue;
      for (unsigned j = 0; j < stream.rule_count; ++j) {
        const auto* rule = src.rules + 8 * (stream.first_rule + j);
        if ((category ? rule[0]>>8 : rule[0]) != code || ranked::instruction(rule) != instruction) continue;
        if (next[s] >= stop[s] || !stream.accepts(rule,s)) return nullptr;
        recipe = rule;
        rank = next[s]++;
        return &stream;
      }
    }
    return nullptr;
  }

  DEVICE_TRACE_FN bool is_call(const Text& text) const {
    if (!stop || text.valid != 1 || text.mode || text.registers != 0x0c0b0a) return false;
    for (unsigned s = 0; s < out.count; ++s) {
      const auto& stream = out.streams[s];
      if (stream.category() != 0) continue;
      for (unsigned j = 0; j < stream.rule_count; ++j) {
        const auto* rule = src.rules + 8 * (stream.first_rule + j);
        if (rule[0] == text.imm && ranked::instruction(rule) == text.raw) return true;
      }
    }
    return false;
  }

  // The register owner supplies the fetched operands and applies result to
  // rd only when rd != x0. execute updates word zero even for a fused store.
  DEVICE_TRACE_FN bool scalar(const Boundary& right,
      const DeviceTraceGeometry& g, const DeviceTraceInstruction& d, U cycle, U index,
      U base, U value, U ca, U cb, U old_rd, U& pc, U& zero, U& result,
      DeviceTraceReplay& row) {
    if (!valid_ram(g) || !flag(d,23) || flag(d,24) || flag(d,25) || !flag(d,0) ||
        d.crs2 != d.rs1 || cb != base || d.ci != d.imm-g.lowest || (pc & 3) ||
        (d.rs1 | d.rs2 | d.rd | d.crs1 | d.crs2 | d.crd) >= 32 ||
        (!d.rs1 && base) || (!d.rs2 && value) || (!d.crs1 && ca) || (!d.crd && old_rd) ||
        cycle < next_cycle || cycle >= src.rows || src.origin + cycle >= right.row) return false;
    next_cycle = cycle + 1;
    const U address = base + d.imm;
    const U relative = address - g.lowest;
    const unsigned offset = unsigned(address & 7), bits = (d.flags >> 8) & 127;
    const bool store = flag(d,1);
    if ((!store && (d.mask != (U(1) << LOAD) || d.crd != d.rd)) ||
        (store && (d.mask || d.rd)) ||
        (bits != 8 && bits != 16 && bits != 32 && bits != 64) ||
        d.wm != (~U(0) >> (64-bits)) || address < g.lowest ||
        address > ~U(0) - (bits/8 - 1) || (store && (value != old_rd || d.crd != d.rs2)))
      return false;
    const unsigned width = bits / 8;
    const bool crossing = offset + width > 8;
    if (!(g.mode & DEVICE_TRACE_Z_MODE) && (address & (width-1))) return false;
    const U word = relative >> 3;
    if (word + U(crossing) >= (U(1) << g.kr) || tape >= right.tape ||
        right.tape-tape < 1 + U(crossing)) return false;
    const U lo = src.word(tape), hi = crossing ? src.word(tape+1) : 0;
    if (!word && lo != zero) return false;
    row = execute(d,base,value,ca,cb,old_rd,pc,zero,tape,lo,index,result,g,crossing,hi);
    if (!crossing) return true;
    ++tape;
    if ((!d.rd && row.words[5]) || (!store && width == 8 && !flag(d,3))) return false;
    unsigned rank;
    const uint32_t* recipe;
    const auto* s = claim(store ? ranked::Store : ranked::Load,offset,selector(d) | (width<<16),rank,recipe);
    if (!s) return false;
    uint32_t* key = s->headers + 2ull*rank;
    key[0] = uint32_t(cycle);
    key[1] = uint32_t(word) | (recipe[7] << 25);
    U* data = s->payload + U(rank)*s->stride;
    data[0] = lo;
    data[1] = hi;
    if (store) {
      const auto delta = ranked::store_delta(recipe,lo,hi,value);
      data[2] = delta.lo;
      data[3] = delta.hi;
    }
    return true;
  }

  DEVICE_TRACE_FN bool call(const Boundary& right,
      const DeviceTraceGeometry& g, const Text& text, U cycle, U index,
      U x10, U x11, U x12, U& pc, U& zero, DeviceTraceReplay& row) {
    if (cycle < next_cycle || cycle >= src.rows || src.origin + cycle >= right.row ||
        port >= right.ports || !valid_ram(g) || text.valid != 1 || text.mode ||
        (pc & 3) || text.pc != pc ||
        text.fall != pc+4 || text.target != pc || text.registers != 0x0c0b0a) return false;
    next_cycle = cycle + 1;
    unsigned rank;
    const uint32_t* recipe;
    const auto* s = claim(0,text.imm,text.raw,rank,recipe);
    if (!s) return false;
    const unsigned flavour = recipe[6]>>16;
    const auto& record = src.ports.at(port);
    if (record.cycle != src.origin + cycle || record.post_start != post ||
        record.post_count != s->delta_width || post > right.posts || s->delta_width > right.posts-post)
      return false;
    uint32_t* header = s->headers + 4ull*rank;
    header[0] = ranked::call_header(uint32_t(cycle), flavour);
    U* data = s->payload + U(rank)*s->stride;
    U* delta = s->changes ? s->changes + U(rank)*s->delta_width : data + s->old_count();
    const U bases[3] = {x10,x11,x12}, before = zero;
    unsigned used = 0, written = 0;
    for (unsigned p = 0; p < 3; ++p) {
      const unsigned port_spec = recipe[4+p], n = port_spec & 255;
      header[p+1] = 0;
      if (!n) continue;
      if (tape > right.tape || n > right.tape-tape || (bases[p]&7) ||
          bases[p] < g.lowest || bases[p] > ~U(0)-8*(n-1)) return false;
      const U word = (bases[p]-g.lowest) >> 3;
      if (word + n > (U(1) << g.kr)) return false;
      header[p+1] = uint32_t(word);
      // Aliased ports all read the pre-call image, including address zero.
      for (unsigned j = 0; j < n; ++j) {
        const U value = src.word(tape++);
        if (!word && !j && value != before) return false;
        data[used++] = value;
        if (port_spec & 256) {
          const U after = src.posts.at(post++);
          delta[written++] = value ^ after;
          if (!word && !j) zero = after;
        }
      }
    }
    for (; used < s->old_count(); ++used) data[used] = 0;
    ++port;
    pc = text.fall;
    row = DeviceTraceReplay{{x10,x11,x12,before,pc,0},index,0};
    return true;
  }
};

// The seam pass owns both stores. Re-read only the omitted boundary positions and
// their actual predecessors, including singleton fragments and both PADs.
struct Seams {
  const uint32_t* indices;
  const U *ram, *original, *prev_address, *prev_ft2;
  const Text* text;
  U text_rows, cycles, active, pad_index, pad_fall;
  unsigned pos_start;

  DEVICE_TRACE_FN bool check(U first, U end) const {
    if (first > end || end > cycles || cycles > (U(1) << 26) || active > cycles ||
        pos_start > 249) return false;
    if (first == end) return true;
    if (!indices || !ram || !original || !prev_address || !prev_ft2 || !text) return false;
    for (U i = first; i < end && i-first < 2; ++i) {
      U expected = 0;
      if (i) {
        const U* row = original + 4*(i-1);
        const unsigned offset = pos_start & 63, k = pos_start >> 6;
        U indicators = row[k] >> offset;
        if (offset > 57) indicators |= row[k+1] << (64-offset);
        indicators &= 127;
        if (indicators & (indicators-1)) return false;
        const U pos = indicators ? lowest_bit(indicators)+1 : 0;
        expected = (ram[i-1] << 3) ^ pos;
      }
      if (prev_address[i] != expected) return false;
      U fall = 0;
      if (i >= 2) {
        const U index = indices[i-2];
        if (i-2 >= active) {
          if (index != pad_index) return false;
          fall = pad_fall;
        } else {
          if (index >= text_rows || text[index].valid != 1) return false;
          fall = text[index].fall;
        }
      }
      if (prev_ft2[i] != fall) return false;
    }
    return true;
  }
};

struct ScatterArgs {
  Source input;
  Outputs outputs;
  uint32_t recipes[128][8];
  Seams seams;
  U* completion;
  U generation, invocation;
  const U* incoming;
  U incoming_words;
  const U *patch_pairs, *patch_count;
  U patch_capacity;

  DEVICE_TRACE_FN Source source() const {
    Source src = input;
    src.rules = &recipes[0][0];
    return src;
  }

  // Keys increase in (cycle, word) order. Slots 6 and 7 are the raw delays.
  // Crossing maps are unavailable until after this check, so use the scattered keys.
  DEVICE_TRACE_FN bool patchable(U i) const {
    const U key = patch_pairs[2*i], cycle = key >> 3;
    if (cycle >= seams.cycles || (key & 7) >= 6 || (i && key <= patch_pairs[2*i-2])) return false;
    for (unsigned s=0; s<outputs.count; ++s) {
      const auto& stream = outputs.streams[s];
      if (!stream.crossing()) continue;
      unsigned lo = 0, hi = stream.live;
      while (lo < hi) {
        const unsigned mid = lo + (hi-lo)/2;
        const unsigned c = stream.headers[2*mid];
        if (c == cycle) return false;
        if (c < cycle) lo = mid+1; else hi = mid;
      }
    }
    return true;
  }
};
static_assert(sizeof(Seams) == 96 && sizeof(ScatterArgs) == 5176);

// Every participant reaches every barrier. The same packet that supplied
// the source and destinations carries the only writable completion lease.
template<class Group>
DEVICE_TRACE_FN void commit(Group grid, const ScatterArgs& a, bool ok) {
  const U i = grid.thread_rank(), stride = grid.size();
  U* done = a.completion;
  grid.sync();
  if (!ok || (!i && (done[2] || !a.invocation))) reject(done);
  grid.sync();
  const bool replayed = !done[1];
  grid.sync();
  if (replayed) {
    const auto& src = a.input;
    const auto& seams = a.seams;
    const U count = a.patch_count ? *a.patch_count : 0;
    bool valid = seams.active == src.rows && seams.active <= seams.cycles &&
        src.fragments && src.rows && seams.cycles <= (U(1)<<26) &&
        src.fragments == 1 + ((src.origin%1024 + src.rows-1)/1024) &&
        a.outputs.count <= MaxStreams && count <= a.patch_capacity &&
        count <= 6*seams.cycles && (!count || a.patch_pairs);
    for (U f=i; valid && f<src.fragments; f+=stride) {
      const U start = f ? 1024*f - src.origin%1024 : 0;
      const U stop = 1024*(f+1) - src.origin%1024;
      valid = seams.check(start, stop < src.rows ? stop : src.rows);
    }
    if (!i && valid) valid = seams.check(seams.active, seams.cycles);
    for (U r=seams.active+i; valid && r<seams.cycles; r+=stride) {
      if (!seams.indices || seams.indices[r] != seams.pad_index) valid = false;
    }
    for (U k=i; valid && k<count; k+=stride) valid = a.patchable(k);
    if (!valid) reject(done);
  }
  grid.sync();
  if (!i && !done[1]) {
    done[0] = a.generation;
    done[3] = a.invocation;
    done[2] = 0x5a32444f4e45ull;
  }
  grid.sync();
}
}  // namespace z_history
