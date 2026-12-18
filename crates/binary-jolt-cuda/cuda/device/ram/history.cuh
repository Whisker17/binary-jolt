// Included inside bjg in both RAM translation units.
#include "stream.cuh"
#include "../../keccak_gkr/records/ranked.cuh"

template<class Header, class Word>
struct HistorySlot : ranked::Stream<Header, Word> {
  __device__ uint64_t header_width() const { return this->crossing() ? 2 : 4; }
  __device__ const uint32_t* header(unsigned r) const {
    if (r >= this->live) __trap();
    return this->headers + header_width() * r;
  }
  __device__ unsigned cycle(unsigned r) const {
    return this->crossing() ? header(r)[0] : ranked::cycle(header(r)[0]);
  }
  __device__ unsigned code(unsigned r) const {
    return this->crossing() ? header(r)[1] >> 25 : ranked::flavour(header(r)[0]);
  }
  __device__ unsigned base(unsigned r, unsigned p) const {
    return this->crossing() ? header(r)[1] & 0x1ffffffu : header(r)[p+1];
  }
  __device__ uint64_t old(unsigned r, unsigned lane) const {
    if (r >= this->live || lane >= this->old_count()) __trap();
    return this->payload[uint64_t(r) * this->stride + lane];
  }
  __device__ uint64_t delta(unsigned r, unsigned w) const {
    if (r >= this->live || w >= this->delta_width) __trap();
    return this->changes ? this->changes[uint64_t(r)*this->delta_width+w] :
        this->payload[uint64_t(r)*this->stride+this->old_count()+w];
  }
};

template<class Slot>
struct HistoryDirectory {
  unsigned* fault;
  Slot streams[ranked::MaxStreams];
  __device__ void reject() const { if (fault) atomicOr(fault,1u); else __trap(); }
  __device__ bool failed() const { return fault && atomicAdd(fault,0u); }
  uint32_t count, groups;
  bool valid(unsigned rules, unsigned cycles) const {
    return count && fault && ranked::valid(*this,rules,cycles);
  }
  __device__ const Slot& at(unsigned slot) const {
    if (slot >= count) __trap();
    return streams[slot];
  }
  __device__ unsigned owner(unsigned i) const {
    // Empty families share the next populated family's start. Take the
    // last equal start so a live rank never selects an empty descriptor.
    unsigned slot = 0;
    while (slot + 1 < count && streams[slot+1].start <= i) ++slot;
    return slot;
  }
};

using HistoryStream = HistorySlot<const uint32_t, const uint64_t>;
using HistoryStreams = HistoryDirectory<HistoryStream>;

struct RawHistory {
  uint64_t native_old, native_inc, status, records;
  const uint32_t *directory, *occurrences, *writers;
  HistoryStreams families;

  __device__ uint64_t record(unsigned group) const {
    if (group >= families.groups) __trap();
    return reinterpret_cast<const uint64_t*>(records)[group];
  }
  __device__ uint64_t old(unsigned occurrence) const {
    const unsigned group = occurrences[2ull*occurrence];
    const uint64_t key = record(group);
    return families.at(key >> 48).old(uint32_t(key), occurrence - directory[4ull*group+1]);
  }
  __device__ uint64_t delta(unsigned writer) const {
    const unsigned group = occurrences[2ull*writers[writer]];
    const uint64_t key = record(group);
    return families.at(key >> 48).delta(uint32_t(key), writer - directory[4ull*group+2]);
  }
};

struct IndexedPack {
  HistoryStreams families;
  const uint8_t* local;
  const uint32_t* bases;
  const F128* bit;
};
static_assert(sizeof(HistoryStream) == 48 && sizeof(HistoryStreams) == 784);
static_assert(sizeof(RawHistory) == 840 && sizeof(IndexedPack) == 808);
#define BJG_HAS_HISTORY_STREAMS 1
