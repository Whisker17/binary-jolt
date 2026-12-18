typedef struct {
    uint64_t rows, ports, straddles, tape_words, highest_word, record_start;
    int64_t nonzero_delta[65];
} Census;
typedef struct { uint64_t word; size_t tape_index; } Undo;
typedef struct { uint64_t cycle, post_start, post_count; } PortRecord;
typedef struct { uint64_t address; const uint64_t *words; size_t len; } PortInput;
typedef struct { PortInput input[3]; size_t writer; uint64_t post[25]; } SegmentPort;

typedef struct { uint64_t keccak[4], bigint; } CallCounts;
typedef struct SegmentLog {
    uint64_t *tape;
    Undo *undo;
    PortRecord *ports;
    uint64_t *post, *dirty_pages, *dirty_bits, *counts;
    Census *census;
    CallCounts *calls;
    uint64_t post_origin;
    const uint64_t *tape_start, *post_start;
    int (*port)(void*,void*,uint64_t,size_t,const uint64_t*,SegmentPort*,uint64_t**);
    void *scratch;
} SegmentLog;

_Static_assert(sizeof(Census)==568 && sizeof(SegmentLog)==112 &&
               sizeof(SegmentPort)==280 && sizeof(Undo)==16 &&
               sizeof(PortRecord)==24, "native segment ABI");

static inline void segment_count(SegmentLog *log, unsigned domain) {
    if (domain != NO_DOMAIN) ++log->counts[domain];
}

static inline void segment_word(BaseLog *base, uint64_t address, uint64_t before,
                                uint64_t after, int store) {
    SegmentLog *log = base->segment;
    const uint64_t word = (address - base->lowest) >> 3;
    Census *census = log->census;
    if (word > census->highest_word) census->highest_word = word;
    if (store) {
        *log->undo++ = (Undo){word, (uint64_t)(log->tape - log->tape_start)};
        const uint64_t page = word / (SCOUT_PAGE_BYTES / sizeof(uint64_t));
        const uint64_t mask = UINT64_C(1) << (page % 64);
        uint64_t *bits = log->dirty_bits + page / 64;
        if (!(*bits & mask)) {
            *bits |= mask;
            *log->dirty_pages++ = page;
        }
        const unsigned width = word ? 64 - __builtin_clzll(word) : 0;
        census->nonzero_delta[width] += (after != 0) - (before != 0);
    }
    *log->tape++ = before;
}

__attribute__((visibility("hidden")))
int jolt_segment_port(BaseMemory*,uint64_t,uint64_t,const uint64_t*,unsigned);

static inline int segment_port_ram(NodeLog *node, uint64_t address, size_t words, int store) {
    return !(address & 7) && address >= (store ? node->store_floor : BASE_RAM_START) &&
           address <= node->ram_end && 8 * words <= node->ram_end - address;
}
