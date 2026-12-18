__attribute__((visibility("hidden")))
int jolt_base_access_slow(BaseMemory*,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t*);
__attribute__((visibility("hidden")))
int jolt_base_access_straddle(BaseMemory*,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t*);
__attribute__((visibility("hidden")))
int jolt_base_access(BaseMemory*,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t*);

#define BASE_ACCESS_ERROR 4
static inline int finish_access(BaseLog *base, const Mem *m, int store, uint64_t metadata) {
#ifdef JOLT_SEGMENT
    segment_word(base, m->address, m->pre, m->post, store);
    segment_count(base->segment, (unsigned)metadata);
#else
    (void)metadata;
    *base->common.next++ = m->pre;
    *base->next_ram++ = ((m->address - base->lowest) >> 3)
        | ((uint64_t)(m->pre != 0) << 63)
        | ((uint64_t)(m->post != 0) << 62)
        | (store ? BASE_WRITE : 0);
#endif
    return 0;
}

static inline uint64_t load_value(uint64_t site, uint64_t word, uint64_t mask, unsigned width) {
    const uint64_t value = word & mask;
    const unsigned sign_shift = 64 - width * 8;
    return (site >> 34) & 1
        ? (uint64_t)((int64_t)(value << sign_shift) >> sign_shift)
        : value;
}

static inline void observe_ram(NodeLog *node, uint64_t first, uint64_t last) {
    if (first < node->min_address) node->min_address = first;
    if (last > node->max_address) node->max_address = last;
}

// The site encodes the decoded instruction index, log2 of its byte width,
// and signed-load and store bits.
static inline __attribute__((always_inline))
int jolt_base_access_inline(BaseMemory *mem, uint64_t site, uint64_t a, uint64_t b,
                            uint64_t imm, uint64_t row, uint64_t metadata, uint64_t *loaded) {
    BaseLog *base = mem->log;
    NodeLog *node = &base->common;
    uint64_t ea = a + imm;
    unsigned width = 1U << ((site >> 32) & 3);
    unsigned shift = (ea & 7) * 8;
    int store = (site >> 35) & 1;
    if (__builtin_expect(ea < (store ? node->store_floor : BASE_RAM_START)
                         || ea >= node->ram_end || (!BASE_MISALIGNED && (ea & (width - 1))), 0)) {
        return jolt_base_access_slow(mem, site, a, b, ea, row, metadata, loaded);
    }
    if (BASE_MISALIGNED && __builtin_expect((ea & 7) > 8 - width, 0)) {
        return jolt_base_access_straddle(mem, site, a, b, ea, row, metadata, loaded);
    }
    uint64_t *word = node->ram + (ea - BASE_RAM_START) / 8;
    uint64_t mask = UINT64_MAX >> (64 - width * 8);
    Mem m;
    m.address = ea & ~UINT64_C(7);
    m.pre = *word;
    if (store) {
        m.post = (m.pre & ~(mask << shift)) | ((b & mask) << shift);
        *word = m.post;
    } else {
        m.post = m.pre;
        *loaded = load_value(site, m.pre >> shift, mask, width);
    }
    observe_ram(node, m.address, m.address);
    return finish_access(base, &m, store, metadata);
}

#ifdef JOLT_BASE_INLINE
#define BASE_ACCESS jolt_base_access_inline
#elif defined(JOLT_SEGMENT)
#define BASE_SITE_LOAD64 UINT64_C(3)
#define BASE_SITE_STORE64 (BASE_SITE_LOAD64 | UINT64_C(8))

__attribute__((visibility("hidden")))
int jolt_segment_ld(BaseMemory*,uint32_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t*);
__attribute__((visibility("hidden")))
int jolt_segment_sd(BaseMemory*,uint32_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t*);

// Generated sites are literals, so clang resolves this selection in each region.
#define BASE_ACCESS(mem,site,a,b,imm,row,metadata,loaded) \
    (((site) >> 32) == BASE_SITE_LOAD64 \
         ? jolt_segment_ld(mem,(uint32_t)(site),a,imm,row,metadata,loaded) \
         : ((site) >> 32) == BASE_SITE_STORE64 \
             ? jolt_segment_sd(mem,(uint32_t)(site),a,b,imm,row,metadata,loaded) \
             : jolt_base_access(mem,site,a,b,imm,row,metadata,loaded))
#else
#define BASE_ACCESS jolt_base_access
#endif
