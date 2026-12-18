int jolt_base_access(BaseMemory *mem, uint64_t site, uint64_t a, uint64_t b,
                     uint64_t imm, uint64_t row, uint64_t metadata, uint64_t *loaded) {
    return jolt_base_access_inline(mem, site, a, b, imm, row, metadata, loaded);
}

#if defined(JOLT_SEGMENT) && !defined(JOLT_BASE_INLINE)
int jolt_segment_ld(BaseMemory *mem, uint32_t index, uint64_t a, uint64_t imm,
                    uint64_t row, uint64_t metadata, uint64_t *loaded) {
    return jolt_base_access_inline(mem, (BASE_SITE_LOAD64 << 32) | (uint64_t)index, a, 0,
                                   imm, row, metadata, loaded);
}

int jolt_segment_sd(BaseMemory *mem, uint32_t index, uint64_t a, uint64_t b, uint64_t imm,
                    uint64_t row, uint64_t metadata, uint64_t *loaded) {
    return jolt_base_access_inline(mem, (BASE_SITE_STORE64 << 32) | (uint64_t)index, a, b,
                                   imm, row, metadata, loaded);
}
#endif

static inline int finish_straddle(BaseLog *base, const Mem *m, int store, uint64_t ea,
                                  uint64_t row, uint64_t metadata) {
#ifdef JOLT_SEGMENT
    (void)row;
    segment_word(base, m->address, m->pre, m->post, store);
    segment_word(base, m->address + 8, m->second_pre, m->second_post, store);
    ++base->segment->census->straddles;
    segment_count(base->segment, straddle_domains[metadata >> 32][ea & 7]);
    return 0;
#else
    (void)metadata;
    *base->next_second++ = (SecondWord){base->source_row + row, m->second_pre, 0};
    *base->next_straddle++ = (CutStraddle){.address = ea, .second_post = m->second_post};
    return finish_access(base, m, store, 0);
#endif
}

int jolt_base_access_straddle(BaseMemory *mem, uint64_t site, uint64_t a, uint64_t b,
                             uint64_t ea, uint64_t row, uint64_t metadata, uint64_t *loaded) {
    // The inline caller admits the first word and guarantees a nonzero shift.
    BaseLog *base = mem->log;
    NodeLog *node = &base->common;
    const unsigned width = 1U << ((site >> 32) & 3);
    const int store = (site >> 35) & 1;
    const unsigned shift = (ea & 7) * 8;
    const unsigned rest = 64 - shift;
    if (node->ram_end - ea < width) {
        return jolt_base_access_slow(mem, site, a, b, ea, row, metadata, loaded);
    }

    uint64_t *words = node->ram + (ea - BASE_RAM_START) / 8;
    Mem m;
    m.address = ea & ~UINT64_C(7);
    m.pre = words[0];
    m.second_pre = words[1];
    const uint64_t mask = UINT64_MAX >> (64 - width * 8);
    if (store) {
        const uint64_t value = b & mask;
        m.post = (m.pre & ~(mask << shift)) | (value << shift);
        m.second_post = (m.second_pre & ~(mask >> rest)) | (value >> rest);
        words[0] = m.post;
        words[1] = m.second_post;
    } else {
        m.post = m.pre;
        m.second_post = m.second_pre;
        *loaded = load_value(site, (m.pre >> shift) | (m.second_pre << rest), mask, width);
    }
    observe_ram(node, m.address, m.address + 8);
    return finish_straddle(base, &m, store, ea, row, metadata);
}

int jolt_base_access_slow(BaseMemory *mem, uint64_t site, uint64_t a, uint64_t b,
                          uint64_t ea, uint64_t row, uint64_t metadata, uint64_t *loaded) {
    BaseLog *base = mem->log;
    NodeLog *node = &base->common;
    const unsigned width = 1U << ((site >> 32) & 3);
    const int store = (site >> 35) & 1;
    const unsigned lane = ea & 7;
    const uint64_t address = ea & ~UINT64_C(7);
    const uint64_t advice_offset = address - base->advice.start;
    if (!store && (BASE_MISALIGNED || !(ea & (width - 1))) && lane <= 8 - width &&
        base->advice.len >= 8 && advice_offset <= base->advice.len - 8) {
        uint64_t word;
        __builtin_memcpy(&word, base->advice.bytes + advice_offset, sizeof(word));
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        word = __builtin_bswap64(word);
#endif
        const uint64_t mask = UINT64_MAX >> (64 - width * 8);
        *loaded = load_value(site, word >> (lane * 8), mask, width);
        const Mem advice = {.address = address, .pre = word, .post = word};
        observe_ram(node, address, address);
        return finish_access(base, &advice, 0, metadata);
    }
    Mem m = {0};
    if (mem->callback(mem->ctx, (uint32_t)site, a, b, &m)) return 1;
    node->ram = m.ram;
    *loaded = m.loaded;
    if (lane > 8 - width) {
        return finish_straddle(base, &m, store, ea, row, metadata);
    } else {
        return finish_access(base, &m, store, metadata);
    }
}
