#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define BJC_PLACED_INLINE __host__ __device__ __forceinline__
#else
#define BJC_PLACED_INLINE inline
#endif

namespace bjc_records {
using U = uint64_t;

BJC_PLACED_INLINE void latch(unsigned* fault, unsigned code) {
#ifdef __CUDA_ARCH__
    atomicCAS(fault, 0u, code);
#else
    if (!*fault) *fault = code;
#endif
}

// The slab stores byte offsets. Native columns address one word of the first sheet.
struct PlacedM {
    U slab, advice, rows, trace[4], columns[5], active, fault;

    BJC_PLACED_INLINE bool span(U first, U pointers, U live) const {
        if (!slab || !rows || !fault || !active || active > (U(1) << 32) ||
            !live || first > active || live > active - first || advice % sizeof(U) ||
            pointers % sizeof(uint32_t) || pointers > advice ||
            live > (advice - pointers) / sizeof(uint32_t) ||
            advice > UINT64_MAX - slab || first + live > (UINT64_MAX - slab - advice) / sizeof(U) ||
            (slab | rows) % sizeof(U) || fault % sizeof(uint32_t)) return false;
        for (auto address : trace) if (!address || address % sizeof(U)) return false;
        for (auto column : columns) if (column >= 256) return false;
        return true;
    }

    BJC_PLACED_INLINE void reject(unsigned code = 1) const {
        latch(reinterpret_cast<unsigned*>(fault), code);
    }

    BJC_PLACED_INLINE bool cycle(U pointers, U index, U& result) const {
        result = reinterpret_cast<const uint32_t*>(slab + pointers)[index];
        if (result < active) return true;
        reject();
        return false;
    }

    BJC_PLACED_INLINE U native(U i) const {
        return reinterpret_cast<const U*>(rows)[4 * i + columns[0] / 64];
    }

    BJC_PLACED_INLINE U flag(U value, U field) const {
        return (value >> (columns[field] % 64)) & 1;
    }

    BJC_PLACED_INLINE U position(U value) const {
        U result = 0;
        for (unsigned chunk = 0; chunk < 2; ++chunk) {
            const U indicators = value >> (columns[chunk] % 64);
            for (unsigned digit = 1; digit < 8; ++digit)
                result ^= (((indicators >> (digit - 1)) & 1) * digit) << (3 * chunk);
        }
        return result;
    }

    BJC_PLACED_INLINE U word(U source, U rank, U i) const {
        if (source == 3) return reinterpret_cast<const U*>(slab + advice)[rank];
        if (source == 2) return reinterpret_cast<const U*>(trace[2])[i]
                             ^ reinterpret_cast<const U*>(trace[3])[i];
        return reinterpret_cast<const U*>(trace[source])[i];
    }
};
static_assert(sizeof(PlacedM) == 112);
}
#undef BJC_PLACED_INLINE
