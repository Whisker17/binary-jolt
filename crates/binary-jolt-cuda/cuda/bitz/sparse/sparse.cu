#include "round.cuh"
#include "preload.cuh"
#include "reduce.cuh"

using namespace bjc_sparse;

namespace {

constexpr unsigned GroupChunk = 128;

struct ComparisonPositionScratch {
    F128 bit_weights[64];
    F128 position_weights[32];
    F128 coefficients[64][2];
    F128 common[2][2];
    F128 zero_pair[2];
};

__device__ __forceinline__ F128 position_warp_sum(F128 value, unsigned tile_threads, unsigned mask) {
    switch (tile_threads) {
        case 4:  return bjc::warp_reduce_xor_subgroup<4>(value, mask);
        case 8:  return bjc::warp_reduce_xor_subgroup<8>(value, mask);
        case 16: return bjc::warp_reduce_xor_subgroup<16>(value, mask);
        default: return bjc::warp_reduce_xor_subgroup<32>(value, mask);
    }
}

template <unsigned ActiveNodes>
__device__ __forceinline__ void sparse_block_reduce(const Args& a, F128 (&sums)[ActiveNodes]) {
    static_assert(ActiveNodes >= 1 && ActiveNodes <= Nodes);
    F128* output = a.tiles == 1
        ? reinterpret_cast<F128*>(a.p[7])
        : reinterpret_cast<F128*>(a.p[6]) + Nodes * blockIdx.x;
    __shared__ F128 warps[ActiveNodes][bjc::REDUCE_WARPS];
#pragma unroll
    for (unsigned lane = 0; lane < ActiveNodes; ++lane) {
        sums[lane] = bjc::warp_reduce_xor(sums[lane]);
        if ((threadIdx.x & 31) == 0) warps[lane][threadIdx.x / 32] = sums[lane];
    }
    __syncthreads();
    if (threadIdx.x < bjc::REDUCE_WARPS) {
#pragma unroll
        for (unsigned lane = 0; lane < ActiveNodes; ++lane) {
            const F128 value = bjc::warp_reduce_xor_subgroup<bjc::REDUCE_WARPS>(
                warps[lane][threadIdx.x], bjc::REDUCE_WARP_MASK);
            if (threadIdx.x == 0) output[lane] = value;
        }
        if constexpr (ActiveNodes < Nodes) {
            if (threadIdx.x == 0) {
                for (unsigned lane = ActiveNodes; lane < Nodes; ++lane) output[lane] = zero();
            }
        }
    }
}

template <unsigned Split>
__device__ __forceinline__ void fill_decoder_group_masses(const Args& a, const Member& m,
                                                          U block_base, U g_base, U g_count,
                                                          F128* block_masses) {
    const uint64_t* plan = shape(a, m);
    const F128* table = fields(a);
    const auto* supports = reinterpret_cast<const DecoderRecordSupport*>(plan + 3);
    const uint64_t* groups = reinterpret_cast<const uint64_t*>(supports + plan[1]);
    for (U offset = threadIdx.x; offset < g_count; offset += Threads) {
        const uint64_t* descriptor = groups + 4 * (g_base + offset);
        const auto& support = supports[descriptor[0]];
        block_masses[offset] = decoder_block_mass_d0<Split>(
            m, support, table + support.point_offset, block_base, table[descriptor[2]]);
    }
}

template <unsigned Split, typename Visit>
__device__ __forceinline__ void decoder_sources_d0_cached(const Args& a, const Member& m,
                                                          U record, U local, U g_base, U g_count,
                                                          const F128* block_masses, Visit visit) {
    const uint64_t* plan = shape(a, m);
    const F128* table = fields(a);
    const auto* supports = reinterpret_cast<const DecoderRecordSupport*>(plan + 3);
    const uint64_t* groups = reinterpret_cast<const uint64_t*>(supports + plan[1]);
    for (U offset = 0; offset < g_count; ++offset) {
        const F128 bm = block_masses[offset];
        if ((bm.lo | bm.hi) == 0) continue;
        const uint64_t* descriptor = groups + 4 * (g_base + offset);
        const auto& support = supports[descriptor[0]];
        const F128 weight =
            decoder_thread_mass_d0<Split>(m, support, table + support.point_offset, local, bm);
        if ((weight.lo | weight.hi) == 0) continue;
        const uint64_t fixed = record & ((uint64_t(1) << support.low_log) - 1);
        visit(weight, table + descriptor[3] + 64 * fixed, descriptor[1]);
    }
}

template <bool IsSigned>
__device__ void comparison_position_round(const Args& a, const Member& m,
    ComparisonPositionScratch& scratch, F128 (&sums)[3]) {
    const unsigned lane = threadIdx.x;
    const unsigned bound = unsigned(a.round - PositionRounds);
    const unsigned width = 1u << bound;
    if (lane < 64) scratch.bit_weights[lane] = eq_at(bound_point(a), PositionRounds, lane);
    if (lane < width) scratch.position_weights[lane] = eq_at(bound_point(a) + PositionRounds, bound, lane);
    __syncthreads();

    // Contract the bit dimension before binding positions. Each suffix and side
    // uses the same coefficients for all positions in its group.
    const auto* cache = fields(a) + m.log_capacity;
    const unsigned group_threads = 4 * width;
    const unsigned low = (lane / 4) & (width - 1);
    const unsigned position = lane / 4;
    F128 products[2]{};
    for (unsigned bit = lane & 3; bit < 64; bit += 4) {
        for (unsigned i = 0; i < 2; ++i)
            products[i] = f128_add(products[i], comparison_weight(bit, position, i, scratch.bit_weights[bit]));
    }
    const unsigned tile_threads = group_threads < 32 ? group_threads : 32;
    const unsigned local = lane & (tile_threads - 1);
    const unsigned mask = unsigned(((uint64_t(1) << tile_threads) - 1) << ((lane & 31) - local));
    for (unsigned i = 0; i < 2; ++i) {
        const F128 sum = position_warp_sum(f128_mul(scratch.position_weights[low], products[i]),
                                           tile_threads, mask);
        if (local == 0) scratch.coefficients[lane / tile_threads][i] = sum;
    }
    if (lane < 64) {
        for (unsigned i = 0; i < 2; ++i) {
            const F128 sum = bjc::warp_reduce_xor(f128_mul(scratch.bit_weights[lane],
                cache[64 * i + lane]));
            if ((lane & 31) == 0) scratch.common[lane / 32][i] = sum;
        }
    }
    if (lane < 2) {
        bjc::F128Accumulator side;
        for (unsigned k = 0; k < width; ++k)
            side.add(scratch.position_weights[k], cache[128 + lane * width + k]);
        scratch.zero_pair[lane] = side.reduce();
    }
    __syncthreads();

    if (lane < 64) {
        const unsigned tiles = group_threads / tile_threads;
        const unsigned first = (lane >> (bound + 1)) * 2 * tiles;
        F128 pair[2][4]{};
        for (unsigned side = 0; side < 2; ++side) {
            for (unsigned tile = 0; tile < tiles; ++tile)
                for (unsigned i = 0; i < 2; ++i)
                    pair[side][i] = f128_add(pair[side][i], scratch.coefficients[first + side * tiles + tile][i]);
            for (unsigned i = 0; i < 2; ++i)
                pair[side][2 + i] = f128_add(scratch.common[0][i], scratch.common[1][i]);
        }
        comparison_position_sum_kind<IsSigned>(a, m, lane, scratch.bit_weights,
            scratch.position_weights, pair, scratch.zero_pair, sums);
    }
}

template <bool IsSigned>
__device__ __noinline__ void cmp_tail_noinline(const Args& a, const Member& m, U pairs,
                                               F128 prefix, const F128* prepared, F128* sums) {
    comparison_tail_kind<IsSigned>(a, m, pairs, prefix, prepared, sums);
}

__device__ __noinline__ Endpoint cmp_dummy_noinline(const Args& a, const Member& m,
                                                    const F128* prepared) {
    return comparison_expand_from(comparison_pack_from(a, m, m.live, prepared), prepared);
}

__device__ __noinline__ Endpoint dec_dummy_noinline(const Args& a, const Member& m,
                                                    U index, U depth) {
    return decoder_dummy(a, m, index, depth);
}

__device__ __forceinline__ Endpoint load_dec_dev(const Args& a, const Member& m, U index, U depth) {
    if (index >= active(m, depth)) return dec_dummy_noinline(a, m, index, depth);
    const auto* in = row_address(a, m, index, depth);
    Endpoint out{};
    for (U col = 0; col < 4; ++col) out.values[col] = in[col];
    return out;
}

__device__ __forceinline__ Endpoint restricted_dec_dev(const Args& a, const Member& m,
                                                       U index, U depth) {
    const Endpoint low = load_dec_dev(a, m, 2 * index, depth - 1);
    const Endpoint high = load_dec_dev(a, m, 2 * index + 1, depth - 1);
    Endpoint out{};
    const F128 challenge = bound_point(a)[a.round - 1];
    for (U i = 0; i < 4; ++i) out.values[i] = bind(low.values[i], high.values[i], challenge);
    return out;
}

__device__ __forceinline__ Endpoint load_cmp_dev(const Args& a, const Member& m, U index, U depth,
                                                 const F128* prepared) {
    if (index >= active(m, depth)) return cmp_dummy_noinline(a, m, prepared);
    const auto* in = row_address(a, m, index, depth);
    if (depth == 0) return comparison_expand_from(*reinterpret_cast<const Packed*>(in), prepared);
    Endpoint out{};
    for (U col = 0; col < 8; ++col) out.values[col] = in[col];
    return out;
}

__device__ __forceinline__ Endpoint restricted_cmp_dev(const Args& a, const Member& m,
                                                       U index, U depth, const F128* prepared) {
    const Endpoint low = load_cmp_dev(a, m, 2 * index, depth - 1, prepared);
    const Endpoint high = load_cmp_dev(a, m, 2 * index + 1, depth - 1, prepared);
    Endpoint out{};
    const F128 challenge = bound_point(a)[a.round - 1];
    for (U i = 0; i < 8; ++i) out.values[i] = bind(low.values[i], high.values[i], challenge);
    return out;
}

__device__ void comparison_prepare_tail_dev(const Args& a, const Member& m) {
    __shared__ F128 bit_w[64];
    __shared__ F128 pos_w[64];
    __shared__ F128 pos5_w[32];
    __shared__ F128 warp_sums[4][2];
    __shared__ F128 zero_pair[2];

    const unsigned tid = threadIdx.x;
    const F128* point = bound_point(a);
    F128* prepared = history(a, m);

    if (tid < 64) {
        bit_w[tid] = eq_at(point, 6, tid);
    } else if (tid < 128) {
        pos_w[tid - 64] = eq_at(point + 6, 6, tid - 64);
    } else if (tid < 144) {
        const unsigned idx = tid - 128;
        prepared[516 + idx] = eq_at(point + 6 + 3 * (idx / 8), 3, idx & 7);
    } else if (tid < 176) {
        pos5_w[tid - 144] = eq_at(point + 6, 5, tid - 144);
    }
    __syncthreads();

    const F128* cache = fields(a) + m.log_capacity;
    if (tid < 64) {
        const F128 bw = bit_w[tid];
        F128 pos_suffix{};
        for (unsigned pos = tid + 1; pos < 64; ++pos) pos_suffix = f128_add(pos_suffix, pos_w[pos]);
        const F128 terms[4] = {
            f128_mul(bw, pos_suffix),
            f128_mul(bw, pos_w[tid]),
            f128_mul(bw, cache[tid]),
            f128_mul(bw, cache[64 + tid]),
        };
        const unsigned warp = tid / 32;
        const unsigned lane = tid & 31;
#pragma unroll
        for (unsigned f = 0; f < 4; ++f) {
            const F128 wsum = bjc::warp_reduce_xor(terms[f]);
            if (lane == 0) warp_sums[f][warp] = wsum;
        }
    } else if (tid < 128) {
        const unsigned side = (tid - 64) / 32;
        const unsigned low = (tid - 64) & 31;
        const F128* vertices = cache + 128;
        const F128 prod = f128_mul(pos5_w[low], vertices[side * 32 + low]);
        const F128 wsum = bjc::warp_reduce_xor(prod);
        if (low == 0) zero_pair[side] = wsum;
    }
    __syncthreads();

    if (tid < 4) {
        prepared[512 + tid] = f128_add(warp_sums[tid][0], warp_sums[tid][1]);
    } else if (tid == 4) {
        prepared[532] = bind(zero_pair[0], zero_pair[1], point[11]);
    }
}

} // namespace

__global__ void __launch_bounds__(Threads, 2)
binary_jolt_bitz_sparse_clear(const __grid_constant__ Args a, Terminal terminal) {
    clear_history(a, terminal, threadIdx.x, blockDim.x);
}

template <bool IsComparison>
__global__ void __launch_bounds__(Threads, 2)
binary_jolt_bitz_sparse_initialize(const __grid_constant__ Args a,
        const __grid_constant__ FactorPlan plan, Terminal terminal) {
    const auto& m = a.member;
    const U item = U(blockIdx.x) * Threads + threadIdx.x;
    if (!ready(a, terminal, Init)) return;
    if constexpr (IsComparison) {
        if (a.source == Source::Placed) {
            const F128* draws = prologue(a) + 4;
            if (item == 0) *reinterpret_cast<F128*>(a.p[3]) = zero();
            comparison_factors(a, draws, item);
            if (item <= m.live) comparison_scatter(a, m, item, draws);
        } else if (item <= m.live) {
            comparison_scatter(a, m, item, fields(a));
        }
    } else {
        if (a.source == Source::Placed) decoder_factors(a, plan, prologue(a) + 4, item);
    }
    complete(a, terminal, Init);
}

template <bool IsComparison>
__global__ void __launch_bounds__(Threads, 2)
binary_jolt_bitz_sparse_prepare(const __grid_constant__ Args a, Terminal terminal) {
    if (!ready(a, terminal, Prepare)) return;
    const auto& m = a.member;
    const U item = U(blockIdx.x) * Threads + threadIdx.x;
    if constexpr (IsComparison) {
        if (a.round == m.bit_rounds + PositionRounds) {
            if (blockIdx.x < 2) comparison_prepare_nibble(a, m, item);
            else if (blockIdx.x == 2) comparison_prepare_tail_dev(a, m);
        }
    } else {
        if (a.round >= m.bit_rounds && a.round <= m.bit_rounds + PositionRounds)
            decoder_prepare(a, m, item);
    }
    complete(a, terminal, Prepare);
}

template <bool IsSigned>
__global__ void __launch_bounds__(Threads, 2)
binary_jolt_bitz_sparse_cmp_bit(const __grid_constant__ Args a, Terminal terminal) {
    if (!ready(a, terminal, Round)) return;
    const auto& m = a.member;
    __shared__ F128 eq_w[32];
    __shared__ F128 cache[128];
    const unsigned tid = threadIdx.x;
    const unsigned bound = unsigned(a.round);
    if (tid < (1u << bound)) eq_w[tid] = eq_at(bound_point(a), bound, tid);
    if (tid < 128) cache[tid] = fields(a)[m.log_capacity + tid];
    __syncthreads();

    F128 sums[4]{};
    const U item = U(blockIdx.x) * Threads + tid;
    constexpr unsigned parts = Threads / 64;
    const unsigned suffixes = 64u >> (bound + 1);
    const unsigned active_parts = suffixes < parts ? suffixes : parts;
    if (item < 64 * active_parts) {
        comparison_bit_prefix_cached<IsSigned>(
            a, m, cache, eq_w, unsigned(item % 64), sums, unsigned(item / 64), active_parts);
    }
    sparse_block_reduce<4>(a, sums);
    complete(a, terminal, Round);
}

template <bool IsSigned>
__global__ void __launch_bounds__(Threads, 2)
binary_jolt_bitz_sparse_cmp_pos(const __grid_constant__ Args a, Terminal terminal) {
    if (!ready(a, terminal, Round)) return;
    const auto& m = a.member;
    __shared__ ComparisonPositionScratch scratch;
    F128 sums[3]{};
    if (blockIdx.x == 0) comparison_position_round<IsSigned>(a, m, scratch, sums);
    sparse_block_reduce<3>(a, sums);
    complete(a, terminal, Round);
}

template <bool DepthZero, bool IsSigned>
__global__ void __launch_bounds__(Threads, 2)
binary_jolt_bitz_sparse_cmp_body(const __grid_constant__ Args a, Terminal terminal) {
    if (!ready(a, terminal, Round)) return;
    const auto& m = a.member;
    const unsigned tid = threadIdx.x;
    const U depth = DepthZero ? U(0) : a.round - record_start(m);
    const U rem = m.log_capacity - depth - 1;
    const F128* tau = fields(a);

    __shared__ F128 eq_lo4[16];
    __shared__ F128 eq_hi4[16];
    __shared__ F128 shared_prefix;
    __shared__ F128 shared_block_prefix;
    __shared__ F128 shared_coeffs[4];
    __shared__ F128 shared_pos_zero;
    // DepthZero stages the 533-entry prepared table (~8.3 KiB) in smem so 48 nibble gathers/row
    // stay on-chip; folded rounds read coefficients/position_zero once and rarely touch padding.
    __shared__ F128 prep[DepthZero ? ComparisonPreparation : 1];

    const F128* hist = history(a, m);
    if constexpr (DepthZero) {
        for (unsigned i = tid; i < ComparisonPreparation; i += Threads) prep[i] = hist[i];
    }
    if (tid < 16) {
        const U lo_bits = rem < 4 ? rem : U(4);
        if (lo_bits && tid < (1u << lo_bits)) eq_lo4[tid] = eq_at(tau + depth + 1, lo_bits, tid);
    } else if (tid < 32) {
        const unsigned j = tid - 16;
        const U hi_bits = rem > 4 ? (rem - 4 < 4 ? rem - 4 : U(4)) : U(0);
        if (hi_bits && j < (1u << hi_bits)) eq_hi4[j] = eq_at(tau + depth + 5, hi_bits, j);
    } else if (tid == 32) {
        const F128 prefix = DepthZero ? one() : comparison_record_prefix(a, m, depth);
        shared_prefix = prefix;
        shared_block_prefix =
            rem > 8 ? f128_mul(prefix, eq_at(tau + depth + 9, rem - 8, blockIdx.x)) : prefix;
    } else if (tid >= 33 && tid < 37) {
        shared_coeffs[tid - 33] = hist[512 + (tid - 33)];
    } else if (tid == 37) {
        shared_pos_zero = hist[532];
    }
    __syncthreads();

    F128 sums[6]{};
    const U item = U(blockIdx.x) * Threads + tid;
    const U live = DepthZero ? m.live : active(m, depth);
    const U pairs = (live + 1) / 2;
    if (item < pairs) {
        const F128* prepared = DepthZero ? prep : hist;
        const U first = 2 * item;
        const bool has_high = first + 1 < live;
        Endpoint low, high;
        if constexpr (DepthZero) {
            const Packed p_low = comparison_pack_from(a, m, first, prepared);
            *reinterpret_cast<Packed*>(row_address(a, m, first, 0)) = p_low;
            low = comparison_expand_from(p_low, prepared);
            if (has_high) {
                const Packed p_high = comparison_pack_from(a, m, first + 1, prepared);
                *reinterpret_cast<Packed*>(row_address(a, m, first + 1, 0)) = p_high;
                high = comparison_expand_from(p_high, prepared);
            } else {
                high = cmp_dummy_noinline(a, m, prepared);
            }
        } else {
            low = restricted_cmp_dev(a, m, first, depth, prepared);
            high = has_high ? restricted_cmp_dev(a, m, first + 1, depth, prepared)
                            : cmp_dummy_noinline(a, m, prepared);
            store_folded_n<8>(a, m, first, depth, low);
            if (has_high) store_folded_n<8>(a, m, first + 1, depth, high);
        }
        F128 pair_weight = shared_block_prefix;
        if (rem > 4)
            pair_weight = f128_mul(pair_weight, f128_mul(eq_lo4[tid & 15], eq_hi4[tid >> 4]));
        else if (rem > 0)
            pair_weight = f128_mul(pair_weight, eq_lo4[tid & 15]);
        F128 coefficients[4];
        for (unsigned i = 0; i < 4; ++i) coefficients[i] = shared_coeffs[i];
        comparison_body_weighted<IsSigned>(
            pair_weight, tau[depth], coefficients, shared_pos_zero, low, high, sums);
        if (item == 0) cmp_tail_noinline<IsSigned>(a, m, pairs, shared_prefix, prepared, sums);
    }
    sparse_block_reduce<6>(a, sums);
    complete(a, terminal, Round);
}

__global__ void __launch_bounds__(Threads, 2)
binary_jolt_bitz_sparse_dec_bit(const __grid_constant__ Args a, Terminal terminal) {
    if (!ready(a, terminal, Round)) return;
    const auto& m = a.member;
    const unsigned tid = threadIdx.x;
    const U block_base = U(blockIdx.x) * Threads;
    const U record = block_base + tid;
    const U bound = a.round;
    const U prefix = U(1) << bound;
    const U total_pairs = U(1) << (m.bit_rounds - bound);
    const uint64_t* plan = shape(a, m);
    const U width = plan[0];
    const U num_groups = plan[2];

    // Bank-conflict-free transposed tile: 8 pairs x 256 threads x 16 B = 32 KiB (+ ~3.7 KiB aux).
    __shared__ uint64_t tile_lo[DecoderBitTilePairs][Threads];
    __shared__ uint64_t tile_hi[DecoderBitTilePairs][Threads];
    __shared__ F128 eq_w[32];
    __shared__ F128 group_mass[GroupChunk];

    if (tid < prefix) eq_w[tid] = eq_at(bound_point(a), bound, tid);
    const bool single_chunk = num_groups <= GroupChunk;
    if (single_chunk) fill_decoder_group_masses<8>(a, m, block_base, 0, num_groups, group_mass);
    __syncthreads();

    Row row{};
    bool active_row = false;
    if (record < m.live) {
        row = raw(a, m, record);
        active_row = row.left != 0;
    }
    const U position = row.meta & 63;
    F128 sums[3]{};

    for (U pair_base = 0; pair_base < total_pairs; pair_base += DecoderBitTilePairs) {
        const U tile_len = total_pairs - pair_base < DecoderBitTilePairs
            ? total_pairs - pair_base
            : DecoderBitTilePairs;
        if (active_row) {
            for (U p = 0; p < tile_len; ++p) {
                tile_lo[p][tid] = 0;
                tile_hi[p][tid] = 0;
            }
        }
        if (single_chunk) {
            if (active_row) {
                decoder_sources_d0_cached<8>(a, m, record, tid, 0, num_groups, group_mass,
                    [&](F128 weight, const F128* source, U group) {
                        for (U p = 0; p < tile_len; ++p) {
                            bool any = false;
                            const F128 dot = decoder_bit_contract(
                                width, position, (pair_base + p) * prefix, prefix, bound, eq_w,
                                source, group, any);
                            if (any) {
                                const F128 prod = f128_mul(weight, dot);
                                tile_lo[p][tid] ^= prod.lo;
                                tile_hi[p][tid] ^= prod.hi;
                            }
                        }
                    });
            }
        } else {
            for (U g_base = 0; g_base < num_groups; g_base += GroupChunk) {
                const U g_count = num_groups - g_base < GroupChunk ? num_groups - g_base : GroupChunk;
                fill_decoder_group_masses<8>(a, m, block_base, g_base, g_count, group_mass);
                __syncthreads();
                if (active_row) {
                    decoder_sources_d0_cached<8>(a, m, record, tid, g_base, g_count, group_mass,
                        [&](F128 weight, const F128* source, U group) {
                            for (U p = 0; p < tile_len; ++p) {
                                bool any = false;
                                const F128 dot = decoder_bit_contract(
                                    width, position, (pair_base + p) * prefix, prefix, bound, eq_w,
                                    source, group, any);
                                if (any) {
                                    const F128 prod = f128_mul(weight, dot);
                                    tile_lo[p][tid] ^= prod.lo;
                                    tile_hi[p][tid] ^= prod.hi;
                                }
                            }
                        });
                }
                __syncthreads();
            }
        }
        if (active_row) {
            for (U s = 0; s < tile_len; s += 2) {
                const F128 c0{tile_lo[s][tid], tile_hi[s][tid]};
                const F128 c1{tile_lo[s + 1][tid], tile_hi[s + 1][tid]};
                decoder_bit_accumulate_pair(width, row.left, pair_base + s, prefix, eq_w, c0, c1, sums);
            }
        }
    }
    sparse_block_reduce<3>(a, sums);
    complete(a, terminal, Round);
}

__global__ void __launch_bounds__(Threads, 2)
binary_jolt_bitz_sparse_dec_pos(const __grid_constant__ Args a, Terminal terminal) {
    if (!ready(a, terminal, Round)) return;
    const auto& m = a.member;
    const unsigned tid = threadIdx.x;
    const U block_base = U(blockIdx.x) * Threads;
    const U record = block_base + tid;
    const uint64_t* plan = shape(a, m);
    const U width = plan[0];
    const U num_groups = plan[2];
    const U bound = a.round - m.bit_rounds;
    const U prefix = U(1) << bound;

    __shared__ F128 bit_eq[64];
    __shared__ F128 pos_eq[32];
    __shared__ F128 group_mass[GroupChunk];

    if (tid < width) bit_eq[tid] = eq_at(bound_point(a), m.bit_rounds, tid);
    if (tid >= 64 && tid < 64 + prefix)
        pos_eq[tid - 64] = eq_at(bound_point(a) + m.bit_rounds, bound, tid - 64);

    Row row{};
    bool active_row = false;
    if (record < m.live) {
        row = raw(a, m, record);
        active_row = row.left != 0;
    }
    const U position = row.meta & 63;
    const U suffix = position >> (bound + 1);
    const F128* projection = history(a, m) + 2 * suffix * DecoderSources;
    F128 coefficients[2]{};

    if (num_groups == 0) __syncthreads();
    for (U g_base = 0; g_base < num_groups; g_base += GroupChunk) {
        const U g_count = num_groups - g_base < GroupChunk ? num_groups - g_base : GroupChunk;
        fill_decoder_group_masses<8>(a, m, block_base, g_base, g_count, group_mass);
        __syncthreads();
        if (active_row) {
            decoder_sources_d0_cached<8>(a, m, record, tid, g_base, g_count, group_mass,
                [&](F128 weight, const F128* source, U group) {
                    decoder_project_dot<2>(weight, source, group, projection, coefficients);
                });
        }
        __syncthreads();
    }

    F128 sums[3]{};
    if (active_row) {
        const F128 weight =
            f128_mul(decoder_word_cached(width, row.left, bit_eq), pos_eq[position & (prefix - 1)]);
        const bool selected = ((position >> bound) & 1) != 0;
        decoder_pos_accumulate(weight, selected, coefficients, sums);
    }
    sparse_block_reduce<3>(a, sums);
    complete(a, terminal, Round);
}

template <bool DepthZero>
__global__ void __launch_bounds__(Threads, 2)
binary_jolt_bitz_sparse_dec_body(const __grid_constant__ Args a, Terminal terminal) {
    if (!ready(a, terminal, Round)) return;
    const auto& m = a.member;
    const unsigned tid = threadIdx.x;
    const U depth = DepthZero ? U(0) : a.round - record_start(m);
    const U live = DepthZero ? m.live : active(m, depth);
    const U pairs = (live + 1) / 2;
    const U item = U(blockIdx.x) * Threads + tid;
    const U first = 2 * item;
    const bool active_pair = item < pairs;
    const bool has_high = first + 1 < live;

    F128 sums[5]{};
    if constexpr (DepthZero) {
        const uint64_t* plan = shape(a, m);
        const U width = plan[0];
        const U num_groups = plan[2];
        const U block_base = U(blockIdx.x) * (2 * Threads);
        const F128* hist = history(a, m);

        __shared__ F128 proj[DecoderSources];
        __shared__ F128 bit_eq[64];
        __shared__ F128 pos_lo[8];
        __shared__ F128 pos_hi[8];
        __shared__ F128 group_mass[GroupChunk];

        if (tid < DecoderSources) proj[tid] = hist[tid];
        if (tid >= 128 && tid < 128 + width)
            bit_eq[tid - 128] = eq_at(bound_point(a), m.bit_rounds, tid - 128);
        if (tid >= 192 && tid < 200)
            pos_lo[tid - 192] = eq_at(bound_point(a) + m.bit_rounds, 3, tid - 192);
        if (tid >= 200 && tid < 208)
            pos_hi[tid - 200] = eq_at(bound_point(a) + m.bit_rounds + 3, 3, tid - 200);

        F128 proj_low[1]{}, proj_high[1]{};
        if (num_groups == 0) __syncthreads();
        for (U g_base = 0; g_base < num_groups; g_base += GroupChunk) {
            const U g_count = num_groups - g_base < GroupChunk ? num_groups - g_base : GroupChunk;
            fill_decoder_group_masses<9>(a, m, block_base, g_base, g_count, group_mass);
            __syncthreads();
            if (active_pair) {
                decoder_sources_d0_cached<9>(a, m, first, 2 * tid, g_base, g_count, group_mass,
                    [&](F128 weight, const F128* source, U group) {
                        decoder_project_dot<1>(weight, source, group, proj, proj_low);
                    });
                decoder_sources_d0_cached<9>(a, m, first + 1, 2 * tid + 1, g_base, g_count, group_mass,
                    [&](F128 weight, const F128* source, U group) {
                        decoder_project_dot<1>(weight, source, group, proj, proj_high);
                    });
            }
            __syncthreads();
        }
        if (active_pair) {
            const Row row_low = raw(a, m, first);
            const U pos_l = row_low.meta & 63;
            const Packed p_low{{proj_low[0], decoder_word_cached(width, row_low.left, bit_eq),
                                pos_lo[pos_l & 7], pos_hi[pos_l >> 3]}};
            *reinterpret_cast<Packed*>(row_address(a, m, first, 0)) = p_low;
            Endpoint low{}, high{};
            for (unsigned i = 0; i < 4; ++i) low.values[i] = p_low.values[i];
            if (has_high) {
                const Row row_high = raw(a, m, first + 1);
                const U pos_h = row_high.meta & 63;
                const Packed p_high{{proj_high[0], decoder_word_cached(width, row_high.left, bit_eq),
                                     pos_lo[pos_h & 7], pos_hi[pos_h >> 3]}};
                *reinterpret_cast<Packed*>(row_address(a, m, first + 1, 0)) = p_high;
                for (unsigned i = 0; i < 4; ++i) high.values[i] = p_high.values[i];
            } else {
                high.values[0] = proj_high[0];
                high.values[2] = pos_lo[0];
                high.values[3] = pos_hi[0];
            }
            decoder_body_nodes(low, high, sums);
        }
    } else if (active_pair) {
        const Endpoint low = restricted_dec_dev(a, m, first, depth);
        const Endpoint high = has_high ? restricted_dec_dev(a, m, first + 1, depth)
                                       : dec_dummy_noinline(a, m, first + 1, depth);
        store_folded_n<4>(a, m, first, depth, low);
        if (has_high) store_folded_n<4>(a, m, first + 1, depth, high);
        decoder_body_nodes(low, high, sums);
    }
    sparse_block_reduce<5>(a, sums);
    complete(a, terminal, Round);
}

__global__ void __launch_bounds__(Threads, 2)
binary_jolt_bitz_sparse_reduce(const __grid_constant__ Args a, Terminal terminal) {
    if (!ready(a, terminal, Reduction)) return;
    F128 sums[Nodes]{};
    const auto* scratch = reinterpret_cast<const F128*>(a.p[6]);
    for (U tile = threadIdx.x; tile < a.tiles; tile += Threads) {
        for (U node = 0; node < Nodes; ++node) {
            sums[node] = f128_add(sums[node], scratch[Nodes * tile + node]);
        }
    }
    bjc::block_reduce(sums, reinterpret_cast<F128*>(a.p[7]));
    complete(a, terminal, Reduction);
}

__global__ void __launch_bounds__(1, 1)
binary_jolt_bitz_sparse_finish(const __grid_constant__ Args a, Terminal terminal) {
    finish_checked(a, terminal);
}

static int launch_sparse(void* stream, const Args& a, Terminal terminal = {}, const FactorPlan* plan = nullptr) {
    const auto queue = static_cast<cudaStream_t>(stream);
    const auto& m = a.member;
    const bool is_cmp = comparison(m);
    const bool is_signed = m.kind == 1;
    const unsigned grid = unsigned(a.tiles);
    switch (a.op) {
        case Clear:
            if (a.source != Source::Placed || a.round) return int(cudaErrorInvalidValue);
            binary_jolt_bitz_sparse_clear<<<1, Threads, 0, queue>>>(a, terminal);
            break;
        case Init: {
            if (a.source != Source::Placed) {
                const auto clear = cudaMemsetAsync(reinterpret_cast<void*>(a.p[4]), 0,
                                                  a.history_fields * sizeof(F128), queue);
                if (clear != cudaSuccess) return int(clear);
            }
            const FactorPlan effective = plan ? *plan : FactorPlan{};
            if (is_cmp)
                binary_jolt_bitz_sparse_initialize<true><<<grid, Threads, 0, queue>>>(a, effective, terminal);
            else
                binary_jolt_bitz_sparse_initialize<false><<<grid, Threads, 0, queue>>>(a, effective, terminal);
            break;
        }
        case Prepare:
            if (is_cmp)
                binary_jolt_bitz_sparse_prepare<true><<<grid, Threads, 0, queue>>>(a, terminal);
            else
                binary_jolt_bitz_sparse_prepare<false><<<grid, Threads, 0, queue>>>(a, terminal);
            break;
        case Round: {
            const U start = record_start(m);
            if (is_cmp) {
                if (a.round < PositionRounds) {
                    if (is_signed)
                        binary_jolt_bitz_sparse_cmp_bit<true><<<grid, Threads, 0, queue>>>(a, terminal);
                    else
                        binary_jolt_bitz_sparse_cmp_bit<false><<<grid, Threads, 0, queue>>>(a, terminal);
                } else if (a.round < start) {
                    if (is_signed)
                        binary_jolt_bitz_sparse_cmp_pos<true><<<grid, Threads, 0, queue>>>(a, terminal);
                    else
                        binary_jolt_bitz_sparse_cmp_pos<false><<<grid, Threads, 0, queue>>>(a, terminal);
                } else if (a.round == start) {
                    if (is_signed)
                        binary_jolt_bitz_sparse_cmp_body<true, true><<<grid, Threads, 0, queue>>>(a, terminal);
                    else
                        binary_jolt_bitz_sparse_cmp_body<true, false><<<grid, Threads, 0, queue>>>(a, terminal);
                } else {
                    if (is_signed)
                        binary_jolt_bitz_sparse_cmp_body<false, true><<<grid, Threads, 0, queue>>>(a, terminal);
                    else
                        binary_jolt_bitz_sparse_cmp_body<false, false><<<grid, Threads, 0, queue>>>(a, terminal);
                }
            } else {
                if (a.round < m.bit_rounds)
                    binary_jolt_bitz_sparse_dec_bit<<<grid, Threads, 0, queue>>>(a, terminal);
                else if (a.round < start)
                    binary_jolt_bitz_sparse_dec_pos<<<grid, Threads, 0, queue>>>(a, terminal);
                else if (a.round == start)
                    binary_jolt_bitz_sparse_dec_body<true><<<grid, Threads, 0, queue>>>(a, terminal);
                else
                    binary_jolt_bitz_sparse_dec_body<false><<<grid, Threads, 0, queue>>>(a, terminal);
            }
            if (a.tiles == 1) break;
            const auto result = cudaGetLastError();
            if (result != cudaSuccess) return int(result);
            binary_jolt_bitz_sparse_reduce<<<1, Threads, 0, queue>>>(a, terminal);
            break;
        }
        case Finish:
            binary_jolt_bitz_sparse_finish<<<1, 1, 0, queue>>>(a, terminal);
            break;
    }
    return int(cudaGetLastError());
}

extern "C" int binary_jolt_launch_bitz_sparse(void* stream, const Packet* args) {
    return launch_sparse(stream, Args{*args, Source::Separate, {}, 0, 0});
}

extern "C" int binary_jolt_launch_bitz_sparse_placed(void* stream, const Packet* args,
        const bjc_records::PlacedM* placed, U first, U pointers, const Terminal* terminal, const FactorPlan* plan) {
    if (!plan || !args || !placed || !placed->fault || !args->p[0] || !args->p[7] ||
        !terminal || !terminal->destination || terminal->destination % alignof(Stamp) ||
        !terminal->generation || !terminal->ticket || terminal->completed == UINT64_MAX)
        return int(cudaErrorInvalidValue);
    const auto& m = args->member;
    const auto end = record_start(m) + m.log_capacity;
    if (!args->p[4] || args->history_fields != (comparison(m) ? ComparisonHistory : 128 * 64) + 4 ||
        !placed->span(first,pointers,m.live) || m.kind > 2 || m.bit_rounds > MaxRounds ||
        m.log_capacity > MaxRounds || args->op > Clear ||
        end > MaxRounds || args->round > end || !args->tiles ||
        (args->op == Round && args->round == end) ||
        (args->op == Finish && args->round != end))
        return int(cudaErrorInvalidValue);
    if (!args->point[0].lo || args->point[0].lo % alignof(F128) ||
        plan->ordinal != args->point[1].lo || plan->count > 128 ||
        plan->row_log > 48 || plan->column_log > 48 - plan->row_log ||
        (args->point[0].hi != (comparison(m) ? m.log_capacity + 12 :
            9 + (U(1) << plan->row_log) + plan->column_log) &&
         (comparison(m) || args->point[0].hi != 9)))
        return int(cudaErrorInvalidValue);
    return launch_sparse(stream, Args{*args, Source::Placed, *placed, first, pointers}, *terminal, plan);
}

__global__ void __launch_bounds__(64, 1)
binary_jolt_sparse_draw(const __grid_constant__ Args a, Terminal terminal,
                        const F128* challenge) {
    const U lane = threadIdx.x;
    auto* point = reinterpret_cast<F128*>(a.p[0]);
    if (!lane) {
        if (a.round) point[a.round - 1] = *challenge;
        point[record_start(a.member) + a.member.log_capacity] = {terminal.ticket, a.round};
    }
    if (!a.round) {
        auto* input = reinterpret_cast<F128*>(a.point[0].lo);
        if (!lane) {
            input[0] = {terminal.ticket, terminal.source};
            input[1] = {terminal.generation, a.placed.fault};
            input[2] = {a.point[1].lo, a.placed.slab};
            input[3] = {a.placed.rows, a.point[2].hi};
        }
        if (lane < a.point[2].hi) input[4 + lane] = reinterpret_cast<const F128*>(a.point[2].lo)[lane];
    }
}

extern "C" int binary_jolt_launch_bitz_sparse_step(void* stream, const Packet* packet,
        const bjc_records::PlacedM* placed, const Terminal* terminal, const F128* challenge) {
    const auto& m = packet->member;
    if (!challenge || packet->round > record_start(m) + m.log_capacity ||
        packet->point[2].hi != (comparison(m) ? m.log_capacity + 8 : 2) ||
        packet->point[0].hi != (comparison(m) ? m.log_capacity + 12 : 9))
        return int(cudaErrorInvalidValue);
    binary_jolt_sparse_draw<<<1, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        Args{*packet, Source::Placed, *placed, 0, 0}, *terminal, challenge);
    return int(cudaGetLastError());
}

struct Interpolation { F128 entry[Nodes][Nodes]; };

__global__ void __launch_bounds__(32, 1)
binary_jolt_sparse_interpolate(const F128* src, F128* dst, const F128* coefficient,
                               const __grid_constant__ Interpolation matrix, U width) {
    const U i = threadIdx.x;
    if (i >= width) return;
    const U row = !i ? 0 : (i + 1 == width ? 1 : i + 1);
    F128 sum{};
    for (U j = 0; j < width; ++j) sum = f128_add(sum, f128_mul(matrix.entry[row][j], src[j]));
    dst[i] = f128_mul(*coefficient, sum);
}

extern "C" int binary_jolt_launch_bitz_sparse_reply(void* stream, const F128* src, F128* dst,
        const F128* coefficient, const Interpolation* matrix, U width) {
    if (width < 2 || width > Nodes) return int(cudaErrorInvalidValue);
    binary_jolt_sparse_interpolate<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        src, dst, coefficient, *matrix, width);
    return int(cudaGetLastError());
}

extern "C" int binary_jolt_preload_bitz_sparse() {
    return int(binary_jolt_preload(
        binary_jolt_bitz_sparse_clear,
        binary_jolt_bitz_sparse_initialize<true>, binary_jolt_bitz_sparse_initialize<false>,
        binary_jolt_bitz_sparse_prepare<true>, binary_jolt_bitz_sparse_prepare<false>,
        binary_jolt_bitz_sparse_cmp_bit<false>, binary_jolt_bitz_sparse_cmp_bit<true>,
        binary_jolt_bitz_sparse_cmp_pos<false>, binary_jolt_bitz_sparse_cmp_pos<true>,
        binary_jolt_bitz_sparse_cmp_body<true, false>, binary_jolt_bitz_sparse_cmp_body<true, true>,
        binary_jolt_bitz_sparse_cmp_body<false, false>, binary_jolt_bitz_sparse_cmp_body<false, true>,
        binary_jolt_bitz_sparse_dec_bit, binary_jolt_bitz_sparse_dec_pos,
        binary_jolt_bitz_sparse_dec_body<true>, binary_jolt_bitz_sparse_dec_body<false>,
        binary_jolt_bitz_sparse_reduce, binary_jolt_bitz_sparse_finish,
        binary_jolt_sparse_draw, binary_jolt_sparse_interpolate));
}
