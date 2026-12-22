#pragma once

#include "bitz/records_projection/intervals.cuh"
#include "bitz/records_projection/resident.cuh"
#ifndef BJC_TREE_HOST
#include <cooperative_groups.h>
#endif

namespace bjc_tree {

#ifdef BJC_TREE_HOST
#define BJC_BATCH inline
inline unsigned batch_lane() { return 0; }
inline unsigned batch_width() { return 1; }
inline void batch_sync() {}
#else
#define BJC_BATCH __device__ inline
BJC_BATCH unsigned batch_lane() { return threadIdx.x; }
BJC_BATCH unsigned batch_width() { return blockDim.x; }
BJC_BATCH void batch_sync() { __syncthreads(); }
#endif

struct BatchForestRound {
  F128 weight;
  uint32_t phase, previous, arity, capture_children;
};

struct BatchForestState {
  F128 claim, polynomial[5], high_row_mask, children[4];
};

struct FoldedBatchRound {
  uint64_t metadata, states, replies, slots, global, forest_matrices, matrix, challenge;
  uint64_t equality, output;
  uint32_t forests, active_slots, phase, endpoint_one;
};

static_assert(sizeof(BatchForestRound) == 32, "folded forest round ABI");
static_assert(sizeof(BatchForestState) == 176, "folded forest state ABI");
static_assert(sizeof(FoldedBatchRound) == 96, "folded tree batch ABI");

enum : uint32_t { BatchForestNative, BatchForestClaim, BatchForestChildren };
enum : uint32_t { BatchPreviousNone, BatchPreviousNative, BatchPreviousPadding };
enum : uint32_t { BatchRoundForest, BatchRoundSlot, BatchRoundFinish };

constexpr F128 BatchOne{1, 0};

BJC_BATCH F128 batch_scale(F128 value, F128 x) { return f128_mul(value,x); }

BJC_BATCH F128 batch_scale(F128 value, unsigned node) {
  const bjc_recipe::BinaryOps ops;
  if (node < 2) return node ? value : F128{};
  const auto twice = ops.mul_x(value);
  if (node == 4) return ops.mul_x(twice);
  return node == 3 ? f128_add(twice,value) : twice;
}

template<class X = F128>
BJC_BATCH F128 batch_polynomial(const F128* coefficients, X x) {
  F128 value = coefficients[4];
  for (unsigned k = 4; k != 0; --k) value = f128_add(batch_scale(value, x), coefficients[k - 1]);
  return value;
}

BJC_BATCH F128 batch_interpolate(const F128* matrix, F128 claim, const F128* raw,
                                 unsigned arity, unsigned row) {
  if (row > arity) return {};
  const auto* coefficients = matrix + 5 * row;
  bjc::F128Accumulator acc;
  acc.add(coefficients[0], claim);
  for (unsigned k = 0; k < arity; ++k) acc.add(coefficients[k + 1], raw[k]);
  return acc.reduce();
}

BJC_BATCH F128 batch_padded_child(F128 child, F128 mask) {
  return f128_add(BatchOne, f128_mul(mask, f128_add(child, BatchOne)));
}

BJC_BATCH void batch_bind_forest(BatchForestState& state,
                                 const BatchForestRound& meta,
                                 const F128* reply, F128 challenge) {
  if (meta.previous == BatchPreviousNative)
    state.claim = batch_polynomial(state.polynomial, challenge);
  if (meta.previous == BatchPreviousPadding)
    state.high_row_mask = f128_mul(state.high_row_mask, f128_add(BatchOne, challenge));
  if (meta.capture_children) {
    for (unsigned k = 0; k < 4; ++k) state.children[k] = k < meta.arity ? reply[k] : BatchOne;
  }
}

BJC_BATCH F128 batch_node_value(const BatchForestState& state, unsigned phase, unsigned node) {
  if (phase == BatchForestNative) return batch_polynomial(state.polynomial,node);
  if (phase == BatchForestChildren) {
    const auto mask = f128_add(state.high_row_mask,batch_scale(state.high_row_mask,node));
    const auto* c = state.children;
    const auto lo = f128_mul(batch_padded_child(c[0],mask),batch_padded_child(c[1],mask));
    const auto hi = f128_mul(batch_padded_child(c[2],mask),batch_padded_child(c[3],mask));
    return f128_mul(lo,hi);
  }
  return state.claim;
}

BJC_BATCH void batch_forest_round(const FoldedBatchRound& a, F128 challenge, F128 (&reduced)[4]) {
  const auto* meta = reinterpret_cast<const BatchForestRound*>(a.metadata);
  auto* states = reinterpret_cast<BatchForestState*>(a.states);
  const auto* replies = fields(a.replies);
  const auto* matrices = fields(a.forest_matrices);
  for (unsigned f = batch_lane(); f < a.forests; f += batch_width())
    batch_bind_forest(states[f],meta[f],replies+4*f,challenge);
  batch_sync();

  // One warp per coefficient, then one per node. The host visits each serially.
#ifdef BJC_TREE_HOST
  constexpr unsigned width = 1;
#else
  constexpr unsigned width = 32;
#endif
  const unsigned lane = batch_lane()%width, warp = batch_lane()/width;
  const unsigned warps = batch_width()/width;
  for (unsigned row = warp; row < 5; row += warps) {
    for (unsigned f = lane; f < a.forests; f += width) {
      if (meta[f].phase == BatchForestNative)
        states[f].polynomial[row] = batch_interpolate(matrices+25*f,states[f].claim,
                                                       replies+4*f,meta[f].arity,row);
    }
  }
  batch_sync();
  for (unsigned k = warp; k < 4; k += warps) {
    const unsigned node = k ? k+1 : a.endpoint_one;
    bjc::F128Accumulator acc;
    for (unsigned f = lane; f < a.forests; f += width) {
      const auto value = batch_node_value(states[f],meta[f].phase,node);
      acc.add(meta[f].weight,f128_add(value,BatchOne));
    }
    auto sum = acc.reduce();
#ifndef BJC_TREE_HOST
    sum = bjc::warp_reduce_xor(sum);
#endif
    if (!lane) reduced[k] = sum;
  }
  batch_sync();
}

BJC_BATCH unsigned batch_prepare_slots(const FoldedBatchRound& a, F128 challenge) {
  auto* slots = reinterpret_cast<F128*>(a.slots);
  if (a.active_slots == 0) {
    const auto* meta = reinterpret_cast<const BatchForestRound*>(a.metadata);
    auto* states = reinterpret_cast<BatchForestState*>(a.states);
    const auto* replies = fields(a.replies);
    for (unsigned i = batch_lane(); i < a.forests; i += batch_width()) {
      auto& state = states[i];
      batch_bind_forest(state, meta[i], replies + 4 * i, challenge);
      for (unsigned k = 0; k < 4; ++k)
        slots[4 * i + k] = batch_padded_child(state.children[k], state.high_row_mask);
    }
    batch_sync();
    return a.forests;
  }

  const unsigned pairs = (a.active_slots + 1) / 2;
  // A block loads a complete tile before compacting it in place. The prior
  // tile's outputs end before this tile's inputs begin.
  for (unsigned tile = 0; tile < pairs; tile += batch_width()) {
    const unsigned i = tile + batch_lane();
    F128 values[4];
    if (i < pairs) {
      for (unsigned k = 0; k < 4; ++k) {
        const auto high = 2 * i + 1 < a.active_slots ? slots[4 * (2 * i + 1) + k] : BatchOne;
        values[k] = fold(slots[8 * i + k], high, challenge);
      }
    }
    batch_sync();
    if (i < pairs)
      for (unsigned k = 0; k < 4; ++k) slots[4 * i + k] = values[k];
    batch_sync();
  }
  return pairs;
}

BJC_BATCH void batch_slot_round(const FoldedBatchRound& a, unsigned slots, F128 (&sums)[4]) {
  const auto* values = fields(a.slots);
  const auto* equality = fields(a.equality);
  bjc::F128Accumulator acc[4];
  for (unsigned i = batch_lane(); i < (slots + 1) / 2; i += batch_width()) {
    F128 high[4], raw[4];
    for (unsigned k = 0; k < 4; ++k)
      high[k] = 2 * i + 1 < slots ? values[4 * (2 * i + 1) + k] : BatchOne;
    evals<4>(a.endpoint_one != 0, values + 8 * i, high, raw);
    for (unsigned k = 0; k < 4; ++k) acc[k].add(equality[i], f128_add(raw[k], BatchOne));
  }
  for (unsigned k = 0; k < 4; ++k) sums[k] = acc[k].reduce();
}

// Publication uses a complete reduction block. Finish never interpolates.
BJC_BATCH unsigned batch_reduce(const FoldedBatchRound& a, F128 (&reduced)[4]) {
  const auto challenge = a.challenge ? *fields(a.challenge) : F128{};
  if (a.phase == BatchRoundForest) {
    batch_forest_round(a, challenge, reduced);
    return 0;
  }
  const auto slots = batch_prepare_slots(a, challenge);
  if (a.phase == BatchRoundFinish) return slots;
  F128 sums[4]{};
  batch_slot_round(a, slots, sums);
#ifdef BJC_TREE_HOST
  for (unsigned k = 0; k < 4; ++k) reduced[k] = sums[k];
#else
  bjc::block_reduce(sums, reduced);
#endif
  return 0;
}

struct RawQuartic {
  const F128* coefficients;
  F128 local_claim, prefix;
};

// Lane zero retains c0..c4 in the existing six-field global until the next bind.
BJC_BATCH RawQuartic batch_publish(const FoldedBatchRound& a, F128 (&reduced)[4],
                                   F128 prefix) {
  auto* global = reinterpret_cast<F128*>(a.global);
  auto* polynomial = global + 1;
  if (a.challenge) *global = batch_polynomial(polynomial, *fields(a.challenge));
  for (auto& value : reduced) value = f128_add(value, BatchOne);
  for (unsigned row = 0; row < 5; ++row)
    polynomial[row] = batch_interpolate(fields(a.matrix),*global,reduced,4,row);
  return {polynomial, *global, prefix};
}

// Shared-ticks handoff (T2 <-> X2/I4): populates `global[0] = claim` and
// `global[1..6] = raw quartic c0..c4` read by `bjc_ticks::TickContext::bitz_global`,
// emitting no standalone compressed wire.
BJC_BATCH RawQuartic batch_publish_for_ticks(const FoldedBatchRound& a, F128 (&reduced)[4],
                                             F128 prefix) {
  return batch_publish(a, reduced, prefix);
}

enum class BatchStatus { Ok, Geometry = 0x20001, Stale, Order, Root, Leaf, Receipt };
enum class BatchStage { Fresh, Ready, Rounds, Reduced, Bound, Children, Leaves, Complete };
enum class BatchSite { Partials, Columns, Roots, Slots, Children, Joint, Selector,
                       Leaves, Combination, Split, Normalize };

struct BatchCursor;

struct BatchStep {
  const BatchCursor* owner;
  uint64_t generation;
  unsigned layer, index;
};

// The writer identifies a proof and cut. Its BitZ receipts form a consecutive
// subsequence even across peer ticks and empty draws.
struct BatchReceipt {
  BatchStep step;
  const void *writer, *data;
  uint64_t sequence;
  BatchSite site;
  unsigned count;
  bool complete;
};

struct BatchShape {
  unsigned columns, rows, leaf, parity, table;
  struct { unsigned bits, arity, packed; } children[6];
};

// Staged once from the checked Rust BatchPlan.
struct BatchPlan {
  unsigned forests, columns, slot_log, layers, equations, axes[6];
  BatchShape shapes[16];
  unsigned claims[23][2], table_log;
};
static_assert(sizeof(BatchPlan) == 1704);

using BatchTerm = bjc_bitz::TensorTerm;

struct BatchCursor : BatchPlan {
  uint64_t generation;
  BatchForestState* states;
  F128 *global, *slots, *point, *bound;
  const F128* selector;
  unsigned layer, next;
  BatchStage stage;
  F128 prefix;
  unsigned point_capacity, bound_capacity;
  const void *writer, *partials;
  void* arithmetic;
  const bjc_bitz::Arithmetic* front;
  unsigned partial_count, arithmetic_count, arithmetic_capacity;
  uint64_t sequence;
  unsigned captured;
  BatchStep produced, reduced;
  BatchStatus producer_status;
  const F128 *produced_values, *bound_source;
  unsigned produced_mask;
  FoldedBatchRound round;
  F128 sums[4];
  bjc_bitz::Identity replay;
  const F128* native_roots;
  const bjc::PrimeWord* sources[8];
  const bjc_bitz::Piece* pieces;
  const bjc_bitz::Endpoint* endpoints;
  F128 roots[8], leaves[16], leaf_point[37], identities[46];
  BatchTerm terms[16];
  const F128 *draws, *row_storage;
  F128 coefficients[23], aggregate, constant;
};

struct BatchReplies {
  BatchStep step;
  const F128* values;
  unsigned written;
};

struct BatchExit {
  BatchStep step;
};

struct BatchChildren {
  BatchExit exit;
  const BatchForestState* native;
  const F128* combined;
};

BJC_BATCH bool batch_sealed(const bjc_bitz::Arithmetic& front, unsigned i, uint64_t generation) {
  const auto& table = front.aux[i];
  const auto& seal = front.sealed[i];
  return table.data && table.count && table.data == seal.data && table.count == seal.count &&
      table.generation == generation && seal.generation == generation;
}

BJC_BATCH bool batch_matches(const BatchCursor& b, const bjc_bitz::Arithmetic& front);

BJC_BATCH bool batch_live(const BatchCursor& b) {
  if (!b.front) return false;
  using bjc_bitz::Step;
  const auto expected = b.stage == BatchStage::Complete ? Step::Complete :
      b.stage == BatchStage::Leaves && b.pieces ? Step::Splits : Step::Forest;
  if (b.replay.generation != b.generation || !b.replay.same(b.front->input.expected) ||
      b.front->check(expected) != bjc_bitz::Status::Ok || !batch_matches(b,*b.front)) return false;
  for (unsigned i = 0; i < b.front->input.shape.levels; ++i) {
    if (b.front->aux[i].data != b.sources[i]) return false;
  }
  return true;
}

BJC_BATCH bool batch_same_step(const BatchCursor& b, BatchStep step) {
  return step.owner == &b && step.generation == b.generation &&
         step.layer == b.layer && step.index == b.next;
}

BJC_BATCH bool batch_current(const BatchCursor& b, BatchStep step) {
  return batch_same_step(b,step) && batch_live(b);
}

BJC_BATCH bool batch_receipt_matches(const BatchCursor& b, const BatchReceipt& r, unsigned offset,
                                     BatchSite site, const void* data, unsigned count) {
  return batch_same_step(b,r.step) && r.writer == b.writer && r.complete &&
         r.sequence == b.sequence + offset && r.site == site && r.data == data && r.count == count;
}

BJC_BATCH bool batch_receipt(const BatchCursor& b, const BatchReceipt& r, unsigned offset,
                             BatchSite site, const void* data, unsigned count) {
  return batch_receipt_matches(b,r,offset,site,data,count) && batch_live(b);
}

BJC_BATCH bool batch_equal(F128 a, F128 b) {
  return a.lo == b.lo && a.hi == b.hi;
}

BJC_BATCH F128 batch_weight(const F128* point, unsigned size, uint64_t index) {
  F128 value = BatchOne;
  for (unsigned j = 0; j < size; ++j)
    value = f128_mul(value, (index >> j) & 1 ? point[j] : f128_add(point[j], BatchOne));
  return value;
}

// The wire carries one asserted root per pair, without the terminal root.
BJC_BATCH BatchStatus batch_pack_roots(BatchCursor& b, const F128* roots) {
  if (b.stage != BatchStage::Fresh || b.native_roots) return BatchStatus::Order;
  if (!roots || !(b.forests & 1) || b.forests > 16) return BatchStatus::Geometry;
  for (unsigned i = 0; i < b.forests / 2; ++i) {
    if (!batch_equal(roots[2*i], roots[2*i+1])) return BatchStatus::Root;
    b.roots[i] = roots[2*i];
  }
  b.native_roots = roots;
  return BatchStatus::Ok;
}

BJC_BATCH bool batch_matches(const BatchCursor& b, const bjc_bitz::Arithmetic& front) {
  const auto& shape = front.input.shape;
  if (!shape.levels || shape.levels > 8 || shape.bits > 48 || b.forests != 2 * shape.levels - 1 ||
      b.generation != front.input.expected.generation || b.partials != front.terminal ||
      !front.terminal || b.partial_count != front.terminal_count) return false;
  if (!b.equations || b.equations > 23 || !b.layers || b.layers > 6 || b.columns > 35 ||
      b.slot_log > 4 || b.shapes[0].rows + b.shapes[0].columns != shape.bits ||
      b.forests > (1u << b.slot_log) || (b.slot_log && b.forests <= (1u << (b.slot_log-1))) ||
      (b.stage >= BatchStage::Rounds && b.stage <= BatchStage::Children && b.layer >= b.layers))
    return false;
  for (unsigned f = 0; f < b.forests; ++f) {
    const auto& tree = b.shapes[f];
    if (tree.columns > b.columns || !tree.rows || tree.rows > 2*b.layers ||
        tree.leaf >= b.equations || tree.parity >= b.equations || tree.table >= shape.levels)
      return false;
    const unsigned i = f/2;
    if (f & 1) {
      if (tree.rows != 7 || tree.columns != b.shapes[f-1].columns) return false;
    } else if (tree.rows != shape.row_log[i] || !batch_sealed(front,i,b.generation) ||
               front.aux[i].count != (uint64_t(1) << tree.columns)) return false;
  }
  const auto& last = front.aux[shape.levels-1];
  return last.data == front.terminal && last.count == b.partial_count && last.count <= (1u << 13);
}

BJC_BATCH F128 batch_base(bjc::PrimeWord exponent) {
  F128 base{2,0}, value = BatchOne;
  while (!bjc::prime_zero(exponent)) {
    if (exponent.lo & 1) value = f128_mul(value,base);
    base = f128_mul(base,base);
    exponent = bjc_bitz::shr(exponent);
  }
  return value;
}

// The terminal discloses at most 2^13 partials. Each exponent is the unreduced
// unsigned column sum. The binary field generator is x, encoded by 2.
BJC_BATCH BatchStatus batch_resident_head(BatchCursor& b, const bjc_bitz::Arithmetic& front,
                                          const F128* roots, const BatchReceipt (&head)[4]) {
  if (b.stage != BatchStage::Fresh || b.layer || b.next) return BatchStatus::Order;
  if (b.front != &front) return BatchStatus::Stale;
  if (!batch_matches(b,front) || !b.point || !b.states || !b.global || !b.slots || !roots ||
      b.columns + b.slot_log + 2*b.layers > 37 ||
      b.point_capacity < b.columns + b.slot_log + 2*b.layers ||
      b.bound_capacity < b.columns + b.slot_log + 2*(b.layers-1) ||
      (b.bound_capacity && !b.bound) || !b.writer ||
      b.sequence > ~uint64_t(0) - (8 + 3*b.layers)) return BatchStatus::Geometry;
  if (!batch_live(b)) return BatchStatus::Stale;
  F128 target{};
  for (unsigned i = 0; i < b.partial_count; ++i) {
    const auto weight = batch_weight(b.point,b.shapes[b.forests-1].columns,i);
    target = f128_add(target,f128_mul(weight,batch_base(front.terminal[i])));
  }
  if (!batch_receipt(b, head[0], 0, BatchSite::Partials, b.partials, b.partial_count) ||
      !batch_receipt(b, head[1], 1, BatchSite::Columns, b.point, b.columns) ||
      b.native_roots != roots || !batch_receipt(b, head[2], 2, BatchSite::Roots, b.roots, b.forests / 2) ||
      !batch_receipt(b, head[3], 3, BatchSite::Slots, b.point + b.columns, b.slot_log))
    return BatchStatus::Receipt;
  for (unsigned i = 1; i < b.forests; i += 2)
    if (!batch_equal(roots[i - 1], roots[i]) || !batch_equal(b.roots[i/2], roots[i]))
      return BatchStatus::Root;
  if (!batch_equal(roots[b.forests - 1], target)) return BatchStatus::Root;
  F128 claim = BatchOne;
  for (unsigned i = 0; i < b.forests; ++i) {
    b.states[i].claim = roots[i];
    const auto weight = batch_weight(b.point + b.columns, b.slot_log, i);
    claim = f128_add(claim, f128_mul(weight, f128_add(BatchOne, roots[i])));
  }
  *b.global = claim;
  b.sequence += 4;
  b.stage = BatchStage::Ready;
  return BatchStatus::Ok;
}

BJC_BATCH BatchStatus batch_begin_live_layer(BatchCursor& b, BatchStep step) {
  if (!batch_same_step(b,step)) return BatchStatus::Stale;
  if (b.stage != BatchStage::Ready || b.layer >= b.layers) return BatchStatus::Order;
  for (unsigned i = 0; i < b.forests; ++i) b.states[i].high_row_mask = BatchOne;
  b.prefix = BatchOne;
  b.bound_source = b.bound;
  b.captured = 0;
  b.produced = b.reduced = {};
  b.stage = BatchStage::Rounds;
  return BatchStatus::Ok;
}

#ifdef BJC_TREE_HOST
BJC_BATCH BatchStatus batch_begin_layer(BatchCursor& b, BatchStep step) {
  return batch_live(b) ? batch_begin_live_layer(b,step) : BatchStatus::Stale;
}
#endif

BJC_BATCH unsigned batch_parent_bits(const BatchCursor& b, unsigned forest) {
  return b.layer ? b.shapes[forest].children[b.layer-1].bits : 0;
}

BJC_BATCH unsigned batch_arity(const BatchCursor& b, unsigned forest) {
  return b.shapes[forest].children[b.layer].arity;
}

// The sealed joint point occupies leaf_point until the last layer finishes.
// Shorter forests can bind an earlier draw after a padded column gap.
BJC_BATCH bool batch_draws(const BatchCursor& b, unsigned n) {
  if (n > b.bound_capacity || n > sizeof(b.leaf_point)/sizeof(F128) ||
      (n && (!b.bound || b.bound != b.bound_source))) return false;
  for (unsigned j = 0; j < n; ++j)
    if (!batch_equal(b.bound[j],b.leaf_point[j])) return false;
  return true;
}

BJC_BATCH BatchForestRound batch_metadata(const BatchCursor& b, unsigned i) {
  const unsigned axes = b.axes[b.layer];
  const unsigned stop = b.columns + batch_parent_bits(b,i);
  const unsigned cols = b.shapes[i].columns;
  const bool native = b.next < cols || (b.next >= b.columns && b.next < stop);
  const unsigned expected = native ? BatchForestNative :
                            b.next >= stop ? BatchForestChildren : BatchForestClaim;
  const unsigned previous = !b.next ? BatchPreviousNone :
      b.next > stop ? BatchPreviousPadding :
      (b.next <= cols || b.next > b.columns) ? BatchPreviousNative : BatchPreviousNone;
  const unsigned padding = b.next >= stop ? b.next + 1 : stop;
  auto weight = batch_weight(b.point + axes, b.slot_log, i);
  if (padding < axes)
    weight = f128_mul(weight, batch_weight(b.point + padding, axes - padding, 0));
  return {weight,expected,previous,batch_arity(b,i),unsigned(b.next == stop)};
}

BJC_BATCH unsigned batch_active_slots(const BatchCursor& b, unsigned axes) {
  return b.next > axes ? ((b.forests-1) >> (b.next-axes-1))+1 : 0;
}

BJC_BATCH unsigned batch_phase(const BatchCursor& b, unsigned axes) {
  return b.next == axes+b.slot_log ? BatchRoundFinish :
         b.next < axes ? BatchRoundForest : BatchRoundSlot;
}

BJC_BATCH BatchStatus batch_check_step(const BatchCursor& b, BatchStep step,
                                       const FoldedBatchRound& a, BatchReplies replies) {
  if (!batch_current(b, step) || !batch_same_step(b, replies.step)) return BatchStatus::Stale;
  if (!batch_same_step(b,b.produced) || replies.values != b.produced_values ||
      replies.written != b.produced_mask) return BatchStatus::Receipt;
  if (b.stage != BatchStage::Rounds) return BatchStatus::Order;
  if (!batch_draws(b,b.next)) return BatchStatus::Stale;
  const unsigned axes = b.axes[b.layer];
  const unsigned rounds = axes + b.slot_log;
  const unsigned phase = batch_phase(b,axes);
  if (b.next > rounds || a.phase != phase ||
      a.challenge != (b.next ? uint64_t(b.bound + b.next - 1) : 0)) return BatchStatus::Order;
  const unsigned active = batch_active_slots(b,axes);
  if (a.forests != b.forests || a.active_slots != active || a.states != uint64_t(b.states) ||
      a.global != uint64_t(b.global) || a.slots != uint64_t(b.slots) || !a.metadata ||
      !a.replies || a.replies != uint64_t(replies.values) || (phase != BatchRoundFinish && !a.matrix) ||
      (phase == BatchRoundForest && !a.forest_matrices) ||
      (phase == BatchRoundSlot && !a.equality)) return BatchStatus::Geometry;
  if (phase != BatchRoundFinish && a.endpoint_one != unsigned(batch_equal(b.point[b.next], {})))
    return BatchStatus::Geometry;
  return BatchStatus::Ok;
}

BJC_BATCH BatchStatus batch_check_metadata(const BatchCursor& b, const FoldedBatchRound& a,
                                           unsigned written, unsigned& capture) {
  const auto* metadata = reinterpret_cast<const BatchForestRound*>(a.metadata);
  capture = 0;
  unsigned mask = 0;
  bool valid = true;
  for (unsigned i = batch_lane(); i < b.forests; i += batch_width()) {
    const auto& m = metadata[i];
    const auto expected = batch_metadata(b,i);
    if (m.arity != expected.arity || m.phase != expected.phase || m.previous != expected.previous ||
        m.capture_children != expected.capture_children || !batch_equal(m.weight,expected.weight) ||
        ((b.captured >> i) & 1) != unsigned(m.previous == BatchPreviousPadding)) valid = false;
    if (m.capture_children) capture |= 1u << i;
    if (m.phase == BatchForestNative || m.capture_children) mask |= 1u << i;
  }
#ifndef BJC_TREE_HOST
  // batch_matches admits at most 16 forests, one per lane of warp zero.
  valid = __all_sync(0xffffffffu,valid);
  capture = __ballot_sync(0xffffffffu,capture != 0);
  mask = __ballot_sync(0xffffffffu,mask != 0);
#endif
  if (!valid) return BatchStatus::Geometry;
  return mask == written ? BatchStatus::Ok : BatchStatus::Receipt;
}

// Reduction writes state, sums and slots. Only the two external latches can
// change under the checked front before this block publishes the same step.
BJC_BATCH bool batch_running(const BatchCursor& b) {
  const auto& input = b.front->input;
  return !*input.fault && !*input.retired;
}

// A shared slot tile is private to the block. Receipts retain the leased address.
BJC_BATCH BatchStatus batch_reduce_step(BatchCursor& b, BatchStep step,
                                        const FoldedBatchRound& a, unsigned written,
                                        F128* slot_tile) {
#ifdef BJC_TREE_HOST
  BatchStatus status{};
#else
  __shared__ BatchStatus status;
#endif
  unsigned capture = 0;
  if (batch_lane() < 32) {
    const auto checked = batch_check_metadata(b,a,written,capture);
    if (!batch_lane()) status = checked;
  }
  batch_sync();
  if (status != BatchStatus::Ok) return status;
  auto sealed = a;
  if (b.next) sealed.challenge = uint64_t(b.leaf_point + b.next - 1);
  auto work = sealed;
  if (slot_tile) work.slots = uint64_t(slot_tile);
  const unsigned slots = batch_reduce(work, b.sums);
  batch_sync();
  if (!batch_lane()) {
    b.captured |= capture;
    if (!batch_running(b)) {
      status = BatchStatus::Stale;
    } else if (a.phase == BatchRoundFinish && (slots != 1 || b.captured != (1u << b.forests) - 1)) {
      status = BatchStatus::Order;
    } else {
      b.reduced = step;
      b.round = sealed;
      b.stage = BatchStage::Reduced;
    }
  }
  batch_sync();
  return status;
}

#ifdef BJC_TREE_HOST
BJC_BATCH BatchStatus batch_reduce_checked(BatchCursor& b, BatchStep step,
                                           const FoldedBatchRound& a, BatchReplies replies,
                                           F128* slot_tile = nullptr) {
  const auto status = batch_check_step(b,step,a,replies);
  return status == BatchStatus::Ok ? batch_reduce_step(b,step,a,replies.written,slot_tile) : status;
}
#endif

BJC_BATCH bool batch_publish_step(const BatchCursor& b, BatchStep step) {
#ifdef BJC_TREE_HOST
  // Host callers can interleave other operations between reduction and publication.
  return batch_current(b,step);
#else
  return batch_same_step(b,step) && batch_running(b);
#endif
}

// The sealed draw span is read-only from batch_check_step through publication.
BJC_BATCH BatchStatus batch_check_reduced(const BatchCursor& b, BatchStep step, bool finish) {
  if (!batch_publish_step(b,step) || !batch_same_step(b,b.reduced)) return BatchStatus::Stale;
  if (b.stage != BatchStage::Reduced || (b.round.phase == BatchRoundFinish) != finish ||
      (finish && b.captured != (1u << b.forests) - 1)) return BatchStatus::Order;
#ifdef BJC_TREE_HOST
  if (!batch_draws(b,b.next)) return BatchStatus::Stale;
#endif
  return BatchStatus::Ok;
}

BJC_BATCH BatchStatus batch_round(BatchCursor& b, BatchStep step, RawQuartic& result) {
  const auto status = batch_check_reduced(b,step,false);
  if (status != BatchStatus::Ok) return status;
  if (b.next)
    b.prefix = f128_mul(b.prefix, f128_add(BatchOne,
                        f128_add(b.point[b.next - 1], *fields(b.round.challenge))));
  result = batch_publish(b.round, b.sums, b.prefix);
  ++b.next;
  b.stage = BatchStage::Rounds;
  return BatchStatus::Ok;
}

BJC_BATCH BatchStatus batch_last_bind(BatchCursor& b, BatchStep step, BatchExit& exit) {
  const auto status = batch_check_reduced(b,step,true);
  if (status != BatchStatus::Ok) return status;
  exit = {step};
  b.stage = BatchStage::Bound;
  return BatchStatus::Ok;
}

BJC_BATCH BatchStatus batch_children(BatchCursor& b, BatchExit exit, BatchChildren& children) {
  if (!batch_publish_step(b,exit.step)) return BatchStatus::Stale;
  if (b.stage != BatchStage::Bound) return BatchStatus::Order;
  children = {exit, b.states, b.slots};
  b.stage = BatchStage::Children;
  return BatchStatus::Ok;
}

BJC_BATCH F128 batch_combine(const F128* children, unsigned arity, const F128* selector) {
  if (arity == 1) return children[0];
  const auto lo = fold(children[0], children[1], selector[0]);
  if (arity == 2) return lo;
  return fold(lo, fold(children[2], children[3], selector[0]), selector[1]);
}

BJC_BATCH BatchStatus batch_apply_live_selector(BatchCursor& b, const BatchChildren& children,
                                                const BatchReceipt (&checked)[3]) {
  if (!batch_same_step(b,children.exit.step) || children.native != b.states ||
      children.combined != b.slots) return BatchStatus::Stale;
  if (b.stage != BatchStage::Children) return BatchStatus::Order;
  if (!batch_draws(b,b.next)) return BatchStatus::Stale;
  const auto* selector = b.selector;
  if (!selector || !batch_receipt_matches(b,checked[0],0,BatchSite::Children,b.slots,4) ||
      !batch_receipt_matches(b,checked[1],1,BatchSite::Joint,b.bound,b.next) ||
      !batch_receipt_matches(b,checked[2],2,BatchSite::Selector,selector,2))
    return BatchStatus::Receipt;
  for (unsigned i = 0; i < b.forests; ++i)
    b.states[i].claim = batch_combine(children.native[i].children, batch_arity(b, i), selector);
  *b.global = batch_combine(children.combined, 4, selector);
  for (unsigned i = b.next; i > b.columns; --i) b.point[i + 1] = b.leaf_point[i - 1];
  for (unsigned i = 0; i < b.columns; ++i) b.point[i] = b.leaf_point[i];
  b.point[b.columns] = selector[0];
  b.point[b.columns + 1] = selector[1];
  ++b.layer;
  b.next = 0;
  b.sequence += 3;
  b.stage = BatchStage::Ready;
  return BatchStatus::Ok;
}

BJC_BATCH BatchStatus batch_apply_selector(BatchCursor& b, const BatchChildren& children,
                                           const BatchReceipt (&checked)[3]) {
  return batch_live(b) ? batch_apply_live_selector(b,children,checked) : BatchStatus::Stale;
}

BJC_BATCH BatchStatus batch_finish_leaves(BatchCursor& b, BatchStep step) {
  if (!batch_current(b, step)) return BatchStatus::Stale;
  if (b.stage != BatchStage::Ready || b.layer != b.layers) return BatchStatus::Order;
  const unsigned rows = 2 * b.layers;
  const auto* point = b.point + b.columns;
  F128 claim = BatchOne;
  for (unsigned i = 0; i < b.forests; ++i) {
    const unsigned log = b.shapes[i].rows;
    const auto mask = batch_weight(point + log, rows - log, 0);
    const auto weight = batch_weight(point + rows, b.slot_log, i);
    claim = f128_add(claim, f128_mul(weight, f128_mul(mask, f128_add(BatchOne, b.states[i].claim))));
  }
  if (!batch_equal(claim, *b.global)) return BatchStatus::Leaf;
  for (unsigned i = 0; i < b.columns + rows + b.slot_log; ++i) b.leaf_point[i] = b.point[i];
  for (unsigned i = 0; i < b.forests; ++i) b.leaves[i] = b.states[i].claim;
  for (unsigned i = 0; i < b.equations; ++i) {
    b.identities[2*i] = {b.claims[i][0],0};
    b.identities[2*i+1] = {b.claims[i][1],0};
  }
  b.stage = BatchStage::Leaves;
  return BatchStatus::Ok;
}

#include "bitz/records_projection/leaf_equations.cuh"
#include "bitz/records_projection/forest.cuh"
#include "bitz/records_projection/worker.cuh"
#include "bitz/records_projection/forest/writer.cuh"

#if defined(BJC_TREE_HOST) || defined(BJC_BITZ_TREE_TEST)
#include "bitz/records_projection/forest/slot_test.cuh"
#endif
#undef BJC_BATCH
#ifndef BJC_TREE_HOST
__global__ void binary_jolt_bitz_tree_batch(FoldedBatchRound a) {
  __shared__ F128 reduced[4];
  batch_reduce(a, reduced);
  auto* out = reinterpret_cast<F128*>(a.output);
  if (a.phase == BatchRoundFinish) {
    if (out && threadIdx.x < 4) out[threadIdx.x] = fields(a.slots)[threadIdx.x];
  } else if (!threadIdx.x) {
    const auto raw =
        out ? batch_publish(a, reduced, BatchOne) : batch_publish_for_ticks(a, reduced, BatchOne);
    if (out) {
      for (unsigned k = 0; k < 4; ++k) out[k] = raw.coefficients[k + 1];
    }
  }
}

#endif
} // namespace bjc_tree
#ifndef BJC_TREE_HOST

static int launch_cooperative_bitz(cudaStream_t stream, const void* kernel, void** args,
                                   unsigned op, unsigned max_blocks) {
  using bjc_tree::ResidentOp;
  if (!max_blocks || max_blocks > 4096) return int(cudaErrorInvalidValue);
  int device, sms, per_sm;
  auto status = cudaGetDevice(&device);
  if (status != cudaSuccess) return int(status);
  status = cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
  if (status != cudaSuccess) return int(status);
  status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm,kernel,bjc::REDUCE_THREADS,0);
  if (status != cudaSuccess) return int(status);
  if (per_sm <= 0 || sms <= 0) return int(cudaErrorInvalidConfiguration);
  const unsigned limit = unsigned(per_sm)*unsigned(sms);
  const bool parallel = op == unsigned(ResidentOp::PrepareStatistics) || op == unsigned(ResidentOp::ProduceStatistics) ||
      op == unsigned(ResidentOp::Roots) ||
      op == unsigned(ResidentOp::Columns) || op == unsigned(ResidentOp::Project) ||
      op == unsigned(ResidentOp::QueryColumns);
  const unsigned blocks = !parallel ? 1 : max_blocks < limit ? max_blocks : limit;
  return int(cudaLaunchCooperativeKernel(kernel,blocks,bjc::REDUCE_THREADS,args,0,stream));
}

__global__ void forest_apply_selector_kernel(bjc_tree::ForestWriter* w, unsigned* fault,
                                             bjc_tree::F128 s0, bjc_tree::F128 s1) {
  if (*fault) return;
  const auto status = w->apply_shared_selector(s0, s1);
  if (status) bjc_records::latch(fault, status);
}

extern "C" int binary_jolt_bitz_forest_round(cudaStream_t stream, void* workspace,
                                             unsigned* fault, const bjc_tree::BatchPlan* plan,
                                             uint64_t index, unsigned max_blocks, unsigned count,
                                             uint64_t rho_lo, uint64_t rho_hi) {
  using namespace bjc_tree;
  if (!workspace || !fault || !plan || uint64_t(workspace)%alignof(ForestWriter) ||
      uint64_t(fault)%alignof(unsigned)) return int(cudaErrorInvalidValue);
  return launch_forest_round(stream,static_cast<ForestWriter*>(workspace),fault,*plan,
                             index,max_blocks,F128{rho_lo,rho_hi},count);
}

extern "C" int binary_jolt_bitz_forest_apply_selector(cudaStream_t stream, void* workspace,
                                                      unsigned* fault, uint64_t s0_lo,
                                                      uint64_t s0_hi, uint64_t s1_lo,
                                                      uint64_t s1_hi) {
  using namespace bjc_tree;
  if (!workspace || !fault || uint64_t(workspace) % alignof(ForestWriter) ||
      uint64_t(fault) % alignof(unsigned)) return int(cudaErrorInvalidValue);
  forest_apply_selector_kernel<<<1, 1, 0, stream>>>(
      static_cast<ForestWriter*>(workspace), fault, F128{s0_lo, s0_hi}, F128{s1_lo, s1_hi});
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_bitz_forest_step(cudaStream_t stream, void* workspace, unsigned* fault,
                                            unsigned op, uint64_t index, unsigned max_blocks) {
  using namespace bjc_tree;
  if (!workspace || !fault || uint64_t(workspace)%alignof(ForestWriter) ||
      uint64_t(fault)%alignof(unsigned) || op < unsigned(ResidentOp::Roots) ||
      op == unsigned(ResidentOp::Round) || op > unsigned(ResidentOp::Normalize)) return int(cudaErrorInvalidValue);
  if (op == unsigned(ResidentOp::Project)) {
    if (!index || index > UINT32_MAX) return int(cudaErrorInvalidValue);
    void* args[] = {&workspace,&fault,&index};
    return launch_cooperative_bitz(stream,reinterpret_cast<const void*>(forest_project),args,op,max_blocks);
  }
  const void* kernel = nullptr;
  switch (ResidentOp(op)) {
    case ResidentOp::Roots:
      kernel = reinterpret_cast<const void*>(forest_worker_op<ResidentOp::Roots>);
      break;
    case ResidentOp::Compile:
      kernel = reinterpret_cast<const void*>(forest_worker_op<ResidentOp::Compile>);
      break;
    case ResidentOp::Normalize:
      kernel = reinterpret_cast<const void*>(forest_worker_op<ResidentOp::Normalize>);
      break;
    default:
      return int(cudaErrorInvalidValue);
  }
  auto* w = static_cast<ForestWriter*>(workspace);
  void* args[] = {&w,&fault,&index};
  return launch_cooperative_bitz(stream,kernel,args,op,max_blocks);
}

extern "C" int binary_jolt_launch_bitz_resident(cudaStream_t stream, void* packet,
                                                unsigned* fault, unsigned op, unsigned max_blocks) {
  using namespace bjc_tree;
  if (!packet || !fault || uint64_t(packet) % alignof(ResidentNode) ||
      uint64_t(fault) % alignof(unsigned)) return int(cudaErrorInvalidValue);
  const void* kernel = nullptr;
  switch (ResidentOp(op)) {
    case ResidentOp::Statistics:
      kernel = reinterpret_cast<const void*>(resident_worker_op<ResidentOp::Statistics>);
      break;
    case ResidentOp::Columns:
      kernel = reinterpret_cast<const void*>(resident_worker_op<ResidentOp::Columns>);
      break;
    case ResidentOp::PrepareStatistics:
      kernel = reinterpret_cast<const void*>(resident_worker_op<ResidentOp::PrepareStatistics>);
      break;
    case ResidentOp::ProduceStatistics:
      kernel = reinterpret_cast<const void*>(resident_worker_op<ResidentOp::ProduceStatistics>);
      break;
    case ResidentOp::QueryColumns:
      kernel = reinterpret_cast<const void*>(resident_worker_op<ResidentOp::QueryColumns>);
      break;
    default:
      return int(cudaErrorInvalidValue);
  }
  auto* node = static_cast<ResidentNode*>(packet);
  void* args[] = {&node,&fault};
  return launch_cooperative_bitz(stream,kernel,args,op,max_blocks);
}

extern "C" int binary_jolt_launch_bitz_tree_batch(cudaStream_t stream,
                                                const bjc_tree::FoldedBatchRound* args) {
  if (!args || !args->forests || args->active_slots > args->forests ||
      args->phase > bjc_tree::BatchRoundFinish || args->endpoint_one > 1)
    return int(cudaErrorInvalidValue);
  bjc_tree::binary_jolt_bitz_tree_batch<<<1, TREE_THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_launch_bitz_tree_batch_shared(cudaStream_t stream,
                                                       const bjc_tree::FoldedBatchRound* args) {
  if (!args || args->output != 0 || !args->global || !args->forests ||
      args->active_slots > args->forests || args->phase > bjc_tree::BatchRoundFinish ||
      args->endpoint_one > 1)
    return int(cudaErrorInvalidValue);
  bjc_tree::binary_jolt_bitz_tree_batch<<<1, TREE_THREADS, 0, stream>>>(*args);
  return int(cudaGetLastError());
}
#endif
