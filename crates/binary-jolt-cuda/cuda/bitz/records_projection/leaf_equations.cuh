#pragma once

// Included inside bjc_tree after the checked forest cursor.
BJC_BATCH bjc::PrimeWord batch_power_of_two(unsigned position) {
  return position < 64 ? bjc::PrimeWord{uint64_t(1) << position,0}
                       : bjc::PrimeWord{0,uint64_t(1) << (position-64)};
}

// Later left tensors replace the previous row axes with seven bit-position
// factors. Right exponents are powers of two as integers, without reduction.
BJC_BATCH bjc::PrimeWord batch_lift(const bjc_bitz::Arithmetic& front,
                                   unsigned forest, unsigned row) {
  if (forest & 1) return batch_power_of_two(row);
  const auto& shape = front.input.shape;
  const auto& p = front.selected.prime;
  const unsigned level = forest/2;
  auto lift = level ? prime_encode(batch_power_of_two(row & 127),p) : p.r;
  const unsigned offset = shape.bits-shape.dimensions[level];
  for (unsigned j = level ? 7 : 0; j < shape.row_log[level]; ++j) {
    const auto x = front.query[offset+j];
    lift = prime_mul(lift, (row >> j) & 1 ? x : prime_sub(p.r,x,p),p);
  }
  return prime_decode(lift,p);
}

// Factor a suffix of identical dummy records into two groups of low records.
// Each group carries one equality mass regardless of the suffix length.
#ifdef BJC_TREE_HOST
inline
#else
static __device__ __noinline__
#endif
bool batch_dummy_constant(const BitzBitViewArgs& view, const BatchTerm& t, F128& constant) {
  using U = uint64_t;
  F128 local_constant{};
  const U row_mask = (U(1) << t.row_log) - 1;
  const unsigned lane = batch_lane(), threads = batch_width();
  for (U i = 0; i < view.rectangles; ++i) {
    U d[bjc::BITZ_RUN_WORDS];
    bjc::bitz_run(view, i, d);
    const unsigned size = unsigned(d[1] & 255), width = unsigned((d[1] >> 8) & 255);
    if (width > size || size > t.row_log + t.column_log ||
        (d[0] & ((U(1) << size) - 1)) || d[0] >= (U(1) << (t.row_log + t.column_log)) ||
        d[4] > (U(1) << (size - width)))
      return false;
    if (d[4] == (U(1) << (size - width)) || d[2] >= d[3]) continue;
    const unsigned fixed = size > t.row_log ? size - t.row_log : 0;
    const unsigned bits = width > t.row_log ? width - t.row_log : 0;
    const unsigned high = fixed - bits, low = size - width - high;
    const U stride = U(1) << width, records = U(1) << low;
    const U live_low = d[4] & (records - 1), live_high = d[4] >> low;
    const U limit = stride < d[3] - d[2] ? stride : d[3] - d[2];
    const U num_words = (limit + 63) >> 6;
    const U total = num_words * records;
    F128 weights[2]{};
    d[4] = 0;
    for (U task = lane; task < total; task += threads) {
      const U j = task / num_words;
      const U w_idx = task - j * num_words;
      const U base = w_idx << 6;
      U run = limit - base < 64 ? limit - base : 64;
      U word = bjc::bitz_run_bits(d, d[0] + base, run);
      if (!word) continue;
      const unsigned bucket = j < live_low ? 1 : 0;
      const U row_base = d[0] + base + j * stride;
      if (!bits) {
        F128 acc{};
        while (word) {
#ifdef __CUDA_ARCH__
          const unsigned tz = unsigned(__ffsll(static_cast<long long>(word)) - 1);
#else
          const unsigned tz = unsigned(__builtin_ctzll(word));
#endif
          word &= word - 1;
          acc = f128_add(acc, t.rows[(row_base + tz) & row_mask]);
        }
        weights[bucket] = f128_add(weights[bucket], acc);
      } else if (t.row_log >= 6) {
        const auto factor = batch_weight(t.columns, bits, base >> t.row_log);
        F128 acc{};
        while (word) {
#ifdef __CUDA_ARCH__
          const unsigned tz = unsigned(__ffsll(static_cast<long long>(word)) - 1);
#else
          const unsigned tz = unsigned(__builtin_ctzll(word));
#endif
          word &= word - 1;
          acc = f128_add(acc, t.rows[(row_base + tz) & row_mask]);
        }
        weights[bucket] = f128_add(weights[bucket], f128_mul(factor, acc));
      } else {
        while (word) {
#ifdef __CUDA_ARCH__
          const unsigned tz = unsigned(__ffsll(static_cast<long long>(word)) - 1);
#else
          const unsigned tz = unsigned(__builtin_ctzll(word));
#endif
          word &= word - 1;
          const auto factor = batch_weight(t.columns, bits, (base + tz) >> t.row_log);
          weights[bucket] =
              f128_add(weights[bucket], f128_mul(factor, t.rows[(row_base + tz) & row_mask]));
        }
      }
    }
    if ((weights[0].lo | weights[0].hi | weights[1].lo | weights[1].hi) != 0) {
      const auto scale =
          batch_weight(t.columns + fixed, t.column_log - fixed, d[0] >> (fixed + t.row_log));
      for (unsigned j = 0; j < 2; ++j) {
        if (!(weights[j].lo | weights[j].hi)) continue;
        const auto mass =
            f128_add(BatchOne, bjc_intervals::prefix(t.columns + bits, high, live_high + j));
        local_constant = f128_add(local_constant, f128_mul(scale, f128_mul(mass, weights[j])));
      }
    }
  }
#ifdef BJC_TREE_HOST
  constant = local_constant;
#else
  __shared__ F128 reduced[1];
  F128 sum[1] = {local_constant};
  bjc::block_reduce(sum, reduced);
  __syncthreads();
  constant = reduced[0];
#endif
  return true;
}

BJC_BATCH bool batch_equations(const BatchCursor& b, const bjc_bitz::Arithmetic& front,
                               F128& aggregate) {
  if (!b.draws) return false;
  for (unsigned i = 0; i < b.equations; ++i) {
    if (!batch_equal(b.identities[2*i],{b.claims[i][0],0}) ||
        !batch_equal(b.identities[2*i+1],{b.claims[i][1],0}) ||
        !batch_equal(b.coefficients[i],b.draws[i])) return false;
  }
  for (unsigned j = 0; j < b.columns + 2*b.layers + b.slot_log; ++j)
    if (!batch_equal(b.point[j],b.leaf_point[j])) return false;
  aggregate = {};
  for (unsigned i = 0; i < b.forests; ++i) {
    if (!batch_equal(b.leaves[i],b.states[i].claim)) return false;
    const auto coefficient = b.coefficients[b.shapes[i].leaf];
    aggregate = f128_add(aggregate,f128_mul(coefficient,f128_add(b.leaves[i],BatchOne)));
  }
  F128 disclosed{};
  for (unsigned i = 0; i < b.partial_count; ++i)
    if (front.terminal[i].lo & 1)
      disclosed = f128_add(disclosed,batch_weight(b.point,b.shapes[b.forests-1].columns,i));
  aggregate = f128_add(aggregate,f128_mul(b.coefficients[b.shapes[b.forests-1].parity],disclosed));
  return true;
}

// The parity contribution goes to each odd left lift and to bit zero of
// the committed right table. The terminal parity is on the value side.
BJC_BATCH F128 batch_row_weight(const BatchCursor& b, unsigned f, unsigned row) {
  const auto leaf = b.coefficients[b.shapes[f].leaf];
  const auto parity = b.coefficients[b.shapes[f].parity];
  const auto eq = batch_weight(b.leaf_point+b.columns,b.shapes[f].rows,row);
  const auto lift = batch_lift(*b.front,f,row);
  const auto row_base = f128_add(batch_base(lift),BatchOne);
  const auto weighted = f128_mul(f128_mul(leaf,eq),row_base);
  return lift.lo & 1 ? f128_add(weighted,parity) : weighted;
}

BJC_BATCH bool batch_pieces(const BatchCursor& b, const bjc_bitz::Compiled& claim) {
  if (claim.count != b.arithmetic_count || claim.count > b.arithmetic_capacity ||
      claim.count > claim.capacity ||
      !claim.pieces || !claim.checked || !claim.endpoints || !b.arithmetic || claim.count <= b.forests/2)
    return false;
  return b.front && b.front->catalogue_pieces(claim);
}

BJC_BATCH BatchStatus batch_prepare_equations(BatchCursor& b, bjc_bitz::Arithmetic& front,
                                             F128* rows, unsigned capacity,
                                             const BatchReceipt (&opened)[2],
                                             const bjc_bitz::Compiled& claim) {
  if (b.stage != BatchStage::Leaves) return BatchStatus::Order;
  if (b.front != &front || front.step != bjc_bitz::Step::Forest || !batch_live(b))
    return BatchStatus::Stale;
  if (!batch_pieces(b,claim) || !rows)
    return BatchStatus::Geometry;
  if (!batch_receipt(b,opened[0],0,BatchSite::Leaves,b.leaves,b.forests) ||
      !opened[1].data ||
      !batch_receipt(b,opened[1],1,BatchSite::Combination,opened[1].data,b.equations))
    return BatchStatus::Receipt;
  b.draws = static_cast<const F128*>(opened[1].data);
  for (unsigned i = 0; i < b.equations; ++i) b.coefficients[i] = b.draws[i];
  if (!batch_equations(b,front,b.aggregate)) return BatchStatus::Leaf;
  b.row_storage = rows;
  for (unsigned f = 0; f < b.forests; ++f) {
    const auto& shape = b.shapes[f];
    const unsigned count = 1u << shape.rows;
    if (count > capacity) return BatchStatus::Geometry;
    b.terms[f] = {shape.table,shape.rows,shape.columns,rows,b.leaf_point};
    rows += count;
    capacity -= count;
  }
  return BatchStatus::Ok;
}

BJC_BATCH bool batch_rows(const BatchCursor& b, F128* output) {
  bool valid = true;
  auto rows = b.row_storage;
  for (unsigned f = 0; f < b.forests; ++f) {
    const auto& t = b.terms[f];
    if (t.table != b.shapes[f].table || t.row_log != b.shapes[f].rows ||
        t.column_log != b.shapes[f].columns || t.rows != rows || t.columns != b.leaf_point) {
      valid = false;
      break;
    }
    const unsigned count = 1u << t.row_log;
    for (unsigned i = batch_lane(); i < count; i += batch_width()) {
      const auto weight = batch_row_weight(b,f,i);
      if (output) output[i] = weight;
      else if (!batch_equal(rows[i],weight)) valid = false;
    }
    rows += count;
    if (output) output += count;
  }
#ifdef BJC_TREE_HOST
  return valid;
#else
  return !__syncthreads_or(!valid);
#endif
}

// One complete block prepares all tensors before publishing any split jobs.
BJC_BATCH BatchStatus batch_start_splits(BatchCursor& b, bjc_bitz::Arithmetic& front,
                                        F128* rows, unsigned capacity,
                                        const BatchReceipt (&opened)[2], bjc_bitz::Compiled& claim) {
#ifdef BJC_TREE_HOST
  BatchStatus status{};
#else
  if (blockDim.y != 1 || blockDim.z != 1) return BatchStatus::Geometry;
  __shared__ BatchStatus status;
#endif
  if (!batch_lane()) status = batch_prepare_equations(b,front,rows,capacity,opened,claim);
  batch_sync();
  if (status != BatchStatus::Ok) return status;
  if (!batch_rows(b,rows)) return BatchStatus::Leaf;
  F128 dummy{};
  const bool dummy_ok = batch_dummy_constant(front.input.bits,b.terms[0],dummy);
  if (!batch_lane()) {
    if (!dummy_ok) status = BatchStatus::Geometry;
    else if (!batch_live(b)) status = BatchStatus::Stale;
    else {
      b.constant = dummy;
      claim.value = b.aggregate;
      claim.constant = b.constant;
      b.pieces = claim.pieces;
      b.endpoints = claim.endpoints;
      front.compiled = &claim;
      front.tensors = b.terms;
      front.projected = claim.checked;
      for (unsigned i = 0; i < claim.count; ++i)
        front.projected[i].piece = claim.pieces[i];
      front.splits = static_cast<F128*>(b.arithmetic);
      front.expected_jobs = b.arithmetic_count;
      front.split_capacity = b.arithmetic_capacity;
      front.step = bjc_bitz::Step::Splits;
      b.sequence += 2;
    }
  }
  batch_sync();
  return status;
}

BJC_BATCH BatchStatus batch_check_binding(const BatchCursor& b, const bjc_bitz::Arithmetic& front,
                                         const bjc_bitz::Compiled& claim,
                                         const BatchReceipt (&bound)[2]) {
  if (b.stage != BatchStage::Leaves) return BatchStatus::Order;
  if (b.front != &front || front.step != bjc_bitz::Step::Splits || !batch_live(b))
    return BatchStatus::Stale;
  if (front.completed != b.arithmetic_count || front.splits != b.arithmetic ||
      front.split_capacity != b.arithmetic_capacity ||
      front.compiled != &claim || front.tensors != b.terms || front.packet) return BatchStatus::Order;
  const unsigned wire = b.arithmetic_count > 1 ? b.arithmetic_count : 0;
  if (!batch_receipt(b,bound[0],0,BatchSite::Split,b.arithmetic,wire) ||
      !batch_receipt(b,bound[1],1,BatchSite::Normalize,&claim,claim.count))
    return BatchStatus::Receipt;
  F128 value{};
  if (claim.pieces != b.pieces || claim.endpoints != b.endpoints ||
      !batch_pieces(b,claim) || !batch_equations(b,front,value) ||
      !batch_equal(claim.value,value) || !batch_equal(b.aggregate,value))
    return BatchStatus::Leaf;
  return BatchStatus::Ok;
}

BJC_BATCH BatchStatus batch_bind_arithmetic(BatchCursor& b, bjc_bitz::Arithmetic& front,
                                           const bjc_bitz::Compiled& claim,
                                           const BatchReceipt (&bound)[2]) {
#ifdef BJC_TREE_HOST
  BatchStatus status{};
#else
  if (blockDim.y != 1 || blockDim.z != 1) return BatchStatus::Geometry;
  __shared__ BatchStatus status;
#endif
  if (!batch_lane()) status = batch_check_binding(b,front,claim,bound);
  batch_sync();
  if (status != BatchStatus::Ok) return status;
  if (!batch_rows(b,nullptr)) return BatchStatus::Leaf;
  F128 constant{};
  const bool dummy_ok = batch_dummy_constant(front.input.bits,b.terms[0],constant);
  if (!batch_lane()) {
    if (!dummy_ok || !batch_equal(constant,b.constant) || !batch_equal(constant,claim.constant))
      status = BatchStatus::Leaf;
    else if (!batch_live(b)) status = BatchStatus::Stale;
    else if (const auto reason = front.normalize(claim); reason != bjc_bitz::Status::Ok)
      status = BatchStatus(unsigned(reason));
    else {
      b.sequence += 2;
      b.stage = BatchStage::Complete;
      front.step = bjc_bitz::Step::Complete;
    }
  }
  batch_sync();
  return status;
}
