#pragma once

  BJC_BATCH bool attach(const ForestLease& lease, unsigned columns) {
    const auto* p = lease.p;
    const auto* n = lease.n;
    if (columns > 47 || n[13] != 2*(columns+1) || !n[12] || n[12]%2) return false;
    for (unsigned i = 0; i < 15; ++i) {
      if (!p[i] || p[i]%alignof(F128) || n[i] > (~U(0)-p[i])/16) return false;
      for (unsigned j = 0; j < i; ++j)
        if (p[i] < p[j]+n[j]*16 && p[j] < p[i]+n[i]*16) return false;
    }
    if ((p[0]|p[1])%32) return false;
    for (unsigned i = 0; i < 2; ++i) {
      bank[i] = reinterpret_cast<F128*>(p[i]);
      capacity[i] = n[i];
      patterns[i] = reinterpret_cast<F128*>(p[i+2]);
      pattern_capacity[i] = n[i+2];
      maps[i] = {reinterpret_cast<bjc_intervals::Span*>(p[i+10]),n[i+10]/2,0,0,0};
    }
    bases = reinterpret_cast<F128*>(p[4]); base_capacity = n[4];
    roots = reinterpret_cast<F128*>(p[5]); root_capacity = n[5];
    partials = reinterpret_cast<F128*>(p[6]); partial_capacity = n[6];
    point = reinterpret_cast<F128*>(p[7]); point_capacity = n[7];
    equality = reinterpret_cast<F128*>(p[8]); equality_capacity = n[8];
    stripes = reinterpret_cast<U*>(p[9]); stripe_words = n[9]*2;
    tiles = {reinterpret_cast<bjc_intervals::Span*>(p[14]),n[14]/2,0,0,0};
    levels = columns+1;
    plan = reinterpret_cast<const ForestGeneration*>(p[13]);
    initial = {reinterpret_cast<bjc_intervals::Span*>(p[12]),n[12]/2,n[12]/2,
               plan[0].work,plan[0].representatives};
    return plan[0].spans == initial.length;
  }

  BJC_BATCH bool weights(const BatchCursor& b, unsigned first, unsigned parents,
                         bjc_intervals::Equality& eq) const {
    const unsigned cols = first < column_log ? column_log-first : 0;
    const unsigned vars = cols+parents;
    if (!vars) { eq = {b.point,nullptr,0,0}; return true; }
    if (!point || vars > point_capacity) return false;
    for (unsigned i = forest_rank(); i < vars; i += forest_size())
      point[i] = b.point[i < cols ? first+i : b.columns+i-cols];
    forest_sync();
    const unsigned low = (vars+1)/2;
    const U inner = U(1)<<low, outer = U(1)<<(vars-low);
    if (vars <= 2) { eq = {point,nullptr,vars,0}; return true; }
    if (!equality || inner+outer > equality_capacity) return false;
    for (U i = forest_rank(); i < inner+outer; i += forest_size())
      equality[i] = i < inner ? batch_weight(point,low,i)
                              : batch_weight(point+low,vars-low,i-inner);
    forest_sync();
    eq = {point,equality,vars,low};
    return true;
  }

  BJC_BATCH bool subsets(unsigned height) const {
    const unsigned width = 1u << (height < table_log ? height : table_log);
    const U entries = U(1)<<width;
    const U count = ((U(1)<<row_log)/width)*entries;
    if (!patterns[0] || pattern_capacity[0] < count) return false;
    for (U i = forest_rank(); i < count; i += forest_size()) {
      auto value = BatchOne;
      const auto* x = bases+(i/entries)*width;
      for (unsigned bit = 0; bit < width; ++bit)
        if ((i>>bit)&1) value = f128_mul(value,x[bit]);
      patterns[0][i] = value;
    }
    forest_sync();
    return true;
  }

  BJC_BATCH bool pattern_bind(unsigned height, unsigned k, F128 rho) const {
    const U count = U(1) << (row_log-height);
    const unsigned half = 1u << (height+k-1);
    const U stride = U(1) << half;
    const auto* src = patterns[1-k%2];
    auto* dst = patterns[k%2];
    if (!src || !dst || src == dst || count*stride > pattern_capacity[1-k%2] ||
        count*stride*stride > pattern_capacity[k%2]) return false;
    for (U i = forest_rank(); i < count*stride*stride; i += forest_size()) {
      const auto* table = src+(i>>(2*half))*stride;
      dst[i] = fold(table[i%stride],table[(i>>half)%stride],rho);
    }
    forest_sync();
    return true;
  }

  BJC_BATCH bool make_stripes() {
    if (column_log < 4 || !stripes || !tiles.spans || tiles.spans == initial.spans)
      return false;
    if (!forest_rank()) success = bjc_intervals::regroup(initial,16,tiles,plan[4].work,plan[4].representatives);
    forest_sync();
    const U groups = U(1)<<(row_log-2);
    if (!success || !valid(tiles,4) || tiles.work*groups > stripe_words) return false;
    bjc::BitzBitReader reader{nullptr,~U(0)};
    for (U i = forest_rank(); i < tiles.work*groups; i += forest_size()) {
      const auto& run = tiles.find<true>(i/groups);
      const U col = (run.first+i/groups-run.base)*16;
      U word = 0;
      for (unsigned j = 0; j < 16; ++j)
        word |= bjc::bitz_bits(bits,((col+j)<<row_log)+4*(i%groups),4,reader) << (4*j);
      stripes[i] = word;
    }
    forest_sync();
    return true;
  }

  template<unsigned A>
  BJC_BATCH void packed_read(U group, U col, U span, unsigned k, F128 (&out)[A],
                             bjc::BitzBitReader reader = {nullptr,~U(0)}) const {
    unsigned mask[A]{};
    const U count = U(1)<<k, first = col*count;
    const unsigned width = unsigned(span*count);
    if (A == 4 && k && span == 1 && stripe_words) {
      const auto& run = tiles.find<false>(first/16);
      if (run.recipe) {
        const U rank = run.base+(run.recipe == 1 ? first/16-run.first : 0);
        const U stripe = stripes[stripe_index(U(1)<<row_log,rank,group)] >> (4*(first%16));
        for (unsigned h = 0; h < A; ++h)
          mask[h] = stripe_child(stripe,h)&((1u<<width)-1);
      }
    } else {
      for (unsigned j = 0; j < count; ++j) {
        const U data = bjc::bitz_bits(bits,((first+j)<<row_log)+group*A*span,unsigned(span*A),reader);
        for (unsigned h = 0; h < A; ++h)
          mask[h] |= unsigned((data >> (span*h)) & ((U(1)<<span)-1)) << (j*span);
      }
    }
    for (unsigned h = 0; h < A; ++h)
      out[h] = patterns[k%2][((group*A+h)<<width)+mask[h]];
  }

  BJC_BATCH F128 product(U first, U column, U size) const {
    F128 result = BatchOne;
    bjc::BitzBitReader reader{nullptr,~U(0)};
    const unsigned width = size < (1u<<table_log) ? unsigned(size) : 1u<<table_log;
    for (U i = 0; i < size; i += width) {
      const U value = bjc::bitz_bits(bits,(column<<row_log)+first+i,width,reader);
      const F128 part = patterns[0][((first+i)/width<<width)+value];
      result = i ? f128_mul(result,part) : part;
    }
    return result;
  }
