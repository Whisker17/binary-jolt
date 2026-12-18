#pragma once

// Included in Arithmetic. The scatter owner pins the shape-only windows
// compiled from LeafSchedule. Packet data and row factors are untrusted.
  BJC_FRONT U original_pieces(U total) const {
    return total-input.shape.levels+1;
  }

  BJC_FRONT bool catalogue_pieces(const Compiled& claim, Piece* output = nullptr) const {
    const auto& book = input.catalogue;
    if (!book.data || !book.classes || book.classes > input.bits.rectangles || !claim.count || !claim.pieces ||
        claim.count > claim.capacity || claim.count < input.shape.levels) return false;
    U cursor = 0;
    const U original = original_pieces(claim.count);
    for (U piece = 0; piece < claim.count; ++piece) {
      if (cursor >= book.count || book.data[cursor].piece != piece) return false;
      const auto dest = book.data[cursor].destination;
      if (dest > U(Destination::Decoder)) return false;
      const bool aux_piece = dest == U(Destination::Auxiliary);
      const auto weight = aux_piece ? Weight::Auxiliary :
          dest == U(Destination::WideNative) ? Weight::Offsets : Weight::Original;
      if (aux_piece != (piece >= original)) return false;
      const Piece descriptor{Destination(dest),weight,piece};
      if (output) output[piece] = descriptor;
      else if (!claim.pieces[piece].same(descriptor)) return false;
      const auto first = cursor;
      do {
        const auto& w = book.data[cursor++];
        if (w.destination != dest || cursor - first > SplitTerms ||
            (aux_piece && (w.rectangle != piece+1-original || cursor != first+1)))
          return false;
      } while (cursor < book.count && book.data[cursor].piece == piece);
    }
    return cursor == book.count;
  }

  BJC_FRONT bool catalogue_term(const SplitWindow& w, unsigned table,
                                bjc_projection::SplitTerm& t, Window& window) const {
    using namespace bjc_projection;
    if (w.read > SourcePacked || !w.width || w.width > 64 || w.step > 1 ||
        w.source >= 64 || w.step*(w.width-1) >= 64-w.source) return false;
    t = {};
    t.read = Read(w.read);
    t.mask = w.mask;
    t.shift = w.shift;
    t.width = w.width;
    t.coefficient = {1,0};
    if (table) {
      if (table >= input.shape.levels || w.rectangle != table || w.destination != U(Destination::Auxiliary) ||
          w.read != SourcePacked || w.width != 64 || w.mask != UINT64_MAX || w.shift || w.logical ||
          w.source || !w.step || !sealed[table-1].count || sealed[table-1].count > UINT64_MAX/2)
        return false;
      t.count = 2*sealed[table-1].count;
      window = {0,64,0,1};
      return true;
    }
    if (w.rectangle >= input.bits.rectangles) return false;
    const auto* r = bjc_compact::words(input.bits.p[2])+5*w.rectangle;
    if (r[0] >= input.catalogue.classes || r[2] > r[3] || r[3] > input.shape.bits ||
        w.logical < r[1]) return false;
    const U stride = U(1) << r[2], size = U(1) << r[3], local = w.logical-r[1];
    if (r[4] > (U(1) << input.shape.bits)-size || r[4]%size ||
        local >= stride || w.width > stride-local) return false;
    const auto* classes = bjc_compact::words(input.bits.p[1]);
    const auto* c = classes+bjc_compact::CLASS_WORDS*r[0];
    if (!c[2] || c[2] > size/stride || w.logical >= c[4] || w.width > c[4]-w.logical)
      return false;
    t.count = c[2];
    window = {r[4]+local,stride,w.source,w.step};
    if (bjc_bigint::wide(c)) {
      const U pitch = bjc_bigint::column_stride(c);
      if (w.read != SourcePacked || w.shift || w.source || !w.step || w.logical%64 || c[0]%8 ||
          (w.width != 64 && w.width != 1) || w.mask != (UINT64_MAX >> (64-w.width)) ||
          (w.destination != U(Destination::WideNative) && w.destination != U(Destination::WideAdvice)) ||
          pitch < c[2] || c[0]/8 > input.shape.wide_words ||
          c[2] > input.shape.wide_words-c[0]/8 ||
          w.logical/64 > (input.shape.wide_words-c[0]/8-c[2])/pitch) return false;
      t.span.first = c[0]/8 + w.logical/64*pitch;
    } else {
      if (w.read > SourceLogical || c[5] > UINT64_MAX/8 || c[5] > input.placed.advice ||
          c[0] > input.placed.advice || c[2] > (input.placed.advice-c[0])/c[5] ||
          c[4] > 8*c[5] || (w.read == SourceFlag && (w.shift < 1 || w.shift > 3 || w.mask != 1)) ||
          (w.read < SourceFlag && (w.shift || w.mask != UINT64_MAX)) ||
          (w.read == SourceLogical && (w.shift >= c[4] ||
           w.source+w.step*(w.width-1) >= c[4]-w.shift))) return false;
      if (w.read == SourceLogical && (w.shift > UINT64_MAX-64 ||
          (w.shift+64 > 8*c[5] && w.mask >> (8*c[5]-w.shift)))) return false;
      const auto dest = w.read == SourceAdvice ? Destination::Advice :
          w.read == SourceLogical ? Destination::Decoder : Destination::Native;
      if (w.destination != U(dest)) return false;
      U first = 0;
      // P1 orders spans by size. The advice slab follows the pointer payload.
      for (U j = 0; j < input.catalogue.classes; ++j) {
        const auto* other = classes+bjc_compact::CLASS_WORDS*j;
        if (!bjc_bigint::wide(other) && other[1] < c[1]) {
          if (other[2] > input.shape.native-first) return false;
          first += other[2];
        }
      }
      if (t.count > input.shape.native-first || !input.placed.span(first,c[1],t.count))
        return false;
      t.span = {c[1],c[0],c[5],first};
    }
    return true;
  }

  BJC_FRONT U split_start() const {
    const auto& book = input.catalogue;
    U lo = 0, hi = book.count;
    while (lo < hi) {
      const U mid = lo+(hi-lo)/2;
      if (book.data[mid].piece < issued) lo = mid+1;
      else hi = mid;
    }
    return lo;
  }

  BJC_FRONT U split_jobs() const {
    const auto& book = input.catalogue;
    if (!book.data || !input.shape.levels || expected_jobs < input.shape.levels ||
        issued >= expected_jobs) return 0;
    const U original = original_pieces(expected_jobs);
    if (issued >= original) return 1;
    const U first = split_start();
    // The first excluded term may belong to a piece straddling the packet boundary.
    const U limit = book.count-first > SplitTerms ? book.data[first+SplitTerms].piece : original;
    return limit <= issued ? 0 : (limit < original ? limit : original)-issued;
  }

  BJC_FRONT bool compile_split(bjc_projection::Args& a, U capacity, unsigned table) {
    using namespace bjc_projection;
    if (!catalogue_pieces(*compiled)) return false;
    auto* terms = reinterpret_cast<SplitTerm*>(descriptors);
    const auto& book = input.catalogue;
    const U first = split_start();
    U count = 0;
    while (first+count < book.count && book.data[first+count].piece < issued+a.jobs) ++count;
    if (!count || count > SplitTerms || capacity < 18*count+a.jobs)
      return false;
    auto* ends = reinterpret_cast<U*>(terms+count);
    for (U i = 0; i < count; ++i) {
      const auto& w = book.data[first+i];
      if (!catalogue_term(w,table,terms[i],windows[i])) return false;
      if (i+1 == count || book.data[first+i+1].piece != w.piece) ends[w.piece-issued] = i+1;
    }
    a.count = count;
    return true;
  }
