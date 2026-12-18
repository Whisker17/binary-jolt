#pragma once
namespace bjk::k2::records {

BJK_LOCAL bool mixed(const Records& j) { return j.bits[0] && j.bits[1]; }

BJK_LOCAL void vector_draw(Resident r, unsigned bits, F128* dest, unsigned n) {
  if (bits) grind(r, bits);
  if (block_failed(r.status)) return;
  for (unsigned i = 0; i < n; ++i) {
    const F128 v = squeeze(*r.duplex);
    if (!tid()) dest[i] = v;
  }
  sync();
}

BJK_LOCAL unsigned stripes(const Resident& r) {
  return r.extent.groups.stored < 128 ? r.extent.groups.stored : 128;
}

BJK_LOCAL void low(Resident r, const Records& j, Population rows, F128* windows) {
  if (!tid()) {
    auto& c = *r.cursor;
    c.nonces = 0;
    c.trials = 0;
    const Duplex& d = *r.duplex;
    if (!c.status && (d.absorb_pos > 128 || d.squeeze_pos > 128 ||
        ((d.absorb_pos | d.squeeze_pos) & 7))) c.status = DuplexState;
  }
  sync();
  if (block_failed(r.status)) return;
  r.nonces = at<uint16_t>(j.nonce);
  r.nonce_count = 2;
  vector_draw(r, j.difficulty[0], r.instance, r.y_vars + 3 - mixed(j));
  if (block_failed(r.status)) return;
  for (unsigned i = tid(); i < stripes(r) * 54; i += width()) r.partials[i] = zero();
  for (unsigned p = 0; p < 2; ++p) {
    if (!rows.live[p]) continue;
    const unsigned k = j.bits[p], lo = (k + 1) / 2;
    for (unsigned i = tid(); i < (1u << lo); i += width())
      windows[8192 * p + i] = eq_entry(r.instance, 0, lo, i);
    for (unsigned i = tid(); i < (1u << (k-lo)); i += width())
      windows[8192 * p + 4096 + i] = eq_entry(r.instance, lo, k-lo, i);
  }
}

BJK_LOCAL void transpose(const Extent& e, unsigned group, unsigned t, unsigned lane,
                         uint64_t value, uint32_t* tile) {
  auto* out = slice(e, group) + lane * 64 * WORDS;
#ifdef __CUDACC__
  transpose_lane(out, tile, value);
#else
  (void)tile;
  for (unsigned z = 0; z < 64; ++z) {
    auto& word = out[z * WORDS + t / 64];
    if (!(t % 64)) word = 0;
    word |= ((value >> z) & 1) << (t % 64);
  }
#endif
}

BJK_LOCAL void seed(Resident r, const Records& j, Population rows, const F128* windows,
                    unsigned group, unsigned t, uint32_t* tile, F128* scratch) {
  const Groups g = r.extent.groups;
  const unsigned index = logical(g, group) * BLOCK + t;
  const unsigned p = mixed(j) ? unsigned(index >= g.blocks * BLOCK / 2) : unsigned(!j.bits[0]);
  const unsigned i = index - (mixed(j) && p ? g.blocks * BLOCK / 2 : 0);
  const unsigned row = i + p * rows.live[0];
  const bool live = i < rows.live[p];
  const auto* words = live ? payload(j, p, i) : nullptr;
  const unsigned f = live ? at<Header>(j.headers)[row].cycle_flags >> 31 : 0;
  uint64_t a[LANES];
  const auto& layout = j.pad.parts[p];
  const auto& writer = layout.ports[layout.writer];
  if (live) input(a, words, layout, f);
#pragma unroll
  for (unsigned k = 0; k < LANES; ++k)
    transpose(r.extent, group, t, k, live ? a[k] : 0, tile);
#pragma unroll
  for (unsigned k = 0; k < LANES; ++k) {
    a[k] = live ? at<uint64_t>(j.s12)[row * LANES + k] : j.pad.middle[k];
    transpose(r.extent, group + g.stored, t, k, a[k], tile);
  }
  if (live && writer.writes < LANES) rounds(a, 12);
  F128 weight = zero();
  if (live) {
    const unsigned lo = (j.bits[p] + 1) / 2;
    const F128* eq = windows + 8192 * p;
    weight = f128_mul(eq[i & ((1u << lo)-1)], eq[4096 + (i >> lo)]);
  }
  F128* partial = r.partials + 54 * (group % stripes(r)) + 27 * (mixed(j) ? p : 0);
  for (unsigned k = 0; k < 27; ++k) {
    F128 value = zero();
    if (live && k < LANES) {
      const uint64_t out = k < writer.writes ?
          words[writer.old+k] ^ words[layout.delta+k] : a[k];
      value = f128_mul(weight, F128{out ^ j.pad.output[k], 0});
    } else if (live && k == 25 + f) value = weight;
#ifdef __CUDACC__
    const F128 sum = block_xor(value, scratch);
    if (!t) xor_atomic(partial + k, sum);
#else
    (void)scratch;
    partial[k] = f128_add(partial[k], value);
#endif
  }
}

BJK_LOCAL void top(Resident r, const Records& j) {
  const unsigned low_bits = r.y_vars + 3 - mixed(j);
  auto* eval = at<F128>(j.evaluations);
  const unsigned fields = mixed(j) ? 54 : 27;
  for (unsigned i = tid(); i < fields; i += width()) {
    const unsigned p = mixed(j) ? i / 27 : unsigned(!j.bits[0]), k = i % 27;
    F128 sum = zero();
    for (unsigned s = 0; s < stripes(r); ++s)
      sum = f128_add(sum, r.partials[s * 54 + i]);
    if (k < LANES) {
      const F128 e = eq_entry(r.instance, j.bits[p], low_bits - j.bits[p], 0);
      sum = f128_add(F128{j.pad.output[k], 0}, f128_mul(e, sum));
    }
    eval[i] = sum;
    r.cursor->frame[2*i] = sum.lo;
    r.cursor->frame[2*i+1] = sum.hi;
  }
  sync();
  absorb(*r.duplex, r.cursor->frame, 2 * fields);
  if (mixed(j)) {
    r.nonces = at<uint16_t>(j.nonce);
    r.nonce_count = 2;
    vector_draw(r, j.difficulty[1], r.instance + low_bits, 1);
    if (block_failed(r.status)) return;
  }
  for (unsigned k = tid(); k < LANES; k += width())
    r.lanes[k] = mixed(j) ? fold_pair(eval[k],eval[27+k],r.instance[low_bits]) : eval[k];
  sync();
}
} // namespace bjk::k2::records
