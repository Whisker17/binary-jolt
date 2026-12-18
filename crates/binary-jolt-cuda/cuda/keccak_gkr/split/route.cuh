// Included inside bjk::k2::split. Each descriptor refers to an immutable
// point in Receipt so that neither the extent nor the GKR cursor is needed
// by the consumers after native tail node 6.
BJK_LOCAL void append(Resident r, const F128* values, unsigned n) {
  // The outer transcript appends F128 directly. Native Keccak GKR field
  // messages include a word-count prefix that is absent here.
  for (unsigned i = tid(); i < n; i += width()) {
    r.cursor->frame[2 * i] = values[i].lo;
    r.cursor->frame[2 * i + 1] = values[i].hi;
  }
  sync();
  absorb(*r.duplex, r.cursor->frame, 2 * n);
}

BJK_LOCAL F128 complement(F128 x) { return f128_add(x, local::one()); }

BJK_LOCAL void flags(Receipt& out, unsigned part, unsigned point, const F128* pair) {
  for (unsigned f = 0; f < 2; ++f)
    out.tensor[out.tensors++] = {part, 1 + f, point, out.bits[part], pair[f]};
}

BJK_LOCAL void route(Resident r, Job job, const Tables& lut, const Padding& pad,
                     const F128* sums, Receipt& out) {
  const auto& state = *r.state;
  const unsigned n = r.y_vars + 3;
  const bool both = job.bits[0] && job.bits[1];
  const unsigned low = n - unsigned(both);
  const auto* eval = at<const F128>(job.evaluations);
  out.fields = out.weights = out.tensors = out.registered = 0;
  out.endpoints = 2;
  out.n = n;
  for (unsigned i = 0; i < 2; ++i) out.bits[i] = job.bits[i];
  const F128* points[] = {state.middle_point, state.input_point, state.output_point};
  for (unsigned p = 0; p < 3; ++p) {
    for (unsigned i = 0; i < n + (p == 2 ? 11 : 12); ++i) out.point[p][i] = points[p][i];
    for (unsigned i = 0; i < 32; ++i) out.lanes[p][i] = lut.lane[p][i];
  }
  for (unsigned p = 0; p < 2; ++p) {
    const auto* point = points[p];
    F128Accumulator dead;
    for (unsigned j = 0; j < LANES; ++j) dead.add(lut.lane[p][j], lut.word(p, pad.middle[j]));
    const auto padding = dead.reduce();
    F128 input = zero(), checkpoint = zero(), correction = zero();
    const unsigned joint = out.fields++;
    unsigned corner = 0;
    for (unsigned part = 0; part < 2; ++part) {
      const unsigned k = job.bits[part];
      if (!k) continue;
      const F128 top = eq_entry(point, low, n - low, corner);
      const F128 ext = eq_entry(point, k, low - k, 0);
      const F128 factor = f128_mul(top, ext);
      const auto* local = sums + 8 * part + 3 * p;
      input = f128_add(input, f128_mul(factor, local[0]));
      const F128 value = f128_add(local[1], f128_mul(complement(local[2]), padding));
      out.proof[out.fields++] = value;
      checkpoint = f128_add(checkpoint, f128_mul(top, fold_pair(padding, value, ext)));
      if (!part) {
        const auto* pair = p ? sums + 6 : eval + LANES;
        for (unsigned f = 0; f < 2; ++f) {
          F128 init = zero();
          for (unsigned j = 0; j < LANES; ++j)
            if (pad.parts[part].init[f][j]) init = f128_add(init, f128_mul(lut.lane[p][j], lut.word(p, pad.parts[part].init[f][j])));
          correction = f128_add(correction, f128_mul(factor, f128_mul(pair[f], init)));
        }
        if (p) flags(out, part, p, pair);
      }
      out.tensor[out.tensors++] = {part, 0, p, k, value};
      for (const auto& port : pad.parts[part].ports)
        for (unsigned j = 0; j < port.reads; ++j)
          out.weight[out.weights++] = {part, port.offset + j, p, p,
                                       f128_mul(factor, lut.lane[p][port.first + j])};
      ++corner;
    }
    out.proof[joint] = input;
    out.value[p] = f128_add(input, correction);
    local::check_sum(r, fold_pair(input, checkpoint, point[n + 5]),
                     p ? state.input_value : state.middle_value);
  }
  if (job.bits[0])
    for (unsigned f = 0; f < 2; ++f) out.proof[out.fields++] = sums[6 + f];
  const auto* output = points[2];
  const auto scale = eq_entry(output, n + 5, 6, 0);
  for (unsigned part = 0; part < 2; ++part) {
    const unsigned k = job.bits[part];
    if (!k) continue;
    const auto endpoint = out.endpoints++;
    const auto* values = eval + 27 * (endpoint - 2);
    const auto* pair = values + LANES;
    flags(out, part, 2, pair);
    const auto ext = eq_entry(output, k, low - k, 0);
    const auto padding = complement(f128_mul(ext, f128_add(pair[0], pair[1])));
    F128Accumulator sum;
    for (const auto& port : pad.parts[part].ports)
      for (unsigned j = 0; j < port.writes; ++j) {
        const auto word = f128_add(values[j], f128_mul(padding, F128{pad.output[j], 0}));
        sum.add(lut.lane[2][j], word);
        out.weight[out.weights++] = {part, port.offset + j, endpoint, 2,
                                     f128_mul(ext, lut.lane[2][j])};
      }
    out.value[endpoint] = f128_mul(scale, sum.reduce());
  }
}

BJK_LOCAL void combine(Resident r, Job job) {
  auto& out = *at<Receipt>(job.receipt);
  if (!tid() && r.progress && !*r.status) {
    const auto& p = *r.progress;
    const auto& i = out.stamp;
    if (!fresh(p,r.invocation) || p.phase != Pending ||
        p.vector != job.vector || p.nonce != job.nonce ||
        i.revision != p.id.revision || i.proof != p.id.proof || i.cut != p.id.cut || i.generation != p.id.generation ||
        i.history_token != p.id.history_token || i.live[0] != p.id.live[0] ||
        i.live[1] != p.id.live[1]) *r.status = invalid;
  }
  if (!tid() && !*r.status &&
      (out.registered || out.bits[0] != job.bits[0] || out.bits[1] != job.bits[1] ||
       out.n != r.y_vars + 3 || out.endpoints != 2 + unsigned(job.bits[0] != 0) +
       unsigned(job.bits[1] != 0) ||
       out.weights != job.weights || out.tensors != job.tensors))
    *r.status = 0x4b000031;
  sync();
  if (*r.status) return;
  if (!tid()) out.gather[0] = out.gather[1] = zero();
  for (unsigned e = 0; e < out.endpoints; ++e) {
    const auto coefficient = squeeze(*r.duplex);
    if (!tid()) {
      out.coefficient[e] = coefficient;
      auto& value = out.gather[e >= 2];
      value = f128_add(value, f128_mul(coefficient, out.value[e]));
      if (r.progress) ++r.progress->gathers[e >= 2];
    }
    sync();
  }
  for (unsigned i = tid(); i < out.weights; i += width()) {
    const Weight& w = out.weight[i];
    out.scaled[i] = f128_mul(w.factor, out.coefficient[w.endpoint]);
  }
  sync();
  if (!tid()) {
    out.registered = 1;
    if (r.progress) {
      r.progress->phase = Registered;
    }
  }
}
