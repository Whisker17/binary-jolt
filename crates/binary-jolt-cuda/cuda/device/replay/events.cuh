constexpr U DEVICE_TRACE_EVENTS_MODE = U(1) << 61;
constexpr U EVENT_SEEDED_SCRATCH = U(1) << 60;
constexpr U EVENT_ODD_SCRATCH = U(1) << 59;
constexpr U EVENT_DEFERRED_ERRORS = U(1) << 58;
constexpr U EVENT_CAPTURED_PAIRS = U(1) << 57;
constexpr U EVENT_SOURCE_ROWS = U(1) << 56;
constexpr U EVENT_PAIR_TAG = U(1) << 63;
constexpr U EVENT_CARRY_WORDS = 6;
constexpr U EVENT_STRADDLE_WORDS = 6;

#ifndef DEVICE_TRACE_HOST_ONLY
__host__ __device__
#endif
inline bool event_tracks_scratch(const DeviceTraceLaunch& a) {
  return (a.g.mode & DEVICE_TRACE_Z_MODE) && !(a.g.mode & EVENT_SEEDED_SCRATCH);
}
constexpr U EVENT_FORMS_WORDS = 1024;
constexpr U EVENT_CALL = U(1) << 6;
constexpr U EVENT_PLANE = U(1) << 2;
constexpr U EVENT_VALID = U(1) << 7;
constexpr U EVENT_PAD = U(1) << 8;
constexpr unsigned EVENT_GF_SHIFT = 9;
constexpr U EVENT_GF_MASK = 3;
constexpr unsigned EVENT_LANES_PER_BLOCK = 32;
constexpr unsigned EVENT_FIXUP_THREADS = 128;
constexpr unsigned EVENT_BATCH_OFFSET_BITS = 24;
constexpr U EVENT_BATCH_OFFSET_MASK = (U(1) << EVENT_BATCH_OFFSET_BITS) - 1;

// A window starts with its independently encoded boundary pair, then a
// table of word offsets. Each lane starts with the same pair format,
// followed by its memory pre-word count, pre-words and source-ordered events.
enum DeviceTraceEventLane {
  EVENT_ROW_START, EVENT_ROW_END, EVENT_SOURCE_START, EVENT_SOURCE_END,
  EVENT_PC_START, EVENT_PC_END, EVENT_RAM0_START, EVENT_RAM0_END,
  EVENT_NONCE_START, EVENT_NONCE_END, EVENT_REGISTERS_START,
  EVENT_REGISTERS_END = EVENT_REGISTERS_START + 31,
  EVENT_LOG_WORDS = EVENT_REGISTERS_END + 31, EVENT_LANE_WORDS,
};
static_assert(EVENT_LANE_WORDS == 73, "DeviceTrace event lane ABI");
constexpr U EVENT_WINDOW_WORDS = EVENT_LOG_WORDS;

struct DeviceTraceEventRegisters {
  U x[32], h[SLOTS];
  unsigned written;
  DEVICE_TRACE_FN U read(unsigned r) const { return r < 32 ? x[r] : h[hidden(r)]; }
  DEVICE_TRACE_FN U get(unsigned slot) const { return h[slot]; }
  DEVICE_TRACE_FN void set(unsigned slot, U value) { h[slot] = value; }
  DEVICE_TRACE_FN void write(unsigned r, U value, U row) {
    if (r < 32) {
      if (r) x[r] = value;
      return;
    }
    const unsigned k = hidden(r);
    h[k] = value;
    if (!((written >> k) & 1)) {
      h[SLOT_FIRST + k] = row;
      written |= 1u << k;
    }
  }
};

DEVICE_TRACE_FN const U* event_meta(const DeviceTraceLaunch& a, U index) {
  return reinterpret_cast<const U*>(a.code) + DEVICE_TRACE_FACT_META * index;
}

DEVICE_TRACE_FN U event_static(const DeviceTraceLaunch& a, U index) {
  return reinterpret_cast<const U*>(a.code)[DEVICE_TRACE_FACT_META * a.capacity + EVENT_FORMS_WORDS + index];
}

DEVICE_TRACE_FN const U* event_fetch(const DeviceTraceLaunch& a, U pc, U& index) {
  const U offset = pc - a.g.entry;
  index = offset / 4;
  if (pc < a.g.entry || (offset & 3) > 1 || index >= a.capacity) return nullptr;
  const U* meta = event_meta(a, index);
  return (meta[4] & EVENT_VALID) && meta[3] == pc ? meta : nullptr;
}

DEVICE_TRACE_FN DeviceTraceInstruction event_decode(const DeviceTraceLaunch& a, U index) {
  const uint32_t raw = uint32_t(event_static(a, index));
  U face[4]{};
  if (a.g.mode & DEVICE_TRACE_M_MODE) {
    if (a.g.mode & DEVICE_TRACE_Z_MODE) return decode<3>(raw, a.g.lowest, a.g.wrap_upper, face);
    return decode<2>(raw, a.g.lowest, a.g.wrap_upper, face);
  }
  if (a.g.mode & DEVICE_TRACE_Z_MODE) return decode<1>(raw, a.g.lowest, a.g.wrap_upper, face);
  return decode<0>(raw, a.g.lowest, a.g.wrap_upper, face);
}

DEVICE_TRACE_FN void event_write_row(const DeviceTraceLaunch& a, U i, const DeviceTraceRow& row) {
  write_row(a, i, row);
  if (!uint32_t(a.log_base)) return;
  const U index = row.digits & ((U(1) << a.g.kb) - 1);
  const U ramidx = (row.digits >> a.g.kb) & ((U(1) << a.g.kr) - 1);
  U bits[8]{};
  fact_indicators(bits, index, a.g, 0, unsigned(a.g.nb));
  fact_indicators(bits, ramidx, a.g, unsigned(a.g.nb), unsigned(a.g.nr));
  for (unsigned k = 0; k < 4; ++k) reinterpret_cast<U*>(a.bits)[4 * (a.g.T + i) + k] = bits[4 + k];
}

DEVICE_TRACE_FN void event_write_special(const DeviceTraceLaunch& a, U i, const DeviceTraceReplay& replay,
    U selector_digit, U ramidx) {
  DeviceTraceRow row{};
  for (unsigned k = 0; k < 6; ++k) row.words[k] = replay.words[k];
  row.digits = replay.index | (ramidx << a.g.kb) | (selector_digit << (a.g.kb + a.g.kr + 9));
  row.bits[0] = replay.words[5];
  indicators(row.bits, replay.index, a.g, 0, unsigned(a.g.nb));
  indicators(row.bits, ramidx, a.g, unsigned(a.g.nb), unsigned(a.g.nr));
  event_write_row(a, i, row);
}

DEVICE_TRACE_FN U event_memory_call(const DeviceTraceLaunch& a, const U* origin, U index, const U* values,
    U count, const DeviceTraceEventRegisters& s, U& i, U& pc, U& zero, U& nonce) {
  if (nonce == ~U(0)) return 9;
  const U previous = nonce++;
  const U return_pc = origin[1];
  pc = origin[2];
  event_write_special(a, i++, {{0, 0, previous, zero, pc, previous ^ nonce}, index, 0}, origin[5], 0);
  for (U lane = 1; lane < count; ++lane) {
    const U* meta = event_fetch(a, pc, index);
    if (!meta || !(meta[4] & EVENT_PLANE)) return 2;
    const U next_pc = lane + 1 == count ? return_pc : pc + 4;
    if ((lane + 1 == count ? meta[2] : meta[1]) != next_pc) return 9;
    const U reg = event_static(a, index);
    if (reg >= 32) return 2;
    const U base = s.x[reg], relative = base + meta[0];
    if ((relative & 7) || relative >= (U(8) << a.g.kr)) return 4;
    const U pre = *values++, post = *values++, ramidx = relative / 8;
    const bool store = meta[4] & 2;
    if ((!store && pre != post) || (!ramidx && pre != zero)) return 5;
    event_write_special(a, i++, {{base, nonce, 0, pre, next_pc, pre ^ post}, index, 0}, meta[5], ramidx);
    if (!ramidx) zero = post;
    pc = next_pc;
  }
  return 0;
}

struct DeviceTraceGfProduct {
  bjc::F128 product, result;
};

DEVICE_TRACE_FN DeviceTraceGfProduct event_gf_product(
    unsigned flavour, bjc::F128 x, bjc::F128 y, bjc::F128 dest) {
  const auto product = flavour == 3 ? bjc::f128_mul(dest, x) : bjc::f128_mul(x, y);
  return {product, flavour == 1 ? product : bjc::f128_add(product, flavour == 2 ? dest : y)};
}

DEVICE_TRACE_FN U event_gf(const DeviceTraceLaunch& a, const U* origin, U index,
    unsigned flavour, DeviceTraceEventRegisters& state, U& i, U& pc, U zero,
    const U* evidence) {
  const U code = event_static(a, index);
  const U regs = code >> 32;
  constexpr U EVEN_REGISTERS = 30 | (30 << 6) | (30 << 12);
  const unsigned r = unsigned(regs & 31), s = unsigned(regs >> 6 & 31), d = unsigned(regs >> 12 & 31);
  const uint32_t word = 0xc000000bu | (s << 20) | (r << 15) | ((flavour - 1) << 12) | (d << 7);
  if ((pc & 3) || origin[2] != pc || origin[1] != pc + 4 || origin[0] != 263 + 8 * (flavour - 1)
      || (regs & ~EVEN_REGISTERS) || !r || !s || !d || uint32_t(code) != word) return 2;
  const bjc::F128 x{state.x[r], state.x[r + 1]}, y{state.x[s], state.x[s + 1]},
                  dest{state.x[d], state.x[d + 1]};
  const auto result = event_gf_product(flavour, x, y, dest).result;
  if (a.g.mode & EVENT_SOURCE_ROWS) {
    if (evidence[1] != result.lo || evidence[2] != result.hi) return 5;
  } else if (a.g.mode & EVENT_CAPTURED_PAIRS) {
    if (evidence[1] != x.hi || evidence[2] != y.hi || evidence[3] != dest.hi
        || evidence[4] != result.hi) return 5;
  }
  pc = origin[1];
  event_write_special(a, i++, {{x.lo, y.lo, dest.lo, zero, pc, dest.lo ^ result.lo}, index, 0}, origin[5], 0);
  state.x[d] = result.lo;
  state.x[d + 1] = result.hi;
  return 0;
}

DEVICE_TRACE_FN U event_cl(const DeviceTraceLaunch& a, const U* meta, U index,
    U code, DeviceTraceEventRegisters& state, U& i, U& pc, U zero) {
  const unsigned flavour = unsigned(code >> 56);
  const unsigned r = unsigned((code >> 32) & 63), s = unsigned((code >> 38) & 63),
                 d = unsigned((code >> 44) & 63);
  const unsigned funct3 = flavour == 1 ? 1 : (flavour == 2 ? 3 : 2);
  const uint32_t raw = 0x0a000033u | (s << 20) | (r << 15) | (funct3 << 12) | (d << 7);
  if ((pc & 3) || flavour > 3 || r >= 32 || s >= 32 || d >= 32 || uint32_t(code) != raw
      || meta[0] != (d ? 12 + flavour : 0) || meta[1] != pc + 4 || meta[2] != pc) return 2;
  const U x = state.x[r], y = state.x[s], old = state.x[d];
  U result = 0;
  if (d) {
    if (flavour == 1) result = bjc::clmad_lo(x, y);
    else if (flavour == 2) result = bjc::clmad_hi(x, y);
    else result = (bjc::clmad_lo(x, y) >> 63) | (bjc::clmad_hi(x, y) << 1);
    state.x[d] = result;
  }
  pc = meta[1];
  event_write_special(a, i++, {{x, y, old, zero, pc, old ^ result}, index, 0}, meta[5], 0);
  return 0;
}

DEVICE_TRACE_FN bool event_same_boundary(const U* a, bool a_end, const U* b, bool b_end) {
  for (unsigned k = 0; k < EVENT_REGISTERS_START; k += 2)
    if (a[k + a_end] != b[k + b_end]) return false;
  a += a_end ? EVENT_REGISTERS_END : EVENT_REGISTERS_START;
  b += b_end ? EVENT_REGISTERS_END : EVENT_REGISTERS_START;
  for (unsigned k = 0; k < 31; ++k) if (a[k] != b[k]) return false;
  return true;
}

struct DeviceTraceEventWindow { const U* payload; U words, lanes, first, end; };

// On a batch launch, first counts windows, lanes is the uniform stride of
// their lane summaries.
DEVICE_TRACE_FN DeviceTraceEventWindow event_window(const DeviceTraceLaunch& a, U window) {
  const U* batch = reinterpret_cast<const U*>(a.payload);
  const U descriptor = batch[window];
  const U offset = descriptor & EVENT_BATCH_OFFSET_MASK;
  const U lanes = descriptor >> EVENT_BATCH_OFFSET_BITS & 255, first = descriptor >> 32;
  const U stop = window + 1 == a.first ? a.rows : batch[window + 1] & EVENT_BATCH_OFFSET_MASK;
  if (offset < a.first || offset > stop || stop > a.rows || !lanes || lanes > a.lanes
      || stop - offset < EVENT_WINDOW_WORDS + lanes) return {nullptr, 0, 1, 0, 0};
  const U* payload = batch + offset;
  const U end = payload[EVENT_ROW_END];
  if (end <= first || end > a.g.T) return {nullptr, 0, 1, 0, 0};
  if (window) {
    const U previous = batch[window - 1] & EVENT_BATCH_OFFSET_MASK;
    if (previous < a.first || previous + EVENT_WINDOW_WORDS > offset
        || !event_same_boundary(batch + previous, true, payload, false))
      return {nullptr, 0, 1, 0, 0};
  }
  return {payload, stop - offset, lanes, first, end};
}

DEVICE_TRACE_FN U event_lane(const DeviceTraceLaunch& a, const DeviceTraceEventWindow& window, U id, U slot) {
  if (!window.payload) return 10;
  if (id >= window.lanes) return 0;
  const U* payload = window.payload;
  const bool seeded = a.g.mode & EVENT_SEEDED_SCRATCH;
  const U header = EVENT_LANE_WORDS + 3 * seeded;
  const U table_end = EVENT_WINDOW_WORDS + window.lanes;
  const U* offsets = payload + EVENT_WINDOW_WORDS;
  if (offsets[0] != table_end || payload[EVENT_ROW_START] != window.first) return 10;
  const U start = offsets[id], stop = id + 1 < window.lanes ? offsets[id + 1] : window.words;
  if (start < table_end || stop > window.words || stop < start || stop - start < header) return 10;
  const U* lane = payload + start;
  if (lane[EVENT_ROW_START] < window.first || lane[EVENT_ROW_START] >= lane[EVENT_ROW_END]
      || lane[EVENT_ROW_END] > window.end || lane[EVENT_SOURCE_START] >= lane[EVENT_SOURCE_END]
      || (lane[EVENT_PC_START] & 3) || lane[EVENT_LOG_WORDS] > stop - start - header) return 10;
  if (id) {
    const U previous = offsets[id - 1];
    if (previous < table_end || previous > start || start - previous < header) return 10;
    if (!event_same_boundary(payload + previous, true, lane, false)) return 5;
  } else if (!event_same_boundary(payload, false, lane, false)) {
    return 5;
  }
  if (id + 1 == window.lanes && !event_same_boundary(lane, true, payload, true)) return 5;
  U i = lane[EVENT_ROW_START], cycle = lane[EVENT_SOURCE_START], pc = lane[EVENT_PC_START];
  U zero = lane[EVENT_RAM0_START], nonce = lane[EVENT_NONCE_START];
  const U end = lane[EVENT_ROW_END], cycle_end = lane[EVENT_SOURCE_END], log_words = lane[EVENT_LOG_WORDS];
  const U* log = lane + header;
  const U* event = log + log_words;
  const U* finish = payload + stop;
  DeviceTraceEventRegisters state{};
  for (unsigned k = 1; k < 32; ++k) state.x[k] = lane[EVENT_REGISTERS_START + k - 1];
  if (seeded) for (unsigned k = 0; k < 3; ++k) state.h[k] = lane[EVENT_LANE_WORDS + k];
  U lp = 0;
  while (cycle < cycle_end && i < end) {
    U index = 0;
    const U* meta = event_fetch(a, pc, index);
    if (!meta || (meta[4] & (EVENT_PLANE | EVENT_PAD))) return 1;
    if (event != finish && (finish - event < 2 || (event[0] & ~EVENT_PAIR_TAG) < cycle)) return 9;
    const bool has_event = event != finish && (event[0] & ~EVENT_PAIR_TAG) == cycle;
    const bool pair_event = has_event && (event[0] & EVENT_PAIR_TAG);
    const unsigned flavour = unsigned(meta[4] >> EVENT_GF_SHIFT & EVENT_GF_MASK);
    if (pair_event && !flavour) return 9;
    if (meta[4] & EVENT_CALL) {
      const U count = event_static(a, index);
      if (!has_event || event[1] != count || count < 2 || count > cycle_end - cycle || count > end - i
          || count - 1 > U(finish - event - 2) / 2) return 9;
      if (const U error = event_memory_call(a, meta, index, event + 2, count, state, i, pc, zero, nonce)) return error;
      event += 2 * count;
      cycle += count;
      continue;
    }
    if (flavour) {
      const unsigned words = (a.g.mode & EVENT_SOURCE_ROWS) ? 3 : (a.g.mode & EVENT_CAPTURED_PAIRS) ? 5 : 0;
      if (has_event != pair_event || pair_event != bool(words) || finish - event < words) return 9;
      if (const U error = event_gf(a, meta, index, flavour, state, i, pc, zero, event)) return error;
      event += words;
      ++cycle;
      continue;
    }
    const U code = event_static(a, index);
    if (code >> 56) {
      if (has_event) return 9;
      if (const U error = event_cl(a, meta, index, code, state, i, pc, zero)) return error;
      ++cycle;
      continue;
    }
    if (pc & 3) return 1;
    const DeviceTraceInstruction d = event_decode(a, index);
    const U operands = U(d.crs1) | (U(d.crs2) << 6) | (U(d.crd) << 12)
        | (U(d.rd ? m_class(d) : 0) << 18);
    if (!flag(d, 23) || flag(d, 24) || empty_m_violated(a.g, d) || selector(d) != meta[5] || d.ci + advice_code(d) != meta[0]
        || operands != code >> 32) return 2;
    const U address = state.x[d.rs1] + d.imm, relative = address - a.g.lowest;
    const U width = ((d.flags >> 8) & 127) / 8;
    const bool memory = flag(d, 0), straddle = memory && ((address & 7) + width > 8);
    const bool zicclsm = a.g.mode & DEVICE_TRACE_Z_MODE;
    if (has_event != straddle || (has_event && finish - event < 3)) return 9;
    if (memory && lp >= log_words) return 3;
    if (memory && (relative >= (U(8) << a.g.kr) - 8 * straddle
          || (!zicclsm && (address & (width - 1))))) return 4;
    const U old = memory ? log[lp] : 0;
    if (memory && relative / 8 == 0 && old != zero) return 5;
    U result = 0;
    DeviceTraceReplay replay = execute(d, state.x[d.rs1], state.x[d.rs2], state.x[d.crs1], state.x[d.crs2],
        state.x[d.crd], pc, zero, lp, old, index, result, a.g, straddle, straddle ? event[2] : 0);
    const DeviceTraceRow row = expand_row<true>(d, replay, a.g);
    if (zicclsm) {
      // SK-1 uses the committed low Pos indicators and the fetched line's mask,
      // independently of event placement, including when both families are empty.
      const U start = a.g.chunks[2 * (a.g.nb + a.g.nr)];
      const U pos = row.bits[start / 64] >> (start % 64);
      U parity = pos & ((meta[4] >> 16) & 127);
      parity ^= parity >> 4;
      parity ^= parity >> 2;
      parity ^= parity >> 1;
      const U control = ((parity & 1) ^ U(has_event)) << 3;
      if (control) return 9;
    }
    if (straddle) {
      // Compact lanes carry disjoint ordinal ranges. The source row may be
      // global, but the record pointer is local to the proof, including a resumed prefix.
      if (a.logs) {
        const U code = (meta[4] >> 12) & 15;
        if (!code || event[1] >= (a.log_base >> 32)) return 9;
        U* record = reinterpret_cast<U*>(a.logs) + EVENT_STRADDLE_WORDS * event[1];
        const U high = event[2], offset = relative & 7;
        const U shift = offset * 8, source = replay.words[2];
        record[0] = i | (code << 32) | (offset << 40);
        record[1] = relative >> 3;
        record[2] = old;
        record[3] = high;
        record[4] = flag(d, 1) ? (old ^ (source << shift)) & (d.wm << shift) : 0;
        record[5] = flag(d, 1) ? (high ^ (source >> (64 - shift))) & (d.wm >> (64 - shift)) : 0;
      } else if (event[1]) return 9;
      event += 3;
    }
    state.write(d.rd, result, i);
    event_write_row(a, i++, row);
    ++cycle;
  }
  if (i != end || cycle != cycle_end || pc != lane[EVENT_PC_END] || zero != lane[EVENT_RAM0_END]
      || nonce != lane[EVENT_NONCE_END]
      || lp != log_words || event != finish) return 5;
  for (unsigned k = 1; k < 32; ++k) if (state.x[k] != lane[EVENT_REGISTERS_END + k - 1]) return 5;
  if (event_tracks_scratch(a)) {
    U* summary = reinterpret_cast<U*>(a.status) + EVENT_CARRY_WORDS + SUMMARY_WORDS * slot;
    for (unsigned k = 0; k < 3; ++k) {
      summary[k] = state.h[SLOT_FIRST + k];
      summary[3 + k] = state.h[k];
    }
    summary[6] = state.written;
  }
  return 0;
}

// The deferred route may have queued consumers. Give a failed lane's
// assigned range defined rows while the sticky word invalidates the proof.
DEVICE_TRACE_FN void event_clear_lane(
    const DeviceTraceLaunch& a, const DeviceTraceEventWindow& window, U id) {
  if (!(a.g.mode & EVENT_DEFERRED_ERRORS) || !window.payload || id >= window.lanes) return;
  const U offset = window.payload[EVENT_WINDOW_WORDS + id];
  const U end = id + 1 < window.lanes
      ? window.payload[EVENT_WINDOW_WORDS + id + 1] : window.words;
  if (offset < EVENT_WINDOW_WORDS + window.lanes || end > window.words
      || offset > end || end - offset < EVENT_LANE_WORDS) return;
  const U* lane = window.payload + offset;
  const U first = lane[EVENT_ROW_START], last = lane[EVENT_ROW_END];
  if (first < window.first || last > window.end || first >= last) return;
  for (U i = first; i < last; ++i) event_write_row(a, i, DeviceTraceRow{});
}

DEVICE_TRACE_FN U* event_carry(const DeviceTraceLaunch& a, bool next = false) {
  return reinterpret_cast<U*>(a.status) + 3 * (bool(a.g.mode & EVENT_ODD_SCRATCH) != next);
}
DEVICE_TRACE_FN unsigned* event_failure(const DeviceTraceLaunch& a) {
  return reinterpret_cast<unsigned*>(a.C);
}

DEVICE_TRACE_FN DeviceTraceFixup event_fixup(const DeviceTraceLaunch& a, U window, U lanes) {
  return {a.status + sizeof(U) * (EVENT_CARRY_WORDS + SUMMARY_WORDS * window * a.lanes), 0, a.replay, a.bits, lanes, 0, a.g.T};
}

DEVICE_TRACE_FN U event_pad(const DeviceTraceLaunch& a, U i) {
  const U* payload = reinterpret_cast<const U*>(a.payload);
  if (a.rows < 2 || a.rows > 3 || a.first > a.g.T) return 10;
  U pc = payload[0], index = 0;
  if ((pc & 3) || !event_fetch(a, pc, index)) return 1;
  if (a.rows == 3) {
    pc = payload[2];
    const U* meta = event_fetch(a, pc, index);
    if (!meta || !(pc & 1) || !(meta[4] & EVENT_PAD) || meta[2] != pc) return 6;
  } else {
    const DeviceTraceInstruction d = event_decode(a, index);
    if (!flag(d, 24)) return 6;
  }
  if (i < a.g.T) {
    event_write_special(a, i, {{0, 0, 0, payload[1], pc, 0}, index, 0}, event_meta(a, index)[5], 0);
  }
  return 0;
}

static bool event_batch_valid(const DeviceTraceLaunch& a) {
  return a.lanes && a.lanes <= EVENT_FIXUP_THREADS && a.first && a.first <= 64 && a.rows >= a.first;
}

#ifdef DEVICE_TRACE_HOST_ONLY
static void event_fail(const DeviceTraceLaunch& a, U error) {
  *event_failure(a) |= 1u << error;
}

static void device_trace_events_host(const DeviceTraceLaunch& a) {
  if (!a.lanes) {
    for (U i = a.first; i < a.g.T || i == a.first; ++i) {
      if (const U error = event_pad(a, i)) {
        event_fail(a, error);
        if (!(a.g.mode & EVENT_DEFERRED_ERRORS)) return;
        if (i < a.g.T) event_write_row(a, i, DeviceTraceRow{});
      }
    }
    return;
  }
  if (!event_batch_valid(a)) {
    event_fail(a, 10);
    return;
  }
  for (U w = 0; w < a.first; ++w) {
    const auto window = event_window(a, w);
    for (U lane = 0; lane < window.lanes; ++lane) {
      if (const U error = event_lane(a, window, lane, w * a.lanes + lane)) {
        event_fail(a, error);
        event_clear_lane(a, window, lane);
      }
    }
  }
  if (*event_failure(a) || !event_tracks_scratch(a)) return;
  U* carry = event_carry(a);
  DeviceTraceHiddenWrites previous{7, {carry[0], carry[1], carry[2]}};
  for (U w = 0; w < a.first; ++w) {
    const auto fixup = event_fixup(a, w, event_window(a, w).lanes);
    for (U lane = 0; lane < fixup.lanes; ++lane) {
      fixup_patch(fixup, lane, previous);
      previous = fixup_combine(previous, fixup_lane(fixup, lane));
    }
  }
  U* next = event_carry(a, true);
  for (unsigned k = 0; k < 3; ++k) next[k] = previous.v[k];
}
#else
__device__ void event_fail(const DeviceTraceLaunch& a, U error) {
  atomicOr(event_failure(a), 1u << error);
}

// The host packer gives each lane a disjoint output range. Error
// detection may leave other lanes' writes in place in a failed proof.
__global__ void device_trace_events(DeviceTraceLaunch a, unsigned blocks_per_window) {
  const U w = blockIdx.x / blocks_per_window;
  const U lane = (blockIdx.x % blocks_per_window) * blockDim.x + threadIdx.x;
  if (lane >= a.lanes) return;
  const auto window = event_window(a, w);
  if (const U error = event_lane(a, window, lane, w * a.lanes + lane)) {
    event_fail(a, error);
    event_clear_lane(a, window, lane);
  }
}

__device__ DeviceTraceHiddenWrites* event_window_writes(const DeviceTraceLaunch& a) {
  return reinterpret_cast<DeviceTraceHiddenWrites*>(
      reinterpret_cast<U*>(a.status) + EVENT_CARRY_WORDS + SUMMARY_WORDS * a.first * a.lanes);
}

__global__ void device_trace_event_scratch_reduce(DeviceTraceLaunch a) {
  if (*event_failure(a)) return;
  constexpr unsigned WARPS = EVENT_FIXUP_THREADS / 32;
  __shared__ DeviceTraceHiddenWrites warps[WARPS];
  const unsigned rank = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const U window = blockIdx.x;
  const auto fixup = event_fixup(a, window, event_window(a, window).lanes);
  const auto lane = fixup_warp_scan(fixup_lane(fixup, threadIdx.x), rank);
  if (rank == 31) warps[warp] = lane;
  __syncthreads();
  if (warp == 0) {
    const auto total = fixup_warp_scan(rank < WARPS ? warps[rank] : DeviceTraceHiddenWrites{}, rank);
    if (rank == WARPS - 1) event_window_writes(a)[window] = total;
  }
}

// A ROM row's first write to a hidden register uses the old value
// from preceding lanes. Window totals let every CTA patch in parallel.
__global__ void device_trace_event_scratch_patch(DeviceTraceLaunch a) {
  if (*event_failure(a)) return;
  constexpr unsigned WARPS = EVENT_FIXUP_THREADS / 32;
  __shared__ DeviceTraceHiddenWrites warps[WARPS], before;
  const unsigned rank = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const U window = blockIdx.x;
  const auto* writes = event_window_writes(a);
  const auto preceding = fixup_warp_scan(
      U(threadIdx.x) < window ? writes[threadIdx.x] : DeviceTraceHiddenWrites{}, rank);
  if (rank == 31) warps[warp] = preceding;
  __syncthreads();
  if (!threadIdx.x) {
    const U* scratch = event_carry(a);
    before = {7, {scratch[0], scratch[1], scratch[2]}};
    for (unsigned k = 0; k < WARPS; ++k) before = fixup_combine(before, warps[k]);
    if (window + 1 == a.first) {
      const auto total = fixup_combine(before, writes[window]);
      U* next = event_carry(a, true);
      for (unsigned k = 0; k < 3; ++k) next[k] = total.v[k];
    }
  }
  __syncthreads();
  const auto fixup = event_fixup(a, window, event_window(a, window).lanes);
  const auto lane = fixup_warp_scan(fixup_lane(fixup, threadIdx.x), rank);
  if (rank == 31) warps[warp] = lane;
  __syncthreads();
  if (!warp) {
    const auto total = fixup_warp_scan(rank < WARPS ? warps[rank] : DeviceTraceHiddenWrites{}, rank);
    const auto prior = fixup_combine(before, fixup_exclusive(total, rank));
    if (rank < WARPS) warps[rank] = prior;
  }
  __syncthreads();
  fixup_patch(fixup, threadIdx.x, fixup_combine(warps[warp], fixup_exclusive(lane, rank)));
}

__global__ void device_trace_event_padding(DeviceTraceLaunch a) {
  const U i = a.first + U(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < a.g.T || i == a.first) {
    if (const U error = event_pad(a, i)) {
      if (i == a.first) event_fail(a, error);
      if (i < a.g.T && (a.g.mode & EVENT_DEFERRED_ERRORS)) event_write_row(a, i, DeviceTraceRow{});
    }
  }
}
static int launch_device_trace_events(U stream, const DeviceTraceLaunch& a) {
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (!a.lanes) {
    const U blocks = a.first < a.g.T ? (a.g.T - a.first + 127) / 128 : 1;
    device_trace_event_padding<<<unsigned(blocks), 128, 0, s>>>(a);
    return int(cudaGetLastError());
  }
  if (!event_batch_valid(a)) return int(cudaErrorInvalidValue);
  const unsigned blocks_per_window = unsigned((a.lanes + EVENT_LANES_PER_BLOCK - 1) / EVENT_LANES_PER_BLOCK);
  const unsigned blocks = unsigned(a.first) * blocks_per_window;
  device_trace_events<<<blocks, EVENT_LANES_PER_BLOCK, 0, s>>>(a, blocks_per_window);
  cudaError_t error = cudaGetLastError();
  if (error != cudaSuccess || !event_tracks_scratch(a)) return int(error);
  device_trace_event_scratch_reduce<<<unsigned(a.first), EVENT_FIXUP_THREADS, 0, s>>>(a);
  error = cudaGetLastError();
  if (error != cudaSuccess) return int(error);
  device_trace_event_scratch_patch<<<unsigned(a.first), EVENT_FIXUP_THREADS, 0, s>>>(a);
  return int(cudaGetLastError());
}
#endif

// Binary ranks are a pair of u32s. Even the sum of the per-fragment
// maxima fits in one lane of the packed scan, so there is no cross carry.
namespace binary_fragment {
constexpr unsigned Threads = 256;
constexpr U Cl = U(1) << 32;
struct Boundary {
  U x[32], pc, row, tape, zero, ports, posts, gf, cl;
};
static_assert(sizeof(Boundary) == 320, "converted source checkpoint and metadata");

struct Ranks {
  const Boundary* points;
  U* bases;
  U* sums;
  U* heads;
  U* directory;
  U* compact;
  U* delta;
  unsigned* failure;
  U origin, rows, cycles, lanes, live, limit;
  DEVICE_TRACE_FN void fail(unsigned bit) const {
#ifdef DEVICE_TRACE_HOST_ONLY
    *failure |= bit;
#else
    atomicOr(failure, bit);
#endif
  }
  DEVICE_TRACE_FN bool bounds(unsigned lane) const {
    const auto& l = points[lane];
    const auto& r = points[lane + 1];
    const U n = r.row - l.row;
    if (l.row < origin || r.row <= l.row || r.row - origin > rows ||
        (!lane && l.row != origin) || (lane + 1 == lanes && r.row - origin != rows) ||
        n > limit || ((l.pc | r.pc) & 3) || r.tape < l.tape || r.ports < l.ports ||
        r.posts < l.posts || l.gf > n || l.cl > n - l.gf) {
      fail(1);
      return false;
    }
    return true;
  }
  DEVICE_TRACE_FN U count(unsigned lane) const {
    const auto& l = points[lane];
    return bounds(lane) ? l.gf | (l.cl << 32) : 0;
  }
  DEVICE_TRACE_FN U end(unsigned lane) const {
    return lane + 1 == lanes ? live : bases[lane + 1];
  }
};
struct Text {
  U pc, fall, target, imm, registers, mode, raw, valid;
  DEVICE_TRACE_FN bool discard() const {
    const unsigned funct = raw >> 12 & 7;
    return (raw & 0xfe000fffu) == 0x0a000033u && funct >= 1 && funct <= 3;
  }
};
struct Execution {
  Ranks ranks;
  const DeviceTraceInstruction* decoded;
  const Text* text_rows;
  const U* tape;
  U* words[8];
  uint32_t* indices;
  U *ram, *original, *summaries;
  U dense, text, tape_start, tape_words;
  DeviceTraceGeometry g;

  DEVICE_TRACE_FN bool slot(U pc, U index) const {
    if (pc < g.entry || (pc & 3) || index >= text) return false;
    return text_rows[index].valid == 1 && text_rows[index].pc == pc && flag(decoded[index],23);
  }
  DEVICE_TRACE_FN void summary(U lane, U pc, U tape_position, U zero, U rank) const {
    U* out = summaries + 4 * lane;
    out[0] = pc; out[1] = tape_position; out[2] = zero; out[3] = rank;
  }
};
static_assert(sizeof(Text) == 64 && sizeof(Ranks) == 112 && sizeof(Execution) == 720, "binary replay ABI");

#ifdef DEVICE_TRACE_HOST_ONLY
extern "C" bool binary_jolt_fragment_decode(const Text* rows, U* out, size_t count,
    const DeviceTraceGeometry* g) {
  for (size_t i = 0; i < count; ++i) {
    const Text& t = rows[i];
    DeviceTraceInstruction d{};
    if (t.valid && (t.mode || t.discard())) {
      d.rs1 = d.crs1 = (t.raw >> 15) & 31;
      d.rs2 = d.crs2 = (t.raw >> 20) & 31;
      d.rd = d.crd = (t.raw >> 7) & 31;
      d.ci = t.imm;
      d.flags = 1u << 23;
    } else if (t.valid) {
      U face[4]{};
      d = decode<0>(unsigned(t.raw),g->lowest,g->wrap_upper,face);
      if (!flag(d,23)) return false;
    }
    std::memcpy(out + 8*i, &d, sizeof(d));
  }
  return true;
}
#endif

DEVICE_TRACE_FN U population(U masks) {
#ifdef DEVICE_TRACE_HOST_ONLY
  return __builtin_popcount(unsigned(masks)) + Cl * __builtin_popcount(unsigned(masks >> 32));
#else
  return __popc(unsigned(masks)) + Cl * __popc(unsigned(masks >> 32));
#endif
}

// One cursor per active replay lane. The first partial tile belongs
// to the preceding fragment. S4 joins it after the replay barrier.
struct Cursor {
  U rank, stop, mask;
  unsigned lane;
  template<bool Isolated = false>
  DEVICE_TRACE_FN bool visit(const Ranks& a, U cycle, unsigned kind) {
    if constexpr (Isolated) {
      if (!(cycle & 31)) a.directory[2 * (cycle / 32) + 1] = rank;
    }
    if (kind == 1 || kind == 4) {
      const unsigned shift = kind == 1 ? 0 : 32;
      if (unsigned(rank >> shift) >= unsigned(stop >> shift)) return false;
      mask |= U(1) << (shift + (cycle & 31));
      rank += U(1) << shift;
    }
    if ((cycle & 31) == 31 || cycle + 1 == a.points[lane + 1].row - a.origin) {
      if ((cycle & ~U(31)) < a.points[lane].row - a.origin) a.heads[lane] = mask;
      else a.directory[2 * (cycle / 32)] = mask;
      mask = 0;
    }
    return true;
  }
  DEVICE_TRACE_FN bool pair(const Ranks& a, unsigned flavour, unsigned r, unsigned s,
      unsigned d, U* x, U& inc) const {
    if (unsigned(rank) >= unsigned(stop) || unsigned(rank) >= unsigned(a.live) ||
        !r || !s || !d || ((r | s | d) & 1) || (r | s | d) >= 32 || flavour > 2) return false;
    const bjc::F128 left{x[r],x[r+1]}, right{x[s],x[s+1]}, old{x[d],x[d+1]};
    const auto p = event_gf_product(flavour + 1, left, right, old);
    const U i = unsigned(rank), n = unsigned(a.live);
    a.compact[i] = left.hi;
    a.compact[n+i] = right.hi;
    a.compact[2*n+i] = old.hi;
    a.compact[3*n+i] = p.product.lo;
    a.compact[4*n+i] = p.product.hi;
    a.delta[i] = old.hi ^ p.result.hi;
    inc = old.lo ^ p.result.lo;
    x[d] = p.result.lo;
    x[d+1] = p.result.hi;
    return true;
  }
};

// Isolated replay uses the same scalar execution and GF hooks as the
// event producer. Stage A supplies its own instruction fetch and port cursors.
DEVICE_TRACE_FN bool replay(const Execution& a, unsigned lane) {
  const auto& b = a.ranks;
  const auto& l = b.points[lane];
  const auto& r = b.points[lane+1];
  if (!b.live && (!b.bounds(lane) || l.gf || l.cl)) return false;
  if (l.tape < a.tape_start || r.tape - a.tape_start > a.tape_words ||
      l.ports != r.ports || l.posts != r.posts) return false;
  U x[32]{};
  for (unsigned k = 1; k < 32; ++k) x[k] = l.x[k-1];
  U pc = l.pc, zero = l.zero, tape = l.tape;
  Cursor cursor{b.live ? b.bases[lane] : 0, b.live ? b.end(lane) : 0, 0, lane};
  if (!lane) a.summary(0,pc,tape,zero,cursor.rank);
  for (U cycle = l.row - b.origin; cycle < r.row - b.origin; ++cycle) {
    const U index = (pc - a.g.entry) / 4;
    if (!a.slot(pc,index)) return false;
    const auto& t = a.text_rows[index];
    const auto& d = a.decoded[index];
    const unsigned kind = t.mode & 255, op = (t.mode >> 8) & 3;
    if (flag(d,24) || empty_m_violated(a.g,d) || t.fall != pc + 4 || t.imm != d.ci ||
        t.target != (kind ? pc : pc_plus_imm(d,pc,pc+d.ci)) ||
        t.registers != (U(d.crs1) | U(d.crs2) << 8 | U(d.crd) << 16)) return false;
    const bool memory = flag(d,0);
    U word = 0;
    if (memory) {
      const U address = x[d.rs1] + d.imm;
      const U width = ((d.flags >> 8) & 127) / 8;
      if (!width || (address & (width - 1)) || (address & 7) + width > 8 ||
          address - a.g.lowest >= (U(8) << a.g.kr)) return false;
      word = (address - a.g.lowest) >> 3;
    }
    U old = 0;
    if (a.dense || memory) {
      if (tape >= r.tape) return false;
      old = a.tape[tape-a.tape_start];
      if (!word && old != zero) return false;
      if (!memory) ++tape;
    }

    DeviceTraceReplay row{};
    if (kind || t.discard()) {
      const unsigned rd = d.rd, rs1 = d.rs1, rs2 = d.rs2;
      row.index = index;
      row.words[0] = x[rs1]; row.words[1] = x[rs2]; row.words[2] = x[rd]; row.words[3] = zero;
      if (kind == 1) {
        if (!cursor.pair(b,op,rs1,rs2,rd,x,row.words[5])) return false;
      } else if (kind == 4 && op < 3 && rd) {
        const U lo = bjc::clmad_lo(x[rs1], x[rs2]);
        const U hi = bjc::clmad_hi(x[rs1], x[rs2]);
        x[rd] = op == 0 ? lo : op == 1 ? hi : ((hi << 1) | (lo >> 63));
        row.words[5] = row.words[2] ^ x[rd];
      } else if (!t.discard() || kind) return false;
      pc = t.fall;
      row.words[4] = pc;
    } else {
      U result;
      row = execute(d,x[d.rs1],x[d.rs2],x[d.crs1],x[d.crs2],x[d.crd],pc,zero,tape,old,index,result,a.g);
      if (d.rd) x[d.rd] = result;
    }
    if (b.live ? !cursor.visit<true>(b, cycle, kind) : kind != 0) return false;
    const auto expanded = expand_row<false>(d,row,a.g);
    for (unsigned j = 0; j < 6; ++j) a.words[j][cycle] = row.words[j];
    // Shift the writes, including across lane boundaries, without a predecessor pass.
    if (!cycle) a.words[6][cycle] = 0;
    if (cycle < 2) a.words[7][cycle] = 0;
    if (cycle + 1 < b.rows) a.words[6][cycle+1] = (word << 3) ^ ((expanded.digits >> (a.g.kb + a.g.kr)) & 7);
    if (cycle + 2 < b.rows) a.words[7][cycle+2] = t.fall;
    a.indices[cycle] = uint32_t(index);
    a.ram[cycle] = word | (U(flag(d,1)) << 63);
    for (unsigned j = 0; j < 4; ++j) a.original[4*cycle+j] = expanded.bits[j];
  }
  if (cursor.rank != cursor.stop || pc != r.pc || !a.slot(pc,(pc-a.g.entry)/4) ||
      zero != r.zero || tape != r.tape || x[0] || l.x[31] != r.x[31]) return false;
  for (unsigned k = 1; k < 32; ++k) if (x[k] != r.x[k-1]) return false;
  a.summary(lane+1,pc,tape,zero,cursor.rank);
  return true;
}

// Only the first fragment in a tile writes the joined mask. All later
// fragments starting there supplied their disjoint head in the replay.
template<bool Isolated = false>
DEVICE_TRACE_FN void finish(const Ranks& a, unsigned lane, unsigned offset) {
  const U begin = a.points[lane].row - a.origin;
  const U end = a.points[lane+1].row - a.origin;
  const U first = (begin + 31) / 32, last = (end + 31) / 32;
  const U head = (begin & 31) ? population(a.heads[lane]) : 0;
  U base = a.bases[lane] + head;
#ifdef DEVICE_TRACE_HOST_ONLY
  for (U tile = first; tile < last; ++tile) {
    U own = a.directory[2*tile];
    U count = population(own);
#else
  U tile = first + offset;
  U own = tile < last ? a.directory[2*tile] : 0;
  U count = population(own);
  U prefix = count;
  for (unsigned i = 1; i < 32; i <<= 1) {
    const U earlier = __shfl_up_sync(0xffffffff, prefix, i);
    if (offset >= i) prefix += earlier;
  }
  const U total = __shfl_sync(0xffffffff, prefix, 31);
  base += prefix - count;
  for (; tile < last; tile += 32) {
#endif
    if (tile + 1 == last && (end & 31)) {
      for (U next = lane + 1; next < a.lanes &&
          (a.points[next].row - a.origin) / 32 == tile; ++next) {
        const U part = a.heads[next];
        if (a.bases[next] != base + population(own) || (own & part)) a.fail(4);
        own |= part;
      }
      a.directory[2*tile] = own;
    }
    if (unsigned(own) & unsigned(own >> 32)) a.fail(4);
    if constexpr (Isolated) {
      if (a.directory[2*tile + 1] != base) a.fail(4);
    } else {
      a.directory[2*tile + 1] = base;
    }
    base += count;
    if (tile + 1 == last && base != a.end(lane)) a.fail(4);
#ifndef DEVICE_TRACE_HOST_ONLY
    if (tile + 32 < last) {
      base = a.bases[lane] + head + total;
      own = a.directory[2*(tile+32)];
      count = population(own);
    }
#endif
  }
  if (first == last && offset == 0 && base != a.end(lane)) a.fail(4);
}
DEVICE_TRACE_FN void empty_tile(const Ranks& a, U i) {
  if (i >= (a.rows+31)/32 && i < (a.cycles+31)/32) {
    a.directory[2*i] = 0;
    a.directory[2*i+1] = a.live;
  }
}
#ifdef DEVICE_TRACE_HOST_ONLY
extern "C" void binary_jolt_fragment_host(const Execution* input) {
  const auto& a = input->ranks;
  if (!a.live) {
    for (unsigned i = 0; i < a.lanes; ++i) if (!replay(*input,i)) a.fail(8);
    return;
  }
  U total = 0;
  for (unsigned i = 0; i < a.lanes; ++i) {
    a.bases[i] = total;
    total += a.count(i);
  }
  if (total != a.live) a.fail(2);
  if (*a.failure) return;
  for (unsigned i = 0; i < a.lanes; ++i) if (!replay(*input,i)) a.fail(8);
  if (*a.failure) return;
  for (unsigned i = 0; i < a.lanes; ++i) finish<true>(a,i,0);
  for (U i = (a.rows+31)/32; i < (a.cycles+31)/32; ++i) empty_tile(a,i);
}
#else
template<unsigned N>
__device__ __forceinline__ U scan(U value) {
  __shared__ U totals[N/32];
  const unsigned pos = threadIdx.x % 32, warp = threadIdx.x / 32;
  U sum = value;
#pragma unroll
  for (unsigned i = 1; i < 32; i <<= 1) {
    const U earlier = __shfl_up_sync(0xffffffff, sum, i);
    if (pos >= i) sum += earlier;
  }
  if (pos == 31) totals[warp] = sum;
  __syncthreads();
  if (!warp) {
    U partial = pos < N/32 ? totals[pos] : 0;
#pragma unroll
    for (unsigned i = 1; i < N/32; i <<= 1) {
      const U earlier = __shfl_up_sync(0xffffffff, partial, i);
      if (pos >= i) partial += earlier;
    }
    if (pos < N/32) totals[pos] = partial;
  }
  __syncthreads();
  return sum - value + (warp ? totals[warp-1] : 0);
}
__global__ void local_scan(Ranks a) {
  const unsigned i = blockIdx.x * Threads + threadIdx.x;
  const U count = i < a.lanes ? a.count(i) : 0;
  const U base = scan<Threads>(count);
  if (i < a.lanes) a.bases[i] = base;
  if (threadIdx.x == Threads - 1) a.sums[blockIdx.x] = base + count;
}
__global__ void block_scan(Ranks a, unsigned blocks) {
  const unsigned i = threadIdx.x;
  const U sum = i < blocks ? a.sums[i] : 0;
  const U prefix = scan<512>(sum);
  if (i < blocks) a.sums[i] = prefix;
  if (i == 511 && prefix + sum != a.live) a.fail(2);
}
__global__ void propagate(Ranks a) {
  const unsigned i = blockIdx.x * Threads + threadIdx.x;
  if (i < a.lanes) a.bases[i] += a.sums[blockIdx.x];
}
__global__ void isolated(Execution input) {
  const unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
  if (lane < input.ranks.lanes && !(atomicAdd(input.ranks.failure,0u) & 3) && !replay(input,lane))
    input.ranks.fail(8);
}
__global__ void directory(Ranks a) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (__shfl_sync(0xffffffff,threadIdx.x%32 == 0 ? atomicAdd(a.failure,0u) : 0,0) & 11) return;
  if (i / 32 < a.lanes) finish<true>(a,i/32,i%32);
  empty_tile(a,i + (a.rows+31)/32);
}
extern "C" int binary_jolt_fragment_launch(unsigned ordinal, U stream, const Execution* input, unsigned phase) {
  auto status = cudaSetDevice(ordinal);
  if (status != cudaSuccess) return int(status);
  const auto s = reinterpret_cast<cudaStream_t>(stream);
  const auto& a = input->ranks;
  const unsigned blocks = (a.lanes + Threads-1)/Threads;
  switch (phase) {
    case 0: local_scan<<<blocks,Threads,0,s>>>(a); break;
    case 1: block_scan<<<1,512,0,s>>>(a,blocks); break;
    case 2: propagate<<<blocks,Threads,0,s>>>(a); break;
    case 3: isolated<<<(a.lanes+63)/64,64,0,s>>>(*input); break;
    case 4: {
      const U empty = (a.cycles+31)/32 - (a.rows+31)/32;
      const U jobs = empty > a.lanes*32 ? empty : a.lanes*32;
      directory<<<(jobs+Threads-1)/Threads,Threads,0,s>>>(a);
      break;
    }
    default: return int(cudaErrorInvalidValue);
  }
  return int(cudaGetLastError());
}
#endif
}  // namespace binary_fragment

#include "events/history.cuh"
#include "events/replay_scatter.cuh"
#ifdef BJK_TEST_UTILS
#include "events/mixed.cuh"
#endif
#ifdef DEVICE_TRACE_HOST_ONLY
#include "events/history_tests.cuh"
#endif
