// keep: (c) Exercise the replay hooks against raw scout cursors and decoder output.
extern "C" unsigned binary_jolt_z_history_host(const uint32_t (*rows)[8], std::size_t nrows) {
  using namespace z_history;
  using ranked::Load, ranked::Store, ranked::Short, ranked::Sponge, ranked::Bigint;
#define Z_CHECK(test) do { if (!(test)) return __LINE__; } while (false)
  std::size_t used = 0;
  DeviceTraceGeometry g{};
  g.kr = 8; g.lowest = 4096; g.mode = DEVICE_TRACE_Z_MODE;
  Boundary l{}, r{};
  l.pc = 128; r.pc = 132; l.row = 1023; r.row = 1024; l.tape = 7; r.tape = 9;
  U tape[42]{}, posts[25]{}, payload[67]{}, changes[4]{}, face[4]{};
  uint32_t headers[4]{}, ranks[3] = {0,1,1}, rule[8] = {11 | (7 << 8),0,Store,0,258,8<<16,11<<16,10};
  Source src{{tape,7,1},{tape+1,8,1},{},{},l.row,1,0,ranks,rule,1,1};
  Outputs out{};
  out.groups = out.count = 1;
  out.streams[0] = {headers,payload,nullptr,0,1,Store,4,2,0,1};
  struct Single {
    unsigned thread_rank() const { return 0; }
    unsigned size() const { return 1; }
    void sync() const {}
  };
  auto cursor = [](const Source& source, const Outputs& outputs) {
    U status[4]{};
    return Cursor(Single{},source,outputs,status);
  };
  DeviceTraceReplay row{};
  U pc = l.pc, zero = 0, result = 0;
  Z_CHECK(!cursor(src,out).begin(0,l,r,1));
  // keep: (e) Empty declared Keccak streams retain their recipes but own no ranks.
  {
    Source empty = src;
    Boundary right = r;
    empty.tape = {nullptr,7,0}; empty.overflow = {}; right.tape = 7;
    uint32_t prefixes[4]{}, recipes[24]{};
    recipes[0] = 514; recipes[8] = 515; recipes[15] = 1; recipes[16] = 512; recipes[17] = 1; recipes[20] = 281;
    empty.prefixes = prefixes; empty.rules = recipes; empty.rule_count = 3;
    Outputs slots{};
    slots.count = 2;
    slots.streams[0] = {nullptr,nullptr,nullptr,0,0,Short,16,4,0,2};
    slots.streams[1] = {nullptr,nullptr,nullptr,0,0,Sponge,67,25,2,1};
    unsigned rank; const uint32_t* selected;
    auto missing = cursor(empty,slots);
    Z_CHECK(missing.begin(0,l,right) && missing.finish(right,right.pc,0,0,0));
    Z_CHECK(!missing.claim(0,514,0,rank,selected));
    slots.streams[0].kind = Bigint;
    Z_CHECK(!cursor(empty,slots).begin(0,l,right));
    slots.streams[0].kind = Short;
    slots.streams[0].headers = headers;
    Z_CHECK(!cursor(empty,slots).begin(0,l,right));
    slots.streams[0].headers = nullptr;
    prefixes[2] = 1; Z_CHECK(!cursor(empty,slots).begin(0,l,right)); prefixes[2] = 0;
    slots.streams[1] = {headers,payload,nullptr,0,1,Sponge,67,25,2,1};
    slots.groups = prefixes[3] = 1;
    auto c = cursor(empty,slots);
    Z_CHECK(c.begin(0,l,right));
    Z_CHECK(!c.finish(right,right.pc,0,0,0));
    Z_CHECK(c.claim(0,512,0,rank,selected) == &slots.streams[1] && !rank);
    Z_CHECK(c.finish(right,right.pc,0,0,0));
  }
  // keep: (b) A descending middle prefix must reject before either neighbor writes rank 1.
  {
    uint32_t prefix[4] = {0,2,1,3}, keys[6]{};
    U data[12]{}, status[4]{};
    Source parallel = src;
    parallel.origin = 0;
    parallel.fragments = 3;
    parallel.rows = 3072;
    parallel.prefixes = prefix;
    Outputs slots = out;
    slots.groups = slots.streams[0].live = 3;
    slots.streams[0].headers = keys;
    slots.streams[0].payload = data;
    Boundary first = l, next = r;
    first.row = 0;
    auto write = [&](unsigned lane) {
      Cursor worker(Single{},parallel,slots,status);
      first.row = 1024*lane;
      next.row = first.row + 1024;
      if (!worker.begin(lane,first,next)) return;
      unsigned rank; const uint32_t* selected;
      while (const auto* s = worker.claim(Store,rule[0]>>8,ranked::instruction(rule),rank,selected))
        s->payload[4*rank] = lane+1;
    };
    write(0); write(2);
    Z_CHECK(status[1] && !data[0] && !data[4] && !data[8]);
    status[1] = 0;
    prefix[2] = 2;
    write(0); write(2);
    Z_CHECK(!status[1] && data[0]==1 && data[4]==1 && data[8]==3);
  }
  ++r.x[31]; Z_CHECK(!cursor(src,out).begin(0,l,r)); --r.x[31];
  src.overflow.count = 0;
  Z_CHECK(!cursor(src,out).begin(0,l,r));
  src.overflow.count = 1;
  ++l.tape; Z_CHECK(!cursor(src,out).begin(0,l,r)); --l.tape;
  --r.tape; Z_CHECK(!cursor(src,out).begin(0,l,r)); ++r.tape;
  src.rows = 3; src.fragments = 2;
  Boundary end = r; end.row = 1026;
  Z_CHECK(cursor(src,out).begin(0,l,r) && cursor(src,out).begin(1,r,end));
  ++r.row;
  Z_CHECK(!cursor(src,out).begin(0,l,r) && !cursor(src,out).begin(1,r,end));
  --r.row; src.fragments = 1; src.rows = 1;
  ranks[1] = 0; Z_CHECK(!cursor(src,out).begin(0,l,r)); ranks[1] = 1;
  src.rows = 1025; r.row += 1024; Z_CHECK(!cursor(src,out).begin(0,l,r));
  src.rows = 1; r.row -= 1024;
  const U value = 0x0123456789abcdef;
  tape[0] = 0x0908070605040302; tape[1] = 0xfedcba9888888888;
  const unsigned widths[11]{2,2,4,4,8,2,4,8,2,4,8}, funct[11]{1,5,2,6,3,1,2,3,1,2,3};
  unsigned pair = 0;
  for (unsigned kind = 1; kind <= 11; ++kind) {
    const unsigned width = widths[kind-1], f = funct[kind-1];
    const bool store = kind > 8, discard = kind > 5 && !store;
    if (kind == 9) pair = 0;
    for (unsigned pos = 9-width; pos < 8; ++pos, ++pair) {
      Z_CHECK(used < nrows);
      std::memcpy(rule,rows[used++],sizeof(rule));
      Z_CHECK(rule[0] == (kind | (pos<<8)) && rule[2] == (store ? Store : Load) && rule[7] == pair);
      out.streams[0] = {headers,payload,nullptr,0,1,rule[2],uint16_t(store ? 4 : 2),uint16_t(store ? 2 : 0),0,1};
      const U base = g.lowest + pos;
      const auto d = decode<1>((store ? 0x00208023u : discard ? 0x8003u : 0x8103u) |
                              (f<<12),g.lowest,0,face);
      pc = l.pc; zero = l.zero = tape[0];
      auto c = cursor(src,out);
      auto visit = [&] {
        pc = l.pc; zero = l.zero;
        return c.begin(0,l,r) && c.scalar(r,g,d,0,0,base,store ? value : 0,0,base,
                                          store ? value : 0,pc,zero,result,row);
      };
      if (!pair) {
        rule[4] ^= 1u<<16; Z_CHECK(!visit()); rule[4] ^= 1u<<16;
        rule[6] = 0; Z_CHECK(!visit()); rule[6] = rows[used-1][6];
      }
      Z_CHECK(visit());
      U reference[2] = {tape[0],tape[1]}, loaded = 0;
      auto* bytes = reinterpret_cast<unsigned char*>(reference) + pos;
      std::memcpy(&loaded,bytes,width);
      if (width < 8 && f < 4) loaded = sx(loaded,width*8);
      if (store) std::memcpy(bytes,&value,width);
      r.zero = reference[0];
      Z_CHECK(c.finish(r,pc,zero,0,0) && !c.finish(r,pc,zero,1,0));
      Z_CHECK(headers[1] == pair<<25 && payload[0] == tape[0] && payload[1] == tape[1]);
      Z_CHECK(row.words[5] == (store || discard ? 0 : loaded));
      if (store) Z_CHECK((payload[2]^tape[0]) == reference[0] && (payload[3]^tape[1]) == reference[1]);
    }
  }
  l.zero = tape[0] = 0;
  PortRecord record{l.row,50,25};
  l.ports = 9; r.ports = 10; l.posts = 50;
  src.ports = {&record,9,1}; src.posts = {posts,50,25}; src.overflow = {};
  tape[1] = 0; posts[0] = 71; r.zero = 71;
  for (unsigned j = 0; j < 14; ++j) {
    const bool x = j >= 4, sponge = j < 2, inv = x && (j & 1);
    const U f = x ? j-4 : j;
    const unsigned old = sponge ? 25 + 17*j : inv ? 8 : 12;
    const unsigned stride = sponge ? 67 : x ? old : 16;
    record.post_count = sponge ? 25 : 4;
    r.posts = l.posts + record.post_count; r.tape = l.tape + old;
    src.posts.count = record.post_count;
    src.tape.count = old;
    Z_CHECK(used < nrows);
    std::memcpy(rule,rows[used++],sizeof(rule));
    Z_CHECK(rule[0] == (x ? 768 : 512) + f);
    out.streams[0] = {headers,payload,x ? changes : nullptr,0,1,x ? Bigint : sponge ? Sponge : Short,
                      uint16_t(stride),uint16_t(record.post_count),0,1};
    const U raw = (x ? 0xc400000bull + ((f/8)<<25) : 0xc200000bull) | ((f&7)<<12);
    Text t{l.pc,r.pc,l.pc,rule[0],0x0c0b0a,0,raw,1};
    pc = l.pc; zero = 0;
    auto c = cursor(src,out);
    auto visit = [&] { return c.begin(0,l,r) &&
        c.call(r,g,t,0,0,4096,4096,4096,pc,zero,row); };
    if (sponge) {
      ++l.ports; Z_CHECK(!cursor(src,out).begin(0,l,r)); --l.ports;
      --r.ports; Z_CHECK(!cursor(src,out).begin(0,l,r)); ++r.ports;
      ++l.posts; Z_CHECK(!cursor(src,out).begin(0,l,r)); --l.posts;
      --r.posts; Z_CHECK(!cursor(src,out).begin(0,l,r)); ++r.posts;
      record.post_count = 24; Z_CHECK(!visit());
      record.post_count = 26; Z_CHECK(!visit());
      record.post_count = 25;
    }
    t.raw ^= 1u<<7; Z_CHECK(!visit()); t.raw ^= 1u<<7;
    t.imm += U(1)<<32; Z_CHECK(!visit()); t.imm -= U(1)<<32;
    rule[4] ^= 256; Z_CHECK(!visit()); rule[4] ^= 256;
    payload[41] = 42;
    Z_CHECK(visit() && c.finish(r,pc,zero,0,0) && !row.words[5]);
    Z_CHECK(headers[0] == f<<26 && (x ? changes[0] : payload[sponge ? 42 : 12]) == 71);
    Z_CHECK(!sponge || !payload[41]);
  }
  Z_CHECK(used == nrows);
  uint32_t indices[4] = {0,1,2,2};
  U ram[4] = {7,8}, bits[16] = {0,32}, prev[4] = {0,63,64}, ft[4] = {0,0,132,136};
  Text text[2]{}; text[0].valid = text[1].valid = 1; text[0].fall = 132; text[1].fall = 136;
  Seams seams{indices,ram,bits,prev,ft,text,2,4,2,2,0,63};
  Z_CHECK(seams.check(0,1) && seams.check(1,2) && seams.check(2,4));
  ++ft[3]; Z_CHECK(!seams.check(2,4));
  --ft[3]; ++prev[2]; Z_CHECK(!seams.check(2,4)); --prev[2];
  Z_CHECK(seams.check(2,4));
  U pairs[]{1,1,2,1,3,1}, receipt[4]{}, count = 1;
  ScatterArgs a{};
  a.input.origin = 1023; a.input.rows = a.input.fragments = 2;
  a.seams = seams;
  a.outputs.count = a.outputs.groups = 1;
  a.outputs.streams[0] = {headers,payload,nullptr,0,1,Load,2,0,0,1};
  headers[0] = 1;
  a.completion = receipt; a.generation = 0; a.invocation = 19;
  a.patch_pairs = pairs; a.patch_count = &count; a.patch_capacity = 2;
  auto stamp = [&](bool ok = true) {
    std::memset(receipt,0,sizeof(receipt));
    commit(Single{},a,ok);
    return !receipt[1] && receipt[0] == a.generation &&
        receipt[2] == 0x5a32444f4e45ull && receipt[3] == a.invocation;
  };
  Z_CHECK(stamp());
  ++indices[3]; Z_CHECK(!stamp()); --indices[3];
  Z_CHECK(stamp());
  {
    U w[6][4];
    for (unsigned k = 0; k < 6; ++k) {
      for (unsigned r = 0; r < 4; ++r) w[k][r] = 0xdeadbeef00000000ull | (U(k) << 8) | r;
    }
    ReplayScatterControl ctrl{};
    for (unsigned k = 0; k < 6; ++k) ctrl.words[k] = w[k];
    const U final_zero = 0x123456789abcdef0ull;
    a.seams.pad_fall = 0x4000ull;
    Z_CHECK(write_suffix_words(Single{}, a, ctrl, final_zero));
    const U expected[6] = {0, 0, 0, final_zero, a.seams.pad_fall, 0};
    for (unsigned k = 0; k < 6; ++k) {
      Z_CHECK(w[k][0] == (0xdeadbeef00000000ull | (U(k) << 8)));
      Z_CHECK(w[k][1] == (0xdeadbeef00000000ull | (U(k) << 8) | 1));
      Z_CHECK(w[k][2] == expected[k] && w[k][3] == expected[k]);
    }
    ctrl.words[5] = nullptr;
    Z_CHECK(!write_suffix_words(Single{}, a, ctrl, final_zero));
    a.seams.pad_fall = 0;
  }
  commit(Single{},a,true);
  Z_CHECK(receipt[1]);
  Z_CHECK(!stamp(false) && !receipt[2]);
  ++prev[1]; Z_CHECK(!stamp()); --prev[1];
  ++ft[3]; Z_CHECK(!stamp()); --ft[3];
  // keep: (e) Check capacity, ordering, delayed slots, crossing keys and bounds before publication.
  count = 3; Z_CHECK(!stamp());
  count = 2; Z_CHECK(stamp());
  a.patch_pairs = nullptr; Z_CHECK(!stamp()); a.patch_pairs = pairs;
  const U rejected[]{0,1,6,7,9,32};
  for (U key : rejected) { pairs[2] = key; Z_CHECK(!stamp()); }
  count = 1; ++a.invocation; Z_CHECK(stamp());
#undef Z_CHECK
  return 0;
}
