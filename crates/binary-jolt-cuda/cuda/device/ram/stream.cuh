// The fragment replay writes the same ranked layout that the two RAM translation units read.
#ifdef DEVICE_TRACE_HOST_ONLY
#define BJG_RANKED
#else
#define BJG_RANKED __host__ __device__
#endif
namespace ranked {
enum Kind : uint32_t { Load = 1, Store, Short, Sponge, Bigint };
constexpr unsigned MaxStreams=16;

BJG_RANKED inline unsigned instruction(const uint32_t* rule) {
  return (rule[4]>>16) | (rule[5]&0xffff0000u);
}

BJG_RANKED inline bool valid_crossing(const uint32_t* rule) {
  const unsigned offset=rule[0]>>8, width=rule[5]>>16;
  return offset<8 && width<=8 && offset+width>8 && rule[7]<(rule[6]>>16) && rule[7]<128 &&
         (rule[4]&0xffff)==(rule[2]==Store ? 258u : 2u) && !((rule[5]|rule[6])&0xffff);
}

struct Changes {
  uint64_t lo, hi;
  BJG_RANKED bool matches(uint64_t a, uint64_t b) const { return a==lo && b==hi; }
};

// valid_crossing bounds both shifts before any reader computes a store.
BJG_RANKED inline Changes store_delta(const uint32_t* rule, uint64_t lo, uint64_t hi, uint64_t source) {
  const unsigned shift=8*(rule[0]>>8);
  const uint64_t mask=UINT64_MAX>>(64-8*(rule[5]>>16));
  return {(lo^(source<<shift))&(mask<<shift), (hi^(source>>(64-shift)))&(mask>>(64-shift))};
}

template<class Header, class Word>
struct Stream {
  Header* headers;
  Word *payload, *changes;
  uint32_t start, live, kind;
  uint16_t stride, delta_width;
  uint32_t first_rule, rule_count;

  BJG_RANKED bool crossing() const { return kind <= Store; }
  BJG_RANKED unsigned category() const { return crossing() ? kind : 0; }
  BJG_RANKED unsigned old_count() const { return changes ? stride : stride - delta_width; }
  BJG_RANKED bool accepts(const uint32_t* rule, unsigned slot) const {
    unsigned words=0, writes=0;
    for (unsigned p=4;p<7;++p) {
      words += rule[p]&255;
      if (rule[p]&256) writes += rule[p]&255;
    }
    return rule[1]==slot && rule[2]==category() && writes==delta_width &&
           (crossing() ? valid_crossing(rule) : (rule[6]>>16)<64) &&
           (words==old_count() || (kind==Sponge && !(rule[5]&0xffff) && words<old_count()));
  }
};

// A declared empty partition keeps its rule range and owns no storage.
template<class Table>
BJG_RANKED bool valid(const Table& t, unsigned rules, unsigned cycles) {
  if (t.count>MaxStreams || t.groups>cycles || rules>128) return false;
  unsigned base=0, first=0;
  for (unsigned slot=0;slot<t.count;++slot) {
    const auto& s=t.streams[slot];
    const bool populated=s.live!=0;
    if (s.start!=base || s.live>t.groups-base || s.first_rule!=first ||
        !s.rule_count || s.rule_count>rules-first || s.kind<Load || s.kind>Bigint ||
        (!populated && s.kind!=Short && s.kind!=Sponge) ||
        bool(s.headers)!=populated || bool(s.payload)!=populated ||
        bool(s.changes)!=(populated && s.kind==Bigint) ||
        !s.stride || s.delta_width>s.stride || bool(s.delta_width)!=(s.kind!=Load) ||
        (s.crossing() && (s.old_count()!=2 || s.delta_width!=(s.kind==Store ? 2 : 0)))) return false;
    base+=s.live;
    first+=s.rule_count;
  }
  return base==t.groups && first==rules;
}
}  // namespace ranked
#undef BJG_RANKED
