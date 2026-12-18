// Explicit register and interpreter inputs for the bounded native test.
// Real proof dispatch supplies both providers from the shared driver.
namespace bjg::memory_joint::explicit_inputs {
extern "C" int binary_jolt_z_pack(const FlatBuild* rows, const IndexedPack* history,
                                  const F128* bit, void* stream) {
  const PortBuild build{*rows,*history};
  if (!bit || !valid_indexed_build(build) || !build.count) return cudaErrorInvalidValue;
  const unsigned tiles=(build.count+kBlockThreads-1)/kBlockThreads;
  return resident_ram(cudaStream_t(stream),pack_ports,tiles,build,tiles,multiplier(),bit);
}

extern "C" int binary_jolt_z_weights(const FlatBuild* rows, const IndexedPack* history,
                                     const F128* prefix, uint64_t fields, F128* reads,
                                     F128* table, F128* groups, void* stream) {
  const PortBuild build{*rows,*history};
  Access access{};
  access.scale=rows->lift+63;  // The fixture sets all six bit coordinates to one.
  access.prefix=prefix; access.fields=fields; access.reads=reads;
  virtual_reads<<<grid_for(build.count),kBlockThreads,0,cudaStream_t(stream)>>>(build,access,multiplier());
  if (auto status=cudaGetLastError()) return status;
  PortProject project{{rows->cycles,groups,rows->count,history->families.fault},
                      rows->rules,rows->occurrences,rows->writers,reads,rows->deltas,nullptr,nullptr};
  RamPointArgs point{};
  point.table=table; point.bits=rows->address_bits; point.lo_bits=3;
  return bjg_ram_ports_project(&project,&point,stream);
}

struct Transcript {
  F128 *points;
  F128 *messages;
  unsigned *next;
  unsigned long long* fault;
  unsigned count;
  F128* result;
  uint64_t epoch, attempt, mode;
  uint64_t* progress;
  const F128* read_protection;
  bool value, output;

  // A deterministic field transcript for the bounded interpreter fixture.
  // No challenge is stored until its preceding absorption has finished.
  __device__ F128 absorb(F128 word) const {
    auto& state=result[4];
    state=add(F128Mul{0}(state,F128{7,0}),add(word,F128{0xfeed,0}));
    return state;
  }
  __device__ F128 squeeze() const { return absorb({}); }
  template<class Grid>
  __device__ void comparison(Grid,unsigned position,const Comparison& c) const {
    if (global_thread() || !ok()) return;
    if (result[5].lo!=2*position || c.bits!=1) { reject(); return; }
    for (unsigned j=0;j<=c.bits;++j) c.point[j]=squeeze();
    ++result[5].lo;
  }
  template<class Grid>
  __device__ void absorb_target(Grid,unsigned position,F128 target) const {
    if (global_thread() || !ok()) return;
    if (result[5].lo!=2*position+1) { reject(); return; }
    absorb(target);
    ++result[5].lo;
  }
  template<class Grid>
  __device__ void finish_comparisons(Grid,unsigned n,const Access& access,unsigned bits) const {
    if (global_thread() || !ok()) return;
    if (n!=(access.crossing[0].scale ? 2u : 0u) || result[5].lo!=2*n) { reject(); return; }
    absorb(F128{0x5250,0});
    for (unsigned j=0;j<bits;++j) access.q[j]=squeeze();
    *access.gamma=squeeze();
    for (unsigned i=0;i<n;++i) *access.crossing[i].scale=squeeze();
    *access.scale=squeeze();
    if (mode==3) ++progress[2];
  }

  __device__ bool ok() const { return !atomicAdd(fault,0ull); }
  __device__ void reject() const { atomicOr(fault,1ull); }
  __device__ uint64_t generation() const { return epoch; }
  __device__ uint64_t invocation() const { return attempt; }
  __device__ unsigned cursor() const { return *next; }
  __device__ F128 draw(unsigned i) const { return points[i]; }
  __device__ F128 claim(unsigned) const { return {1,0}; }
  template<class Grid>
  __device__ void enter(Grid,unsigned first) {
    if (global_thread() || !ok()) return;
    if (cursor() || first!=2*count) { reject(); return; }
    if (value) {
      for (unsigned j=0;j<2;++j) result[313+j]=squeeze();
      result[315]=F128Mul{0}(result[313],*read_protection);
    }
    for (unsigned j=0;j<count;++j) absorb(claim(j));
    for (unsigned j=0;j<count;++j) points[j]=squeeze();
    *next=first;
  }
  template<class Grid>
  __device__ void finish(Grid,unsigned end) {
    if (global_thread() || !ok() || (value && mode==7)) return;
    const unsigned n=value ? 4 : 6+unsigned(output);
    if (cursor()+n!=end) { reject(); return; }
    for (unsigned j=0;j<n;++j) absorb(result[(value ? 72 : 52)+j]);
    *next=end;
  }
  template<class Grid>
  __device__ void round(Grid,unsigned op,unsigned squeeze_op,unsigned slot,const F128* wire,unsigned d) {
    if (global_thread() || !ok()) return;
    // Count the verifier grind slot. This field fixture only tests absorption and draw order.
    if (op!=cursor() || squeeze_op!=op+2 || slot<count || slot-count>=51) { reject(); return; }
    for (unsigned j=0;j<=d;++j) {
      messages[5*(slot-count)+j]=wire[j];
      absorb(wire[j]);
    }
    points[slot]=squeeze();
    if (mode==4 && value && slot==count+8) { reject(); return; }
    *next=squeeze_op+1;
  }
};

// The single nonzero register row is the all-ones index.
struct Registers {
  F128* product;
  unsigned degree_two;
  template<class Grid>
  __device__ void scan(Grid,unsigned local,F128* partials,Transcript& s) {
    if (threadIdx.x || !s.ok()) return;
    F128* out=partials+5*blockIdx.x;
    for (unsigned i=0;i<5;++i) out[i]={};
    if (!blockIdx.x) {
      if (!local) *product={1,0};
      out[degree_two ? (local<degree_two ? 2 : 3) : 4]=*product;
    }
  }
  template<class Grid>
  __device__ void bind(Grid,unsigned,unsigned draw,Transcript& s) {
    if (!global_thread() && s.ok()) *product=F128Mul{0}(*product,s.draw(draw));
  }
  template<class Grid>
  __device__ void extract(Grid,unsigned,Transcript&) {}
  template<class Grid>
  __device__ void terminal(Grid,const Member& m,const unsigned*,Transcript& s) {
    if (!global_thread() && s.ok()) {
      auto* dest=s.result+(s.value ? 72 : 52)+m.output_start;
      dest[0]=*product;
      for (unsigned j=1;j<m.output_count;++j) dest[j]={};
    }
  }
};

struct Inputs {
  HistoryView history;
  const F128* data;
  F128 *scratch,*result;
  uint64_t fields, mode;
};
static_assert(sizeof(Inputs)==sizeof(HistoryView)+40);

// Bound the scratch and transcript to the two declared Keccak partitions
// and, in the full fixture only, one crossing load and one crossing store.
inline bool bounded_history(const HistoryView& in) {
  const auto& families=in.pack.families;
  const auto* s=families.streams;
  if (in.log_t!=9 || !in.address || !in.initial || !in.image ||
      (families.count!=2 && families.count!=4) ||
      !families.valid(in.rules_count,512) || s[0].kind!=3 || s[1].kind!=4 ||
      bool(in.records)!=bool(families.groups) || bool(in.prefix)!=bool(in.prefix_fields) ||
      (families.groups && !in.prefix)) return false;
  if (families.count==4)
    return s[2].kind==1 && s[3].kind==2 && s[0].live==1 && s[1].live==1 &&
           s[2].live==1 && s[3].live==1 && in.occurrences==58 &&
           in.writers==31 && in.writer_groups==3;
  return !s[0].live && s[1].live<=1 &&
         in.occurrences==42*s[1].live && in.writers==25*s[1].live &&
         in.writer_groups==s[1].live;
}

extern "C" int bjg_ram_explicit(const Inputs* args,const Driver* rd,unsigned count,
                                const Driver* val,uint64_t* progress,void* queue) {
  if (!args || !rd || !count || !val || !progress || (args->history.bits!=8 && args->history.bits!=21) ||
      args->fields<2600000 || !args->scratch || !args->data || !args->result ||
      !bounded_history(args->history)) return cudaErrorInvalidValue;
  const auto& in=args->history;
  const auto& families=in.pack.families;
  auto stream=cudaStream_t(queue);
  if (!in.folds.valid(in.bits,in.log_t) || !rd->covers(in.bits,in.log_t)) return cudaErrorInvalidValue;
  // keep: (e) Full bit coverage alone does not bound the writes to the planned tables.
  auto bad=in.folds;
  bad.cycle[0].hi=bad.cycle_fields;
  if (bad.valid(in.bits,in.log_t)) return cudaErrorInvalidValue;
  bad=in.folds;
  bad.output[0].lo=bad.output_fields;
  if (bad.valid(in.bits,in.log_t)) return cudaErrorInvalidValue;
  bad=in.folds;
  auto& split=bad.halves[in.log_t];
  split[0]={0,0,0};
  split[1]={1,0,in.bits};
  if (bad.valid(in.bits,in.log_t)) return cudaErrorInvalidValue;
  const unsigned bits=in.bits, groups=1u<<(bits-rd->address_end), blocks=groups+1;
  const unsigned cap=blocks<64 ? blocks : 64;
  const bool output=bits==8;
  size_t used=0;
  bool overflow=false;
  auto take=[&](size_t n) {
    if (n>args->fields-used) { overflow=true; return args->scratch; }
    auto* ptr=args->scratch+used;
    used+=n;
    return ptr;
  };
  auto banks=[&](auto& table,unsigned rows) {
    for (auto& ptr:table.a) ptr=take(rows/2);
    for (auto& ptr:table.b) ptr=take(rows/4);
    table.scratch=take(kState+5);
  };
  auto addr=[&](size_t n) { return reinterpret_cast<uint64_t>(take(n)); };
  Providers<Registers> p{};
  auto& ram=p.ram;
  ram.folds=in.folds; ram.mul=multiplier();
  ram.bits=bits; ram.log_t=in.log_t; ram.families=families.count;
  banks(ram.cycle,512);
  banks(ram.value,512);
  ram.cycle.eq=ram.cycle_suffix=take(in.folds.cycle_fields);
  ram.cycle.source.entries=ram.value.entries=512;
  ram.cycle.source.point_bits=ram.value.point_bits=bits;
  ram.cycle.source.point_lo=ram.value.point_lo=in.folds.halves[in.log_t][0].bits;
  ram.cycle.source.kind=kCycle;
  ram.cycle.source.chunks=take((512+kChunk-1)/kChunk);
  ram.address_table=take(in.folds.point_fields);
  ram.value.suffix=ram.value_suffix=take(in.folds.value_fields);
  ram.register_lt=take(in.folds.value_fields);
  ram.value.weights=ram.weights=take(in.folds.point_fields);
  ram.project.history.groups=take(5ull*families.groups+1);
  ram.project.history.count=families.groups;
  ram.generation=in.generation;
  ram.invocation=in.invocation;
  ram.progress=progress;
  PortBuild b{};
  b.trace=in.trace; b.inc=in.inc; b.rd_pre=in.rd; b.rules=in.rules;
  b.count=families.groups; b.words=in.occurrences; b.writes=in.writers; b.rules_count=in.rules_count;
  b.log_t=9; b.address_bits=bits; b.writer_groups=in.writer_groups; b.indexed=in.pack;
  b.lift=take(64); b.cycles=reinterpret_cast<unsigned*>(take(b.count+1));
  if (b.count) {
    b.occurrences=reinterpret_cast<unsigned*>(take((b.words+1)/2));
    b.writers=reinterpret_cast<unsigned*>(take((b.writes+3)/4));
    b.deltas=take(b.writes); b.blocks=take(1); b.seen=reinterpret_cast<uint64_t*>(take(b.count+1));
  }
  b.records=in.records;
  ram.project.address=in.address;
  auto* r=args->result;
  const auto* d=args->data;
  Access access{};
  if (families.count==4) {
    access.crossing[0]={r+6,r+10,r+1,1};
    access.crossing[1]={r+8,r+11,r+3,1};
  }
  access.q=r+14; access.gamma=r+13;
  access.bit=d+160; access.prefix=in.prefix; access.scale=r+12; access.fields=in.prefix_fields;
  access.reads=b.words ? take(b.words) : nullptr;
  auto& phase=p.phase;
  auto& a=phase.args;
  phase.raw={uint64_t(in.old),uint64_t(in.inc),uint64_t(r),uint64_t(b.records),
             b.cycles,b.occurrences,b.writers,b.indexed.families};
  const unsigned entries=512+b.words+b.writes;
  for (unsigned i=0;i<3;++i) a.p[i]=addr((entries+1)/2);
  a.p[3]=addr(2); a.p[4]=addr(2*blocks); a.p[5]=addr(groups+1);
  a.p[6]=addr(1024ull*blocks); a.p[7]=uint64_t(in.initial);
  a.p[8]=uint64_t(d+256); a.p[9]=uint64_t(d+192);
  a.p[10]=addr(4096); a.p[11]=addr(2); a.p[12]=addr(4096); a.p[13]=uint64_t(b.lift);
  a.p[14]=addr(32*cap); a.p[23]=uint64_t(b.trace);
  a.n[0]=512; a.n[1]=1; a.n[2]=blocks; a.n[3]=groups; a.n[4]=256;
  a.n[5]=1024ull*blocks; a.n[6]=32*cap;
  a.x[1]=rd->address_end; a.x[5]=4; a.x[9]=cap; a.x[24]=bits; a.x[31]=1;
  a.ports={uint64_t(b.cycles),uint64_t(b.occurrences),uint64_t(access.reads),
           uint64_t(b.writers),uint64_t(b.deltas),uint64_t(access.q),entries,b.count,b.words,b.writes,{}};
  phase.controls.phase_eq=reinterpret_cast<F128*>(a.p[10]);
  a.x[19]=2048; a.x[20]=2;
  phase.controls.protection=phase.controls.phase_eq+a.x[19];
  phase.controls.q=ram.project.q=access.q;
  phase.controls.gamma=ram.gamma=access.gamma;
  phase.controls.ranges=ram.ranges=d+170;
  phase.controls.ranges_count=ram.range_count=1;
  phase.controls.address_eq=reinterpret_cast<F128*>(a.p[12]);
  phase.controls.binds=reinterpret_cast<F128*>(a.p[11]);
  phase.controls.address_bits=bits;
  ram.cycle.source.words=reinterpret_cast<const F128*>(b.trace);
  ram.cycle.source.extra=d+256;
  ram.cycle.point=d+80;
  ram.initial=in.initial; ram.initial_count=256; ram.dense=1; ram.lift=b.lift;
  ram.project.history.directory=b.cycles;
  ram.project.history.fault=b.indexed.families.fault;
  ram.project.rules=b.rules; ram.project.occurrences=b.occurrences;
  ram.project.writers=b.writers; ram.project.reads=access.reads; ram.project.deltas=b.deltas;
  if (output) {
    banks(ram.output,256);
    ram.output.eq=ram.output_suffix=take(in.folds.output_fields);
    ram.output.source.entries=256;
    ram.output.source.words=in.image;
    ram.output.source.extra=d+768;
    ram.output.source.start=0; ram.output.source.end=256;
    ram.output.point=d+96;
  }
  auto* partials=take(15*cap);
  if (overflow) return cudaErrorInvalidValue;
  auto* fault=reinterpret_cast<unsigned long long*>(r);
  auto* cursor=reinterpret_cast<unsigned*>(r+2);
  auto* states=reinterpret_cast<State*>(r+330);
  static_assert(sizeof(State)*2<=56*sizeof(F128));
  ram.outputs=r+52; ram.shares=r+60;
  p.registers={r+68,5};
  Transcript transcript{r+400,r+96,cursor,fault,rd->count,r,
                        in.generation^(args->mode==1),in.invocation^(args->mode==2),
                        args->mode,ram.progress,ram.cycle.scratch+kState+kPw,false,output};
  Run first{states,partials,15*cap};
  if (int e=read(stream,first,rd,count,b,access,p,transcript)) return e;
  if (args->mode==6) return cudaSuccess;
  ram.outputs=r+72; ram.shares=r+80;
  p.registers={r+88,0};
  Transcript next{r+450,r+256,cursor+1,fault,val->count,r,
                  in.generation,in.invocation,args->mode,ram.progress,transcript.read_protection,true,output};
  Run second{states+1,partials,15*cap};
  return value(stream,second,*val,rd[count-1],p,r+400+rd->count+bits,r+313,next);
}
} // namespace bjg::memory_joint::explicit_inputs
