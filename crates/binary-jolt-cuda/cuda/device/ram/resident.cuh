// The common driver owns the draws. The three RAM providers share one
// address lease, one occurrence directory and the validated image.
#include "../../ram/scan.cuh"

extern "C" int bjg_ram_resident_stage(const grouped_ram::AddressStage*, uint32_t, void*,
                                      grouped_ram::PhaseLease);

namespace bjg::memory_joint {
using grouped_ram::AddressStage;

struct HistoryView {
  IndexedPack pack;
  const uint32_t* rules;
  const uint64_t *trace,*old,*inc,*rd;
  const F128 *initial,*image,*prefix;
  F128* address;
  uint64_t* records;
  uint64_t prefix_fields, generation, invocation;
  unsigned rules_count,bits,log_t,occurrences,writers,writer_groups;
  FoldPlan folds;
};
static_assert(sizeof(HistoryView)==2568);

struct Comparison {
  F128 *point, *scale, *target;
  unsigned bits;
};

struct Access {
  Comparison crossing[2];
  const F128 *prefix, *bit;
  F128 *scale, *q, *gamma;
  uint64_t fields;
  F128* reads;
};

__global__ void pack_entries(const __grid_constant__ PortBuild build,
                             const __grid_constant__ AddressStage phase, Access access,
                             F128Mul mul, grouped_ram::PhaseLease lease) {
  if (!global_thread()) lease.begin();
  const auto grid=cooperative_groups::this_grid();
  if (global_thread()<2 && access.crossing[global_thread()].target)
    *access.crossing[global_thread()].target={};
  pack_rows(build,(build.count+kBlockThreads-1)/kBlockThreads,mul,access.bit);
  grid.sync();
  const auto& a=phase.args;
  const bool failed=phase.raw.families.failed();
  grid.sync();
  if (failed) {
    for (uint64_t i=global_thread();i<a.ports.entries;i+=grid_stride()) grouped_ram::u(a,0)[i]=0;
    if (!global_thread()) grouped_ram::reject_history(a,phase.raw);
  } else {
    grouped_ram::occupied_entries(a,phase.raw);
  }
}

// Comparison phases follow the verifier's family order. The next point is
// unavailable until every block has contributed to the preceding target.
template<class Interpreter>
__global__ void comparisons(const __grid_constant__ PortBuild build, Access access,
                            Interpreter schedule, F128Mul mul, grouped_ram::PhaseLease lease) {
  const auto grid=cooperative_groups::this_grid();
  const auto& streams=build.indexed.families;
  if (!global_thread() && (streams.failed() || schedule.generation()!=lease.generation ||
                           schedule.invocation()!=lease.invocation)) schedule.reject();
  grid.sync();
  unsigned position=0;
  for (unsigned slot=0;slot<streams.count;++slot) {
    const auto& family=streams.at(slot);
    if (!family.crossing()) continue;
    const auto& c=access.crossing[family.kind-1];
    schedule.comparison(grid,position,c);
    grid.sync();
    F128 sum[1]={};
    for (uint64_t rank=global_thread();rank<family.live;rank+=grid_stride()) {
      if (!schedule.ok() || streams.failed()) break;
      const unsigned tile=family.cycle(rank)>>8;
      const unsigned i=build.indexed.bases[tile]+build.indexed.local[family.start+rank];
      if (i>=build.count || unsigned(build.records[i])!=rank || (build.records[i]>>48)!=slot) {
        streams.reject();
        break;
      }
      const auto* row=build.cycles+4ull*i;
      const auto* rule=build.rules+8ull*row[3];
      if (c.bits!=rule[3]+1 || rule[1]!=slot || rule[2]!=family.kind) {
        streams.reject();
        break;
      }
      crossing_weights(mul,c.point,c.bits,unsigned(rank),c.point[c.bits],[&](unsigned lane,F128 w) {
        sum[0]=add(sum[0],mul(w,lift(build.lift,family.old(rank,lane))));
        access.reads[row[1]+lane]=w;
      });
    }
    block_reduce<1>(sum);
    if (!threadIdx.x) port_add(c.target,sum[0]);
    grid.sync();
    if (!global_thread() && streams.failed()) schedule.reject();
    grid.sync();
    schedule.absorb_target(grid,position,*c.target);
    grid.sync();
    ++position;
  }
  schedule.finish_comparisons(grid,position,access,build.address_bits);
  grid.sync();
  if (!global_thread() && !schedule.ok()) streams.reject();
}

__global__ void virtual_reads(const __grid_constant__ PortBuild build, Access access, F128Mul mul) {
  for (uint64_t i=global_thread();i<build.count;i+=grid_stride()) {
    const auto& streams=build.indexed.families;
    if (streams.failed()) break;
    const auto* row=build.cycles+4*i;
    const auto* rule=build.rules+8ull*row[3];
    if (rule[2]) {
      const F128 fold=*access.crossing[rule[2]-1].scale;
      for (unsigned lane=0;lane<2;++lane) {
        auto& weight=access.reads[row[1]+lane];
        weight=mul(weight,fold);
      }
      continue;
    }
    if (!access.prefix || !access.scale) { streams.reject(); break; }
    virtual_weights(mul,access.prefix,access.fields,*access.scale,rule,unsigned(build.records[i]),
                    access.reads+row[1],streams);
  }
}

template<class Registers>
struct Providers {
  RamProviders ram;
  AddressStage phase;
  Registers registers;
  ReadTerminal read_terminal;

  __host__ __device__ grouped_ram::PhaseLease lease() const {
    return {ram.progress,ram.generation,ram.invocation};
  }

  size_t shared_bytes() const {
    if (ram.value.trace) return 0;
    const size_t cells=size_t(1)<<phase.args.x[1];
    return cells*(sizeof(F128)*(phase.args.x[20]?2:1)+(phase.args.x[0]?0:8));
  }

  template<class Grid,class Interpreter>
  __device__ void controls(Grid grid,unsigned j,Interpreter& s) {
    if (ram.value.trace || j>=ram.bits) return;
    auto& ctrl=phase.controls;
    auto& a=phase.args;
    a.x[2]=ctrl.round=j;
    a.x[7]=ctrl.recent=unsigned(j!=ctrl.phase);
    a.x[8]=j/2;
    for (unsigned k=0;k<j;++k) ctrl.draws[k]=ram.project.address+k;
    if (ram.ready(grid,s)) address_controls(ctrl,ram.mul);
  }

  template<class Grid,class Interpreter>
  __device__ void scan(Grid grid,unsigned id,unsigned j,F128* partials,Interpreter& s) {
    if (id==2) return registers.scan(grid,j,partials,s);
    if (id==3 || ram.value.trace || j>=ram.bits) return ram.scan(grid,id,j,partials,s);
    // All warps of the CTA cooperatively walk the chronological checkpoints.
    extern __shared__ bjc::F128 cells[];
    if (!__syncthreads_or(!s.ok())) grouped_ram::scan_cta<true>(phase.args,phase.raw,cells);
    grid.sync();
    if (!ram.ready(grid,s)) return;
    if (!threadIdx.x) {
      const auto* raw=grouped_ram::f(phase.args,14)+32ull*blockIdx.x;
      F128 m[7];
      for (unsigned k=0;k<7;++k) m[k]={raw[k].lo,raw[k].hi};
      F128 prefix{1,0};
      if (phase.controls.q)
        for (unsigned k=0;k<j;++k)
          prefix=ram.mul(prefix,add({1,0},add(phase.controls.q[k],ram.project.address[k])));
      port_address_wire(ram.mul,m,prefix,partials+5ull*blockIdx.x);
    }
  }

  template<class Grid,class Interpreter>
  __device__ void bind(Grid grid,unsigned id,unsigned j,unsigned draw,Interpreter& s) {
    if (id==2) registers.bind(grid,j,draw,s);
    else ram.bind(grid,id,j,draw,s);
  }
  template<class Grid,class Interpreter>
  __device__ void extract(Grid grid,unsigned end,Interpreter& s) {
    registers.extract(grid,end,s);
  }
  template<class Grid,class Interpreter>
  __device__ void cycles(Grid grid,Interpreter& s) { ram.cycles(grid,s); }
  template<class Grid,class Interpreter>
  __device__ void terminal(Grid grid,const Member& m,const unsigned* draws,Interpreter& s) {
    if (m.provider==2) registers.terminal(grid,m,draws,s);
    else ram.terminal(grid,m,draws,s);
  }
};

struct Run {
  State *state;
  F128 *partials;
  size_t fields;
};

// Each address stage below dispatches exactly one physical grid. Phase
// descriptors never point at the previous driver's private parameter copy.
template<class Registers,class Interpreter>
int read(cudaStream_t stream, Run& run, const Driver* drivers, unsigned count,
         const PortBuild& build, Access access, Providers<Registers> p, Interpreter schedule) {
  const auto& ram=p.ram;
  const auto& raw=p.phase.raw;
  const auto& a=p.phase.args;
  if (!ram.progress || !ram.invocation || ram.project.history.fault!=raw.families.fault ||
      a.x[20]!=2*ram.range_count || p.phase.controls.ranges!=ram.ranges ||
      p.phase.controls.ranges_count!=ram.range_count ||
      (ram.range_count && (!ram.ranges || !p.phase.controls.phase_eq ||
          p.phase.controls.protection!=p.phase.controls.phase_eq+a.x[19])) ||
      !access.gamma || access.gamma!=ram.gamma || access.gamma!=p.phase.controls.gamma ||
      access.q!=ram.project.q || access.q!=p.phase.controls.q || uint64_t(access.q)!=a.ports.q)
    return cudaErrorInvalidValue;
  const auto& streams=build.indexed.families;
  if (!drivers || !access.bit || !ram.folds.valid(ram.bits,ram.log_t) || !count || count>ram.bits ||
      ram.value.trace || !ram.project.address || !raw.status || !raw.native_old ||
      !raw.native_inc || !valid_indexed_build(build) || streams.fault!=raw.families.fault ||
      streams.count!=raw.families.count || build.count!=raw.families.groups ||
      bool(access.q)!=declared_writer(streams) ||
      ram.families!=streams.count || !ram.shares || ram.project.history.count!=build.count ||
      (build.count && (!ram.project.history.groups || !access.reads)) ||
      a.n[0]!=(1ull<<build.log_t) || a.ports.entries!=a.n[0]+build.words+build.writes ||
      a.ports.occupied_cycles!=build.count || uint64_t(build.cycles)!=a.ports.cycles ||
      build.records!=reinterpret_cast<const uint64_t*>(raw.records) ||
      build.cycles!=raw.directory || build.occurrences!=raw.occurrences ||
      build.words!=a.ports.read_count || build.writes!=a.ports.writer_count ||
      build.address_bits!=ram.bits || build.log_t!=ram.log_t ||
      build.trace!=reinterpret_cast<const uint64_t*>(a.p[23]) ||
      access.reads!=reinterpret_cast<F128*>(a.ports.reads))
    return cudaErrorInvalidValue;
  unsigned seen=0;
  for (unsigned slot=0;slot<streams.count;++slot) {
    const auto& family=streams.streams[slot];
    if (family.kind>2) continue;
    if (!family.kind || (seen & (1u<<family.kind))) return cudaErrorInvalidValue;
    seen|=1u<<family.kind;
    const auto& c=access.crossing[family.kind-1];
    if (!c.point || !c.scale || !c.target || !c.bits || c.bits>27) return cudaErrorInvalidValue;
  }
  for (unsigned i=0;i<count;++i) {
    const auto& d=drivers[i];
    if (!d.covers(ram.bits,ram.log_t) || d.first!=(i ? drivers[i-1].address_end : 0) ||
        (i+1==count)!=(d.address_end==ram.bits)) return cudaErrorInvalidValue;
  }
  const auto lease=p.lease();
  const unsigned blocks=grid_for(a.ports.entries);
  if (int e=resident_ram(stream,pack_entries,blocks,build,p.phase,access,multiplier(),lease)) return e;
  if (int e=resident_ram(stream,comparisons<Interpreter>,grid_for(build.count),
                                    build,access,schedule,multiplier(),lease)) return e;
  virtual_reads<<<grid_for(build.count),kBlockThreads,0,stream>>>(build,access,multiplier());
  if (int e=cudaGetLastError()) return e;
  const AddressStage first=p.phase;
  for (unsigned i=0;i<count;++i) {
    p.phase=first;
    auto& stage=p.phase;
    auto& x=stage.args.x;
    const Driver& d=drivers[i];
    x[0]=x[2]=stage.controls.phase=stage.controls.round=d.first;
    x[1]=d.address_end-d.first;
    x[6]=d.first/2;
    x[21]=d.absorbs[d.first];
    for (unsigned j=0;j<d.first;++j) stage.controls.draws[j]=ram.project.address+j;
    x[30]=d.passes;
    unsigned shift=d.address_end;
    for (unsigned pass=0;pass<d.passes;++pass) {
      x[4]=shift;
      x[28]=d.widths[pass];
      shift+=d.widths[pass];
      x[29]=pass;
      for (unsigned k=1;k<=3;++k)
        if (int e=bjg_ram_resident_stage(&stage,k,stream,lease)) return e;
      auto& banks=stage.args.p;
      const auto tmp=banks[1]; banks[1]=banks[2]; banks[2]=tmp;
    }
    for (unsigned k=4;k<=6;++k)
      if (int e=bjg_ram_resident_stage(&stage,k,stream,lease)) return e;
    const size_t cap=5ull*d.count*x[9];
    if (int e=launch(stream,d,run.state,run.partials,
                                run.fields<cap?run.fields:cap,p,schedule)) return e;
  }
  return cudaSuccess;
}

template<class Registers,class Interpreter>
int value(cudaStream_t stream,Run& run,const Driver& d,const Driver& read_end,Providers<Registers> p,
          const F128* point,const F128* params,Interpreter schedule) {
  if (!p.ram.progress || !p.ram.invocation || !p.ram.project.history.fault ||
      p.ram.project.history.fault!=p.phase.raw.families.fault ||
      !p.ram.folds.valid(p.ram.bits,p.ram.log_t) ||
      !point || !params || d.first || d.end!=p.ram.log_t || d.address_end)
    return cudaErrorInvalidValue;
  p.read_terminal={p.ram.progress+6,p.ram.invocation,read_end.next};
  auto setup=value_setup(p.ram,point,params);
  if (int e=launch_value_setup(&setup,stream,p.ram.project.history.fault,p.read_terminal)) return e;
  return launch(stream,d,run.state,run.partials,run.fields,p,schedule);
}
} // namespace bjg::memory_joint

#ifdef BJK_TEST_UTILS
#include "explicit.cuh"
#endif
