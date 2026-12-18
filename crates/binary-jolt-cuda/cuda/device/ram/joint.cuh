// The member wire is c0,c2,...,cd,c1. One grid consumes an entire phase.
// Only the interpreter advances the transcript. Every method receiving a
// grid is collective, including on a failed generation.
namespace memory_joint {
struct Member {
  uint32_t provider, first, end, coefficient, output_start, output_count;
  __device__ bool active(unsigned j) const { return first<=j && j<end; }
};

struct Driver {
  Member members[3];
  uint8_t degrees[3][51], joint[51];
  uint32_t absorbs[51], squeezes[51], draws[51];
  uint32_t count, rounds, first, end, address_end, cursor, next;
  uint8_t passes, widths[3];

  __host__ __device__ bool covers(unsigned bits, unsigned log_t) const {
    if (first>=address_end || address_end>bits || address_end-first>10 ||
        rounds!=bits+log_t || end!=(address_end==bits ? rounds : address_end) ||
        (passes==0)!=(address_end==bits) || passes>sizeof(widths)) return false;
    unsigned covered=address_end;
    for (unsigned i=0;i<passes;++i) {
      if (!widths[i] || widths[i]>10) return false;
      covered+=widths[i];
    }
    return covered==bits;
  }
};
static_assert(sizeof(Driver)==920);

struct MemberState {
  F128 wire[5], weight;
  unsigned bound;
};

struct State {
  MemberState members[3];
  F128 wire[5];
  uint64_t generation, invocation;
  unsigned next, cursor, address_draws;
};

template<class Interpreter>
__device__ void advance(const Driver& d, unsigned j, State& s, Interpreter& schedule,
                        const F128Mul& mul) {
  const F128 previous=j ? schedule.draw(d.draws[j-1]) : F128{};
  for (unsigned i=0;i<d.count;++i) {
    const auto& member=d.members[i];
    auto& m=s.members[i];
    if (!j) m.weight=schedule.draw(member.coefficient);
    else if (j<=member.first) m.weight=wire::pad(mul,m.weight,previous);
    if (j<member.first) {
      m.wire[0]=m.wire[1]=mul(m.weight,schedule.claim(i));
    } else if (j>=member.end) {
      const F128 tail=wire::bind(mul,m.wire,d.degrees[i][j-1],previous);
      m.wire[0]=m.wire[1]=tail;
    }
  }
}

// Providers write unweighted contributions in disjoint CTA slots. Their
// local scan and bind methods must predicate memory work on schedule status.
template<class Providers, class Interpreter>
__global__ void driver(const __grid_constant__ Driver d, State* state, F128* partials,
                       Providers providers, Interpreter schedule, F128Mul mul) {
  const auto grid=cooperative_groups::this_grid();
  const bool leader=!global_thread();
  State& s=*state;
  const auto lease=providers.lease();
  const auto& history=providers.phase.raw.families;
  const bool value=providers.ram.value.trace!=nullptr;
  if (leader) {
    if (!d.first) {
      s={};
      s.generation=lease.generation;
      s.invocation=lease.invocation;
    }
    // Value may start only after the last Read driver has published every
    // address bind. The first driver of each relation initializes its own state.
    if ((!value && !d.covers(providers.ram.bits,providers.ram.log_t)) ||
        (!d.first && !providers.ram.folds.valid(providers.ram.bits,providers.ram.log_t)) ||
        history.failed() || s.generation!=lease.generation || s.invocation!=lease.invocation ||
        schedule.generation()!=lease.generation || schedule.invocation()!=lease.invocation ||
        s.next!=d.first || s.cursor!=d.cursor || (d.first && schedule.cursor()!=d.cursor) ||
        (value ? !providers.read_terminal.ready() || !lease.draws_ready(providers.ram.bits)
               : s.address_draws!=d.first || !lease.weights_ready(d.first)))
      schedule.reject();
  }
  grid.sync();
  if (!d.first) schedule.enter(grid,d.absorbs[0]);
  grid.sync();
  for (unsigned j=d.first;j<d.end;++j) {
    if (leader && schedule.ok()) {
      if (s.next!=j) schedule.reject();
      else advance(d,j,s,schedule,mul);
    }
    grid.sync();
    providers.controls(grid,j,schedule);
    grid.sync();
    for (unsigned i=0;i<d.count;++i) {
      const auto& member=d.members[i];
      if (!member.active(j)) continue;
      const unsigned local=j-member.first;
      if (leader && s.members[i].bound!=local) schedule.reject();
      grid.sync();
      providers.scan(grid,member.provider,local,partials+5ull*i*gridDim.x,schedule);
      grid.sync();
    }
    for (unsigned i=blockIdx.x;i<d.count;i+=gridDim.x) {
      if (!d.members[i].active(j)) continue;
      F128 sum[5]={};
      const unsigned degree=d.degrees[i][j];
      if (schedule.ok()) {
        for (unsigned k=threadIdx.x;k<gridDim.x;k+=blockDim.x) {
          const auto* row=partials+5ull*(i*gridDim.x+k);
          for (unsigned n=0;n<=degree;++n) sum[n]=add(sum[n],row[n]);
        }
      }
      block_reduce<5>(sum);
      if (!threadIdx.x) {
        auto& m=s.members[i];
        for (unsigned n=0;n<=degree;++n) m.wire[n]=mul(m.weight,sum[n]);
      }
      __syncthreads();
    }
    grid.sync();
    if (leader && schedule.ok()) {
      for (unsigned n=0;n<=d.joint[j];++n) s.wire[n]={};
      for (unsigned i=0;i<d.count;++i)
        for (unsigned k=0;k<=d.degrees[i][j];++k)
          wire::accumulate(s.wire,d.joint[j],s.members[i].wire,d.degrees[i][j],k);
    }
    grid.sync();
    schedule.round(grid,d.absorbs[j],d.squeezes[j],d.draws[j],s.wire,d.joint[j]);
    grid.sync();
    for (unsigned i=0;i<d.count;++i) {
      const auto& member=d.members[i];
      if (!member.active(j)) continue;
      providers.bind(grid,member.provider,j-member.first,d.draws[j],schedule);
      grid.sync();
      if (leader && schedule.ok()) {
        ++s.members[i].bound;
        if (!value && member.provider==1 && j<providers.ram.bits) {
          if (s.address_draws!=j) schedule.reject();
          else ++s.address_draws;
        }
      }
      grid.sync();
    }
    if (j+1==d.address_end) {
      providers.extract(grid,d.address_end,schedule);
      grid.sync();
      if (d.address_end<d.end) {
        providers.cycles(grid,schedule);
        grid.sync();
      }
    }
    for (unsigned i=0;i<d.count;++i) {
      const auto& member=d.members[i];
      if (j+1==member.end) {
        providers.terminal(grid,member,d.draws+member.first,schedule);
        grid.sync();
      }
    }
    if (leader && schedule.ok()) {
      s.next=j+1;
      s.cursor=d.squeezes[j]+1;
      if (s.cursor!=schedule.cursor()) schedule.reject();
    }
    grid.sync();
  }
  if (d.end==d.rounds) {
    schedule.finish(grid,d.next);
    grid.sync();
  }
  if (leader) {
    if (s.cursor!=d.squeezes[d.end-1]+1 || schedule.cursor()!=d.next || s.next!=d.end || s.address_draws!=d.address_end || history.failed() ||
        schedule.generation()!=lease.generation || schedule.invocation()!=lease.invocation)
      schedule.reject();
    if (!schedule.ok()) history.reject();
    else {
      s.cursor=d.next;
      if (!value) lease.progress[2]=s.address_draws;
      if (d.end==d.rounds) {
        auto* stamp=lease.progress+(value ? 8 : 6);
        stamp[1]=s.cursor;
        stamp[0]=s.invocation;
      }
    }
  }
  grid.sync();
}

template<class Providers, class Interpreter>
int launch(cudaStream_t stream, const Driver& d, State* state, F128* partials, size_t fields,
           Providers providers, Interpreter schedule) {
  if (!state || !partials || d.count<2 || d.count>3 || d.rounds>51 ||
      d.first>=d.end || d.end>d.rounds || d.next<=d.cursor ||
      fields<5*d.count) return cudaErrorInvalidValue;
  for (unsigned i=0;i<d.count;++i) {
    const auto& m=d.members[i];
    if (m.first>=m.end || m.end>d.rounds) return cudaErrorInvalidValue;
    for (unsigned j=d.first;j<d.end;++j) {
      const unsigned degree=d.degrees[i][j];
      if (!degree || degree>d.joint[j] || d.joint[j]>4 ||
          d.absorbs[j]>=d.squeezes[j] || (j && d.squeezes[j-1]>=d.absorbs[j]))
        return cudaErrorInvalidValue;
    }
  }
  const size_t capacity=fields/(5*d.count);
  const unsigned blocks=capacity<kMaxBlocks ? unsigned(capacity) : kMaxBlocks;
  return resident_ram_sized(stream,driver<Providers,Interpreter>,blocks,providers.shared_bytes(),d,state,partials,
                      providers,schedule,multiplier());
}
} // namespace memory_joint
