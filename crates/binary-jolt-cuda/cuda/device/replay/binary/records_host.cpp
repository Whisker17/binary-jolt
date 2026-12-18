#include "records.cuh"

extern "C" void binary_jolt_binary_records_host(const bjc_binary_records::Args* a) {
  using namespace bjc_binary_records;
  if (a->phase == Prefix) {
    prefix(*a);
  } else if (a->phase == Count) {
    for (uint64_t tile = 0; tile < a->tiles; ++tile)
      bank(a->counts)[tile + 2] = count_tile(*a, tile);
  } else if (a->phase == Pack) {
    for (uint64_t tile = 0; tile < a->tiles; ++tile) pack_tile(*a, tile);
  } else {
    auto* bits = bank(a->bits);
    for (uint64_t call = 0; call < a->capacity; ++call) {
      encode(*a, call);
      scatter(*a, call, [bits](uint64_t word, uint64_t mask, uint64_t value) {
        bits[word] = (bits[word] & ~mask) | value;
      });
    }
  }
}

#include "pair.cuh"
#include "projection.cuh"

namespace bjc_projection {
// Serial instantiation of the packed replay, with the same alternating
// bank addresses, node formulas and compressed sender layout as the driver.
static void host_round(const View& v, unsigned round) {
  F128 sums[16][7]{};
  const F128 bound = prefix(v,round);
  for (unsigned pair=0; pair<v.pairs(round); ++pair) {
    F128 columns[100];
    for (unsigned side=0; side<2; ++side) {
      const unsigned row = 2*pair+side;
      if (round<=v.p.depth) {
        F128 raw[32][50];
        const unsigned count=1u<<round;
        for (unsigned i=0;i<count;++i)
          decode(v.recipe,v.lut,v.a.bits,row*count+i,raw[i]);
        for (unsigned bit=0;bit<round;++bit)
          for (unsigned i=0;i<(count>>(bit+1));++i)
            for (unsigned c=0;c<v.p.width;++c)
              raw[i][c]=line(raw[2*i][c],raw[2*i+1][c],v.binds[bit]);
        for (unsigned c=0;c<v.p.width;++c) columns[2*c+side]=raw[0][c];
      } else {
        for (unsigned c=0;c<v.p.width;++c) {
          const F128* in=v.bank(round-1,c)+2*row;
          columns[2*c+side]=line(in[0],in[1],v.binds[round-1]);
        }
      }
      for (unsigned c=0;c<v.p.width;++c) store(v,round,c,row,columns[2*c+side]);
    }
    const F128 upper=suffix(v,round,pair,bound);
    for (unsigned node=0;node<v.p.d+3;++node) {
      const F128 eq=f128_mul(upper,f128_add(v.link[round],F128{node^1u,0}));
      evaluate(v,Pair{columns,2,node},eq,sums[node]);
    }
  }
  for (unsigned m=0;m<v.members();++m) {
    F128 values[16];
    for (unsigned j=0;j<16;++j) values[j]=sums[j][m];
    for (unsigned j=0;j<16;++j)
      v.a.out[v.p.messages+16*(round*v.members()+m)+j]=coefficient(v,m,j,values);
  }
}

extern "C" void binary_jolt_projection_host(const Args* args) {
  for (unsigned i=0;i<args->count;++i) {
    View v(*args,i);
    setup(v.recipe,v.draws,v.lut,0,1);
    for (unsigned j=0;j<3072;++j) split_table(v,j);
    initial(v);
    for (unsigned r=0;r<v.p.n;++r) host_round(v,r);
    for (unsigned j=0;j<v.p.width;++j) last_bind(v,j);
    for (unsigned j=0;j<64;++j) terminal(v,j);
    for (unsigned j=0;j<v.p.width;++j) tensor(v,j,0,1);
    bool ok=true;
    for (unsigned j=0;j<64;++j) ok &= valid(v,j);
    args->out[v.p.checks]={uint64_t(ok),uint64_t(3)<<32};
  }
}
} // namespace bjc_projection
