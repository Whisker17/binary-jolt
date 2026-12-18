#pragma once
#include "packed.cuh"

#ifdef __CUDACC__
#define G3_FN __device__ __forceinline__
#else
#define G3_FN inline
#endif

namespace bjc_projection {
using bjc::f128_add;
using bjc::f128_mul;
using U = uint64_t;

struct Packet {
  unsigned gf, n, d, width, depth, start, recipe, interpolation;
  unsigned draws, scales, initial, messages, sender, point, tensors, checks;
  unsigned lut, equality, partials, tail, banks[2], strides[2];
};

struct Args {
  Packet packets[2];
  const U *metadata, *bits;
  const F128* frame;
  F128 *work, *out;
  U generation;
  unsigned count, rounds;
};
static_assert(sizeof(Packet) == 96 && sizeof(Args) == 248);

G3_FN F128 line(F128 a, F128 b, F128 x) {
  return f128_add(a, f128_mul(f128_add(a,b), x));
}

struct View {
  const Args& a;
  const Packet& p;
  const U* recipe;
  const F128 *draws, *rho, *beta, *alpha, *link, *binds;
  F128 *lut, *tail;
  G3_FN View(const Args& args,unsigned i)
      : a(args), p(a.packets[i]), recipe(a.metadata+p.recipe), draws(a.frame+p.draws),
        rho(draws+6+2*recipe[2]), beta(rho+6), alpha(beta+2*p.d), link(alpha+8),
        binds(a.frame+p.start), lut(a.work+p.lut), tail(a.work+p.tail) {}
  G3_FN unsigned sent() const { return 2*p.n+unsigned(p.n!=0)+1; }
  G3_FN F128* stamps() const { return tail+2*p.width; }
  G3_FN bool ready(unsigned step) const {
    const F128 stamp=stamps()[step];
    return stamp.lo==a.generation && stamp.hi==step+1;
  }
  G3_FN void publish(unsigned step) const {
    stamps()[step]={a.generation,step+1};
  }
  G3_FN unsigned members() const { return 6+p.gf; }
  G3_FN F128* bank(unsigned round, unsigned column) const {
    const unsigned b = (round-p.depth)&1;
    return a.work+p.banks[b]+column*p.strides[b];
  }
  G3_FN unsigned pairs(unsigned round) const { return 1u << (p.n-round-1); }
  G3_FN F128* partial(unsigned block, unsigned member) const {
    return a.work+p.partials+16*(members()*block+member);
  }
  G3_FN unsigned degree(unsigned m) const {
    return m == 0 || m == 6 ? p.d+2 : m == 1 ? p.d+1 : 3;
  }
};

// Each chunk stores its suffix tables in consecutive dyadic ranges.
G3_FN void split_table(const View& v, unsigned index) {
  const unsigned start = 9*(index/1024), slot = index%1024;
  if (start >= v.p.n || slot == 0) return;
  const unsigned end = start+9 < v.p.n ? start+9 : v.p.n;
  if (slot >= (2u << (end-start))) return;
  F128 value{1,0};
  unsigned count = 0;
  for (unsigned j = slot; j > 1; j >>= 1) ++count;
  for (unsigned j = 0; j < count; ++j)
    value = f128_mul(value, f128_add(v.link[end-count+j], F128{1^((slot>>j)&1),0}));
  v.a.work[v.p.equality+index] = value;
}

G3_FN F128 prefix(const View& v, unsigned round) {
  F128 product{1,0};
  for (unsigned i=0; i<round; ++i)
    product = f128_mul(product,f128_add(F128{1,0},f128_add(v.binds[i],v.link[i])));
  return product;
}

G3_FN F128 suffix(const View& v, unsigned round, unsigned pair, F128 product) {
  for (unsigned i = round+1; i < v.p.n;) {
    const unsigned upper = 9*(i/9+1);
    const unsigned count = (upper < v.p.n ? upper : v.p.n)-i;
    const unsigned bit = 1u << count;
    product = f128_mul(product,v.a.work[v.p.equality+(i/9)*1024+bit+(pair&(bit-1))]);
    pair >>= count;
    i += count;
  }
  return product;
}

struct Pair {
  const F128* base;
  unsigned stride;
  unsigned node;
  G3_FN F128 operator()(unsigned col) const {
    const F128* ends = base+stride*col;
    return node < 2 ? ends[node] : line(ends[0],ends[1],F128{node,0});
  }
};

// The three high-degree checks share digit products. Only four nodes
// evaluate the remaining cubics, including the shifted mirror block.
G3_FN void evaluate(const View& v, Pair x, F128 eq, F128* sums) {
  const unsigned d = v.p.d, base = v.p.gf ? 10 : 8;
  const unsigned mirror = base+(1+v.p.gf)*d, pad = mirror+d;
  const F128 f = x(0), g = x(1), h = x(2);
  const F128 used = f128_add(f128_add(f,g),h);
  F128 direct{1,0}, secondary{1,0}, certificate{};
  for (unsigned i=0; i<d; ++i) {
    const F128 digit = x(base+i);
    direct = f128_mul(direct,digit);
    if (v.p.gf) secondary = f128_mul(secondary,x(base+d+i));
    if (x.node < 4)
      certificate = f128_add(certificate,f128_mul(v.beta[2*i],f128_mul(digit,x(mirror+i))));
  }
  const F128 weighted = f128_add(f128_mul(v.rho[0],f),
      f128_add(f128_mul(v.rho[1],g),f128_mul(v.rho[2],h)));
  sums[0] = f128_add(sums[0], f128_mul(eq,f128_mul(direct,weighted)));
  sums[1] = f128_add(sums[1], f128_mul(direct,used));
  if (v.p.gf) {
    const F128 high = f128_add(f128_mul(used,x(9)),
        f128_add(f128_mul(f128_add(f,h),x(8)),f128_mul(h,x(6))));
    sums[6] = f128_add(sums[6],f128_mul(secondary,high));
  }
  if (x.node >= 4) return;
  const auto* a = v.alpha;
  F128 common = f128_add(a[3],f128_add(f128_mul(a[0],x(3)),f128_mul(a[1],x(4))));
  F128 table;
  if (v.p.gf) {
    common = f128_add(common,f128_mul(a[2],x(5)));
    for (unsigned i=0;i<3;++i) common = f128_add(common,f128_mul(a[5+i],x(6+i)));
    table = f128_mul(used,common);
  } else {
    const F128 output = f128_add(f128_mul(f,x(5)),f128_add(f128_mul(g,x(6)),f128_mul(h,x(7))));
    table = f128_add(f128_mul(used,common),f128_mul(a[2],output));
  }
  sums[2] = f128_add(sums[2],f128_mul(eq,table));
  certificate = f128_add(certificate,mirror_constant(v.recipe,v.lut));
  certificate = f128_add(certificate,f128_mul(f128_add(used,F128{1,0}),x(pad)));
  sums[3] = f128_add(sums[3],f128_mul(eq,certificate));
  const F128 flags = f128_add(f128_mul(v.rho[3],f128_mul(f,g)),
      f128_add(f128_mul(v.rho[4],f128_mul(f,h)), f128_mul(v.rho[5],f128_mul(g,h))));
  sums[4] = f128_add(sums[4],f128_mul(eq,flags));
  F128 product = f128_add(f128_mul(x(pad+1),x(pad+2)),x(pad+3));
  if (!v.p.gf) product = f128_add(product,f128_mul(F128{0,1},x(pad+4)));
  sums[5] = f128_add(sums[5],f128_mul(eq,product));
}

G3_FN void upstream_inputs(const View& v, F128* out) {
  const F128* upstream = v.link+v.p.n;
  F128 weighted{};
  for (unsigned j=0;j<3;++j) weighted=f128_add(weighted,f128_mul(v.rho[j],upstream[j]));
  out[0]=weighted; out[1]=upstream[3]; out[2]=upstream[4];
  out[3]=out[4]=out[5]=F128{};
  if (v.p.gf) out[6]=upstream[5];
}

G3_FN void initial(const View& v) {
  F128* out = v.a.out+v.p.initial;
  if (v.p.n) {
    upstream_inputs(v,out);
    return;
  }
  decode(v.recipe,v.lut,v.a.bits,0,v.tail);
  F128 sums[7]{};
  evaluate(v,Pair{v.tail,1,0},F128{1,0},sums);
  for (unsigned m=0; m<v.members(); ++m) out[m]=sums[m];
}

G3_FN F128 coefficient(const View& v, unsigned member, unsigned position, const F128* samples) {
  const unsigned matrix = member==0 || member==6 ? 0 : member==1 ? 1 : 2;
  const auto* weights = reinterpret_cast<const F128*>(v.a.metadata+v.p.interpolation)+256*matrix;
  const unsigned degree = v.degree(member);
  if (position > degree) return {};
  const unsigned index = !position ? 0 : position==degree ? 1 : position+1;
  bjc::F128Accumulator sum;
  for (unsigned i=0;i<=degree;++i) sum.add(weights[16*i+index],samples[i]);
  return f128_mul(sum.reduce(),v.a.frame[v.p.scales+member]);
}

G3_FN void store(const View& v, unsigned round, unsigned col, unsigned row, F128 value) {
  if (round+1==v.p.n) v.tail[2*col+row]=value;
  else if (round>=v.p.depth) v.bank(round,col)[row]=value;
}

G3_FN void last_bind(const View& v, unsigned col) {
  if (v.p.n)
    v.tail[2*col]=line(v.tail[2*col],v.tail[2*col+1],v.binds[v.p.n-1]);
}

G3_FN void terminal(const View& v, unsigned col) {
  if (col < v.p.width) v.a.out[v.p.sender+col]=v.tail[v.p.n ? 2*col : col];
  if (col < v.p.n) v.a.out[v.p.point+col]=v.binds[col];
}

G3_FN unsigned tile_for(const View& v,unsigned col) {
  return unsigned(packed::chunks(v.recipe)[3*v.p.d+col]);
}

G3_FN unsigned width_of(const View& v,unsigned col) {
  return 1u << v.recipe[7+4*tile_for(v,col)];
}

G3_FN unsigned tensor_offset(const View& v,unsigned output) {
  unsigned index = v.p.tensors;
  for (unsigned i=0;i<output;++i) index += 1+width_of(v,i);
  return index;
}

G3_FN void tensor(const View& v,unsigned output,unsigned lane,unsigned step) {
  const unsigned tile=tile_for(v,output), width=width_of(v,output);
  F128* out = v.a.out+tensor_offset(v,output);
  for (unsigned i=lane;i<width;i+=step) out[i]=weight(v.recipe,v.lut,output,tile,i);
  if (!lane) out[width]=f128_add(v.a.out[v.p.sender+output],constant(v.recipe,v.lut,output));
}

G3_FN bool valid(const View& v,unsigned field) {
  if (!v.p.n && !field) {
    F128 expected[7];
    upstream_inputs(v,expected);
    for (unsigned j=0;j<v.members();++j) {
      const F128 diff=f128_add(expected[j],v.a.out[v.p.initial+j]);
      if (diff.lo || diff.hi) return false;
    }
  }
  if (field < v.p.n) {
    const F128 diff=f128_add(v.a.out[v.p.point+field],v.binds[field]);
    if (diff.lo || diff.hi) return false;
  }
  if (field >= v.p.width) return true;
  const unsigned end=tensor_offset(v,field)+width_of(v,field);
  if (end>=v.p.checks || (field+1==v.p.width && end+1!=v.p.checks)) return false;
  const F128 scalar=f128_add(v.a.out[v.p.sender+field],constant(v.recipe,v.lut,field));
  const F128 diff=f128_add(scalar,v.a.out[end]);
  return !(diff.lo || diff.hi);
}
} // namespace bjc_projection
#undef G3_FN
