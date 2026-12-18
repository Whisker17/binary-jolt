#include <cstdint>
#include <cstring>
#include "f128.cuh"
#ifdef DEVICE_TRACE_HOST_ONLY
#define DEVICE_TRACE_FN
#define DEVICE_TRACE_TABLE static const
#else
#include <cuda_runtime.h>
#include "preload.cuh"
#define DEVICE_TRACE_FN __device__ __forceinline__
#define DEVICE_TRACE_TABLE __device__ const
#endif
#include "device_trace_generated.cuh"
#include "device_trace_generated_zicclsm.cuh"
#define BITZ_M_FN DEVICE_TRACE_FN
#include "device_trace_m_generated.cuh"
using U = uint64_t;
using S = int64_t;
struct DeviceTraceInstruction {
  U imm, ci, mask, wm;
  uint32_t rs1, rs2, rd, crs1, crs2, crd, variant, flags;
};
static_assert(sizeof(DeviceTraceInstruction)==64, "DeviceTrace predecode record");
struct DeviceTraceGeometry {
  U T, entry, lowest, kb, kr, keys, branch, jalr, nb, nr, np, wrap_upper, mode;
  U chunks[44];
};
struct DeviceTraceSetup {
  U raw, code, columns, faces, words, registers, variants, count, capacity;
  DeviceTraceGeometry g;
};
struct DeviceTraceLaunch {
  U code, payload, replay, digits, bits, status;
  U first, rows, C, lanes, log_base, logs, capacity;
  DeviceTraceGeometry g;
};
static_assert(sizeof(DeviceTraceGeometry)==456 && sizeof(DeviceTraceSetup)==528 && sizeof(DeviceTraceLaunch)==560, "DeviceTrace launch ABI");
// zicclsm statics add the per-row Exit table; text occupies [0, count) and the
// capture ROM [count, count + ROM_ROWS), with node k at rom_pc0 + 4k + 1.
struct DeviceTraceSetupZ {
  DeviceTraceSetup base;
  U exits, rom_pc0;
};
// `summary` holds SUMMARY_WORDS per lane at lane_base + id, for the
// summary_lanes lanes of the proof.
struct DeviceTraceLaunchZ {
  DeviceTraceLaunch base;
  U summary, lane_base, summary_lanes, rom_pc0;
};
static_assert(sizeof(DeviceTraceSetupZ)==544 && sizeof(DeviceTraceLaunchZ)==592, "zicclsm DeviceTrace launch ABI");
static_assert(sizeof(device_trace_zicclsm::Case)==56 && sizeof(device_trace_zicclsm::Meta)==128
  && sizeof(device_trace_zicclsm::Node)==72, "zicclsm table layout priced by codegen");
#include "records.cuh"
#include "x_ingress.cuh"
struct DeviceTraceRow { U words[6], digits, bits[4]; };
struct DeviceTraceReplay { U words[6], index, address; };
enum { ADD,SUB,AND,OR,XOR,SLT,SLTU,SLL,SRL,SRA,LUI,AUIPC,LINK,LOAD,NSELECT };
DEVICE_TRACE_FN U choose(U a,U b,U p) { return a^((a^b)&(U(0)-p)); }
DEVICE_TRACE_FN U sx(U x,unsigned bits) { return U(S(x<<(64-bits))>>(64-bits)); }
DEVICE_TRACE_FN unsigned flag(const DeviceTraceInstruction& d,unsigned bit) { return (d.flags>>bit)&1; }
DEVICE_TRACE_FN unsigned msb(U x) {
#ifdef __CUDA_ARCH__
  return 63-__clzll(x|1);
#else
  return 63-__builtin_clzll(x|1);
#endif
}
DEVICE_TRACE_FN unsigned lowest_bit(U x) {
#ifdef __CUDA_ARCH__
  return unsigned(__ffsll((long long)x)-1);
#else
  return unsigned(__builtin_ctzll(x));
#endif
}
DEVICE_TRACE_FN void bit(U* dst,unsigned i,U v) {
  // Keep the four-word sheet in registers even when its bit index is dynamic.
  #pragma unroll
  for(unsigned k=0;k<4;++k)dst[k]|=choose(0,v<<(i%64),U(k==i/64));
}
// The generated decode tables and face lanes of each configuration.
template<unsigned Z> struct DeviceTraceTables {
  static constexpr unsigned EBREAK=DEVICE_TRACE_EBREAK, SUCCESS=DEVICE_TRACE_SUCCESS, RS1=DEVICE_TRACE_RS1, RS2=DEVICE_TRACE_RS2, RD=DEVICE_TRACE_RD,
    IMM=DEVICE_TRACE_IMM, SIGN=DEVICE_TRACE_SIGN, WRAP=DEVICE_TRACE_WRAP, PCIMM=DEVICE_TRACE_PCIMM,
    PCIMM_HIGH=DEVICE_TRACE_PCIMM_HIGH;
  static DEVICE_TRACE_FN unsigned lookup(unsigned key) { return DEVICE_TRACE_LOOKUP[key]; }
  static DEVICE_TRACE_FN const DeviceTraceMeta& meta(unsigned m) { return DEVICE_TRACE_META[m]; }
};
template<> struct DeviceTraceTables<1> : device_trace_zicclsm::Tables {};
template<> struct DeviceTraceTables<2> : device_trace_m_tables::Tables {};
template<> struct DeviceTraceTables<3> : device_trace_m_zicclsm::Tables {};
constexpr U DEVICE_TRACE_M_MODE=U(1)<<16;
constexpr U DEVICE_TRACE_Z_MODE=U(1)<<17;
constexpr U DEVICE_TRACE_EMPTY_M=U(1)<<18;
DEVICE_TRACE_FN unsigned m_class(const DeviceTraceInstruction& d) { return (d.flags>>26)&31; }
DEVICE_TRACE_FN bool empty_m_violated(const DeviceTraceGeometry& g,const DeviceTraceInstruction& d) {
  return (g.mode&DEVICE_TRACE_EMPTY_M) && m_class(d) && d.rd;
}
// M rows use the otherwise unused memory mask for the generated Mode::code().
DEVICE_TRACE_FN U advice_code(const DeviceTraceInstruction& d) { return m_class(d)?d.wm:0; }
// Under zicclsm the record's variant packs the dense selector in its low half and,
// on a capture ROM row, the successor node above it; text rows carry successor 0.
DEVICE_TRACE_FN unsigned selector(const DeviceTraceInstruction& d) { return d.variant&0xffff; }
DEVICE_TRACE_FN unsigned successor(const DeviceTraceInstruction& d) { return d.variant>>16; }
DEVICE_TRACE_FN void immediate_lanes(U* face,const DeviceTraceInstruction& d,unsigned imm,unsigned sign,unsigned wrap,
    unsigned normalized,U wrap_upper) {
  for(unsigned i=0;i<32;++i) bit(face,imm+i,(d.ci>>i)&1);
  bit(face,sign,!flag(d,0)&((d.ci>>31)&1));
  bit(face,wrap,normalized&(unsigned(d.ci>>32)==wrap_upper));
}
// PCPlusImm stores its low word and, of the high words H - 1 .. H + 2 around the
// text base's high word H (`Codec::pc_plus_imm_high_words`), flags H .. H + 2.
// Lowering keeps every read value in that window and stores PC on unread rows,
// whose flag is the case's bit 5, kept in instruction flag bit 31.
DEVICE_TRACE_FN U pc_plus_imm(const DeviceTraceInstruction& d,U pc,U read) { return choose(pc,read,U(flag(d,31))); }
DEVICE_TRACE_FN void pc_plus_imm_lanes(U* face,U value,U base,U valid,unsigned low,unsigned high) {
  for(unsigned i=0;i<32;++i) bit(face,low+i,(value>>i)&valid);
  const unsigned offset=unsigned(value>>32)-(unsigned(base>>32)-1u);
  for(unsigned k=1;k<4;++k) bit(face,high+k-1,U(offset==k)&valid);
}
template<unsigned Z>
DEVICE_TRACE_FN DeviceTraceInstruction decode(uint32_t w,U lowest,U wrap_upper,U* face) {
  using T=DeviceTraceTables<Z>;
  DeviceTraceInstruction d{};
  unsigned op=w&127, f=(w>>12)&7, high=w>>25;
  unsigned key=op|(f<<7)|(high<<10);
  unsigned m=T::lookup(key);
  if(w==0x00100073) m=T::EBREAK;
  if(w==0x0000305b) m=T::SUCCESS;
  if(m==255) return d;
  const auto& meta=T::meta(m);
  unsigned names[4]={0,(w>>15)&31,(w>>20)&31,(w>>7)&31};
  d.rs1=names[1]*meta.arch[0]; d.rs2=names[2]*meta.arch[1]; d.rd=names[3]*meta.arch[2];
  const auto& c=meta.cases[d.rd==0];
  d.crs1=names[c.regs[0]]; d.crs2=names[c.regs[1]]; d.crd=names[c.regs[2]];
  d.variant=c.variant;
  d.flags=(1u<<23)|((c.flags&15)<<19)|((c.flags>>8)<<26)|(((c.flags>>5)&1)<<31);
  int select=-1;
  if(m_class(d)) { d.flags|=unsigned(op==0x3b)<<2; d.wm=c.advice_code; }
  else if(op==0x33 || op==0x3b || op==0x13 || op==0x1b) {
    unsigned word=op==0x3b || op==0x1b, immediate=op==0x13 || op==0x1b;
    d.flags|=(word<<2)|(immediate<<7); d.imm=sx(w>>20,12);
    if(f==1 || f==5) d.imm &= 63-32*word;
    if(!immediate) d.imm=0;
    const unsigned selects[8]={ADD,SLL,SLT,SLTU,XOR,SRL,OR,AND};
    select=selects[f];
    if(f==0 && !immediate && high==32) select=SUB;
    if(f==5 && (high&32)) select=SRA;
  } else if(op==3 || op==0x23) {
    unsigned store=op==0x23, bits=8u<<(f&3);
    d.flags|=1|(store<<1)|((f<4)<<3)|(bits<<8);
    d.imm=store?sx(((w>>25)<<5)|((w>>7)&31),12):sx(w>>20,12);
    d.wm=~U(0)>>(64-bits); select=store?-1:LOAD;
  } else if(op==0x63) {
    d.flags|=(1<<4)|(f<<16);
    d.imm=sx(((w>>31)<<12)|(((w>>7)&1)<<11)|(((w>>25)&63)<<5)|(((w>>8)&15)<<1),13);
  } else if(op==0x6f) {
    d.flags|=1<<5; select=LINK;
    d.imm=sx(((w>>31)<<20)|(((w>>12)&255)<<12)|(((w>>20)&1)<<11)|(((w>>21)&1023)<<1),21);
  } else if(op==0x67) {
    d.flags|=1<<6; select=LINK; d.imm=sx(w>>20,12);
  } else if(op==0x37 || op==0x17) {
    d.imm=sx(w&0xfffff000u,32); select=op==0x37?LUI:AUIPC;
  } else if(w==0x00100073 || w==0x0000305b) d.flags|=(1u<<5)|(1u<<15)|(1u<<24);
  else if(op==0x73) d.flags|=1u<<24;
  if(select>=0) d.mask=U(1)<<select;
  d.ci=d.imm-(lowest*((c.flags>>4)&1));
  for(unsigned i=0;i<4;++i) face[i]=c.face[i];
  face[T::WRAP/64]&=~(U(1)<<(T::WRAP%64));
  if(d.crs1) bit(face,T::RS1+d.crs1-1,1);
  if(d.crs2) bit(face,T::RS2+d.crs2-1,1);
  if(d.crd) bit(face,T::RD+d.crd-1,1);
  if constexpr(Z==1 || Z==3) {
    immediate_lanes(face,d,T::IMM,T::SIGN,T::WRAP,(c.flags>>4)&1,wrap_upper);
  } else {
    for(unsigned i=0;i<32;++i) bit(face,T::IMM+i,(d.ci>>i)&1);
    bit(face,T::SIGN,!flag(d,0)&((d.ci>>31)&1));
    bit(face,T::WRAP,((c.flags>>4)&1)&(unsigned(d.ci>>32)==wrap_upper));
  }
  const U code=advice_code(d);
  for(unsigned i=0;i<32;++i) bit(face,T::IMM+i,(code>>i)&1);
  return d;
}
DEVICE_TRACE_FN void setup_row(const DeviceTraceSetup& a,U i) {
  U face[4]{};
  DeviceTraceInstruction d{};
  if(i<a.count) d=decode<0>(reinterpret_cast<const uint32_t*>(a.raw)[i],a.g.lowest,a.g.wrap_upper,face);
  reinterpret_cast<DeviceTraceInstruction*>(a.code)[i]=d;
  U* cols=reinterpret_cast<U*>(a.columns);
  U* words=reinterpret_cast<U*>(a.words);
  U valid=flag(d,23), pc=(a.g.entry+4*i)*valid;
  const U target=pc_plus_imm(d,pc,pc+d.ci);
  pc_plus_imm_lanes(face,target,a.g.entry,valid,DeviceTraceTables<0>::PCIMM,DeviceTraceTables<0>::PCIMM_HIGH);
  const U values[9]={valid,(U(1)<<d.variant)*valid,pc,d.ci,(pc+4)*valid,target,
    (U(1)<<d.crs1)*valid,(U(1)<<d.crs2)*valid,(U(1)<<d.crd)*valid};
  for(unsigned k=0;k<9;++k) cols[k*a.capacity+i]=values[k];
  const U compact[4]={d.ci,(pc+4)*valid,target,pc};
  for(unsigned k=0;k<4;++k) { words[k*a.capacity+i]=compact[k]; reinterpret_cast<U*>(a.faces)[4*i+k]=face[k]; }
  reinterpret_cast<uint16_t*>(a.registers)[i]=d.crs1|(d.crs2<<5)|(d.crd<<10);
  reinterpret_cast<uint8_t*>(a.variants)[i]=uint8_t(valid*DEVICE_TRACE_VARIANT_CODES[d.variant]);
}
// The capture ROM record of node k at `pc`: register names as operands, a
// normalized access immediate, and the selector and successor in `variant`.
template<unsigned Table>
DEVICE_TRACE_FN DeviceTraceInstruction capture_record(unsigned k,U pc,U rom_pc0,U lowest,U wrap_upper,U* face,U& target) {
  using z=DeviceTraceTables<Table>;
  const auto& n=z::node(k);
  DeviceTraceInstruction d{};
  unsigned memory=n.roles&z::ROM_MEMORY, store=(n.roles>>1)&1, ret=(n.roles>>4)&1;
  d.rs1=d.crs1=n.c.regs[0]; d.rs2=d.crs2=n.c.regs[1]; d.crd=n.c.regs[2];
  d.rd=(n.roles&z::ROM_WRITES)?n.c.regs[2]:0;
  d.imm=memory?n.imm-lowest:n.imm; d.ci=d.imm;
  d.variant=n.c.variant|(n.successor<<16);
  unsigned bits=n.c.variant==z::VARIANT_LD?64:8;
  d.flags=(1u<<23)|(1u<<25)|((n.c.flags&15)<<19)|(ret<<6)|(((n.c.flags>>5)&1)<<31);
  if(memory) {
    d.flags|=1|(store<<1)|(unsigned(n.c.variant==z::VARIANT_LB)<<3)|(bits<<8);
    d.wm=~U(0)>>(64-bits);
  }
  for(unsigned i=0;i<4;++i) face[i]=n.c.face[i];
  immediate_lanes(face,d,z::IMM,z::SIGN,z::WRAP,(n.c.flags>>4)&1,wrap_upper);
  target=pc_plus_imm(d,pc,ret?pc+d.ci:rom_pc0+4*U(n.successor)+1);
  return d;
}
// Register names 0..31, then the hidden 32, 34 and 36, are positions 0..34.
DEVICE_TRACE_FN unsigned register_position(unsigned r) { return r<32?r:32+(r-32)/2; }
// The one-hot selector column; zero past bit 63, as for no selector.
DEVICE_TRACE_FN U one_hot(U i) { return i<64?U(1)<<i:0; }
template<unsigned Table>
DEVICE_TRACE_FN void setup_row_wide(const DeviceTraceSetupZ& z,U i) {
  using dz=DeviceTraceTables<Table>;
  const DeviceTraceSetup& a=z.base;
  U face[4]{};
  DeviceTraceInstruction d{};
  U pc=0,target=0,exit=0;
  if(i<a.count) {
    pc=a.g.entry+4*i;
    d=decode<Table>(reinterpret_cast<const uint32_t*>(a.raw)[i],a.g.lowest,a.g.wrap_upper,face);
    // A straddling access continues at its capture entry, which is its PCPlusImm.
    unsigned entry=0;
    if constexpr(Table!=2) entry=flag(d,23)?dz::entry(selector(d),d.crd):0;
    target=pc_plus_imm(d,pc,entry?z.rom_pc0+4*U(entry)+1:pc+d.ci);
  } else if constexpr(Table!=2) if(i-a.count<dz::ROM_ROWS) {
    unsigned k=unsigned(i-a.count);
    pc=z.rom_pc0+4*U(k)+1;
    d=capture_record<Table>(k,pc,z.rom_pc0,a.g.lowest,a.g.wrap_upper,face,target);
    exit=(dz::node(k).roles>>3)&1;
  }
  U valid=flag(d,23);
  pc_plus_imm_lanes(face,target,a.g.entry,valid,dz::PCIMM,dz::PCIMM_HIGH);
  reinterpret_cast<DeviceTraceInstruction*>(a.code)[i]=d;
  U* cols=reinterpret_cast<U*>(a.columns);
  U* words=reinterpret_cast<U*>(a.words);
  pc*=valid; target*=valid; exit&=valid;
  const U imm=d.ci+advice_code(d);
  const U values[9]={valid,one_hot(selector(d))*valid,pc,imm,(pc+4)*valid,target,
    (U(1)<<d.crs1)*valid,(U(1)<<register_position(d.crs2))*valid,(U(1)<<register_position(d.crd))*valid};
  for(unsigned k=0;k<9;++k) cols[k*a.capacity+i]=values[k];
  const U compact[4]={imm,(pc+4)*valid,target,pc};
  for(unsigned k=0;k<4;++k) { words[k*a.capacity+i]=compact[k]; reinterpret_cast<U*>(a.faces)[4*i+k]=face[k]; }
  reinterpret_cast<uint32_t*>(a.registers)[i]=d.crs1|(d.crs2<<dz::REGBITS)|(d.crd<<(2*dz::REGBITS))|(unsigned(exit)<<(3*dz::REGBITS));
  if constexpr(Table==2) reinterpret_cast<uint8_t*>(a.variants)[i]=uint8_t(valid*device_trace_m_tables::VARIANT_CODES[selector(d)]);
  else reinterpret_cast<uint8_t*>(a.variants)[i]=uint8_t(valid*dz::variant_code(selector(d)));
  reinterpret_cast<uint8_t*>(z.exits)[i]=uint8_t(exit);
}
DEVICE_TRACE_FN void setup_row_zicclsm(const DeviceTraceSetupZ& z,U i) {
  if(z.base.g.mode&DEVICE_TRACE_M_MODE) {
    if(z.base.g.mode&DEVICE_TRACE_Z_MODE) setup_row_wide<3>(z,i);
    else setup_row_wide<2>(z,i);
  } else setup_row_wide<1>(z,i);
}
DEVICE_TRACE_FN void indicators(U* bits,U value,const DeviceTraceGeometry& g,unsigned begin,unsigned count) {
  for(unsigned k=begin;k<begin+count;++k) {
    unsigned start=unsigned(g.chunks[2*k]), width=unsigned(g.chunks[2*k+1]);
    U digit=value&((U(1)<<width)-1);
    bit(bits,start+unsigned(digit-U(digit!=0)),digit!=0); value>>=width;
  }
}
DEVICE_TRACE_FN U branch_predicate(unsigned k,U equal,U signed_less,U unsigned_less) {
  switch(k) {
    case 0: return equal;
    case 1: return 1-equal;
    case 4: return signed_less;
    case 5: return 1-signed_less;
    case 6: return unsigned_less;
    case 7: return 1-unsigned_less;
    default: return 0;
  }
}
// `old` is the log word at `lp`, which every caller reads unconditionally once lp is in
// bounds (including the safe lookahead).
template<class P>
DEVICE_TRACE_FN DeviceTraceReplay execute(const DeviceTraceInstruction& d,U a,U b,U ca,U cb,U oldrd,
    U& pc,U& zero,P& lp,U old,U index,U& result,const DeviceTraceGeometry& g,
    bool straddle=false,U high=0) {
  unsigned memory=flag(d,0),store=flag(d,1),word=flag(d,2),branch=flag(d,4),jal=flag(d,5),jalr=flag(d,6);
  U rhs=choose(b,d.imm,flag(d,7)),sh=rhs&(63-32*word),address=a+d.imm;
  lp+=memory;
  U offset=(address&7)*8,loaded=old>>offset,signsh=(64-((d.flags>>8)&127))&63;
  if(straddle) loaded|=high<<(64-offset);
  loaded&=d.wm;
  loaded=choose(loaded,U(S(loaded<<signsh)>>signsh),flag(d,3));
  // decode sets at most one mask bit, so only the selected value is computed;
  // within a warp the instruction is uniform and the switch does not diverge.
  switch(d.mask?lowest_bit(d.mask):unsigned(NSELECT)) {
    case ADD: result=a+rhs; break;
    case SUB: result=a-rhs; break;
    case AND: result=a&rhs; break;
    case OR: result=a|rhs; break;
    case XOR: result=a^rhs; break;
    case SLT: result=U(S(a)<S(rhs)); break;
    case SLTU: result=U(a<rhs); break;
    case SLL: result=a<<sh; break;
    case SRL: result=choose(a,U(uint32_t(a)),word)>>sh; break;
    case SRA: result=U(S(choose(a,U(S(int32_t(a))),word))>>sh); break;
    case LUI: result=d.imm; break;
    case AUIPC: result=pc+d.imm; break;
    case LINK: result=pc+4; break;
    case LOAD: result=loaded; break;
    default: result=0;
  }
  if(m_class(d)) result=binary_jolt_m::encode(m_class(d)-1,a,b).rd;
  result=choose(result,U(S(int32_t(result))),word);
  U post=old^((old^(b<<offset))&(d.wm<<offset));
  unsigned bk=(d.flags>>16)&7;
  U next=choose(pc+4,pc+d.imm,jal|(branch&branch_predicate(bk,U(a==b),U(S(a)<S(b)),U(a<b))));
  next=choose(next,(a+d.imm)&~U(1),jalr);
  U ramidx=((cb+d.ci)>>3)&(U(0)-memory);
  // The port relation accounts for a fused store's writes to both words.
  U inc=choose((oldrd^result)&(U(0)-U(d.rd!=0)),straddle?0:old^post,store);
  DeviceTraceReplay out{{ca,cb,oldrd,choose(zero,old,memory),next,inc},index,address};
  zero=choose(zero,post,store&U(ramidx==0));pc=next;
  return out;
}
template<bool Z>
DEVICE_TRACE_FN DeviceTraceRow expand_row(const DeviceTraceInstruction& d,const DeviceTraceReplay& replay,const DeviceTraceGeometry& g) {
  U ca=replay.words[0],cb=replay.words[1],inc=replay.words[5],index=replay.index;
  unsigned memory=flag(d,0),word=flag(d,2),branch=flag(d,4),jalr=flag(d,6),bk=(d.flags>>16)&7;
  U ramidx=((cb+d.ci)>>3)&(U(0)-memory);
  U diff=ca^cb^((U(0)-U(!branch))&d.ci);
  U differ=(diff!=0)&flag(d,20);
  U right=cb^((U(0)-U(!branch))&d.ci)^(U(flag(d,21))<<63);
  right=choose(right,0,flag(d,22));
  U less=differ&((right>>msb(diff))&1);
  U should=branch&branch_predicate(bk,1-differ,less,less);
  U pos=choose(0,replay.address&7,memory);
  pos=choose(pos,(ca^d.ci)&(63-32*word),flag(d,19));
  pos=choose(pos,msb(diff)*(diff!=0),flag(d,20));
  U low=jalr&((cb+d.ci)&1), shift=g.kb+g.kr;
  if(m_class(d) && d.rd) {
    const auto m=binary_jolt_m::encode(m_class(d)-1,ca,cb);
    pos=m.position; differ=m.keys_differ; should=m.zero_divisor; low=m.overflow;
  }
  DeviceTraceRow out{};
  #pragma unroll
  for(unsigned k=0;k<6;++k)out.words[k]=replay.words[k];
  out.digits=index|(ramidx<<g.kb)|(pos<<shift)|(differ<<(shift+6))|(should<<(shift+7))|(low<<(shift+8))|(U(Z?selector(d):d.variant)<<(shift+9));
  out.bits[0]=inc;bit(out.bits,unsigned(g.keys),differ);bit(out.bits,unsigned(g.branch),should);bit(out.bits,unsigned(g.jalr),low);
  indicators(out.bits,index,g,0,unsigned(g.nb));indicators(out.bits,ramidx,g,unsigned(g.nb),unsigned(g.nr));
  indicators(out.bits,pos,g,unsigned(g.nb+g.nr),unsigned(g.np));
  return out;
}
DEVICE_TRACE_FN DeviceTraceRow step(const DeviceTraceInstruction& d,U* x,U& pc,U& zero,U& lp,U old,U index,const DeviceTraceGeometry& g) {
  U result;
  DeviceTraceReplay replay=execute(d,x[d.rs1],x[d.rs2],x[d.crs1],x[d.crs2],x[d.crd],pc,zero,lp,old,index,result,g);
  x[d.rd]=choose(x[d.rd],result,d.rd!=0);x[0]=0;
  return expand_row<false>(d,replay,g);
}
DEVICE_TRACE_FN void write_row(const DeviceTraceLaunch& a,U i,const DeviceTraceRow& row) {
  for(unsigned k=0;k<6;++k) reinterpret_cast<U*>(a.replay)[k*a.g.T+i]=row.words[k];
  reinterpret_cast<U*>(a.digits)[i]=row.digits;
  for(unsigned k=0;k<4;++k) reinterpret_cast<U*>(a.bits)[4*i+k]=row.bits[k];
}
DEVICE_TRACE_FN U fetch(U pc,const DeviceTraceLaunch& a,U& index) {
  if(pc<a.g.entry || ((pc-a.g.entry)&3)) return 1;
  index=(pc-a.g.entry)/4;
  return index>=a.capacity;
}
// Text PCs are multiples of four from the entry and capture ROM PCs are one
// past; `rom_pc` is checked against the record once it is loaded.
template<class I>
DEVICE_TRACE_FN U fetch_zicclsm(U pc,const DeviceTraceLaunch& a,I& index,unsigned& rom_pc) {
  const U offset=pc-a.g.entry;
  if(pc<a.g.entry || (offset&3)>1 || offset/4>=a.capacity) return 1;
  index=I(offset/4); rom_pc=unsigned(offset)&1;
  return 0;
}
// zicclsm chunk state beside the architectural registers: the hidden x32, x34
// and x36, then the capture of the straddle in flight (its two words, address,
// return PC and first word index), then the first row writing each hidden register.
enum { SLOT_W0=3,SLOT_W1,SLOT_ADDRESS,SLOT_RETURN,SLOT_WORD,SLOT_FIRST,SLOTS=SLOT_FIRST+3 };
// Per lane: the first rows and final values of the hidden registers its chunk
// wrote from zero, and the mask of those written.
constexpr unsigned SUMMARY_WORDS=7;
DEVICE_TRACE_FN unsigned hidden(unsigned r) { return (r-32)>>1; }
// One capture ROM row: it runs on the captured words and consumes no log.
template<class State>
DEVICE_TRACE_FN U rom_step(const DeviceTraceInstruction& d,State& s,U& pc,U& zero,U index,U row,U rom_pc0,U lowest,
    DeviceTraceReplay& out) {
  // Codegen checks that M preserves every base capture selector and register width.
  using dz=DeviceTraceTables<1>;
  unsigned memory=flag(d,0),store=flag(d,1);
  U av=s.read(d.rs1),bv=s.read(d.rs2),oldrd=s.read(d.crd);
  U value=0,word3=zero,relative=0,inc=0,next=rom_pc0+4*U(successor(d))+1;
  if(memory) {
    relative=bv+d.imm;
    U word=relative>>3,offset=word-s.get(SLOT_WORD);
    if(offset>1) return 7;
    U pre=s.get(SLOT_W0+unsigned(offset));
    unsigned shift=unsigned(relative&7)*8;
    word3=pre;
    if(store) {
      U post=(pre&~(U(255)<<shift))|((oldrd&255)<<shift);
      s.set(SLOT_W0+unsigned(offset),post); inc=pre^post; value=oldrd;
      zero=choose(zero,post,word==0);
    } else if(selector(d)==dz::VARIANT_LD) value=pre;
    else value=choose((pre>>shift)&255,sx(pre>>shift,8),flag(d,3));
  } else switch(selector(d)) {
    case dz::VARIANT_CAPADDR: value=s.get(SLOT_ADDRESS); break;
    case dz::VARIANT_CAPRET: value=s.get(SLOT_RETURN); break;
    case dz::VARIANT_ADD: value=av+(bv^d.imm); break;
    case dz::VARIANT_SUB: value=av-bv; break;
    case dz::VARIANT_AND: value=av&(bv^d.imm); break;
    case dz::VARIANT_OR: value=av|(bv^d.imm); break;
    case dz::VARIANT_SLL: value=bv<<((av^d.imm)&63); break;
    case dz::VARIANT_SRL: value=bv>>((av^d.imm)&63); break;
    case dz::VARIANT_JALR_X0: next=(bv+d.imm)&~U(1); break;
    default: return 2;
  }
  if(!store) { value*=U(d.crd!=0); inc=oldrd^value; s.write(d.rd,value,row); }
  out=DeviceTraceReplay{{av,bv,oldrd,word3,next,inc},index,relative+lowest};
  pc=next;
  return 0;
}
// A fused access consumes both old words in one row. `stop` bounds the lane's log.
template<class State,class P>
DEVICE_TRACE_FN U text_step(const DeviceTraceInstruction& d,State& s,U& pc,U& zero,P& lp,U old0,const U* log,U index,
    P stop,const DeviceTraceGeometry& g,DeviceTraceReplay& out) {
  unsigned memory=flag(d,0);
  U av=s.arch(d.rs1),bv=s.arch(d.rs2),ca=s.arch(d.crs1),cb=s.arch(d.crs2),oldrd=s.arch(d.crd);
  U address=av+d.imm,relative=address-g.lowest;
  unsigned width=((d.flags>>8)&127)/8;
  unsigned straddle=memory&&((address&7)+width>8);
  const U error=(!flag(d,23)||flag(d,24)||empty_m_violated(g,d)) ? 2
    : (lp>stop || (memory&&lp==stop) || (straddle&&lp+1==stop)) ? 3
    : (memory && relative>=(U(8)<<g.kr)-8*straddle) ? 4 : 0;
  if(error) return error;
  U result;
  const U high=straddle?log[lp+1]:0;
  out=execute(d,av,bv,ca,cb,oldrd,pc,zero,lp,old0,index,result,g,straddle,high);
  lp+=straddle;
  s.write_arch(d.rd,result);
  return 0;
}
DEVICE_TRACE_FN U lane(const DeviceTraceLaunch& a,U id) {
  const U* bounds=reinterpret_cast<const U*>(a.payload);
  const U* start=bounds+34*id; const U* end=start+34;
  const U* log=bounds+34*(a.lanes+1);
  U x[32]{};for(unsigned k=1;k<32;++k)x[k]=start[k-1];
  U pc=start[31],zero=start[32],lp=start[33]-a.log_base;
  U local_end=end[33]-a.log_base;
  U first=id*a.C,count=a.rows-first;if(count>a.C)count=a.C;
  for(U i=0;i<count;++i) {
    U index=0;
    if(fetch(pc,a,index)) return 1;
    const DeviceTraceInstruction& d=reinterpret_cast<const DeviceTraceInstruction*>(a.code)[index];
    if(!flag(d,23) || flag(d,24) || empty_m_violated(a.g,d)) return 2;
    if(lp>a.logs || lp>local_end || (flag(d,0) && (lp==a.logs || lp==local_end))) return 3;
    if(flag(d,0)) {
      U address=x[d.rs1]+d.imm,relative=address-a.g.lowest;
      unsigned width=((d.flags>>8)&127)/8;
      if(relative>=(U(8)<<a.g.kr) || (address&(width-1))) return 4;
    }
    DeviceTraceRow row=step(d,x,pc,zero,lp,log[lp],index,a.g);
    write_row(a,a.first+first+i,row);
  }
  for(unsigned k=1;k<32;++k) if(x[k]!=end[k-1]) return 5;
  if(pc!=end[31] || zero!=end[32] || lp!=local_end) return 5;
  return 0;
}
#ifdef DEVICE_TRACE_HOST_ONLY
struct DeviceTraceHostState {
  U x[32], h[SLOTS];
  unsigned written;
  U read(unsigned r) const { return r<32?x[r]:h[hidden(r)]; }
  U arch(unsigned r) const { return x[r]; }
  void write_arch(unsigned r,U v) { if(r) x[r]=v; }
  U get(unsigned slot) const { return h[slot]; }
  void set(unsigned slot,U v) { h[slot]=v; }
  void write(unsigned r,U v,U row) {
    if(r<32) { if(r) x[r]=v; return; }
    unsigned k=hidden(r);
    h[k]=v;
    if(!((written>>k)&1)) { h[SLOT_FIRST+k]=row; written|=1u<<k; }
  }
};
U lane_zicclsm(const DeviceTraceLaunchZ& z,U id) {
  const DeviceTraceLaunch& a=z.base;
  const U* bounds=reinterpret_cast<const U*>(a.payload);
  const U* start=bounds+35*id; const U* end=start+35;
  const U* log=bounds+35*(a.lanes+1);
  DeviceTraceHostState s{};for(unsigned k=1;k<32;++k)s.x[k]=start[k-1];
  U pc=start[31],zero=start[32],lp=start[33]-a.log_base;
  U local_end=end[33]-a.log_base,stop=local_end<a.logs?local_end:a.logs;
  U first=start[34],count=end[34]-first;
  for(U i=0;i<count;++i) {
    U index=0;unsigned rom_pc=0;
    if(fetch_zicclsm(pc,a,index,rom_pc)) return 1;
    const DeviceTraceInstruction& d=reinterpret_cast<const DeviceTraceInstruction*>(a.code)[index];
    if(rom_pc!=flag(d,25)) return 1;
    // ROM rows read no log word; text rows prefetch the one at `lp`, as on the device.
    U old0=!rom_pc && lp<=stop?log[lp]:0;
    DeviceTraceReplay replay{};
    U error=rom_pc ? rom_step(d,s,pc,zero,index,first+i,z.rom_pc0,a.g.lowest,replay)
      : text_step(d,s,pc,zero,lp,old0,log,index,stop,a.g,replay);
    if(error) return error;
    write_row(a,first+i,expand_row<true>(d,replay,a.g));
  }
  for(unsigned k=1;k<32;++k) if(s.x[k]!=end[k-1]) return 5;
  if(pc!=end[31] || zero!=end[32] || lp!=local_end) return 5;
  U* summary=reinterpret_cast<U*>(z.summary)+SUMMARY_WORDS*(z.lane_base+id);
  for(unsigned k=0;k<3;++k) { summary[k]=s.h[SLOT_FIRST+k]; summary[3+k]=s.h[k]; }
  summary[6]=s.written;
  return 0;
}
#endif
DEVICE_TRACE_FN U pad(const DeviceTraceLaunch& a,U i) {
  const U* end=reinterpret_cast<const U*>(a.payload);
  U x[32]{};for(unsigned k=1;k<32;++k)x[k]=end[k-1];
  U pc=end[31],zero=end[32],lp=0,index=0;
  if(fetch(pc,a,index)) return 1;
  const DeviceTraceInstruction& d=reinterpret_cast<const DeviceTraceInstruction*>(a.code)[index];
  if(!flag(d,24)) return 6;
  DeviceTraceRow row=step(d,x,pc,zero,lp,0,index,a.g);
  if(pc!=end[31] || zero!=end[32] || lp) return 6;
  if(i<a.g.T)write_row(a,i,row);return 0;
}
#include "fixup.cuh"
#include "events.cuh"

#ifdef DEVICE_TRACE_HOST_ONLY
extern "C" void binary_jolt_device_trace_host_setup(const DeviceTraceSetup* a) { for(U i=0;i<a->capacity;++i)setup_row(*a,i); }
extern "C" void binary_jolt_device_trace_host_setup_zicclsm(const DeviceTraceSetupZ* a) {
  for(U i=0;i<a->base.capacity;++i) {
    setup_row_zicclsm(*a,i);
  }
}
extern "C" void binary_jolt_device_trace_host_expand_zicclsm(const DeviceTraceLaunchZ* a) {
  for(U i=0;i<a->base.lanes;++i) reinterpret_cast<U*>(a->base.status)[i]=lane_zicclsm(*a,i);
}
extern "C" void binary_jolt_device_trace_host_expand(const DeviceTraceLaunch* a,unsigned padding) {
  if(a->g.mode&(U(1)<<62)) { device_trace_records_host(a); return; }
  if(a->g.mode&DEVICE_TRACE_FACTS_MODE) { for(U i=0;i<a->lanes;++i)fact_chunk(*a,i);return; }
  if(a->g.mode&DEVICE_TRACE_EVENTS_MODE) { device_trace_events_host(*a); return; }
  if(padding) { U error=a->first==a->g.T?pad(*a,a->first):0;for(U i=a->first;i<a->g.T;++i) error|=pad(*a,i);reinterpret_cast<U*>(a->status)[0]=error; }
  else for(U i=0;i<a->lanes;++i) reinterpret_cast<U*>(a->status)[i]=lane(*a,i);
}
#else
constexpr unsigned DEVICE_TRACE_WARPS_PER_BLOCK=4;
__global__ void device_trace_setup(DeviceTraceSetup a) { U i=U(blockIdx.x)*blockDim.x+threadIdx.x;if(i<a.capacity)setup_row(a,i); }
__global__ void device_trace_setup_zicclsm(DeviceTraceSetupZ a) {
  U i=U(blockIdx.x)*blockDim.x+threadIdx.x;if(i<a.base.capacity)setup_row_zicclsm(a,i);
}
// The 64-byte predecoded record `index`, read as four 16-byte loads through the
// read-only path (setup wrote `code` in an earlier launch; stream-ordered pool
// allocations are aligned for any type).
DEVICE_TRACE_FN DeviceTraceInstruction load_instruction(U code,U index) {
  const ulonglong2* source=reinterpret_cast<const ulonglong2*>(code)+4*index;
  ulonglong2 parts[4];
  #pragma unroll
  for(unsigned k=0;k<4;++k)parts[k]=__ldg(source+k);
  DeviceTraceInstruction d;
  memcpy(&d,parts,sizeof(d));
  return d;
}
// A warp's staging tile: first the replays of its 32 rows, then their bit sheets.
union DeviceTraceTile { DeviceTraceReplay rows[32]; U bits[4][33]; };
// One warp owns a checkpoint chain. Registers stay distributed across its lanes;
// after replaying a tile, each lane expands one independent row. No trace-sized
// scratch is needed, and all six replay columns are written contiguously.
// The zicclsm chunk state of the warp beside its architectural registers: the
// slots and written mask sit in the warp's shared memory, so text rows carry
// none of it in registers. Only lane 0 writes them, between two warp barriers:
// the first orders every lane's reads of the old value before the write (an LD
// capture reads x32 as its address and then overwrites it), and the second
// publishes the new value before any lane reads it. The chunk id is parked
// there too, for the end of the chunk.
struct DeviceTraceHidden { U h[SLOTS]; U id; unsigned written; };
struct DeviceTraceTileZ { DeviceTraceTile tile; DeviceTraceHidden hidden; };
struct DeviceTraceLanes {
  U& x; DeviceTraceHidden& s; unsigned rank;
  // Lane 0 holds RAM word zero in place of x0, which reads as zero.
  DEVICE_TRACE_FN U arch(unsigned r) const { const U v=__shfl_sync(0xffffffffu,x,r); return r?v:0; }
  DEVICE_TRACE_FN void write_arch(unsigned r,U v) { if(rank==r && rank)x=v; }
  DEVICE_TRACE_FN U read(unsigned r) const { return r<32?arch(r):s.h[hidden(r)]; }
  DEVICE_TRACE_FN U get(unsigned slot) const { return s.h[slot]; }
  DEVICE_TRACE_FN void set(unsigned slot,U v) { __syncwarp(); if(!rank)s.h[slot]=v; __syncwarp(); }
  DEVICE_TRACE_FN void write(unsigned r,U v,U row) {
    if(r<32) { write_arch(r,v); return; }
    unsigned k=hidden(r);
    __syncwarp();
    if(!rank) {
      s.h[k]=v;
      if(!((s.written>>k)&1)) { s.h[SLOT_FIRST+k]=row; s.written|=1u<<k; }
    }
    __syncwarp();
  }
};
// A capture ROM row out of line, so its registers stay out of the text loop's
// allocation; it is called only while the chunk runs a capture. Lane 0's `x`
// is RAM word zero.
struct DeviceTraceRomRow { U x, pc, error; };
__device__ __noinline__ DeviceTraceRomRow rom_row(U code,unsigned index,U x,U pc,U row,U rom_pc0,U lowest,
    DeviceTraceHidden* hidden,DeviceTraceReplay* staged,unsigned rank) {
  const DeviceTraceInstruction d=load_instruction(code,index);
  DeviceTraceLanes lanes{x,*hidden,rank};
  DeviceTraceReplay out{};
  U zero=x;
  const U error=rom_step(d,lanes,pc,zero,index,row,rom_pc0,lowest,out);
  if(!error && !rank) { *staged=out; x=zero; }
  return {x,pc,error};
}
DEVICE_TRACE_FN const DeviceTraceLaunch& launch_of(const DeviceTraceLaunch& a) { return a; }
DEVICE_TRACE_FN const DeviceTraceLaunch& launch_of(const DeviceTraceLaunchZ& a) { return a.base; }
DEVICE_TRACE_FN DeviceTraceTile& tile_of(DeviceTraceTile& t) { return t; }
DEVICE_TRACE_FN DeviceTraceTile& tile_of(DeviceTraceTileZ& t) { return t.tile; }
template<bool Z> struct DeviceTraceCount { using T=U; };
template<> struct DeviceTraceCount<true> { using T=uint32_t; };
template<bool Z,class L,class Tile>
DEVICE_TRACE_FN U expand_chunk(const L& z,U id,Tile& staged) {
  DeviceTraceTile& stage=tile_of(staged);
  constexpr unsigned mask=0xffffffffu;
  // zicclsm boundaries append their absolute row.
  constexpr unsigned W=Z?35:34;
  const DeviceTraceLaunch& a=launch_of(z);
  unsigned rank=threadIdx.x&31;
  const U* start=reinterpret_cast<const U*>(a.payload)+W*id;
  const U* end=start+W;
  const U* log=reinterpret_cast<const U*>(a.payload)+W*(a.lanes+1);
  U x=rank?start[rank-1]:0;
  // zicclsm keeps RAM word zero in lane 0, whose x0 is never stored.
  if constexpr(Z) if(!rank)x=start[32];
  U pc=start[31],zero=start[32],lp=start[33]-a.log_base,local_end=end[33]-a.log_base;
  using N=typename DeviceTraceCount<Z>::T;
  U first;N count;
  if constexpr(Z) { first=start[34]-a.first; count=N(end[34]-start[34]); }
  else { first=id*a.C;count=a.rows-first;if(count>a.C)count=a.C; }
  if constexpr(Z) {
    if(rank<SLOTS)staged.hidden.h[rank]=0;
    if(!rank) { staged.hidden.written=0; staged.hidden.id=id; }
    __syncwarp(mask);
  }
  // Window logs are at most 2^25 (Header::parse), so zicclsm log
  // positions and row counts are 32-bit.
  N zlp=N(lp),stop=N(local_end<a.logs?local_end:a.logs);
  for(N tile=0;tile<count;tile+=32) {
    unsigned rows=unsigned(count-tile<32?count-tile:32);
    for(unsigned j=0;j<rows;++j) {
      if constexpr(Z) {
        // Code capacity is at most 2^20 rows, so the index is 32-bit. ROM rows
        // consume no log, so only text rows prefetch the word at `lp`.
        unsigned index=0,rom_pc=0;
        if(fetch_zicclsm(pc,a,index,rom_pc))return 1;
        const U old0=!rom_pc && zlp<=stop?log[zlp]:0;
        const DeviceTraceInstruction d=load_instruction(a.code,index);
        if(rom_pc!=flag(d,25))return 1;
        if(rom_pc) {
          const DeviceTraceRomRow r=rom_row(a.code,index,x,pc,a.first+first+tile+j,z.rom_pc0,a.g.lowest,&staged.hidden,&stage.rows[j],rank);
          if(r.error)return r.error;
          x=r.x; pc=r.pc;
        } else {
          DeviceTraceLanes lanes{x,staged.hidden,rank};
          DeviceTraceReplay replay{};
          // Only lane 0's word zero and replay are kept.
          U word0=x;
          const U error=text_step(d,lanes,pc,word0,zlp,old0,log,index,stop,a.g,replay);
          if(error)return error;
          if(!rank) { stage.rows[j]=replay; x=word0; }
        }
      } else {
      U index=0;
      if(fetch(pc,a,index))return 1;
      // Issue the whole predecoded record and the log word together, so a step waits
      // for one memory latency instead of one per field the checks and execute use.
      // lp <= logs and lp <= local_end make log[lp] a read the step would make anyway
      // (the safe lookahead); out of bounds it is not read and the step returns 3.
      const bool in_log=lp<=a.logs && lp<=local_end;
      const U old=in_log?log[lp]:0;
      const DeviceTraceInstruction d=load_instruction(a.code,index);
      // The shuffles read no memory and the record is warp-uniform, so they run
      // before the checks, and the checks (2, then 3, then 4, as before) end in one
      // branch: none separates the record loads from each other.
      U av=__shfl_sync(mask,x,d.rs1),bv=__shfl_sync(mask,x,d.rs2);
      U ca=__shfl_sync(mask,x,d.crs1),cb=__shfl_sync(mask,x,d.crs2),oldrd=__shfl_sync(mask,x,d.crd);
      const U address=av+d.imm,relative=address-a.g.lowest;
      const unsigned width=((d.flags>>8)&127)/8;
      const U error=(!flag(d,23)||flag(d,24)||empty_m_violated(a.g,d)) ? 2
        : (!in_log || (flag(d,0) && (lp==a.logs || lp==local_end))) ? 3
        : (flag(d,0) && (relative>=(U(8)<<a.g.kr) || (address&(width-1)))) ? 4 : 0;
      if(error)return error;
      U result;
      DeviceTraceReplay replay=execute(d,av,bv,ca,cb,oldrd,pc,zero,lp,old,index,result,a.g);
      if(rank==d.rd && rank)x=result;
      // The replay is warp-uniform; one lane parks it for lane j.
      if(!rank)stage.rows[j]=replay;
      }
    }
    __syncwarp(mask);
    DeviceTraceReplay saved{};
    if(rank<rows)saved=stage.rows[rank];
    __syncwarp(mask);
    if(rank<rows) {
      const DeviceTraceInstruction d=load_instruction(a.code,saved.index);
      DeviceTraceRow row=expand_row<Z>(d,saved,a.g);
      U i=a.first+first+tile+rank;
      #pragma unroll
      for(unsigned k=0;k<6;++k)reinterpret_cast<U*>(a.replay)[k*a.g.T+i]=row.words[k];
      reinterpret_cast<U*>(a.digits)[i]=row.digits;
      #pragma unroll
      for(unsigned k=0;k<4;++k)stage.bits[k][rank]=row.bits[k];
    }
    __syncwarp(mask);
    #pragma unroll
    for(unsigned k=0;k<4;++k) {
      unsigned flat=32*k+rank;
      if(flat<4*rows)reinterpret_cast<U*>(a.bits)[4*(a.first+first+tile)+flat]=stage.bits[flat%4][flat/4];
    }
    __syncwarp(mask);
  }
  if constexpr(Z) {
    // The id was parked with the hidden state, so the loop does not carry it.
    id=*reinterpret_cast<volatile U*>(&staged.hidden.id);
    start=reinterpret_cast<const U*>(a.payload)+W*id; end=start+W; local_end=end[33]-a.log_base; lp=zlp; zero=__shfl_sync(mask,x,0);
  }
  if(__any_sync(mask,rank && x!=end[rank-1]))return 5;
  if(pc!=end[31] || zero!=end[32] || lp!=local_end)return 5;
  if constexpr(Z) {
    U* summary=reinterpret_cast<U*>(z.summary)+SUMMARY_WORDS*(z.lane_base+id);
    if(rank<6)summary[rank]=staged.hidden.h[rank<3?SLOT_FIRST+rank:rank-3];
    else if(rank==6)summary[6]=staged.hidden.written;
  }
  return 0;
}
__global__ __launch_bounds__(32*DEVICE_TRACE_WARPS_PER_BLOCK,7) void device_trace_expand(DeviceTraceLaunch a) {
  __shared__ DeviceTraceTile stage[DEVICE_TRACE_WARPS_PER_BLOCK];
  U id=U(blockIdx.x)*DEVICE_TRACE_WARPS_PER_BLOCK+(threadIdx.x>>5);
  if(id<a.lanes) {
    U error=expand_chunk<false>(a,id,stage[threadIdx.x>>5]);
    if(!(threadIdx.x&31))reinterpret_cast<U*>(a.status)[id]=error;
  }
}
__global__ __launch_bounds__(32*DEVICE_TRACE_WARPS_PER_BLOCK,7) void device_trace_expand_zicclsm(DeviceTraceLaunchZ a) {
  __shared__ DeviceTraceTileZ stage[DEVICE_TRACE_WARPS_PER_BLOCK];
  U id=U(blockIdx.x)*DEVICE_TRACE_WARPS_PER_BLOCK+(threadIdx.x>>5);
  if(id<a.base.lanes) {
    DeviceTraceTileZ& staged=stage[threadIdx.x>>5];
    U error=expand_chunk<true>(a,id,staged);
    // Reload the parked id, so the chunk loop does not carry it.
    if(!(threadIdx.x&31))reinterpret_cast<U*>(a.base.status)[*reinterpret_cast<volatile U*>(&staged.hidden.id)]=error;
  }
}
__global__ void device_trace_pad(DeviceTraceLaunch a) {
  U i=a.first+U(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<a.g.T || (i==a.first && i==a.g.T)) { U error=pad(a,i);if(error) atomicExch(reinterpret_cast<unsigned long long*>(a.status),error); }
}
extern "C" int binary_jolt_device_trace_setup(unsigned ordinal,U stream,const DeviceTraceSetup* a) {
  cudaError_t e=cudaSetDevice(ordinal);if(e!=cudaSuccess)return int(e);
  e=binary_jolt_preload(device_trace_setup,device_trace_expand,device_trace_pad);if(e!=cudaSuccess)return int(e);
  device_trace_setup<<<unsigned((a->capacity+127)/128),128,0,reinterpret_cast<cudaStream_t>(stream)>>>(*a);return int(cudaGetLastError());
}
__global__ void device_trace_facts(DeviceTraceLaunch a) {
  const U chunk=U(blockIdx.x)*blockDim.x+threadIdx.x;
  if(chunk<a.lanes)fact_chunk(a,chunk);
}
static int launch_device_trace_expand(U stream,const DeviceTraceLaunch* a,unsigned padding) {
  if(a->g.mode&(U(1)<<62)) return launch_device_trace_records(stream,a);
  if(a->g.mode&DEVICE_TRACE_EVENTS_MODE) return launch_device_trace_events(stream,*a);
  if(a->g.mode&DEVICE_TRACE_FACTS_MODE) {
    device_trace_facts<<<unsigned((a->lanes+127)/128),128,0,reinterpret_cast<cudaStream_t>(stream)>>>(*a);
  } else if(padding) {
    device_trace_pad<<<unsigned(((a->g.T-a->first+255)/256) ? ((a->g.T-a->first+255)/256) : 1),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(*a);
  } else device_trace_expand<<<unsigned((a->lanes+DEVICE_TRACE_WARPS_PER_BLOCK-1)/DEVICE_TRACE_WARPS_PER_BLOCK),32*DEVICE_TRACE_WARPS_PER_BLOCK,0,reinterpret_cast<cudaStream_t>(stream)>>>(*a);
  return int(cudaGetLastError());
}
extern "C" int binary_jolt_device_trace_expand(unsigned ordinal,U stream,const DeviceTraceLaunch* a,unsigned padding) {
  cudaError_t e=cudaSetDevice(ordinal);if(e!=cudaSuccess)return int(e);
  if(padding) { e=cudaMemsetAsync(reinterpret_cast<void*>(a->status),0,8,reinterpret_cast<cudaStream_t>(stream));if(e!=cudaSuccess)return int(e); }
  return launch_device_trace_expand(stream,a,padding);
}
extern "C" int binary_jolt_device_trace_expand_kernel(unsigned ordinal,U stream,const DeviceTraceLaunch* a,unsigned padding) {
  cudaError_t e=cudaSetDevice(ordinal);if(e!=cudaSuccess)return int(e);
  return launch_device_trace_expand(stream,a,padding);
}
extern "C" int binary_jolt_device_trace_clear_status(unsigned ordinal,U stream,const DeviceTraceLaunch* a) {
  cudaError_t e=cudaSetDevice(ordinal);if(e!=cudaSuccess)return int(e);
  return int(cudaMemsetAsync(reinterpret_cast<void*>(a->status),0,8,reinterpret_cast<cudaStream_t>(stream)));
}
extern "C" int binary_jolt_device_trace_setup_zicclsm(unsigned ordinal,U stream,const DeviceTraceSetupZ* a) {
  cudaError_t e=cudaSetDevice(ordinal);if(e!=cudaSuccess)return int(e);
  e=binary_jolt_preload(device_trace_setup_zicclsm,device_trace_expand_zicclsm,device_trace_pad);if(e!=cudaSuccess)return int(e);
  device_trace_setup_zicclsm<<<unsigned((a->base.capacity+127)/128),128,0,reinterpret_cast<cudaStream_t>(stream)>>>(*a);
  return int(cudaGetLastError());
}
extern "C" int binary_jolt_device_trace_expand_zicclsm(unsigned ordinal,U stream,const DeviceTraceLaunchZ* a) {
  cudaError_t e=cudaSetDevice(ordinal);if(e!=cudaSuccess)return int(e);
  device_trace_expand_zicclsm<<<unsigned((a->base.lanes+DEVICE_TRACE_WARPS_PER_BLOCK-1)/DEVICE_TRACE_WARPS_PER_BLOCK),
    32*DEVICE_TRACE_WARPS_PER_BLOCK,0,reinterpret_cast<cudaStream_t>(stream)>>>(*a);
  return int(cudaGetLastError());
}
extern "C" int binary_jolt_preload_device_trace_expand() { return int(binary_jolt_preload(device_trace_setup,device_trace_expand,device_trace_pad,device_trace_facts,device_trace_setup_zicclsm,device_trace_expand_zicclsm,device_trace_records_census,device_trace_records_prefix,device_trace_records_scatter)); }
#endif

struct DeviceTraceMemory {
  U source, faces, output;
  U words, face_words, image_offset, image_start, image_words, source_words, mode;
};
constexpr U DEVICE_TRACE_REPLAY_DELTAS = 4, DEVICE_TRACE_FINAL_EXTENT = 5, DEVICE_TRACE_STRADDLE_DELTAS = 6;

struct DeviceTraceRamDeltas {
  const U* replay;
  const U* digits;
  U* output;
  U rows, inc_start, ram_shift, ram_mask, selector_shift, stores;
};

static DeviceTraceRamDeltas ram_deltas(const DeviceTraceMemory& a) {
  return {reinterpret_cast<const U*>(a.source), reinterpret_cast<const U*>(a.faces),
    reinterpret_cast<U*>(a.output), a.words, a.face_words, a.image_offset, a.image_start,
    a.image_words, a.source_words};
}

DEVICE_TRACE_FN void xor_ram_word(U* output, U address, U delta) {
  if (!delta) return;
#ifdef DEVICE_TRACE_HOST_ONLY
  output[address] ^= delta;
#else
  atomicXor(reinterpret_cast<unsigned long long*>(output + address), delta);
#endif
}
DEVICE_TRACE_FN void apply_ram_delta(const DeviceTraceRamDeltas& a, U row) {
  const U digits = a.digits[row], selector = digits >> a.selector_shift;
  if (selector >= 64 || !(a.stores & (U(1) << selector))) return;
  const U delta = a.replay[a.inc_start + row];
  if (!delta) return;
  const U address = (digits >> a.ram_shift) & a.ram_mask;
  // The XOR of the replayed pre/post differences telescopes across stores to
  // the same word, including word zero, independently of their launch order.
  xor_ram_word(a.output, address, delta);
}
DEVICE_TRACE_FN void memory_row(const DeviceTraceMemory& a, U i) {
  if (a.mode == DEVICE_TRACE_STRADDLE_DELTAS) {
    const U* record = reinterpret_cast<const U*>(a.source) + EVENT_STRADDLE_WORDS * i;
    const U address = record[1];
    if (uint32_t(record[0]) >= a.source_words || address >= a.image_words - 1) return;
    U* output = reinterpret_cast<U*>(a.output);
    xor_ram_word(output, address, record[4]);
    xor_ram_word(output, address + 1, record[5]);
    return;
  }
  if(a.mode==3) {
    const U* sparse=reinterpret_cast<const U*>(a.source);
    reinterpret_cast<U*>(a.output)[sparse[2*i]]=sparse[2*i+1];
    return;
  }
  U value=0;
  if(a.mode==1) {
    if(i<a.face_words) value=reinterpret_cast<const U*>(a.faces)[i];
    else if(i>=a.image_offset && i-a.image_offset<a.image_words) {
      U index=a.image_start+i-a.image_offset;
      if(index>=a.image_start && index<a.source_words) value=reinterpret_cast<const U*>(a.source)[index];
    }
  } else if(a.mode==2) value=reinterpret_cast<const U*>(a.source)[i];
  reinterpret_cast<U*>(a.output)[i]=value;
}
#ifdef DEVICE_TRACE_HOST_ONLY
extern "C" void binary_jolt_device_trace_host_memory(const DeviceTraceMemory* a) {
  if (a->mode == DEVICE_TRACE_REPLAY_DELTAS) {
    const auto replay = ram_deltas(*a);
    for (U row = 0; row < replay.rows; ++row) apply_ram_delta(replay, row);
  } else if (a->mode == DEVICE_TRACE_FINAL_EXTENT) {
    const U* source = reinterpret_cast<const U*>(a->source);
    U extent = a->words;
    while (extent && !source[extent - 1]) --extent;
    U* reply = reinterpret_cast<U*>(a->output);
    reply[0] = extent;
    reply[1] = source[0];
  } else {
    for (U i = 0; i < a->words; ++i) memory_row(*a, i);
  }
}
#else
__global__ void device_trace_memory(DeviceTraceMemory a) { U i=U(blockIdx.x)*blockDim.x+threadIdx.x;if(i<a.words)memory_row(a,i); }
__global__ void device_trace_final_ram_deltas(DeviceTraceRamDeltas a) {
  const U row = U(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row < a.rows) apply_ram_delta(a, row);
}

DEVICE_TRACE_FN U warp_max_extent(U extent) {
  for (unsigned offset = 16; offset; offset >>= 1) {
    const U other = __shfl_xor_sync(0xffffffffu, (unsigned long long)extent, offset);
    if (other > extent) extent = other;
  }
  return extent;
}

__global__ void device_trace_final_ram_extent(DeviceTraceMemory a) {
  const U* source = reinterpret_cast<const U*>(a.source);
  U* reply = reinterpret_cast<U*>(a.output);
  __shared__ U warps[8];
  const unsigned lane = threadIdx.x & 31;
  U extent = 0;
  for (U i = U(blockIdx.x) * blockDim.x + threadIdx.x; i < a.words; i += U(gridDim.x) * blockDim.x) {
    if (source[i]) extent = i + 1;
  }
  extent = warp_max_extent(extent);
  if (!lane) warps[threadIdx.x >> 5] = extent;
  __syncthreads();
  if (threadIdx.x < 32) {
    extent = warp_max_extent(lane < 8 ? warps[lane] : 0);
    if (!lane && extent) atomicMax(reinterpret_cast<unsigned long long*>(reply), extent);
  }
  if (!blockIdx.x && !threadIdx.x) reply[1] = source[0];
}

extern "C" int binary_jolt_device_trace_memory(unsigned ordinal,U stream,const DeviceTraceMemory* a) {
  cudaError_t e=cudaSetDevice(ordinal);if(e!=cudaSuccess)return int(e);
  const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  const U blocks = (a->words + 255) / 256;
  if (a->mode == DEVICE_TRACE_REPLAY_DELTAS) {
    e = binary_jolt_preload(device_trace_final_ram_deltas);
    if (e != cudaSuccess) return int(e);
    device_trace_final_ram_deltas<<<unsigned(blocks), 256, 0, cuda_stream>>>(ram_deltas(*a));
  } else if (a->mode == DEVICE_TRACE_FINAL_EXTENT) {
    e = binary_jolt_preload(device_trace_final_ram_extent);
    if (e != cudaSuccess) return int(e);
    e = cudaMemsetAsync(reinterpret_cast<void*>(a->output), 0, sizeof(U), cuda_stream);
    if (e != cudaSuccess) return int(e);
    device_trace_final_ram_extent<<<unsigned(blocks < 4096 ? blocks : 4096), 256, 0, cuda_stream>>>(*a);
  } else {
    e = binary_jolt_preload(device_trace_memory);
    if (e != cudaSuccess) return int(e);
    device_trace_memory<<<unsigned(blocks), 256, 0, cuda_stream>>>(*a);
  }
  return int(cudaGetLastError());
}
#endif
