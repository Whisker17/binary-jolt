#!/usr/bin/env python3
"""Capture-ROM alternatives and bytecode geometry estimates from the current layout."""
import argparse
import copy
import random
import sys
from pathlib import Path
sys.dont_write_bytecode = True
import binary_jolt_misaligned_capture as cap
import binary_jolt_configuration_counts as cc
import binary_jolt_fixture as D
M = cap.MASK64
WIDTH = dict([(o,w) for o,w,_ in cap.LOADS] + cap.STORES)


def word_load(rd, width=8, signed=False, spare=True):
    p = [('CAPADDR',), ('CAPRET',), ('ADDI',rd,0,-8)]
    if spare:
        p += [('AND',rd,rd,34), ('LD',32,rd,0), ('LD',35,rd,8), ('SLLI',rd,34,3)]
        high = 35
    else:
        p += [('AND',32,rd,34), ('SLLI',rd,34,3), ('LD',34,32,8), ('LD',32,32,0)]
        high = 34
    p += [('SRL',32,32,rd), ('SUB',rd,0,rd), ('SLL',rd,high,rd), ('OR',rd,rd,32)]
    if width < 8:
        # ADDIW sign extends a word in one instruction. Other extensions take two.
        if width == 4 and signed:
            p += [('ADDIW',rd,rd,0)]
        else:
            p += [('SLLI',rd,rd,64-8*width), ('SRAI' if signed else 'SRLI',rd,rd,64-8*width)]
    return p


def word_store(rs, width, fixed=False):
    r = 1 if fixed else rs or 1
    p = [('CAPADDR',), ('CAPRET',), ('ADD',35,0,r), ('SLLI',r,34,3), ('SUB',r,0,r)]
    data = 35 if rs == r else rs
    if width < 8:
        p += [('SLLI',32,data,64-8*width), ('SRLI',32,32,64-8*width)]
        data = 32
    p += [('SRL',32,data,r), ('ADDI',r,0,-8), ('AND',r,r,34),
          ('LD',37,r,8), ('ADDI',38,r,8), ('SLLI',r,34,3)]
    if width < 8:
        p += [('ADDI',r,r,8*width-64)]
    p += [('SRL',37,37,r), ('SLL',37,37,r), ('ADD',r,0,37),
          ('OR',r,r,32), ('SD',r,38,0), ('ADD',r,0,35)]
    return p


def bodies(loads=(), stores=(), spare=True, fixed=False):
    result = cap.handlers()
    for (op,reg) in result:
        if op in loads:
            result[op,reg] = word_load(reg,WIDTH[op],op in ('LH','LW'),spare)
        elif op in stores:
            result[op,reg] = word_store(reg,WIDTH[op],fixed)
    return result


def graph(h):
    nodes = {0:(('RETURN',),None)}
    intern, entries = {}, {}
    for key, body in h.items():
        successor = 0
        for ins in reversed(body):
            cell = ins, successor
            if cell not in intern:
                intern[cell] = len(nodes)
                nodes[intern[cell]] = cell
            successor = intern[cell]
        entries[key] = successor
    return entries,nodes


def ports(ins):
    """Actual normalized ports, including the legacy byte-model pseudo operations."""
    op,*a = ins
    if op in ('CAPADDR','CAPRET'):
        return (0,0,34 if op == 'CAPADDR' else 36)
    if op == 'LOAD': return (0,34,a[0])
    if op == 'STORE': return (0,34,a[0])
    if op == 'COPY': return (a[1],0,a[0])
    if op in ('SHL','SHR'): return (0,a[0],a[0])
    if op == 'OR' and len(a)==2: return (a[0],a[1],a[0])
    d,s,t = a
    if op in ('LD','SD'): return (0,s,d)
    if op in ('SLL','SRL'): return (t,s,d)
    if op in ('SLLI','SRLI','SRAI'): return (0,s,d)
    if op in ('ADDI','ADDIW'): return (s,0,d)
    return (s,t,d)


def check_semantics(h):
    rng = random.Random(39147)
    entries,nodes = graph(h)
    reached = {0}
    cases = 0
    for (op,reg),body in h.items():
        at,path,seen = entries[op,reg],[],set()
        while at:
            assert at not in seen
            seen.add(at)
            ins,at = nodes[at]
            path.append(ins)
        assert path == body
        reached |= seen
        zero = op.endswith('_X0')
        w = int(op[4]) if zero else WIDTH[op]
        store = op.startswith('S')
        for offset in range(9-w,8):
            # Boundary and random data, aliased and distinct bases, and x0 bases.
            for alias in (False,True,None):
                for pattern in (0,M,1<<63,0x8080808080808080,None):
                    low = 0 if alias is None else (rng.getrandbits(32)<<16)
                    rel = 16+offset
                    ea = low+rel
                    regs = [0]+[rng.getrandbits(64) if pattern is None else pattern for _ in range(63)]
                    base = 0 if alias is None else (reg if alias and reg else reg%31+1)
                    imm = ea if not base else rng.randrange(-2048,2048)
                    if base: regs[base] = (ea-imm)&M
                    assert (regs[base]+imm)&M == ea
                    mem = bytearray(rng.getrandbits(8) if pattern is None else (pattern>>(8*(i%8)))&255 for i in range(64))
                    expected,em = regs[:32],mem[:]
                    if store:
                        em[rel:rel+w] = regs[reg].to_bytes(8,'little')[:w]
                        mem[rel:24] = regs[reg].to_bytes(8,'little')[:8-offset]
                    elif reg:
                        expected[reg] = int.from_bytes(mem[rel:rel+w],'little',signed=op in ('LH','LW'))&M
                    nonce=regs[33]
                    for j,ins in enumerate(body):
                        a,b,d=ports(ins)
                        assert 0 <= a < 32, ('scratch in RS1',ins)
                        assert 0 <= b < 64 and 0 <= d < 64
                        assert d != 33
                        name,*x=ins
                        if name=='CAPADDR':
                            assert j==0
                            regs[34]=ea
                        elif name=='CAPRET':
                            assert j==1
                            regs[36]=0x10004
                        elif name=='LOAD':
                            dst,delta,sign=x
                            value=mem[regs[34]-low+delta]
                            regs[dst]= (value-256 if sign and value&128 else value)&M if dst else 0
                        elif name=='STORE': mem[regs[34]-low+x[1]]=regs[x[0]]&255
                        elif name=='COPY': regs[x[0]]=regs[x[1]]
                        elif name=='SHL': regs[x[0]]=(regs[x[0]]<<x[1])&M
                        elif name=='SHR': regs[x[0]]>>=x[1]
                        elif name=='OR' and len(x)==2: regs[x[0]]|=regs[x[1]]
                        else:
                            dst,s,t=x
                            v=regs[s]
                            if name in ('LD','SD'):
                                address=v+t-low
                                assert address%8==0 and 0<=address<=len(mem)-8
                                if name=='SD': mem[address:address+8]=regs[dst].to_bytes(8,'little')
                                elif dst: regs[dst]=int.from_bytes(mem[address:address+8],'little')
                                continue
                            if name=='ADD': value=v+regs[t]
                            elif name=='SUB': value=v-regs[t]
                            elif name=='AND': value=v&regs[t]
                            elif name=='OR': value=v|regs[t]
                            elif name in ('ADDI','ADDIW'):
                                value=v+t
                                if name=='ADDIW': value=(value&0x7fffffff)-(value&0x80000000)
                            elif name in ('SLL','SRL'):
                                n=regs[t]&63
                                value=v<<n if name=='SLL' else v>>n
                            elif name=='SLLI': value=v<<t
                            elif name=='SRLI': value=v>>t
                            elif name=='SRAI': value=(v-(1<<64) if v>>63 else v)>>t
                            else: raise AssertionError(ins)
                            if dst: regs[dst]=value&M
                        assert regs[0]==0
                    assert regs[:32]==expected,(op,reg,offset,alias,pattern)
                    assert mem==em,(op,reg,offset,alias,pattern)
                    assert regs[33]==nonce and regs[36]==0x10004
                    cases+=1
    assert reached==set(nodes) and len(entries)==254
    return cases

def byte_bodies():
    result = cap.handlers()
    for rd in range(1,32):
        body = [('CAPADDR',), ('CAPRET',), ('LOAD',rd,7,False)]
        for offset in reversed(range(7)):
            body += [('SHL',rd,8), ('LOAD',32,offset,False), ('OR',rd,32)]
        result['LD',rd] = body
    return result

MIXES = {
    'adopted': bodies(),
    'bytes': byte_bodies(),
    'word LD candidate': bodies(('LD',)),
    'word LD without x35': bodies(('LD',),spare=False),
    'word LD and LW': bodies(('LD','LW')),
    'word LD, LW and LWU': bodies(('LD','LW','LWU')),
    'all word loads': bodies(tuple(o for o,_,_ in cap.LOADS)),
    'word SD': bodies(stores=('SD',)),
    'word SW': bodies(stores=('SW',)),
    'word SH': bodies(stores=('SH',)),
    'word LD and SD': bodies(('LD',),('SD',)),
    'fixed-temp word SD': bodies(stores=('SD',),fixed=True),
    'word LD and fixed-temp SD': bodies(('LD',),('SD',),fixed=True),
}


def geometry(name, freed=0, sparse=None, kind_lanes=0, selector_bits=None):
    c=copy.copy(cc.configuration(name))
    c.variants-=freed
    c.selector_bits=selector_bits or cc.ceil_log2(c.variants)
    def fields(n):
        f=c.lane_fields(n)
        if sparse is not None:
            f=[(k,31+sparse if k in ('RS2','RD') else v) for k,v in f]
        if kind_lanes: f.append(('ACCESS_KIND',kind_lanes))
        return f
    # The static bytecode table has one sheet and no variant padding (bytecode lanes
    # spec, Part E). An option whose compact lanes exceed 256 does not fit it.
    c.lanes=fields(c.variants)
    c.sheets=1
    c.lanes_used=sum(v for _,v in c.lanes)
    c.fits=c.lanes_used<=256
    c.lanes_live=c.lanes_used-dict(c.lanes)['VARIANT']+c.variants
    c.row_bits=cc.configuration(name).row_bits+(1<<c.selector_bits)-64+kind_lanes
    # Extra scratch names here price static row bits and lanes only.
    if sparse is not None:
        c.row_bits+=2*(sparse-len(c.hidden))
        c.register_lanes=31+sparse
    c.b_max=cc.configuration(name).b_max
    return c


def pair_models():
    T=cc.term
    r1,r2,imm,rd=cc.RS1,cc.RS2,cc.IMM,cc.RD
    out=[]
    for name,w in [('ADD',64),('ADDW',32)]:
        f=lambda s:[T(s,0,64-w,w)]
        dest=rd if w==64 else [T('RdWriteValue',0,0,32),T('RdWriteValue',31,32,32,True)]
        make=lambda right:dict(rails=('Adder',f('Rs1Value'),right,f('RdWriteValue')),rd=dest)
        out.append((name,make(f('Rs2Value')),make(f('Imm')),make(f('Rs2Value')+f('Imm'))))
    for name in ('AND','OR','XOR'):
        def make(right):
            if name=='XOR': return dict(rails=('None',),rd=r1+right)
            return dict(rails=('And',r1,right,rd if name=='AND' else rd+r1+right),rd=rd)
        out.append((name,make(r2),make(imm),make(r2+imm)))
    for name in ('SLT','SLTU'):
        sign=[T('One',0,63,1,True)] if name=='SLT' else []
        bit=[T('RdWriteValue',0,0,1)]
        make=lambda right:dict(rails=('Compare',[r1+sign,right+sign],bit),rd=bit)
        out.append((name,make(r2),make(imm),make(r2+imm)))
    for name in ('SLL','SRL','SRA','SLLW','SRLW','SRAW'):
        w=5 if name.endswith('W') else 6
        make=lambda sources:dict(rails=('None',),control=[T('Pos',0,5,6)]+[T(s,0,5,w) for s in sources])
        out.append((name,make(['Rs1Value']),make(['Imm']),make(['Rs1Value','Imm'])))
    return out


def tensor_deltas():
    model=cc.Model(20,20)
    return [(n,model.entries(a)+model.entries(b),model.entries(c),model.entries(c)-model.entries(a)-model.entries(b)) for n,a,b,c in pair_models()]


def metrics(h):
    e,n=graph(h)
    scratch=sorted({r for body in h.values() for ins in body for r in ports(ins) if r>=32})
    cycles={op:len(body)+1 for (op,_),body in h.items()}
    return len(n),len(e),max(map(len,h.values()))+2,scratch,cycles


def check():
    cap.check_handlers()
    assert metrics(MIXES['bytes'])[:3]==(1439,254,26)
    for h in MIXES.values(): check_semantics(h)
    assert metrics(MIXES['word LD candidate'])[0]==1315
    assert metrics(MIXES['word LD candidate'])[4]['LD']==12
    assert metrics(MIXES['word LD without x35'])[4]['LD']==12
    assert metrics(MIXES['word LD and LW'])[4]['LW']==13
    assert metrics(MIXES['word LD, LW and LWU'])[4]['LWU']==14
    assert metrics(MIXES['word SD'])[4]['SD']==18
    assert metrics(MIXES['word SW'])[4]['SW']==21
    assert metrics(MIXES['word SH'])[4]['SH']==21
    for bad in [('ADD',32,34,0),('SLL',32,34,35),('ADDI',32,34,1)]:
        assert ports(bad)[0]>=32
    assert len(pair_models())==13
    expected_rom = [1315,1439,1315,1315,1594,1718,2245,1737,1838,1842,1737,1407,1407]
    assert [metrics(h)[0] for h in MIXES.values()] == expected_rom
    assert [metrics(h)[2] for h in MIXES.values()] == [20,26,20,20,20,20,20,19,22,22,19,19,19]
    assert all(check_semantics(h)==12420 for h in MIXES.values())
    assert graph(MIXES['adopted']) == cap.rom_graph()
    assert sum(d for _,_,_,d in tensor_deltas()) == -4791
    # Check every merged Form against its original Form with the inactive source zero.
    def forms(line):
        rail=line['rails']
        fs=[]
        if rail[0] in ('Adder','And'): fs.extend(rail[1:])
        elif rail[0]=='Compare': fs.extend(rail[1]); fs.append(rail[2])
        return fs+[line.get('rd',[]),line.get('control',[])]
    def evaluate(form,values):
        result=0
        for term in form:
            for out,source,bit in cc.wires(term):
                result ^= ((values[source]>>bit)&1)<<out
        return result
    rng=random.Random(182)
    for name,a,b,c in pair_models():
        for _ in range(128):
            values={k:rng.getrandbits(64) for k in ('Rs1Value','Rs2Value','RdWriteValue','Imm','Pos')}
            values['One']=1
            for original,inactive in ((a,'Imm'),(b,'Rs1Value' if name.startswith('S') and name not in ('SLT','SLTU') else 'Rs2Value')):
                v=dict(values); v[inactive]=0
                assert [evaluate(f,v) for f in forms(original)] == [evaluate(f,v) for f in forms(c)]
    # Lane models obey the same one-sheet rule: compact lanes, no variant padding.
    for isa in ('rv64i_zicclsm',cc.ALL_ON):
        for freed in (-1,0,1,3,12,13):
            for sparse in (None,3,4,5,6,7):
                for kinds in (0,3,15):
                    c=geometry(isa,freed,sparse,kinds)
                    assert c.lanes_used==sum(n for _,n in c.lanes)
                    assert c.lanes_live==c.lanes_used
                    assert c.selector_bits==cc.ceil_log2(c.variants)
                    assert c.fits==(c.lanes_live<=256*c.sheets)
                    assert c.static_rows_exponent(20,22)==20+c.sheets
    for v in cap.ELFS.values():
        n=v['counts']['TEXT']-v['zero_halfwords']
        other=25*v['custom'].get('0b/0/1',0)
        for h in MIXES.values():
            total=n+other+metrics(h)[0]
            b=cc.ceil_log2(total)
            assert 1<<(b-1)<total<=1<<b

    for name in ('rv64i_zicclsm',cc.ALL_ON):
        c=geometry(name)
        original=cc.configuration(name)
        assert (c.lanes_used,c.row_bits,c.sheets)==(original.lanes_used,original.row_bits,original.sheets)
    c=geometry(cc.ALL_ON,selector_bits=7)
    # Widening the selector adds 64 row bits without changing the compact lane count.
    assert (c.variants,c.selector_bits,c.lanes_used,c.row_bits,c.sheets)==(46,7,210,483,1)
    # The port cutover and fused Zicclsm removed scratch and capture weights. The register equality table now covers 32 addresses.
    assert cc.front_end_values(c)['setup6a']==(182,288)
    # Fused Zicclsm removed the standalone ROM's Exit lane. Each extra name adds two lanes.
    assert geometry('rv64i_zicclsm',sparse=3).lanes_used==213
    assert geometry('rv64im_zicclsm',sparse=4).lanes_live==216
    # XOR superposition is equal to either operand under trusted exclusivity.
    rng=random.Random(871)
    for _ in range(1000):
        a=rng.getrandbits(64); b=rng.randrange(-2048,2048)&M
        for x,y in ((a,0),(0,b)):
            assert x^y==(x+y)&M
            assert ((x^y)&31)==((x+y)&31)
    # Per-pair common wires disappear once; retained operand wires remain.
    assert all(new < old and delta==new-old for _,old,new,delta in tensor_deltas())


def report():
    table=cap.mdtable
    rows=[]
    for name,h in MIXES.items():
        rom,entries,block,scratch,cy=metrics(h)
        rows.append([name,rom,rom-cap.rom_size(),entries,block,','.join(map(str,scratch)),
                     '/'.join(str(cy[o]) for o in ('LH','LHU','LW','LWU','LD','SH','SW','SD','LOAD8_X0')),check_semantics(h),'Pass; normalized ports','`scripts/binary_jolt_misaligned_options.py:18`'])
    print('# Misaligned-access options\n')
    print('The handler comparisons use the predecessor capture ROM, whose LD body uses no x35. The selector and sparse lane estimates use the current fused Zicclsm layout. The checker executes every handler entry at every straddling offset with aliased, distinct and zero bases, boundary patterns and seeded random data. It checks full architectural state, RAM, protected scratch, aligned internal word accesses and normalized register ports.\n')
    print(table(['Option','ROM rows','Delta','Entries','Largest block','Scratch names (x prefix)','Extra cycles LH/LHU/LW/LWU/LD/SH/SW/SD/x0','Semantic cases','Feasibility','Evidence'],rows))
    print('\nThe adopted LD body is valid. Its address capture makes destination/base aliasing safe. The word load without the extra scratch computes the aligned base directly into x32, computes the amount, reads the high word over the address capture, then reads the low word over its base temporary. The script contains the complete bodies. ADDIW gives signed word extension in one instruction, so word LW ties bytes; unsigned word extension needs both shifts. Halfword word reconstruction loses. Byte tails still share across widths, so a local cycle tie does not imply a ROM win.\n')
    print('The store candidate relies on the origin having already written the low intersection. It saves the nonzero source register, or borrows an architectural register for a zero source. It shifts the saved data to the high intersection, reads the high word, clears its low intersection using a right/left shift pair, ORs the new bytes, stores the aligned high word and restores the borrowed register. Narrow stores first truncate the data and adjust the high-intersection length. This requires extra scratch for the saved register, old high word and high address. The improved store always borrows the same architectural register. Other sources remain directly readable through RS2; only an aliased source uses the saved copy. This keeps the cycle count and shares the long suffix across all data registers.\n')
    print('The predecessor ROM uses word LD without x35 and byte bodies elsewhere. Word LD with x35 matches the adopted 12 extra cycles and 1,315 ROM rows, but needs one more scratch register, which costs two static lanes. It is dominated by the adopted body. Word LW ties byte cycles with more ROM; LWU and halfword word loads cost more cycles. They flip with better truncation or sharing, or a measured workload that repays their extra static cost. Word stores use extra scratch; fixed-temp SD saves one cycle at 92 extra ROM rows against adopted LD. They flip when store volume repays the ROM and sheet cost or scratch is already present. Narrow word stores need a cheaper mask or shift sequence to win.\n')
    print('The following listings are generated from the checked model. Registers are numeric names; LD/SD operands are destination-or-data, base, byte offset. Captures and the common return are included.\n')
    listing=[]
    for label in ('word LD candidate','word LD without x35','fixed-temp word SD','word SW'):
        op='LD' if 'LD' in label else ('SD' if label=='fixed-temp word SD' else 'SW')
        listing.append([label,'<br>'.join(' '.join(map(str,ins)) for ins in MIXES[label][op,1]+[('RETURN',36)])])
    print(table(['Checked body for architectural register x1','Instruction sequence'],listing))
    print('Each additional scratch name costs no dense lane while it remains inside the existing register domain. A sparse map costs one RS2 lane and one RD lane per name. This study conservatively gives both ports every used scratch name.\n')
    er=[]
    for elf,v in cap.ELFS.items():
        n=v['counts']['TEXT']-v['zero_halfwords']; other=25*v['custom'].get('0b/0/1',0)
        for label in ('bytes','word LD candidate','word LD without x35','word LD and fixed-temp SD'):
            rom=metrics(MIXES[label])[0]
            er.append([elf,label,n,other,rom,n+other+rom,cc.ceil_log2(n+other+rom)])
    print(table(['ELF','Mix','Decoded rows proxy','Known X_other','ROM','Total static rows','b'],er))
    print('\nNo dead-code pruning is assumed. The retained counts are static instruction-site observations, not dynamic executions. They do not establish a straddle rate. Extra cycles per straddle are in the handler table and apply equally to each ELF. The x0 aggregate cannot be assigned to individual widths from these observations.\n')
    print(table(['ELF']+list(WIDTH)+['x0 aggregate'],[[n]+[e['counts'].get(o,0) for o in WIDTH]+[e['counts'].get('X0','unrecorded')] for n,e in cap.ELFS.items()]))
    print('\n## Selector headroom\n')
    options=[('baseline',0,0),('7-bit selector',0,0),('undo register/immediate merges',-13,0),('zero-destination loads',3,3),('all memory widths, separate load/store/x0',12,15),('undo LUI lowering',-1,0),('ECALL/EBREAK alternative',1,0)]
    rr=[]
    for label,freed,kinds in options:
        c=geometry(cc.ALL_ON,freed,kind_lanes=kinds,selector_bits=7 if label=='7-bit selector' else None)
        rr.append([label,freed,c.variants,c.selector_bits,c.lanes_used,c.lanes_live,'yes' if c.fits else 'no',c.row_bits,kinds, 'Requires kind authentication' if kinds else 'Expressible; see text', '`crates/binary-jolt-arith/src/decode.rs:265`; `scripts/binary_jolt_configuration_counts.py:111`'])
    print('All rows below use configuration `'+cc.ALL_ON+'`. Option labels are transformations, not new configuration names. Memory-field costs use explicit one-hot lanes with an implicit no-access value.\n')
    print(table(['Option','Variants freed','Variants','Selector bits','Used lanes','Live lanes','Fits one sheet','Row bits','New kind lanes','Feasibility','Evidence'],rr))
    fr=[]
    for label,freed,kinds in options:
        c=geometry(cc.ALL_ON,freed,kind_lanes=kinds,selector_bits=7 if label=='7-bit selector' else None); v=cc.front_end_values(c)
        v['from_columns']={mode:tuple(x+kinds for x in bounds) for mode,bounds in v['from_columns'].items()}
        fr.append([label,c.variants,v['eq3a'],v['idle3a'],*v['setup6a'],str(v['from_columns']['committed']),str(v['from_columns']['public']),v['wire_3b'],v['handoff'],v['columns'],v['coefficients']])
    print('\n'+table(['Option','Variants','Router eq setup M','Idle M','Bytecode eq M','Weighting M','Committed from_columns M bounds','Public bounds','Router wire FE','Handoff FE','Column FE','Coefficients'],fr))
    print('\nWidening the selector changes its short-space interval from `[10,16)` to `[10,17)`. The idle coordinate is coordinate sixteen, not source word ten. Variant selector binding gains one active round in place of its idle round; the common router sum-check retains its short-space round count. Other routers keep their slot placement. Padding does not add nonzero tensor entries for existing variants. The new variant has no defined tensor cost until its semantics are specified.\n')
    print(table(['Source geometry','Value'],[['First capture source index',13*64],['Largest capture source index',15*64-1],['Largest committed source index',512+64+17+cc.maximum_ram_indicator_columns()-1],['Source capacity',1<<10],['Common short variables',17],['Baseline selector rounds',6],['Widened selector rounds',7],['Unchanged existing Variant-entry delta',0],['Example additional NOOP Variant entries',cc.Model(20,20).entries(dict(rails=('None',)))]]))
    print('\nEvidence: `scripts/binary_jolt_configuration_counts.py:111`, `:366`, `:575`; `crates/binary-jolt-verifier/src/public/routes.rs:105`, `:182`, `:249`. The capture source indices in the table describe the predecessor ROM.\n')
    print('Register/immediate merging is expressible as two overlapping Terms in one Form. Their field sum is XOR. Under trusted preprocessing one operand is zero, so the combined word equals the intended operand. An Adder rail still enforces integer addition between its left word and this combined right word. It does not turn field addition into integer addition. OR must also combine both sources in its output identity. Compare needs combined signed and unsigned key forms; the sign-flip constant occurs once. SLTIU compares unsigned against the sign-extended immediate, not a zero-extended immediate. Word arithmetic uses low-word inputs and sign-extends the result. Word shifts use the low amount bits and retain their word sign-extension semantics.\n')
    print('Source normalization already zeros absent registers and register-form immediates. The unconditional shift-port normalization is applied before emitting a merged row. Source encoding range checks and the trusted static derivation must remain enforced in both program modes. A prover-controlled choice of arbitrary nonzero operands would invalidate this argument. No extra lane or dynamic zero constraint is needed under the stated trusted preprocessing model. The Shift metadata currently stores a single Source, so its descriptor/helper needs adaptation even though its control Form can already express the XOR. Compare KeyKind definitions and their consumers must be updated consistently.\n')
    print(table(['Pair family','Separate Variant entries','Merged entries','Delta'],tensor_deltas()+[('Total',sum(x[1] for x in tensor_deltas()),sum(x[2] for x in tensor_deltas()),sum(x[3] for x in tensor_deltas()))]))
    print('\nThese are Variant-tensor deltas at the reference layout, including cancellation of repeated wires. Shift output tensors remain unchanged. Compare tensors need the combined key definitions. No new source word or router dimension is required. Evidence: `crates/binary-jolt-arith/src/decode.rs:173`, `:265`, `:447`, `:486`, `:563`, `:644`; `crates/binary-jolt-arith/src/variant.rs:557`; `crates/binary-jolt-arith/src/bytecode.rs:82`, `:125`; `crates/binary-jolt-verifier/src/public/routes.rs:448`, `:1178`.\n')
    model=cc.Model(20,20)
    load=dict(rails=('Adder',cc.RS2,cc.IMM,cc.RAM_ADDRESS))
    store=dict(load,store=True)
    ln,sn=model.entries(load),model.entries(store)
    print(table(['Memory merge','Removed duplicate Variant rows','Variant-entry delta','New authenticated kind lanes'],[['x0 loads',3,-3*ln,3],['load/store/x0 classes',12,-9*ln-3*sn,15]]))
    print('\nAccess kind currently comes from Variant::kind_digit and bytecode weighting, not an independent static lane and not an explicit Variant-tensor output. With zicclsm the address rail is common across widths, while Memory selects width, signedness and straddle/hold behavior. A merge can retain separate load, store and zero-destination classes, but it must move the kind authentication to bytecode lanes, update source adapters and replace variant-based memory-kind enumeration. The x0-only option uses the existing non-byte zero-load kinds. Its byte-width case keeps the implicit no-kind value. Trusted preprocessing binds that case to the merged x0 class, which also authenticates the address; no byte straddle is possible. The full option uses the existing kind universe, including the memory-family kind. The table prices static lane/row storage; the existing access-kind bytecode coefficient can bind those lanes to the Memory selector, with legal class/kind combinations enforced by trusted preprocessing. The kind universe and selector width stay unchanged, so the equality-table setup and weighting-table sizes stay unchanged. The front-end table charges one additional from_columns product per new lane; no additional claim, coefficient tag or dynamic zero-field constraint is needed. The implementation must replace the old variant-derived access weights consistently. Existing Term/Form routing can express the unchanged address/output maps, but the current Variant-only Access metadata cannot express a runtime kind. Evidence: `crates/binary-jolt-arith/src/variant.rs:236`, `:500`; `crates/binary-jolt-arith/src/decode.rs:588`; `crates/binary-jolt-verifier/src/public/routes.rs:586`; `crates/binary-jolt-verifier/src/public/bytecode.rs:241`.\n')
    print('The predecessor ROM used separate CAPADDR and CAPRET variants. One enforces integer base-address addition and the other copies a different delayed word. Both sources can be nonzero, and neither capture has an exclusive zero operand. A merge would require a mode selector and gated equations or a redesigned capture protocol.\n')
    stop=model.entries(dict(rails=('None',),next=[cc.term('PC',0,0,64)]))
    print(table(['Other merge','Variants freed','Variant-entry delta','New lanes'],[['ECALL/EBREAK alternative',1,-stop,0],['LUI lowering, adopted',1,-model.entries(dict(rails=('None',),rd=cc.IMM)),0]]))
    print('\nECALL and EBREAK have identical forms and operand shapes in this arithmetization. The protocol keeps them separate deliberately for future distinct functions. LUI instead always lowers to merged ADD with first operand x0, absent Rs2 x0 and Imm the sign-extended upper immediate. Trusted preprocessing and the canonical identity bind this in both modes. SourceInstructionKind and the source map preserve the original encoding and the trace adapter reports that original kind; the source backend rejects either when reached. The proof termination and I/O checks read final RAM, not the trap identity. JAL and JAL_X0 cannot directly merge because the link write differs. LUI lowering is the adopted preprocessing rewrite; adding zero to the sign-extended upper immediate gives exactly the LUI word. Evidence: `crates/binary-jolt-arith/src/decode.rs:720`; `crates/binary-jolt-arith/src/variant.rs:357`.\n')
    print('The 13 register/immediate pairs are merged and LUI is lowered in the baseline. ECALL and EBREAK stay separate for future distinct functions. Their merge remains a costed alternative, freeing one variant and 257 Variant entries; it flips only if those functions are fixed as identical. A 7-bit selector adds 64 semantic row bits and activates one idle round. The one-sheet encoding pads no variant lanes, so stored lanes follow catalogue growth and must stay within 256. Memory merges remain rejected because kind lanes need authentication; they flip only if that machinery is supplied and the measured tradeoff pays.\n')
    print('## Sparse register lanes\n')
    sr=[]
    for isa in ('rv64i_zicclsm',cc.ALL_ON):
        for label in ('bytes','word LD candidate','word LD without x35','word LD and fixed-temp SD'):
            scratch=len(metrics(MIXES[label])[3])+int(cc.configuration(isa).memory)
            for freed in (0,-13):
                c=geometry(isa,freed,sparse=scratch)
                sr.append([isa,label,freed,scratch,31+scratch,c.lanes_used,c.lanes_live,'yes' if c.fits else 'no',c.row_bits,c.b_max,c.static_rows_exponent(20,22)])
    print(table(['Configuration','Mix','Additional variants freed','Scratch names','Each RS2/RD lanes','Used','Live','Fits one sheet','Row bits','b_max','b_s reference'],sr))
    print('\nThe scratch estimates add two static lanes and two row bits per extra register name to the fused layout. A descriptor that adds scratch above x31 also needs a larger register address domain. This table prices static storage only.\n')
    ledger=cc.load_analysis(cc.ROOT)
    opening=[float(ledger.johnson_rows().static_row(b)['bytes']) for b in (21,22)]
    assert [round(x,3) for x in opening]==[104055.236,114291.537]
    print(table(['Static quantity','One sheet','Two sheets','Saving'],[['b_max',28,27,'one more bytecode exponent'],['b_s at b=20, m=22',21,22,1],['Committed column FE',256,512,256],['Committed column bytes',4096,8192,4096],['Expected static PCS opening bytes',f'{opening[0]:.3f}',f'{opening[1]:.3f}',f'{opening[1]-opening[0]:.3f}']]))
    print('\nThe adopted single sheet gives `b_s = 1 + max(b, m - 2)`; the removed second sheet gave `1 + max(b + 1, m - 2)`. A single sheet saves one exponent only when the bytecode term dominates; it saves none when the commitment-row lower bound dominates. It also removes the static-sheet mixing phase and its committed from_columns fold. The opening estimate is schedule-dependent, not a universal byte saving.\n')
    print('Register-read consumers must replace `base + register - 1` with a configuration-bound physical-lane-to-register-name map. Each lane keeps the equality weight of its actual architectural or scratch address. Zero retains its implicit indicator; omitted names have zero indicator. Static encoding, from_columns, trace/source adapters and layout validation must all use the same map. Do not reinterpret a compact physical lane index as a register address. Evidence: `crates/binary-jolt-verifier/src/public/bytecode.rs:216`, `:363`; `scripts/binary_jolt_configuration_counts.py:167`, `:211`, `:575`, `:690`.\n')
    print('## What remains undetermined\n\n- Dynamic straddle frequencies and runtime totals for the retained programs.\n- Measured prover and verifier wall time for any proposed change.\n- The tensor entries of an unspecified new variant. The selector-width cost alone adds no nonzero entries.\n- A globally optimal handler sequence or exhaustive tradeoff frontier.\n- A full implementation audit of independent kind authentication. The tables price its lanes, existing Variant-map deltas and linear bytecode weighting, but do not establish end-to-end protocol integration.\n- End-to-end Rust tensor digests for the specified normalization and merges. This script models their linear forms and executes handlers independently.\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    p.add_argument('--report',action='store_true')
    a=p.parse_args()
    check()
    if a.report: report()
    else:
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()) as output:
            report()
        assert '\u2014' not in output.getvalue()
        print('PASS: options geometry, tensor models, ROM graphs and every candidate handler')
if __name__=='__main__': main()
