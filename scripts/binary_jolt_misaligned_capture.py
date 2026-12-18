#!/usr/bin/env python3
"""Predecessor Zicclsm capture ROM checks and current configuration counts.

`ELFS` holds retained ELF measurements, so no ELF measurement or network access is
required. With no option the script prints its computed tables as Markdown.
"""
import argparse
from itertools import accumulate
from pathlib import Path
import random
import sys

sys.dont_write_bytecode = True
import binary_jolt_configuration_counts as counts
from binary_jolt_ra_layout import chunk_widths


ELFS = {'ef': {'bytes': 3604184,
        'compressed': 0,
        'counts': {'LD': 3025,
                   'LH': 5,
                   'LHU': 12,
                   'LW': 79,
                   'LWU': 1,
                   'SD': 2352,
                   'SH': 9,
                   'SW': 215,
                   'TEXT': 41104,
                   'X0': 1},
        'custom': {'5b/2/0': 6},
        'sections': [['.text', 2147483648, 164416]],
        'sha256': '77d1ed2a46efc5ec9ac5eea79878aa433ea17887df5d2f286866df9aca8fce85',
        'zero_halfwords': 0},
 'recover-ecdsa': {'bytes': 1274688,
                   'compressed': 18308,
                   'counts': {'LD': 3056,
                              'LH': 6,
                              'LHU': 12,
                              'LW': 79,
                              'LWU': 1,
                              'SD': 2392,
                              'SH': 10,
                              'SW': 216,
                              'TEXT': 41333,
                              'X0': 1},
                   'custom': {'5b/2/0': 4},
                   'sections': [['.text', 2147483648, 128716]],
                   'sha256': '215551133a018d3b2d189ebeed418b7ce9e5b5343e72e6d85fcad3187978d472',
                   'zero_halfwords': 4},
 'relaxed': {'bytes': 3592384,
             'compressed': 0,
             'counts': {'LD': 3036,
                        'LH': 10,
                        'LHU': 16,
                        'LW': 95,
                        'LWU': 1,
                        'SD': 2422,
                        'SH': 12,
                        'SW': 207,
                        'TEXT': 39771,
                        'X0': 1},
             'custom': {'5b/2/0': 6},
             'sections': [['.text', 2147483648, 159084]],
             'sha256': '0aa21b7fbd4cf44016a23f92865f365b8f4eb905b6ad5d851096bc7b0f44a9d4',
             'zero_halfwords': 0},
 'sig-recovery': {'bytes': 678648,
                  'compressed': 86774,
                  'counts': {'LD': 28772,
                             'LH': 93,
                             'LHU': 186,
                             'LW': 627,
                             'LWU': 63,
                             'SD': 18672,
                             'SH': 313,
                             'SW': 682,
                             'TEXT': 179535},
                  'custom': {'5b/2/0': 8},
                  'sections': [['.text', 2147483648, 544592]],
                  'sha256': 'fa00cedc7c2d48c0a409bfcf4ac6eaf134b20377ddf152ab648b7c5148c34526',
                  'zero_halfwords': 40},
 'stateless-evm': {'bytes': 2657904,
                   'compressed': 348080,
                   'counts': {'LD': 142754,
                              'LH': 174,
                              'LHU': 522,
                              'LW': 801,
                              'LWU': 221,
                              'SD': 89298,
                              'SH': 806,
                              'SW': 1019,
                              'TEXT': 773272},
                   'custom': {'0b/0/0': 4,
                              '0b/0/1': 5,
                              '0b/0/5': 44,
                              '0b/0/7': 38,
                              '0b/1/0': 3,
                              '0b/1/5': 71,
                              '0b/1/7': 55,
                              '0b/2/5': 39,
                              '0b/2/7': 31,
                              '0b/4/5': 3,
                              '0b/4/7': 2,
                              '0b/6/5': 5,
                              '0b/6/7': 2,
                              '0b/7/5': 1,
                              '0b/7/7': 1,
                              '5b/0/0': 56,
                              '5b/1/0': 302,
                              '5b/2/0': 1},
                   'sections': [['.text', 2147483648, 2396928]],
                   'sha256': 'acd8276d4ee7621de7e62ab7a5f873aac222f8f83a1628802c6a66a805d52029',
                   'zero_halfwords': 77}}


LOADS = [('LH', 2, True), ('LHU', 2, False), ('LW', 4, True),
         ('LWU', 4, False), ('LD', 8, False)]
STORES = [('SH', 2), ('SW', 4), ('SD', 8)]
MASK64 = (1 << 64) - 1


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


def handlers():
    """Unpruned ROM. Entries are abstract normalized instructions, before PC placement."""
    result = {}
    for op, w, signed in LOADS:
        for rd in range(1, 32):
            body = [('LOAD', rd, w - 1, signed)]
            for offset in reversed(range(w - 1)):
                body += [('SHL', rd, 8), ('LOAD', 32, offset, False), ('OR', rd, 32)]
            result[op, rd] = word_load(rd, spare=False) if op == 'LD' else [('CAPADDR',), ('CAPRET',)] + body
    for w in (2, 4, 8):
        body = [('LOAD', 0, w - 1, False)]
        result[f'LOAD{w}_X0', 0] = [('CAPADDR',), ('CAPRET',)] + body
    for op, w in STORES:
        for rs in range(32):
            body = [('CAPADDR',), ('CAPRET',), ('COPY', 32, rs)]
            for offset in range(w):
                body.append(('STORE', 32, offset))
                if offset != w - 1:
                    body.append(('SHR', 32, 8))
            result[op, rs] = body
    return result


def rom_graph():
    """Intern equal instruction suffixes. Row zero is the common JALR return."""
    interned, nodes, entries = {}, {0: (('RETURN',), None)}, {}
    for key, body in handlers().items():
        successor = 0
        for instruction in reversed(body):
            node = (instruction, successor)
            if node not in interned:
                index = len(nodes)
                interned[node] = index
                nodes[index] = node
            successor = interned[node]
        entries[key] = successor
    return entries, nodes


def rom_vector():
    """Canonical normalized instructions and edges for the Rust ROM oracle."""
    def normalized(instruction):
        op, *args = instruction
        if op == 'RETURN': return ('JALR_X0', 0, 36, 0, 0)
        if op == 'CAPADDR': return (op, 0, 0, 34, 0)
        if op == 'CAPRET': return (op, 0, 0, 36, 0)
        if op == 'LOAD':
            rd, delta, signed = args
            return ('LOAD1_X0' if rd == 0 else 'LB' if signed else 'LBU', 0, 34, rd, delta)
        if op == 'STORE':
            rd, delta = args
            return ('SB', 0, 34, rd, delta)
        if op == 'COPY':
            rd, source = args
            return ('ADD', source, 0, rd, 0)
        if op in ('SHL', 'SHR'):
            rd, amount = args
            return ('SLL' if op == 'SHL' else 'SRL', 0, rd, rd, amount)
        if op == 'OR' and len(args) == 2:
            rd, source = args
            return ('OR', rd, source, rd, 0)
        rd, source, arg = args
        if op == 'LD': return ('LD', 0, source, rd, arg)
        if op in ('ADDI', 'ADDIW'): return ('ADD' if op == 'ADDI' else 'ADDW', source, 0, rd, arg & MASK64)
        if op in ('SLLI', 'SRLI', 'SRAI'): return (op[:-1], 0, source, rd, arg)
        if op in ('SLL', 'SRL'): return (op, arg, source, rd, 0)
        return (op, source, arg, rd, 0)

    entries, nodes = rom_graph()
    lines = []
    for index, (instruction, successor) in nodes.items():
        fields = normalized(instruction)
        lines.append(' '.join(map(str, ('node', index, *fields, -1 if successor is None else successor))))
    for (op, register), entry in sorted(entries.items()):
        lines.append(f'entry {op} {register} {entry}')
    return '\n'.join(lines)


def rom_size():
    return len(rom_graph()[1])


def extra_cycles(op, width, zero=False):
    if zero:
        return 4
    if op == 'LD':
        return 12
    return 2 * width + 3 if op.startswith('S') else 3 * width + 1


def mdtable(headers, rows):
    """The predecessor's table formatter, retained locally."""
    return '\n'.join(['| ' + ' | '.join(map(str, headers)) + ' |',
                      '| ' + ' | '.join('---' for _ in headers) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def committed_exponent(n_t, other):
    """b_c of the public ROM tail (committed program 8.12): the ROM rows are not committed."""
    return counts.ceil_log2(max(2, n_t + other))


def rom_tail_rows(elves):
    """Static opening with and without the public ROM tail: the Johnson static rows' bytes.

    Small programs at log M = 2 under rv64i_zicclsm, then the ELFs at log M = 2, the
    case most favourable to the tail; an ELF with a Keccak anchor uses the all-on
    configuration. Every configuration has one static sheet."""
    import binary_jolt_grinding_ledger as ledger
    one, keccak = counts.configuration('rv64i_zicclsm'), counts.configuration(counts.ALL_ON)
    cases = [(f'{n} text words', one, n, 0) for n in (9, 26)]
    cases += [(row[0], keccak if row[2] else one, row[1], row[2]) for row in elves]
    out = []
    for name, c, n_t, other in cases:
        b = counts.ceil_log2(max(2, n_t + other + rom_size()))
        b_c = committed_exponent(n_t, other)
        before, after = c.static_rows_exponent(b, 2), c.static_rows_exponent(b_c, 2)
        old, new = (ledger.johnson_rows().static_row(x)['bytes'] for x in (before, after))
        out.append([name, c.sheets, n_t, other, b, b_c, before, after,
                    f'{float(old):,.2f}', f'{float(new):,.2f}', f'{float(old - new):,.2f}'])
    return out


def elf_rows():
    """Each ELF: name, n_T proxy, known X_other, ROM rows, total rows, b, b_c."""
    rows = []
    for name, entry in ELFS.items():
        n = entry['counts']['TEXT'] - entry['zero_halfwords']
        other = 25 * entry['custom'].get('0b/0/1', 0)
        rows.append([name, n, other, rom_size(), n + other + rom_size(),
                     counts.ceil_log2(n + other + rom_size()), committed_exponent(n, other)])
    return rows


def tables():
    rows = elf_rows()
    return {
        'rom': mdtable(['Physical ROM component [computed]', 'Instances', 'Rows each', 'Rows total'], [
            ['LH/LHU/LW/LWU capture pair and first byte', 124, 3, 372],
            ['shared byte-load tail stages', 93, 3, 279],
            ['word LD body including captures', 31, len(word_load(1, spare=False)), 31 * len(word_load(1, spare=False))],
            ['width-specific x0 loads', 3, 3, 9],
            ['store capture pair and source copy', 96, 3, 288],
            ['shared SH byte tail', 1, 3, 3], ['shared SW byte tail', 1, 7, 7],
            ['shared SD byte tail', 1, 15, 15], ['common return', 1, 1, 1],
            ['total; 254 entry points', '', '', rom_size()]]),
        'static': mdtable(['ELF [computed]', 'Decoded n_T proxy', 'Known X_other', 'ROM rows',
                           'Total rows with known expansion rows', 'b', 'b_c'], rows),
        'rom_tail': mdtable(['Program [computed]', 'Static sheets', 'n_T', 'X_other', 'b', 'b_c',
                             'b_s, ROM committed', 'b_s, public ROM tail',
                             'Static opening bytes, ROM committed', 'Static opening bytes, public ROM tail',
                             'Saving'], rom_tail_rows(rows)),
        'capacity': mdtable(['ELF [computed]', 'Margin at b', 'Margin at one-sheet b_max = 28', 'Margin at two-sheet b_max = 27'],
                            [[row[0], (1 << row[5]) - row[4], (1 << 28) - row[4], (1 << 27) - row[4]] for row in rows]),
        'slow': mdtable(['Straddle [computed]', 'Extra cycles'],
                        [[op, extra_cycles(op,w)] for op,w in [(op,w) for op,w,_ in LOADS]+STORES]
                        + [['x0 load',4]]),
        'elf_audit': mdtable(['ELF [computed]', 'Raw instruction starts', 'Zero halfwords skipped',
                              'Compressed starts', 'SHA-256'],
                             [[k,v['counts']['TEXT'],v['zero_halfwords'],v['compressed'],v['sha256']]
                              for k,v in ELFS.items()])}


FMASK = (1 << 128) - 1

def mul(a, b):
    z = 0
    while b:
        if b & 1:
            z ^= a
        b >>= 1
        carry = a >> 127
        a = ((a << 1) & FMASK) ^ (0x87 if carry else 0)
    return z


def product(xs):
    p = 1
    for x in xs:
        p = mul(p, x)
    return p


def xor_sum(xs):
    r = 0
    for x in xs:
        r ^= x
    return r


def eq_index(point, index):
    return product(x if index >> i & 1 else x ^ 1 for i, x in enumerate(point))


def mle(values, point):
    return xor_sum(mul(v, eq_index(point, i)) for i, v in enumerate(values))


def shifted_weight(r, d, u):
    return eq_index(r, u + d) if u + d < 1 << len(r) else 0


def shifted_eq(r, q, delay):
    """Sum_u eq(q,u) [u+delay<T] eq(r,u+delay), without enumerating the domain."""
    assert len(r) == len(q) and delay >= 0
    if delay >= 1 << len(r):
        return 0
    carries = [1, 0]
    for i, (x, y) in enumerate(zip(r, q)):
        new = [0, 0]
        for carry in (0, 1):
            for bit in (0, 1):
                total = bit + ((delay >> i) & 1) + carry
                weight = mul(y if bit else y ^ 1, x if total & 1 else x ^ 1)
                new[total >> 1] ^= mul(carries[carry], weight)
        carries = new
    return carries[0]


def check_handlers():
    rng = random.Random(0xCA970)
    entries, nodes = rom_graph()
    reached = {0}
    for (op, reg), body in handlers().items():
        pc, path, visited = entries[op, reg], [], set()
        while pc:
            assert pc not in visited
            visited.add(pc)
            instruction, successor = nodes[pc]
            path.append(instruction)
            # Every physical edge has an authenticated Exit target at an odd PC.
            assert (0x40001 + 4*successor) & 1
            pc = successor
        reached.update(visited)
        assert path == body
        body = path
        zero = op.endswith('_X0')
        width = int(op[4]) if zero else dict((x,w) for x,w,_ in LOADS).get(op,dict(STORES).get(op))
        signed = op in ('LH','LW')
        store = op.startswith('S')
        for offset in range(8):
            if offset + width <= 8:
                continue
            for alias in (False, True):
                lowest = rng.getrandbits(32) << 16
                relative = 16 + offset
                address = lowest + relative
                origin_pc, return_pc = 0x10000, 0x10004
                registers = [0] + [rng.getrandbits(64) for _ in range(63)]
                base = reg if alias and reg else (reg % 31 + 1)
                immediate = rng.randrange(-2048,2048)
                registers[base] = (address-immediate) & MASK64
                assert (registers[base]+immediate) & MASK64 == address
                memory = bytearray(rng.getrandbits(8) for _ in range(64))
                expect_mem, expect_regs = memory[:], registers[:32]
                if store:
                    expect_mem[relative:relative+width] = registers[reg].to_bytes(8,'little')[:width]
                    # Today's source row writes only its low intersection.
                    low = 8-offset
                    memory[relative:relative+low] = registers[reg].to_bytes(8,'little')[:low]
                elif reg:
                    expect_regs[reg] = int.from_bytes(memory[relative:relative+width],
                                                      'little', signed=signed) & MASK64
                nonce = registers[33]
                ram_addresses, fallthroughs = [relative], [return_pc]
                for j, instruction in enumerate(body, 1):
                    rs1, rs2, rd = ports(instruction)
                    assert 0 <= rs1 < 32 and 0 <= rs2 < 64 and 0 <= rd < 64
                    assert rd != 33
                    name, *args = instruction
                    current_address = 0
                    if name == 'CAPADDR':
                        assert j == 1
                        registers[34] = (ram_addresses[j-1] + lowest) & MASK64
                    elif name == 'CAPRET':
                        assert j == 2
                        registers[36] = fallthroughs[j-2]
                    elif name == 'LOAD':
                        rd, delta, sign = args
                        current_address = registers[34] + delta - lowest
                        value = memory[current_address]
                        if sign and value & 128:
                            value |= MASK64 ^ 255
                        if rd:
                            registers[rd] = value
                    elif name == 'SHL':
                        rd, amount = args
                        registers[rd] = registers[rd] << amount & MASK64
                    elif name == 'OR' and len(args) == 2:
                        rd, rs = args
                        registers[rd] |= registers[rs]
                    elif name == 'COPY':
                        rd, rs = args
                        registers[rd] = registers[rs]
                    elif name == 'STORE':
                        rs, delta = args
                        current_address = registers[34] + delta - lowest
                        memory[current_address] = registers[rs] & 255
                    elif name == 'SHR':
                        rd, amount = args
                        registers[rd] >>= amount
                    else:
                        dst, source, arg = args
                        value = registers[source]
                        if name == 'LD':
                            current_address = value + arg - lowest
                            assert current_address % 8 == 0
                            assert 0 <= current_address <= len(memory)-8
                            value = int.from_bytes(memory[current_address:current_address+8], 'little')
                        elif name == 'ADDI': value += arg
                        elif name == 'ADD': value += registers[arg]
                        elif name == 'SUB': value -= registers[arg]
                        elif name == 'AND': value &= registers[arg]
                        elif name == 'OR': value |= registers[arg]
                        elif name == 'SLLI': value <<= arg
                        elif name == 'SLL': value <<= registers[arg] & 63
                        elif name == 'SRL': value >>= registers[arg] & 63
                        else: raise AssertionError(instruction)
                        if dst: registers[dst] = value & MASK64
                    ram_addresses.append(current_address)
                    fallthroughs.append(0x40001 + 4*j)
                    assert registers[0] == 0
                assert registers[:32] == expect_regs, (op,reg,offset,alias)
                assert memory == expect_mem
                assert registers[33] == nonce
                assert registers[36] & ~1 == return_pc
                assert len(body)+1 == extra_cycles(op,width,zero)
    assert reached == set(nodes)
    assert len(handlers()) == 254
    assert rom_size() == 1315
    assert sum(map(len,handlers().values()))+1 == 2555
    assert all(p & 1 for p in range(0x40001,0x40001+4*rom_size(),4))
    assert all(not ((x & ~1) & 1) for x in range(512))


def fold_table(values, point):
    """Independent low-variable-first binding, without equality-table evaluation."""
    work = list(values)
    assert len(work) == 1 << len(point)
    for x in point:
        work = [lo ^ mul(x, lo ^ hi) for lo, hi in zip(work[::2], work[1::2])]
    return work[0]


def trace_columns(ram_words, offsets, fetch, ram_bits, bytecode_bits):
    """Encode raw integer indices into stored nonzero one-hot columns.

    This does not use the lifted address or its projection. Starts and gaps
    follow protocol section 2; Pos has two three-bit chunks, RAM starts at 81.
    """
    cycles = len(fetch)
    columns = [[0] * cycles for _ in range(512)]

    def put(start, bits, digits):
        for j, digit in enumerate(digits):
            assert 0 <= digit < 1 << bits
            if digit:
                columns[start + digit - 1][j] = 1
        return start, bits

    pos = put(66, 3, offsets)
    # The high Pos chunk is arbitrary and must not enter the RAM address.
    put(73, 3, [(j + 3) % 8 for j in range(cycles)])
    at = 81

    def chunks(values, widths):
        nonlocal at
        result = []
        shift = 0
        for width in widths:
            size = (1 << width) - 1
            if at // 256 != (at + size - 1) // 256:
                at = ((at // 256) + 1) * 256
            result.append(put(at, width, [(v >> shift) & ((1 << width)-1) for v in values]))
            at += size
            shift += width
        return result

    bytecode_widths, ram_widths = chunk_widths(bytecode_bits, ram_bits)
    ram = chunks(ram_words, ram_widths)
    bytecode = chunks(fetch, bytecode_widths)
    return columns[:256 if at <= 256 else 512], pos, ram, bytecode


def address_from_columns(columns, bit_point, pos, ram):
    """Linear C projection of the normalized byte address, protocol section 10."""
    result = 0
    bit_offset = 0
    for start, width in [pos] + ram:
        for bit in range(width):
            value = xor_sum(columns[start + digit - 1]
                            for digit in range(1, 1 << width) if digit >> bit & 1)
            result ^= mul(eq_index(bit_point, bit_offset + bit), value)
        bit_offset += width
    return result


def chunk_from_columns(columns, point, chunk):
    start, width = chunk
    assert len(point) == width
    zero = eq_index(point, 0)
    return zero ^ xor_sum(mul(eq_index(point, digit) ^ zero, columns[start + digit - 1])
                          for digit in range(1, 1 << width))


def check_capture_reduction():
    """Check address and full cycle terminals from independently encoded columns."""
    rng = random.Random(0xCA9128)
    rand = lambda: rng.getrandbits(128)
    checked = 0
    for b, t, ram_bits in ((1, 1, 6), (5, 2, 9), (2, 3, 32)):
        T, K = 1 << t, 1 << b
        bit_point = [rand() for _ in range(6)]
        bit_weights = [eq_index(bit_point, i) for i in range(64)]
        ram_words = [rng.randrange(1 << ram_bits) for _ in range(T)]
        offsets = [rng.randrange(8) for _ in range(T)]
        ram_words[0], ram_words[-1] = 0, (1 << ram_bits)-1
        offsets[0], offsets[-1] = 0, 7
        fetch = [rng.randrange(K) for _ in range(T)]
        fetch[0], fetch[-1] = 0, K-1
        columns, pos, ram_chunks, bc_chunks = trace_columns(
            ram_words, offsets, fetch, ram_bits, b)
        # Oracle starts from complete byte addresses, not digit columns.
        raw_address = [8 * word + offset for word, offset in zip(ram_words, offsets)]
        address = [xor_sum(bit_weights[i] for i in range(64) if word >> i & 1)
                   for word in raw_address]
        ft_words = [0x10004 + 4*k for k in range(K)]
        ft = [xor_sum(bit_weights[i] for i in range(64) if word >> i & 1)
              for word in ft_words]
        # Five native bytecode weights, with arbitrary field-valued H tables.
        H = [[rand() for _ in range(K)] for _ in range(5)]
        r4, r5 = ([rand() for _ in range(t)] for _ in range(2))
        a_ram = [rand() for _ in range(ram_bits)]
        read, val, kappa = rand(), rand(), rand()
        final_index = K-1
        valid = [1] * K
        beta = [rand(), rand(), rand()]
        linear_weights = [rand() for _ in columns]
        linear_table = [xor_sum(mul(w, col[j]) for w, col in zip(linear_weights, columns))
                        for j in range(T)]
        points = [([rand() for _ in range(t)], [rand() for _ in range(b)],
                   [rand() for _ in range(t)]),
                  ([0]*t, [0]*b, [0]*t), ([1]*t, [1]*b, [1]*t)]
        # Endpoint r_3 makes one or both shifts vanish at the trace boundary.
        for r, a, q in points:
            C = [fold_table(col, q) for col in columns]
            address_C = address_from_columns(C, bit_point, pos, ram_chunks)
            assert address_C == fold_table(address, q)
            assert address_C == mle(address, q)
            # High Pos is excluded, while low Pos and RAM bits affect projection.
            for column, expected in ((73, 0), (66, bit_weights[0]),
                                     (ram_chunks[0][0], bit_weights[3])):
                changed = C[:]
                changed[column] ^= 1
                assert address_from_columns(changed, bit_point, pos, ram_chunks) ^ address_C == expected
            ea = [shifted_weight(r, 1, j) for j in range(T)]
            ef = [shifted_weight(r, 2, j) for j in range(T)]
            prev_a = [0] + address[:-1]
            prev_f = [0]*min(2,T) + [ft[fetch[j]] for j in range(max(0,T-2))]
            pa = xor_sum(mul(ea[j], address[j]) for j in range(T))
            pf = xor_sum(mul(ef[j], ft[fetch[j]]) for j in range(T))
            assert fold_table(prev_a, r) == pa
            assert fold_table(prev_f, r) == pf
            E = [[eq_index(r, j) for j in range(T)],
                 [eq_index(r4, j) for j in range(T)],
                 [eq_index(r5, j) for j in range(T)],
                 [int(j == 0) for j in range(T)],
                 [eq_index(r, j-1) if j else 0 for j in range(T)]]
            R = [[xor_sum(E[s][j] for j in range(T) if fetch[j] == k)
                  for k in range(K)] for s in range(5)]
            previous_fetch = [xor_sum(ef[j] for j in range(T) if fetch[j] == k)
                              for k in range(K)]
            h = [mle(table, a) for table in H]
            ft_a = mle(ft, a)
            bc_offsets = list(accumulate((width for _, width in bc_chunks), initial=0))
            ram_offsets = list(accumulate((width for _, width in ram_chunks), initial=0))
            bc_selectors = [[eq_index(a[lo:lo+width], (v >> lo) & ((1 << width)-1))
                             for v in fetch] for lo, (_, width) in zip(bc_offsets, bc_chunks)]
            ram_selectors = [[eq_index(a_ram[lo:lo+width], (v >> lo) & ((1 << width)-1))
                              for v in ram_words] for lo, (_, width) in zip(ram_offsets, ram_chunks)]
            B = [chunk_from_columns(C, a[lo:lo+width], chunk)
                 for lo, chunk in zip(bc_offsets, bc_chunks) for _, width in [chunk]]
            A = [chunk_from_columns(C, a_ram[lo:lo+width], chunk)
                 for lo, chunk in zip(ram_offsets, ram_chunks) for _, width in [chunk]]
            assert B == [fold_table(table,q) for table in bc_selectors]
            assert A == [fold_table(table,q) for table in ram_selectors]
            for wa, wf in ((rand(), rand()), (0, rand()), (rand(), 0), (0, 0)):
                for c in (rand(), 0):
                    z_cap = mul(wa, fold_table(prev_a,r)) ^ mul(wf, fold_table(prev_f,r))
                    native_input = xor_sum(mul(H[s][fetch[j]],E[s][j])
                                           for s in range(5) for j in range(T))
                    input_claim = native_input ^ mul(c,z_cap) ^ kappa
                    address_rows = [xor_sum(mul(H[s][k],R[s][k]) for s in range(5)) ^
                                    product((c,wf,ft[k],previous_fetch[k])) ^
                                    (product((c,wa,pa)) if k == 0 else 0) ^
                                    (kappa if k == final_index else 0) for k in range(K)]
                    assert xor_sum(address_rows) == input_claim
                    # Generic factor-table evaluation of the address sum-check terminal.
                    address_terminal = xor_sum(mul(fold_table(H[s],a),fold_table(R[s],a))
                                               for s in range(5)) ^ \
                        product((c,wf,fold_table(ft,a),fold_table(previous_fetch,a))) ^ \
                        product((fold_table([1]+[0]*(K-1),a),c,wa,pa))
                    final_term = product((kappa,eq_index(a,final_index),mle(valid,a)))
                    final_mask = [int(k == final_index) for k in range(K)]
                    address_terminal_with_final = address_terminal ^ product((
                        kappa, fold_table(final_mask,a), fold_table(valid,a)))
                    Wbc = [xor_sum(mul(h[s],E[s][j]) for s in range(5)) ^
                           product((c,wf,ft_a,ef[j])) for j in range(T)]
                    cycle_rows = [mul(Wbc[j],product(table[j] for table in bc_selectors)) ^
                                  product((eq_index(a,0),c,wa,ea[j],address[j]))
                                  for j in range(T)]
                    address_claim = xor_sum(cycle_rows)
                    assert address_terminal_with_final == address_claim ^ final_term
                    # The emitted address_claim excludes the public final-PC term.
                    assert address_claim == address_terminal
                    # Independently bind all factor tables of the three native consumers.
                    Wram = [mul(read,E[1][j]) ^ mul(val,E[2][j]) for j in range(T)]
                    reduced_bc = mul(fold_table(Wbc,q), product(fold_table(table,q) for table in bc_selectors)) ^ \
                        product((eq_index(a,0),c,wa,fold_table(ea,q),fold_table(address,q)))
                    reduced_ram = mul(fold_table(Wram,q),product(fold_table(table,q) for table in ram_selectors))
                    reduced_lin = fold_table(linear_table,q)
                    direct_terminal = xor_sum(mul(x,y) for x,y in zip(beta,(reduced_bc,reduced_ram,reduced_lin)))
                    # Verifier equation of protocol section 10, reading only C and public data.
                    W_bc = xor_sum(mul(h[s],mle(E[s],q)) for s in range(5)) ^ \
                        product((c,wf,ft_a,shifted_eq(r,q,2)))
                    W_ram = mul(read,mle(E[1],q)) ^ mul(val,mle(E[2],q))
                    G = xor_sum(mul(w,column) for w,column in zip(linear_weights,C))
                    native_terminal = product((beta[0],W_bc,product(B))) ^ \
                        product((beta[1],W_ram,product(A))) ^ mul(beta[2],G)
                    capture_address = product((beta[0],eq_index(a,0),c,wa,shifted_eq(r,q,1),address_C))
                    assert native_terminal ^ capture_address == direct_terminal
                    # Whenever nonzero, either omitted capture term changes the terminal.
                    capture_ft = product((beta[0],c,wf,ft_a,shifted_eq(r,q,2),product(B)))
                    if capture_ft:
                        W_without_ft = xor_sum(mul(h[s],mle(E[s],q)) for s in range(5))
                        terminal_without_ft = product((beta[0],W_without_ft,product(B))) ^ \
                            product((beta[1],W_ram,product(A))) ^ mul(beta[2],G) ^ capture_address
                        assert terminal_without_ft != direct_terminal
                    if capture_address:
                        assert native_terminal != direct_terminal
                    # A constant instead of eq(0,k) cancels on this even address domain.
                    if product((c,wa,pa)):
                        wrong_rows = [xor_sum(mul(H[s][k],R[s][k]) for s in range(5)) ^
                                      product((c,wf,ft[k],previous_fetch[k])) ^
                                      product((c,wa,pa)) ^
                                      (kappa if k == final_index else 0) for k in range(K)]
                        assert xor_sum(wrong_rows) != input_claim
                    checked += 1
    assert shifted_eq([3],[5],2) == 0
    assert checked == 72


def check_shifted_weights():
    rng = random.Random(0xCA900)
    for t in range(1, 6):
        for delay in (1, 2, 1 << t, (1 << t)+1):
            r = [rng.getrandbits(128) for _ in range(t)]
            q = [rng.getrandbits(128) for _ in range(t)]
            explicit = xor_sum(mul(eq_index(q,u),shifted_weight(r,delay,u))
                               for u in range(1 << t))
            assert shifted_eq(r,q,delay) == explicit
            for j in range(1 << t):
                point = [(j >> bit) & 1 for bit in range(t)]
                assert shifted_eq(r,point,delay) == shifted_weight(r,delay,j)
            assert shifted_weight(r,delay,(1 << t)-1) == 0


def check():
    check_handlers()
    check_capture_reduction()
    check_shifted_weights()
    bodies = handlers()
    sixth = ('LD','LH','LHU','LW','LWU','SH','SW','SD','LOAD8_X0')
    cycles = lambda op: len(bodies[op, 0 if op.endswith('_X0') else 1]) + 1
    assert len(sixth) + sum(cycles(op) for op in sixth) == 102
    seventh = dict(LD=7,LH=1,LHU=1,LW=3,LWU=3,SH=1,SW=3,SD=7,
                   LOAD2_X0=1,LOAD4_X0=3,LOAD8_X0=7)
    assert 120 + sum(n*cycles(op) for op,n in seventh.items()) == 513
    assert max(len(body)+2 for body in bodies.values()) == 20
    # Bits column y is Variant source 512 + y; the constant is 768; captures are words 13-14.
    assert 512 + 64 + 17 + counts.maximum_ram_indicator_columns() <= 768 < 13 * 64
    assert 15 * 64 - 1 == 959 < 1024
    for c in counts.CONFIGURATIONS:
        if c.has('zicclsm'):
            assert c.variants <= 64 and c.selector_bits == 6 and c.kind_bits == 4
            # Fused Zicclsm removed the scratch registers and restored a 32-address domain.
            assert dict(c.lanes)['RS1'] == 31 and c.k_reg == 32
            assert c.hidden == ()
            assert counts.front_end_values(c)['wire_3b'] == 18 + c.exit
    top=counts.configuration(counts.ALL_ON)
    # Xgf128 adds the Pair lane and one row bit.
    assert (top.variants,top.row_bits,top.lanes_used,top.lanes_live) == (46,419,210,210)
    # Fused Zicclsm removed six scratch row bits and the standalone ROM's Exit bit.
    assert counts.configuration('rv64i_zicclsm').row_bits == 417
    assert 773195+125+rom_size() == 774635
    assert (1 << 20)-774635 == 273941
    for row in elf_rows():
        assert row[6] == row[5], ('the ROM moves no ELF exponent', row)
    tail = {(row[0], row[1]): row for row in rom_tail_rows(elf_rows())}
    assert tail['9 text words', 1][4:8] == [11, 4, 12, 5]
    assert tail['26 text words', 1][4:8] == [11, 5, 12, 6]
    assert all(row[6] == row[7] and row[10] == '0.00' for row in tail.values() if row[0] in ELFS)
    for entry in ELFS.values():
        assert sum(s[2] for s in entry['sections']) == 4*entry['counts']['TEXT']-2*entry['compressed']
    tables()
    print('PASS: 1315 ROM rows, 254 entries, shared tails, all widths/offsets/registers and aliases, '
          'x33 preservation, 20-row bound, F128 capture terminals, independent C projection, t=1 and zero weights, '
          'all configuration counts and retained measurement rows')


def check_ledger():
    import binary_jolt_composition_bound as composition
    import binary_jolt_grinding_ledger as ledger
    composition.ledger = ledger
    profile = counts.configuration('rv64i_zicclsm')
    checked = 0
    for t in range(1, ledger.ra_layout.LOG_T_MAX + 1):
        for b, a, width in profile.layouts():
            if t + width > 40:
                continue
            for committed in (False, True):
                before, after = composition.front_end_segments(t,b,a,committed,capture=True)
                plain = composition.front_end_segments(t,b,a,committed)
                actual = before + after
                baseline = plain[0] + plain[1]
                assert [(g,e) for _,g,e in actual] == [(g,e) for _,g,e in baseline]
                assert sum(name == 'memory.bytecode coefficients including c.Cap'
                           for name,_,_ in actual) == 1
                checked += 1
    print('capture phases:', checked, 'mode/layout/trace cases; existing linear phase', flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--tables',action='store_true',help='print the computed tables (the default)')
    parser.add_argument('--ledgers',action='store_true')
    parser.add_argument('--rom-vector',action='store_true',help='emit the normalized ROM graph for the Rust oracle')
    args=parser.parse_args()
    if args.rom_vector:
        print(rom_vector())
    elif args.ledgers:
        check_ledger()
    elif args.check:
        check()
    else:
        for key,value in tables().items():
            print(f'### {key}\n\n{value}\n')


if __name__ == '__main__':
    main()
