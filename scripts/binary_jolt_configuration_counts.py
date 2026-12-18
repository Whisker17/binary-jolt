#!/usr/bin/env python3
"""Counts for the configurations of the committed-program protocol.

Run from the repository root:

    python3 -B scripts/binary_jolt_configuration_counts.py [--all | --configuration NAME]
        [--levels [--parameter-set ID]]

A configuration is rv64i plus a set of add-ons, named by its ISA string. The add-ons,
in canonical order, are m, zicclsm, zbc, xgf128 and xkeccak (reserved). Bit k of the
mask is the k-th add-on, and the static profile word is 1 + mask. Every number that
committed program section 8, protocol section 14 and the specs they amend cite as
"scripts/binary_jolt_configuration_counts.py" is printed here. Sections:

  1. every configuration, all 32 masks: profile, families, variants and selector bits,
     K_reg, expansion rows, access kinds, lanes used and live, sheets, row bits, tags, and the
     admitted layouts with the counts at w = 8 and w = 9;
  2. per configuration: the lane table, the semantic bytecode-row bits, the consumer
     claim tags and the replay record;
  3. Variant-tensor entries of the lines after the 44 RV64I lines, by a model of
     RouteTensors::sparse (crates/binary-jolt-verifier/src/public/routes.rs:234-482)
     and Builder::wire (:979-1102), at the layouts (20, 20) and (4, 6);
  4. the front end in each program mode: router.cycles and hand-off values, bytecode
     column values, labels, memory.bytecode coefficients, router.slots equality tables and idle factors,
     6a table set-up and the from_columns bound;
  5. expansion rows and cycles per lowered instruction;
  6. static geometry, cache sizes (level-0 k read from the fixture) and the static
     opening at the reference point (t, b, a, m) = (22, 20, 20, <= 22);
  7. soundness section 10.4 levels of a configuration's geometry (pass --levels;
     about a minute per geometry): scripts/binary_jolt_composition_bound.py's
     committed-program loop over the configuration's admitted layouts, with its b_s
     and front end. The trace opening
     is that of the ledger's DEFAULT_SET_ID (set 1) unless --parameter-set ID selects
     another trace parameter set of commitment section 5.

Sections 2 to 6 print the configurations that the specs discuss, every configuration
with --all, or one with --configuration NAME. The layout model is the placement of
protocol section 2 and is cross-checked against the repository ledger
(scripts/binary_jolt_grinding_ledger.py). Section 3 is a model, not a run of the Rust
generator; the PR that implements a configuration pins its N_R.
"""
import importlib.util
import json
import os
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

try:
    from . import binary_jolt_ra_layout as ra_layout
except ImportError:
    import binary_jolt_ra_layout as ra_layout

ROOT = Path(__file__).resolve().parent.parent   # main() takes a positional root

# ---------------------------------------------------------------- configurations

ADDONS = ('m', 'zicclsm', 'zbc', 'xgf128', 'xkeccak')      # canonical order, bit k
RESERVED = frozenset({'xkeccak'})
# Families of each add-on, as (name, FamilyKind) (segments section 2).
FAMILIES = {
    'm': (('IntegerM', 3),),
    'zicclsm': (('StraddleLoad', 9), ('StraddleStore', 10)),
    'zbc': (('CarrylessMultiply', 4),),
    'xgf128': (('GfMultiply', 1),),
    'xkeccak': (('Keccak', 2),),
}
RV64I_NAMES = ('ADD', 'SUB', 'ADDW', 'SUBW', 'AND', 'OR', 'XOR', 'SLT', 'SLTU', 'SLL', 'SRL', 'SRA', 'SLLW', 'SRLW', 'SRAW', 'LB', 'LH', 'LW', 'LD', 'LBU', 'LHU', 'LWU', 'SB', 'SH', 'SW', 'SD', 'BEQ', 'BNE', 'BLT', 'BGE', 'BLTU', 'BGEU', 'JAL', 'JALR', 'AUIPC', 'NOOP', 'ECALL', 'EBREAK', 'JAL_X0', 'JALR_X0', 'LOAD1_X0', 'LOAD2_X0', 'LOAD4_X0', 'LOAD8_X0')
RV64I_VARIANTS = len(RV64I_NAMES)
MEMORY_VARIANTS = ('PCALL', 'PLANE_R', 'PLANE_W')
RV64I_ACCESS_KINDS, MISALIGNED_ACCESS_KINDS = 11, 3
BASE_TAGS = 17          # BytecodeChallenge 0..16, Kappa = 16 (crates/binary-jolt-verifier/src/ids/challenges.rs::BytecodeChallenge)
MAX_MEMORY_FAMILIES = 4  # framework bound: a key holds at most four memory families
# Lane-row memory add-ons: each brought one IsLane lane and its consumer claim (committed
# program section 8, rules 5 and 7) and shared 16 Tag lanes. The convention is retired
# (port calls section 3): Keccak calls are port calls, one ADVICE row with Exit.
MEMORY_ADDONS = {}
PORT_ADDONS = frozenset({'xkeccak'})
DISCUSSED = ('rv64i', 'rv64im', 'rv64i_zicclsm', 'rv64i_zbc', 'rv64i_xgf128', 'rv64i_xkeccak',
             'rv64im_zicclsm', 'rv64i_zbc_xgf128', 'rv64im_zicclsm_zbc_xgf128',
             'rv64im_zicclsm_zbc_xgf128_xkeccak')
ALL_ON = 'rv64im_zicclsm_zbc_xgf128_xkeccak'


def ceil_log2(x):
    return (x - 1).bit_length()


def width(b, a):
    """Trace column exponent of the shared protocol section 2 layout."""
    return 8 + ra_layout.choose_layout(b, a).p_t.bit_length() - 1


@lru_cache(None)
def admitted(b_max, a_min):
    return tuple((b, a, width(b, a)) for b in ra_layout.SPEC_DOMAIN.bytecode_exponents
                 if b <= b_max for a in ra_layout.SPEC_DOMAIN.ram_exponents if a >= a_min)


@lru_cache(None)
def maximum_ram_indicator_columns():
    return max(sum((1 << bits) - 1 for bits in ra_layout.chunk_widths(b, a)[1])
               for b, a, _ in admitted(max(ra_layout.SPEC_DOMAIN.bytecode_exponents), 5))


def name_of(addons):
    name = 'rv64i' + ('m' if 'm' in addons else '')
    return name + ''.join('_' + x for x in ADDONS[1:] if x in addons)


class Configuration:
    """rv64i plus a set of add-ons; every field is a rule over the add-on set."""

    def __init__(self, mask):
        assert 0 <= mask < 1 << len(ADDONS)
        self.mask = mask
        self.addons = tuple(x for k, x in enumerate(ADDONS) if mask >> k & 1)
        self.name = name_of(self.addons)
        self.profile = 1 + mask
        self.reserved = bool(RESERVED & set(self.addons))
        has = self.has
        self.memory_addons = tuple(x for x in self.addons if x in MEMORY_ADDONS)
        self.memory = bool(self.memory_addons)
        self.ports = bool(PORT_ADDONS & set(self.addons))
        assert len(self.memory_addons) <= MAX_MEMORY_FAMILIES
        self.families = tuple(sorted((f for x in self.addons for f in FAMILIES[x]),
                                     key=lambda f: f[1]))
        # Variants: the 44 of RV64I, ADVICE, the call and lane rows, SUCCESS. Zicclsm v2 adds
        # none: a straddling access is one fused cycle of its own variant.
        self.variant_names = (RV64I_NAMES
                              + (('ADVICE',) if has('m') or has('zbc') or has('xgf128') or self.ports
                                 else ())
                              + (MEMORY_VARIANTS if self.memory else ())
                              + ('SUCCESS',))
        self.advice = 'ADVICE' in self.variant_names
        self.variants = len(self.variant_names)
        self.selector_bits = ceil_log2(self.variants)
        self.pair = has('xgf128')
        self.expansion = has('xgf128') or self.memory or self.ports
        self.exit = self.expansion
        # Hidden registers: x33 for memory families. Zicclsm v2 retires x32, x34 and x36.
        self.hidden = ('x33',) if self.memory else ()
        self.register_names = tuple(range(1, 32)) + tuple(sorted(int(x[1:]) for x in self.hidden))
        self.register_lanes = len(self.register_names)
        self.rd_lanes = self.register_lanes
        self.k_reg = 64 if self.hidden else 32
        self.a_min = ceil_log2(self.k_reg)
        self.access_kinds = (RV64I_ACCESS_KINDS + (MISALIGNED_ACCESS_KINDS if has('zicclsm') else 0)
                             + (1 if self.memory else 0))
        self.kind_bits = ceil_log2(self.access_kinds)
        self.wide_immediates = self.memory
        self.lanes = self.lane_fields(self.variants)
        # Every configuration fits one static sheet (bytecode lanes spec, Part E).
        assert sum(size for _, size in self.lanes) <= 256
        self.sheets = 1
        self.b_max = max(ra_layout.SPEC_DOMAIN.bytecode_exponents)
        # The cap the Rust tables implement, which binary-jolt-arith's configuration test checks.
        self.rust_b_max = max(ra_layout.RUST_DOMAIN.bytecode_exponents)
        self.B_MAX, self.A_MIN = self.b_max, self.a_min
        self.lanes_used = sum(size for _, size in self.lanes)
        self.lanes_live = self.lanes_used - (dict(self.lanes)['VARIANT'] - self.variants)
        self.row_bits = (1 + (1 << self.selector_bits) + 4 * 64 + 32 + 2 * (self.register_lanes + 1)
                         + self.exit + self.pair + sum(size for name, size in self.lanes
                                           if name == 'TAG' or name.startswith('IS_LANE_')))
        self.tags = self.consumer_tags()

    def selector(self, variant):
        return self.variant_names.index(variant)

    def has(self, addon):
        return addon in self.addons

    def lane_fields(self, variant_lanes):
        fields = [('VARIANT', variant_lanes), ('RS1', 31), ('RS2', self.register_lanes),
                  ('RD', self.rd_lanes), ('IMM_LOW', 32), ('SIGN_NONMEM', 1),
                  ('MEM_UPPER_WRAP', 1), ('PC_PLUS_IMM_LOW', 32), ('PC_PLUS_IMM_HIGH', 3)]
        if self.exit:
            fields.append(('EXIT', 1))
        if self.pair:
            fields.append(('PAIR', 1))
        fields += [(f'IS_LANE_{MEMORY_ADDONS[x].upper()}', 1) for x in self.memory_addons]
        if self.memory:
            fields.append(('TAG', 16))
        return fields

    def lane_table(self):
        start, out = 0, []
        for name, size in self.lanes:
            out.append((name, start, start + size))
            start += size
        return out

    def consumer_tags(self):
        """BytecodeChallenge tags after Kappa: Exit, Advice, then each memory add-on's claims."""
        claims = []
        if self.exit:
            claims.append('Exit')
        if self.advice:
            claims.append('Advice')
        claims += [f'IsLane_{MEMORY_ADDONS[x]}' for x in self.memory_addons]
        if self.memory:
            claims.append('Tag')
        return tuple((BASE_TAGS + i, claim) for i, claim in enumerate(claims))

    def tag_range(self):
        return f'{self.tags[0][0]}-{self.tags[-1][0]}' if self.tags else 'none'

    def layouts(self):
        return admitted(self.b_max, self.a_min)

    def static_rows_exponent(self, b_c, m):
        """b_s = 1 + max(b_c, m - 2), b_c the committed bytecode exponent of committed
        program 8.12."""
        return 1 + max(b_c, m - 2)

    def committed_bytecode_exponents(self, b):
        """b_c over the layout domain at bytecode exponent b: b itself. Zicclsm v2 has no
        public ROM tail, so no configuration commits fewer rows than its table."""
        return (b,)

    def static_rows_exponents(self, b, m):
        """The distinct b_s at layout (b, m), the value at b_c = b first."""
        out = []
        for b_c in (b,) + self.committed_bytecode_exponents(b):
            b_s = self.static_rows_exponent(b_c, m)
            if b_s not in out:
                out.append(b_s)
        return tuple(out)

    def admitted(self, b_max=None, a_min=None):
        return admitted(self.b_max if b_max is None else b_max,
                        self.a_min if a_min is None else a_min)

    def front_end(self, comp, t, b, a, *, segments=(), implemented=False):
        """comp.front_end_segments(t, b, a, True)."""
        return comp.front_end_segments(t, b, a, True, segments=segments, implemented=implemented)

    def geometry(self):
        return (self.sheets, self.a_min, self.b_max)


CONFIGURATIONS = tuple(Configuration(mask) for mask in range(1 << len(ADDONS)))
BY_NAME = {c.name: c for c in CONFIGURATIONS}


def configuration(name):
    if name not in BY_NAME:
        raise SystemExit(f'unknown configuration {name!r}; names are ISA strings such as '
                         f'rv64i, rv64im, rv64i_zicclsm, {ALL_ON}')
    return BY_NAME[name]



def normalized_ports(op, rs1=0, rs2=0, rd=0):
    """Source-register names in the common RV64I decoder; no configuration branch."""
    if op in ('LB','LBU','LH','LHU','LW','LWU','LD'):
        return 0, rs1, rd
    if op in ('SB','SH','SW','SD'):
        return 0, rs1, rs2
    if op in ('SLL','SRL','SRA','SLLW','SRLW','SRAW'):
        return rs2, rs1, rd
    if op in ('SLLI','SRLI','SRAI','SLLIW','SRLIW','SRAIW','JALR'):
        return 0, rs1, rd
    return rs1, rs2, rd


def active_consumers(c, capacities, m_counts=()):
    """Ordered tags and producers for the configured capacity slots.

    Keccak has two slots. The tag-only Rust cross-check passes a single
    occupancy bit. M keeps a zero placeholder and passes its classes separately.
    """
    def valid(value):
        return type(value) is int and 0 <= value < 1 << 32

    if set(capacities) != {kind for _, kind in c.families}:
        raise ValueError('family capacities must match the bound configuration')
    for kind, value in capacities.items():
        if kind == 2:
            if isinstance(value, (list, tuple)):
                if len(value) != 2 or not all(map(valid, value)):
                    raise ValueError('expected two Keccak capacities')
            elif not valid(value) or value > 1:
                raise ValueError('expected a Keccak occupancy bit')
        elif not valid(value):
            raise ValueError('family capacity must fit u32')
    if capacities.get(3, 0) or (m_counts and not c.has('m')) or not all(map(valid, m_counts)):
        raise ValueError('M uses class counts and a zero placeholder')
    keccak = capacities.get(2, 0)
    occupied = (any(m_counts) or capacities.get(1) or capacities.get(4)
                or (any(keccak) if isinstance(keccak, (list, tuple)) else keccak))
    producers = {
        'Exit': ('RouterCycleBranch', 'exit'),
        'Advice': ('RouterCycleVariant', 'advice') if occupied else ('zero', 'Advice'),
    }
    result = [(tag, name, producers[name]) for tag, name in c.tags]
    if capacities.get(1):
        for name, field in (('Pair', 'pair'), ('Rs1Reflected', 'rs1_reflected'),
                            ('Rs2Reflected', 'rs2_reflected'), ('RdReadReflected', 'rd_reflected')):
            result.append((BASE_TAGS + len(result), name, ('RegistersReadReflected', field)))
        result.append((BASE_TAGS + len(result), 'RdWriteReflected', ('RegistersValReflected', 'rd_reflected')))
    return tuple(result)


def straddle_projections(c, capacities):
    return ('KindCode',) if c.has('zicclsm') and (capacities[9] or capacities[10]) else ()


def bytecode_coefficients(c, capacities, m_counts=()):
    """Kappa is native coefficient 16, followed by consumers and static projections."""
    return (tuple('native_'+str(i) for i in range(17))
            + tuple(claim for _,claim,_ in active_consumers(c,capacities,m_counts))
            + straddle_projections(c, capacities))


def unique_producers(ordered_actions):
    """First canonical producer occurrence owns the value; aliases emit nothing."""
    return tuple(dict.fromkeys(ordered_actions))


def consumer_producers(c, capacities, m_counts=(), *, link_producers=()):
    """Return canonical outputs in absorption order, independent of challenge tags."""
    outputs = {claim: producer for _, claim, producer in active_consumers(c, capacities, m_counts)
               if producer[0] != 'zero'}
    # RouterCycleVariant precedes RouterCycleBranch, then the family links.
    router = [outputs[name] for name in ('Advice', 'Exit') if name in outputs]
    router.extend(link_producers)
    router.extend(('Straddle', claim) for claim in straddle_projections(c, capacities))
    reflected = tuple(p for p in outputs.values() if p[0].startswith('Registers'))
    return unique_producers(router) + reflected


def check_endpoints():
    """rv64i is profile 1 as built; the all-on configuration is the former superset profile."""
    for c in CONFIGURATIONS:
        if "ADVICE" in c.variant_names:
            assert c.selector("ADVICE") == len(RV64I_NAMES)
    layouts = [ra_layout.choose_layout(b, a) for b, a, _ in configuration('rv64i').layouts()]
    assert all(layout.p_t == 1 and not layout.gaps for layout in layouts)
    assert max(layout.used for layout in layouts) == 256
    assert sum(layout.used == 256 for layout in layouts) == 15
    assert max(len(layout.bytecode_widths) for layout in layouts) == 9
    assert max(len(layout.ram_widths) for layout in layouts) == 9
    assert max(len(layout.bytecode_widths) + len(layout.ram_widths) for layout in layouts) == 18
    base = configuration('rv64i')
    assert (base.profile, base.variants, base.selector_bits, base.k_reg, base.expansion) == (1, 45, 6, 32, False)
    assert (base.lanes_used, base.lanes_live, base.sheets, base.row_bits) == (207, 207, 1, 417)
    assert len(base.layouts()) == 784 and base.tags == ()
    assert [(n, s, e) for n, s, e in base.lane_table()] == [
        ('VARIANT', 0, 45), ('RS1', 45, 76), ('RS2', 76, 107), ('RD', 107, 138),
        ('IMM_LOW', 138, 170), ('SIGN_NONMEM', 170, 171), ('MEM_UPPER_WRAP', 171, 172),
        ('PC_PLUS_IMM_LOW', 172, 204), ('PC_PLUS_IMM_HIGH', 204, 207)]  # committed program section 2
    top = configuration(ALL_ON)
    assert (top.profile, top.variants, top.selector_bits, top.k_reg) == (32, 46, 6, 32)
    assert (top.lanes_used, top.lanes_live, top.row_bits, top.access_kinds) == (210, 210, 419, 14)
    assert len(top.layouts()) == 784 and top.tag_range() == '17-18'
    assert top.tags == ((17, 'Exit'), (18, 'Advice'))
    zicclsm = configuration('rv64i_zicclsm')
    assert (zicclsm.variants, zicclsm.access_kinds, zicclsm.lanes_live, zicclsm.row_bits) == (45, 14, 207, 417)
    assert (configuration('rv64im_zicclsm').lanes_live, configuration('rv64im_zicclsm').sheets) == (208, 1)
    assert len({c.profile for c in CONFIGURATIONS}) == 32
    for c in CONFIGURATIONS:
        assert len(c.layouts()) == (756 if c.hidden else 784)
        assert sum(b + a > 49 for b, a, _ in c.layouts()) == 66
        assert all(w == 8 for _, _, w in c.layouts())
        assert set(c.families) == {f for x in c.addons for f in FAMILIES[x]}
        assert c.name == name_of(c.addons) and BY_NAME[c.name] is c


# ---------------------------------------------------------------- 1. configurations

def section1(ledger):
    print('== 1. Configurations ==')
    print(f'{"configuration":36s} {"prof":>4s} {"fam":>9s} {"var":>3s} {"q_V":>3s} {"K_reg":>5s} '
          f'{"ex":>2s} {"kinds":>5s} {"used":>4s} {"live":>4s} {"sh":>2s} {"bits":>4s} '
          f'{"tags":>6s} {"b,a":>6s} {"layouts":>14s}')
    for c in CONFIGURATIONS:
        lay = c.layouts()
        w8 = sum(w == 8 for *_, w in lay)
        families = ','.join(str(k) for _, k in c.families) or '-'
        mark = ' (reserved)' if c.reserved else ''
        print(f'{c.name:36s} {c.profile:4d} {families:>9s} {c.variants:3d} {c.selector_bits:3d} '
              f'{c.k_reg:5d} {"y" if c.expansion else "n":>2s} {c.access_kinds:5d} '
              f'{c.lanes_used:4d} {c.lanes_live:4d} {c.sheets:2d} {c.row_bits:4d} '
              f'{c.tag_range():>6s} {f"{c.b_max},{c.a_min}":>6s} '
              f'{len(lay):5d} = {w8:3d} + {len(lay) - w8:3d}{mark}')
    geometries = Counter(c.geometry() for c in CONFIGURATIONS)
    for (sheets, a_min, b_max), count in sorted(geometries.items()):
        lay = admitted(b_max, a_min)
        w8 = sum(w == 8 for *_, w in lay)
        print(f'geometry: {sheets} sheet(s), b <= {b_max}, a >= {a_min}: {count} configurations, '
              f'{len(lay)} layouts, {w8} at w = 8, {len(lay) - w8} at w = 9')
    if ledger is not None:
        for (sheets, a_min, b_max) in geometries:
            l8, l9 = ledger.admissible_layouts(1, 8), ledger.admissible_layouts(1, 9)
            assert (len(l8), len(l9)) == (784, 0)
            n8 = [l for l in l8 if l[1] >= a_min and l[0] <= b_max]
            n9 = [l for l in l9 if l[1] >= a_min and l[0] <= b_max]
            mine = admitted(b_max, a_min)
            assert len(n8) == sum(w == 8 for *_, w in mine) and len(n9) == sum(w == 9 for *_, w in mine)
        print('ledger oracle agrees on every geometry')
    misaligned = admitted(28, 6)
    print(f'b <= 28, a >= 6 (one sheet with 64 register addresses): {len(misaligned)} layouts, '
          f'{sum(w == 8 for *_, w in misaligned)} at w = 8')
    removed = sorted(set(misaligned) - set(admitted(27, 6)))
    print(f'removed by b <= 27 from b <= 28, a >= 6: {len(removed)}, {Counter(w for *_, w in removed)} by width')
    removed = sorted(set(admitted(max(ra_layout.SPEC_DOMAIN.bytecode_exponents), 5)) - set(admitted(27, 5)))
    print(f'removed by b <= 27 from b <= 28, a >= 5: {len(removed)}, {Counter(w for *_, w in removed)} by width')


# ---------------------------------------------------------------- 2. rows

def digit_bits(c, b, a):
    """b + a + 6 (Pos) + 3 (flags) + |q_V| (protocol section 12, DigitFields)."""
    return b + a + 9 + c.selector_bits


def section2(chosen):
    print('\n== 2. Rows, lanes and tags ==')
    for c in chosen:
        print(f'-- {c.name} (profile {c.profile}{", reserved" if c.reserved else ""})')
        index = 0
        listing = []
        for name in c.variant_names:
            if name not in RV64I_NAMES:
                listing.append(f'{index} {name}')
            index += 1
        # Slots at the all-on widths (protocol section 8.4): Variant words 6-9, selector from 10;
        # Memory low Pos 6-8, words 9-10, kind from 11.
        idle = 'slot 16 idle' if c.selector_bits == 6 else 'no idle slot'
        print(f'  variants {c.variants}: 0-{len(RV64I_NAMES) - 1} RV64I' + (', ' + ', '.join(listing) if listing else '')
              + f'; selector {c.selector_bits} bits, q_V = x[10..{10 + c.selector_bits}), {idle}; '
              f'variant_cycles [u64; {1 << c.selector_bits}]')
        print(f'  registers K_reg = {c.k_reg}' + (f', hidden {", ".join(c.hidden)}' if c.hidden else '')
              + f'; Rs1Ra 31 lanes, Rs2Ra and RdWa {c.register_lanes}; a >= {c.a_min}')
        print(f'  access kinds {c.access_kinds}, q_M = x[11..{11 + c.kind_bits}); access immediates '
              f'{"[-4096, 4096)" if c.wide_immediates else "[-2048, 2048)"}')
        print(f'  expansion rows {"yes" if c.expansion else "no"}; Exit {"yes" if c.exit else "no"}')
        table = ', '.join(f'{n} {s}..{e}' for n, s, e in c.lane_table())
        print(f'  lanes: {table}; zero {c.lanes_used}..{256 * c.sheets}')
        print(f'  lanes used {c.lanes_used}, live {c.lanes_live}, sheets {c.sheets}; row bits {c.row_bits}')
        tags = ', '.join(f'{t} {claim}' for t, claim in c.tags) or 'none'
        print(f'  consumer tags: {tags}')
        lay = c.layouts()
        narrow = [(b, a, w) for b, a, w in lay if digit_bits(c, b, a) <= 64]
        print(f'  layouts b <= {c.b_max}, a >= {c.a_min}: {len(lay)} '
              f'({sum(w == 8 for *_, w in lay)} at w = 8, {sum(w == 9 for *_, w in lay)} at w = 9); '
              f'digit record b + a + {9 + c.selector_bits}: {len(narrow)} narrow '
              f'({sum(w == 8 for *_, w in narrow)} at w = 8), {len(lay) - len(narrow)} wide')
    top = configuration(ALL_ON)
    assert configuration('rv64i_zicclsm').row_bits == 417
    tight = top.variants + 3 * 31 + 32 + 2 + 64 + 1
    print(f'{top.variants} variants and Exit at 32 registers: {tight} before add-on fields')
    assert tight == 238


# ---------------------------------------------------------------- 3. tensors

# Variant source words (routes.rs:87-99)
W = dict(Rs1Value=0, Rs2Value=1, RdPreValue=2, Imm=3, FallThroughPC=4, PCPlusImm=5,
         PC=6, NextPC=7, Inc=8, PrevAddress=9, PrevFT2=10)


def term(source, frm, to, length, fill=False):
    return (source, frm, to, length, fill)


def wires(t):
    source, frm, to, length, fill = t
    for i in range(length):
        yield to + i, source, frm + (0 if fill else i)


RS1 = [term('Rs1Value', 0, 0, 64)]
RS2 = [term('Rs2Value', 0, 0, 64)]
IMM = [term('Imm', 0, 0, 64)]
RD = [term('RdWriteValue', 0, 0, 64)]
FT = [term('FallThroughPC', 0, 0, 64)]
PC_IMM = [term('PCPlusImm', 0, 0, 64)]
RAM_ADDRESS = [term('RamAddress', 0, 0, 64)]
ONES = [term('One', 0, 0, 64, True)]
ALIGN8 = [term('Pos', 0, 2, 3)]          # decode.rs:1290, the LOAD8_X0 control


class Model:
    """Builder of routes.rs restricted to the Variant router, one variant at a time."""

    def __init__(self, b, a):
        self.b, self.a = b, a
        _, self.ram = ra_layout.chunk_widths(b, a)

    def indicator_count(self, bits, i):
        return sum(digit >> i & 1 for digit in range(1, 1 << bits))

    def sources(self, source, bit, store):
        """Source indices of one wire under routes.rs Builder::wire for the Variant router."""
        if source == 'RdWriteValue':
            out = [('w', W['RdPreValue'], bit)]
            if not store:
                out.append(('w', W['Inc'], bit))
            return out
        if source in W:
            return [('w', W[source], bit)]
        if source == 'LowestAddress':
            # Sparse tensor at the public reference RAM base L = 2^31.
            return [('one',)] if bit == 31 else []
        if source == 'One':
            return [('one',)] if bit == 0 else []
        if source in ('KeysDiffer', 'ShouldBranch', 'JalrLowBit'):
            return [('c', source)] if bit == 0 else []
        if source == 'Pos':
            if bit >= 6:
                return []
            return [('c', 'pos', bit // 3, digit) for digit in range(1,8) if digit >> (bit % 3) & 1]
        if source == 'RamAddress':
            if bit < 3:
                return [('c', 'pos', 0, digit) for digit in range(1,8) if digit >> bit & 1]
            start = 3
            for c, bits in enumerate(self.ram):
                if start <= bit < start + bits:
                    return [('c', 'ram', c, digit)
                            for digit in range(1,1 << bits) if digit >> (bit-start) & 1]
                start += bits
            return []
        raise ValueError(source)

    def entries(self, line):
        store = line.get('store', False)
        binds = line.get('binds_store_value', store)
        toggles = []

        def wire(column, source, bit):
            for s in self.sources(source, bit, store):
                toggles.append((column, s))

        def form(base, f):
            for t in f:
                for out, source, bit in wires(t):
                    wire(base + out, source, bit)

        toggles.append((16, ('one',)))
        rails = line['rails']
        kind = rails[0]
        if kind == 'Adder':
            _, left, right, total = rails
            for f in (right, total):
                form(64, f)
            for f in (left, total):
                form(128, f)
            for f in (left, right, total):
                for t in f:
                    for out, source, bit in wires(t):
                        if out < 63:
                            wire(192 + out, source, bit)
                        if out > 0:
                            wire(191 + out, source, bit)
                        if out == 0:
                            wire(255, source, bit)
        if kind in ('And', 'AndCompare'):
            and_left, and_right, and_out = rails[1:4]
            form(256, and_left)
            form(320, and_right)
            form(384, and_out)
        if kind in ('Compare', 'AndCompare'):
            keys, less_than = rails[-2], rails[-1]
            for f in keys:
                form(448, f)
            for t in less_than:
                for out, source, bit in wires(t):
                    if out == 0:
                        wire(3, source, bit)
        form(16, line.get('control', []))
        for bit in range(64):
            wire(576 + bit, 'RdWriteValue', bit)
            wire(704 + bit, 'NextPC', bit)
            if binds:
                wire(640 + bit, 'Inc', bit)
        form(576, line.get('rd', []))
        form(704, line.get('next', FT))
        counts = Counter(toggles)
        return sum(1 for v in counts.values() if v % 2)


ADDR = ('Adder', RS1, IMM, RAM_ADDRESS)

LINES = {
    'ADVICE': dict(rails=('None',), rd=RD),
    'PCALL': dict(rails=('Adder', RD + [term('Inc', 0, 0, 64)], IMM, RD), rd=RD),
    'PLANE_R': dict(rails=ADDR, control=ALIGN8),
    'PLANE_W': dict(rails=ADDR, control=ALIGN8, store=True, binds_store_value=False),
    'SUCCESS': dict(rails=('None',), next=[term('PC', 0, 0, 64)]),
}
TENSOR_LAYOUTS = ((20, 20), (4, 6))


def line_entries():
    return {(b, a): {name: Model(b, a).entries(line) for name, line in LINES.items()}
            for b, a in TENSOR_LAYOUTS}


def pair_models():
    T=term
    r1,r2,imm,rd=RS1,RS2,IMM,RD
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


def tensor_deltas(b=20, a=20):
    model=Model(b,a)
    return [(n,model.entries(a)+model.entries(b),model.entries(c),model.entries(c)-model.entries(a)-model.entries(b)) for n,a,b,c in pair_models()]




def native_lines(merged=True, normalized=True):
    lines = {}
    immediates = dict(zip(('ADD','ADDW','AND','OR','XOR','SLT','SLTU','SLL','SRL','SRA','SLLW','SRLW','SRAW'),
                         ('ADDI','ADDIW','ANDI','ORI','XORI','SLTI','SLTIU','SLLI','SRLI','SRAI','SLLIW','SRLIW','SRAIW')))
    for name, reg, imm, combined in pair_models():
        lines[name] = combined if merged else reg
        if not merged: lines[immediates[name]] = imm
    for name,w in (('SUB',64),('SUBW',32)):
        f=lambda source:[term(source,0,64-w,w)]
        dest=RD if w==64 else [term('RdWriteValue',0,0,32),term('RdWriteValue',31,32,32,True)]
        lines[name]=dict(rails=('Adder',f('Rs2Value'),f('RdWriteValue'),f('Rs1Value')),rd=dest)
    widths=dict(LB=1,LBU=1,LH=2,LHU=2,LW=4,LWU=4,LD=8,SB=1,SH=2,SW=4,SD=8,LOAD1_X0=1,LOAD2_X0=2,LOAD4_X0=4,LOAD8_X0=8)
    for name,w in widths.items():
        store=name.startswith('S')
        control=[] if w==1 else [term('Pos',0,2,ceil_log2(w))]
        lines[name]=dict(rails=('Adder',RS2 if normalized else RS1,IMM,RAM_ADDRESS),control=control,store=store,
                         rd=RD if normalized and store else [])
    for name in ('BEQ','BNE','BLT','BGE','BLTU','BGEU'):
        sign=[term('One',0,63,1,True)] if name in ('BLT','BGE') else []
        keys=[RS1+RS2,[]] if name in ('BEQ','BNE') else [RS1+sign,RS2+sign]
        branch=[term('ShouldBranch',0,0,1)]
        if name in ('BGE','BGEU'): branch += [term('One',0,0,1)]
        control=[]
        if name in ('BEQ','BNE'):
            branch=[]
            control=[term('ShouldBranch',0,1,1),term('KeysDiffer',0,1,1)]
            if name=='BEQ':control += [term('One',0,1,1)]
        lines[name]=dict(rails=('Compare',keys,branch),control=control)
    for name in ('JAL','JAL_X0'):
        lines[name]=dict(rails=('None',),rd=FT if name=='JAL' else [],next=PC_IMM)
    jalr_sum=[term('NextPC',0,0,64),term('JalrLowBit',0,0,1)]
    for name in ('JALR','JALR_X0'):
        lines[name]=dict(rails=('Adder',RS2 if normalized else RS1,IMM,jalr_sum),rd=FT if name=='JALR' else [],
                         next=[term('NextPC',0,0,64)],control=[])
    for name,rd in (('LUI',IMM),('AUIPC',PC_IMM),('NOOP',[])):
        lines[name]=dict(rails=('None',),rd=rd)
    lines['ECALL']=dict(rails=('None',),next=[term('PC',0,0,64)])
    lines['EBREAK']=lines['ECALL']
    if merged: del lines['LUI']
    assert len(lines)==(44 if merged else 58)
    return lines


def router_entry_counts(b=20,a=20,merged=True,normalized=True):
    """RV64I router entries; the fused Zicclsm straddle words are not modelled."""
    variant=sum(Model(b,a).entries(line) for line in native_lines(merged,normalized).values())
    shifts=0
    for pos in range(64):
        shifts+=2*(64-pos)+64
        shifts+=(64-pos if pos<32 else 0) # SLLW
        shifts+=(32-pos+(32 if pos==0 else 0) if pos<32 else 0) # SRLW
        shifts+=64 # SRAW
    memory=0
    for op,w in dict(LB=1,LBU=1,LH=2,LHU=2,LW=4,LWU=4,LD=8,SB=1,SH=2,SW=4,SD=8).items():
        for off in range(8):
            bits=min(8*w,64-8*off)
            if op.startswith('S'):memory+=2*bits
            else:memory+=64 if op in ('LB','LH','LW') and off+w<=8 else bits
    compare=5*2*sum(range(1,65))+4
    if merged:compare+=2*sum(range(1,65))
    return dict(Variant=variant,Shift=shifts,Memory=memory,Compare=compare,Branch=128)

def section3(chosen):
    for b,a in ((20,20),(4,5),(4,6)):
        old=router_entry_counts(b,a,False,False)
        new=router_entry_counts(b,a)
        if (b,a)==(20,20): assert sum(old.values())==75371
        if (b,a)==(4,5): assert sum(old.values())==71411
        print(f'RV64I tensors at ({b},{a}): before {old}, total {sum(old.values())}; after {new}, total {sum(new.values())}')
    for c in chosen:
        for b,a in TENSOR_LAYOUTS:
            routed=router_entry_counts(b,a)
            routed['Variant']+=sum(Model(b,a).entries(LINES[n]) for n in c.variant_names[RV64I_VARIANTS:])
            if c.expansion: routed['Variant']+=2
            print(f'{c.name} tensors ({b},{a}): {routed}; total {sum(routed.values())}')
    print('\n== 3. Variant-tensor entries of the lines after RV64I (model) ==')
    per = line_entries()
    for (b, a), lines in per.items():
        m = Model(b, a)
        print(f'(b, a) = ({b}, {a}): RamAddress expands to {12 + sum(x * 2 ** (x - 1) for x in m.ram)} '
              f'indicator sources; ' + ', '.join(f'{name} {n}' for name, n in lines.items()))
    for c in chosen:
        names = [n for n in c.variant_names[RV64I_VARIANTS:]]
        if not names:
            print(f'-- {c.name}: no line after RV64I')
            continue
        cells = []
        for b, a in TENSOR_LAYOUTS:
            total = sum(per[b, a][n] for n in names)
            cells.append(f'({b}, {a}) {total:,} entries, {2 * total:,} M')
        print(f'-- {c.name}: lines {RV64I_VARIANTS}..{c.variants - 1} '
              f'({", ".join(names)}): ' + '; '.join(cells))
    top = sum(per[20, 20][n] for n in LINES)
    assert top == 3_383


# ---------------------------------------------------------------- 4. front end

def eq_table(n):
    """M to build eq(q, .) over n variables (protocol Performance, fixed set-up)."""
    return (1 << n) - 2


def front_end_values(c, b=20):
    """The front end at bytecode exponent b, with empty straddle domains."""
    v = {}
    v['wire_3b'] = 18 + c.exit
    v['handoff'] = 44 + c.exit
    v['columns'] = 256 * c.sheets
    labels_committed = 0
    labels_public = 0
    v['labels'] = {'committed': (labels_committed, labels_committed),
                   'public': (labels_public, labels_public)}
    v['coefficients'] = BASE_TAGS + len(c.tags)
    # 3a: router equality tables and idle factors (Zicclsm's wide Memory slots, Exact counts).
    v['eq3a'] = 3841 + (128 if c.has('zicclsm') else 0) + (64 if c.selector_bits == 7 else 0)
    v['idle3a'] = 16 - (1 if c.has('zicclsm') else 0) - (1 if c.selector_bits == 7 else 0)
    # 6a: equality tables over variant, three kinds and register index, coefficients folded.
    q_reg = ceil_log2(c.k_reg)
    tables = (eq_table(c.selector_bits) + eq_table(3) + eq_table(c.kind_bits) + eq_table(3)
              + eq_table(q_reg))
    weighting = (1 << c.selector_bits) + 8 + (1 << c.kind_bits) + 8 + 32 + 3 * (c.register_lanes + 1)
    v['setup6a'] = (tables, weighting)
    # from_columns (committed program section 4.3), upper bounds.
    registers = 32 + 2 * (c.register_lanes + 1)
    # Imm, and PCPlusImm's low word plus Valid and three high-word flags.
    words = 64 + 32 + 4
    geometry = 2 * 3 * 62 + ((b - 1) + b + 1 if c.expansion else 0)
    coefficients = 4 + 3 + 2 + 2
    consumers = int(c.advice) + len(c.memory_addons) + (17 if c.memory else 0)
    common = c.variants + registers + words + geometry + coefficients + c.exit
    v['from_columns'] = {'committed': (common, common + consumers),
                         'public': (common, common + consumers)}
    v['geometry'] = geometry
    v['terms'] = dict(variants=c.variants, registers=registers, words=words, geometry=geometry,
                      coefficients=coefficients, exit=int(c.exit), consumers=consumers)
    return v


def check_7(c):
    bound = 'extent' if c.expansion else '2^b'
    return f'final_pc = 0 mod 4, final_pc >= pc_base, (final_pc - pc_base)/4 < {bound}'


def section4(chosen, b=20):
    print(f'\n== 4. Front end, both program modes (from_columns at b = {b}) ==')
    for c in chosen:
        v = front_end_values(c, b)
        lc, lp = v['labels']['committed'], v['labels']['public']
        fc, fp = v['from_columns']['committed'], v['from_columns']['public']
        t6, w6 = v['setup6a']
        print(f'-- {c.name}')
        print(f'  check 7: {check_7(c)}; kappa term over the {c.variants} variant lanes')
        print(f'  router.cycles wire values {v["wire_3b"]}; hand-off values {v["handoff"]}; '
              f'memory.bytecode coefficients {v["coefficients"]} '
              f'(17 native, {v["coefficients"] - BASE_TAGS} additional)')
        print(f'  bytecode column values {v["columns"]}: committed sends them, public computes them; '
              f'labels committed {lc[0]} at w = 8, {lc[1]} at w > 8; public {lp[0]} and {lp[1]}')
        print(f'  router.slots equality-table entries {v["eq3a"]:,}; idle factors {v["idle3a"]} M; '
              f'memory.bytecode setup {t6 + w6} M ({t6} + {w6})')
        print(f'  from_columns, upper bounds: committed {fc[0]:,} M, {fc[1]:,} with every consumer; '
              f'public {fp[0]:,} M, {fp[1]:,}; terms {v["terms"]}')
    base = front_end_values(configuration('rv64i'))
    top = front_end_values(configuration(ALL_ON))
    assert base['from_columns']['committed'] == (624, 624) and sum(base['setup6a']) == 342
    assert top['from_columns']['committed'] == (666, 667) and top['setup6a'] == (118, 224)
    assert top['from_columns']['public'] == (666, 667) and (top['eq3a'], top['idle3a']) == (3969, 15)
    alone = front_end_values(configuration('rv64i_zicclsm'))
    assert sum(alone['setup6a']) == 342 and (alone['eq3a'], alone['idle3a']) == (3969, 15)
    assert top['geometry'] == 412 and base['geometry'] == 372


# ---------------------------------------------------------------- 5. expansion rows

M_OLD_ROWS = dict(MUL=1, MULHU=1, MULW=1, MULHSU=4, MULH=7, DIV=11, DIVU=7, REM=8, REMU=6,
                  DIVW=13, DIVUW=10, REMW=10, REMUW=8)             # arch-v3 4.1 table, replaced
PRECOMPILE_W = dict(KECCAKF=25, KECCAKF_XOR=42, SHA3_256_64=12)   # I/O words per call


def section5(chosen):
    print('\n== 5. Expansion rows and cycles ==')
    for c in chosen:
        parts = []
        if c.has('zicclsm'):
            parts.append('straddling load or store: 1 row, 1 fused cycle, one StraddleLoad (9) '
                         'or StraddleStore (10) record')
        if c.has('m'):
            parts.append('RV64M: 1 row, 0 expansion rows, 1 cycle')
        if c.has('zbc'):
            parts.append('CLMUL/CLMULH/CLMULR: 1 row, 0 expansion rows, 1 cycle')
        if c.has('xgf128'):
            parts.append('pair instruction: 1 row, 0 expansion rows, 1 cycle')
        if c.memory:
            parts.append('call of W words: W expansion rows, W + 1 cycles')
        print(f'-- {c.name}: ' + ('; '.join(parts) if parts else 'every instruction 1 row, 1 cycle; no expansion rows'))
    for name, old in M_OLD_ROWS.items():
        print(f'  {name:7s} rows 1, expansion rows 0, cycles 1 (arch-v3 sequence: {old})')
    for name, w in PRECOMPILE_W.items():
        print(f'  {name:12s} W = {w}: expansion rows {w}, cycles W + 1 = {w + 1} (LP 5.3: W + 2 = {w + 2})')


# ---------------------------------------------------------------- 6. static geometry

def section6(root, ledger, b=20, t=22, chosen=None):
    print('\n== 6. Static geometry, cache, proof size ==')
    for m in (2, 22, 24, 26):
        print(f'b = {b}, m = {m}: b_s = {1 + max(b, m - 2)}')
    sched = None
    if ledger is not None:
        sched = {b_s: ledger.johnson_rows().static_row(b_s) for b_s in (21, 22)}
    for b_s in (21, 22):
        level = sched[b_s]['levels'][0] if sched else None
        k0 = level['k'] if level else None
        d0 = level['d'] if level else None
        rows = 32 * 2 ** b_s
        code = 2 ** (b_s + 8)
        tree = 32 * (2 ** (d0 + 1) - 1) if d0 else None
        mib = 1 << 20
        print(f'b_s = {b_s}: k_0 = {k0} (Johnson static row), d_0 = {d0}; rows {rows / mib:.0f} MiB, '
              f'codeword {code / mib:.0f} MiB, tree {tree / mib:.1f} MiB')
    expected = {}
    if ledger is not None:
        expected = {b_s: float(sched[b_s]['bytes']) for b_s in (21, 22)}
        print(f'static opening expected bytes (Johnson static row): b_s = 21 '
              f'{expected[21]:,.0f}; b_s = 22 {expected[22]:,.0f}; difference '
              f'{expected[22] - expected[21]:,.0f}')
    for c in chosen or ():
        b_s = c.static_rows_exponent(b, 22)
        extra = f'; expected bytes {expected[b_s]:,.0f}' if expected else ''
        print(f'-- {c.name}: {c.sheets} sheet(s), b <= {c.b_max}, b_s = {b_s} at (b, m) = ({b}, <= 22); '
              f'C_bytecode {256 * c.sheets} values ({4096 * c.sheets:,} bytes){extra}')


def load_analysis(root):
    path = root / 'scripts' / 'binary_jolt_grinding_ledger.py'
    spec = importlib.util.spec_from_file_location('ledger', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules['ledger'] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- 7. levels

def load_composition(root, ledger):
    path = root / 'scripts' / 'binary_jolt_composition_bound.py'
    spec = importlib.util.spec_from_file_location('composition', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.ledger = ledger
    return module


def configuration_rows(comp, ledger, c, set_id=None):
    """The shared Johnson opening composition over c's layouts and static geometry."""
    comp.ledger = ledger
    yield from comp.committed_program_rows(set_id, configuration=c)


def section7(root, ledger, chosen, set_id=None):
    sid = ledger.DEFAULT_SET_ID if set_id is None else set_id
    bounds = ledger.johnson_rows().committed_bounds(os.cpu_count() or 1, [sid])
    openings = {(t, b_s): bound for (t, _, b_s), bound in bounds.items()}
    seen = set()
    for c in chosen:
        if c.geometry() in seen:
            continue
        seen.add(c.geometry())
        members = [x.name for x in CONFIGURATIONS if x.geometry() == c.geometry()]
        heading = (f'== 7. Levels (soundness 10.4), {c.name}: {c.sheets} sheet(s), b <= {c.b_max}, '
                   f'a >= {c.a_min}; same geometry: {", ".join(members)}')
        if set_id is not None:
            heading += f'; trace parameter set {ledger.parameter_set(set_id).name}'
        print(heading + ' ==')
        comp = load_composition(root, ledger)
        for t, w, eta, FV, arg, K, G, K_arg, G_arg in comp.committed_program_rows(
                set_id, configuration=c, positional=True, openings=openings):
            comp.print_row(t, eta, FV, arg, K, G, 2**30, committed=True,
                           w=w, K_arg=K_arg, G_arg=G_arg)


def main():
    global ROOT
    argv = sys.argv[1:]
    set_id = None
    named = None
    for flag in ('--parameter-set', '--configuration'):
        if flag in argv:
            at = argv.index(flag)
            if at + 1 == len(argv):
                sys.exit(f'{flag} takes a value')
            value = argv[at + 1]
            del argv[at:at + 2]
            if flag == '--parameter-set':
                if not value.isdigit():
                    sys.exit('--parameter-set takes a numeric set ID')
                set_id = int(value)
            else:
                named = configuration(value)
    args = [x for x in argv if not x.startswith('--')]
    if args:
        ROOT = Path(args[0])
    check_endpoints()
    if named is not None:
        chosen = [named]
    elif '--all' in argv:
        chosen = list(CONFIGURATIONS)
    else:
        chosen = [configuration(name) for name in DISCUSSED]
    ledger = load_analysis(ROOT) if ROOT is not None else None
    if '--levels' in argv:
        section7(ROOT, ledger, chosen if named is not None else
                 [configuration('rv64i'), configuration('rv64i_zicclsm'), configuration(ALL_ON)], set_id)
        return
    section1(ledger)
    section2(chosen)
    section3(chosen)
    nr = sum(router_entry_counts(20,20).values())
    print('merged rv64i inner/routes model_us:',
          [(nr*.6+3072*(2*m+2*a))/1000 for m,a in ((1.83,1.10),(.9,.7))])
    print('merged rv64i router setup_ms:',4*nr*1.83/1e6)

    section4([named] if named is not None else CONFIGURATIONS)
    section5(chosen)
    section6(ROOT, ledger, chosen=chosen)


if __name__ == '__main__':
    main()
    import binary_jolt_transcript_policy as transcript_policy
    print("Positional transcript cost model:", json.dumps(transcript_policy.summary(), sort_keys=True))
