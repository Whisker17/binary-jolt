#!/usr/bin/env python3
"""Counts for the amendments that the retired misaligned-access design owed.

Run from the repository root:

    python3 scripts/binary_jolt_misaligned_owed_counts.py

Part 1 recomputes the admitted layouts with log_K_ram >= 6 through the shared
layout rule and repo ledger (scripts/binary_jolt_grinding_ledger.py),
and re-runs the ledger's binding-layout sweep on the
smaller set. The set b <= 28, a >= 6 is the part of rv64i's domain with hidden
register names. All its layouts occupy trace sheet 0. Every configuration uses
one static sheet and admits b <= 28, with b_s = 1 + max(b_c, m - 2) for the
committed bytecode exponent b_c (committed program section 8.12).
Part 2 recomputes the router cost models of the packed-bit prover kernels,
reproducing the published rv64i figures first and then applying the Memory shape of
zicclsm, parametrically in selector widths and source words. Capture ROM uses
(6, 4) and four Memory words in every zicclsm configuration, with two shifted
Variant words. The source-lift model charges two additional word lifts and two
accumulations; reuse can reduce that charge. These are operation estimates.
"""
import importlib.util
import sys
from pathlib import Path
from binary_jolt_ra_layout import SPEC_DOMAIN, choose_layout

ROOT = Path(__file__).resolve().parents[1]


def load_analysis(root):
    path = root / 'scripts' / 'binary_jolt_grinding_ledger.py'
    spec = importlib.util.spec_from_file_location('ledger', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules['ledger'] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- part 1

def trace_width(b, a):
    """Log trace width under protocol section 2's shared balanced rule."""
    return 8 + choose_layout(b, a).p_t.bit_length() - 1


def layout_counts(a_min):
    rows = [(b, a, trace_width(b, a)) for b in SPEC_DOMAIN.bytecode_exponents for a in SPEC_DOMAIN.ram_exponents if a >= a_min]
    return (len(rows), sum(w == 8 for *_, w in rows), sum(w == 9 for *_, w in rows),
            [(b, a, w) for b, a, w in rows if a < 6])


def part1(ledger):
    print('== Layouts ==')
    for a_min in (5, 6):
        total, w8, w9, removed = layout_counts(a_min)
        print(f'a >= {a_min}: {total} layouts, {w8} at w = 8, {w9} at w = 9')
    _, _, _, removed = layout_counts(5)
    print(f'removed by a >= 6: {len(removed)} layouts, widths {sorted({w for *_, w in removed})}')
    # Cross-check against the ledger's own placement oracle.
    old8, old9 = ledger.admissible_layouts(1, 8), ledger.admissible_layouts(1, 9)
    assert (len(old8) + len(old9), len(old8), len(old9)) == (784, 784, 0)
    new8 = tuple(l for l in old8 if l[1] >= 6)
    new9 = tuple(l for l in old9 if l[1] >= 6)
    assert (len(new8) + len(new9), len(new8), len(new9)) == layout_counts(6)[:3]
    print(f'ledger oracle agrees: {len(new8) + len(new9)} = {len(new8)} + {len(new9)}')

    # Per-layout plan: batch `memory.read` is (a + t, 3). The register member has 6 + t rounds
    # (was 5 + t); it fits under the batch iff a >= 6. No entry of the plan moves.
    for b, a in new8 + new9:
        for t in (1, 22, 31):
            assert 6 + t <= a + t
            entries = ledger.front_end_entries(t, b, a)
            assert ('rounds', a + t, 3) in entries and ('rounds', 17, 2) in entries
    print('every admitted layout: register member 6 + t <= a + t; memory.read (a + t, 3), router.slots (17, 2)')

    old_binding = ledger.binding_layout_summary()

    original = ledger.admissible_layouts.__wrapped__

    def admitted(t, w):
        return tuple(l for l in original(t, w) if l[1] >= 6)
    ledger.admissible_layouts = admitted
    ledger.binding_layout_summary.cache_clear()
    binding = ledger.binding_layout_summary()
    for key in ('admitted_layouts', 'width_8_layouts', 'width_9_layouts', 'maximum_a',
                'maximum_round_degree', 'maximum_vector_length', 'binding_layout'):
        print(f'binding summary {key}: {old_binding[key]} -> {binding[key]}')
    assert binding['per_t'] == old_binding['per_t']
    print(f'per-t binding charges (t = 1..{ledger.ra_layout.LOG_T_MAX}): unchanged')
# ---------------------------------------------------------------- part 2

P1 = dict(M=1.83, A=1.10, R=0.7, L=0.4, Bk=0.6, sct=1.4, mrg=0.3, X=0.2, w=0.05)
P2 = dict(P1, M=0.9, A=0.7, R=0.2)
NIBBLE, BYTE = 257, 2056          # BucketPlacement::{Nibble, Byte}.word_entries()
MIB = 1 << 20


def price(ops, units):
    return sum(units[k] * v for k, v in ops.items())


def fold_tables(q_v, q_m, memory_word_bits=2):
    # bit slots 6 + word + selector bits, per shape (prover-kernels slot table);
    # Memory had one word bit (source list of 2), has three (source list of 8)
    return {'Variant': 1 << (6 + 4 + q_v), 'Shift': 1 << 15,
            'Memory': 1 << (6 + memory_word_bits + 3 + q_m),
            'Compare': 1 << 17, 'Branch': 1 << 7}


def bucket_layout(q_v, q_m, memory_words):
    # Element counts of FoldLayout for synthetic_router_shapes with no byte buckets.
    # Variant, Shift, Compare and Branch are the published figures (verified against
    # 10.4 MiB = 683,074 elements); Variant scales with its 2^{|q_V|} selector values.
    variant = (90_432 + (2 * 64 * NIBBLE if memory_words == 4 else 0)) * (1 << q_v) // 64
    memory = (1 << (3 + q_m)) * memory_words * NIBBLE
    return {'Variant': variant, 'Shift': 131_584, 'Memory': memory,
            'Compare': 394_752, 'Branch': 514}


ROW_LAYOUT = 65_792


def router_models(memory_words, q_v, q_m, row_tables, memory_row_terms, memory_cycle_fmadd):
    """Operations per cycle; returns (fold_pass ops, routers ops, once elements)."""
    access = 0.35
    capture = memory_words == 4
    bk = 88 + 32 * capture + 16 * 0.05 + 16 * memory_words * access + 48 * 0.20 + 32 * 0.06
    layout = sum(bucket_layout(q_v, q_m, memory_words).values())
    mrg_once = 3 * (layout + ROW_LAYOUT)
    fold = sum(fold_tables(q_v, q_m, (memory_words - 1).bit_length()).values())
    # source_lift per cycle: 48 L for six word lifts, 8 L digit/flag entries,
    # one L per row table; fmadd: Variant 5, Memory memory_cycle_fmadd, Compare 2.
    lift_cycle = dict(L=56 + row_tables + 16 * capture, A=5 + memory_cycle_fmadd + 2 + 2 * capture, R=3)
    # per visited row: four bytecode-word lifts; Variant 4 A + 1 R, Compare 1 M,
    # Branch 2 A + 1 R, Memory (if it has bytecode words) memory_row_terms A + 1 R.
    lift_row = dict(L=32, A=6 + memory_row_terms, R=2 + (1 if memory_row_terms else 0), M=1)
    products = dict(M=36, A=16, X=18)
    selectors = dict(L=40, M=0.5)
    claims = dict(M=1, A=5, sct=1)
    claims_row = dict(L=32, A=4)
    fold_ops = dict(M=1, Bk=bk, sct=1)
    fold_row = dict(Bk=64, mrg=5)
    return dict(q_v=q_v, bk=bk, layout=layout, mrg_once=mrg_once, fold=fold, lift_cycle=lift_cycle,
                lift_row=lift_row, products=products, selectors=selectors, claims=claims,
                claims_row=claims_row, fold_ops=fold_ops, fold_row=fold_row)


def evaluate(m, units, log_t, round_once=None):
    T = 1 << log_t
    rho = 0.25 if log_t == 22 else 1.0
    mrg_once = m['mrg_once'] if round_once is None else round_once
    once_mrg = mrg_once * units['mrg'] / T
    short = m['fold'] * (3 * units['M'] + 2 * units['A'] + 2.3) / T
    fold_pass = price(m['fold_ops'], units) + rho * price(m['fold_row'], units) + once_mrg
    lift_c = price(m['lift_cycle'], units)
    lift_r = rho * price(m['lift_row'], units)
    products = price(m['products'], units)
    selectors = price(m['selectors'], units)
    claims = price(m['claims'], units) + rho * price(m['claims_row'], units)
    total = fold_pass + short + lift_c + lift_r + products + selectors + claims
    non_mar = total - (sum(units[k] * v for ops in (m['fold_ops'], m['lift_cycle'], m['products'],
                                                     m['selectors'], m['claims'])
                           for k, v in ops.items() if k in 'MAR')
                       + rho * sum(units[k] * v for ops in (m['fold_row'], m['lift_row'], m['claims_row'])
                                   for k, v in ops.items() if k in 'MAR')
                       + m['fold'] * (3 * units['M'] + 2 * units['A']) / T)
    return dict(fold_pass=fold_pass, short=short, lift_c=lift_c, lift_r=lift_r,
                lift_row_ns=price(m['lift_row'], units), products=products,
                selectors=selectors, claims=claims, total=total, non_mar=non_mar)


def threshold(x):
    return round(1.25 * x)


WITH_BOTH = 'rv64im_zicclsm_zbc_xgf128_xkeccak'
SHAPES = {(6, 4): 'all configurations; source-list width follows zicclsm'}


def part2():
    print('\n== Router models ==')
    old = router_models(memory_words=2, q_v=6, q_m=4, row_tables=3, memory_row_terms=0,
                        memory_cycle_fmadd=2)
    new = router_models(memory_words=4, q_v=6, q_m=4, row_tables=4, memory_row_terms=2,
                        memory_cycle_fmadd=2)
    for label, m, once in (('rv64i', old, 2.2e6), (WITH_BOTH, new, new['mrg_once'])):
        print(f"{label}: Bk/cycle {m['bk']:.2f}; fold tables {m['fold']:,}; bucket layout "
              f"{m['layout']:,} elements = {m['layout'] * 16 / MIB:.2f} MiB; mrg once "
              f"{m['mrg_once']:,} (model uses {once:,.0f})")
        for units, name in ((P1, 'point 1'), (P2, 'point 2')):
            r22, r20 = evaluate(m, units, 22, once), evaluate(m, units, 20, once)
            print(f"  {name}: fold_pass {r22['fold_pass']:.2f} [{r20['fold_pass']:.2f}]; short "
                  f"{r22['short']:.2f} [{r20['short']:.2f}]; lift/cycle {r22['lift_c']:.2f}; "
                  f"lift/row {r22['lift_r']:.2f} [{r20['lift_r']:.2f}] ({r22['lift_row_ns']:.2f}/row); "
                  f"products {r22['products']:.2f}; selectors {r22['selectors']:.2f}; claims "
                  f"{r22['claims']:.2f} [{r20['claims']:.2f}]; TOTAL {r22['total']:.2f} "
                  f"[{r20['total']:.2f}]; thresholds fold {threshold(r22['fold_pass'])}, "
                  f"{threshold(r20['fold_pass'])}; routers {threshold(r22['total'])}, "
                  f"{threshold(r20['total'])}; non-MAR {r22['non_mar']:.2f}")
    # Bucket layouts of fold_pass, per worker and on 12 workers
    print('\n== Bucket layouts ==')
    for label, m in (('rv64i', old), (WITH_BOTH, new)):
        base = m['layout']
        trace_words = 7 if label == WITH_BOTH else 5
        default = base + trace_words * 8 * (BYTE - NIBBLE)
        values = 1 << m['q_v']
        all64 = base + trace_words * values * (BYTE - NIBBLE)
        print(f"{label}: none {base * 16 / MIB:.2f} MiB, default {default * 16 / MIB:.2f} MiB, "
              f"all {values} {all64 * 16 / MIB:.2f} MiB; on 12 workers {12 * base * 16 / MIB:.1f}, "
              f"{12 * default * 16 / MIB:.1f}, {12 * all64 * 16 / MIB:.1f} MiB")
        print(f"   Fold/W {m['fold']:,} each = {2 * m['fold'] * 16 / MIB:.2f} MiB together; "
              f"second buffers {m['fold'] * 16 / MIB:.2f} MiB")
    ratio = (new['layout'] + ROW_LAYOUT) / (old['layout'] + ROW_LAYOUT)
    print(f'merge on 12 workers scaled by layout ratio {ratio:.4f}: '
          f'{1.23 * ratio:.2f} at 22, {4.93 * ratio:.2f} at 20 (published 1.2, 4.9)')
    print('\n== Parametric fold tables and layouts ==')
    for q_v, q_m in ((6, 4),):
        ft = fold_tables(q_v, q_m, 2)
        bl = bucket_layout(q_v, q_m, 4)
        print(f'|q_V|={q_v} |q_M|={q_m} ({SHAPES[q_v, q_m]}): fold tables {sum(ft.values()):,} {ft}; layout '
              f'{sum(bl.values()):,} = {sum(bl.values()) * 16 / MIB:.2f} MiB')
    print('\n== Sums ==')
    for label, m in (('rv64i', old), (WITH_BOTH, new)):
        once = 2.2e6 if label == 'rv64i' else m['mrg_once']
        r = threshold(evaluate(m, P1, 22, once)['total'])
        r20 = threshold(evaluate(m, P1, 20, once)['total'])
        zeta22 = 0.13 if label == 'rv64i' else 0.14
        zeta20 = 0.53 if label == 'rv64i' else 0.57
        print(f'{label}: routers {r}, {r20}; adapters/routers {round(1.25 * evaluate(m, P1, 22, once)["total"] + zeta22)}, '
              f'{round(1.25 * evaluate(m, P1, 20, once)["total"] + zeta20)}; kernel sum {r + 254 + 192}; '
              f'12 threads {r / 9.6:.1f}')
    print('route setup is 4 M*N_R; pin total N_R from the normalized tensor generator')
    # LazyFoldedRa branch tables of AccessKind at the fourth bind
    for bits in (4,):
        print(f'AccessKind branch tables at the fourth bind, {bits} bits: {16 * (1 << bits) * 16} bytes')


# ---------------------------------------------------------------- part 3

def registers_model(k_reg, units, log_t):
    """registers/all_rows of the memory-kernels spec, K_reg = 2^k_reg registers."""
    rho = 0.25 if log_t == 22 else 1.0
    middle = k_reg - 2                      # address rounds 1 .. k_reg - 2
    ops = dict(M=1 * middle + 3 + 1 + 4 + 1, A=6 + 8 * middle + 2 + 2, R=2 * middle,
               L=8 + 4 * middle + 4 + 4, Bk=1 + 1 + middle + 1, sct=1,
               w=4 + 4 * middle + 4 + 4)
    per_chunk_m = (1 << k_reg) - 1          # checkpoint binds: 2^(k-1) + ... + 1
    model = price(ops, units) + rho * 3 * units['Bk'] + per_chunk_m * units['M'] / 4096
    return ops, per_chunk_m, model


def part3():
    print('\n== Registers and memory ==')
    for k in (5, 6):
        for units, name in ((P1, 'p1'), (P2, 'p2')):
            ops, chunk, m22 = registers_model(k, units, 22)
            _, _, m20 = registers_model(k, units, 20)
            print(f'k_reg={k} {name}: ops {ops}, {chunk} M/chunk; model {m22:.2f} [{m20:.2f}]; '
                  f'threshold {threshold(m22)} [{threshold(m20)}]')
    for units, name, base22, base20 in ((P1, 'p1', 196.5, 222.5), (P2, 'p2', 123.8, 141.2)):
        d22 = registers_model(6, units, 22)[2] - registers_model(5, units, 22)[2]
        d20 = registers_model(6, units, 20)[2] - registers_model(5, units, 20)[2]
        print(f'memory/all_rows {name}: delta {d22:.3f} [{d20:.3f}]; model {base22 + d22:.2f} '
              f'[{base20 + d20:.2f}]; threshold {threshold(base22 + d22)} [{threshold(base20 + d20)}]')
    # Sensitivity sets (i)-(iii) of the memory-kernels spec, Performance.
    sets = {'i': dict(P1, Bk=0.84, sct=3.1),
            'ii': dict(M=1.59, A=0.35, R=1.24, L=0.64, Bk=0.84, sct=3.1, mrg=1.1, X=1.2, w=0.04),
            'iii': dict(M=1.83, A=1.10, R=1.24, L=0.64, Bk=0.84, sct=3.1, mrg=1.1, X=1.2, w=0.05)}
    memory_old = {'i': 205.4, 'ii': 166.8, 'iii': 229.0}
    for name, units in sets.items():
        old, new = registers_model(5, units, 22)[2], registers_model(6, units, 22)[2]
        print(f'set ({name}): registers {old:.2f} -> {new:.2f}; memory {memory_old[name]} -> '
              f'{memory_old[name] + new - old:.2f}')
    for n_r in (75371,):
        for name, units in (('p1', P1), ('p2', P2)) + tuple(sets.items()):
            us = (n_r * units['Bk'] + 3072 * (2 * units['M'] + 2 * units['A'])) / 1e3
            print(f'inner/routes at N_R {n_r:,} {name}: {us:.2f} us, threshold {round(1.25 * us)}')
    wall = (1 << 22) / 9.6 / 1e6
    old_rows = dict(write=8.4, setup=0.6, commit=85, walk=3.5, lanes=17.5, outer_f2=111.0,
                    outer_f128=49.4, inner=0.1, routers=130.6, memory=107.5, h=2.0, handover=0.0,
                    tail=83.9, opening=84)
    capture = router_models(4, 6, 4, 4, 2, 2)
    capture_threshold = threshold(evaluate(capture, P1, 22)['total'])
    new_rows = dict(old_rows, routers=capture_threshold * wall, memory=264 * wall)
    for label, rows in (('old', old_rows), ('new', new_rows)):
        total = sum(rows.values())
        imported = total - rows['write'] - rows['setup'] - rows['h'] - rows['handover']
        fixed = rows['write'] + rows['setup'] + rows['h'] + rows['handover']
        f = (673 - fixed) / imported
        imported_w = imported - rows['walk']
        f_w = (673 - fixed - 7.1) / imported_w
        print(f"{label}: routers {rows['routers']:.1f} ms, memory.read to memory.bytecode {rows['memory']:.1f} ms; "
              f"partial sum {total:.1f}; imported {imported:.1f}, fixed {fixed:.1f}; f {f:.4f}; "
              f"with walk 7.1 fixed: imported {imported_w:.1f}, f {f_w:.4f}")
        for name, thr in (('outer_f2', 254), ('routers', 299 if label == 'old' else capture_threshold),
                          ('memory', 246 if label == 'old' else 264), ('tail', 192),
                          ('outer_f128', 113), ('commit', 93), ('opening', 102)):
            print(f'   {name}: {thr * f:.1f} / {thr * f_w:.1f}')
        print(f'   per ms of E: {100 / imported:.3f}% ; walk range partial sum '
              f'{total - rows["walk"] + 5.9:.1f} to {total - rows["walk"] + 7.1:.1f}')


def main():
    part1(load_analysis(ROOT))
    part2()
    part3()


if __name__ == '__main__':
    main()
