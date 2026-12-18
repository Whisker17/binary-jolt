"""Exact completion and soundness bounds for the F128 transcript.

usage: python3 scripts/binary_jolt_composition_bound.py --committed-program [--parameter-set ID]
       python3 -B scripts/binary_jolt_composition_bound.py --registration-levels [--registrations N]

Front-end phases come from the grinding ledger's plans; opening phases come from the
certified Johnson manifest (`binary-jolt-planner`, `gen_whir_schedules`), and committed-mode openings
from its selection (scripts/f128_johnson_committed.py). Public trace extremes are
`gen_whir_schedules --compose`. All probabilities and suffix filters are exact rationals. Security levels
use 60-digit Decimal logarithms, truncated to three places for display.
Native schedule modes exclude family registrations; --registration-levels prints
the conservative conditional publication envelopes of soundness section 8.
"""
import argparse
import importlib.util
import json
import os
import sys
from collections import namedtuple
from pathlib import Path
from fractions import Fraction as Fr
from decimal import Decimal, getcontext

getcontext().prec = 60
H = E = Fr(1, 2**128)
NATIVE_KAPPA = {'committed': Decimal('127.133'), 'public': Decimal('127.133')}
# The protocol's batch order after the one-lane mirror change: seven
# batches. Labels keep the pre-change zero-based batch indices without memory.image, so the hosted
# phase names `batching b3`, `coef b5` and `coef b7` of the family scripts are unchanged; index 1
# remains reserved for the retired inner sum-check.
BATCH_LABELS = (0, 2, 3, 4, 5, 6, 7)
BATCH_NAMES = ('spartan.outer', 'router.slots', 'router.cycles', 'memory.read', 'memory.value',
               'memory.bytecode', 'reduce.cycles')
# Member coefficients, by batch label: c.LaneA and c.LaneB of RouterShort (batch `router.slots`),
# RegistersReadChecking with tau_out (batch `memory.read`), RamValEvaluation (batch
# `memory.value`), BytecodeReadAddress (batch `memory.bytecode`), and RamRaProduct, BitsReduction
# and the ChunkMirror coefficients mu_c (batch `reduce.cycles`). Every one is linear, so a
# coefficient phase has error 1/|H| whatever its size (soundness spec, section 5).
MEMORY_VALUE, REDUCE_CYCLES = 5, 7
COEF_BATCHES = {2, 4, MEMORY_VALUE, 6, REDUCE_CYCLES}
# Pre-mirror coefficient batches include the inner sum-check at index 1.
IMPLEMENTED_COEF_BATCHES = {1, 4, MEMORY_VALUE, 6, REDUCE_CYCLES}


def mirror_entries(entries):
    """Protocol section 5 front end after the mirror change, from the pre-change entries.

    `grinding_ledger.front_end_entries` supplies the historical pre-lane input; the current Rust
    plan fixture producer applies this conversion. That input has vectors tau_F2 (8 + log T)
    and tau_F128 (m_F + log T), the 8 + log T rounds of `spartan.outer`, and the inner sum-check. The mirror protocol uses 6 + log T
    coordinates for `tau` and 6 + log T degree-three rounds for `spartan.outer`.
    ChunkMirror raises `reduce.cycles` to max(d_bytecode + 1, d_ram + 1, 3).
    """
    (k0, tau_f2, _), (k1, _, _), (k2, outer, d_outer), (k3, _, _), *middle, (k4, t, degree) = entries
    assert (k0, k1, k2, k3, k4) == ('vector', 'vector', 'rounds', 'rounds', 'rounds')
    assert tau_f2 == outer == 8 + t and d_outer == 3 and len(middle) == 6
    return ([('vector', 6 + t, 6 + t), ('rounds', 6 + t, 3)] + middle +
            [('rounds', t, max(degree, 3))])


def native_batches(entries):
    """(label, name, rounds, degree) of the seven batches, from `mirror_entries`."""
    rounds = [(n, d) for kind, n, d in entries if kind == 'rounds']
    return tuple((label, name, n, d) for label, name, (n, d) in zip(BATCH_LABELS, BATCH_NAMES, rounds))


LN2 = Decimal(2).ln()


def clog2(v): return (v - 1).bit_length()


def average_floor_margins(bound, verifier_queries, outward_q, collision):
    """Exact slacks of the two average-floor inequalities of soundness §10.5 at verifier
    query count `verifier_queries` and outward query budget `outward_q`."""
    at_one = bound.eta + bound.FV + collision * (1 + verifier_queries)**2
    at_q = bound.eta * outward_q + bound.FV + collision * (outward_q + verifier_queries)**2
    return 1 - outward_q * at_one, 1 - at_q


def front_end_segments(t, b, a, committed=False, capture=False, *, segments=(),
                       implemented=False, positional_runs=False):
    """Front-end phases before and after memory.value; `implemented=True` gives the pre-mirror
    protocol (tau_F2, tau_F128, and the inner sum-check), pinned to the implemented protocol until the
    implementation PR regenerates the Rust Keccak budget fixture."""
    entries = ledger.front_end_entries(t, b, a, segments=segments)
    ent = entries if implemented else mirror_entries(entries)
    vec = [e for e in ent if e[0] == 'vector']
    before, after = [], []
    ph = before
    def emit(name, bits=0, loss=1, count=1):
        if positional_runs:
            ph.append((count, bits, loss))
        else:
            ph.append((name, bits, loss * H))

    def ground(name, L, own_seed_phase=True):
        g = clog2(L)
        if g >= 1 and own_seed_phase and not positional_runs: ph.append(('seed ' + name, 0, Fr(0)))
        emit(name, g, L)
    if implemented:
        ground('tau F2', vec[0][1])
        ground('tau F128', vec[1][1], own_seed_phase=False)   # its seed shares the phase of tau F2
        batches = [(bi, count, deg) for bi, (_, count, deg) in enumerate(e for e in ent if e[0] == 'rounds')]
        coef_batches, reduce_name = IMPLEMENTED_COEF_BATCHES, 'rho_B, BitsReduction x6, RamRaProduct x2'
        tau_out = 2
    else:
        ground('tau', vec[0][1])
        batches = [(bi, count, deg) for bi, _, count, deg in native_batches(ent)]
        coef_batches, reduce_name = COEF_BATCHES, 'rho_B, BitsReduction x5, RamRaProduct x2, ChunkMirror mu'
        tau_out = 1
    for bi, count, deg in batches:
        if committed and bi == MEMORY_VALUE:
            ph = after
        if bi == 4: ground('tau_out + 3 coef', vec[tau_out][1])
        elif committed and bi in (MEMORY_VALUE, REDUCE_CYCLES):
            name = 'rho_I, c.Val, c.Final' if bi == MEMORY_VALUE else reduce_name
            emit(name)
        elif bi in coef_batches:
            # Cap joins the existing linear coefficient phase after router.cycles fixes z_cap.
            label = 'memory.bytecode coefficients including c.Cap' if capture and bi == 6 else f'coef b{bi}'
            emit(label)
        emit(f'batching b{bi}')
        if positional_runs:
            emit(None, clog2(deg), deg, count)
        else:
            for r in range(count): ground(f'round b{bi} r{r}', deg)
    if committed and ledger.layout_geometry(b, a, log_T=t, segments=segments).w == 9:
        emit('S_0')
    emit('rho')
    return tuple(before), tuple(after)


def image_phases(m):
    return (('batching b5i', 0, H),) + tuple(
        phase for r in range(m)
        for phase in ((f'seed b5i r{r}', 0, Fr(0)), (f'round b5i r{r}', 1, 2 * H)))


def front_end_phases(t, b, a):
    before, after = front_end_segments(t, b, a)
    return before + after


def layouts(t, w=8):
    return ledger.admissible_layouts(t, w)


def terms(ph):
    """(eta, F_V): eta = max e / 2**g, and F_V sums each e over 2**(bits from its phase on).

    With dyadic Fraction errors (all of them in practice) both are exact integer sums over
    one power of two; otherwise the Fraction loop gives the same values. An empty phase
    list (an opening with no commit samples) is the zero bound."""
    if not ph:
        return Fr(0), Fr(0)
    if all(type(e) is Fr and not e.denominator & (e.denominator - 1) for _, _, e in ph):
        weighted = [(e.numerator, e.denominator.bit_length() - 1 + g) for _, g, e in ph]
        top = max(k for _, k in weighted)
        eta = Fr(max(n << (top - k) for n, k in weighted), 1 << top)
        s, filtered = 0, []
        for _, g, e in reversed(ph):
            s += g; filtered.append((e.numerator, e.denominator.bit_length() - 1 + s))
        top = max(k for _, k in filtered)
        return eta, Fr(sum(n << (top - k) for n, k in filtered), 1 << top)
    eta = max(e / 2**g for _, g, e in ph)
    s, FV = 0, Fr(0)
    for _, g, e in reversed(ph):
        s += g; FV += e / 2**s
    return eta, FV


def nlog2(x):
    x = Fr(x); return (Decimal(x.denominator).ln() - Decimal(x.numerator).ln()) / LN2


def trunc3(d): return (d * 1000).to_integral_value(rounding='ROUND_FLOOR') / 1000


def security_level(eta, FV, v, average):
    """Decide the resource bound in rational q; logarithms only display its level."""
    v = Fr(v)
    c = Fr(3, 2**257) + Fr(1, 2**504)
    def B(q):
        return eta * q + FV + c * (q + v)**2
    at_one = B(1)
    def ok(q):
        return q * at_one <= 1 and B(q) <= 1 if average else q * B(q) <= 1
    lo, hi = Fr(1), Fr(2**140)
    assert ok(lo) and not ok(hi)
    for _ in range(256):
        mid = (lo + hi) / 2
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return -nlog2(lo)


def advice_registration_envelope(eta, FV, registrations):
    """Charge Part A without assuming a registration position or any later grind.

    The base bound must already include the record-point error. Adding to eta
    also covers a code draw sharing that phase; adding to FV discards suffix
    filtering conservatively. This is an envelope, not an exact phase inventory.
    """
    if not isinstance(registrations, int) or registrations < 0:
        raise ValueError('registrations must be a nonnegative integer')
    error = 6 * registrations * H
    return eta + error, FV + error


def registration_levels(registrations=1):
    """Conditional envelopes for the published native completion ceilings."""
    result = []
    for domain, completion, v in (('version 1 / public', H / 4, 2**21),
                                  ('committed', H / 4, 2**30)):
        eta, FV = advice_registration_envelope(H, completion, registrations)
        result.append(dict(domain=domain, registrations=registrations,
                           eta_times_H_inverse=str(eta / H),
                           FV_times_H_inverse=str(FV / H),
                           avg=str(trunc3(kappa_avg(eta, FV, v))),
                           q=str(trunc3(nlog2(eta))),
                           wc=str(trunc3(kappa_wc(eta, FV, v)))))
    return result


def kappa_avg(eta, FV, v):
    return security_level(eta, FV, v, average=True)


def kappa_wc(eta, FV, v):
    return security_level(eta, FV, v, average=False)


Bound = namedtuple('Bound', 'eta FV K G bits')


def positional_phases(ph):
    """Discard obsolete seed draws, preserving every algebraic phase.

    ProtocolTag entries separate sheet folds, column draws, and static
    face batching. The sponge-native nonce check shares its protected draw.
    """
    return [(name, g, error) for name, g, error in ph
            if not (name.startswith("seed ") or name.endswith(" seed"))]


def positional_bound(ph):
    return phase_bound(positional_phases(ph))


def phase_bound(ph):
    eta, FV = terms(ph)
    return Bound(eta, FV, len(ph), sum(bool(g) for _, g, _ in ph),
                 sum(g for _, g, _ in ph))


def compose(*bounds):
    """Concatenate phase summaries; later grinding filters every earlier error."""
    result = Bound(Fr(0), Fr(0), 0, 0, 0)
    for bound in bounds:
        result = Bound(max(result.eta, bound.eta),
                       result.FV / 2**bound.bits + bound.FV,
                       result.K + bound.K, result.G + bound.G,
                       result.bits + bound.bits)
    return result


def front_end_bounds(t, b, a):
    return tuple(phase_bound(ph) for ph in front_end_segments(t, b, a, True))


def dyadic_exponent(x):
    """k with x = n / 2**k in lowest terms. Every phase error, and so every F_V, is dyadic."""
    d = x.denominator
    assert d & (d - 1) == 0, f'F_V {x} is not dyadic'
    return d.bit_length() - 1


def static_extremes(groups, image, static):
    """Extremes of compose(before, image[m], suffix, static[b_s]) over the candidates in order.

    groups holds (b, a, before, suffix, ((m, b_s values), ...)). The result is
    (eta, FV, arg, K, G, K_arg, G_arg) with arg = (b, a, m, b_s), each arg the first
    maximiser in candidate order, as a loop composing every candidate gives. compose is an
    exact left fold, so a candidate's F_V is
    before.FV / 2**(image[m].bits + suffix.bits + static[b_s].bits)
    + image[m].FV / 2**(suffix.bits + static[b_s].bits) + suffix.FV / 2**static[b_s].bits
    + static[b_s].FV. Every F_V is dyadic, so each term is an integer over one power of two
    and F_V is summed and compared as an integer."""
    if not groups:
        return Fr(0), Fr(0), None, 0, 0, None, None
    ms = sorted({m for *_, rows in groups for m, _ in rows})
    used = sorted({b_s for *_, rows in groups for _, values in rows for b_s in values})
    # A prefix compose(before, image[m], suffix) has F_V = numerator / 2**inner.
    inner = max(max(dyadic_exponent(before.FV) + max(image[m].bits for m, _ in rows) + suffix.bits,
                    max(dyadic_exponent(image[m].FV) for m, _ in rows) + suffix.bits,
                    dyadic_exponent(suffix.FV))
                for _, _, before, suffix, rows in groups)
    widest = max(static[b_s].bits for b_s in used)
    scale = max(inner + widest, max(dyadic_exponent(static[b_s].FV) for b_s in used))
    heads = {m: (image[m].FV.numerator, dyadic_exponent(image[m].FV), image[m].bits,
                 image[m].K, image[m].G) for m in ms}
    tails = {b_s: (static[b_s].FV.numerator << (scale - dyadic_exponent(static[b_s].FV)),
                   scale - inner - static[b_s].bits, static[b_s].K, static[b_s].G) for b_s in used}
    eta = max([Fr(0)] + [bound.eta for _, _, before, suffix, _ in groups for bound in (before, suffix)]
              + [image[m].eta for m in ms] + [static[b_s].eta for b_s in used])
    best, arg, K, G, K_arg, G_arg = None, None, 0, 0, None, None
    for b, a, before, suffix, rows in groups:
        outer = inner - suffix.bits
        front = before.FV.numerator, dyadic_exponent(before.FV)
        back = suffix.FV.numerator << (inner - dyadic_exponent(suffix.FV))
        for m, values in rows:
            numerator, exponent, bits, image_K, image_G = heads[m]
            # compose(before, image[m], suffix).FV * 2**inner.
            prefix = ((front[0] << (outer - front[1] - bits)) + (numerator << (outer - exponent))
                      + back)
            prefix_K = before.K + image_K + suffix.K
            prefix_G = before.G + image_G + suffix.G
            for b_s in values:
                tail, shift, tail_K, tail_G = tails[b_s]
                # compose(before, image[m], suffix, static[b_s]).FV * 2**scale.
                scaled = (prefix << shift) + tail
                if best is None or scaled > best:
                    best, arg = scaled, (b, a, m, b_s)
                if prefix_K + tail_K > K:
                    K, K_arg = prefix_K + tail_K, (b, a, m, b_s)
                if prefix_G + tail_G > G:
                    G, G_arg = prefix_G + tail_G, (b, a, m, b_s)
    return eta, Fr(best, 1 << scale), arg, K, G, K_arg, G_arg


def committed_program_rows(set_id=None, configuration=None, positional=False, openings=None):
    """Version 2 (committed program) extremes over a configuration's admitted layouts.

    configuration is a Configuration of scripts/binary_jolt_configuration_counts.py.
    None uses rv64i's 784 layouts and b_s = 1 + max(b, m - 2). Explicit configurations
    use their own admitted layouts, static geometry and capture phases. With zicclsm
    the static geometry ranges over every committed bytecode exponent 1 <= b_c <= b of
    the public ROM tail (committed program 8.12); arg records the b_s of the maximiser.

    Each candidate is compose(commit[b_s], before, image[m], after, opening[b_s]): the
    commit sample phases of the trace source that the opening at (log T, b_s) reads, the
    front end and the selected committed-mode opening (two recursions or a slice join,
    scripts/f128_johnson_committed.py), which starts with the joint bridge. The source's
    level-0 list size bounds the commit samples, so their error follows the source
    (johnson-opening section 11). openings maps (t, b_s) to the (commit, opening) Bounds;
    without it each opening is selected here."""
    summarize = positional_bound if positional else phase_bound
    set_id = ledger.DEFAULT_SET_ID if set_id is None else set_id
    rows = ledger.johnson_rows()
    image = {m: summarize(image_phases(m)) for m in ledger.IMAGE_EXPONENTS}
    profile = configuration
    for t in range(1, ledger.ra_layout.LOG_T_MAX + 1):
        w = 8
        log_rows = t + w - 8
        dimensions_for_width = ([(b, a) for b, a, width in profile.admitted()
                                 if width == w] if profile else layouts(t, w))
        fronts, values = {}, {}
        for b, a in dimensions_for_width:
            fronts[b, a] = (tuple(summarize(ph) for ph in profile.front_end(sys.modules[__name__], t, b, a))
                            if profile else tuple(summarize(ph) for ph in front_end_segments(t, b, a, True)))
            values[b, a] = tuple((m, profile.static_rows_exponents(b, m) if profile
                                  else (ledger.static_rows_exponent(b, m),))
                                 for m in ledger.image_exponents(a))
        used = sorted({b_s for rows_ba in values.values() for _, bs in rows_ba for b_s in bs})
        selected = {b_s: openings[t, b_s] if openings is not None
                    else committed_bounds(rows.committed_opening(log_rows, b_s, set_id)) for b_s in used}
        commit = {b_s: pair[0] for b_s, pair in selected.items()}
        static = {b_s: pair[1] for b_s, pair in selected.items()}
        # compose is an exact, associative left fold from zero, so a candidate equals
        # compose(compose(commit[b_s], before), image[m], after, opening[b_s]);
        # static_extremes folds in image[m] and opening[b_s]. A layout's candidates split
        # into consecutive runs of one commit, which keeps the candidate order.
        groups = []
        for (b, a), rows_ba in values.items():
            before, after = fronts[b, a]
            for run_commit, run in commit_runs(rows_ba, commit):
                groups.append((b, a, compose(run_commit, before), after, run))
        eta, FV, arg, K, G, K_arg, G_arg = static_extremes(groups, image, static)
        # Recompose each maximiser directly, and once from its concatenated phases.
        for value, field, dimensions in ((FV, 'FV', arg), (K, 'K', K_arg), (G, 'G', G_arg)):
            if dimensions is not None:
                b, a, m, b_s = dimensions
                before, after = fronts[b, a]
                bound = compose(commit[b_s], before, image[m], after, static[b_s])
                assert getattr(bound, field) == value, (t, w, dimensions, field)
        if arg is not None and openings is None and not profile:
            b, a, m, b_s = arg
            before_phases, after_phases = front_end_segments(t, b, a, True)
            opening = rows.committed_opening(log_rows, b_s, set_id)
            phases = (tuple(opening['commit']) + before_phases + image_phases(m) + after_phases
                      + opening['ph'])
            assert summarize(phases) == compose(commit[b_s], fronts[b, a][0], image[m],
                                                fronts[b, a][1], static[b_s])
        assert eta == H
        yield t, w, eta, FV, arg, K, G, K_arg, G_arg


def committed_bounds(opening):
    """The (commit, opening) Bounds of one selected committed-mode opening: the commit
    sample phases of its trace source, then its own phases."""
    return phase_bound(opening['commit']), opening['bound']


def commit_runs(values, commit):
    """Split a layout's ((m, b_s values), ...) into consecutive runs that share
    commit[b_s], in order: yields (commit, ((m, b_s values), ...))."""
    runs = []
    for m, bs in values:
        for b_s in bs:
            if runs and runs[-1][0] == commit[b_s]:
                last = runs[-1][1]
                if last[-1][0] == m:
                    last[-1] = (m, last[-1][1] + (b_s,))
                else:
                    last.append((m, (b_s,)))
            else:
                runs.append((commit[b_s], [(m, (b_s,))]))
    return [(c, tuple(run)) for c, run in runs]


def positions_squeeze_bytes(level):
    """Consumed 16-byte challenge windows, including the discarded suffix."""
    return 0 if level['all'] else 16 * ((level['Q'] + 3) // 4)


def print_row(t, eta, FV, arg, K, G, v, committed=False, w=None, K_arg=None, G_arg=None):
    x = eta * 2**128
    etas = '2^-128' if x == 1 else f'2^-128*(1+2^-{trunc3(nlog2(x - 1))})'
    ka = kappa_avg(eta, FV, v)
    scaled = FV * 2**128
    units = scaled.numerator * 10**6 // scaled.denominator
    display = (f'{units // 10**6}.{units % 10**6:06d}' if committed
               else f'{Decimal(scaled.numerator) / Decimal(scaled.denominator):.12f}')
    dimensions = f't={t:2d}' + (f' w={w}' if w is not None else '')
    maximisers = f' K_argmax={K_arg} G_argmax={G_arg}' if committed else ''
    print(f'{dimensions} eta={etas} -log2F_V={trunc3(nlog2(FV)):.3f} argmax={arg} '
          f'2^128F_V={display} '
          f'k_avg={trunc3(ka):.3f} ({ka:.15f}) k_q={trunc3(nlog2(eta)):.3f} '
          f'k_wc={trunc3(kappa_wc(eta, FV, v)):.3f} K<={K} |G|<={G}{maximisers}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--committed-program', action='store_true')
    modes.add_argument('--registration-levels', action='store_true')
    parser.add_argument('--registrations', type=int, default=1)
    parser.add_argument('--parameter-set', type=int, metavar='ID')
    args = parser.parse_args()
    if args.registration_levels:
        print(json.dumps(registration_levels(args.registrations), indent=2))
        return
    global ledger
    source = importlib.util.spec_from_file_location(
        'ledger', Path(__file__).with_name('binary_jolt_grinding_ledger.py'))
    ledger = importlib.util.module_from_spec(source)
    sys.modules[source.name] = ledger
    source.loader.exec_module(ledger)
    set_id = ledger.DEFAULT_SET_ID if args.parameter_set is None else args.parameter_set
    try:
        ledger.parameter_set(set_id)
    except ValueError as error:
        parser.error(f'--parameter-set {set_id}: {error}')
    bounds = ledger.johnson_rows().committed_bounds(os.cpu_count() or 1, [set_id])
    openings = {(t, b_s): bound for (t, s, b_s), bound in bounds.items()}
    for t, w, eta, FV, arg, K, G, K_arg, G_arg in committed_program_rows(set_id, openings=openings):
        print_row(t, eta, FV, arg, K, G, 2**30, committed=True, w=w, K_arg=K_arg, G_arg=G_arg)


if __name__ == '__main__':
    main()
