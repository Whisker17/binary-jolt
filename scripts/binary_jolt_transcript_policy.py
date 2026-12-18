#!/usr/bin/env python3
"""Recompute native Johnson component ledgers without editing crate fixtures.

--registration-levels prints the registration-inclusive conditional envelopes
of soundness section 8; the native manifests do not certify family levels.
"""
import argparse
import json
from fractions import Fraction as F
from pathlib import Path
try:
    from . import binary_jolt_sweeps as sweeps
    from . import binary_jolt_fixture as D
    from . import binary_jolt_grinding_ledger as L
    from . import binary_jolt_composition_bound as C
    from . import binary_jolt_configuration_counts as CF
    from . import binary_jolt_transcript_counts as TC
except ImportError:
    import binary_jolt_sweeps as sweeps
    import binary_jolt_fixture as D
    import binary_jolt_grinding_ledger as L
    import binary_jolt_composition_bound as C
    import binary_jolt_configuration_counts as CF
    import binary_jolt_transcript_counts as TC

HERE = Path(__file__).resolve().parent
C.ledger = L


def pair(value):
    value = F(value)
    return [str(value.numerator), str(value.denominator)]


def nonce_charge(bits):
    return sum((L.expected_nonce_bytes(g) for g in bits), F(0))


def rows():
    return L.johnson_rows()


def site_bits(row):
    return rows().site_bits(row)


def opening_cost(row):
    """A Johnson row's opening: its bytes include the expected nonce bytes of its sites."""
    return dict(**({"t": row["t"]} if "t" in row else {"b_s": row["b_s"]}),
                identity=row.get("set_id", row.get("b_s")),
                nonce_bytes=pair(nonce_charge(site_bits(row))),
                opening_bytes=pair(row["bytes"]),
                seconds=pair(row["seconds"]))


def summary():
    row = rows().trace_row(22)
    opening = nonce_charge(site_bits(row))
    plan = L.front_end_plan(22,20,20,2)
    committed = nonce_charge(site["bits"] or 0 for site in plan["sites"])
    public = committed - 2*L.expected_nonce_bytes(1)
    fixed_front=16*(sum(n*d for kind,n,d in L.front_end_entries(22,20,20) if kind=="rounds")
                    +sum((6,2,5,18,7,4,1,256)))
    # Prefix, registration digest, trace and RAM exponents, final PC and two lengths.
    framing = 9 + 32 + 2 + 8 + 2 * 8
    opening_size=row["bytes"]
    maximum_nonce=sum((g+13)//7 for g in site_bits(row) if g)
    return dict(public_fixed_front=fixed_front,
                # The commitment is the root and the level-0 commit-sample answers; the
                # opening bytes exclude both.
                public_expected_proof=float(fixed_front+framing+32+row["commit_sample_bytes"]
                                            +public+opening_size),
                opening_expected_bytes=float(opening_size),
                opening_maximum_nonce_bytes=maximum_nonce,
                cost_model_version=L.COST_MODEL_VERSION,
                per_attempt_keccak_calls=1,
                opening_nonce_before=sum(L.nonce_bytes(g) for g in site_bits(row)),
                opening_nonce_after=float(opening),
                public_front_nonce_before=plan["nonce_bytes"]-2*L.nonce_bytes(1), public_front_nonce_after=float(public),
                committed_front_nonce_before=plan["nonce_bytes"], committed_front_nonce_after=float(committed),
                looped_transcript_inventory=TC.looped_inventory_summary())


CONFIGURATIONS = ("rv64i", "rv64im", "rv64i_zicclsm", CF.ALL_ON)


def sweep_inputs():
    # The spec includes b=25..28 beyond the native verifier's bytecode limit.
    layouts = L.admissible_layouts(1, 8)
    for name in CONFIGURATIONS:
        cfg = CF.configuration(name)
        assert tuple((b, a) for b, a, w in cfg.admitted() if w == 8) == layouts
        assert all(cfg.static_rows_exponents(b, m) == (L.static_rows_exponent(b, m),)
                   for b, a in layouts for m in L.image_exponents(a))
    return [[(b, a, *C.front_end_segments(t, b, a, True, positional_runs=True))
             for b, a in layouts] for t in range(1, L.ra_layout.LOG_T_MAX + 1)]


def public_rows(write=True, progress=True, result=None):
    if result is None:
        result = sweeps.sweep("public")["public"]
    if progress:
        for set_id in range(1, 7):
            print("public phases", set_id, flush=True)
    D.publish("public_positional", result, write=write)


def review_counts():
    """Recompute the Johnson byte comparisons and positional resource preconditions."""
    data=rows().manifest()
    traces,statics=data['traces'],data['statics']
    selected=rows().committed_openings(data,2)
    sources=traces+[rows().source_row(t,op['source']) for (t,_,_),op in selected.items()]
    default,second=rows().trace_row(22,1),rows().trace_row(22,2)
    # Keep the reviewed bound until the ledger includes both omitted draws (soundness §10.4).
    K=347
    front_squeeze=16*L.binding_layout_summary()['maximum_vector_length']+8
    static_squeeze=max(C.positions_squeeze_bytes(l)+(8 if l['gq'] else 0)
                       for r in statics for l in r['levels'])
    squeeze=max(front_squeeze, max(C.positions_squeeze_bytes(l)+(8 if l['gq'] else 0)
                            for r in sources+statics for l in r['levels']))
    blocks=-(-squeeze//TC.RATE)
    # A slice join opens a trace prefix, a static prefix and a tail trace row, and its common
    # tape is at most the largest sampled Q of any level, so count every sampled level there.
    Q=max(l['Q'] for r in sources+statics for l in r['levels'] if not l['all'])
    def hashes(row):
        return sum((1<<(l['d']+1))-1 if l['all'] else min((1<<(l['d']+1))-1,Q*(l['d']+1))
                   for l in row['levels'])
    trace_hashes=max(hashes(r) for r in sources)
    static_hashes=max(hashes(r) for r in statics)
    # Two trace rows (the trace and a join tail), one static row, and three main digest
    # calls for statement, key and descriptor checks.
    vS=2*trace_hashes+static_hashes+3
    v=1<<30; ppsi=32; pS=(1<<29)+1
    A=(v-blocks*K-ppsi)*TC.RATE
    assert A//TC.RATE+blocks*K+ppsi==v
    assert vS+pS+K+1<=v
    sizes=[default['bytes'],second['bytes']]
    result=dict(cost_model_version=L.COST_MODEL_VERSION,
        comparisons=dict(default=L.decimal(sizes[0],4),set2=L.decimal(sizes[1],4),
            sets_at_22={str(r['set_id']):L.decimal(r['bytes'],2) for r in traces if r['t']==22},
            default_exact=pair(sizes[0]),set2_exact=pair(sizes[1]),
            default_minus_set2_exact=pair(sizes[0]-sizes[1])),
        resources=dict(K=K,max_squeeze_bytes=squeeze,max_squeeze_blocks=blocks,
            static_squeeze_bytes=static_squeeze,front_squeeze_bytes=front_squeeze,
            max_sampled_queries=Q,trace_merkle_queries=trace_hashes,static_merkle_queries=static_hashes,
            main_digest_queries=vS,setup_permutation_queries=ppsi,setup_digest_queries=pS,
            absorbed_byte_limit=A,digest_query_sum=vS+pS+K+1,v=v))
    (HERE/'binary_jolt_transcript_review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


def regenerate(write=False):
    data=rows().manifest()
    costs={section:[opening_cost(row) for row in data[section]]
           for section in ("traces","statics")}
    result = sweeps.sweep("transcript")
    phase_rows = []
    for name in CONFIGURATIONS:
        for set_id, group in enumerate(result["committed"], 1):
            phase_rows.extend(dict(row, configuration=name) for row in group)
            print("phases", name, set_id, flush=True)
    data=dict(summary=summary(),costs=costs,phase_rows=phase_rows)
    D.publish('transcript_policy', data, write=write)
    if write:
        # Keep each positional row on one line for review.
        path, _ = D.paths('transcript_policy')
        projected = D.manifest('transcript_policy', data)
        summary_rows = projected.pop('set1_phase_summary')
        body = json.dumps(projected, indent=2, ensure_ascii=False)[:-2]
        lines = ',\n'.join('    ' + json.dumps(row) for row in summary_rows)
        path.write_text(body + ',\n  "set1_phase_summary": [\n' + lines + '\n  ]\n}\n')
    print(json.dumps(data["summary"],indent=2))
    public_rows(write=write, progress=False, result=result["public"])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration-levels', action='store_true')
    parser.add_argument('--registrations', type=int, default=1)
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--public-check', action='store_true')
    parser.add_argument('--review', action='store_true')
    parser.add_argument('--public', action='store_true')
    args = parser.parse_args()
    if args.registration_levels:
        print(json.dumps(C.registration_levels(args.registrations), indent=2))
    elif args.review:
        review_counts()
    elif args.public or args.public_check:
        public_rows(write=args.public, progress=args.public)
    else:
        regenerate(write=args.write)
