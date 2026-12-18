"""Offline transcript inventory and canonical nonce policy checks."""
from itertools import product
from pathlib import Path
import subprocess
import sys
import unittest

class TranscriptCounts(unittest.TestCase):
    def test_counted_round_inventory(self):
        from scripts.binary_jolt_transcript_counts import inventory, looped_inventory_summary
        self.assertEqual(looped_inventory_summary(), dict(
            round_count_words=0, front_end_round_count_words=0,
            whir_round_count_words=0, round_count_absorbed_bytes=0,
            absorbed_bytes_before_counts=33776, absorbed_bytes=33776,
            direct_wire_count_bytes=0, permutations=402, nonce_sites=206,
            stage_permutations=dict(commit=2,spartan=49,router=43,
                                    memory=80,reduce=55,open=173)))
        messages=inventory()
        self.assertEqual(next(m.count for m in messages
                              if m.name=='entry_pc and MemoryLayout'),19)
        self.assertFalse(any(m.name.endswith(' inputs') for m in messages))
        self.assertEqual(next(m.count for m in messages if m.name=='memory.bytecode outputs'), 1)
        for index,message in enumerate(messages):
            if message.kind!='Round':
                continue
            with self.subTest(round=message.name):
                self.assertNotEqual(messages[index-1].kind, 'RoundCount')
                self.assertEqual(messages[index+1].kind,'PowNonce')
                self.assertEqual(messages[index+2].kind,'FieldChallenge')

    def test_round_payload_has_no_count_word(self):
        from scripts.binary_jolt_transcript_counts import (
            Message, image_batch, inventory_counts, round_messages)
        for width,expected in ((3,48),(2,32),(0,0)):
            with self.subTest(stored_width=width):
                self.assertEqual(inventory_counts(round_messages('memory','round',width),False)[3],expected)
        self.assertEqual(inventory_counts([Message('open','final coefficients','Fields128',2)],False)[3],32)
        image=image_batch(2)
        self.assertEqual(sum(m.kind=='RoundCount' for m in image),0)
        self.assertEqual(image[-1].kind,'Fields128')

    def test_inventory_check(self):
        script = Path(__file__).resolve().parents[1] / "binary_jolt_transcript_counts.py"
        result = subprocess.run([sys.executable, "-B", str(script), "--check"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_phase_boundaries(self):
        from scripts.binary_jolt_transcript_counts import inventory, phase_entries, inventory_counts
        from scripts.binary_jolt_composition_bound import positional_phases, phase_bound, H
        self.assertFalse(any(m.kind == 'ProtocolTag' for m in inventory()))
        for kind, fields, calls, absorbed in (
            ('trace-columns', [1, 8], 2, 0),
            ('static-columns', [8, 6, 2], 2, 0),
            ('static-bridge', [3], 1, 8),
            ('joined-bridge', [5], 1, 8)):
            inv=phase_entries(kind,8 if kind=='static-columns' else 9)
            self.assertEqual([m.count for m in inv if m.kind=='FieldChallenge'],fields)
            actual, _, _, payload = inventory_counts(inv,False)
            self.assertEqual((actual, payload), (calls, absorbed))
        for ph in ([('S_0',0,H),('rho',0,H)],
                   [('pi_S',0,H),('rho_B',0,H)],
                   [('bridge',7,127*H),('lambda_S',0,H)]):
            self.assertEqual(positional_phases(ph),ph)
            self.assertEqual(phase_bound(positional_phases(ph)).eta,H)


    def test_regenerated_phase_levels(self):
        import json
        from fractions import Fraction
        root=Path(__file__).resolve().parents[1]
        from scripts.binary_jolt_fixture import load
        data=load('transcript_policy')
        committed=data['phase_rows']
        public=load('public_positional')
        configurations = ('rv64i', 'rv64im', 'rv64i_zicclsm', 'rv64im_zicclsm_zbc_xgf128_xkeccak')
        sets = range(1, 7)
        trace_exponents = range(1, 32)
        self.assertCountEqual(
            ((row['configuration'], row['set_id'], row['t']) for row in committed),
            product(configurations, sets, trace_exponents),
        )
        self.assertCountEqual(
            ((row['set_id'], row['t']) for row in public),
            product(sets, trace_exponents),
        )
        for row in committed+public:
            self.assertEqual(Fraction(*map(int,row['eta'])),Fraction(1,2**128))
            self.assertEqual(row['avg'],'127.133')

        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from scripts import binary_jolt_fixture as fixture
        self.assertEqual(fixture.canonical({'z':1,'a':'é'}), '{"a":"é","z":1}'.encode('utf-8'))
        with TemporaryDirectory(dir=root / '.binary-jolt-cache') as temporary:
            here=Path(temporary)
            path,cache=fixture.paths('public_positional',here)
            path.write_bytes((root/'binary_jolt_public_positional.json').read_bytes())
            for damaged in (None, '{', '{"unexpected": 1}'):
                if damaged is None:
                    if cache.exists(): cache.unlink()
                else:
                    cache.write_text(damaged)
                with patch.object(fixture.subprocess,'run',side_effect=lambda *args, **kwargs:
                                  fixture.publish('public_positional',public,here=here)) as regenerate:
                    self.assertEqual(fixture.load('public_positional',here),public)
                    regenerate.assert_called_once()
            stale=json.loads(path.read_text())
            stale['set1_maxima'][0]['K']+=1
            path.write_text(json.dumps(stale))
            with self.assertRaises(AssertionError):
                fixture.publish('public_positional',public,here=here)

    def test_conditional_inventory(self):
        from scripts.binary_jolt_transcript_counts import (
            conditional_check, consumer_inventory, inventory_counts)
        conditional_check()
        links = (('LinkCycle_1', 'inc_link'), ('LinkCycle_1', 'count'))
        fragment = consumer_inventory('rv64i_xgf128', {1: 1}, links)
        router = (('RouterCycleVariant', 'advice'), ('RouterCycleBranch', 'exit')) + links
        self.assertEqual([m.name for m in fragment if m.stage == 'router'], list(map(str, router)))
        self.assertEqual(inventory_counts(fragment, False), (4, {'router': 0, 'memory': 4}, 0, 144))
        from scripts.binary_jolt_configuration_counts import (Configuration,
            active_consumers,consumer_producers,bytecode_coefficients)
        m=Configuration(1)
        self.assertNotEqual(active_consumers(m,{3:0},(1,)),active_consumers(m,{3:0}))
        with self.assertRaises(ValueError):
            active_consumers(m,{3:4},(1,))
        for mask in range(32):
            c=Configuration(mask)
            straddle_occupancies=tuple(product((0,4),repeat=2)) if c.has('zicclsm') else ((0,0),)
            for capacity,(load,store) in product((0,1,4),straddle_occupancies):
                with self.subTest(configuration=c.name, capacity=capacity, load=load, store=store):
                    capacities={kind:{2:(capacity,0),3:0,9:load,10:store}.get(kind,capacity) for _,kind in c.families}
                    m_counts=(capacity,) if c.has('m') and capacity else ()
                    active=active_consumers(c,capacities,m_counts)
                    native=[]
                    if c.exit:
                        native.append((17,'Exit',('RouterCycleBranch','exit')))
                    if c.advice:
                        nonzero=capacity and c.advice
                        advice=('RouterCycleVariant','advice') if nonzero else ('zero','Advice')
                        native.append((17+c.exit,'Advice',advice))
                    self.assertEqual(tuple((tag,name) for tag,name,_ in native), c.tags)
                    projections = ('KindCode',) if load or store else ()
                    produced = (('RouterCycleVariant', 'advice'),) if c.advice and capacity else ()
                    if c.exit:
                        produced += (('RouterCycleBranch', 'exit'),)
                    produced += tuple(('Straddle',name) for name in projections)
                    if c.pair and capacity:
                        reflected = [
                            (19, 'Pair', ('RegistersReadReflected', 'pair')),
                            (20, 'Rs1Reflected', ('RegistersReadReflected', 'rs1_reflected')),
                            (21, 'Rs2Reflected', ('RegistersReadReflected', 'rs2_reflected')),
                            (22, 'RdReadReflected', ('RegistersReadReflected', 'rd_reflected')),
                            (23, 'RdWriteReflected', ('RegistersValReflected', 'rd_reflected')),
                        ]
                        native.extend(reflected)
                        produced += tuple(p for _,_,p in reflected)
                    self.assertEqual(active, tuple(native))
                    self.assertEqual(consumer_producers(c,capacities,m_counts), produced)
                    self.assertEqual(bytecode_coefficients(c,capacities,m_counts),
                                     tuple(f'native_{i}' for i in range(17))
                                     +tuple(name for _,name,_ in native)+projections)

    # keep: (c) either singleton Keccak partition produces Advice
    def test_keccak_partition_presence(self):
        from scripts.binary_jolt_transcript_counts import consumer_inventory
        def router(slots):
            messages = consumer_inventory("rv64i_xkeccak", {2: slots})
            return [m.name for m in messages if m.stage == "router"]

        self.assertNotEqual(router((0, 0)), router((0, 1)))
        self.assertEqual(router((1, 0)), router((0, 1)))
        self.assertEqual(router((1, 1)), router((0, 1)))
        for slots in ((0,), (0, 0, 1), (-1, 1), (1, 1 << 32)):
            with self.assertRaises(ValueError):
                router(slots)

    def test_review_resource_and_cost_arithmetic(self):
        import json
        from decimal import Decimal
        root=Path(__file__).resolve().parents[1]
        data=json.loads((root/'binary_jolt_transcript_review.json').read_text())
        r=data['resources'];c=data['comparisons']
        from scripts.binary_jolt_transcript_counts import RATE
        self.assertEqual(r['absorbed_byte_limit']//RATE+r['max_squeeze_blocks']*r['K']+r['setup_permutation_queries'],r['v'])
        self.assertEqual(r['main_digest_queries']+r['setup_digest_queries']+r['K']+1,r['digest_query_sum'])
        self.assertLessEqual(r['digest_query_sum'],r['v'])
        # Two trace rows (the trace and a join tail), one static row and three main calls.
        self.assertEqual(r['main_digest_queries'],
                         2*r['trace_merkle_queries']+r['static_merkle_queries']+3)
        from fractions import Fraction
        from scripts import f128_johnson_committed as rows
        from scripts.binary_jolt_fixture import load

        # The review records an earlier schedule. The policy pins the current opening costs.
        policy = load('transcript_policy')
        costs = {row['identity']: Fraction(*map(int, row['opening_bytes']))
                 for row in policy['costs']['traces'] if row['t'] == 22}
        for set_id in (1, 2):
            self.assertEqual(costs[set_id], rows.trace_row(22, set_id)['bytes'])
        self.assertEqual(float(costs[1]), policy['summary']['opening_expected_bytes'])

        exact = {name: Fraction(*map(int, c[name + '_exact']))
                 for name in ('default', 'set2', 'default_minus_set2')}
        self.assertEqual(exact['default'] - exact['set2'], exact['default_minus_set2'])
        for set_id, name in enumerate(('default', 'set2'), start=1):
            rounded = Fraction(Decimal(c['sets_at_22'][str(set_id)]))
            self.assertLessEqual(abs(exact[name] - rounded), Fraction(1, 200))
            self.assertLessEqual(abs(exact[name] - Fraction(Decimal(c[name]))), Fraction(1, 20000))

    def test_nonce_expectations(self):
        from scripts.binary_jolt_grinding_ledger import expected_nonce_bytes
        for bits, expected in ((7,1.366),(10,1.882),(12,1.988),(17,2.882)):
            self.assertAlmostEqual(float(expected_nonce_bytes(bits)), expected, places=3)
        self.assertEqual(expected_nonce_bytes(0), 0)

if __name__ == "__main__":
    unittest.main()
