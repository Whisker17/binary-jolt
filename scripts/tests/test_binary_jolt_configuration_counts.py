"""Lane, tag and row-bit rules of committed program section 8 (rules 5, 7 and 8)."""
import unittest

from scripts import binary_jolt_configuration_counts as configurations


class MemoryLanes(unittest.TestCase):
    def test_port_keys_carry_no_lane_row_columns(self):
        for c in configurations.CONFIGURATIONS:
            with self.subTest(configuration=c.name):
                lanes = dict(c.lanes)
                self.assertEqual([n for n in lanes if n.startswith('IS_LANE')], [])
                self.assertNotIn('TAG', lanes)
                self.assertEqual([claim for _, claim in c.tags if claim.startswith('IsLane')], [])
                keccak = [f for f in c.families if f[0] == 'Keccak']
                self.assertEqual(keccak, [('Keccak', 2)] if c.has('xkeccak') else [])

    def test_all_on_and_rv64i(self):
        top = configurations.configuration(configurations.ALL_ON)
        self.assertEqual((top.lanes_used, top.lanes_live, top.row_bits), (210, 210, 419))
        self.assertEqual(top.tag_range(), '17-18')
        self.assertEqual(top.tags[-2:], ((17, 'Exit'), (18, 'Advice')))
        self.assertEqual(top.lane_table()[-3:], [('PC_PLUS_IMM_HIGH', 205, 208), ('EXIT', 208, 209),
                                                ('PAIR', 209, 210)])
        alone = configurations.configuration('rv64i_xkeccak')
        self.assertEqual((alone.lanes_used, alone.lanes_live, alone.row_bits, alone.tag_range()),
                         (209, 209, 418, '17-18'))
        base = configurations.configuration('rv64i')
        self.assertEqual((base.lanes_used, base.row_bits, base.tags), (207, 417, ()))

    def test_full_bytecode_commitment_exponents(self):
        base = configurations.configuration('rv64i')
        self.assertEqual(base.committed_bytecode_exponents(11), (11,))
        self.assertEqual(base.static_rows_exponents(11, 2), (12,))
        zicclsm = configurations.configuration('rv64i_zicclsm')
        self.assertEqual(zicclsm.committed_bytecode_exponents(11), (11,))
        self.assertEqual(zicclsm.static_rows_exponent(4, 2), 5)
        self.assertEqual(zicclsm.static_rows_exponents(11, 2), (12,))
        self.assertEqual(zicclsm.static_rows_exponents(11, 22), (21,))
        top = configurations.configuration(configurations.ALL_ON)
        self.assertEqual(top.static_rows_exponent(4, 2), 5)
        self.assertEqual(top.static_rows_exponents(11, 2), (12,))

    def test_rendered_report(self):
        import contextlib
        import io
        for c in configurations.CONFIGURATIONS:
            with self.subTest(configuration=c.name):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    configurations.section2([c])
                    configurations.section4([c])
                report = output.getvalue()
                self.assertIn('0-43 RV64I', report)
                self.assertIn(f'Rs2Ra and RdWa {c.register_lanes};', report)
                self.assertNotIn('0-57 RV64I', report)
                self.assertNotIn('Rs2Ra and RdWa 63;', report)
                tables, weights = configurations.front_end_values(c)['setup6a']
                self.assertIn(f'memory.bytecode setup {tables + weights} M ({tables} + {weights})', report)
                if 'ADVICE' in c.variant_names:
                    self.assertEqual(c.selector('ADVICE'), 44)
                    self.assertIn(f"{c.selector('ADVICE')} ADVICE", report)
        self.assertEqual(configurations.front_end_values(configurations.configuration('rv64i_zicclsm'))['setup6a'], (118, 224))
        self.assertEqual(configurations.front_end_values(configurations.configuration(configurations.ALL_ON))['setup6a'], (118, 224))

    def test_from_columns_consumers(self):
        top = configurations.front_end_values(configurations.configuration(configurations.ALL_ON))
        self.assertEqual(top['from_columns']['committed'], (666, 667))
        self.assertEqual(top['coefficients'], 19)

    def test_required_counts_and_port_map(self):
        configurations.check_endpoints()
        for c in configurations.CONFIGURATIONS:
            self.assertEqual(c.selector_bits, 6)
            self.assertEqual(dict(c.lanes)['RS1'], 31)
            self.assertEqual(dict(c.lanes)['RS2'], 31)
            self.assertEqual(dict(c.lanes)['RD'], 31)
            self.assertEqual(c.register_names, tuple(range(1,32)))
            self.assertEqual(c.hidden, ())
            self.assertEqual(c.k_reg, 32)
        self.assertEqual(configurations.normalized_ports('SD',5,7,0),(0,5,7))
        self.assertEqual(configurations.normalized_ports('SLL',5,7,9),(7,5,9))
        self.assertEqual(configurations.normalized_ports('SLLI',5,0,9),(0,5,9))
        self.assertEqual(configurations.normalized_ports('JALR',5,0,9),(0,5,9))

    def test_register_equality_weights_include_x0(self):
        import sys
        sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[1]))
        import binary_jolt_misaligned_capture as field
        point=[3,5,7,11,13]
        c=configurations.configuration('rv64i_zicclsm')
        for register in range(32):
            lanes=[int(n==register) for n in c.register_names]
            valid=1
            reconstructed=field.mul(field.eq_index(point,0),valid^field.xor_sum(lanes))
            reconstructed ^= field.xor_sum(field.mul(field.eq_index(point,n),v) for n,v in zip(c.register_names,lanes))
            self.assertEqual(reconstructed,field.eq_index(point,register))
        self.assertTrue({32, 34, 36}.isdisjoint(c.register_names))

    def test_lui_lowering_and_trap_identity(self):
        self.assertIn('ECALL',configurations.RV64I_NAMES)
        self.assertIn('EBREAK',configurations.RV64I_NAMES)
        self.assertNotIn('LUI',configurations.RV64I_NAMES)
        mask=(1<<64)-1
        for upper in (0,1,0x7ffff,0x80000,0xfffff):
            word=upper<<12
            imm=word-(1<<32) if word>>31 else word
            # Independent ISA LUI oracle and merged ADD's exclusive right word.
            expected=word|((mask^((1<<32)-1)) if word>>31 else 0)
            actual=(0+(0^(imm&mask)))&mask
            self.assertEqual(actual,expected)

    def test_tensor_counts_reproduce_old_and_new_forms(self):
        for b,a,old,new in ((20,20,75371,74163),(4,5,71411,70203)):
            self.assertEqual(sum(configurations.router_entry_counts(b,a,False,False).values()),old)
            self.assertEqual(sum(configurations.router_entry_counts(b,a).values()),new)
        self.assertEqual(sum(x[3] for x in configurations.tensor_deltas()),-4791)


if __name__ == '__main__':
    unittest.main()
