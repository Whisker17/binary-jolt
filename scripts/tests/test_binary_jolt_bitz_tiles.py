"""BitZ layout checks that the Rust planner tests do not cover.

The Rust layout and size tests cover the rest of this reference. The rectangle column bound stays
here until Rust checks it directly. The census audit validates the recorded planning receipts.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import binary_jolt_bitz_tables as tiles


class BitzLayoutTests(unittest.TestCase):
    def test_rectangle_rejects_a_source_past_its_width_or_capacity(self):
        layout = tiles.p1_layout({'MUL': 11, 'MULHU': 11, 'DIVU': 1}, log_n_max=14)
        [mulhu] = [rect for rect in layout.rectangles if rect.cls == 'MULHU']
        self.assertEqual(mulhu.address(10, 255), 6911)
        for row, bit in ((10, 256), (16, 0)):
            with self.assertRaises(ValueError):
                mulhu.address(row, bit)

    # keep: (d) equal-size rectangles follow the Rust MOpcode::ALL order, DIV before MULW
    def test_equal_rectangles_follow_the_opcode_order(self):
        layout = tiles.p1_layout({'MULW': 4, 'DIV': 1})
        self.assertEqual([(rect.cls, rect.offset, rect.size) for rect in layout.rectangles],
                         [('DIV', 0, 512), ('MULW', 512, 512)])


class BitzCensusTests(unittest.TestCase):
    # keep: (b) Reject a changed or missing price field in an admitted T26 receipt.
    def test_census_checks_every_price_field_in_admitted_receipts(self):
        admitted = {'MUL': 5_843_789, 'MULHU': 5_437_125}
        selected = tiles.price_layout(admitted)
        plan = dict(log_N=selected['N'].bit_length() - 1, work=selected['work'], auxiliary={'Ok': {
            'parameter_set': tiles.check_price(selected), 'symbol_bytes': selected['symbols'],
        }})
        receipts = []
        for index in range(22):
            overflow = tiles.CENSUS_OVERFLOWS.get(index)
            receipts.append(dict(
                kind='family_chunk', index=index, log_T=26, class_counts=overflow or admitted,
                status='admitted' if overflow is None else 'rejected',
                plan=json.loads(json.dumps(plan)) if overflow is None else
                {'error': 'LayoutTooLarge { needed: 33, limit: 32 }'},
            ))

        with TemporaryDirectory() as directory:
            census = Path(directory) / 'census.jsonl'
            census.write_text(''.join(f'{json.dumps(receipt)}\n' for receipt in receipts))
            self.assertIn('Ordinary P1 admitted 19/22.', tiles.census_table(census))

            plan = receipts[1]['plan']
            auxiliary = plan['auxiliary']['Ok']
            for values, field in ((plan, 'log_N'), (plan, 'work'), (auxiliary, 'parameter_set'),
                                  (auxiliary, 'symbol_bytes')):
                original = values[field]
                for replacement in (original + 1, None):
                    with self.subTest(field=field, replacement=replacement):
                        if replacement is None:
                            del values[field]
                        else:
                            values[field] = replacement
                        census.write_text(''.join(f'{json.dumps(receipt)}\n' for receipt in receipts))
                        with self.assertRaisesRegex(ValueError, f'cut 1: receipt {field} is '):
                            tiles.census_table(census)
                values[field] = original


if __name__ == '__main__':
    unittest.main()
