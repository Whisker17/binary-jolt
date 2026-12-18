"""Regression checks for the reviewed runtime trap baseline."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('inventory_runtime', Path(__file__).with_name('inventory-runtime.py'))
inventory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory)

EXPECTED = {'version': 2, 'sites': [{'function': 'sample::abort', 'word': '0xc0001073', 'count': 1}]}
ASSEMBLY = '''0000000080000000 l     F .text 0000000000000008 sample::abort::h0123456789abcdef
80000000 <sample::abort::h0123456789abcdef>:
80000000: 00000013 nop
80000004: c0001073 unimp
'''


class RuntimeInventoryTests(unittest.TestCase):
    def test_pad_end_alias_keeps_the_function_starting_at_that_address(self):
        assembly = ASSEMBLY.replace(
            '<sample::abort::h0123456789abcdef>:', '<__node_pad_end>:'
        )
        self.assertEqual(inventory.trap_sites(assembly), inventory.trap_sites(ASSEMBLY))

    def test_path_hashes_and_symbol_addresses_do_not_change_identity(self):
        hashed = ASSEMBLY.replace('0123456789abcdef', 'fedcba9876543210')
        relocated = hashed.replace('8000000', '9000010')
        numbered = ASSEMBLY.replace('::h0123456789abcdef', ' (.573)')
        for assembly in [ASSEMBLY, hashed, relocated, numbered]:
            with self.subTest(assembly=assembly):
                sites = inventory.trap_sites(assembly)
                inventory.check_baseline(EXPECTED, sites)

    # keep: (b) LLVM's ` (.N)` local-symbol suffix renamed the recursion guest's clone owner
    def test_local_symbol_suffixes_do_not_change_identity(self):
        for suffix in [' (.567)', ' (.571)']:
            with self.subTest(suffix=suffix):
                renamed = ASSEMBLY.replace('h0123456789abcdef', 'h0123456789abcdef' + suffix)
                inventory.check_baseline(EXPECTED, inventory.trap_sites(renamed))

    def test_offsets_do_not_change_identity(self):
        moved = ASSEMBLY.replace('80000000: 00000013 nop', '80000000: c0001073 unimp')
        moved = moved.replace('80000004: c0001073 unimp', '80000004: 00000013 nop')
        sites = inventory.trap_sites(moved)
        self.assertEqual(sites[0]['offset'], 0)
        inventory.check_baseline(EXPECTED, sites)

    def test_baseline_sorts_and_counts_traps(self):
        sites = [
            {'function': 'sample::extra', 'word': '0xc0001073'},
            {'function': 'sample::abort::h0123456789abcdef', 'word': '0xc0001073'},
            {'function': 'sample::abort', 'word': '0x00100073'},
            {'function': 'sample::abort', 'word': '0xc0001073'},
        ]
        self.assertEqual(inventory.baseline(sites), {
            'version': 2,
            'sites': [
                {'function': 'sample::abort', 'word': '0x00100073', 'count': 1},
                {'function': 'sample::abort', 'word': '0xc0001073', 'count': 2},
                {'function': 'sample::extra', 'word': '0xc0001073', 'count': 1},
            ],
        })

    def test_added_removed_and_changed_traps_fail_with_function_and_word(self):
        cases = [
            ('count changed', ASSEMBLY.replace('00000013 nop', 'c0001073 unimp'),
             ['count changed for sample::abort: 0xc0001073 (reviewed 1, observed 2)']),
            ('added', '80000008 l     F .text 0000000000000004 sample::extra\n' +
             ASSEMBLY + '80000008 <sample::extra>:\n80000008: c0001073 unimp\n',
             ['added trap sample::extra: 0xc0001073 (count 1)']),
            ('removed', ASSEMBLY.replace('c0001073 unimp', '00000013 nop'),
             ['removed trap sample::abort: 0xc0001073 (count 1)']),
            ('instruction', ASSEMBLY.replace('c0001073 unimp', '00100073 ebreak'),
             ['added trap sample::abort: 0x00100073 (count 1)',
              'removed trap sample::abort: 0xc0001073 (count 1)']),
        ]
        for label, assembly, diagnostics in cases:
            with self.subTest(label=label):
                with self.assertRaises(ValueError) as caught:
                    inventory.check_baseline(EXPECTED, inventory.trap_sites(assembly))
                self.assertEqual(str(caught.exception).splitlines()[1:], diagnostics)

    def test_version_one_is_refused(self):
        legacy = {'sites': [{'function': 'sample::abort', 'offset': 4, 'word': '0xc0001073'}]}
        for baseline in [legacy, {'version': 1, **legacy}]:
            with self.subTest(baseline=baseline):
                with self.assertRaisesRegex(ValueError, 'reviewed baseline requires version 2'):
                    inventory.check_baseline(baseline, inventory.trap_sites(ASSEMBLY))

    def test_baseline_rejects_extra_site_keys_and_invalid_counts(self):
        entry = EXPECTED['sites'][0]
        cases = [
            ([dict(entry, offset=4)], 'requires function/word/count entries only'),
            ([dict(entry, count=True)], 'invalid trap count'),
            ([dict(entry, count=0)], 'invalid trap count'),
            ([entry, entry], 'duplicate trap key'),
        ]
        for entries, diagnostic in cases:
            with self.subTest(entries=entries):
                with self.assertRaisesRegex(ValueError, diagnostic):
                    inventory.check_baseline(dict(EXPECTED, sites=entries), inventory.trap_sites(ASSEMBLY))

    def test_owner_swap_between_coexisting_copies_is_ambiguous(self):
        owner = '<crossbeam_epoch::collector::Collector>::register'
        symbols = (f'80010000 l     F .text 00000224 {owner}::h0123456789abcdef\n'
                   f'80018000 l     F .text 00000224 {owner}::hfedcba9876543210\n')
        expected = {'version': 2, 'sites': [{'function': owner, 'word': '0xc0001073', 'count': 1}]}
        for first, second in [('c0001073 unimp', '00000013 nop'),
                              ('00000013 nop', 'c0001073 unimp')]:
            with self.subTest(first=first):
                assembly = (symbols + f'80010000 <{owner}::h0123456789abcdef>:\n'
                            f'80010220: {first}\n'
                            f'80018000 <{owner}::hfedcba9876543210>:\n'
                            f'80018220: {second}\n')
                with self.assertRaises(ValueError) as caught:
                    inventory.check_baseline(expected, inventory.trap_sites(assembly))
                self.assertIn('ambiguous trap owner ' + owner, str(caught.exception))
                self.assertIn('0x80010000, 0x80018000', str(caught.exception))

    # keep: (b) the two-chunk P guest carries two codegen copies of one quicksort and was refused
    def test_identical_copies_of_one_function_count_once(self):
        owner = 'core::slice::sort::unstable::quicksort::quicksort::<usize, <usize as core::cmp::PartialOrd>::lt>'
        symbols = (f'800eac80 l     F .text 00000b6c {owner}\n'
                   f'801bd0d0 l     F .text 00000b6c {owner}\n')
        assembly = (symbols + f'800eac80 <{owner}>:\n800eb7e8: c0001073 unimp\n'
                    f'801bd0d0 <{owner}>:\n801bdc38: c0001073 unimp\n')
        sites = inventory.trap_sites(assembly)
        self.assertEqual([site['address'] for site in sites], [0x800eb7e8, 0x801bdc38])
        self.assertEqual(inventory.baseline(sites), {
            'version': 2, 'sites': [{'function': owner, 'word': '0xc0001073', 'count': 1}]})
        # The real build's second copy has its traps at 0x718 and 0xb0c, not at 0xb68.
        moved = assembly.replace('801bdc38: c0001073 unimp',
                                 '801bd7e8: c0001073 unimp\n801bdbdc: c0001073 unimp')
        with self.assertRaisesRegex(ValueError, 'ambiguous trap owner core::slice'):
            inventory.baseline(inventory.trap_sites(moved))

    # keep: (e) a reviewed baseline refuses a trap that moves within the second copy
    def test_trap_moved_within_a_copy_is_ambiguous(self):
        owner = 'sample::abort'
        symbols = (f'80000000 l     F .text 00000010 {owner}::h0123456789abcdef\n'
                   f'80000010 l     F .text 00000010 {owner}::hfedcba9876543210\n')
        expected = {'version': 2, 'sites': [{'function': owner, 'word': '0xc0001073', 'count': 1}]}
        layout = (symbols + f'80000000 <{owner}::h0123456789abcdef>:\n80000004: c0001073 unimp\n'
                  f'80000010 <{owner}::hfedcba9876543210>:\n80000014: c0001073 unimp\n')
        inventory.check_baseline(expected, inventory.trap_sites(layout))
        moved = layout.replace('80000014: c0001073', '80000018: c0001073')
        for assembly in [moved, moved.replace('::hfedcba9876543210', ' (.575)')]:
            with self.assertRaisesRegex(ValueError, 'ambiguous trap owner sample::abort: '
                                        'function addresses 0x80000000, 0x80000010'):
                inventory.check_baseline(expected, inventory.trap_sites(assembly))

    # keep: (a) the Group build's manifest lists both differing codegen copies of one owner
    def test_group_manifest_accepts_differing_copy_layouts(self):
        owner = 'core::slice::sort::unstable::quicksort::quicksort::<usize, <usize as core::cmp::PartialOrd>::lt>'
        assembly = (f'800eac80 l     F .text 00000b6c {owner}\n'
                    f'801bd0d0 l     F .text 00000b10 {owner}\n'
                    f'800eac80 <{owner}>:\n800eb7e8: c0001073 unimp\n'
                    f'801bd0d0 <{owner}>:\n801bd7e8: c0001073 unimp\n801bdbdc: c0001073 unimp\n')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            elf = root / 'group.elf'
            elf.write_bytes(b'group guest')
            objdump = root / 'objdump'
            objdump.write_text('#!/bin/sh\ncat <<\'EOF\'\n' + assembly + 'EOF\n')
            objdump.chmod(0o755)
            tool = [sys.executable, str(Path(__file__).with_name('inventory-runtime.py')),
                    str(elf), '--objdump', str(objdump)]
            manifest = root / 'traps.json'
            result = subprocess.run(tool + ['--write-manifest', str(manifest)],
                                    capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual([(site['address'], site['offset'], site['word'])
                              for site in json.loads(manifest.read_text())['sites']],
                             [(0x800eb7e8, 0xb68, '0xc0001073'), (0x801bd7e8, 0x718, '0xc0001073'),
                              (0x801bdbdc, 0xb0c, '0xc0001073')])
            result = subprocess.run(tool + ['--write-baseline', str(root / 'baseline.json')],
                                    capture_output=True, text=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('ambiguous trap owner ' + owner, result.stderr)

    def test_trap_outside_its_elf_function_extent_is_rejected(self):
        cases = [ASSEMBLY.replace('0000000000000008', size)
                 for size in ['0000000000000000', '0000000000000004', '0000000000000007']]
        cases.append('80000000 l     F .text 00000004 sample::abort::hfedcba9876543210\n'
                     + ASSEMBLY)
        for assembly in cases:
            with self.subTest(assembly=assembly):
                with self.assertRaisesRegex(ValueError, 'lies outside its ELF function extent'):
                    inventory.trap_sites(assembly)

    def test_cli_checks_before_writing_the_execution_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            elf = root / 'runtime.elf'
            elf.write_bytes(b'fixed runtime artifact')
            objdump = root / 'objdump'
            objdump.write_text('#!/bin/sh\ncat <<\'EOF\'\n' + ASSEMBLY + 'EOF\n')
            objdump.chmod(0o755)
            baseline = root / 'reviewed.json'
            output = root / 'generated.json'
            tool = [sys.executable, str(Path(__file__).with_name('inventory-runtime.py')),
                    str(elf), '--objdump', str(objdump)]
            result = subprocess.run(tool + ['--write-baseline', str(baseline)],
                                    capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(baseline.read_text()), EXPECTED)
            command = tool + ['--check-baseline', str(baseline), '--write-manifest', str(output)]
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('reviewed trap sites', result.stdout)
            inventory_command = tool + ['--write-manifest', str(output)]
            result = subprocess.run(inventory_command, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('trap sites inventoried', result.stdout)
            self.assertNotIn('reviewed', result.stdout)
            manifest = json.loads(output.read_text())
            self.assertEqual(manifest['sites'][0]['address'], 0x80000004)
            self.assertEqual(manifest['sites'][0]['offset'], 4)
            self.assertEqual(len(manifest['elf_sha256']), 64)
            first_hash = manifest['elf_sha256']
            elf.write_bytes(b'another exact runtime artifact')
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotEqual(json.loads(output.read_text())['elf_sha256'], first_hash)
            output.unlink()
            baseline.write_text(json.dumps(manifest))
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())
            self.assertIn('reviewed baseline requires version and sites keys only', result.stderr)
            baseline.write_text('{"version": 2, "sites": []}')
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())
            self.assertIn('added trap sample::abort: 0xc0001073 (count 1)', result.stderr)


if __name__ == '__main__':
    unittest.main()
