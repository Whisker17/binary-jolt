"""Failure-signal checks for the maintained guest closure audit."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SPEC = importlib.util.spec_from_file_location('check_closure', Path(__file__).resolve().parents[1] / 'check-closure.py')
closure = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(closure)

TREE = ('keccak-rv-verifier-guest v0.2.0 (/source/guest)|\n'
        'binary-jolt-verifier v0.2.0 (/source/verifier)|keccak-precompile,xgf128\n'
        'spongefish v0.8.0|\n')
SYMBOLS = ('0000000080000000 T _start\n'
           '0000000080000004 T guest_main\n'
           '0000000080000008 t binary_jolt_verifier::verifier::verify::h0123456789abcdef\n'
           '000000008000000c D __census_supplied_length_bytes\n')
RAYON_THUNK = ('core::ptr::drop_glue::<std::thread::lifecycle::spawn_unchecked<'
               '<rayon_core::registry::DefaultSpawn as rayon_core::registry::ThreadSpawn>::spawn'
               '::{closure#0}, ()>::{closure#1}>')


def write_nm(nm, symbols):
    nm.write_text('#!/bin/sh\ncat <<\'EOF\'\n' + symbols + 'EOF\n')
    nm.chmod(0o755)


def guest_inputs(root):
    elf = bytearray(64)
    elf[:6] = b'\x7fELF\x02\x01'
    elf[16:18] = (2).to_bytes(2, 'little')
    elf[18:20] = (243).to_bytes(2, 'little')
    (root / 'guest.elf').write_bytes(elf)
    (root / 'tree').write_text(TREE)
    nm = root / 'llvm-nm'
    write_nm(nm, SYMBOLS)
    return argparse.Namespace(tree=root / 'tree', elf=root / 'guest.elf', nm=str(nm))


class ClosureAuditTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.args = guest_inputs(Path(directory))

    # keep: (e) forbidden guest packages fail the audit at any version
    def test_forbidden_package_is_rejected(self):
        for row in ['binary-jolt-prover v0.1.0|', 'binary-jolt-prover v99.0.0|',
                    'external-cuda-runtime v0.1.0|',
                    'tracer v0.1.0|', 'tracing-subscriber v0.3.0|',
                    'jolt-host v0.1.0|']:
            with self.subTest(row=row):
                self.args.tree.write_text(TREE + row + '\n')
                with self.assertRaisesRegex(ValueError, 'forbidden guest dependency'):
                    closure.audit(self.args)

    # keep: (e) forbidden features fail the audit for otherwise admitted packages
    def test_forbidden_feature_is_rejected(self):
        for row in ['binary-jolt-verifier v0.2.0|test-utils',
                    'binary-jolt-trace v0.1.0|emulator',
                    'binary-jolt-verifier v0.2.0|unchecked-test-prover',
                    'jolt-transcript v0.1.0|prover-entropy']:
            with self.subTest(row=row):
                self.args.tree.write_text(TREE + row + '\n')
                with self.assertRaisesRegex(ValueError, 'forbidden guest features'):
                    closure.audit(self.args)

    # keep: (e) an otherwise admitted package cannot replace the guest root
    def test_root_mismatch_is_rejected(self):
        self.args.tree.write_text('other-guest v0.2.0|\n' + TREE)
        with self.assertRaisesRegex(ValueError, 'differs from reviewed root'):
            closure.audit(self.args)

    def test_incomplete_and_undefined_symbol_inventories_fail(self):
        for symbols in ['', 'not an nm row\n', '                 U sys_host_call\n',
                        '0000000080000000 ? malformed\n']:
            with self.subTest(symbols=symbols):
                with self.assertRaises(ValueError):
                    closure.symbol_inventory(symbols)

    # keep: (e) forbidden operations fail the audit even in guest dependencies
    def test_forbidden_symbol_is_rejected(self):
        forbidden = [
            'binary_jolt_verifier::verifier::entry::replays::replay::<RecordedTranscript>',
            'binary_jolt_verifier::verifier::verify_regrinding',
            'binary_jolt_verifier::verifier::verify_with_bridge',
            'binary_jolt_verifier::verifier::verify_with_coverage',
            'binary_jolt_verifier::verifier::verify_with_integer',
            'binary_jolt_verifier::verifier::verify_chunk_with_integer',
            'binary_jolt_verifier::admission::with_scoped_integer',
            'binary_jolt_prover::prove', 'tracer::emulator::run',
            'binary_jolt_verifier::helper::prove_with_advice',
            'spongefish::ProverState::new', 'std::thread::Builder::spawn_unchecked',
            '<std::thread::Builder>::spawn_unchecked',
            'std::fs::read', 'std::sys::fs::read', 'pthread_create', 'cudaLaunchKernel',
        ]
        for name in forbidden:
            with self.subTest(name=name):
                write_nm(Path(self.args.nm), SYMBOLS + f'0000000080000010 T {name}\n')
                with self.assertRaisesRegex(ValueError, 'forbidden guest symbol'):
                    closure.audit(self.args)

    # keep: (e) the guest must provide its entry points and input-length marker
    def test_missing_required_symbol_is_rejected(self):
        for name in ['__census_supplied_length_bytes', '_start', 'guest_main']:
            with self.subTest(name=name):
                rows = [row for row in SYMBOLS.splitlines() if not row.endswith(f' {name}')]
                write_nm(Path(self.args.nm), '\n'.join(rows) + '\n')
                with self.assertRaisesRegex(ValueError, f'missing required symbols.*{name}'):
                    closure.audit(self.args)

    def test_type_only_codec_parameter_and_spawn_hook_storage_are_accepted(self):
        names = [
            '<binary_jolt_verifier::bitz::proof::wire::Reader>::rounds::'
            '<spongefish::narg_prover::ProverState<binary_jolt_verifier::Transcript>>',
            'std::thread::spawnhook::SPAWN_HOOKS::{closure#0}::__RUST_STD_INTERNAL_VAL (.0)',
        ]
        for name in names:
            with self.subTest(name=name):
                write_nm(Path(self.args.nm), SYMBOLS + f'0000000080000010 b {name}\n')
                closure.audit(self.args)

    # keep: (b) the audit accepts compiler-generated machine-outliner names
    def test_outlined_functions_are_accepted(self):
        write_nm(Path(self.args.nm), SYMBOLS + '0000000080000010 t OUTLINED_FUNCTION_12\n')
        closure.audit(self.args)

    # keep: (e) a nested thread-spawn thunk fails the audit
    def test_rayon_thread_thunk_is_rejected(self):
        write_nm(Path(self.args.nm), SYMBOLS + f'0000000080000010 t {RAYON_THUNK}\n')
        with self.assertRaisesRegex(ValueError, 'forbidden guest thread thunk'):
            closure.audit(self.args)

    # keep: (e) an x86-64 executable cannot pass as a RISC-V guest
    def test_non_riscv_elf_is_rejected(self):
        elf = bytearray(self.args.elf.read_bytes())
        elf[18:20] = (62).to_bytes(2, 'little')
        self.args.elf.write_bytes(elf)
        with self.assertRaisesRegex(ValueError, 'RISC-V'):
            closure.audit(self.args)

    # keep: (a) the CLI accepts a clean guest and records the audited ELF digest
    def test_clean_guest_is_accepted(self):
        args = self.args
        output = args.elf.with_name('closure.json')
        write_nm(Path(args.nm), SYMBOLS + '0000000080000010 t local_helper\n')
        subprocess.run([sys.executable, '-B', SPEC.origin, '--tree', str(args.tree),
                        '--elf', str(args.elf), '--nm', args.nm,
                        '--output', str(output)], check=True, capture_output=True, text=True)
        inventory = json.loads(output.read_text())
        self.assertEqual(inventory['elf_sha256'], hashlib.sha256(args.elf.read_bytes()).hexdigest())


if __name__ == '__main__':
    unittest.main()
