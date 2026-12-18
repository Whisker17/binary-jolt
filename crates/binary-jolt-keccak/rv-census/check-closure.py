#!/usr/bin/env python3
"""Audit a target-resolved normal dependency tree and the linked guest symbols.

The caller builds the guest and obtains its tree with the same manifest, target,
features and toolchain, using `cargo tree --locked --edges normal --prefix none
--format '{p}|{f}'`. The audit checks the guest root and required symbols
and rejects forbidden dependencies, features, and symbols.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


GUEST_ROOT = 'keccak-rv-verifier-guest'
REQUIRED_SYMBOLS = {'__census_supplied_length_bytes', '_start', 'guest_main'}
FORBIDDEN_PACKAGES = re.compile(r'(?:^|[-_])(?:prover|cuda|tracer)(?:$|[-_])')
HOST_PACKAGES = {'jolt-host', 'jolt-profiling', 'tracing-subscriber', 'tracing-chrome'}
FORBIDDEN_FEATURES = {
    'test', 'test-utils', 'prover', 'prover-grinding', 'prover-entropy',
    'emulator', 'trace-timing', 'arch-check', 'cuda', 'cuda-runtime',
}
FORBIDDEN_FEATURE_WORD = re.compile(r'(?:^|[-_])(?:prover|cuda|test|testing|emulator)(?:$|[-_])')
FORBIDDEN_SYMBOLS = (
    r'(?:binary_jolt_prover|binary_jolt_cuda|tracer)::',
    r'::(?:prover|test_utils|test_bypass)::',
    r'::prove(?:_|::|[<(]|$)',
    r'binary_jolt_verifier::verifier(?:::entry::replays)?::replay(?:::|[<(]|$)',
    r'::(?:verify_regrinding|verify_with_bridge|verify_with_coverage|'
    r'verify_with_integer|verify_chunk_with_integer)(?:::|[<(]|$)',
    r'::(?:with_test|with_experimental|with_scoped_integer)(?:::|[<(]|$)',
    # The canonical integer codec uses ProverState as a type-only schedule
    # parameter. Reject operations on that state, including its constructors.
    r'^(?:<)?spongefish::(?:narg_prover::)?ProverState\b',
    r'\b(?:cuInit|cuLaunchKernel|cudaMalloc|cudaLaunchKernel|pthread_create|'
    r'fork|execve|posix_spawn|socket|connect|dlopen)\b',
    r'std::(?:sys::)?(?:fs|net|process)::',
    r'std::thread::(?:spawn(?:::|[<(]|$)|Builder>?::spawn)',
    r'std::sys::[^ ]*thread::[^ ]*::new(?:[<(]|$)',
)
THREAD_THUNK = re.compile(r'std::thread::lifecycle::spawn_unchecked(?:::|[<(]|$)')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dependency_inventory(tree):
    packages = {}
    root = None
    for line in tree.splitlines():
        match = re.fullmatch(r'([A-Za-z0-9_-]+) v([^\s|]+)(?: [^|]*)?\|([^|]*)', line)
        if match is None:
            raise ValueError(f'invalid dependency-tree row: {line!r}')
        name, version, features = match.groups()
        package = f'{name} v{version}'
        root = root or name
        features = features.removesuffix(' (*)')
        feature_set = set(features.split(',')) if features else set()
        if any(not feature or feature.strip() != feature for feature in feature_set):
            raise ValueError(f'invalid feature list for {package}')
        if FORBIDDEN_PACKAGES.search(name) or name in HOST_PACKAGES:
            raise ValueError(f'forbidden guest dependency {package}')
        forbidden = {feature for feature in feature_set
                     if feature in FORBIDDEN_FEATURES or FORBIDDEN_FEATURE_WORD.search(feature)}
        if forbidden:
            raise ValueError(f'forbidden guest features for {package}: {sorted(forbidden)}')
        packages.setdefault(package, set()).update(feature_set)
    if root is None:
        raise ValueError('empty dependency inventory')
    return root, {package: sorted(features) for package, features in sorted(packages.items())}


def check_root(root):
    if root != GUEST_ROOT:
        raise ValueError(f'guest root {root!r} differs from reviewed root {GUEST_ROOT!r}')


def symbol_inventory(output):
    symbols = []
    for line in output.splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r'\s*(?:([0-9a-fA-F]+)\s+)?([A-Za-z?])\s+(.+)', line)
        if match is None:
            raise ValueError(f'invalid LLVM symbol row: {line!r}')
        address, kind, name = match.groups()
        if kind.upper() == 'U' or address is None:
            raise ValueError(f'unresolved guest symbol {name}')
        if kind in {'?', 'i', 'I'}:
            raise ValueError(f'unsupported guest symbol kind {kind}: {name}')
        symbols.append({'address': int(address, 16), 'kind': kind, 'name': name})
    if not symbols:
        raise ValueError('linked guest has no symbols to audit')
    return symbols


def check_symbols(symbols):
    patterns = [re.compile(pattern) for pattern in FORBIDDEN_SYMBOLS]
    names = {symbol['name'] for symbol in symbols}
    missing = REQUIRED_SYMBOLS - names
    if missing:
        raise ValueError(f'linked guest is missing required symbols: {sorted(missing)}')
    for symbol in symbols:
        name = symbol['name']
        if any(pattern.search(name) for pattern in patterns):
            raise ValueError(f'forbidden guest symbol {name}')
        if THREAD_THUNK.search(name):
            raise ValueError(f'forbidden guest thread thunk {name}')


def read_guest_symbols(args):
    elf_bytes = args.elf.read_bytes()
    if elf_bytes[:4] != b'\x7fELF' or len(elf_bytes) < 20:
        raise ValueError('guest artifact is not an ELF')
    if (elf_bytes[4:6] != bytes([2, 1])
            or int.from_bytes(elf_bytes[16:18], 'little') != 2
            or int.from_bytes(elf_bytes[18:20], 'little') != 243):
        raise ValueError('guest artifact must be a little-endian ELF64 RISC-V executable')
    output = subprocess.check_output(
        [args.nm, '--format=bsd', '--demangle', str(args.elf)], text=True)
    if args.elf.read_bytes() != elf_bytes:
        raise ValueError('guest ELF changed during its symbol audit')
    return symbol_inventory(output), digest(elf_bytes)


def audit(args):
    tree = args.tree.read_bytes()
    root, packages = dependency_inventory(tree.decode())
    check_root(root)
    symbols, elf_digest = read_guest_symbols(args)
    check_symbols(symbols)
    return {'elf_sha256': elf_digest, 'tree_sha256': digest(tree),
            'packages': packages, 'symbols': symbols}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tree', required=True, type=Path)
    parser.add_argument('--elf', required=True, type=Path)
    parser.add_argument('--nm', required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    inventory = audit(args)
    if args.output is not None:
        args.output.write_text(json.dumps(inventory, indent=2) + '\n')
    print(f'guest closure passed for ELF SHA256 {inventory["elf_sha256"]}; '
          f'{len(inventory["packages"])} packages, {len(inventory["symbols"])} symbols')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
