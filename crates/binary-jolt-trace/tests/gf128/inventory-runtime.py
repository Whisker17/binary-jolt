#!/usr/bin/env python3
"""Check reviewed compiler trap sites and bind the exact ELF used for execution."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess


def normalized_owner(function):
    # LLVM can renumber local symbols between links. Group copies before checking their layouts.
    function = re.sub(r' \(\.[0-9]+\)$', '', function)
    return re.sub(r'::h[0-9a-f]{16}$', '', function)


def trap_sites(assembly):
    owners = {}
    functions_at = {}
    for line in assembly.splitlines():
        symbol = re.fullmatch(r'([0-9a-f]+)\s+[lgw!u ]*F\s+(\S+)\s+([0-9a-f]+)\s+(.+)', line)
        if symbol and symbol[2] != '*UND*':
            name = re.sub(r'^\.(hidden|protected|internal)\s+', '', symbol[4])
            start = int(symbol[1], 16)
            end = start + int(symbol[3], 16)
            owners.setdefault(normalized_owner(name), {}).setdefault(start, set()).add(end)
            if end > start:
                functions_at.setdefault(start, set()).add(name)

    sites = []
    widths = []
    function = None
    start = 0
    for line in assembly.splitlines():
        symbol = re.fullmatch(r'([0-9a-f]+) <(.+)>:', line)
        if symbol and not symbol[2].startswith('.'):
            function = symbol[2]
            start = int(symbol[1], 16)
            if function == '__node_pad_end' and len(functions_at.get(start, ())) == 1:
                function, = functions_at[start]
        instruction = re.match(r'\s*([0-9a-f]+):\s+([0-9a-f]{4,8})\s+([\w.]+)', line)
        if instruction and (instruction[3] in {'unimp', 'ebreak', 'c.ebreak'}
                            or instruction[2] == 'c0001073'):
            address = int(instruction[1], 16)
            if function is None:
                raise ValueError(f'trap at {address:#x} has no containing symbol')
            sites.append({'address': address, 'offset': address - start,
                          'word': f'0x{int(instruction[2], 16):08x}', 'function': function})
            widths.append(len(instruction[2]) // 2)
    by_owner = {}
    for site, width in zip(sites, widths):
        by_owner.setdefault(normalized_owner(site['function']), []).append((site, width))
    for owner, owned in by_owner.items():
        place_owner_sites(owner, owners.get(owner, {}), owned)
    return sites


def place_owner_sites(owner, functions, owned):
    """Places each trap of `owner` inside one ELF copy of it. Codegen may emit one function
    twice. The execution manifest lists every copy's sites, since its decoder binds each trap
    address. A baseline names a trap only by owner and word, so it collapses copies only when
    their (offset, word) lists are identical: `copy_of` marks the later copies' sites, and
    `ambiguous_copies` makes `site_counts` refuse an owner whose copies differ."""
    if not functions:
        raise ValueError(f'trap owner {owner} has no defined ELF function symbol')
    copies = {copy: [] for copy in sorted(functions)}
    for site, width in owned:
        copy = site['address'] - site['offset']
        ends = functions.get(copy, set()) - {copy}
        if copy not in copies or not ends or not all(
                site['address'] + width <= end for end in ends):
            raise ValueError(f'trap site {owner}+{site["offset"]:#x} lies outside its ELF function extent')
        copies[copy].append(site)
    listed = [[(site['offset'], site['word']) for site in sites] for sites in copies.values()]
    identical = all(other == listed[0] for other in listed[1:])
    first = next(iter(copies))
    for copy, sites in copies.items():
        for site in sites:
            if not identical:
                site['ambiguous_copies'] = list(copies)
            elif copy != first:
                site['copy_of'] = first


BASELINE_VERSION = 2


def site_counts(sites):
    for site in sites:
        if 'ambiguous_copies' in site:
            addresses = ', '.join(f'{copy:#x}' for copy in site['ambiguous_copies'])
            raise ValueError(f'ambiguous trap owner {normalized_owner(site["function"])}: '
                             f'function addresses {addresses}')
    return Counter((normalized_owner(site['function']), site['word'])
                   for site in sites if 'copy_of' not in site)


def baseline(sites):
    return {
        'version': BASELINE_VERSION,
        'sites': [{'function': function, 'word': word, 'count': count}
                  for (function, word), count in sorted(site_counts(sites).items())],
    }


def check_baseline(expected, actual):
    if not isinstance(expected, dict) or expected.keys() - {'version', 'sites'}:
        raise ValueError('reviewed baseline requires version and sites keys only')
    version = expected.get('version')
    if type(version) is not int or version != BASELINE_VERSION:
        raise ValueError(f'reviewed baseline requires version {BASELINE_VERSION}, found {version!r}')
    if not isinstance(expected.get('sites'), list):
        raise ValueError('reviewed baseline requires a sites list')

    reviewed = {}
    for site in expected['sites']:
        if not isinstance(site, dict) or site.keys() != {'function', 'word', 'count'}:
            raise ValueError('reviewed baseline requires function/word/count entries only')
        function, word, count = site['function'], site['word'], site['count']
        if not isinstance(function, str) or not function or function != normalized_owner(function):
            raise ValueError('reviewed baseline requires a normalized function name')
        if not isinstance(word, str) or not re.fullmatch(r'0x[0-9a-f]{8}', word):
            raise ValueError(f'invalid trap word for {function}: {word!r}')
        if type(count) is not int or count < 1:
            raise ValueError(f'invalid trap count for {function}: {word} (count {count!r})')
        key = (function, word)
        if key in reviewed:
            raise ValueError(f'duplicate trap key {function}: {word}')
        reviewed[key] = count

    observed = site_counts(actual)
    differences = []
    for function, word in sorted(reviewed.keys() | observed.keys()):
        before = reviewed.get((function, word), 0)
        after = observed.get((function, word), 0)
        if before == 0:
            differences.append(f'added trap {function}: {word} (count {after})')
        elif after == 0:
            differences.append(f'removed trap {function}: {word} (count {before})')
        elif before != after:
            differences.append(f'count changed for {function}: {word} (reviewed {before}, observed {after})')
    if differences:
        raise ValueError('runtime trap sites differ from the reviewed baseline:\n' + '\n'.join(differences))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('elf', type=Path)
    parser.add_argument('--objdump', required=True)
    parser.add_argument('--write-manifest', type=Path)
    baseline_action = parser.add_mutually_exclusive_group()
    baseline_action.add_argument('--check-baseline', type=Path, help='reviewed version 2 trap inventory')
    baseline_action.add_argument('--write-baseline', type=Path, help='candidate version 2 trap inventory')
    args = parser.parse_args()
    if args.write_manifest is None and args.check_baseline is None and args.write_baseline is None:
        parser.error('supply --check-baseline, --write-baseline, or --write-manifest')
    assembly = subprocess.check_output([args.objdump, '-d', '--syms', '--demangle', str(args.elf)], text=True)
    sites = trap_sites(assembly)
    for site in sites:
        print(json.dumps(site))
    if args.check_baseline is not None:
        check_baseline(json.loads(args.check_baseline.read_text()), sites)
    if not sites:
        raise ValueError('no compiler traps; use strict admission instead')
    if args.write_baseline is not None:
        args.write_baseline.write_text(json.dumps(baseline(sites), indent=2) + '\n')
    manifest = {'elf_sha256': hashlib.sha256(args.elf.read_bytes()).hexdigest(), 'sites': sites}
    if args.write_manifest is not None:
        args.write_manifest.write_text(json.dumps(manifest, indent=2) + '\n')
    label = 'reviewed trap sites' if args.check_baseline is not None else 'trap sites inventoried'
    print(f"ELF SHA256 {manifest['elf_sha256']}; {len(sites)} {label}")


if __name__ == '__main__':
    try:
        main()
    except ValueError as error:
        raise SystemExit(str(error)) from error
