#!/usr/bin/env python3
"""Lint the Rust citations of BinaryJoltQed: every `path.rs::item` should name a Rust file of
this repository and one item in it, and every `path.rs:lines` lines inside it.

This is a best-effort lint, not a parser of Lean, Markdown or Rust: it finds citations with
regular expressions over comment and paragraph blocks, so a citation it does not recognize is
not checked (see "Not recognized" below).

The script scans the Lean files and Markdown documents under BinaryJoltQed/, except the files
adapted from jolt-qed in BinaryJoltQed/BinaryJoltQed/Hart/, and the sources of
crates/binary-jolt-lean-gen. A citation is a Rust file name, optionally with a directory prefix,
followed by an item path `::name` or `::Type::name`, or by `:a`, `:a-b` or a comma-separated list
of those (a line-only citation, for text that no item fits). In a backticked `:a-b` the file is
the last one cited before it in the same block, and in the generator a `("path.rs", "a-b")`
pair is a citation too. A file name may contain dots, as `field.v2.rs`. A block is one Lean
comment or docstring, one Markdown paragraph or table row, or one blank-line-separated stretch of
Rust.

A short path resolves to the tracked Rust file that ends with it. When several files end with
it, the block must settle which: an earlier citation of one of them, an earlier file or
directory path whose directory holds the cited path, or the crate of an earlier full path, all
in the same block. Anchors never carry from one block to the next.
For an item followed by `at` and a backticked commit hash, the path is relative to that
commit's repository root. The checker parses the file from Git even if the path still exists.

An `upstream/` path names a Rust file from Jolt at the commit locked in the root Cargo.lock.
Historic paths under the removed Jolt source directories resolve to the same Git tree. The
checker reads upstream blobs from that commit.

An item is a function, struct, union, enum, enum variant (`Enum::Variant`), trait, type alias,
constant, static, module or `macro_rules!` macro, or a function, constant or type inside an `impl`
(named after the last segment of the self type) or a trait. Its name is qualified by its enclosing
inline modules. `::a::b` resolves to the item whose qualified name is exactly `a::b`, else to the
one item whose qualified name ends with `a::b`. The helper crate
BinaryJoltQed/scripts/citations/items, which parses each cited file with `syn` (built with
`cargo run --locked --offline`), lists the items and their line spans.

The script fails on a citation whose file does not exist, whose path its block does not settle,
whose item is missing or ambiguous (several items match and none is named exactly), whose lines
are malformed (such as `:225-`, `:225-typo`, `:225:9999`, `:225, -9999` or
`:typo`) or past the end of the file, and on a backticked `:a-b` with no file before it. With
--require-lines it also fails on a citation with neither an item nor lines, unless the citing
file and the resolved Rust file are listed in BinaryJoltQed/scripts/citations/whole_files.list.
The summary counts the citations by item, by lines only, and by whole file.

A `bjq-fixtures/` path names the fixture generator's checkout: when that checkout is found
(the BJQ_FIXTURES environment variable, else `../bjq-fixtures` beside the repository root), the
file must exist there and the lines must lie inside it; otherwise the citation is listed as
external and not checked. A path outside `crates/` that no tracked file matches, in a block that
names spongefish, is listed as external too. A bare `:a-b` after an external citation is
external as well. The script does not check that the cited lines contain what the sentence
states; that needs a reader.

Not recognized: citations inside a Lean comment that follows a character literal such as
`'"'`, citations assembled by a generator format string (such as `decode.rs{line}`), and line
references in prose (such as "line 555"). Two Markdown list items in one paragraph share one
block, so an anchor in one can settle a path in the next. Line counts follow Python's
`splitlines`, which also splits at U+2028 and similar separators.

Cost: one pass over each scanned file, one read of each cited Rust file to count its lines, one
parse of each Rust file cited by item, and per citation a lookup in a basename index plus a scan
of the anchors before it in its block.
The worst case is quadratic in the citations of one block (a block of n anchors followed by n
ambiguous citations makes about n^2 anchor comparisons), plus one pass over the repository's
directories per directory mention.

usage: python3 BinaryJoltQed/scripts/citations/check_citations.py [--list] [--require-lines] [--report-json PATH]
       python3 BinaryJoltQed/scripts/citations/check_citations.py --self-test
Run from the repository root. --list prints every citation with its resolved file and item.
--report-json writes structured failure records and counts to PATH alongside normal output.
--self-test runs the cases of BinaryJoltQed/scripts/citations/cases.list against a synthetic file
table, and the item helper on a synthetic Rust file (ITEM_SAMPLE).
Exit status: 0 when all citations pass, 1 when citations fail, 2 on operational or usage errors.
"""
import bisect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import traceback

EXIT_OK = 0
EXIT_FINDINGS = 1
EXIT_ERROR = 2


class CheckerError(RuntimeError):
    """Operational error in citation checking (distinct from citation findings)."""


LINE_BREAKS = re.compile(r'[\r\n\x0b\x0c\x1c-\x1e\x85\u2028\u2029]')


def escape_line_breaks(text):
    """Escape line breaks so stdout diagnostics and JSON messages stay on one line."""
    return LINE_BREAKS.sub(
        lambda m: m.group(0).encode('unicode_escape').decode('ascii'),
        text,
    )

SPEC = r'\d+(?:\s*[-–]\s*\d+)?(?:\s*,\s*\d+(?:\s*[-–]\s*\d+)?)*'
PATH = r'(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_][A-Za-z0-9_.-]*\.rs'
IDENT = r'[A-Za-z_][A-Za-z0-9_]*'
CITE = re.compile(rf'(?<![\w./-])({PATH})(?![A-Za-z0-9_])(?::({SPEC})|((?:::{IDENT})+))?')
# A generator site: a quoted Rust path and a quoted line list, checked against SPEC. A second
# string that starts with a letter, such as a function name, is not a line list.
PAIR = re.compile(rf'\(\s*"({PATH})",\s*"((?:\d[^"]*)?)"\s*\)')
# A backticked line list that refers to the file cited last, such as `:83-149`.
BARE_LINES = re.compile(r'`:(\d[^`]*)`')
# Text right after a line list that shows it mistyped: `:225-`, `:225-typo`, `:225:9999` or
# `:225, -9999`.
MALFORMED = re.compile(r'[-–]|:\w|\s*,\s*[-–]')
# Text right after a file name that shows a mistyped line list or item, such as `decode.rs:typo`
# or `decode.rs::`.
MALFORMED_NO_LINES = re.compile(r':\w|::')
# Text right after an item path that shows a mistyped one, such as `decode.rs::a:3` or
# `decode.rs::a::`.
MALFORMED_ITEM = re.compile(r':')
PIN_START = re.compile(r'`\s+at\s+`')
PIN_HASH = re.compile(r'([0-9a-f]{7,40})`')
FIXTURES = 'bjq-fixtures/'
UPSTREAM = 'upstream/'
# A backticked directory path, such as `crates/binary-jolt-verifier/src/` or `stages/reduce/cycles`.
DIRECTORY = re.compile(r'`((?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_-]*)`')
EXTERNAL_WORD = re.compile(r'\bspongefish\b', re.I)
PACKAGE = 'BinaryJoltQed'
ALLOWLIST = f'{PACKAGE}/scripts/citations/whole_files.list'
CASES = f'{PACKAGE}/scripts/citations/cases.list'
ITEMS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'items', 'Cargo.toml')


def git_files(*paths):
    out = subprocess.run(['git', 'ls-files', *paths], capture_output=True, text=True,
                         check=True).stdout
    return [f for f in out.split('\n') if f]


# Hart cites the tracer revision in third-party/sail-riscv-lean/sail-import/rv64d_jolt.json.
# Checking those citations against the upstream revision in Cargo.lock would use the wrong tree.
PORTED = f'{PACKAGE}/{PACKAGE}/Hart/'


def scanned_files():
    """The tracked files whose citations are checked: the Lean and Markdown files under the
    package and the generator crate's sources, except those in `Hart/`, and the generator crate's
    Rust files.
    Cost: one `git ls-files` run and one pass over its output."""
    return [f for f in git_files(PACKAGE, 'crates/binary-jolt-lean-gen/src')
            if not f.startswith(PORTED)
            and (f.endswith(('.lean', '.md')) or (f.endswith('.rs') and 'lean-gen' in f))]


def rust_items(paths, read=None):
    """The items of each Rust file in `paths`, as {path: [(qualified name, kind, first line,
    last line)]}, from the helper crate. `read` maps a path to the file to parse."""
    paths = sorted(set(paths))
    if not paths:
        return {}
    request = ''.join(f'{(read or {}).get(p, p)}\n' for p in paths)
    run = subprocess.run(['cargo', 'run', '--quiet', '--release', '--locked', '--offline',
                          '--manifest-path', ITEMS], input=request, capture_output=True,
                         text=True)
    if run.returncode != 0:
        raise CheckerError(f'the item helper failed:\n{run.stderr}')
    back = {(read or {}).get(p, p): p for p in paths}
    out = {p: [] for p in paths}
    for line in run.stdout.split('\n'):
        if not line:
            continue
        fields = line.split('\t')
        kind = fields[0]
        if kind == 'ITEM' and len(fields) == 6 and fields[1] in back:
            out[back[fields[1]]].append((fields[5], fields[2], int(fields[3]), int(fields[4])))
        elif kind == 'PARSE_ERROR' and len(fields) >= 3 and fields[1] in back:
            out[back[fields[1]]] = '\t'.join(fields[2:])
        else:
            raise CheckerError(f'unexpected item helper output: {line!r}')
    return out


def find_item(items, name):
    """The items of a file that `name` (such as `Type::method`) names: the one whose qualified
    name is exactly `name` if there is one, else every item whose qualified name ends with it."""
    exact = [item for item in items if item[0] == name]
    if exact:
        return exact
    return [item for item in items if item[0].endswith('::' + name)]


def line_count(text):
    """The number of lines of a file, whether or not its last line ends with a newline."""
    return len(text.splitlines())


def ranges(spec):
    out = []
    for part in spec.split(','):
        bounds = [int(x) for x in re.split(r'[-–]', part.strip())]
        out.append((bounds[0], bounds[-1]))
    return out


def lean_blocks(text):
    """The comments of a Lean file: each `/- -/` comment, nesting included, and each run of
    consecutive `--` lines, as (start, end) offsets."""
    blocks = []
    i, n = 0, len(text)
    in_string = False
    while i < n:
        if in_string:
            if text[i] == '\\':
                i += 2
                continue
            if text[i] == '"':
                in_string = False
            i += 1
        elif text.startswith('/-', i):
            start, depth = i, 0
            while i < n:
                if text.startswith('/-', i):
                    depth += 1
                    i += 2
                elif text.startswith('-/', i):
                    depth -= 1
                    i += 2
                    if depth == 0:
                        break
                else:
                    i += 1
            blocks.append((start, i))
        elif text.startswith('--', i):
            start = i
            while True:
                end = text.find('\n', i)
                end = n if end < 0 else end
                following = re.match(r'\n[ \t]*--', text[end:end + 64])
                if not following:
                    break
                i = end + following.end() - 2
            blocks.append((start, end))
            i = end
        elif text[i] == '"':
            in_string = True
            i += 1
        else:
            i += 1
    return blocks


CM_EOL = re.compile(r'\r\n|\r|\n')


def _commonmark_lines(text):
    """Yield `(start, end)` character spans for lines separated by CRLF, CR, or LF."""
    pos = 0
    for m in CM_EOL.finditer(text):
        yield pos, m.start()
        pos = m.end()
    yield pos, len(text)


def text_blocks(text, rows):
    """Blank-line-separated stretches; with `rows`, each Markdown table row is its own block.

    Treats CRLF, standalone CR, and LF as CommonMark line endings while preserving original
    character offsets so LF line numbers stay aligned with Git diffs.
    """
    blocks = []
    block_start = None
    block_end = None
    for start, end in _commonmark_lines(text):
        line = text[start:end]
        if not line.strip(' \t'):
            if block_start is not None:
                blocks.append((block_start, block_end))
                block_start = None
                block_end = None
            continue
        if rows and line.startswith('|'):
            if block_start is not None:
                blocks.append((block_start, block_end))
                block_start = None
                block_end = None
            blocks.append((start, end))
            continue
        if block_start is None:
            block_start = start
        block_end = end
    if block_start is not None:
        blocks.append((block_start, block_end))
    return blocks


class Checker:
    def __init__(self, rust, allowed=frozenset(), require_lines=False, fixtures=None, upstream=None):
        """`rust` maps each tracked Rust path to its line count, or to None to count on use.
        `fixtures` maps each Rust path of the fixture checkout, without its `bjq-fixtures/`
        prefix, to its line count or None, and is None when no checkout was found."""
        self.upstream = upstream or {}
        self.upstream_root = None
        self.upstream_commit = None
        self.rust = rust | self.upstream
        self.fixtures = fixtures
        self.fixtures_root = None
        self.by_name = {}
        for path in self.rust:
            self.by_name.setdefault(path.rsplit('/', 1)[-1], []).append(path)
        self.directories = {f.rsplit('/', 1)[0] + '/' for f in self.rust}
        self.upstream_directories = {f.rsplit('/', 1)[0] + '/' for f in self.upstream}
        self.allowed = allowed
        self.require_lines = require_lines
        self.failure_records = []
        self._occ_counts = {}
        self.external = []
        self.listed = []
        self.pending = []
        self.counts = {'item': 0, 'lines': 0, 'file': 0}
        # Each resolved line-only citation as (citing file, start offset, end offset, kind,
        # shown path, line list, resolved path), for citations/convert.py.
        self.records = []

    def length(self, path):
        if path.startswith(FIXTURES):
            table, key = self.fixtures, path[len(FIXTURES):]
            file = os.path.join(self.fixtures_root or '', key)
        else:
            table, key, file = self.rust, path, path
        if table[key] is None:
            if path in self.upstream:
                table[key] = line_count(self.git_blob(path).decode('utf-8'))
            else:
                with open(file, encoding='utf-8', errors='replace') as handle:
                    table[key] = line_count(handle.read())
        return table[key]

    def git_blob(self, path):
        if path in self.upstream:
            root, commit, relative = self.upstream_root, self.upstream_commit, path
        else:
            root = '.'
            commit, relative = path.split(':', 1)
        blob = subprocess.run(
            ['git', '--no-replace-objects', '-C', root, 'show', f'{commit}^{{commit}}:{relative}'],
            capture_output=True,
        )
        if blob.returncode:
            raise CheckerError(f'cannot read Rust file {path} at {commit}: '
                               f'{blob.stderr.decode(errors="replace").strip()}')
        return blob.stdout

    def load_items(self, paths):
        paths = sorted(set(paths))
        with tempfile.TemporaryDirectory() as directory:
            read = {}
            for index, path in enumerate(paths):
                if path in self.upstream or ':' in path:
                    source = Path(directory) / f'{index}.rs'
                    source.write_bytes(self.git_blob(path))
                    read[path] = str(source)
                elif path.startswith(FIXTURES):
                    read[path] = os.path.join(self.fixtures_root, path[len(FIXTURES):])
            return rust_items(paths, read)

    def is_external(self, path, block, pos):
        """Whether a path that matches no tracked file is outside this repository: a path of
        the fixture checkout when none was found, or a path outside `crates/` after the word
        spongefish in its block."""
        if path.startswith(FIXTURES):
            return self.fixtures is None
        if path.startswith(UPSTREAM):
            return False
        return not path.startswith('crates/') and bool(EXTERNAL_WORD.search(block, 0, pos))

    def candidates(self, path):
        if path.startswith(UPSTREAM):
            relative = path[len(UPSTREAM):]
            return [relative] if relative in self.upstream else []
        if path.startswith(FIXTURES):
            known = self.fixtures is not None and path[len(FIXTURES):] in self.fixtures
            return [path] if known else []
        if path in self.rust:
            return [path]
        return [f for f in self.by_name.get(path.rsplit('/', 1)[-1], [])
                if f.endswith('/' + path)]

    def settle(self, path, cands, anchors):
        """Pick the candidate that the anchors before the citation settle, nearest first."""
        for anchor in reversed(anchors):
            if anchor in cands:
                return anchor
        for anchor in reversed(anchors):
            if '/' not in anchor:
                continue
            if anchor.startswith(UPSTREAM):
                pool = [c for c in cands if c in self.upstream]
                trimmed = anchor[len(UPSTREAM):]
            else:
                pool = cands
                trimmed = anchor
            directory = trimmed if trimmed.endswith('/') else trimmed.rsplit('/', 1)[0] + '/'
            hits = [c for c in pool if c == directory + path or c.endswith('/' + directory + path)]
            if len(hits) == 1:
                return hits[0]
        for anchor in reversed(anchors):
            if anchor.startswith(UPSTREAM):
                pool = [c for c in cands if c in self.upstream]
                trimmed = anchor[len(UPSTREAM):]
            else:
                pool = cands
                trimmed = anchor
            if trimmed.startswith('crates/'):
                crate = '/'.join(trimmed.split('/')[:2]) + '/'
                narrowed = [c for c in pool if c.startswith(crate)]
                if len(narrowed) == 1:
                    return narrowed[0]
        return None

    @property
    def failures(self):
        return [record['message'] for record in self.failure_records]

    def record_failure(self, file_name, line_no, kind, shown, target, detail, reason):
        shown = escape_line_breaks(shown)
        detail = escape_line_breaks(detail)
        reason = escape_line_breaks(reason)
        occ_key = (file_name, line_no, kind, shown, target, detail)
        occ = self._occ_counts.get(occ_key, 0)
        self._occ_counts[occ_key] = occ + 1
        message = f'{file_name}:{line_no}  {shown}: {reason}'
        self.failure_records.append({
            'file': file_name,
            'line': line_no,
            'occ': occ,
            'kind': kind,
            'shown': shown,
            'target': target,
            'detail': detail,
            'message': message,
        })

    def check_lines(self, file_name, line_no, shown, full, spec):
        count = self.length(full)
        for a, b in ranges(spec):
            if a < 1 or b < a or b > count:
                self.record_failure(
                    file_name, line_no, 'lines_outside', shown, full, f'lines {a}-{b}',
                    f'lines {a}-{b} outside {full} ({count} lines)',
                )
                return

    def scan(self, name, text):
        if name.endswith('.lean'):
            blocks = lean_blocks(text)
        else:
            blocks = text_blocks(text, rows=name.endswith('.md'))
        starts = [0] + [m.end() for m in re.finditer('\n', text)]
        for a, b in blocks:
            self.scan_block(name, text, a, b, starts)

    def scan_block(self, name, text, a, b, starts):
        block = text[a:b]
        events = [(m.start(), 'dir', m) for m in DIRECTORY.finditer(block)]
        events += [(m.start(), 'cite', m) for m in CITE.finditer(block)]
        events += [(m.start(), 'bare', m) for m in BARE_LINES.finditer(block)]
        if name.endswith('.rs'):
            events += [(m.start(), 'pair', m) for m in PAIR.finditer(block)]
            # A pair's path is also matched as a plain citation; the pair replaces it.
            pairs = {m.start(1) for _, kind, m in events if kind == 'pair'}
            events = [e for e in events if not (e[1] == 'cite' and e[2].start() in pairs)]
        anchors, last, last_shown = [], None, None
        for pos, kind, m in sorted(events, key=lambda e: e[0]):
            line_no = bisect.bisect_right(starts, a + pos)
            site = f'{name}:{line_no}'
            if kind == 'dir':
                directory = m.group(1) if m.group(1).endswith('/') else m.group(1) + '/'
                if directory.startswith(UPSTREAM):
                    relative = directory[len(UPSTREAM):]
                    if any(d == relative or d.endswith('/' + relative)
                           for d in self.upstream_directories):
                        anchors.append(directory)
                elif any(d == directory or d.endswith('/' + directory)
                         for d in self.directories):
                    anchors.append(directory)
                continue
            if kind == 'bare':
                if not re.fullmatch(SPEC, m.group(1)):
                    self.record_failure(
                        name, line_no, 'malformed_line_list', m.group(0), '', '',
                        'malformed line list',
                    )
                elif last == 'external':
                    self.external.append(f'{site}  {escape_line_breaks(m.group(0))}')
                elif last is None:
                    self.record_failure(
                        name, line_no, 'no_file_before', m.group(0), '', '',
                        'no file cited before it',
                    )
                else:
                    self.listed.append(f'{site}  {escape_line_breaks(m.group(0))}  -> {last}')
                    self.records.append((name, a + m.start(), a + m.end(), 'bare', last_shown,
                                         m.group(1), last))
                    self.counts['lines'] += 1
                    self.check_lines(name, line_no, m.group(0), last, m.group(1))
                continue
            path, spec, shown = m.group(1), m.group(2), m.group(0)
            item = m.group(3) if kind == 'cite' else None
            if kind == 'pair' and spec and not re.fullmatch(SPEC, spec):
                self.record_failure(
                    name, line_no, 'malformed_line_list', shown, '', '',
                    'malformed line list',
                )
                continue
            malformed = MALFORMED if spec else MALFORMED_ITEM if item else MALFORMED_NO_LINES
            if kind == 'cite' and malformed.match(block, m.end()):
                shown = re.split(r'[\s`]', block[m.start():m.end() + 16])[0]
                what = 'item path' if item or block.startswith('::', m.end()) else 'line list'
                fail_kind = 'malformed_item_path' if what == 'item path' else 'malformed_line_list'
                self.record_failure(
                    name, line_no, fail_kind, shown, '', '',
                    f'malformed {what}',
                )
                continue
            pin = PIN_START.match(block, m.end()) if item and path not in self.upstream else None
            if pin:
                commit = PIN_HASH.match(block, pin.end())
                if not commit:
                    self.record_failure(name, line_no, 'malformed_pin', shown, path, '',
                                        'expected a backticked commit hash')
                    continue
                target = f'{commit[1]}:{path}'
                self.pending.append((name, line_no, shown, target, item[2:]))
                anchors.append(path)
                last = None
                continue
            cands = self.candidates(path)
            if not cands and self.is_external(path, block, pos):
                self.external.append(f'{site}  {escape_line_breaks(shown)}')
                last = 'external'
                continue
            if not cands:
                self.record_failure(
                    name, line_no, 'no_such_file', shown, '', '',
                    'no such Rust file',
                )
                continue
            full = cands[0] if len(cands) == 1 else self.settle(path, cands, anchors)
            if full is None:
                self.record_failure(
                    name, line_no, 'unsettled', shown, '', '',
                    f'its block does not settle which of {", ".join(cands)}',
                )
                continue
            anchors.append(full)
            last, last_shown = full, path
            if item:
                self.pending.append((name, line_no, shown, full, item[2:]))
                continue
            self.listed.append(f'{site}  {escape_line_breaks(shown)}  -> {full}')
            if spec:
                self.records.append((name, a + m.start(), a + m.end(), kind, path, spec, full))
            if spec:
                self.counts['lines'] += 1
                self.check_lines(name, line_no, shown, full, spec)
            else:
                self.counts['file'] += 1
                if self.require_lines and (name, full) not in self.allowed:
                    self.record_failure(
                        name, line_no, 'no_lines', shown, full, '',
                        f'no lines, and {name} {full} is not in {ALLOWLIST}',
                    )

    def resolve_items(self, items):
        """Check the item citations against `items`, {path: [(qualified name, kind, first
        line, last line)]} or {path: parse error}."""
        for file_name, line_no, shown, full, item in self.pending:
            site = f'{file_name}:{line_no}'
            table = items[full]
            if isinstance(table, str):
                self.record_failure(
                    file_name, line_no, 'parse_error', shown, full, '',
                    f'{full} does not parse: {table}',
                )
                continue
            found = find_item(table, item)
            if not found:
                self.record_failure(
                    file_name, line_no, 'no_item', shown, full, item,
                    f'no item {item} in {full}',
                )
            elif len(found) > 1:
                names = ', '.join(f'{n} ({k}, lines {a}-{b})' for n, k, a, b in found)
                self.record_failure(
                    file_name, line_no, 'ambiguous_item', shown, full, item,
                    f'item {item} is ambiguous in {full}: {names}',
                )
            else:
                qualified, kind, a, b = found[0]
                self.counts['item'] += 1
                self.listed.append(f'{site}  {escape_line_breaks(shown)}  -> {full}::{qualified} '
                                   f'({kind}, lines {a}-{b})')
        self.pending = []


def read_allowlist(text):
    allowed = set()
    for line in text.split('\n'):
        line = line.split('#', 1)[0].split()
        if len(line) == 2:
            allowed.add((line[0], line[1]))
    return frozenset(allowed)


# A Rust file for the self-test of the item helper, and the items it must list.
ITEM_SAMPLE = """//! Module documentation.
use std::fmt;

/// A function.
pub fn lower(x: u8) -> u8 {
    let s = "fn fake() {}";
    x
}

struct Codec;

impl Codec {
    const WIDTH: usize = 4;
    fn new() -> Self {
        Codec
    }
}

impl fmt::Debug for Codec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Codec")
    }
}

enum Kind {
    Load,
    /// A store.
    Store { width: u8 },
}

trait Visit {
    fn visit(&self);
}

macro_rules! twice {
    ($x:expr) => {
        $x + $x
    };
}

mod tests {
    fn helper() {}
}
"""
ITEM_EXPECTED = [('lower', 'fn', 4, 8), ('Codec', 'struct', 10, 10),
                 ('Codec::WIDTH', 'const', 13, 13), ('Codec::new', 'fn', 14, 16),
                 ('Codec::fmt', 'fn', 20, 22), ('Kind', 'enum', 25, 29),
                 ('Kind::Load', 'variant', 26, 26), ('Kind::Store', 'variant', 27, 28),
                 ('Visit', 'trait', 31, 33), ('Visit::visit', 'fn', 32, 32),
                 ('twice', 'macro', 35, 39), ('tests', 'mod', 41, 43),
                 ('tests::helper', 'fn', 42, 42)]


def self_test_items():
    """Run the item helper on valid, syntactically invalid, missing, and non-UTF-8 files."""
    bad = 0
    total = 0
    with tempfile.TemporaryDirectory() as directory:
        sample = os.path.join(directory, 'sample.rs')
        with open(sample, 'w', encoding='utf-8') as handle:
            handle.write(ITEM_SAMPLE)
        got = rust_items(['sample.rs'], {'sample.rs': sample})['sample.rs']
        ok = got == ITEM_EXPECTED
        print(f'{"ok  " if ok else "FAIL"} the item helper on a sample file'
              + ('' if ok else f': got {got}'))
        bad += not ok
        total += 1

        broken = os.path.join(directory, 'broken.rs')
        with open(broken, 'w', encoding='utf-8') as handle:
            handle.write('fn broken(\n')
        got_broken = rust_items(['broken.rs'], {'broken.rs': broken})['broken.rs']
        ok_broken = isinstance(got_broken, str) and bool(got_broken)
        print(f'{"ok  " if ok_broken else "FAIL"} the item helper on a syntax error'
              + ('' if ok_broken else f': got {got_broken!r}'))
        bad += not ok_broken
        total += 1

        missing = os.path.join(directory, 'missing.rs')
        try:
            rust_items(['missing.rs'], {'missing.rs': missing})
            ok_missing = False
        except CheckerError:
            ok_missing = True
        print(f'{"ok  " if ok_missing else "FAIL"} the item helper rejects a missing file')
        bad += not ok_missing
        total += 1

        bad_utf8 = os.path.join(directory, 'bad_utf8.rs')
        with open(bad_utf8, 'wb') as handle:
            handle.write(b'\xff\xfe\n')
        try:
            rust_items(['bad_utf8.rs'], {'bad_utf8.rs': bad_utf8})
            ok_utf8 = False
        except CheckerError:
            ok_utf8 = True
        print(f'{"ok  " if ok_utf8 else "FAIL"} the item helper rejects invalid UTF-8')
        bad += not ok_utf8
        total += 1
    # keep: (a) historical citations still check the item when the current file is absent
    commit = subprocess.check_output(['git', '--no-replace-objects', 'rev-parse', 'HEAD'],
                                     text=True).strip()
    path = f'{PACKAGE}/scripts/citations/items/src/main.rs'
    checker = Checker({})
    checker.scan('test.md', f'`{path}::main` at `{commit}`, `{path}::missing` at `{commit}` '
                            f'and `{path}::main` at `bad`.')
    checker.resolve_items(checker.load_items([p for _, _, _, p, _ in checker.pending]))
    ok = (checker.counts['item'] == 1
          and [r['kind'] for r in checker.failure_records] == ['malformed_pin', 'no_item'])
    upstream = 'crates/jolt-sumcheck/src/schedule.rs'
    named = Checker({}, upstream={upstream: None})
    named.scan('test.md', f'`{upstream}::MemberDegrees` at `a16z/jolt` `6be48a7`')
    ok = ok and not named.failures and [entry[3] for entry in named.pending] == [upstream]
    print(f'{"ok  " if ok else "FAIL"} pinned Rust items and invalid pins')
    bad += not ok
    total += 1
    return bad, total


def self_test():
    """Run each case of the fixture on its own and compare the failures with its expectation."""
    with open(CASES, encoding='utf-8') as handle:
        fixture = handle.read()
    rust, fixtures, upstream, allowed, items, bad = {}, {}, {}, set(), {}, 0
    head, *cases = re.split(r'^== ', fixture, flags=re.M)
    for line in head.split('\n'):
        words = line.split()
        if words[:1] == ['rust']:
            rust[words[1]] = int(words[2])
        elif words[:1] == ['fixture']:
            fixtures[words[1]] = int(words[2])
        elif words[:1] == ['upstream']:
            upstream[words[1]] = int(words[2])
        elif words[:1] == ['allow']:
            allowed.add((words[1], words[2]))
        elif words[:1] == ['item']:
            items.setdefault(words[1], []).append((words[2], words[3], int(words[4]),
                                                   int(words[5])))
    for case in cases:
        title, body = case.split('\n', 1)
        label, name, expect = [part.strip() for part in title.split('|')]
        checker = Checker(dict(rust), frozenset(allowed), require_lines=True,
                          fixtures=None if 'no fixture checkout' in label else dict(fixtures),
                          upstream=dict(upstream))
        checker.scan(name, body)
        checker.resolve_items({path: items.get(path, []) for _, _, _, path, _ in checker.pending})
        if expect.startswith('pass'):
            ok = not checker.failures and len(checker.listed) == int(expect.split()[1])
        elif expect == 'external':
            ok = not checker.failures and checker.external
        else:
            ok = any(expect in failure for failure in checker.failures)
        got = checker.failures or ('external' if checker.external else
                                   f'pass {len(checker.listed)}')
        print(f'{"ok  " if ok else "FAIL"} {label}: expected {expect}, got {got}')
        bad += not ok
    for text, lines in (('a\n' * 1089, 1089), ('a\n' * 1088 + 'a', 1089), ('', 0)):
        if line_count(text) != lines:
            print(f'FAIL line_count gives {line_count(text)} lines, not {lines}')
            bad += 1
    item_bad, item_total = self_test_items()
    bad += item_bad
    total = len(cases) + item_total
    print(f'self-test: {total - bad} of {total} cases as expected')
    return 1 if bad or not cases else 0


def scan_repository(require_lines):
    """A checker that has scanned every file of the repository and resolved its items."""
    with open(ALLOWLIST, encoding='utf-8') as handle:
        allowed = read_allowlist(handle.read())
    rust = {f: None for f in git_files() if f.endswith('.rs')}
    upstream_path = None
    upstream_commit = None
    upstream_rust = {}
    if os.path.isfile('scripts/locked_jolt.py'):
        python = [sys.executable] if sys.version_info >= (3, 11) else [
            'bash', str(Path(__file__).resolve().parents[1] / 'python311.sh')]
        upstream_root = subprocess.run(
            [*python, 'scripts/locked_jolt.py'], text=True, capture_output=True)
        if upstream_root.returncode != 0:
            raise CheckerError(
                f'cannot resolve citations to locked Jolt sources: {upstream_root.stderr.strip()}'
            )
        upstream_path = upstream_root.stdout.strip()
        upstream_git = ['git', '--no-replace-objects', '-C', upstream_path]
        upstream_commit = subprocess.check_output(upstream_git + ['rev-parse', 'HEAD'],
                                                  text=True).strip()
        upstream = subprocess.check_output(
            upstream_git + ['ls-tree', '-r', '--name-only', upstream_commit, '--', 'crates',
                            'common', 'tracer', 'jolt-platform', 'jolt-inlines', 'jolt-sdk'],
            text=True)
        upstream_rust = {file: None for file in upstream.splitlines() if file.endswith('.rs')}
    root = os.environ.get('BJQ_FIXTURES') or os.path.join('..', 'bjq-fixtures')
    fixtures = None
    if os.path.isdir(os.path.join(root, '.git')) or os.path.isfile(os.path.join(root, '.git')):
        out = subprocess.run(['git', '-C', root, 'ls-files'], capture_output=True, text=True,
                             check=True).stdout
        fixtures = {f: None for f in out.split('\n') if f.endswith('.rs')}
    checker = Checker(rust, allowed, require_lines=require_lines, fixtures=fixtures,
                      upstream=upstream_rust)
    checker.fixtures_root = root
    checker.upstream_root = upstream_path
    checker.upstream_commit = upstream_commit
    if fixtures is None:
        print(f'no fixture checkout at {root}: bjq-fixtures/ citations are not checked')
    for name in scanned_files():
        with open(name, encoding='utf-8', newline='\n') as handle:
            checker.scan(name, handle.read())
    checker.resolve_items(checker.load_items([p for _, _, _, p, _ in checker.pending]))
    return checker


def parse_args(argv):
    self_test_mode = False
    list_mode = False
    require_lines = False
    report_json = None
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == '--self-test':
            self_test_mode = True
        elif arg == '--list':
            list_mode = True
        elif arg == '--require-lines':
            require_lines = True
        elif arg == '--report-json':
            if i + 1 >= len(argv) or not argv[i + 1] or argv[i + 1].startswith('-'):
                raise CheckerError('--report-json requires a file path')
            report_json = argv[i + 1]
            i += 1
        else:
            raise CheckerError(f'unknown argument: {arg}')
        i += 1
    return self_test_mode, list_mode, require_lines, report_json


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    self_test_mode, list_mode, require_lines, report_json = parse_args(args)
    if self_test_mode:
        return self_test()
    checker = scan_repository(require_lines)
    if report_json is not None:
        payload = {
            'schema_version': 1,
            'resolved': len(checker.listed),
            'counts': dict(checker.counts),
            'external': len(checker.external),
            'failing': len(checker.failure_records),
            'failures': checker.failure_records,
        }
        with open(report_json, 'w', encoding='utf-8') as handle:
            json.dump(payload, handle)
    if list_mode:
        print('\n'.join(checker.listed))
    for entry in checker.external:
        print(f'external, not checked: {entry}')
    for record in checker.failure_records:
        print(f'FAIL {record["message"]}')
    counts = checker.counts
    print(f'citations: {len(checker.listed)} resolved ({counts["item"]} by item, '
          f'{counts["lines"]} line-only, {counts["file"]} whole-file), '
          f'{len(checker.external)} external, {len(checker.failure_records)} failing')
    return EXIT_FINDINGS if checker.failure_records else EXIT_OK


if __name__ == '__main__':
    try:
        sys.exit(main())
    except CheckerError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(EXIT_ERROR)
    except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.exit(EXIT_ERROR)
