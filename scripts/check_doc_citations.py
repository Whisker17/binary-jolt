#!/usr/bin/env python3
"""Lint Rust citations and absolute home paths in active Binary Jolt documentation.

Active scope:
  - `docs/book/**/*.md`
  - `specs/binary-jolt-*.md` and `specs/INDEX.md` (when present)
  - Anything under `specs/archive/` is always skipped (after path normalization) so
    archived specs compose cleanly.

The checker reads only the working tree, never git history, so it runs the same in an
exported tree.

Rules enforced across all active docs:
  line-citation   Forbid `.rs:<line>` line-number citations and bare backticked `:<line>`
                  references following a `.rs` path in the same paragraph or table row.
  home-path       Forbid absolute developer home paths (`/Users/...`, `/home/...`) unless
                  explicitly annotated with `<!-- citation-lint: allow-example-path -->` on
                  the line or immediately before a fenced code block.
  symbol-citation Verify every explicit `path.rs::Symbol` citation (and flag incomplete
                  `path.rs::` citations) resolves to a tracked `.rs` file in this repository
                  and names an item defined in that file. A citation pinned to a commit
                  (a trailing `at` and backticked hash) is a violation in `docs/book/` and
                  is listed as not checked elsewhere.

Fenced code block policy:
  - `line-citation`, `home-path`, and explicit `symbol-citation` (`path.rs::Symbol` and
    incomplete `path.rs::`) ARE checked inside fenced code blocks by default.
  - Place `<!-- citation-lint: ignore-fenced -->` or `<!-- citation-lint: allow-example -->`
    immediately before the opening fence (or on the line) to exempt example code inside a
    fence from `line-citation` and `symbol-citation`.
  - `<!-- citation-lint: allow-example-path -->` exempts `home-path` only; it never
    suppresses `line-citation` or `symbol-citation`.
  - Bare `:N` references and `docs/book/` prose heuristics (`book-path`, `book-symbol`) run
    outside fenced code blocks only.

External citations:
  - Paths under local repository directories (such as `crates/`, `common/`, `tracer/`, or
    shorthand prefixes) are always checked as local files.
  - Citations to external dependencies are exempted only when the citation carries an
    explicit external prefix (`spongefish/...`, `whir-p3/...`, `leanVM/...`, `akita/...`)
    or the line/fence carries `<!-- citation-lint: allow-external -->`.
  - Citations to the locked upstream `a16z/jolt` provider (`Cargo.lock`, resolved via
    `scripts/locked_jolt.py`) use commit-pinned GitHub blob links
    (`https://github.com/a16z/jolt/blob/<rev>/<path>.rs#L...`). In `docs/book/`, pinned
    links must match the locked revision and label path; when the locked Cargo checkout is
    present locally, linked files, line ranges, and paired `docs/book/` symbols are also
    verified against that checkout.

Additional rules enforced in `docs/book/` (the shipped-code contract):
  book-path       Every backticked `.rs` path resolves to a tracked `.rs` file.
  book-symbol     Every explicit backticked keyword symbol (`fn foo`, `struct Bar`,
                  `enum Baz`, `trait Qux`, `const X`, `type Y`, `static Z`) matches an item
                  of that exact declaration kind in the paired `.rs` file (when paired with
                  one) or elsewhere in the repository's Rust tree (when standalone).

Supported Markdown subset (single unified container-aware block parser):
  - Fenced code blocks (backtick or tilde fences, with directive comments on the line
    immediately before the opening fence or on the line itself), parsed inside active
    containers after HTML-block precedence so fences inside HTML blocks are literal HTML.
  - ATX headings (`#`–`######`), Setext headings (`=` / `-` underlines, taking precedence
    over GFM tables as in `cmark-gfm`), thematic breaks (`---`, `***`, `___`), and
    blockquotes (preserving open paragraph state across valid lazy continuations).
  - CommonMark HTML blocks (types 1–7, including `<pre>`/`<script>`/`<style>`/`<textarea>`,
    `<!-- ... -->` comments, and standard block tags), dispatched at any container level
    including list-item first lines; types 1–6 interrupt paragraphs, while type 7 starts
    outside paragraphs and terminates tables without interrupting paragraphs.
  - GFM pipe tables, including single-column tables with aligned pipe-less delimiter rows
    (`:---`, `---:`, `:---:`), matched by header/delimiter cell count within the same
    container stack with at most 3 columns of leading indentation on both the header and
    delimiter rows relative to the matched parent container and `cmark-gfm`'s escaped-pipe
    rule, bound to their parent container on every body row, and terminated by blank lines,
    container exits, HTML blocks (types 1–7), headings, blockquotes, lists, fences, and
    thematic breaks.
  - Ordered (ASCII digits `[0-9]{1,9}`) and unordered list containers across internal blank
    lines (clearing paragraph citation context at each blank line while keeping container
    state), list-item first-line nested containers and leaf blocks, sibling/delimiter
    changes (`.` vs `)`) at closed item boundaries, and CommonMark paragraph-interruption
    rules (non-1 ordered markers cannot interrupt an active paragraph).
  - CommonMark link reference definitions (`[label]: dest` with optional wrapped
    destinations on the following line and optional titles) parsed only from the start of
    paragraph blocks, never from inside HTML blocks or continuing/lazy-continued paragraphs,
    with backslash escapes and HTML character references decoded in destinations before
    local-path resolution, sharing destination and title parsing with inline links.
  - Intentionally out of scope: indented code blocks as separate fenced regions, and nested
    inline HTML parsing.

Pure Python (uses `scripts/rust_tokens.py`, never invokes Cargo).
Exit status: 0 when clean, 1 when violations are found, 2 on usage errors.
"""

from __future__ import annotations

import argparse
import bisect
from collections.abc import Sequence
from dataclasses import dataclass
import html
from pathlib import Path, PurePosixPath
import posixpath
import re
import subprocess
import sys
import unicodedata
from urllib.parse import unquote, urlsplit

if __package__:
    from . import locked_jolt
    from .rust_tokens import Token, is_rust_ident_continue, is_rust_ident_start, rust_tokens
else:
    import locked_jolt
    from rust_tokens import Token, is_rust_ident_continue, is_rust_ident_start, rust_tokens

SPEC = r"\d+(?:\s*[-–]\s*\d+)?(?:\s*,\s*\d+(?:\s*[-–]\s*\d+)?)*"
PATH = r"(?:\.\./)?(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_][A-Za-z0-9_.-]*\.rs"
IDENT = r"[A-Za-z_][A-Za-z0-9_]*"

LINE_CITE = re.compile(rf"(?<![\w./-])({PATH}):({SPEC})")
ITEM_CITE = re.compile(rf"(?<![\w./-])({PATH})((?:::{IDENT})+)")
ITEM_COMMIT = re.compile(r"`\s+at\s+`([0-9a-f]{7,40})`")
INCOMPLETE_ITEM_CITE = re.compile(rf"(?<![\w./-])({PATH})::(?![A-Za-z_])")
BACKTICK_RS = re.compile(rf"`({PATH})`")
BARE_LINES = re.compile(rf"`:({SPEC})`")
ANY_RS = re.compile(rf"(?<![\w./-])({PATH})(?![A-Za-z0-9_])")
DIRECTORY = re.compile(r"`((?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_-]*)`")
HOME_PATH = re.compile(r"(?<![A-Za-z0-9_./-])/(?:Users|home)/[^\s`\"'<>)]*")
BOOK_KW_SYMBOL = re.compile(
    r"`(fn|struct|enum|trait|const|type|static)\s+([A-Za-z_][A-Za-z0-9_]*)`"
)
EXTERNAL_CRATE_PREFIX = re.compile(r"^(?:spongefish|whir-p3|leanVM|akita)/", re.I)
PROVIDER_BLOB_PREFIX = "https://github.com/a16z/jolt/blob/"
PROVIDER_SHA = re.compile(r"^[0-9a-f]{40}$")
PROVIDER_LINE_FRAGMENT = re.compile(r"^L([0-9]+)(?:-L([0-9]+))?$")
_MAX_LINE_DIGITS = 9
_BACKTICK_RUN = re.compile(r"`+")

DIRECTIVE_COMMENT = re.compile(r"<!--\s*citation-lint:\s*([A-Za-z0-9_,\s-]+?)\s*-->")
DIRECTIVE_ALLOW_EXAMPLE_PATH = "allow-example-path"
DIRECTIVE_ALLOW_EXAMPLE = "allow-example"
DIRECTIVE_ALLOW_EXTERNAL = "allow-external"
DIRECTIVE_IGNORE_FENCED = "ignore-fenced"

GFM_TABLE_DELIM = re.compile(
    r"^[ \t]*\|?[ \t]*:?-{1,}:?[ \t]*(?:\|[ \t]*:?-{1,}:?[ \t]*)*\|?[ \t]*$"
)
SETEXT_UNDERLINE = re.compile(r"^(?:=+|-+)[ \t]*$")

THEMATIC_BREAK = re.compile(r"^[ ]{0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})$")
LIST_ITEM = re.compile(r"^([ \t]*)(?:([-+*])|([0-9]{1,9})([.)]))(?:([ \t]+)(.*))?$")
ATX_HEADING = re.compile(r"^[ ]{0,3}#{1,6}(?:[ \t]|$)")
HTML_TYPE1_START = re.compile(r"^[ ]{0,3}<(?:pre|script|style|textarea)(?:[ \t>]|$)", re.I)
HTML_TYPE1_END = re.compile(r"</(?:pre|script|style|textarea)>", re.I)
HTML_TYPE2_START = re.compile(r"^[ ]{0,3}<!--")
HTML_TYPE3_START = re.compile(r"^[ ]{0,3}<\?")
HTML_TYPE4_START = re.compile(r"^[ ]{0,3}<![A-Z]")
HTML_TYPE5_START = re.compile(r"^[ ]{0,3}<!\[CDATA\[")
HTML_TYPE6_START = re.compile(
    r"^[ ]{0,3}</?(?:address|article|aside|base|basefont|blockquote|body|caption|center|"
    r"col|colgroup|dd|details|dialog|dir|div|dl|dt|fieldset|figcaption|figure|footer|form|"
    r"frame|frameset|h[1-6]|head|header|hr|html|iframe|legend|li|link|main|menu|menuitem|"
    r"nav|noframes|ol|optgroup|option|p|param|search|section|summary|table|tbody|td|tfoot|"
    r"th|thead|title|tr|track|ul)(?:[ \t]|$|/?>)",
    re.I,
)
HTML_TYPE7_START = re.compile(
    r'^[ ]{0,3}(?:<[A-Za-z][A-Za-z0-9-]*(?:[ \t]+[A-Za-z_:][A-Za-z0-9_.:-]*'
    r'(?:[ \t]*=[ \t]*(?:[^\s"\'=<>`]+|\'[^\']*\'|"[^"]*"))?)*[ \t]*/?>'
    r"|</[A-Za-z][A-Za-z0-9-]*[ \t]*>)[ \t]*$"
)
URL_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_ASCII_PUNCT = set(r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~""")
_HTML_CHAR_REF = re.compile(r"&(?:#[0-9]{1,7}|#[xX][0-9A-Fa-f]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});")

# `\s` includes the single soft line break Markdown allows inside a paragraph.
BOOK_PAIR_AFTER = re.compile(
    r"^\s*(?:\(\s*|,\s*"
    r"|(?:(?:is|are)\s+)?(?:(?:defined|declared|implemented|found|located)\s+)?(?:in|from)\s+"
    r"|lives\s+in\s+)$"
)
BOOK_PAIR_BEFORE = re.compile(
    r"^(?:\s*[),.:]\s*|\s+(?:defines|declares|exports|contains|has)\s+|\s*\(\s*|\s+)$"
)

SHORTHAND_PREFIXES: tuple[tuple[str, str], ...] = (
    ("arith/", "crates/binary-jolt-arith/src/"),
    ("A/", "crates/binary-jolt-arith/src/"),
    ("V/", "crates/binary-jolt-verifier/src/"),
    ("P/", "crates/binary-jolt-prover/src/"),
    ("T/", "crates/binary-jolt-tracer/src/"),
)

DEFAULT_SEARCH_PREFIXES: tuple[str, ...] = (
    "crates/",
    "crates/binary-jolt-verifier/src/",
    "crates/binary-jolt-arith/src/",
    "crates/binary-jolt-prover/src/",
    "crates/binary-jolt-cuda/src/",
    "crates/binary-jolt-tracer/src/",
    "crates/binary-jolt-trace/src/",
)


@dataclass(frozen=True)
class RustItem:
    qualified_name: str
    kind: str


@dataclass(frozen=True)
class Violation:
    file: str
    line: int
    rule: str
    message: str

    def format(self) -> str:
        return f"FAIL {self.file}:{self.line}  [{self.rule}]  {self.message}"


_DELIMS: dict[str, str] = {"(": ")", "{": "}", "[": "]"}
_OPAQUE_FRAGMENTS = frozenset(
    {"block", "expr", "expr_2021", "item", "literal", "meta", "pat", "pat_param", "path", "stmt", "ty", "vis"}
)
_FORWARD_COMPAT: dict[str, frozenset[str]] = {
    "block": frozenset({"block", "expr", "expr_2021", "stmt", "tt"}),
    "expr": frozenset({"expr", "expr_2021", "pat", "pat_param", "stmt", "tt"}),
    "expr_2021": frozenset({"expr", "expr_2021", "pat", "pat_param", "stmt", "tt"}),
    "item": frozenset({"item", "stmt", "tt"}),
    "literal": frozenset({"literal", "expr", "expr_2021", "pat", "pat_param", "stmt", "tt"}),
    "meta": frozenset({"meta", "tt"}),
    "pat": frozenset({"pat", "pat_param", "tt"}),
    "pat_param": frozenset({"pat", "pat_param", "tt"}),
    "path": frozenset({"path", "ty", "expr", "expr_2021", "pat", "pat_param", "stmt", "tt"}),
    "stmt": frozenset({"stmt", "tt"}),
    "ty": frozenset({"ty", "tt"}),
    "vis": frozenset({"vis", "tt"}),
}
_FORWARD_UNCERTAIN: dict[str, frozenset[str]] = {
    "ty": frozenset({"path", "meta"}),
    "path": frozenset({"meta"}),
}
_SUPPORTED_RAW_FRAGMENTS = frozenset(
    {"vis", "ident", "ty", "expr", "expr_2021", "meta", "block", "tt", "literal"}
)


class _UncertainMatch(Exception):
    """Raised when an earlier macro arm cannot be decided against an argument."""


@dataclass(frozen=True)
class _MacroFragment:
    frag: str
    tokens: tuple[_MacroToken, ...]


_MacroToken = Token | _MacroFragment


def _tok_is(tok: _MacroToken, kind: str | None = None, value: str | None = None) -> bool:
    if not isinstance(tok, Token):
        return False
    if kind is not None and tok.kind != kind:
        return False
    if value is not None and tok.value != value:
        return False
    return True


def _flatten_macro_tokens(toks: Sequence[_MacroToken]) -> tuple[Token, ...]:
    out: list[Token] = []
    for tok in toks:
        if isinstance(tok, _MacroFragment):
            out.extend(_flatten_macro_tokens(tok.tokens))
        else:
            out.append(tok)
    return tuple(out)


def _has_uncertain_literal_tokens(toks: Sequence[_MacroToken]) -> bool:
    return any(isinstance(t, _MacroFragment) or _tok_is(t, "punctuation", "#") for t in toks)


def _skip_balanced(toks: Sequence[_MacroToken], i: int, opener: str, closer: str) -> int:
    n = len(toks)
    depth = 0
    while i < n:
        tok = toks[i]
        if isinstance(tok, Token) and tok.kind == "punctuation":
            if tok.value == opener:
                depth += 1
            elif tok.value == closer:
                depth -= 1
                if depth == 0:
                    return i + 1
        i += 1
    return i


def _parse_macro_rules(
    toks: Sequence[_MacroToken], start: int, end: int
) -> list[tuple[list[_MacroToken], list[_MacroToken]]]:
    """Parse `(pattern) => {template}` arms from a `macro_rules!` body."""
    arms: list[tuple[list[_MacroToken], list[_MacroToken]]] = []
    i = start
    while i < end:
        tok_i = toks[i]
        if not isinstance(tok_i, Token) or tok_i.kind != "punctuation" or tok_i.value not in _DELIMS:
            break
        p_end = _skip_balanced(toks, i, tok_i.value, _DELIMS[tok_i.value])
        if (
            p_end + 2 >= end
            or not _tok_is(toks[p_end], value="=")
            or not _tok_is(toks[p_end + 1], value=">")
            or not isinstance(toks[p_end + 2], Token)
            or toks[p_end + 2].kind != "punctuation"
            or toks[p_end + 2].value not in _DELIMS
        ):
            break
        t_start = p_end + 2
        t_open = toks[t_start]
        assert isinstance(t_open, Token)
        t_end = _skip_balanced(toks, t_start, t_open.value, _DELIMS[t_open.value])
        arms.append((list(toks[i + 1 : p_end - 1]), list(toks[t_start + 1 : t_end - 1])))
        i = t_end + (1 if t_end < end and _tok_is(toks[t_end], value=";") else 0)
    return arms


_NON_TY_KEYWORDS = frozenset(
    {
        "as",
        "where",
        "pub",
        "struct",
        "enum",
        "trait",
        "mod",
        "use",
        "let",
        "const",
        "static",
        "type",
        "match",
        "if",
        "else",
        "while",
        "loop",
        "return",
        "break",
        "continue",
    }
)


def _skip_angle(toks: Sequence[_MacroToken], i: int, end: int | None = None) -> int | None:
    limit = len(toks) if end is None else end
    if i >= limit or not _tok_is(toks[i], "punctuation", "<"):
        return None
    depth = 0
    while i < limit:
        tok = toks[i]
        if isinstance(tok, Token) and tok.kind == "punctuation":
            val = tok.value
            if val in _DELIMS:
                next_i = _skip_balanced(toks, i, val, _DELIMS[val])
                if next_i > limit:
                    return None
                i = next_i
                continue
            if val in ("-", "=") and i + 1 < limit and _tok_is(toks[i + 1], "punctuation", ">"):
                i += 2
                continue
            if val == "<":
                depth += 1
            elif val == ">":
                depth -= 1
                if depth == 0:
                    return i + 1
        i += 1
    return None


def _match_ty(args: Sequence[_MacroToken], pos: int) -> int | None:
    n = len(args)
    i = pos
    expect_atom = True
    while i < n:
        tok = args[i]
        if expect_atom:
            if isinstance(tok, _MacroFragment):
                if tok.frag in ("ty", "path"):
                    i += 1
                    expect_atom = False
                    continue
                return None
            if tok.kind == "punctuation":
                if tok.value == "&":
                    i += 1
                    if (
                        i + 1 < n
                        and _tok_is(args[i], "punctuation", "'")
                        and _tok_is(args[i + 1], "identifier")
                    ):
                        i += 2
                    if i < n and _tok_is(args[i], "identifier", "mut"):
                        i += 1
                    continue
                if tok.value == "*":
                    i += 1
                    if i < n and isinstance(args[i], Token) and args[i].kind == "identifier" and args[i].value in ("const", "mut"):
                        i += 1
                    continue
                if tok.value == ":" and i + 1 < n and _tok_is(args[i + 1], "punctuation", ":"):
                    i += 2
                    continue
                if tok.value == "!":
                    i += 1
                    expect_atom = False
                    continue
                if tok.value in ("(", "["):
                    i = _skip_balanced(args, i, tok.value, _DELIMS[tok.value])
                    expect_atom = False
                    continue
                if tok.value == "<":
                    next_i = _skip_angle(args, i)
                    if next_i is None:
                        return None
                    i = next_i
                    expect_atom = False
                    continue
                if tok.value == "'" and i + 1 < n and _tok_is(args[i + 1], "identifier"):
                    i += 2
                    expect_atom = False
                    continue
                return None
            if tok.kind == "identifier":
                if tok.value in _NON_TY_KEYWORDS:
                    return None
                if tok.value in ("dyn", "impl", "unsafe"):
                    i += 1
                    continue
                if tok.value == "extern":
                    i += 1
                    if i < n and _tok_is(args[i], "string"):
                        i += 1
                    continue
                if tok.value == "for" and i + 1 < n and _tok_is(args[i + 1], value="<"):
                    next_i = _skip_angle(args, i + 1)
                    if next_i is None:
                        return None
                    i = next_i
                    continue
                if tok.value == "fn":
                    i += 1
                    if i >= n or not _tok_is(args[i], value="("):
                        return None
                    i = _skip_balanced(args, i, "(", ")")
                    expect_atom = False
                    continue
                i += 1
                expect_atom = False
                continue
            return None

        if isinstance(tok, Token) and tok.kind == "punctuation":
            if tok.value == ":" and i + 1 < n and _tok_is(args[i + 1], "punctuation", ":"):
                i += 2
                expect_atom = True
                continue
            if tok.value == "<":
                next_i = _skip_angle(args, i)
                if next_i is None:
                    return None
                i = next_i
                continue
            if tok.value == "(":
                i = _skip_balanced(args, i, "(", ")")
                continue
            if tok.value == "-" and i + 1 < n and _tok_is(args[i + 1], "punctuation", ">"):
                i += 2
                expect_atom = True
                continue
            if tok.value == "+":
                i += 1
                expect_atom = True
                continue
            if tok.value == "!" and i + 1 < n and isinstance(args[i + 1], Token) and args[i + 1].kind == "punctuation" and args[i + 1].value in _DELIMS:
                delim = args[i + 1]
                assert isinstance(delim, Token)
                i = _skip_balanced(args, i + 1, delim.value, _DELIMS[delim.value])
                continue
        break
    if expect_atom or i == pos:
        return None
    return i


def _match_expr(args: Sequence[_MacroToken], pos: int) -> int | None:
    n = len(args)
    if pos >= n:
        return None
    first = args[pos]
    if isinstance(first, _MacroFragment) and first.frag not in ("expr", "expr_2021", "literal", "block", "path"):
        return None
    i = pos
    while i < n:
        tok = args[i]
        if isinstance(tok, _MacroFragment):
            i += 1
            continue
        if tok.kind == "punctuation":
            val = tok.value
            if val in _DELIMS:
                i = _skip_balanced(args, i, val, _DELIMS[val])
                continue
            if val in (",", ";", ")", "]", "}"):
                break
            if val == "=" and i + 1 < n and _tok_is(args[i + 1], "punctuation", ">"):
                break
            if (
                val == ":"
                and i + 2 < n
                and _tok_is(args[i + 1], "punctuation", ":")
                and _tok_is(args[i + 2], "punctuation", "<")
            ):
                next_i = _skip_angle(args, i + 2)
                if next_i is not None:
                    i = next_i
                    continue
        i += 1
    return i if i > pos else None


def _match_meta(args: Sequence[_MacroToken], pos: int) -> int | None:
    n = len(args)
    if pos < n and isinstance(args[pos], _MacroFragment):
        return pos + 1 if args[pos].frag == "meta" else None
    i = pos
    if i + 1 < n and _tok_is(args[i], "punctuation", ":") and _tok_is(args[i + 1], "punctuation", ":"):
        i += 2
    if i >= n or not _tok_is(args[i], "identifier"):
        return None
    i += 1
    while (
        i + 2 < n
        and _tok_is(args[i], "punctuation", ":")
        and _tok_is(args[i + 1], "punctuation", ":")
        and _tok_is(args[i + 2], "identifier")
    ):
        i += 3
    if i < n and isinstance(args[i], Token) and args[i].kind == "punctuation":
        delim = args[i]
        assert isinstance(delim, Token)
        if delim.value in _DELIMS:
            return _skip_balanced(args, i, delim.value, _DELIMS[delim.value])
        if delim.value == "=" and not (i + 1 < n and _tok_is(args[i + 1], "punctuation", ">")):
            return _match_expr(args, i + 1)
    return i


_RADIX_NUMERIC_BODY = re.compile(
    r"0(?:[xX]_*[0-9A-Fa-f][0-9A-Fa-f_]*|[bB]_*[01][01_]*|[oO]_*[0-7][0-7_]*)"
)
_DEC_NUMERIC_FORMS: tuple[tuple[re.Pattern[str], bool, bool], ...] = (
    (re.compile(r"[0-9][0-9_]*\.[0-9][0-9_]*[eE][+-]?_*[0-9][0-9_]*"), True, False),
    (re.compile(r"[0-9][0-9_]*\.[0-9][0-9_]*"), False, False),
    (re.compile(r"[0-9][0-9_]*\."), False, True),
    (re.compile(r"[0-9][0-9_]*[eE][+-]?_*[0-9][0-9_]*"), True, False),
    (re.compile(r"[0-9][0-9_]*"), False, False),
)


def _match_numeric_text(text: str) -> int | None:
    if len(text) >= 2 and text[0] == "0" and text[1] in "xXbBoO":
        m = _RADIX_NUMERIC_BODY.match(text)
        if m is None:
            return None
        end = m.end()
        while end < len(text) and is_rust_ident_continue(text[end]):
            end += 1
        return end
    for pattern, allow_e_suffix, trailing_dot in _DEC_NUMERIC_FORMS:
        m = pattern.match(text)
        if m is None:
            continue
        end = m.end()
        next_ch = text[end : end + 1]
        if trailing_dot:
            if next_ch == "." or is_rust_ident_start(next_ch):
                continue
            while end < len(text) and is_rust_ident_continue(text[end]):
                end += 1
            return end
        if next_ch and (allow_e_suffix or next_ch not in ("e", "E")) and is_rust_ident_continue(next_ch):
            while end < len(text) and is_rust_ident_continue(text[end]):
                end += 1
        return end
    return None


def _match_numeric_literal(args: Sequence[_MacroToken], p: int) -> int | None:
    parts: list[str] = []
    end_offsets: dict[int, int] = {}
    end_off = args[p].start if isinstance(args[p], Token) else 0
    total_len = 0
    saw_dot = False
    k = p
    while k < len(args):
        cur = args[k]
        if not isinstance(cur, Token) or cur.start != end_off:
            break
        if cur.kind == "identifier":
            if cur.end - cur.start != len(cur.value):
                # Raw identifier (r#...): keep lookahead letter so `1.r#...` does not match `1.`.
                parts.append("r")
                break
        elif cur.kind == "punctuation":
            if cur.value in ("+", "-"):
                if not (parts and parts[-1][-1:] in ("e", "E")):
                    break
            elif cur.value == ".":
                if saw_dot:
                    # Keep second dot for lookahead so `1..2` stops before `..`.
                    parts.append(".")
                    break
                saw_dot = True
            elif not ((cur.value.isascii() and cur.value.isdigit()) or is_rust_ident_continue(cur.value)):
                break
        else:
            break
        parts.append(cur.value)
        total_len += len(cur.value)
        end_off = cur.end
        end_offsets[total_len] = k + 1
        k += 1
    end = _match_numeric_text("".join(parts))
    return end_offsets.get(end) if end is not None else None


def _match_literal(args: Sequence[_MacroToken], pos: int) -> int | None:
    if pos >= len(args) or not isinstance(args[pos], Token):
        return None
    has_sign = args[pos].kind == "punctuation" and args[pos].value == "-"
    p = pos + 1 if has_sign else pos
    if p >= len(args):
        return None
    lit_tok = args[p]
    if isinstance(lit_tok, _MacroFragment):
        if not has_sign:
            return None
        if lit_tok.frag in ("expr", "expr_2021", "literal"):
            if _has_uncertain_literal_tokens(lit_tok.tokens):
                raise _UncertainMatch()
            if (
                not lit_tok.tokens
                or _tok_is(lit_tok.tokens[0], "punctuation", "-")
                or _match_literal(lit_tok.tokens, 0) != len(lit_tok.tokens)
            ):
                raise _UncertainMatch()
            return p + 1
        raise _UncertainMatch()
    if lit_tok.kind in ("string", "other"):
        return p + 1
    if (
        lit_tok.kind == "identifier"
        and lit_tok.value in ("true", "false")
        and lit_tok.end - lit_tok.start == len(lit_tok.value)
    ):
        return p + 1
    if lit_tok.kind == "punctuation" and lit_tok.value.isascii() and lit_tok.value.isdigit():
        return _match_numeric_literal(args, p)
    return None


def _match_fragment(args: Sequence[_MacroToken], pos: int, frag: str) -> int | None:
    if frag == "vis":
        if pos < len(args):
            tok = args[pos]
            if isinstance(tok, _MacroFragment):
                return pos + 1 if tok.frag == "vis" else pos
            if tok.kind == "identifier" and tok.value == "pub":
                if pos + 1 < len(args) and _tok_is(args[pos + 1], "punctuation", "("):
                    return _skip_balanced(args, pos + 1, "(", ")")
                return pos + 1
        return pos
    if pos >= len(args):
        return None
    tok = args[pos]
    if isinstance(tok, _MacroFragment):
        if tok.frag in ("expr", "expr_2021") and frag == "literal":
            if _has_uncertain_literal_tokens(tok.tokens):
                raise _UncertainMatch()
            return pos + 1 if _match_literal(tok.tokens, 0) == len(tok.tokens) else None
        if frag in _FORWARD_UNCERTAIN.get(tok.frag, frozenset()):
            raise _UncertainMatch()
        if frag not in _FORWARD_COMPAT.get(tok.frag, frozenset()):
            return None
        if frag in ("expr", "expr_2021"):
            return _match_expr(args, pos)
        if frag == "ty":
            return _match_ty(args, pos)
        return pos + 1
    if frag == "ident":
        return pos + 1 if tok.kind == "identifier" else None
    if frag == "ty":
        return _match_ty(args, pos)
    if frag in ("expr", "expr_2021"):
        return _match_expr(args, pos)
    if frag == "meta":
        return _match_meta(args, pos)
    if frag == "block":
        return _skip_balanced(args, pos, "{", "}") if tok.kind == "punctuation" and tok.value == "{" else None
    if frag == "tt":
        if tok.kind == "punctuation" and tok.value in _DELIMS:
            return _skip_balanced(args, pos, tok.value, _DELIMS[tok.value])
        return pos + 1
    if frag == "literal":
        return _match_literal(args, pos)
    if frag not in _SUPPORTED_RAW_FRAGMENTS:
        raise _UncertainMatch()
    return None


def _repetition_spec(
    toks: Sequence[_MacroToken], grp_end: int, limit: int
) -> tuple[_MacroToken | None, str, int] | None:
    if grp_end < limit and isinstance(toks[grp_end], Token) and toks[grp_end].value in ("*", "+", "?"):
        op_tok = toks[grp_end]
        assert isinstance(op_tok, Token)
        return None, op_tok.value, grp_end + 1
    if grp_end + 1 < limit and isinstance(toks[grp_end + 1], Token) and toks[grp_end + 1].value in ("*", "+"):
        op_tok = toks[grp_end + 1]
        assert isinstance(op_tok, Token)
        return toks[grp_end], op_tok.value, grp_end + 2
    return None


def _match_seq(
    pat: Sequence[_MacroToken],
    p_start: int,
    p_end: int,
    args: Sequence[_MacroToken],
    a_pos: int,
    scalars: dict[str, list[_MacroToken]],
    repeated: dict[str, list[list[_MacroToken]]],
) -> int | None:
    pi = p_start
    while pi < p_end:
        if _tok_is(pat[pi], value="$") and pi + 1 < p_end and _tok_is(pat[pi + 1], value="("):
            grp_end = _skip_balanced(pat, pi + 1, "(", ")")
            spec = _repetition_spec(pat, grp_end, p_end)
            if spec is None:
                return None
            sep, op, next_pi = spec
            sub_start, sub_end = pi + 2, grp_end - 1
            rep_lists: dict[str, list[list[_MacroToken]]] = {}
            count = 0
            while op != "?" or count < 1:
                try_pos = a_pos
                if count > 0 and sep is not None:
                    if (
                        try_pos >= len(args)
                        or not isinstance(sep, Token)
                        or not isinstance(args[try_pos], Token)
                        or args[try_pos].kind != sep.kind
                        or args[try_pos].value != sep.value
                    ):
                        break
                    try_pos += 1
                iter_scalars: dict[str, list[_MacroToken]] = {}
                res = _match_seq(pat, sub_start, sub_end, args, try_pos, iter_scalars, {})
                if res is None or res == a_pos:
                    break
                a_pos = res
                count += 1
                for k, v in iter_scalars.items():
                    rep_lists.setdefault(k, []).append(v)
            if op == "+" and count < 1:
                return None
            for k, v in rep_lists.items():
                repeated[k] = v
            pi = next_pi
            continue
        if (
            _tok_is(pat[pi], value="$")
            and pi + 3 < p_end
            and _tok_is(pat[pi + 1], "identifier")
            and _tok_is(pat[pi + 2], value=":")
            and _tok_is(pat[pi + 3], "identifier")
        ):
            name_tok = pat[pi + 1]
            frag_tok = pat[pi + 3]
            assert isinstance(name_tok, Token) and isinstance(frag_tok, Token)
            frag = frag_tok.value
            next_a = _match_fragment(args, a_pos, frag)
            if next_a is None:
                return None
            captured = list(args[a_pos:next_a])
            if frag in _OPAQUE_FRAGMENTS:
                scalars[name_tok.value] = [_MacroFragment(frag, tuple(captured))]
            else:
                scalars[name_tok.value] = captured
            a_pos = next_a
            pi += 4
            continue
        pat_tok = pat[pi]
        if (
            a_pos >= len(args)
            or not isinstance(pat_tok, Token)
            or not isinstance(args[a_pos], Token)
            or args[a_pos].kind != pat_tok.kind
            or args[a_pos].value != pat_tok.value
        ):
            return None
        a_pos += 1
        pi += 1
    return a_pos


def _substitute_template(
    tmpl: Sequence[_MacroToken],
    scalars: dict[str, list[_MacroToken]],
    repeated: dict[str, list[list[_MacroToken]]],
) -> list[_MacroToken]:
    out: list[_MacroToken] = []
    ti = 0
    n = len(tmpl)
    while ti < n:
        if _tok_is(tmpl[ti], value="$") and ti + 1 < n and _tok_is(tmpl[ti + 1], value="("):
            grp_end = _skip_balanced(tmpl, ti + 1, "(", ")")
            spec = _repetition_spec(tmpl, grp_end, n)
            if spec is not None:
                sep, _, next_ti = spec
                sub = tmpl[ti + 2 : grp_end - 1]
                ref_vars = [
                    var_tok.value
                    for k in range(len(sub) - 1)
                    if _tok_is(sub[k], value="$")
                    and isinstance((var_tok := sub[k + 1]), Token)
                    and var_tok.kind == "identifier"
                    and var_tok.value in repeated
                ]
                reps = min((len(repeated[v]) for v in ref_vars), default=0)
                for idx in range(reps):
                    if idx > 0 and sep is not None:
                        out.append(sep)
                    iter_scalars = dict(scalars)
                    for v in ref_vars:
                        iter_scalars[v] = repeated[v][idx]
                    out.extend(_substitute_template(sub, iter_scalars, repeated))
                ti = next_ti
                continue
        if (
            _tok_is(tmpl[ti], value="$")
            and ti + 1 < n
            and isinstance((var_tok := tmpl[ti + 1]), Token)
            and var_tok.kind == "identifier"
            and var_tok.value in scalars
        ):
            out.extend(scalars[var_tok.value])
            ti += 2
            continue
        out.append(tmpl[ti])
        ti += 1
    return out


def _expand_macro(
    arms: list[tuple[list[_MacroToken], list[_MacroToken]]],
    args: Sequence[_MacroToken],
) -> list[_MacroToken] | None:
    for pat, tmpl in arms:
        scalars: dict[str, list[_MacroToken]] = {}
        repeated: dict[str, list[list[_MacroToken]]] = {}
        try:
            matched = _match_seq(pat, 0, len(pat), args, 0, scalars, repeated)
        except _UncertainMatch:
            return None
        if matched == len(args):
            return _substitute_template(tmpl, scalars, repeated)
    return None


def _extract_tokens(
    toks: Sequence[_MacroToken],
    prefix: list[str],
    macros: dict[str, list[tuple[list[_MacroToken], list[_MacroToken]]]],
    items: list[RustItem],
    depth: int = 0,
) -> None:
    n = len(toks)

    def skip_balanced(i: int, opener: str, closer: str) -> int:
        return _skip_balanced(toks, i, opener, closer)

    def skip_item_header(k: int, limit: int) -> int:
        while k < limit:
            tok_k = toks[k]
            if isinstance(tok_k, _MacroFragment):
                if tok_k.frag == "block":
                    break
                k += 1
                continue
            if tok_k.kind == "punctuation":
                if tok_k.value in ("{", ";"):
                    break
                if tok_k.value == "<":
                    next_k = _skip_angle(toks, k, limit)
                    k = next_k if next_k is not None else k + 1
                    continue
                if tok_k.value in ("(", "["):
                    k = skip_balanced(k, tok_k.value, _DELIMS[tok_k.value])
                    continue
            k += 1
        return k

    def find_stmt_end(i: int) -> int:
        while i < n:
            tok = toks[i]
            if isinstance(tok, _MacroFragment):
                if tok.frag == "block":
                    return i + 1
                i += 1
                continue
            if tok.kind == "punctuation":
                val = tok.value
                if val == ";":
                    return i + 1
                if val == "{":
                    return skip_balanced(i, "{", "}")
                if val == "(":
                    i = skip_balanced(i, "(", ")")
                    continue
                if val == "[":
                    i = skip_balanced(i, "[", "]")
                    continue
            i += 1
        return n

    def parse_enum_variants(start: int, end: int, cur_prefix: list[str]) -> None:
        i = start
        while i < end:
            if _tok_is(toks[i], "punctuation", "#"):
                i += 1
                if i < end and _tok_is(toks[i], value="["):
                    i = skip_balanced(i, "[", "]")
                continue
            tok = toks[i]
            if isinstance(tok, Token) and tok.kind == "identifier":
                vname = tok.value
                j = i + 1
                in_discriminant = False
                while j < end:
                    tok_j = toks[j]
                    if isinstance(tok_j, Token) and tok_j.kind == "punctuation":
                        if tok_j.value == ",":
                            j += 1
                            break
                        if tok_j.value in _DELIMS:
                            next_j = skip_balanced(j, tok_j.value, _DELIMS[tok_j.value])
                            if next_j > end:
                                items.append(RustItem("::".join([*cur_prefix, vname]), "variant"))
                                return
                            j = next_j
                            continue
                        if tok_j.value == "=":
                            in_discriminant = True
                            j += 1
                            continue
                        if in_discriminant:
                            if (
                                tok_j.value == ":"
                                and j + 2 < end
                                and _tok_is(toks[j + 1], "punctuation", ":")
                                and _tok_is(toks[j + 2], "punctuation", "<")
                            ):
                                next_j = _skip_angle(toks, j + 2, end)
                                if next_j is None:
                                    items.append(RustItem("::".join([*cur_prefix, vname]), "variant"))
                                    return
                                j = next_j
                                continue
                            if tok_j.value == "<":
                                items.append(RustItem("::".join([*cur_prefix, vname]), "variant"))
                                return
                    j += 1
                items.append(RustItem("::".join([*cur_prefix, vname]), "variant"))
                i = j
            else:
                i += 1

    def is_macro_use_attr(bracket_idx: int, after_idx: int) -> bool:
        return after_idx - bracket_idx == 3 and _tok_is(toks[bracket_idx + 1], "identifier", "macro_use")

    def parse_block(start: int, end: int, cur_prefix: list[str]) -> bool:
        i = start
        item_macro_use = False
        inner_macro_use = False
        while i < end:
            if _tok_is(toks[i], "punctuation", "#"):
                i += 1
                is_inner = False
                if i < end and _tok_is(toks[i], value="!"):
                    is_inner = True
                    i += 1
                if i < end and _tok_is(toks[i], value="["):
                    after = skip_balanced(i, "[", "]")
                    if is_macro_use_attr(i, after):
                        if is_inner:
                            inner_macro_use = True
                        else:
                            item_macro_use = True
                    i = after
                continue
            has_macro_use = item_macro_use
            item_macro_use = False
            j = i
            while j < end:
                tok_j = toks[j]
                if isinstance(tok_j, _MacroFragment):
                    if tok_j.frag == "vis":
                        j += 1
                        continue
                    break
                if tok_j.kind != "identifier" or tok_j.value not in (
                    "pub", "default", "unsafe", "async", "extern", "const"
                ):
                    break
                if tok_j.value == "const":
                    if (
                        j + 1 < end
                        and isinstance(toks[j + 1], Token)
                        and toks[j + 1].kind == "identifier"
                        and toks[j + 1].value in ("fn", "unsafe", "extern")
                    ):
                        j += 1
                        continue
                    break
                if tok_j.value == "pub":
                    j += 1
                    if j < end and _tok_is(toks[j], value="("):
                        j = skip_balanced(j, "(", ")")
                    continue
                if tok_j.value == "extern":
                    j += 1
                    if j < end and _tok_is(toks[j], "string"):
                        j += 1
                    continue
                j += 1
            if j >= end or not isinstance(toks[j], Token) or toks[j].kind != "identifier":
                i = max(j + 1, i + 1)
                continue
            kw_tok = toks[j]
            assert isinstance(kw_tok, Token)
            kw = kw_tok.value
            if kw in ("fn", "struct", "union", "enum", "trait", "type", "const", "static", "mod"):
                name_idx = j + 1
                if kw == "static" and name_idx < end and _tok_is(toks[name_idx], "identifier", "mut"):
                    name_idx += 1
                if name_idx >= end or not isinstance(toks[name_idx], Token) or toks[name_idx].kind != "identifier":
                    i = name_idx
                    continue
                name_tok = toks[name_idx]
                assert isinstance(name_tok, Token)
                name = name_tok.value
                k = name_idx + 1
                if kw == "enum":
                    k = skip_item_header(k, end)
                    if k < end and _tok_is(toks[k], value="{"):
                        body_end = skip_balanced(k, "{", "}")
                        items.append(RustItem("::".join([*cur_prefix, name]), "enum"))
                        parse_enum_variants(k + 1, body_end - 1, [*cur_prefix, name])
                        i = body_end
                        continue
                elif kw in ("trait", "mod"):
                    k = skip_item_header(k, end)
                    if k < end and _tok_is(toks[k], value="{"):
                        body_end = skip_balanced(k, "{", "}")
                        items.append(RustItem("::".join([*cur_prefix, name]), kw))
                        saved_macros = dict(macros)
                        child_exports = parse_block(k + 1, body_end - 1, [*cur_prefix, name])
                        if kw != "mod" or not (has_macro_use or child_exports):
                            macros.clear()
                            macros.update(saved_macros)
                        i = body_end
                        continue
                elif kw in ("struct", "union", "fn", "type"):
                    k = skip_item_header(k, end)
                i = find_stmt_end(k)
                items.append(RustItem("::".join([*cur_prefix, name]), kw))
            elif kw == "impl":
                k = j + 1
                if k < end and _tok_is(toks[k], value="<"):
                    next_k = _skip_angle(toks, k, end)
                    k = next_k if next_k is not None else k + 1
                for_pos = None
                type_start = k
                scan = k
                while scan < end and not _tok_is(toks[scan], value="{"):
                    if isinstance(toks[scan], _MacroFragment) and toks[scan].frag == "block":
                        break
                    if _tok_is(toks[scan], "identifier", "where"):
                        break
                    if _tok_is(toks[scan], "identifier", "for"):
                        for_pos = scan
                    if _tok_is(toks[scan], value="<"):
                        next_scan = _skip_angle(toks, scan, end)
                        scan = next_scan if next_scan is not None else scan + 1
                        continue
                    if isinstance(toks[scan], Token) and toks[scan].value in ("(", "["):
                        delim = toks[scan]
                        assert isinstance(delim, Token)
                        closer = ")" if delim.value == "(" else "]"
                        scan = skip_balanced(scan, delim.value, closer)
                        continue
                    scan += 1
                self_start = (for_pos + 1) if for_pos is not None else type_start
                self_name = None
                p = self_start
                while p < scan:
                    tok_p = toks[p]
                    if isinstance(tok_p, _MacroFragment):
                        if tok_p.frag in ("ty", "path"):
                            sub = _flatten_macro_tokens(tok_p.tokens)
                            q = 0
                            while q < len(sub):
                                if sub[q].value == "<":
                                    next_q = _skip_angle(sub, q)
                                    q = next_q if next_q is not None else q + 1
                                    continue
                                if sub[q].kind == "identifier":
                                    self_name = sub[q].value
                                q += 1
                        p += 1
                        continue
                    if tok_p.value == "<":
                        next_p = _skip_angle(toks, p, scan)
                        p = next_p if next_p is not None else p + 1
                        continue
                    if tok_p.kind == "identifier":
                        self_name = tok_p.value
                    p += 1
                while scan < end and not _tok_is(toks[scan], value="{"):
                    if isinstance(toks[scan], _MacroFragment) and toks[scan].frag == "block":
                        break
                    if _tok_is(toks[scan], value="<"):
                        next_scan = _skip_angle(toks, scan, end)
                        scan = next_scan if next_scan is not None else scan + 1
                        continue
                    if isinstance(toks[scan], Token) and toks[scan].value in ("(", "["):
                        delim = toks[scan]
                        assert isinstance(delim, Token)
                        closer = ")" if delim.value == "(" else "]"
                        scan = skip_balanced(scan, delim.value, closer)
                        continue
                    scan += 1
                if scan < end and _tok_is(toks[scan], value="{"):
                    body_end = skip_balanced(scan, "{", "}")
                    if self_name:
                        saved_macros = dict(macros)
                        parse_block(scan + 1, body_end - 1, [*cur_prefix, self_name])
                        macros.clear()
                        macros.update(saved_macros)
                    i = body_end
                elif scan < end and isinstance(toks[scan], _MacroFragment) and toks[scan].frag == "block":
                    blk = toks[scan]
                    assert isinstance(blk, _MacroFragment)
                    while (
                        len(blk.tokens) == 1
                        and isinstance(blk.tokens[0], _MacroFragment)
                        and blk.tokens[0].frag == "block"
                    ):
                        blk = blk.tokens[0]
                    if self_name and len(blk.tokens) >= 2:
                        saved_macros = dict(macros)
                        _extract_tokens(blk.tokens[1:-1], [*cur_prefix, self_name], macros, items, depth)
                        macros.clear()
                        macros.update(saved_macros)
                    i = scan + 1
                else:
                    i = scan
            elif (
                kw == "macro_rules"
                and j + 2 < end
                and _tok_is(toks[j + 1], value="!")
                and _tok_is(toks[j + 2], "identifier")
            ):
                mname_tok = toks[j + 2]
                assert isinstance(mname_tok, Token)
                name = mname_tok.value
                k = j + 3
                if k < end and isinstance(toks[k], Token) and toks[k].value in _DELIMS:
                    delim = toks[k]
                    assert isinstance(delim, Token)
                    body_end = skip_balanced(k, delim.value, _DELIMS[delim.value])
                    arms = _parse_macro_rules(toks, k + 1, body_end - 1)
                    if arms:
                        macros[name] = arms
                    if body_end < end and _tok_is(toks[body_end], value=";"):
                        body_end += 1
                    items.append(RustItem("::".join([*cur_prefix, name]), "macro"))
                    i = body_end
                else:
                    i = k
            elif (
                j + 2 < end
                and _tok_is(toks[j + 1], value="!")
                and isinstance(toks[j + 2], Token)
                and toks[j + 2].value in _DELIMS
                and kw in macros
            ):
                open_tok = toks[j + 2]
                assert isinstance(open_tok, Token)
                opener = open_tok.value
                body_end = skip_balanced(j + 2, opener, _DELIMS[opener])
                if depth < 4:
                    expanded = _expand_macro(macros[kw], toks[j + 3 : body_end - 1])
                    if expanded is not None:
                        _extract_tokens(expanded, cur_prefix, macros, items, depth + 1)
                if body_end < end and _tok_is(toks[body_end], value=";"):
                    body_end += 1
                i = body_end
            else:
                i = max(find_stmt_end(j), j + 1)
        return inner_macro_use

    parse_block(0, n, prefix)


def extract_rust_items(text: str) -> list[RustItem]:
    """Extract top-level, module, trait, enum-variant, impl, and same-file macro items from Rust source."""
    items: list[RustItem] = []
    _extract_tokens(rust_tokens(text), [], {}, items)
    return items


def find_item(items: list[RustItem], name: str, kind: str | None = None) -> list[RustItem]:
    """Match an item by exact qualified name, else by `::name` suffix, optionally filtering by kind."""
    exact = [item for item in items if item.qualified_name == name and (kind is None or item.kind == kind)]
    if exact:
        return exact
    suffix = "::" + name
    return [
        item for item in items
        if item.qualified_name.endswith(suffix) and (kind is None or item.kind == kind)
    ]


def is_archived_path(rel_path: str) -> bool:
    norm = posixpath.normpath(rel_path)
    parts = PurePosixPath(norm).parts
    return len(parts) >= 2 and parts[0] == "specs" and parts[1] == "archive"


def is_active_doc(rel_path: str) -> bool:
    norm = posixpath.normpath(rel_path)
    if not norm.endswith(".md") or is_archived_path(norm):
        return False
    parts = PurePosixPath(norm).parts
    if not parts:
        return False
    if parts[:2] == ("docs", "book"):
        return True
    if parts[0] == "specs" and len(parts) == 2:
        name = parts[1]
        return name.startswith("binary-jolt-") or name == "INDEX.md"
    return False


def _git_ls_files(root: Path, *args: str) -> list[str] | None:
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-files", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return [line for line in proc.stdout.splitlines() if line]


def list_rust_files(root: Path) -> list[str]:
    tracked = _git_ls_files(root)
    if tracked is not None:
        return sorted(path for path in tracked if path.endswith(".rs") and (root / path).is_file())
    found = []
    for path in root.rglob("*.rs"):
        rel = path.relative_to(root).as_posix()
        if not any(part in ("target", ".git") for part in PurePosixPath(rel).parts):
            found.append(rel)
    return sorted(found)


def _normalize_explicit_doc(root: Path, raw: str) -> str | None:
    root_resolved = root.resolve()
    p = Path(raw)
    target = p if p.is_absolute() else (root / p)
    try:
        return target.resolve().relative_to(root_resolved).as_posix()
    except ValueError:
        return None


def list_active_docs(root: Path, explicit: list[str] | None = None) -> list[str]:
    if explicit:
        docs = []
        for raw in explicit:
            rel = _normalize_explicit_doc(root, raw)
            if rel is not None and not is_archived_path(rel) and (root / rel).is_file():
                docs.append(rel)
        return sorted(set(docs))
    tracked = _git_ls_files(root, "--cached", "--others", "--exclude-standard", "docs", "specs")
    if tracked is not None:
        return sorted(path for path in tracked if is_active_doc(path) and (root / path).is_file())
    found = []
    for top in ("docs", "specs"):
        base = root / top
        if not base.is_dir():
            continue
        for path in base.rglob("*.md"):
            rel = path.relative_to(root).as_posix()
            if is_active_doc(rel):
                found.append(rel)
    return sorted(found)


def _parse_directives(line: str) -> set[str]:
    directives: set[str] = set()
    for m in DIRECTIVE_COMMENT.finditer(line):
        for token in re.split(r"[\s,]+", m.group(1).strip()):
            if token:
                directives.add(token)
    return directives


@dataclass(frozen=True)
class MarkdownBlock:
    start: int
    end: int
    kind: str
    text: str | None = None
    line_starts: tuple[int, ...] = ()
    line_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class ParsedMarkdown:
    blocks: list[MarkdownBlock]
    link_defs: dict[str, str]
    fenced: list[bool]
    directives: list[set[str]]


@dataclass
class _Container:
    kind: str
    indent: int = 0
    empty: bool = False


def _column_width(text: str, start_col: int = 0) -> int:
    col = start_col
    for ch in text:
        if ch == "\t":
            col += 4 - (col % 4)
        else:
            col += 1
    return col


def _leading_ws_width(text: str, start_col: int = 0) -> int:
    col = start_col
    for ch in text:
        if ch == " ":
            col += 1
        elif ch == "\t":
            col += 4 - (col % 4)
        else:
            break
    return col - start_col


def _strip_cols(text: str, cols: int, start_col: int = 0) -> tuple[str, int]:
    if cols <= 0:
        return text, start_col
    col = start_col
    target = start_col + cols
    idx = 0
    while idx < len(text) and col < target:
        ch = text[idx]
        if ch == " ":
            col += 1
            idx += 1
        elif ch == "\t":
            step = 4 - (col % 4)
            if col + step > target:
                return " " * (col + step - target) + text[idx + 1 :], target
            col += step
            idx += 1
        else:
            break
    return text[idx:], col


def _match_blockquote(rem: str, col: int) -> tuple[str, int] | None:
    ws = _leading_ws_width(rem, col)
    if ws > 3:
        return None
    after, next_col = _strip_cols(rem, ws, col)
    if not after.startswith(">"):
        return None
    after = after[1:]
    next_col += 1
    if after.startswith((" ", "\t")):
        after, next_col = _strip_cols(after, 1, next_col)
    return after, next_col


def _match_list_item(rem: str, col: int) -> tuple[int, bool, bool, int, str, int] | None:
    m = LIST_ITEM.match(rem)
    if not m:
        return None
    indent, bullet, num, _, sep, rest = m.groups()
    ws = _column_width(indent, col) - col
    if ws > 3:
        return None
    marker_col = col + ws
    marker_len = 1 if bullet is not None else len(num) + 1
    marker_end = marker_col + marker_len
    has_content = bool(rest and rest.strip())
    if has_content and sep:
        sep_width = _column_width(sep, marker_end) - marker_end
        indent_after_marker = 1 if sep_width >= 5 else sep_width
    else:
        indent_after_marker = 1
    rel_content_indent = ws + marker_len + indent_after_marker
    after_marker = rem[len(indent) + marker_len :]
    next_rem, next_col = _strip_cols(after_marker, indent_after_marker, marker_end)
    is_bullet = bullet is not None
    order_num = 0 if is_bullet else int(num)
    return rel_content_indent, has_content, is_bullet, order_num, next_rem, next_col


def _match_fence_open(rem: str, col: int) -> tuple[str, int] | None:
    ws = _leading_ws_width(rem, col)
    if ws > 3:
        return None
    after, _ = _strip_cols(rem, ws, col)
    m = re.match(r"^(`{3,}|~{3,})(.*)$", after)
    if not m:
        return None
    marker, info = m.group(1), m.group(2)
    if marker[0] == "`" and "`" in info:
        return None
    return marker[0], len(marker)


def _is_fence_close(rem: str, col: int, fence_char: str, fence_len: int) -> bool:
    ws = _leading_ws_width(rem, col)
    if ws > 3:
        return False
    after, _ = _strip_cols(rem, ws, col)
    m = re.match(r"^(`{3,}|~{3,})[ \t]*$", after)
    return bool(m and m.group(1)[0] == fence_char and len(m.group(1)) >= fence_len)


def _match_containers(containers: list[_Container], line: str) -> tuple[int, str, int]:
    rem = line
    col = 0
    matched = 0
    for container in containers:
        if container.kind == "blockquote":
            bq = _match_blockquote(rem, col)
            if bq is None:
                break
            rem, col = bq
            matched += 1
        elif rem.strip() == "":
            if container.empty:
                break
            rem = ""
            matched += 1
        elif _leading_ws_width(rem, col) >= container.indent:
            rem, col = _strip_cols(rem, container.indent, col)
            matched += 1
        else:
            break
    return matched, rem, col


def _unescape_md_dest(raw: str) -> str:
    """Decode CommonMark backslash escapes and HTML character references in a link destination."""
    out: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\\" and i + 1 < n and raw[i + 1] in _ASCII_PUNCT:
            if buf:
                out.append(_HTML_CHAR_REF.sub(lambda m: html.unescape(m.group(0)), "".join(buf)))
                buf.clear()
            out.append(raw[i + 1])
            i += 2
            continue
        buf.append(ch)
        i += 1
    if buf:
        out.append(_HTML_CHAR_REF.sub(lambda m: html.unescape(m.group(0)), "".join(buf)))
    return "".join(out)


def _unescaped_pipes(line: str) -> list[int]:
    return [
        idx
        for idx, ch in enumerate(line)
        if ch == "|" and (idx == 0 or line[idx - 1] != "\\")
    ]


def _gfm_table_cell_count(line: str) -> int:
    s = line.strip()
    if not s:
        return 0
    pipes = _unescaped_pipes(s)
    if pipes and pipes[0] == 0:
        pipes.pop(0)
    if pipes and pipes[-1] == len(s) - 1:
        pipes.pop()
    if not pipes and s == "|":
        return 0
    return len(pipes) + 1


def _html_block_type(line: str, *, allow_type7: bool) -> int | None:
    if HTML_TYPE1_START.match(line):
        return 1
    if HTML_TYPE2_START.match(line):
        return 2
    if HTML_TYPE3_START.match(line):
        return 3
    if HTML_TYPE4_START.match(line):
        return 4
    if HTML_TYPE5_START.match(line):
        return 5
    if HTML_TYPE6_START.match(line):
        return 6
    if allow_type7 and HTML_TYPE7_START.match(line):
        return 7
    return None


def _html_block_ends(html_type: int, line: str) -> bool:
    if html_type == 1:
        return bool(HTML_TYPE1_END.search(line))
    if html_type == 2:
        return "-->" in line
    if html_type == 3:
        return "?>" in line
    if html_type == 4:
        return ">" in line
    if html_type == 5:
        return "]]>" in line
    return False


def _scan_ref_label(text: str, pos: int, end: int) -> int | None:
    if pos >= end or text[pos] != "[":
        return None
    i = pos + 1
    chars = 0
    while i < end:
        ch = text[i]
        if ch == "\\" and i + 1 < end:
            chars += 2
            if chars > 999:
                return None
            i += 2
            continue
        if ch == "[":
            return None
        if ch == "]":
            return i + 1
        chars += 1
        if chars > 999:
            return None
        i += 1
    return None


def _scan_link_destination(text: str, pos: int, end: int) -> tuple[str, int] | None:
    if pos >= end:
        return None
    if text[pos] == "<":
        i = pos + 1
        while i < end:
            ch = text[i]
            if ch == "\\" and i + 1 < end and text[i + 1] in _ASCII_PUNCT:
                i += 2
                continue
            if ch in ("<", "\n", "\r"):
                return None
            if ch == ">":
                return _unescape_md_dest(text[pos + 1 : i]), i + 1
            i += 1
        return None
    i = pos
    paren_depth = 0
    while i < end:
        ch = text[i]
        if ch == " " or ord(ch) < 0x20 or ord(ch) == 0x7F:
            break
        if ch == "\\" and i + 1 < end and text[i + 1] in _ASCII_PUNCT:
            i += 2
            continue
        if ch == "(":
            paren_depth += 1
            if paren_depth > 32:
                return None
        elif ch == ")":
            if paren_depth == 0:
                break
            paren_depth -= 1
        i += 1
    if i == pos or paren_depth != 0:
        return None
    return _unescape_md_dest(text[pos:i]), i


def _scan_link_title(text: str, pos: int, end: int) -> int | None:
    if pos >= end or text[pos] not in ('"', "'", "("):
        return None
    opener = text[pos]
    closer = ")" if opener == "(" else opener
    i = pos + 1
    while i < end:
        ch = text[i]
        if ch == "\\" and i + 1 < end and text[i + 1] in _ASCII_PUNCT:
            i += 2
            continue
        if opener == "(" and ch == "(":
            return None
        if ch == closer:
            return i + 1
        i += 1
    return None


def _parse_single_link_ref_def(
    text: str, start_off: int, line_idx: int
) -> tuple[str, str, int, int] | None:
    n = len(text)
    pos = start_off
    spaces = 0
    while pos < n and spaces < 3 and text[pos] == " ":
        pos += 1
        spaces += 1
    if pos >= n or text[pos] != "[":
        return None
    label_start = pos
    label_end = _scan_ref_label(text, label_start, n)
    if label_end is None:
        return None
    raw_label = text[label_start + 1 : label_end - 1]
    if not raw_label.strip():
        return None
    pos = label_end
    if pos >= n or text[pos] != ":":
        return None
    pos += 1
    while pos < n and text[pos] in (" ", "\t"):
        pos += 1
    if pos < n and text[pos] == "\n":
        pos += 1
        while pos < n and text[pos] in (" ", "\t"):
            pos += 1
    if pos >= n or text[pos] == "\n":
        return None

    dest_res = _scan_link_destination(text, pos, n)
    if dest_res is None:
        return None
    dest, pos = dest_res

    ws_start = pos
    while pos < n and text[pos] in (" ", "\t"):
        pos += 1
    had_ws = pos > ws_start

    if pos < n and text[pos] != "\n":
        if not had_ws:
            return None
        title_end = _scan_link_title(text, pos, n)
        if title_end is None:
            return None
        tail = title_end
        while tail < n and text[tail] in (" ", "\t"):
            tail += 1
        if tail < n and text[tail] != "\n":
            return None
        next_line = line_idx + text.count("\n", start_off, tail) + 1
        next_off = tail + 1 if tail < n else n
        return _normalize_link_label(raw_label), dest, next_off, next_line

    dest_next_line = line_idx + text.count("\n", start_off, pos) + 1
    dest_next_off = pos + 1 if pos < n else n
    if pos < n and text[pos] == "\n":
        title_start = pos + 1
        while title_start < n and text[title_start] in (" ", "\t"):
            title_start += 1
        if title_start < n and text[title_start] in ('"', "'", "("):
            title_end = _scan_link_title(text, title_start, n)
            if title_end is not None:
                tail = title_end
                while tail < n and text[tail] in (" ", "\t"):
                    tail += 1
                if tail == n or text[tail] == "\n":
                    next_line = line_idx + text.count("\n", start_off, tail) + 1
                    next_off = tail + 1 if tail < n else n
                    return _normalize_link_label(raw_label), dest, next_off, next_line
    return _normalize_link_label(raw_label), dest, dest_next_off, dest_next_line


def _consume_link_ref_defs(
    para_lines: list[tuple[int, int, int, str]], link_defs: dict[str, str]
) -> list[tuple[int, int, int, str]]:
    """Strip leading CommonMark link reference definitions from a paragraph block."""
    if not para_lines:
        return []
    text = "\n".join(line_text for _, _, _, line_text in para_lines)
    off = 0
    idx = 0
    while idx < len(para_lines):
        parsed = _parse_single_link_ref_def(text, off, idx)
        if parsed is None:
            break
        key, dest, next_off, next_idx = parsed
        link_defs.setdefault(key, dest)
        off = next_off
        idx = next_idx
    return para_lines[idx:]


def _is_table_terminator(rem: str, col: int) -> bool:
    return (
        bool(THEMATIC_BREAK.match(rem))
        or bool(ATX_HEADING.match(rem))
        or _match_blockquote(rem, col) is not None
        or _match_fence_open(rem, col) is not None
        or _html_block_type(rem, allow_type7=True) is not None
        or _match_list_item(rem, col) is not None
    )


def _is_setext_underline(rem: str, col: int) -> bool:
    ws = _leading_ws_width(rem, col)
    if ws > 3:
        return False
    after, _ = _strip_cols(rem, ws, col)
    return bool(SETEXT_UNDERLINE.match(after))


def _is_gfm_table_start(containers: list[_Container], rem: str, col: int, next_line: str) -> bool:
    if _leading_ws_width(rem, col) > 3:
        return False
    next_matched, next_rem, next_col = _match_containers(containers, next_line)
    if next_matched != len(containers) or _leading_ws_width(next_rem, next_col) > 3:
        return False
    if _is_setext_underline(next_rem, next_col):
        return False
    return (
        bool(GFM_TABLE_DELIM.match(next_rem))
        and _gfm_table_cell_count(rem) > 0
        and _gfm_table_cell_count(rem) == _gfm_table_cell_count(next_rem)
    )


def _interrupts_paragraph(
    containers: list[_Container],
    matched: int,
    rem: str,
    col: int,
    next_line: str | None,
) -> bool:
    if THEMATIC_BREAK.match(rem) or ATX_HEADING.match(rem):
        return True
    if _match_blockquote(rem, col) is not None or _match_fence_open(rem, col) is not None:
        return True
    if _html_block_type(rem, allow_type7=False) is not None:
        return True
    li = _match_list_item(rem, col)
    if li is not None:
        _, has_content, is_bullet, order_num, _, _ = li
        if matched < len(containers) and containers[matched].kind == "list_item":
            return True
        if has_content and (is_bullet or order_num == 1):
            return True
    if matched == len(containers) and next_line is not None and _is_gfm_table_start(containers, rem, col, next_line):
        return True
    return False


def _parse_markdown(text: str) -> ParsedMarkdown:
    """Parse Markdown into blocks, link reference definitions, fence mask, and directives in one pass."""
    line_spans: list[tuple[int, int, str]] = []
    pos = 0
    for line in text.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        line_spans.append((pos, pos + len(content), content))
        pos += len(line)
    total = len(line_spans)
    if not total:
        return ParsedMarkdown([], {}, [], [])

    out: list[MarkdownBlock] = []
    link_defs: dict[str, str] = {}
    fenced: list[bool] = [False] * total
    directives: list[set[str]] = [_parse_directives(content) for _, _, content in line_spans]

    containers: list[_Container] = []
    leaf: str | None = None
    para_lines: list[tuple[int, int, int, str]] = []
    fence_char = ""
    fence_len = 0
    fence_start = 0
    fence_end = 0
    fence_directives: set[str] = set()
    html_type = 0
    html_start = 0
    html_end = 0
    pending_directives: set[str] = set()
    pending_directives_depth = 0

    def emit_lines_block(remaining: list[tuple[int, int, int, str]], kind: str) -> None:
        block_starts: list[int] = []
        block_indices: list[int] = []
        parts: list[str] = []
        off = 0
        for lidx, _, _, text_line in remaining:
            block_starts.append(off)
            block_indices.append(lidx)
            parts.append(text_line)
            off += len(text_line) + 1
        out.append(
            MarkdownBlock(
                remaining[0][1],
                remaining[-1][2],
                kind,
                "\n".join(parts),
                tuple(block_starts),
                tuple(block_indices),
            )
        )

    def close_leaf() -> None:
        nonlocal leaf, fence_directives
        if leaf == "paragraph":
            remaining = _consume_link_ref_defs(para_lines, link_defs)
            if remaining:
                emit_lines_block(remaining, "paragraph")
            para_lines.clear()
        elif leaf == "fence":
            out.append(MarkdownBlock(fence_start, fence_end, "fence"))
            fence_directives = set()
        elif leaf == "html":
            out.append(MarkdownBlock(html_start, html_end, "html"))
        leaf = None

    idx = 0
    while idx < total:
        ls, le, content = line_spans[idx]
        line_dirs = directives[idx]
        matched, rem, col = _match_containers(containers, content)

        if leaf == "fence":
            if matched == len(containers):
                fenced[idx] = True
                directives[idx] = fence_directives | line_dirs
                fence_end = le
                if _is_fence_close(rem, col, fence_char, fence_len):
                    close_leaf()
                idx += 1
                continue
            close_leaf()
            del containers[matched:]
            pending_directives.clear()
        elif leaf == "html":
            if matched == len(containers):
                if html_type in (6, 7) and rem.strip() == "":
                    close_leaf()
                    pending_directives.clear()
                    idx += 1
                    continue
                html_end = le
                if html_type in (1, 2, 3, 4, 5) and _html_block_ends(html_type, rem):
                    close_leaf()
                idx += 1
                continue
            close_leaf()
            del containers[matched:]
            pending_directives.clear()
        elif leaf == "table":
            if matched == len(containers):
                if rem.strip() == "":
                    close_leaf()
                    pending_directives.clear()
                    idx += 1
                    continue
                if not _is_table_terminator(rem, col):
                    out.append(MarkdownBlock(ls, le, "table_row"))
                    idx += 1
                    continue
                close_leaf()
                pending_directives.clear()
            else:
                close_leaf()
                del containers[matched:]
                pending_directives.clear()

        if rem.strip() == "":
            close_leaf()
            del containers[matched:]
            pending_directives.clear()
            idx += 1
            continue

        next_line = line_spans[idx + 1][2] if idx + 1 < total else None
        if leaf == "paragraph":
            if matched == len(containers) and _is_setext_underline(rem, col):
                remaining = _consume_link_ref_defs(para_lines, link_defs)
                para_lines.clear()
                leaf = None
                pending_directives.clear()
                if remaining:
                    emit_lines_block(remaining, "heading")
                    idx += 1
                    continue
            elif not _interrupts_paragraph(containers, matched, rem, col, next_line):
                para_lines.append((idx, ls, le, rem))
                idx += 1
                continue
            else:
                close_leaf()
                del containers[matched:]
        elif matched < len(containers):
            del containers[matched:]
            pending_directives.clear()

        while True:
            if rem.strip() == "":
                break
            if containers:
                containers[-1].empty = False

            if THEMATIC_BREAK.match(rem):
                pending_directives.clear()
                out.append(MarkdownBlock(ls, le, "thematic_break"))
                break

            bq = _match_blockquote(rem, col)
            if bq is not None:
                pending_directives.clear()
                containers.append(_Container("blockquote"))
                rem, col = bq
                continue

            li = _match_list_item(rem, col)
            if li is not None:
                pending_directives.clear()
                rel_indent, has_content, _, _, next_rem, next_col = li
                containers.append(_Container("list_item", indent=rel_indent, empty=not has_content))
                rem, col = next_rem, next_col
                continue

            fence_open = _match_fence_open(rem, col)
            if fence_open is not None:
                fence_char, fence_len = fence_open
                if pending_directives_depth != len(containers):
                    pending_directives.clear()
                fence_directives = set(pending_directives) | line_dirs
                pending_directives.clear()
                fenced[idx] = True
                directives[idx] = set(fence_directives)
                leaf = "fence"
                fence_start = ls
                fence_end = le
                break

            if ATX_HEADING.match(rem):
                pending_directives.clear()
                out.append(MarkdownBlock(ls, le, "heading"))
                break

            h_type = _html_block_type(rem, allow_type7=True)
            if h_type is not None:
                if h_type in (1, 2, 3, 4, 5) and _html_block_ends(h_type, rem):
                    out.append(MarkdownBlock(ls, le, "html"))
                    stripped_rem = rem.strip()
                    if h_type == 2 and stripped_rem.startswith("<!--") and stripped_rem.endswith("-->"):
                        if line_dirs:
                            if pending_directives_depth != len(containers):
                                pending_directives.clear()
                            pending_directives.update(line_dirs)
                            pending_directives_depth = len(containers)
                        else:
                            pending_directives.clear()
                    else:
                        pending_directives.clear()
                else:
                    pending_directives.clear()
                    leaf = "html"
                    html_type = h_type
                    html_start = ls
                    html_end = le
                break

            if next_line is not None and _is_gfm_table_start(containers, rem, col, next_line):
                pending_directives.clear()
                out.append(MarkdownBlock(ls, le, "table_row"))
                out.append(MarkdownBlock(line_spans[idx + 1][0], line_spans[idx + 1][1], "table_row"))
                leaf = "table"
                idx += 1
                break

            pending_directives.clear()
            leaf = "paragraph"
            para_lines.append((idx, ls, le, rem))
            break

        idx += 1

    close_leaf()
    return ParsedMarkdown(out, link_defs, fenced, directives)


def _normalize_link_label(label: str) -> str:
    return re.sub(r"[ \t\r\n]+", " ", label.strip()).casefold()


def _scan_inline_link_tail(text: str, pos: int) -> tuple[str, int] | None:
    n = len(text)
    if pos >= n or text[pos] != "(":
        return None
    i = pos + 1
    while i < n and text[i] in (" ", "\t", "\r", "\n"):
        i += 1
    if i < n and text[i] == ")":
        return "", i + 1
    dest_res = _scan_link_destination(text, i, n)
    if dest_res is None:
        return None
    dest, i = dest_res
    ws_start = i
    while i < n and text[i] in (" ", "\t", "\r", "\n"):
        i += 1
    had_ws = i > ws_start
    if i < n and text[i] == ")":
        return dest, i + 1
    if not had_ws or i >= n:
        return None
    title_end = _scan_link_title(text, i, n)
    if title_end is None:
        return None
    i = title_end
    while i < n and text[i] in (" ", "\t", "\r", "\n"):
        i += 1
    if i >= n or text[i] != ")":
        return None
    return dest, i + 1


@dataclass(frozen=True)
class _MdLink:
    start: int
    end: int
    label_start: int
    label_end: int
    dest: str


@dataclass(frozen=True)
class _BookRsRef:
    start: int
    end: int
    shown: str
    cands: list[str]
    settled: str | None
    provider_path: str | None = None
    provider_valid: bool = False


@dataclass
class _BracketOpener:
    pos: int
    label_start: int
    is_image: bool
    active: bool = True
    has_nested: bool = False


def _scan_link_tail(
    block: str,
    label_start: int,
    close_bracket: int,
    link_defs: dict[str, str],
    *,
    allow_shortcut: bool = True,
) -> tuple[str, int] | None:
    n = len(block)
    if close_bracket >= n or block[close_bracket] != "]":
        return None
    after = close_bracket + 1
    if after < n and block[after] == "(":
        inline = _scan_inline_link_tail(block, after)
        if inline is not None:
            return inline
    if after < n and block[after] == "[":
        ref_end = _scan_ref_label(block, after, n)
        if ref_end is not None:
            raw_ref = block[after + 1 : ref_end - 1].strip()
            if raw_ref:
                dest = link_defs.get(_normalize_link_label(raw_ref))
                return (dest, ref_end) if dest is not None else None
            if allow_shortcut and link_defs and close_bracket - label_start <= 999:
                dest = link_defs.get(_normalize_link_label(block[label_start:close_bracket]))
                return (dest, ref_end) if dest is not None else None
            return None
    if not allow_shortcut or not link_defs or close_bracket - label_start > 999:
        return None
    dest = link_defs.get(_normalize_link_label(block[label_start:close_bracket]))
    return (dest, after) if dest is not None else None


def _index_backtick_runs(text: str) -> dict[int, list[int]]:
    runs: dict[int, list[int]] = {}
    for m in _BACKTICK_RUN.finditer(text):
        runs.setdefault(m.end() - m.start(), []).append(m.start())
    return runs


def _skip_code_span(
    text: str,
    pos: int,
    runs_by_len: dict[int, list[int]],
    cursors: dict[int, int],
) -> int:
    n = len(text)
    ticks = 0
    while pos + ticks < n and text[pos + ticks] == "`":
        ticks += 1
    after_open = pos + ticks
    positions = runs_by_len.get(ticks)
    if not positions:
        return after_open
    idx = cursors.get(ticks, 0)
    while idx < len(positions) and positions[idx] < after_open:
        idx += 1
    cursors[ticks] = idx
    return positions[idx] + ticks if idx < len(positions) else after_open


def _iter_md_links(block: str, link_defs: dict[str, str]) -> list[_MdLink]:
    links: list[_MdLink] = []
    stack: list[_BracketOpener] = []
    active_links: list[_BracketOpener] = []
    runs_by_len = _index_backtick_runs(block) if "`" in block else {}
    run_cursors: dict[int, int] = {}
    n = len(block)
    i = 0
    while i < n:
        ch = block[i]
        if ch == "\\" and i + 1 < n and block[i + 1] in _ASCII_PUNCT:
            i += 2
            continue
        if ch == "`":
            i = _skip_code_span(block, i, runs_by_len, run_cursors)
            continue
        if ch == "!" and i + 1 < n and block[i + 1] == "[":
            if stack:
                stack[-1].has_nested = True
            stack.append(_BracketOpener(i, i + 2, is_image=True))
            i += 2
            continue
        if ch == "[":
            if stack:
                stack[-1].has_nested = True
            opener = _BracketOpener(i, i + 1, is_image=False)
            stack.append(opener)
            active_links.append(opener)
            i += 1
            continue
        if ch == "]" and stack:
            opener = stack.pop()
            was_active = opener.active
            if not opener.is_image and was_active:
                active_links.pop()
            if was_active:
                tail = _scan_link_tail(
                    block,
                    opener.label_start,
                    i,
                    link_defs,
                    allow_shortcut=not opener.has_nested,
                )
                if tail is not None:
                    dest, end_idx = tail
                    if not opener.is_image:
                        links.append(_MdLink(opener.pos, end_idx, opener.label_start, i, dest))
                        for prev in active_links:
                            prev.active = False
                        active_links.clear()
                    i = end_idx
                    continue
            i += 1
            continue
        i += 1
    return links


def _find_containing_link(md_links: Sequence[_MdLink], start: int, end: int) -> _MdLink | None:
    if not md_links:
        return None
    idx = bisect.bisect_right(md_links, start, key=lambda lnk: lnk.label_start) - 1
    if idx >= 0:
        lnk = md_links[idx]
        if lnk.label_start <= start and end <= lnk.label_end:
            return lnk
    return None


def _resolve_local_rs_link(dest: str, doc_path: str) -> tuple[str, str | None] | None:
    """If `dest` targets a local `.rs` file, return (dest, normalized_repo_path_or_None)."""
    if not dest or dest.startswith("#") or URL_SCHEME.match(dest):
        return None
    path_part = dest.split("#", 1)[0].split("?", 1)[0]
    decoded_part = unquote(path_part)
    if not decoded_part.endswith(".rs"):
        return None
    if "%" in path_part or decoded_part != path_part or path_part.startswith("/"):
        return dest, None
    parts = list(PurePosixPath(doc_path).parent.parts)
    for seg in PurePosixPath(path_part).parts:
        if seg in ("", "."):
            continue
        if seg == "..":
            if not parts:
                return dest, None
            parts.pop()
        else:
            parts.append(seg)
    return dest, "/".join(parts)


@dataclass(frozen=True)
class _ProviderRsLink:
    rev: str
    rel_path: str
    has_query: bool
    fragment: str | None
    canonical_url: bool = True
    malformed_url: bool = False


def _normalize_provider_host(raw_host: str) -> str:
    decoded_host = unquote(raw_host)
    normalized = unicodedata.normalize("NFKC", decoded_host)
    try:
        return normalized.encode("idna").decode("ascii").lower()
    except UnicodeError:
        return decoded_host.lower()


def _parse_provider_rs_link(dest: str) -> _ProviderRsLink | None:
    before_hash, has_hash, raw_fragment = dest.partition("#")
    malformed_url = False
    try:
        parsed = urlsplit(before_hash)
    except ValueError:
        m = re.match(r"^https?://([^/?#]+)(/[^#]*)$", before_hash, re.I)
        if not m:
            return None
        host_part = m.group(1).rsplit("@", 1)[-1]
        host = _normalize_provider_host(re.split(r"[:\[\]]", host_part, maxsplit=1)[0])
        if host not in ("github.com", "www.github.com"):
            return None
        raw_path, has_q, _ = m.group(2).partition("?")
        has_query = bool(has_q)
        malformed_url = True
    else:
        scheme = parsed.scheme.lower()
        if scheme not in ("http", "https"):
            return None
        host = _normalize_provider_host(parsed.hostname or "")
        if host not in ("github.com", "www.github.com"):
            return None
        if "@" in parsed.netloc or parsed.netloc.endswith(":"):
            malformed_url = True
        try:
            port = parsed.port
        except ValueError:
            port = None
            malformed_url = True
        else:
            expected_port = 443 if scheme == "https" else 80
            if port is not None and port != expected_port:
                return None
        raw_path = parsed.path
        has_query = bool(parsed.query) or "?" in before_hash

    decoded_path = unquote(raw_path)
    norm_path = posixpath.normpath(decoded_path) if decoded_path else ""
    if not norm_path.lower().startswith("/a16z/jolt/blob/"):
        return None
    norm_rest = norm_path[len("/a16z/jolt/blob/") :]
    if not norm_rest.endswith(".rs"):
        return None
    rev, has_slash, rel_path = norm_rest.partition("/")
    if not has_slash:
        rev, rel_path = "", norm_rest
    canonical_url = (
        not malformed_url
        and before_hash.startswith(PROVIDER_BLOB_PREFIX)
        and "%" not in raw_path
        and raw_path == decoded_path
        and decoded_path == norm_path
    )
    return _ProviderRsLink(
        rev=rev,
        rel_path=rel_path,
        has_query=has_query,
        fragment=raw_fragment if has_hash else None,
        canonical_url=canonical_url,
        malformed_url=malformed_url,
    )


def _parse_ascii_pos_int(raw: str) -> int | None:
    if not raw or len(raw) > _MAX_LINE_DIGITS or not raw.isascii() or not raw.isdigit():
        return None
    value = int(raw)
    return value if value >= 1 else None


def _is_clean_rel_path(rel_path: str) -> bool:
    if not rel_path or rel_path.startswith("/") or "//" in rel_path or any(ch.isspace() for ch in rel_path):
        return False
    return all(seg not in ("", ".", "..") for seg in rel_path.split("/"))


def _load_locked_jolt_revision(root: Path) -> str | None:
    manifest = root / "Cargo.toml"
    if not (root / "Cargo.lock").is_file():
        return None
    try:
        return locked_jolt.locked_revision(manifest)
    except (OSError, ValueError):
        return None


def _find_locked_jolt_checkout(root: Path) -> Path | None:
    manifest = root / "Cargo.toml"
    if not (root / "Cargo.lock").is_file():
        return None
    try:
        return locked_jolt.checkout(manifest)
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None


class DocCitationChecker:
    def __init__(
        self,
        root: Path,
        rust_files: list[str] | None = None,
        *,
        provider_revision: str | None = None,
        provider_root: Path | None = None,
    ) -> None:
        self.root = root
        self.rust_files = rust_files if rust_files is not None else list_rust_files(root)
        self.rust_set = set(self.rust_files)
        self.by_name: dict[str, list[str]] = {}
        for path in self.rust_files:
            self.by_name.setdefault(path.rsplit("/", 1)[-1], []).append(path)
        self.directories = {f.rsplit("/", 1)[0] + "/" for f in self.rust_files if "/" in f}
        self.top_dirs = {f.split("/", 1)[0] for f in self.rust_files if "/" in f}
        self.crate_names = {
            f.split("/", 2)[1] for f in self.rust_files if f.startswith("crates/") and f.count("/") >= 2
        }
        self.provider_revision = (
            provider_revision if provider_revision is not None else _load_locked_jolt_revision(root)
        )
        self.provider_root = (
            provider_root
            if provider_root is not None
            else (_find_locked_jolt_checkout(root) if self.provider_revision else None)
        )
        self._item_cache: dict[str, list[RustItem]] = {}
        self._text_cache: dict[str, str] = {}
        self._provider_item_cache: dict[str, list[RustItem]] = {}
        self._provider_text_cache: dict[str, str] = {}
        self._symbol_exists_cache: dict[tuple[str | None, str], bool] = {}
        self.violations: list[Violation] = []
        self.verified_symbols: list[str] = []
        self.external_symbols: list[str] = []
        self.files_scanned = 0

    def _read_rust(self, rel_path: str) -> str:
        if rel_path not in self._text_cache:
            self._text_cache[rel_path] = (self.root / rel_path).read_text(
                encoding="utf-8", errors="replace"
            )
        return self._text_cache[rel_path]

    def items_of(self, rel_path: str) -> list[RustItem]:
        if rel_path not in self._item_cache:
            self._item_cache[rel_path] = extract_rust_items(self._read_rust(rel_path))
        return self._item_cache[rel_path]

    def _read_provider_rust(self, rel_path: str) -> str:
        assert self.provider_root is not None
        if rel_path not in self._provider_text_cache:
            self._provider_text_cache[rel_path] = (self.provider_root / rel_path).read_text(
                encoding="utf-8", errors="replace"
            )
        return self._provider_text_cache[rel_path]

    def provider_items_of(self, rel_path: str) -> list[RustItem]:
        if rel_path not in self._provider_item_cache:
            self._provider_item_cache[rel_path] = extract_rust_items(self._read_provider_rust(rel_path))
        return self._provider_item_cache[rel_path]

    def symbol_exists_in_repo(
        self,
        sym: str,
        anchors: list[str] | None = None,
        *,
        kind: str | None = None,
        paired_files: list[str] | None = None,
    ) -> bool:
        if paired_files is not None:
            return any(
                path in self.rust_set and bool(find_item(self.items_of(path), sym, kind=kind))
                for path in paired_files
            )
        for anchor in reversed(anchors or []):
            if anchor in self.rust_set and find_item(self.items_of(anchor), sym, kind=kind):
                return True
        cache_key = (kind, sym)
        cached = self._symbol_exists_cache.get(cache_key)
        if cached is not None:
            return cached
        for path in self.rust_files:
            if sym in self._read_rust(path) and find_item(self.items_of(path), sym, kind=kind):
                self._symbol_exists_cache[cache_key] = True
                return True
        self._symbol_exists_cache[cache_key] = False
        return False

    def normalize_path(self, raw_path: str, doc_path: str) -> str:
        if raw_path.startswith("../") or raw_path.startswith("./"):
            doc_dir = PurePosixPath(doc_path).parent
            parts: list[str] = list(doc_dir.parts)
            for seg in PurePosixPath(raw_path).parts:
                if seg == "..":
                    if parts:
                        parts.pop()
                elif seg != ".":
                    parts.append(seg)
            return "/".join(parts)
        return raw_path

    def is_local_path(self, raw_path: str) -> bool:
        if raw_path.startswith(("crates/", "../", "./")):
            return True
        if any(raw_path.startswith(short) for short, _ in SHORTHAND_PREFIXES):
            return True
        if "/" in raw_path:
            head = raw_path.split("/", 1)[0]
            if head in self.top_dirs or head in self.crate_names:
                return True
        return False

    def candidates(self, raw_path: str, doc_path: str) -> list[str]:
        norm = self.normalize_path(raw_path, doc_path)
        if norm in self.rust_set:
            return [norm]
        for short, target in SHORTHAND_PREFIXES:
            if norm.startswith(short):
                cand = target + norm[len(short):]
                return [cand] if cand in self.rust_set else []
        if norm.startswith("crates/"):
            return []
        found: list[str] = []
        seen: set[str] = set()
        for prefix in DEFAULT_SEARCH_PREFIXES:
            cand = prefix + norm
            if cand in self.rust_set and cand not in seen:
                found.append(cand)
                seen.add(cand)
        for path in self.by_name.get(norm.rsplit("/", 1)[-1], []):
            if (path == norm or path.endswith("/" + norm)) and path not in seen:
                found.append(path)
                seen.add(path)
        return found

    def settle(self, raw_path: str, doc_path: str, cands: list[str], anchors: list[str]) -> str | None:
        norm = self.normalize_path(raw_path, doc_path)
        for anchor in reversed(anchors):
            if anchor in cands:
                return anchor
            if "/" in anchor:
                directory = anchor if anchor.endswith("/") else anchor.rsplit("/", 1)[0] + "/"
                hits = [c for c in cands if c == directory + norm or c.endswith("/" + directory + norm)]
                if len(hits) == 1:
                    return hits[0]
        for anchor in reversed(anchors):
            if anchor.startswith("crates/"):
                crate = "/".join(anchor.split("/")[:2]) + "/"
                narrowed = [c for c in cands if c.startswith(crate)]
                if len(narrowed) == 1:
                    return narrowed[0]
        return None

    def is_external(self, raw_path: str, line_directives: set[str]) -> bool:
        if self.is_local_path(raw_path):
            return False
        return bool(EXTERNAL_CRATE_PREFIX.match(raw_path)) or DIRECTIVE_ALLOW_EXTERNAL in line_directives

    def scan_file(self, doc_path: str) -> None:
        text = (self.root / doc_path).read_text(encoding="utf-8", errors="replace")
        self.scan_text(doc_path, text)

    def scan_text(self, doc_path: str, text: str) -> None:
        self.files_scanned += 1
        lines = text.splitlines()
        parsed = _parse_markdown(text)
        fenced = parsed.fenced
        directives = parsed.directives
        starts = [0] + [m.end() for m in re.finditer("\n", text)]
        is_book = doc_path.startswith("docs/book/")

        for idx, line in enumerate(lines):
            lineno = idx + 1
            line_dirs = directives[idx]
            exempt_line_cite = DIRECTIVE_ALLOW_EXAMPLE in line_dirs or (
                fenced[idx] and DIRECTIVE_IGNORE_FENCED in line_dirs
            )
            if not exempt_line_cite:
                for m in LINE_CITE.finditer(line):
                    self.violations.append(
                        Violation(
                            doc_path,
                            lineno,
                            "line-citation",
                            f"`{m.group(0)}` uses line numbers; cite a symbol (`path.rs::Item`) or file path instead",
                        )
                    )
            if DIRECTIVE_ALLOW_EXAMPLE_PATH not in line_dirs:
                for m in HOME_PATH.finditer(line):
                    self.violations.append(
                        Violation(
                            doc_path,
                            lineno,
                            "home-path",
                            f"absolute developer home path `{m.group(0)}` must be relative to the repository",
                        )
                    )

        has_provider_ref = any(
            _parse_provider_rs_link(dest) is not None for dest in parsed.link_defs.values()
        )
        for block_info in parsed.blocks:
            if block_info.kind == "html":
                continue
            self._scan_block(
                doc_path,
                text,
                block_info,
                starts,
                fenced,
                directives,
                is_book,
                parsed.link_defs,
                has_provider_ref,
            )

    def _line_index(self, starts: list[int], offset: int) -> int:
        return bisect.bisect_right(starts, offset) - 1

    def _validate_provider_target(
        self,
        doc_path: str,
        lineno: int,
        dest: str,
        *,
        rule: str,
        require_locked: bool,
        raw_label_path: str | None = None,
    ) -> tuple[str, bool] | None:
        parsed = _parse_provider_rs_link(dest)
        if parsed is None:
            return None
        rev = parsed.rev
        rel_path = parsed.rel_path
        if parsed.malformed_url:
            self.violations.append(
                Violation(doc_path, lineno, rule, f"`{dest}` has a malformed provider URL")
            )
            return rel_path, False
        is_sha = bool(PROVIDER_SHA.fullmatch(rev))
        if not is_sha or self.provider_revision is None or rev != self.provider_revision:
            if not require_locked:
                return None
            expected = self.provider_revision[:10] if self.provider_revision else "none"
            if not is_sha:
                ref_desc = f"`{rev}`" if rev else "missing revision"
                msg = (
                    f"`{dest}` uses non-pinned `a16z/jolt` ref ({ref_desc}), "
                    f"expected locked revision `{expected}`"
                )
            else:
                msg = (
                    f"`{dest}` pins `a16z/jolt` revision `{rev[:10]}`, "
                    f"expected locked revision `{expected}`"
                )
            self.violations.append(Violation(doc_path, lineno, rule, msg))
            return rel_path, False
        if parsed.has_query:
            self.violations.append(
                Violation(doc_path, lineno, rule, f"`{dest}` has an unsupported provider URL query")
            )
            return rel_path, False
        if not parsed.canonical_url:
            self.violations.append(
                Violation(doc_path, lineno, rule, f"`{dest}` has a non-canonical provider URL")
            )
            return rel_path, False
        line_start: int | None = None
        line_end: int | None = None
        if parsed.fragment is not None:
            frag_match = PROVIDER_LINE_FRAGMENT.fullmatch(parsed.fragment)
            if not frag_match:
                self.violations.append(
                    Violation(
                        doc_path,
                        lineno,
                        rule,
                        f"`{dest}` has an invalid line fragment `#{parsed.fragment}`",
                    )
                )
                return rel_path, False
            line_start = _parse_ascii_pos_int(frag_match.group(1))
            raw_end = frag_match.group(2)
            line_end = _parse_ascii_pos_int(raw_end) if raw_end is not None else None
            if line_start is None or (raw_end is not None and (line_end is None or line_end < line_start)):
                self.violations.append(
                    Violation(doc_path, lineno, rule, f"`{dest}` has an invalid line range")
                )
                return rel_path, False
        if not _is_clean_rel_path(rel_path):
            self.violations.append(
                Violation(doc_path, lineno, rule, f"`{dest}` has a non-canonical provider path")
            )
            return rel_path, False
        if raw_label_path is not None and rel_path != raw_label_path and not rel_path.endswith("/" + raw_label_path):
            self.violations.append(
                Violation(
                    doc_path,
                    lineno,
                    rule,
                    f"`{raw_label_path}` does not match linked provider file `{rel_path}`",
                )
            )
            return rel_path, False
        if self.provider_root is not None:
            target = self.provider_root / rel_path
            if not target.is_file():
                self.violations.append(
                    Violation(
                        doc_path,
                        lineno,
                        rule,
                        f"`{rel_path}` does not exist in locked `a16z/jolt` checkout",
                    )
                )
                return rel_path, False
            if line_start is not None:
                total_lines = len(self._read_provider_rust(rel_path).splitlines())
                max_line = line_end if line_end is not None else line_start
                if max_line > total_lines:
                    self.violations.append(
                        Violation(
                            doc_path,
                            lineno,
                            rule,
                            f"`{dest}` line {max_line} exceeds `{rel_path}` ({total_lines} lines)",
                        )
                    )
                    return rel_path, False
        return rel_path, True

    def _paired_book_files(
        self,
        doc_path: str,
        block: str,
        sym_match: re.Match[str],
        book_rs_resolved: list[_BookRsRef],
        md_links: Sequence[_MdLink],
        provider_links: dict[tuple[int, int], tuple[str, bool]],
    ) -> tuple[str, list[str], str | None, bool] | None:
        """If `sym_match` is directly paired with a `.rs` path or `.rs` link in `block`, return target info."""
        lnk = _find_containing_link(md_links, sym_match.start(), sym_match.end())
        sym_start = lnk.start if lnk is not None else sym_match.start()
        sym_end = lnk.end if lnk is not None else sym_match.end()
        if lnk is not None:
            local_target = _resolve_local_rs_link(lnk.dest, doc_path)
            if local_target is not None:
                dest_shown, resolved = local_target
                return (
                    dest_shown,
                    ([resolved] if resolved is not None and resolved in self.rust_set else []),
                    None,
                    False,
                )
            provider = provider_links.get((lnk.start, lnk.end))
            if provider is not None:
                rel_path, valid = provider
                return rel_path, [], rel_path, valid
        # Prefer an immediately following `.rs` path, e.g. `` `enum Named` in `rows.rs` `` or `` `struct Codec` (`arith/codec.rs`) ``.
        for ref in book_rs_resolved:
            if ref.start >= sym_end:
                between = block[sym_end : ref.start]
                if BOOK_PAIR_AFTER.fullmatch(between):
                    return ref.shown, ([ref.settled] if ref.settled else ref.cands), ref.provider_path, ref.provider_valid
                break
        # Otherwise check an immediately preceding `.rs` path, e.g. `` `format.rs` defines `fn read_epoch` ``.
        for ref in reversed(book_rs_resolved):
            if ref.end <= sym_start:
                between = block[ref.end : sym_start]
                if BOOK_PAIR_BEFORE.fullmatch(between):
                    return ref.shown, ([ref.settled] if ref.settled else ref.cands), ref.provider_path, ref.provider_valid
                break
        return None

    def _check_local_book_link(
        self,
        doc_path: str,
        lineno: int,
        link_dest: str | None,
        anchors: list[str],
    ) -> tuple[str, list[str], str | None] | None:
        local_target = _resolve_local_rs_link(link_dest, doc_path) if link_dest else None
        if local_target is None:
            return None
        shown_target, resolved = local_target
        if resolved is not None and resolved in self.rust_set:
            anchors.append(resolved)
            return shown_target, [resolved], resolved
        self.violations.append(
            Violation(
                doc_path,
                lineno,
                "book-path",
                f"`{shown_target}` does not resolve to any tracked `.rs` file",
            )
        )
        return shown_target, [], None

    def _scan_block(
        self,
        doc_path: str,
        text: str,
        block_info: MarkdownBlock,
        starts: list[int],
        fenced: list[bool],
        directives: list[set[str]],
        is_book: bool,
        link_defs: dict[str, str],
        has_provider_ref: bool = False,
    ) -> None:
        block = (
            block_info.text
            if block_info.text is not None
            else text[block_info.start : block_info.end]
        )
        events: list[tuple[int, str, re.Match[str] | _MdLink]] = []
        for m in DIRECTORY.finditer(block):
            events.append((m.start(), "dir", m))
        for m in ITEM_CITE.finditer(block):
            events.append((m.start(), "item", m))
        for m in INCOMPLETE_ITEM_CITE.finditer(block):
            events.append((m.start(), "incomplete_item", m))
        for m in ANY_RS.finditer(block):
            events.append((m.start(), "rs", m))
        for m in BARE_LINES.finditer(block):
            events.append((m.start(), "bare", m))
        book_rs_link_spans: set[tuple[int, int]] = set()
        book_sym_link_spans: set[tuple[int, int]] = set()
        md_links: list[_MdLink] = []
        provider_links: dict[tuple[int, int], tuple[str, bool]] = {}
        if is_book:
            md_links = _iter_md_links(block, link_defs)
            for m in BACKTICK_RS.finditer(block):
                events.append((m.start(), "book_rs", m))
                lnk = _find_containing_link(md_links, m.start(), m.end())
                if lnk is not None:
                    book_rs_link_spans.add((lnk.start, lnk.end))
            for m in BOOK_KW_SYMBOL.finditer(block):
                events.append((m.start(), "book_sym", m))
                lnk = _find_containing_link(md_links, m.start(), m.end())
                if lnk is not None:
                    book_sym_link_spans.add((lnk.start, lnk.end))
            for lnk in md_links:
                if (lnk.start, lnk.end) not in book_rs_link_spans:
                    events.append((lnk.start, "book_link", lnk))
        elif "[" in block and ("(" in block or has_provider_ref):
            for lnk in _iter_md_links(block, link_defs):
                if _parse_provider_rs_link(lnk.dest) is not None:
                    events.append((lnk.start, "provider_link", lnk))

        item_starts = {pos for pos, kind, _ in events if kind in ("item", "incomplete_item")}
        events = [e for e in events if not (e[1] == "rs" and e[0] in item_starts)]
        events.sort(key=lambda e: (e[0], 0 if e[1] in ("dir", "rs", "book_rs", "book_link") else 1))

        anchors: list[str] = []
        saw_rs = False
        book_rs_resolved: list[_BookRsRef] = []
        deferred_book_syms: list[tuple[int, re.Match[str], list[str]]] = []

        for pos, kind, payload in events:
            if block_info.text is not None:
                lidx = block_info.line_indices[bisect.bisect_right(block_info.line_starts, pos) - 1]
            else:
                lidx = self._line_index(starts, block_info.start + pos)
            lineno = lidx + 1
            in_fence = lidx < len(fenced) and fenced[lidx]
            line_dirs = directives[lidx] if lidx < len(directives) else set()

            if in_fence:
                if kind not in ("item", "incomplete_item"):
                    continue
                if DIRECTIVE_IGNORE_FENCED in line_dirs or DIRECTIVE_ALLOW_EXAMPLE in line_dirs:
                    continue

            if kind == "provider_link":
                assert isinstance(payload, _MdLink)
                self._validate_provider_target(
                    doc_path, lineno, payload.dest, rule="symbol-citation", require_locked=False
                )
                continue

            if kind == "book_link":
                assert isinstance(payload, _MdLink)
                linked = self._check_local_book_link(doc_path, lineno, payload.dest, anchors)
                if linked is not None:
                    if (payload.start, payload.end) not in book_sym_link_spans:
                        shown_target, cands, settled = linked
                        book_rs_resolved.append(
                            _BookRsRef(payload.start, payload.end, shown_target, cands, settled)
                        )
                    continue
                provider = self._validate_provider_target(
                    doc_path, lineno, payload.dest, rule="book-path", require_locked=True
                )
                if provider is not None:
                    rel_path, valid = provider
                    provider_links[(payload.start, payload.end)] = (rel_path, valid)
                    if (payload.start, payload.end) not in book_sym_link_spans:
                        book_rs_resolved.append(
                            _BookRsRef(
                                payload.start,
                                payload.end,
                                rel_path,
                                [],
                                None,
                                provider_path=rel_path,
                                provider_valid=valid,
                            )
                        )
                continue

            assert isinstance(payload, re.Match)
            m = payload

            if kind == "dir":
                directory = m.group(1) if m.group(1).endswith("/") else m.group(1) + "/"
                if any(d == directory or d.endswith("/" + directory) for d in self.directories):
                    anchors.append(directory)
                continue

            if kind == "bare":
                if saw_rs and DIRECTIVE_ALLOW_EXAMPLE not in line_dirs:
                    self.violations.append(
                        Violation(
                            doc_path,
                            lineno,
                            "line-citation",
                            f"bare line citation `{m.group(0)}` after a `.rs` path; cite a symbol instead",
                        )
                    )
                continue

            if kind == "rs":
                saw_rs = True
                cands = self.candidates(m.group(1), doc_path)
                if len(cands) == 1:
                    anchors.append(cands[0])
                elif cands:
                    settled = self.settle(m.group(1), doc_path, cands, anchors)
                    if settled:
                        anchors.append(settled)
                continue

            if kind == "book_rs":
                raw_path = m.group(1)
                lnk = _find_containing_link(md_links, m.start(), m.end())
                outer_start = lnk.start if lnk is not None else m.start()
                outer_end = lnk.end if lnk is not None else m.end()
                link_dest = lnk.dest if lnk is not None else None
                linked = self._check_local_book_link(doc_path, lineno, link_dest, anchors)
                if linked is not None:
                    shown_target, cands, settled = linked
                    book_rs_resolved.append(_BookRsRef(outer_start, outer_end, shown_target, cands, settled))
                    continue
                if link_dest is not None:
                    provider = self._validate_provider_target(
                        doc_path,
                        lineno,
                        link_dest,
                        rule="book-path",
                        require_locked=True,
                        raw_label_path=raw_path,
                    )
                    if provider is not None:
                        rel_path, valid = provider
                        assert lnk is not None
                        provider_links[(lnk.start, lnk.end)] = (rel_path, valid)
                        book_rs_resolved.append(
                            _BookRsRef(
                                outer_start,
                                outer_end,
                                rel_path,
                                [],
                                None,
                                provider_path=rel_path,
                                provider_valid=valid,
                            )
                        )
                        continue
                cands = self.candidates(raw_path, doc_path)
                settled = None
                if not cands:
                    self.violations.append(
                        Violation(
                            doc_path,
                            lineno,
                            "book-path",
                            f"`{raw_path}` does not resolve to any tracked `.rs` file",
                        )
                    )
                elif len(cands) == 1:
                    settled = cands[0]
                    anchors.append(settled)
                else:
                    settled = self.settle(raw_path, doc_path, cands, anchors)
                    if settled:
                        anchors.append(settled)
                book_rs_resolved.append(_BookRsRef(outer_start, outer_end, raw_path, cands, settled))
                continue

            if kind == "book_sym":
                deferred_book_syms.append((lineno, m, list(anchors)))
                continue

            if kind == "incomplete_item":
                saw_rs = True
                if DIRECTIVE_ALLOW_EXAMPLE not in line_dirs:
                    self.violations.append(
                        Violation(
                            doc_path,
                            lineno,
                            "symbol-citation",
                            f"incomplete item citation `{m.group(0)}`; name a Rust item after `::`",
                        )
                    )
                continue

            saw_rs = True
            if DIRECTIVE_ALLOW_EXAMPLE in line_dirs:
                continue
            raw_path = m.group(1)
            item_name = m.group(2)[2:]
            shown = m.group(0)
            next_ch = block[m.end() : m.end() + 1]
            if next_ch in (":", "#") or is_rust_ident_continue(next_ch):
                self.violations.append(
                    Violation(
                        doc_path,
                        lineno,
                        "symbol-citation",
                        f"malformed item citation near `{shown}`",
                    )
                )
                continue
            if not in_fence and block[m.start() - 1 : m.start()] == "`":
                pin = ITEM_COMMIT.match(block, m.end())
                if pin is not None:
                    # Resolving a pinned citation needs git history, which an exported tree lacks.
                    if doc_path.startswith("docs/book/"):
                        self.violations.append(
                            Violation(
                                doc_path,
                                lineno,
                                "symbol-citation",
                                f"`{shown}` at `{pin[1]}`: cite the current tree, not a commit",
                            )
                        )
                    else:
                        self.external_symbols.append(f"{doc_path}:{lineno}  {shown} at {pin[1]} (pinned)")
                    continue
            cands = self.candidates(raw_path, doc_path)
            if not cands:
                if self.is_external(raw_path, line_dirs):
                    self.external_symbols.append(f"{doc_path}:{lineno}  {shown}")
                else:
                    self.violations.append(
                        Violation(
                            doc_path,
                            lineno,
                            "symbol-citation",
                            f"`{shown}`: no tracked `.rs` file matches `{raw_path}`",
                        )
                    )
                continue
            block_anchors = [] if in_fence else anchors
            full = cands[0] if len(cands) == 1 else self.settle(raw_path, doc_path, cands, block_anchors)
            if full is None:
                item_hits = [c for c in cands if find_item(self.items_of(c), item_name)]
                if len(item_hits) == 1:
                    full = item_hits[0]
                else:
                    self.violations.append(
                        Violation(
                            doc_path,
                            lineno,
                            "symbol-citation",
                            f"`{shown}`: ambiguous path matches {', '.join(cands)}",
                        )
                    )
                    continue
            if not in_fence:
                anchors.append(full)
            found = find_item(self.items_of(full), item_name)
            if not found:
                self.violations.append(
                    Violation(
                        doc_path,
                        lineno,
                        "symbol-citation",
                        f"`{shown}`: no item `{item_name}` in `{full}`",
                    )
                )
            else:
                self.verified_symbols.append(f"{doc_path}:{lineno}  {shown}  -> {full}::{found[0].qualified_name}")

        for lineno, m, sym_anchors in deferred_book_syms:
            kw, sym = m.group(1), m.group(2)
            paired = self._paired_book_files(
                doc_path, block, m, book_rs_resolved, md_links, provider_links
            )
            if paired is not None:
                raw_paired, paired_files, provider_path, provider_valid = paired
                if provider_path is not None:
                    if not provider_valid:
                        self.violations.append(
                            Violation(
                                doc_path,
                                lineno,
                                "book-symbol",
                                f"`{kw} {sym}` does not match any `{kw}` item in `{provider_path}`",
                            )
                        )
                    elif self.provider_root is not None:
                        if find_item(self.provider_items_of(provider_path), sym, kind=kw):
                            self.verified_symbols.append(
                                f"{doc_path}:{lineno}  `{kw} {sym}` -> a16z/jolt:{provider_path}"
                            )
                        else:
                            self.violations.append(
                                Violation(
                                    doc_path,
                                    lineno,
                                    "book-symbol",
                                    f"`{kw} {sym}` does not match any `{kw}` item in `{provider_path}`",
                                )
                            )
                    else:
                        rev_short = self.provider_revision[:10] if self.provider_revision else "unknown"
                        self.external_symbols.append(
                            f"{doc_path}:{lineno}  `{kw} {sym}` (a16z/jolt@{rev_short}:{provider_path})"
                        )
                elif not self.symbol_exists_in_repo(sym, kind=kw, paired_files=paired_files):
                    target_desc = paired_files[0] if len(paired_files) == 1 else raw_paired
                    self.violations.append(
                        Violation(
                            doc_path,
                            lineno,
                            "book-symbol",
                            f"`{kw} {sym}` does not match any `{kw}` item in `{target_desc}`",
                        )
                    )
                else:
                    self.verified_symbols.append(f"{doc_path}:{lineno}  `{kw} {sym}`")
            else:
                if not self.symbol_exists_in_repo(sym, sym_anchors, kind=kw):
                    self.violations.append(
                        Violation(
                            doc_path,
                            lineno,
                            "book-symbol",
                            f"`{kw} {sym}` does not match any `{kw}` item in the repository",
                        )
                    )
                else:
                    self.verified_symbols.append(f"{doc_path}:{lineno}  `{kw} {sym}`")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root directory (default: parent of scripts/).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check active docs and exit non-zero on violations (default).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print every verified symbol citation.",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Optional specific Markdown files to check (specs/archive/ is always skipped).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root.resolve()
    if not root.is_dir():
        print(f"error: root directory does not exist: {root}", file=sys.stderr)
        return 2
    checker = DocCitationChecker(root)
    docs = list_active_docs(root, args.paths or None)
    for doc in docs:
        checker.scan_file(doc)
    if args.list:
        for entry in checker.verified_symbols:
            print(entry)
    for entry in checker.external_symbols:
        print(f"external, not checked: {entry}")
    for violation in checker.violations:
        print(violation.format())
    print(
        f"doc citations: {checker.files_scanned} files scanned, "
        f"{len(checker.verified_symbols)} symbol citations verified, "
        f"{len(checker.violations)} failing"
    )
    return 1 if checker.violations else 0


if __name__ == "__main__":
    sys.exit(main())
