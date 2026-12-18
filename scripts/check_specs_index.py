#!/usr/bin/env python3
"""Verify specs/INDEX.md, spec status metadata, archive tables, and supersession links.

Supported repository spec Markdown subset:
- CommonMark/GFM block structure: blockquotes, bullet/ordered lists, fenced and
  4-column indented code blocks, HTML blocks (types 1-7), thematic breaks,
  ATX/Setext headings, GFM pipe tables (ended by blank lines or any GFM block
  start), and document-level `[label]: destination` link reference definitions.
- Inline heading/anchor constructs: inline and reference Markdown links/images,
  code spans, backslash escapes, HTML comments, emphasis, and plain top-level
  HTML open tag `id` (or `<a name=...>`) anchors outside code spans, image alt
  text, and raw `<select>`/`<template>`/`<svg>`/`<math>` nesting.
- Closed supersession cell grammar documented in `specs/INDEX.md`: `,` / `. `
  clauses, explicit dated parenthetical metadata fields (`status <state>`,
  `design frozen`, `written against <baseline>`), no semicolons in prose
  outside opaque Markdown link spans, and acyclic whole-replacement graphs.
"""

from __future__ import annotations

import html
import html.entities
import posixpath
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple
from urllib.parse import unquote

REPOSITORY = Path(__file__).resolve().parents[1]
VALID_SIMPLE_STATUSES = {"current", "proposed", "retired"}
ASCII_PUNCT = frozenset(r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~""")
GFM_LINE_END_RE = re.compile(r"\r\n|\r|\n")
GFM_BLANK_LINE_RE = re.compile(r"[ \t]*")
GFM_ENTITY_RE = re.compile(r"&(?:#[0-9]{1,7}|#[xX][0-9a-fA-F]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});")
MD_UNESCAPE_RE = re.compile(
    r"\\([" + re.escape("".join(ASCII_PUNCT)) + r"])|(" + GFM_ENTITY_RE.pattern + r")"
)
GFM_DISALLOWED_HTML_TAGS = frozenset(
    {"iframe", "noembed", "noframes", "plaintext", "script", "style", "textarea", "title", "xmp"}
)
GFM_TAGFILTER_RE = re.compile(
    r"<(?=(/?(?:" + "|".join(sorted(GFM_DISALLOWED_HTML_TAGS)) + r"))(?:[\s>/]|$))",
    re.I,
)
GFM_ALLOWED_HTML_TAGS = frozenset(
    {
        "a", "abbr", "b", "bdo", "blockquote", "br", "caption", "cite", "code", "dd",
        "del", "details", "dfn", "div", "dl", "dt", "em", "figcaption", "figure",
        "h1", "h2", "h3", "h4", "h5", "h6", "h7", "h8", "hr", "i", "img", "ins",
        "kbd", "li", "mark", "ol", "p", "picture", "pre", "q", "rp", "rt", "ruby",
        "s", "samp", "section", "small", "source", "span", "strike", "strong", "sub",
        "summary", "sup", "table", "tbody", "td", "tfoot", "th", "thead", "time",
        "tr", "tt", "ul", "var", "wbr",
    }
)
HTML_EXCLUDED_NESTING_TAGS = frozenset({"select", "template", "svg", "math"})
HTML_SELECT_CLOSERS = frozenset({"select", "input", "keygen"})
SVG_HTML_INTEGRATION_TAGS = frozenset({"foreignobject", "desc", "title"})
MATHML_TEXT_INTEGRATION_TAGS = frozenset({"mi", "mo", "mn", "ms", "mtext"})
MATHML_FOREIGN_CHILD_TAGS = frozenset({"mglyph", "malignmark"})
HTML_FOREIGN_MODES = frozenset({"svg", "math"})
HTML_INTEGRATION_MODES = frozenset({"svg-integration", "math-text-integration", "math-html-integration"})
HTML_FOREIGN_NAMESPACE_MODES = HTML_FOREIGN_MODES | HTML_INTEGRATION_MODES

SUPERSEDED_BY_RE = re.compile(r"^superseded-by:\s*(\S+)$")
PATH_REF_RE = re.compile(r"(?:specs|docs)/[\w./-]+\.md(?:#[\w-]+(?:[.-][\w-]+)*)?")
BARE_MD_REF_RE = re.compile(r"(?<![\w./-])[\w./-]+\.md\b")
RAW_HTML_LINK_RE = re.compile(r"<[^>\n]*(?:\.md\b|://|\bhref\s*=)[^>\n]*>", re.I)
BACKTICK_STATUS_RE = re.compile(r"^`([^`]+)`$")
DELIMITER_CELL_RE = re.compile(r":?-{1,}:?")

WHOLE_PREFIX_RE = re.compile(r"^(?:supersedes(?:\s+and)?|and)?$", re.I)
AMENDS_PREFIX_RE = re.compile(r"^(?:and\s+)?amends$", re.I)
PART_OF_PREFIX_RE = re.compile(r"^(?:and\s+)?the\s+.+\s(?:of|in)$", re.I)
WHOLE_OR_ALL_RE = re.compile(r"\b(?:whole|entire|entirety|full|all)\b", re.I)
WHOLE_OR_EXC_RE = re.compile(r"\b(?:whole|entire|entirety|full|all|except|excluding)\b", re.I)
SECTION_SUFFIX_RE = re.compile(
    r'^§\s*[\dA-Za-z]+(?:\.[\dA-Za-z]+)*(?:\s*[-–—]\s*§?\s*[\dA-Za-z]+(?:\.[\dA-Za-z]+)*)?(?:\s+"[^"]+")?'
)
WHOLE_PAREN_RE = re.compile(r"^whole(?:\s+(?:spec|draft))?$", re.I)
PARTIAL_PAREN_RE = re.compile(
    r"^(?:lines?\s+\d+(?:\s*[-–—]\s*\d+)?|sections?\s+[\dA-Za-z.§,\s–—-]+)$", re.I
)
DATED_NOTE_RE = re.compile(
    r"^(?:(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}"
    r"(?:,\s*\d{4})?|\d{4}-\d{2}-\d{2})(?:,\s*(?P<note>.+))?$",
    re.I,
)
DATED_NOTE_FIELD_RE = re.compile(
    r"^(?:"
    r"status\s+(?:current|proposed|draft|retired|frozen)"
    r"|design\s+frozen"
    r"|written\s+against\s+(?:the\s+)?[A-Za-z0-9][A-Za-z0-9._-]*(?:\s+[A-Za-z0-9][A-Za-z0-9._-]*){0,5}"
    r")$",
    re.I,
)
SCOPE_IN_NOTE_RE = re.compile(
    r"[§#]|\b(?:except|excluding|without|retaining|retains?|keeping|keeps?|partial|partially|"
    r"only|amends?|sections?|lines?|parts?|chapters?|clauses?|subset|whole|entire|entirety|full|all|"
    r"remains?|stays?|unchanged|preserved?|still\s+applies|in\s+force|not\s+replaced)\b",
    re.I,
)
WHOLE_CELL_EXC_RE = re.compile(
    r"\b(?:except|excluding|without|retaining|retains?|keeping|keeps?|partial|partially|only)\b", re.I
)
PAPER_CITATION_RE = re.compile(
    r"^(?:(?:supersedes|amends)\s+|and\s+)?(?:the\s+)?paper\s+"
    r"§\s*[\dA-Za-z]+(?:\.[\dA-Za-z]+)*"
    r"(?:\s*(?:[-–—]|and)\s*§?\s*[\dA-Za-z]+(?:\.[\dA-Za-z]+)*)*"
    r"(?:\s+where\s+(?P<where>[^;]+))?$",
    re.I,
)
NO_PRIOR_DRAFT_RE = re.compile(
    r"^no\s+(?:earlier|prior|previous)\s+(?:[\w-]+\s+){0,4}(?:draft|spec|specification)$",
    re.I,
)
AMENDS_CONT_RE = re.compile(
    r"^(?:and\s+)?(?:the\s+[\w\s-]+\s+of\s+)?its\s+[\w\s-]+$",
    re.I,
)
PARTIAL_UNCHANGED_RE = re.compile(
    r"^its\s+[\w\s-]+\s+(?:stays?\s+as\s+(?:it\s+is|they\s+are)|remains?\s+unchanged)$",
    re.I,
)

FENCE_OPEN_RE = re.compile(r"^(`{3,}|~{3,})(.*)$")
ATX_HEADING_RE = re.compile(r"^(#{1,6})(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$")
SETEXT_UNDERLINE_RE = re.compile(r"^(=+|-+)[ \t]*$")
THEMATIC_BREAK_RE = re.compile(r"^(?:(\*[ \t]*){3,}|(-[ \t]*){3,}|(_[ \t]*){3,})$")
ORDERED_LIST_RE = re.compile(r"^([0-9]{1,9})([.)])")
HTML_STARTERS = (
    (1, re.compile(r"^<(?:pre|script|style|textarea)(?:[ \t>]|$)", re.I)),
    (2, re.compile(r"^<!--")),
    (3, re.compile(r"^<\?")),
    (4, re.compile(r"^<![A-Za-z]")),
    (5, re.compile(r"^<!\[CDATA\[")),
    (6, re.compile(
        r"^</?(?:address|article|aside|base|basefont|blockquote|body|caption|center|col|colgroup|"
        r"dd|details|dialog|dir|div|dl|dt|fieldset|figcaption|figure|footer|form|frame|frameset|"
        r"h[1-6]|head|header|hr|html|iframe|legend|li|link|main|menu|menuitem|nav|noframes|ol|"
        r"optgroup|option|p|param|search|section|source|summary|table|tbody|td|tfoot|th|thead|title|tr|"
        r"track|ul)(?:[ \t>]|/>|$)",
        re.I,
    )),
)
HTML_TYPE7_RE = re.compile(
    r"^(?:<[A-Za-z][A-Za-z0-9-]*(?:[ \t]+[A-Za-z_:][A-Za-z0-9_.:-]*"
    r"(?:[ \t]*=[ \t]*(?:[^\s\"'=<>`]+|'[^']*'|\"[^\"]*\"))?)*[ \t]*/?>|"
    r"</[A-Za-z][A-Za-z0-9-]*[ \t]*>)[ \t]*$"
)
HTML_ENDERS = {
    1: re.compile(r"</(?:pre|script|style|textarea)>", re.I),
    2: re.compile(r"-->"),
    3: re.compile(r"\?>"),
    4: re.compile(r">"),
    5: re.compile(r"]]>"),
}
INLINE_HTML_COMMENT_RE = re.compile(r"<!--(?:>|->|.*?-->)", re.S)
INLINE_HTML_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9-]*(?:[^<>\"']|\"[^\"]*\"|'[^']*')*/?>")
HTML_OPEN_TAG_RE = re.compile(
    r"<(?P<tag>[A-Za-z][A-Za-z0-9-]*)"
    r"(?P<attrs>(?:[ \t\r\n]+[A-Za-z_:][A-Za-z0-9_.:-]*"
    r"(?:[ \t\r\n]*=[ \t\r\n]*(?:[^\s\"'=<>`]+|'[^']*'|\"[^\"]*\"))?)*)"
    r"[ \t\r\n]*/?>"
)
HTML_CLOSE_TAG_RE = re.compile(r"</(?P<tag>[A-Za-z][A-Za-z0-9-]*)[ \t\r\n]*>")
HTML_ATTR_RE = re.compile(
    r"[ \t\r\n]+(?P<name>[A-Za-z_:][A-Za-z0-9_.:-]*)"
    r"(?:[ \t\r\n]*=[ \t\r\n]*(?:\"([^\"]*)\"|'([^']*)'|([^\s\"'=<>`]+)))?"
)

# `specs/TEMPLATE.md` is the starting point for a new spec, not a spec.
NOT_SPECS = frozenset({"INDEX.md", "TEMPLATE.md"})
SECTION_SPECS = {
    "active": ("Active Specifications", ("Spec", "Status", "Scope", "Supersession")),
    "superseded": ("Superseded archive", ("Spec", "Status", "Target")),
    "retired": ("Retired archive", ("Spec", "Status", "Notes")),
}

@dataclass(frozen=True)
class MarkdownLink:
    start: int
    end: int
    label: str
    destination: str
    is_image: bool = False


HeadingBlock = NamedTuple("HeadingBlock", [("lineno", int), ("level", int), ("raw_text", str), ("top_level", bool)])
TableBlock = NamedTuple("TableBlock", [("lineno", int), ("header", list[str]), ("rows", list[tuple[int, list[str]]]), ("top_level", bool)])
ParagraphBlock = NamedTuple("ParagraphBlock", [("lineno", int), ("lines", list[tuple[int, str]]), ("top_level", bool)])
HtmlBlock = NamedTuple("HtmlBlock", [("lineno", int), ("html_type", int), ("lines", list[tuple[int, str]]), ("top_level", bool)])
MarkdownBlock = HeadingBlock | TableBlock | ParagraphBlock | HtmlBlock


@dataclass
class _QuoteContainer:
    pass


@dataclass
class _ListContainer:
    indent: int
    starts_empty: bool
    saw_blank: bool = False


_ContainerState = _QuoteContainer | _ListContainer


@dataclass(frozen=True)
class _ParagraphLine:
    lineno: int
    text: str
    indent: int


@dataclass
class _ParagraphLeaf:
    lines: list[_ParagraphLine]
    top_level: bool


@dataclass
class _TableLeaf:
    lineno: int
    header: list[str]
    rows: list[tuple[int, list[str]]] = field(default_factory=list)
    top_level: bool = True


@dataclass
class _HtmlLeaf:
    lineno: int
    html_type: int
    lines: list[tuple[int, str]]
    top_level: bool


@dataclass(frozen=True)
class _FenceLeaf:
    char: str
    length: int


@dataclass(frozen=True)
class _CodeLeaf:
    pass


_LeafState = _ParagraphLeaf | _TableLeaf | _HtmlLeaf | _FenceLeaf | _CodeLeaf


@dataclass
class _DelimToken:
    char: str
    count: int
    can_open: bool
    can_close: bool


@dataclass(frozen=True)
class _TextToken:
    value: str
    literal: bool = False


_InlineToken = _DelimToken | _TextToken


@dataclass(frozen=True)
class _ClauseSlice:
    start: int
    end: int
    sep_before: str | None


@dataclass(frozen=True)
class _CellRefSpan:
    start: int
    end: int
    repo_rel: str | None
    fragment: str | None
    kind: str  # "spec" | "external" | "error"


SpecRef = NamedTuple("SpecRef", [("repo_rel", str), ("fragment", str | None), ("is_partial", bool), ("problem", str | None)])
SpecMetadata = NamedTuple("SpecMetadata", [("status", str | None), ("supersedes_cells", tuple[str, ...]), ("superseded_by_cells", tuple[str, ...]), ("errors", tuple[str, ...])])
ActiveRow = NamedTuple("ActiveRow", [("status", str), ("supersession", str)])
SupersededRow = NamedTuple("SupersededRow", [("status", str), ("target_cell", str)])
IndexTables = NamedTuple("IndexTables", [("active", dict[str, ActiveRow]), ("superseded", dict[str, SupersededRow]), ("retired", dict[str, str]), ("errors", list[str])])


def _leading_columns(line: str, col_offset: int = 0) -> tuple[int, int]:
    col, idx = col_offset, 0
    while idx < len(line) and line[idx] in " \t":
        col += 1 if line[idx] == " " else 4 - (col % 4)
        idx += 1
    return col - col_offset, idx


def _strip_columns(line: str, target_cols: int, col_offset: int = 0) -> tuple[str, int]:
    col, consumed, idx = col_offset, 0, 0
    while idx < len(line) and consumed < target_cols and line[idx] in " \t":
        step = 1 if line[idx] == " " else 4 - (col % 4)
        if consumed + step > target_cols:
            return " " * (consumed + step - target_cols) + line[idx + 1 :], col_offset + target_cols
        col, consumed, idx = col + step, consumed + step, idx + 1
    return line[idx:], col


def _is_gfm_blank(line: str) -> bool:
    return GFM_BLANK_LINE_RE.fullmatch(line) is not None


def _split_gfm_lines(text: str) -> list[str]:
    if not text:
        return []
    if text.endswith("\r\n"):
        text = text[:-2]
    elif text.endswith(("\n", "\r")):
        text = text[:-1]
    return GFM_LINE_END_RE.split(text)


def _split_gfm_row(line: str) -> list[str] | None:
    stripped = line.strip(" \t")
    if not stripped:
        return None
    pipes, backslashes = [], 0
    for idx, ch in enumerate(stripped):
        if ch == "\\":
            backslashes += 1
        else:
            if ch == "|" and backslashes % 2 == 0:
                pipes.append(idx)
            backslashes = 0
    if not pipes:
        return None
    start = 1 if pipes[0] == 0 else 0
    end = len(stripped) - 1 if pipes[-1] == len(stripped) - 1 and len(stripped) > 1 else len(stripped)
    inner = [p for p in pipes if start <= p < end]
    bounds = [start, *[p + 1 for p in inner]]
    ends = [*inner, end]
    return [stripped[s:e].strip(" \t").replace("\\|", "|") for s, e in zip(bounds, ends)]


def _is_delimiter_row(cells: list[str]) -> bool:
    return bool(cells) and all(DELIMITER_CELL_RE.fullmatch(cell) for cell in cells)


def _html_block_start(rest: str, *, allow_type_7: bool) -> int | None:
    for html_type, pattern in HTML_STARTERS:
        if pattern.match(rest):
            return html_type
    return 7 if allow_type_7 and HTML_TYPE7_RE.match(rest) else None


def _html_block_ends(html_type: int, line: str) -> bool:
    ender = HTML_ENDERS.get(html_type)
    return ender is not None and ender.search(line) is not None


def _match_list_marker(rest: str, marker_col: int, *, in_paragraph: bool) -> tuple[int, str, int, bool] | None:
    if rest and rest[0] in "-+*":
        marker_len = 1
    elif (ordered := ORDERED_LIST_RE.match(rest)) and not (in_paragraph and ordered.group(1) != "1"):
        marker_len = ordered.end()
    else:
        return None
    after = rest[marker_len:]
    if after and after[0] not in " \t":
        return None
    after_col = marker_col + marker_len
    ws_cols, non_ws = _leading_columns(after, after_col)
    is_empty = non_ws == len(after)
    if in_paragraph and is_empty:
        return None
    strip_cols = 1 if (is_empty or ws_cols >= 5) else ws_cols
    stripped, next_col = _strip_columns(after, strip_cols, after_col) if after else ("", after_col)
    return marker_len + strip_cols, stripped, next_col, is_empty


def _normalize_ref_label(label: str) -> str:
    return re.sub(r"[ \t\r\n]+", " ", label.strip()).casefold()


def _parse_ref_label_at(text: str, start: int) -> tuple[str, int] | None:
    """Parse a CommonMark §4.7 bracketed reference label `[label]` at `start`."""
    n = len(text)
    if start >= n or text[start] != "[":
        return None
    i, label_chars, has_non_ws = start + 1, 0, False
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in ASCII_PUNCT:
            has_non_ws = True
            label_chars += 2
            i += 2
        elif ch == "[":
            return None
        elif ch == "]":
            return (text[start + 1 : i], i + 1) if has_non_ws else None
        else:
            if not ch.isspace():
                has_non_ws = True
            label_chars += 1
            i += 1
        if label_chars > 999:
            return None
    return None


def _consume_one_link_ref_def(lines: list[_ParagraphLine], start_idx: int) -> tuple[int, str] | None:
    """Consume one CommonMark §4.7 link reference definition starting at `lines[start_idx]`."""
    first = lines[start_idx]
    if first.indent > 3 or not first.text.startswith("["):
        return None
    parts = [line.text for line in lines[start_idx:]]
    joined = "\n".join(parts)
    n = len(joined)
    eol_to_next_line: dict[int, int] = {}
    offset = 0
    for rel_idx, part in enumerate(parts):
        offset += len(part)
        eol_to_next_line[offset] = start_idx + rel_idx + 1
        offset += 1

    parsed_label = _parse_ref_label_at(joined, 0)
    if parsed_label is None:
        return None
    raw_label, i = parsed_label
    if i >= n or joined[i] != ":":
        return None
    i += 1
    norm_label = _normalize_ref_label(raw_label)

    while i < n and joined[i] in " \t":
        i += 1
    if i < n and joined[i] == "\n":
        i += 1
        while i < n and joined[i] in " \t":
            i += 1
    if i >= n:
        return None

    if joined[i] == "<":
        i += 1
        while i < n and joined[i] != ">":
            if joined[i] in "<\r\n":
                return None
            i += 2 if joined[i] == "\\" and i + 1 < n and joined[i + 1] in ASCII_PUNCT else 1
        if i >= n:
            return None
        i += 1
    else:
        dest_start, depth = i, 0
        while i < n and joined[i] not in " \t\r\n" and 0x20 <= ord(joined[i]) != 0x7F:
            if joined[i] == "\\" and i + 1 < n and joined[i + 1] in ASCII_PUNCT:
                i += 2
                continue
            if joined[i] == "(":
                depth += 1
            elif joined[i] == ")":
                if depth == 0:
                    return None
                depth -= 1
            i += 1
        if i == dest_start or depth != 0:
            return None
    after_dest = i

    while i < n and joined[i] in " \t":
        i += 1
    dest_eol = i if i in eol_to_next_line else None

    t = i
    if t < n and joined[t] == "\n":
        t += 1
        while t < n and joined[t] in " \t":
            t += 1
    if t > after_dest and t < n and joined[t] in "\"'(" and (title_end := _parse_link_title(joined, t)) is not None:
        j = title_end
        while j < n and joined[j] in " \t":
            j += 1
        if j in eol_to_next_line:
            return eol_to_next_line[j], norm_label

    return (eol_to_next_line[dest_eol], norm_label) if dest_eol is not None else None


def _strip_leading_link_ref_defs(lines: list[_ParagraphLine], ref_defs: set[str] | None = None) -> list[_ParagraphLine]:
    idx = 0
    while idx < len(lines):
        consumed = _consume_one_link_ref_def(lines, idx)
        if consumed is None:
            break
        idx, norm_label = consumed
        if ref_defs is not None:
            ref_defs.add(norm_label)
    return lines[idx:]


class _MarkdownBlockParser:
    """Single CommonMark/GFM block parser for INDEX.md, spec metadata, and headings."""

    def __init__(self) -> None:
        self.blocks: list[MarkdownBlock] = []
        self.ref_defs: set[str] = set()
        self.containers: list[_ContainerState] = []
        self.leaf: _LeafState | None = None

    def flush_leaf(self) -> None:
        leaf, self.leaf = self.leaf, None
        if leaf is None:
            return
        if isinstance(leaf, _ParagraphLeaf):
            remaining = _strip_leading_link_ref_defs(leaf.lines, self.ref_defs)
            if remaining:
                self.blocks.append(
                    ParagraphBlock(remaining[0].lineno, [(ln.lineno, ln.text) for ln in remaining], leaf.top_level)
                )
        elif isinstance(leaf, _TableLeaf):
            self.blocks.append(TableBlock(leaf.lineno, leaf.header, leaf.rows, leaf.top_level))
        elif isinstance(leaf, _HtmlLeaf):
            self.blocks.append(HtmlBlock(leaf.lineno, leaf.html_type, leaf.lines, leaf.top_level))

    def _match_containers(self, raw_line: str) -> tuple[str, int, int]:
        line, col, matched = raw_line, 0, 0
        for item in self.containers:
            if isinstance(item, _QuoteContainer):
                rel, idx = _leading_columns(line, col)
                if rel <= 3 and idx < len(line) and line[idx] == ">":
                    col, line = col + rel + 1, line[idx + 1 :]
                    if line.startswith((" ", "\t")):
                        line, col = _strip_columns(line, 1, col)
                    matched += 1
                    continue
                break
            if _is_gfm_blank(line):
                if item.starts_empty and item.saw_blank:
                    break
                item.saw_blank = True
                matched += 1
                continue
            rel, _ = _leading_columns(line, col)
            if rel >= item.indent:
                line, col = _strip_columns(line, item.indent, col)
                item.starts_empty = False
                matched += 1
                continue
            break
        return line, col, matched

    def _opens_interrupt(self, line: str, col: int) -> bool:
        rel, idx = _leading_columns(line, col)
        if rel > 3 or idx >= len(line):
            return False
        rest = line[idx:]
        if rest.startswith(">") or THEMATIC_BREAK_RE.match(rest) or ATX_HEADING_RE.match(rest):
            return True
        fence = FENCE_OPEN_RE.match(rest)
        if fence and not (fence.group(1)[0] == "`" and "`" in fence.group(2)):
            return True
        return (
            _html_block_start(rest, allow_type_7=False) is not None
            or _match_list_marker(rest, col + rel, in_paragraph=True) is not None
        )

    def _try_paragraph_upgrade(self, rest: str) -> bool:
        assert isinstance(self.leaf, _ParagraphLeaf)
        top_level = self.leaf.top_level
        if setext := SETEXT_UNDERLINE_RE.match(rest):
            remaining = _strip_leading_link_ref_defs(self.leaf.lines, self.ref_defs)
            if not remaining:
                self.leaf = None
                return False
            level = 1 if setext.group(1)[0] == "=" else 2
            raw_text = " ".join(ln.text for ln in remaining)
            self.blocks.append(HeadingBlock(remaining[0].lineno, level, raw_text, top_level))
            self.leaf = None
            return True
        delim = _split_gfm_row(rest)
        if delim and _is_delimiter_row(delim):
            remaining = _strip_leading_link_ref_defs(self.leaf.lines, self.ref_defs)
            if remaining:
                header = _split_gfm_row(remaining[-1].text)
                if header and len(delim) == len(header):
                    if len(remaining) > 1:
                        prefix_lines = [(ln.lineno, ln.text) for ln in remaining[:-1]]
                        self.blocks.append(ParagraphBlock(remaining[0].lineno, prefix_lines, top_level))
                    self.leaf = _TableLeaf(remaining[-1].lineno, header, [], top_level)
                    return True
        return False

    def feed(self, lineno: int, raw_line: str) -> None:
        line, col, matched = self._match_containers(raw_line)
        all_matched = matched == len(self.containers)

        if all_matched and isinstance(self.leaf, _FenceLeaf):
            rel, idx = _leading_columns(line, col)
            stripped = line[idx:].rstrip(" \t")
            if rel <= 3 and len(stripped) >= self.leaf.length and set(stripped) == {self.leaf.char}:
                self.leaf = None
            return
        if all_matched and isinstance(self.leaf, _HtmlLeaf):
            html_type = self.leaf.html_type
            if html_type in (6, 7) and _is_gfm_blank(line):
                self.flush_leaf()
                return
            self.leaf.lines.append((lineno, line))
            if _html_block_ends(html_type, line):
                self.flush_leaf()
            return

        if not all_matched:
            if isinstance(self.leaf, _ParagraphLeaf) and not _is_gfm_blank(line) and not self._opens_interrupt(line, col):
                rel, idx = _leading_columns(line, col)
                self.leaf.lines.append(_ParagraphLine(lineno, line[idx:].strip(" \t"), rel))
                return
            self.flush_leaf()
            del self.containers[matched:]
        elif isinstance(self.leaf, _CodeLeaf):
            if _is_gfm_blank(line) or _leading_columns(line, col)[0] >= 4:
                return
            self.leaf = None

        if _is_gfm_blank(line):
            self.flush_leaf()
            return
        if all_matched and isinstance(self.leaf, _ParagraphLeaf):
            rel, idx = _leading_columns(line, col)
            if rel <= 3 and self._try_paragraph_upgrade(line[idx:]):
                return

        while True:
            rel, idx = _leading_columns(line, col)
            if rel >= 4 or idx >= len(line):
                break
            rest = line[idx:]
            if rest.startswith(">"):
                self.flush_leaf()
                self.containers.append(_QuoteContainer())
                col, line = col + rel + 1, rest[1:]
                if line.startswith((" ", "\t")):
                    line, col = _strip_columns(line, 1, col)
                continue
            if THEMATIC_BREAK_RE.match(rest):
                self.flush_leaf()
                return
            in_para = isinstance(self.leaf, _ParagraphLeaf)
            if list_match := _match_list_marker(rest, col + rel, in_paragraph=in_para):
                item_indent, line, col, is_empty = list_match
                self.flush_leaf()
                self.containers.append(_ListContainer(rel + item_indent, is_empty))
                if _is_gfm_blank(line):
                    return
                continue
            break

        self._feed_leaf(lineno, line, col)

    def _feed_leaf(self, lineno: int, line: str, col: int) -> None:
        top_level = not self.containers
        rel, idx = _leading_columns(line, col)
        rest = line[idx:]

        if rel >= 4:
            if isinstance(self.leaf, _ParagraphLeaf):
                self.leaf.lines.append(_ParagraphLine(lineno, rest.strip(" \t"), rel))
            else:
                self.flush_leaf()
                self.leaf = _CodeLeaf()
            return
        if heading := ATX_HEADING_RE.match(rest):
            self.flush_leaf()
            self.blocks.append(HeadingBlock(lineno, len(heading.group(1)), (heading.group(2) or "").strip(" \t"), top_level))
            return
        if (fence := FENCE_OPEN_RE.match(rest)) and not (fence.group(1)[0] == "`" and "`" in fence.group(2)):
            self.flush_leaf()
            self.leaf = _FenceLeaf(fence.group(1)[0], len(fence.group(1)))
            return
        if (html_type := _html_block_start(rest, allow_type_7=not isinstance(self.leaf, _ParagraphLeaf))) is not None:
            self.flush_leaf()
            lines = [(lineno, line)]
            if _html_block_ends(html_type, line):
                self.blocks.append(HtmlBlock(lineno, html_type, lines, top_level))
            else:
                self.leaf = _HtmlLeaf(lineno, html_type, lines, top_level)
            return
        if isinstance(self.leaf, _TableLeaf):
            cells = _split_gfm_row(line)
            self.leaf.rows.append((lineno, cells if cells is not None else [line.strip(" \t")]))
            return
        if isinstance(self.leaf, _ParagraphLeaf):
            self.leaf.lines.append(_ParagraphLine(lineno, rest.strip(" \t"), rel))
        else:
            self.leaf = _ParagraphLeaf([_ParagraphLine(lineno, rest.strip(" \t"), rel)], top_level)


def _parse_markdown_document(text: str) -> tuple[list[MarkdownBlock], set[str]]:
    parser = _MarkdownBlockParser()
    for lineno, raw_line in enumerate(_split_gfm_lines(text), 1):
        parser.feed(lineno, raw_line)
    parser.flush_leaf()
    return parser.blocks, parser.ref_defs


def parse_markdown_blocks(text: str) -> list[MarkdownBlock]:
    return _parse_markdown_document(text)[0]


def _skip_code_span(text: str, start: int) -> int:
    n, ticks = len(text), 1
    while start + ticks < n and text[start + ticks] == "`":
        ticks += 1
    pos = start + ticks
    while pos < n:
        if text[pos] == "`":
            end = pos + 1
            while end < n and text[end] == "`":
                end += 1
            if end - pos == ticks:
                return end
            pos = end
        else:
            pos += 1
    return start + ticks


def _decode_gfm_entity(entity: str) -> str:
    """Decode one semicolon-terminated CommonMark/GFM entity or numeric character reference."""
    body = entity[1:-1]
    if body.startswith("#"):
        val = int(body[2:], 16) if body[1] in "xX" else int(body[1:], 10)
        return "\ufffd" if val == 0 or val > 0x10FFFF or 0xD800 <= val <= 0xDFFF else chr(val)
    return html.entities.html5.get(entity[1:], entity)


def _decode_gfm_entities(text: str) -> str:
    return GFM_ENTITY_RE.sub(lambda m: _decode_gfm_entity(m.group(0)), text)


def _unescape_md_dest(text: str) -> str:
    return MD_UNESCAPE_RE.sub(
        lambda m: m.group(1) if m.group(1) is not None else _decode_gfm_entity(m.group(2)), text
    )


def _parse_link_title(text: str, start: int) -> int | None:
    opener, closer, i, n = text[start], ")" if text[start] == "(" else text[start], start + 1, len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in ASCII_PUNCT:
            i += 2
        elif opener == "(" and ch == "(":
            return None
        elif ch == closer:
            return i + 1
        else:
            i += 1
    return None


def _parse_inline_link_tail(text: str, open_paren: int) -> tuple[str, int] | None:
    n, i = len(text), open_paren + 1
    while i < n and text[i] in " \t\r\n":
        i += 1
    if i >= n:
        return None
    if text[i] == ")":
        return "", i + 1
    if text[i] == "<":
        dest_start, i = i + 1, i + 1
        while i < n and text[i] != ">":
            if text[i] in "<\r\n":
                return None
            i += 2 if text[i] == "\\" and i + 1 < n and text[i + 1] in ASCII_PUNCT else 1
        if i >= n:
            return None
        dest, i = _unescape_md_dest(text[dest_start:i]), i + 1
    else:
        dest_start, depth = i, 0
        while i < n and text[i] not in " \t\r\n" and 0x20 <= ord(text[i]) != 0x7F:
            if text[i] == "\\" and i + 1 < n and text[i + 1] in ASCII_PUNCT:
                i += 2
                continue
            if text[i] == "(":
                depth += 1
            elif text[i] == ")":
                if depth == 0:
                    break
                depth -= 1
            i += 1
        if depth != 0:
            return None
        dest = _unescape_md_dest(text[dest_start:i])
    ws_start = i
    while i < n and text[i] in " \t\r\n":
        i += 1
    if i < n and text[i] == ")":
        return dest, i + 1
    if i == ws_start or i >= n or text[i] not in "\"'(" or (title_end := _parse_link_title(text, i)) is None:
        return None
    i = title_end
    while i < n and text[i] in " \t\r\n":
        i += 1
    return (dest, i + 1) if i < n and text[i] == ")" else None


def _match_ref_link_tail(text: str, label: str, close: int, ref_defs: set[str]) -> int | None:
    """Match a CommonMark full, collapsed, or shortcut reference link ending at or after `close`."""
    n = len(text)
    if close + 1 < n and text[close + 1] == "[":
        if close + 2 < n and text[close + 2] == "]":
            return close + 3 if _normalize_ref_label(label) in ref_defs else None
        if (ref := _parse_ref_label_at(text, close + 1)) is not None:
            return ref[1] if _normalize_ref_label(ref[0]) in ref_defs else None
    return close + 1 if _normalize_ref_label(label) in ref_defs else None


def _parse_link_label(
    text: str, start: int, *, allow_nested_links: bool = False, ref_defs: set[str] | None = None
) -> int | None:
    """Match a CommonMark link/image label from `[` at `start`, allowing nested images inside links."""
    stack: list[tuple[bool, int]] = []
    i, n = start + 1, len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in ASCII_PUNCT:
            i += 2
        elif ch == "`":
            i = _skip_code_span(text, i)
        elif ch == "<" and (comment := INLINE_HTML_COMMENT_RE.match(text, i)):
            i = comment.end()
        elif ch == "<" and (tag := INLINE_HTML_TAG_RE.match(text, i)):
            i = tag.end()
        elif ch == "!" and i + 1 < n and text[i + 1] == "[":
            stack.append((True, i + 1))
            i += 2
        elif ch == "[":
            stack.append((False, i))
            i += 1
        elif ch == "]":
            if not stack:
                return i
            is_image, open_pos = stack.pop()
            if i + 1 < n and text[i + 1] == "(" and (tail := _parse_inline_link_tail(text, i + 1)) is not None:
                if not is_image and not allow_nested_links:
                    return None
                i = tail[1]
                continue
            if ref_defs is not None and (
                ref_end := _match_ref_link_tail(text, text[open_pos + 1 : i], i, ref_defs)
            ) is not None:
                if not is_image and not allow_nested_links:
                    return None
                i = ref_end
                continue
            i += 1
        else:
            i += 1
    return None


def _scan_gfm_links(
    text: str, *, include_images: bool = False, ref_defs: set[str] | None = None
) -> list[MarkdownLink]:
    links: list[MarkdownLink] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in ASCII_PUNCT:
            i += 2
        elif ch == "`":
            i = _skip_code_span(text, i)
        elif ch == "<" and (comment := INLINE_HTML_COMMENT_RE.match(text, i)):
            i = comment.end()
        elif ch == "<" and (tag := INLINE_HTML_TAG_RE.match(text, i)):
            i = tag.end()
        elif ch == "!" and i + 1 < n and text[i + 1] == "[":
            close = _parse_link_label(text, i + 1, allow_nested_links=True, ref_defs=ref_defs)
            if close is not None:
                if close + 1 < n and text[close + 1] == "(" and (tail := _parse_inline_link_tail(text, close + 1)) is not None:
                    if include_images:
                        links.append(MarkdownLink(i, tail[1], text[i + 2 : close], tail[0], is_image=True))
                    i = tail[1]
                    continue
                if ref_defs is not None and (
                    ref_end := _match_ref_link_tail(text, text[i + 2 : close], close, ref_defs)
                ) is not None:
                    if include_images:
                        links.append(MarkdownLink(i, ref_end, text[i + 2 : close], "", is_image=True))
                    i = ref_end
                    continue
            i += 2
        elif ch == "[":
            close = _parse_link_label(text, i, allow_nested_links=False, ref_defs=ref_defs)
            if close is not None:
                if close + 1 < n and text[close + 1] == "(" and (tail := _parse_inline_link_tail(text, close + 1)) is not None:
                    links.append(MarkdownLink(i, tail[1], text[i + 1 : close], tail[0], is_image=False))
                    i = tail[1]
                    continue
                if ref_defs is not None and (
                    ref_end := _match_ref_link_tail(text, text[i + 1 : close], close, ref_defs)
                ) is not None:
                    links.append(MarkdownLink(i, ref_end, text[i + 1 : close], "", is_image=False))
                    i = ref_end
                    continue
            i += 1
        else:
            i += 1
    return links


def _parse_single_link(cell: str) -> MarkdownLink | None:
    stripped = cell.strip()
    links = _scan_gfm_links(stripped)
    return links[0] if len(links) == 1 and links[0].start == 0 and links[0].end == len(stripped) else None


def _resolve_in_repo(root: Path, repo_rel: str) -> Path | None:
    root_resolved = root.resolve()
    candidate = (root_resolved / repo_rel).resolve()
    return candidate if candidate.is_relative_to(root_resolved) and candidate.is_file() else None


def _normalize_index_target(raw_target: str) -> str | None:
    if not raw_target or raw_target.startswith(("http://", "https://", "mailto:", "/")) or "#" in raw_target:
        return None
    return posixpath.normpath(raw_target)


def _find_matching_paren(text: str, start: int) -> int | None:
    depth = 0
    for idx in range(start, len(text)):
        if text[idx] == "(":
            depth += 1
        elif text[idx] == ")":
            depth -= 1
            if depth == 0:
                return idx
    return None


def _split_clauses(cell: str, opaque_spans: list[tuple[int, int]]) -> tuple[list[_ClauseSlice], str | None]:
    """Split a supersession cell into `,` / sentence-`.` clauses while keeping link spans opaque."""
    span_by_start = {s: e for s, e in opaque_spans}
    clauses: list[_ClauseSlice] = []
    i, n = 0, len(cell)
    paren_depth, in_quotes = 0, False
    clause_start, prev_sep = 0, None

    while i < n:
        if i in span_by_start:
            i = span_by_start[i]
            continue
        ch = cell[i]
        if ch == "\\" and i + 1 < n and cell[i + 1] in ASCII_PUNCT:
            i += 2
            continue
        if not in_quotes and ch == "`":
            i = _skip_code_span(cell, i)
            continue
        if ch == '"':
            in_quotes = not in_quotes
            i += 1
            continue
        if not in_quotes:
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                if paren_depth == 0:
                    return clauses, f"unmatched closing ')' in {cell!r}"
                paren_depth -= 1
            elif paren_depth == 0 and (ch == "," or (ch == "." and (i + 1 == n or cell[i + 1].isspace()))):
                clauses.append(_ClauseSlice(clause_start, i, prev_sep))
                prev_sep = ch
                clause_start = i + 1
        i += 1

    if clause_start < n or prev_sep == ",":
        clauses.append(_ClauseSlice(clause_start, n, prev_sep))
    if in_quotes:
        return clauses, f"unclosed double quote in {cell!r}"
    if paren_depth != 0:
        return clauses, f"unclosed parenthetical in {cell!r}"
    return clauses, None


def _classify_clause_ref(before: str, after: str, fragment: str | None) -> tuple[bool, bool, str | None]:
    """Classify one clause's `<before> <ref> <after>` into `(is_partial, is_amends, problem)`."""
    prefix_partial, is_amends = False, False
    if WHOLE_PREFIX_RE.fullmatch(before):
        pass
    elif AMENDS_PREFIX_RE.fullmatch(before):
        prefix_partial, is_amends = True, True
    elif PART_OF_PREFIX_RE.fullmatch(before) and not WHOLE_OR_ALL_RE.search(before):
        prefix_partial = True
    else:
        return False, False, (
            f"unrecognized text {before!r} before the reference; write 'Supersedes <path>' "
            "for a whole replacement, or 'Amends <path>', 'the <parts> of <path>', "
            "'<path> §N', or '<link>#heading' for a partial amendment"
        )

    rest, suffix_partial, suffix_whole = after.lstrip(), False, False
    while rest:
        if sec := SECTION_SUFFIX_RE.match(rest):
            suffix_partial, rest = True, rest[sec.end() :].lstrip()
            continue
        if rest.startswith("("):
            if (close := _find_matching_paren(rest, 0)) is None:
                return False, False, "unclosed parenthetical after the reference"
            inner, rest = rest[1:close].strip(), rest[close + 1 :].lstrip()
            if WHOLE_PAREN_RE.fullmatch(inner):
                suffix_whole = True
            elif PARTIAL_PAREN_RE.fullmatch(inner) and not WHOLE_OR_EXC_RE.search(inner):
                suffix_partial = True
            elif dated := DATED_NOTE_RE.fullmatch(inner):
                if note := dated.group("note"):
                    if SCOPE_IN_NOTE_RE.search(note):
                        return False, False, f"disallowed scope qualification in dated note '({inner})'"
                    for field_item in note.split(","):
                        entry = field_item.strip()
                        if not DATED_NOTE_FIELD_RE.fullmatch(entry):
                            return False, False, (
                                f"unrecognized dated note field {entry!r} in '({inner})'; "
                                "use 'status <state>', 'design frozen', or 'written against <baseline>'"
                            )
            elif prefix_partial or suffix_partial or fragment is not None:
                if WHOLE_OR_EXC_RE.search(inner):
                    return False, False, f"contradictory or ambiguous qualification '({inner})'"
            else:
                return False, False, (
                    f"unrecognized parenthetical '({inner})' after the reference; use '(whole spec)', "
                    "'(whole draft)', a dated note like '(Nov 30)', or an explicit partial form"
                )
            continue
        return False, False, (
            f"unrecognized text {rest[:40]!r} after the reference; follow it with '(whole spec)', "
            "'§N', '(lines ...)', '(sections ...)', a dated note, or a delimiter"
        )

    is_partial = prefix_partial or suffix_partial or fragment is not None
    if suffix_whole and is_partial:
        return False, False, "marked both whole and partial"
    return is_partial, is_amends, None


def parse_supersession_cell(
    cell: str, source_dir: Path, root: Path = REPOSITORY
) -> tuple[list[SpecRef], list[str]]:
    """Extract `.md` refs from a supersession cell and reject unparsed/ambiguous syntax."""
    stripped_cell = cell.strip()
    if not stripped_cell or stripped_cell == "—":
        return [], []

    root_resolved = root.resolve()
    cell_errors: list[str] = []
    ref_spans: list[_CellRefSpan] = []

    for link in _scan_gfm_links(cell, include_images=True):
        if link.is_image:
            cell_errors.append(f"unsupported Markdown image syntax in {cell!r}")
            ref_spans.append(_CellRefSpan(link.start, link.end, None, None, "error"))
            continue
        raw_target = link.destination.strip()
        if raw_target.startswith(("http://", "https://", "mailto:")):
            ref_spans.append(_CellRefSpan(link.start, link.end, None, None, "external"))
            continue
        if not raw_target or raw_target.startswith(("#", "/")):
            cell_errors.append(f"malformed or unsupported link target {raw_target!r}")
            ref_spans.append(_CellRefSpan(link.start, link.end, None, None, "error"))
            continue
        path_part, raw_frag = raw_target.split("#", 1) if "#" in raw_target else (raw_target, None)
        if not path_part.endswith(".md"):
            cell_errors.append(f"unsupported non-Markdown link target {raw_target!r}")
            ref_spans.append(_CellRefSpan(link.start, link.end, None, None, "error"))
            continue
        resolved = (source_dir / path_part).resolve()
        try:
            repo_rel = resolved.relative_to(root_resolved).as_posix()
        except ValueError:
            repo_rel = path_part
        ref_spans.append(_CellRefSpan(link.start, link.end, repo_rel, raw_frag or None, "spec"))

    for match in PATH_REF_RE.finditer(cell):
        if any(not (match.end() <= span.start or match.start() >= span.end) for span in ref_spans):
            continue
        span_start, span_end = match.start(), match.end()
        if span_start > 0 and cell[span_start - 1] == "`" and span_end < len(cell) and cell[span_end] == "`":
            span_start, span_end = span_start - 1, span_end + 1
        raw = match.group(0)
        path_part, raw_frag = raw.split("#", 1) if "#" in raw else (raw, None)
        ref_spans.append(_CellRefSpan(span_start, span_end, posixpath.normpath(path_part), raw_frag or None, "spec"))

    ref_spans.sort(key=lambda span: span.start)
    opaque_spans = [(span.start, span.end) for span in ref_spans]

    chars = list(cell)
    for s, e in opaque_spans:
        chars[s:e] = [" "] * (e - s)
    residual = "".join(chars)

    residual_syntax_error = False
    if "[" in residual or "]" in residual:
        cell_errors.append(f"malformed or unsupported Markdown link syntax in {cell!r}")
        residual_syntax_error = True
    elif RAW_HTML_LINK_RE.search(residual):
        cell_errors.append(f"unsupported HTML or autolink syntax in {cell!r}")
        residual_syntax_error = True
    elif bare := BARE_MD_REF_RE.search(residual):
        cell_errors.append(f"unresolved relative Markdown reference {bare.group(0)!r}; use a Markdown link or repo-root path")
        residual_syntax_error = True
    if ";" in residual:
        cell_errors.append(f"disallowed semicolon ';' in supersession prose in {cell!r}")

    clauses, split_error = _split_clauses(cell, opaque_spans)
    if split_error is not None and not residual_syntax_error:
        cell_errors.append(split_error)

    refs: list[SpecRef] = []
    unrecognized_clauses: list[str] = []
    partial_unchanged_clauses: list[str] = []
    in_amends_sentence = False
    prev_sentence_was_partial = False

    for idx, clause in enumerate(clauses):
        if clause.sep_before == ".":
            in_amends_sentence = False
        clause_spans = [sp for sp in ref_spans if clause.start <= sp.start and sp.end <= clause.end]
        clause_text = cell[clause.start : clause.end].strip()

        if len(clause_spans) == 1:
            span = clause_spans[0]
            before = cell[clause.start : span.start].strip()
            after = cell[span.end : clause.end].strip()
            if span.kind == "error":
                in_amends_sentence = False
                prev_sentence_was_partial = False
                continue
            is_partial, is_amends, problem = _classify_clause_ref(before, after, span.fragment)
            if span.kind == "spec":
                assert span.repo_rel is not None
                refs.append(SpecRef(span.repo_rel, span.fragment, is_partial, problem))
            elif problem is not None:
                cell_errors.append(f"external citation clause {clause_text!r}: {problem}")
            in_amends_sentence = is_amends and problem is None
            prev_sentence_was_partial = is_partial and problem is None
            continue

        if len(clause_spans) > 1:
            cell_errors.append(f"multiple references in one clause without a ',' separator in {clause_text!r}")
            for span in clause_spans:
                if span.kind == "spec":
                    assert span.repo_rel is not None
                    refs.append(SpecRef(span.repo_rel, span.fragment, False, "multiple references in one clause"))
            in_amends_sentence = False
            prev_sentence_was_partial = False
            continue

        clause_residual = residual[clause.start : clause.end]
        if residual_syntax_error and (
            "[" in clause_residual
            or "]" in clause_residual
            or RAW_HTML_LINK_RE.search(clause_residual)
            or BARE_MD_REF_RE.search(clause_residual)
        ):
            in_amends_sentence = False
            prev_sentence_was_partial = False
            continue

        if not clause_text:
            cell_errors.append(f"empty clause in {cell!r}")
            in_amends_sentence = False
            continue

        if idx == 0 and NO_PRIOR_DRAFT_RE.fullmatch(clause_text):
            in_amends_sentence = False
            prev_sentence_was_partial = False
            continue
        if (paper := PAPER_CITATION_RE.fullmatch(clause_text)) and not WHOLE_CELL_EXC_RE.search(clause_text):
            where = paper.group("where")
            if not where or not SCOPE_IN_NOTE_RE.search(where):
                in_amends_sentence = False
                continue
        if (
            clause.sep_before == ","
            and in_amends_sentence
            and AMENDS_CONT_RE.fullmatch(clause_text)
            and not WHOLE_OR_EXC_RE.search(clause_text)
        ):
            continue
        if (
            clause.sep_before == "."
            and prev_sentence_was_partial
            and PARTIAL_UNCHANGED_RE.fullmatch(clause_text)
        ):
            partial_unchanged_clauses.append(clause_text)
            in_amends_sentence = False
            prev_sentence_was_partial = False
            continue

        unrecognized_clauses.append(clause_text)
        in_amends_sentence = False
        prev_sentence_was_partial = False

    has_whole_ref = any(not ref.is_partial and ref.problem is None for ref in refs)
    if has_whole_ref:
        for clause_text in partial_unchanged_clauses:
            cell_errors.append(
                f"disallowed scope qualification {clause_text!r} alongside whole replacement in {cell!r}"
            )
    for clause_text in unrecognized_clauses:
        excerpt = re.sub(r"\s+", " ", clause_text).strip("` ")
        if has_whole_ref and WHOLE_CELL_EXC_RE.search(clause_text):
            cell_errors.append(f"disallowed scope exception {excerpt!r} alongside whole replacement in {cell!r}")
        else:
            cell_errors.append(f"unrecognized or unconsumed clause {excerpt!r} in {cell!r}")

    return refs, cell_errors


def extract_spec_refs(cell: str, source_dir: Path, root: Path = REPOSITORY) -> list[SpecRef]:
    return parse_supersession_cell(cell, source_dir, root)[0]


def _is_unicode_punct(ch: str) -> bool:
    return ch in ASCII_PUNCT or unicodedata.category(ch).startswith("P")


def _resolve_emphasis(tokens: list[_InlineToken]) -> str:
    for c_idx, tok in enumerate(tokens):
        while isinstance(tok, _DelimToken) and tok.count > 0 and tok.can_close:
            opener_idx = None
            for o_idx in range(c_idx - 1, -1, -1):
                op = tokens[o_idx]
                if not isinstance(op, _DelimToken) or op.char != tok.char or op.count <= 0 or not op.can_open:
                    continue
                if tok.char == "~" and op.count != tok.count:
                    continue
                if tok.char != "~" and ((op.can_open and op.can_close) or (tok.can_open and tok.can_close)):
                    if (op.count + tok.count) % 3 == 0 and not (op.count % 3 == 0 and tok.count % 3 == 0):
                        continue
                opener_idx = o_idx
                break
            if opener_idx is None:
                break
            op = tokens[opener_idx]
            assert isinstance(op, _DelimToken)
            use = op.count if tok.char == "~" else (2 if op.count >= 2 and tok.count >= 2 else 1)
            op.count -= use
            tok.count -= use
            for mid in range(opener_idx + 1, c_idx):
                mid_tok = tokens[mid]
                if isinstance(mid_tok, _DelimToken):
                    mid_tok.can_open = mid_tok.can_close = False
    out: list[str] = []
    text_buf: list[str] = []
    for tok in tokens:
        if isinstance(tok, _TextToken) and not tok.literal:
            text_buf.append(tok.value)
            continue
        if text_buf:
            out.append(_decode_gfm_entities("".join(text_buf)))
            text_buf.clear()
        out.append(tok.value if isinstance(tok, _TextToken) else tok.char * tok.count)
    if text_buf:
        out.append(_decode_gfm_entities("".join(text_buf)))
    return "".join(out)


def _heading_plain_text(raw: str, ref_defs: set[str] | None = None) -> str:
    """Extract rendered plain text from CommonMark/GFM inline heading markup."""
    link_by_start = {link.start: link for link in _scan_gfm_links(raw, include_images=True, ref_defs=ref_defs)}
    tokens: list[_InlineToken] = []
    i, n = 0, len(raw)
    while i < n:
        ch = raw[i]
        if i in link_by_start:
            link = link_by_start[i]
            tokens.append(_TextToken(_heading_plain_text(link.label, ref_defs), literal=True))
            i = link.end
        elif ch == "\\" and i + 1 < n and raw[i + 1] in ASCII_PUNCT:
            tokens.append(_TextToken(raw[i + 1], literal=True))
            i += 2
        elif ch == "`":
            end = _skip_code_span(raw, i)
            ticks = len(raw[i:]) - len(raw[i:].lstrip("`"))
            inner = raw[i + ticks : end - ticks] if end > i + ticks and raw[end - ticks : end] == "`" * ticks else raw[i:end]
            if end > i + ticks and len(inner) >= 2 and inner[0] == " " and inner[-1] == " " and inner.strip():
                inner = inner[1:-1]
            tokens.append(_TextToken(inner, literal=True))
            i = end
        elif ch == "<" and (comment := INLINE_HTML_COMMENT_RE.match(raw, i)):
            i = comment.end()
        elif ch == "<" and (tag := INLINE_HTML_TAG_RE.match(raw, i)):
            i = tag.end()
        elif ch in "*_~":
            j = i + 1
            while j < n and raw[j] == ch:
                j += 1
            count = j - i
            prev_ch, next_ch = raw[i - 1] if i > 0 else " ", raw[j] if j < n else " "
            prev_p, next_p = _is_unicode_punct(prev_ch), _is_unicode_punct(next_ch)
            left = (not next_ch.isspace()) and ((not next_p) or prev_ch.isspace() or prev_p)
            right = (not prev_ch.isspace()) and ((not prev_p) or next_ch.isspace() or next_p)
            can_open = left if ch == "*" else (left and (not right or prev_p) if ch == "_" else left and count <= 2)
            can_close = right if ch == "*" else (right and (not left or next_p) if ch == "_" else right and count <= 2)
            tokens.append(_DelimToken(ch, count, can_open, can_close))
            i = j
        else:
            tokens.append(_TextToken(ch))
            i += 1
    return _resolve_emphasis(tokens)


def _slugify_heading(title: str, ref_defs: set[str] | None = None) -> str:
    return re.sub(r"[^\w\- ]", "", _heading_plain_text(title, ref_defs).strip().lower()).replace(" ", "-")


def _extract_tag_anchors(tag_match: re.Match[str], anchors: set[str]) -> None:
    tag_name = tag_match.group("tag").lower()
    for attr in HTML_ATTR_RE.finditer(tag_match.group("attrs")):
        attr_name = attr.group("name").lower()
        val = attr.group(2) or attr.group(3) or attr.group(4)
        if val and (attr_name == "id" or (tag_name == "a" and attr_name == "name")):
            anchors.add(html.unescape(val).lower())


def _is_mathml_html_integration(tag: re.Match[str]) -> bool:
    for attr in HTML_ATTR_RE.finditer(tag.group("attrs")):
        if attr.group("name").lower() == "encoding":
            val = attr.group(2) or attr.group(3) or attr.group(4) or ""
            return html.unescape(val).lower() in {"text/html", "application/xhtml+xml"}
    return False


def _push_html_excluded_tag(stack: list[tuple[str, str]], tag_name: str, self_closing: bool) -> None:
    if tag_name in {"svg", "math"}:
        if not self_closing:
            stack.append((tag_name, tag_name))
    elif tag_name in {"select", "template"}:
        stack.append((tag_name, tag_name))


def _step_html_open_tag(
    stack: list[tuple[str, str]], tag: re.Match[str], anchors: set[str]
) -> None:
    tag_name = tag.group("tag").lower()
    self_closing = tag.group(0).endswith("/>")
    if not stack:
        if tag_name in HTML_EXCLUDED_NESTING_TAGS:
            _push_html_excluded_tag(stack, tag_name, self_closing)
        elif tag_name in GFM_ALLOWED_HTML_TAGS:
            _extract_tag_anchors(tag, anchors)
        return
    _, top_mode = stack[-1]
    if top_mode == "select":
        if tag_name in HTML_SELECT_CLOSERS:
            stack.pop()
        elif tag_name == "template":
            stack.append(("template", "template"))
    elif top_mode == "svg":
        if self_closing:
            return
        if tag_name in SVG_HTML_INTEGRATION_TAGS:
            stack.append((tag_name, "svg-integration"))
        else:
            stack.append((tag_name, "svg"))
    elif top_mode == "math":
        if self_closing:
            return
        if tag_name in MATHML_TEXT_INTEGRATION_TAGS:
            stack.append((tag_name, "math-text-integration"))
        elif tag_name == "annotation-xml" and _is_mathml_html_integration(tag):
            stack.append((tag_name, "math-html-integration"))
        else:
            stack.append((tag_name, "math"))
    elif top_mode == "math-text-integration" and tag_name in MATHML_FOREIGN_CHILD_TAGS:
        if not self_closing:
            stack.append((tag_name, "math"))
    elif tag_name in HTML_EXCLUDED_NESTING_TAGS:
        _push_html_excluded_tag(stack, tag_name, self_closing)


def _step_html_close_tag(stack: list[tuple[str, str]], close_name: str) -> None:
    if not stack:
        return
    top_tag, top_mode = stack[-1]
    if top_mode in HTML_FOREIGN_MODES:
        for idx in range(len(stack) - 1, -1, -1):
            entry_tag, entry_mode = stack[idx]
            if entry_mode not in HTML_FOREIGN_MODES:
                break
            if entry_tag == close_name:
                del stack[idx:]
                return
        if close_name != "template":
            return
    if close_name == "template":
        for idx in range(len(stack) - 1, -1, -1):
            if stack[idx][1] == "template":
                del stack[idx:]
                return
        return
    if top_mode == "select":
        if close_name == "select":
            stack.pop()
    elif top_mode == "template":
        return
    elif top_mode in HTML_INTEGRATION_MODES:
        if close_name == top_tag:
            stack.pop()


def _collect_html_anchors(
    text: str, anchors: set[str], *, is_markdown: bool, ref_defs: set[str] | None = None
) -> None:
    if not is_markdown:
        text = GFM_TAGFILTER_RE.sub("&lt;", text)
    link_by_start = (
        {link.start: link for link in _scan_gfm_links(text, include_images=True, ref_defs=ref_defs)}
        if is_markdown
        else {}
    )
    html_stack: list[tuple[str, str]] = []
    i, n = 0, len(text)
    while i < n:
        if i in link_by_start:
            link = link_by_start[i]
            if not link.is_image and not html_stack:
                _collect_html_anchors(link.label, anchors, is_markdown=True, ref_defs=ref_defs)
            i = link.end
            continue
        ch = text[i]
        if (
            ch == "<"
            and html_stack
            and html_stack[-1][1] in HTML_FOREIGN_NAMESPACE_MODES
            and text.startswith("<![CDATA[", i)
        ):
            cdata_end = text.find("]]>", i + 9)
            i = cdata_end + 3 if cdata_end != -1 else n
        elif is_markdown and ch == "\\" and i + 1 < n and text[i + 1] in ASCII_PUNCT:
            i += 2
        elif is_markdown and ch == "`":
            i = _skip_code_span(text, i)
        elif ch == "<" and text.startswith("<!--", i):
            if comment := INLINE_HTML_COMMENT_RE.match(text, i):
                i = comment.end()
            elif not is_markdown:
                break
            else:
                i += 1
        elif ch == "<" and GFM_TAGFILTER_RE.match(text, i):
            i += 1
        elif ch == "<" and (close_tag := HTML_CLOSE_TAG_RE.match(text, i)):
            _step_html_close_tag(html_stack, close_tag.group("tag").lower())
            i = close_tag.end()
        elif ch == "<" and (tag := HTML_OPEN_TAG_RE.match(text, i)):
            _step_html_open_tag(html_stack, tag, anchors)
            i = tag.end()
        else:
            i += 1


def heading_anchors(path: Path) -> set[str]:
    """Anchors GitHub generates for rendered ATX/Setext headings, plus explicit HTML ids."""
    anchors, heading_ids, seen = set(), set(), {}
    blocks, ref_defs = _parse_markdown_document(path.read_text(encoding="utf-8", errors="replace"))
    for block in blocks:
        if isinstance(block, HeadingBlock):
            slug = _slugify_heading(block.raw_text, ref_defs)
            candidate, suffix = slug, seen.get(slug, 0)
            while candidate in heading_ids:
                suffix += 1
                candidate = f"{slug}-{suffix}"
            seen[slug] = suffix
            heading_ids.add(candidate)
            anchors.add(candidate)
            _collect_html_anchors(block.raw_text, anchors, is_markdown=True, ref_defs=ref_defs)
        elif isinstance(block, ParagraphBlock):
            _collect_html_anchors("\n".join(line for _, line in block.lines), anchors, is_markdown=True, ref_defs=ref_defs)
        elif isinstance(block, TableBlock):
            col_count = len(block.header)
            for cell in block.header:
                _collect_html_anchors(cell, anchors, is_markdown=True, ref_defs=ref_defs)
            for _, cells in block.rows:
                for cell in cells[:col_count]:
                    _collect_html_anchors(cell, anchors, is_markdown=True, ref_defs=ref_defs)
        elif isinstance(block, HtmlBlock) and block.html_type in (1, 2, 6, 7):
            _collect_html_anchors("\n".join(line for _, line in block.lines), anchors, is_markdown=False)
    return anchors


def parse_spec_metadata(path: Path) -> SpecMetadata:
    """Read Status/Supersedes/Superseded by from the leading top-level `Field | Value` GFM table."""
    for block in parse_markdown_blocks(path.read_text(encoding="utf-8", errors="replace")):
        if not block.top_level:
            continue
        if isinstance(block, HeadingBlock) and block.level >= 2:
            break
        if not isinstance(block, TableBlock) or block.lineno > 40:
            if isinstance(block, TableBlock):
                break
            continue
        hdr = [col.strip().lower() for col in block.header]
        if len(hdr) != 2 or hdr.count("field") != 1 or hdr.count("value") != 1:
            continue
        f_idx, v_idx = hdr.index("field"), hdr.index("value")
        status, supersedes, superseded_by, meta_errors = None, [], [], []
        for lineno, cells in block.rows:
            raw_key = cells[f_idx] if f_idx < len(cells) else ""
            key = re.sub(r"[\s-]+", " ", raw_key.strip().lower())
            if len(cells) != 2:
                if key in {"status", "supersedes", "superseded by"}:
                    meta_errors.append(f"line {lineno}: malformed metadata row for {raw_key.strip()!r} (expected 2 columns, got {len(cells)})")
                continue
            val = cells[v_idx].strip()
            if key == "status":
                if status is not None:
                    meta_errors.append(f"line {lineno}: duplicate '| Status |' metadata row")
                else:
                    status = val
            elif key == "supersedes":
                supersedes.append(val)
            elif key == "superseded by":
                superseded_by.append(val)
        return SpecMetadata(status, tuple(supersedes), tuple(superseded_by), tuple(meta_errors))
    return SpecMetadata(None, (), (), ())


class MetadataCache:
    """Parses each file's metadata, and its whole-replacement `Supersedes` targets, once per check run."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._metadata: dict[Path, SpecMetadata] = {}
        self._whole_supersedes: dict[Path, frozenset[str]] = {}

    def metadata(self, path: Path) -> SpecMetadata:
        key = path.resolve()
        if key not in self._metadata:
            self._metadata[key] = parse_spec_metadata(path)
        return self._metadata[key]

    def whole_supersedes(self, path: Path) -> frozenset[str]:
        """Repository-relative targets of the file's `Supersedes` entries without a section fragment."""
        key = path.resolve()
        if key not in self._whole_supersedes:
            self._whole_supersedes[key] = frozenset(
                ref.repo_rel
                for cell in self.metadata(path).supersedes_cells
                if cell
                for ref in extract_spec_refs(cell, path.parent, self.root)
                if not ref.is_partial
            )
        return self._whole_supersedes[key]


def validate_status_value(status: str) -> tuple[bool, str | None]:
    if status in VALID_SIMPLE_STATUSES:
        return True, None
    match = SUPERSEDED_BY_RE.match(status)
    return (True, match.group(1)) if match else (False, None)


def _check_ref_form(root: Path, owner: str, field: str, ref: SpecRef, errors: list[str]) -> None:
    if ref.problem is not None:
        errors.append(f"{owner}: {field} entry {ref.repo_rel!r}: {ref.problem}")
    if ref.fragment is not None:
        target = _resolve_in_repo(root, ref.repo_rel)
        if target is not None and unquote(ref.fragment).lower() not in heading_anchors(target):
            errors.append(f"{owner}: {field} link {ref.repo_rel}#{ref.fragment} does not match any heading in {ref.repo_rel}")


def _extract_section_rows(
    section_label: str,
    heading_lineno: int,
    section_blocks: list[MarkdownBlock],
    columns: tuple[str, ...],
    errors: list[str],
    required: bool,
) -> list[tuple[int, dict[str, str]]]:
    """Rows of the section's table. A section with no files to list may omit its table."""
    for block in section_blocks:
        if isinstance(block, ParagraphBlock):
            for lineno, line in block.lines:
                if _split_gfm_row(line) is not None:
                    errors.append(f"specs/INDEX.md:{lineno}: unexpected table row outside the {section_label} GFM table")
    tables = [b for b in section_blocks if isinstance(b, TableBlock)]
    if not tables:
        if required:
            errors.append(f"specs/INDEX.md:{heading_lineno}: {section_label} section is missing a valid GFM table (header row + delimiter row)")
        return []
    table, header = tables[0], tables[0].header
    missing_cols = [c for c in columns if header.count(c) != 1]
    for col in missing_cols:
        errors.append(f"specs/INDEX.md:{table.lineno}: {section_label} table must have exactly one {col!r} column (header: {header})")
    if missing_cols:
        return []
    for name in header:
        if name not in columns:
            errors.append(f"specs/INDEX.md:{table.lineno}: {section_label} table has unexpected column {name!r} (expected {list(columns)})")
    rows = []
    for lineno, cells in table.rows:
        if _is_delimiter_row(cells):
            errors.append(f"specs/INDEX.md:{lineno}: unexpected delimiter row inside {section_label} table")
        elif len(cells) != len(header):
            errors.append(f"specs/INDEX.md:{lineno}: {section_label} table row has {len(cells)} columns (expected {len(header)})")
        else:
            rows.append((lineno, dict(zip(header, cells))))
    for extra in tables[1:]:
        errors.append(f"specs/INDEX.md:{extra.lineno}: unexpected table row outside the {section_label} GFM table")
    return rows


def parse_index_tables(index_path: Path, required: frozenset[str] = frozenset(SECTION_SPECS)) -> IndexTables:
    """Parse the INDEX tables. Sections in `required` have files to list, so they need a table,
    and a missing Active Specifications section is an error only when "active" is required."""
    active: dict[str, ActiveRow] = {}
    superseded: dict[str, SupersededRow] = {}
    retired: dict[str, str] = {}
    errors: list[str] = []
    sections: dict[str, tuple[int, list[MarkdownBlock]]] = {}
    current: str | None = None

    for block in parse_markdown_blocks(index_path.read_text(encoding="utf-8")):
        if not block.top_level:
            continue
        if isinstance(block, HeadingBlock):
            new_sec: str | None = None
            if block.level == 2 and block.raw_text.startswith("Active Specifications"):
                new_sec = "active"
            elif block.level == 3 and block.raw_text.startswith("Superseded Binary Jolt Specs"):
                new_sec = "superseded"
            elif block.level == 3 and block.raw_text.startswith("Retired Binary Jolt Specs"):
                new_sec = "retired"
            elif block.level <= 3:
                current = None
                continue
            if new_sec is not None:
                if new_sec in sections:
                    errors.append(f"specs/INDEX.md:{block.lineno}: duplicate {SECTION_SPECS[new_sec][0]} section")
                    current = None
                else:
                    sections[new_sec] = (block.lineno, [])
                    current = new_sec
                continue
        if current is not None:
            sections[current][1].append(block)

    if "active" not in sections and "active" in required:
        errors.append("specs/INDEX.md: missing '## Active Specifications' section")

    for section_key, (heading_lineno, section_blocks) in sections.items():
        label, columns = SECTION_SPECS[section_key]
        for lineno, cells in _extract_section_rows(
            label, heading_lineno, section_blocks, columns, errors, section_key in required
        ):
            link, status_match = _parse_single_link(cells["Spec"]), BACKTICK_STATUS_RE.fullmatch(cells["Status"])
            if link is None or not status_match:
                errors.append(f"specs/INDEX.md:{lineno}: malformed table row (expected Markdown spec link and backticked status)")
                continue
            target = _normalize_index_target(link.destination.strip())
            if target is None:
                errors.append(f"specs/INDEX.md:{lineno}: invalid Spec link target {link.destination!r}")
                continue
            status = status_match.group(1)
            dest_map = {"active": active, "superseded": superseded, "retired": retired}[section_key]
            if target in dest_map:
                errors.append(f"specs/INDEX.md:{lineno}: duplicate {label} entry for {target}")
                continue
            if section_key == "active":
                active[target] = ActiveRow(status=status, supersession=cells["Supersession"])
            elif section_key == "superseded":
                superseded[target] = SupersededRow(status=status, target_cell=cells["Target"])
            else:
                retired[target] = status

    return IndexTables(active=active, superseded=superseded, retired=retired, errors=errors)


def _check_superseded_by_status_target(
    cache: MetadataCache,
    rel: str,
    target_rel: str,
    errors: list[str],
    whole_replacements: dict[str, set[str]] | None,
) -> None:
    if whole_replacements is not None:
        whole_replacements.setdefault(rel, set()).add(target_rel)
    target_path = _resolve_in_repo(cache.root, target_rel)
    if target_path is None:
        errors.append(f"{rel}: superseded-by target {target_rel!r} does not exist")
    elif rel not in cache.whole_supersedes(target_path):
        errors.append(f"{rel}: superseded-by {target_rel}, but {target_rel} does not list '{rel}' in its '| Supersedes |' row")


def _check_metadata_links(
    cache: MetadataCache,
    path: Path,
    status: str | None,
    errors: list[str],
    *,
    emit_meta_errors: bool,
    whole_replacements: dict[str, set[str]] | None = None,
) -> None:
    root = cache.root
    rel = path.relative_to(root).as_posix()
    meta = cache.metadata(path)
    if emit_meta_errors:
        errors.extend(f"{rel}: {err}" for err in meta.errors)
    if status is None and meta.status is not None:
        _, doc_target = validate_status_value(meta.status)
        if doc_target is not None:
            _check_superseded_by_status_target(cache, rel, doc_target, errors, whole_replacements)
    for field, cells in (("Supersedes", meta.supersedes_cells), ("Superseded by", meta.superseded_by_cells)):
        for cell in cells:
            if not cell:
                continue
            refs, cell_errors = parse_supersession_cell(cell, path.parent, root)
            errors.extend(f"{rel}: {field}: {err}" for err in cell_errors)
            for ref in refs:
                target_path = _resolve_in_repo(root, ref.repo_rel)
                if target_path is None:
                    errors.append(f"{rel}: {field} target {ref.repo_rel!r} does not exist")
                    if ref.problem is not None:
                        errors.append(f"{rel}: {field} entry {ref.repo_rel!r}: {ref.problem}")
                    continue
                _check_ref_form(root, rel, field, ref, errors)
                if ref.is_partial:
                    continue
                if whole_replacements is not None:
                    if field == "Supersedes":
                        whole_replacements.setdefault(ref.repo_rel, set()).add(rel)
                    else:
                        whole_replacements.setdefault(rel, set()).add(ref.repo_rel)
                if field == "Supersedes":
                    old_status, expected = cache.metadata(target_path).status, f"superseded-by: {rel}"
                    if old_status != expected:
                        errors.append(f"{rel}: lists Supersedes {ref.repo_rel}, but {ref.repo_rel} has status {old_status!r} instead of {expected!r}")
                else:
                    if status is not None and status != f"superseded-by: {ref.repo_rel}":
                        errors.append(f"{rel}: lists Superseded by {ref.repo_rel}, but has status {status!r} instead of {'superseded-by: ' + ref.repo_rel!r}")
                    if rel not in cache.whole_supersedes(target_path):
                        errors.append(f"{rel}: Superseded by {ref.repo_rel}, but {ref.repo_rel} does not list '{rel}' in its '| Supersedes |' row")


def _check_whole_replacement_dag(edges: dict[str, set[str]], errors: list[str]) -> None:
    """Reject self-replacements and cycles in the whole-replacement graph."""
    reported_cycles: set[tuple[str, ...]] = set()
    state: dict[str, int] = {}
    stack: list[str] = []
    pos_in_stack: dict[str, int] = {}

    def dfs(node: str) -> None:
        state[node] = 1
        pos_in_stack[node] = len(stack)
        stack.append(node)
        for nxt in sorted(edges.get(node, ())):
            if nxt == node:
                cycle_key = (node,)
                if cycle_key not in reported_cycles:
                    reported_cycles.add(cycle_key)
                    errors.append(f"{node}: whole-replacement cycle (self-replacement): {node} -> {node}")
                continue
            nxt_state = state.get(nxt, 0)
            if nxt_state == 1:
                cycle = stack[pos_in_stack[nxt] :]
                min_idx = min(range(len(cycle)), key=cycle.__getitem__)
                canonical = tuple(cycle[min_idx:] + cycle[:min_idx])
                if canonical not in reported_cycles:
                    reported_cycles.add(canonical)
                    chain = " -> ".join((*canonical, canonical[0]))
                    errors.append(f"{canonical[0]}: whole-replacement cycle: {chain}")
            elif nxt_state == 0:
                dfs(nxt)
        stack.pop()
        del pos_in_stack[node]
        state[node] = 2

    for start in sorted(edges):
        if state.get(start, 0) == 0:
            dfs(start)


def spec_inventory(specs_dir: Path) -> dict[str, list[str]]:
    """The spec files of each INDEX section, relative to `specs/`."""
    sup_dir, ret_dir = specs_dir / "archive" / "superseded", specs_dir / "archive" / "retired"
    return {
        "active": sorted(p.name for p in specs_dir.glob("*.md") if p.name not in NOT_SPECS),
        "superseded": sorted(f"archive/superseded/{p.name}" for p in sup_dir.glob("*.md")) if sup_dir.is_dir() else [],
        "retired": sorted(f"archive/retired/{p.name}" for p in ret_dir.glob("*.md")) if ret_dir.is_dir() else [],
    }


def _check_inventory(
    specs_dir: Path, inventory: dict[str, list[str]], tables: IndexTables, errors: list[str]
) -> tuple[list[str], list[str], list[str]]:
    """Every spec has one row. The index may also list `specs/TEMPLATE.md`."""
    active_files, sup_files, ret_files = inventory["active"], inventory["superseded"], inventory["retired"]

    for expected_files, indexed, missing_dst, unexpected_prefix in (
        (active_files, tables.active, "specs/INDEX.md", "specs/INDEX.md lists unexpected Active Specifications entry"),
        (sup_files, tables.superseded, "specs/INDEX.md Superseded archive table", "specs/INDEX.md Superseded table lists unexpected entry"),
        (ret_files, tables.retired, "specs/INDEX.md Retired archive table", "specs/INDEX.md Retired table lists unexpected entry"),
    ):
        errors.extend(f"specs/{item} is not listed in {missing_dst}" for item in sorted(set(expected_files) - set(indexed)))
        listed_template = {"TEMPLATE.md"} if (specs_dir / "TEMPLATE.md").is_file() else set()
        errors.extend(
            f"{unexpected_prefix} {item!r}" for item in sorted(set(indexed) - set(expected_files) - listed_template)
        )
    return active_files, sup_files, ret_files


def _check_superseded_target_cell(
    root: Path, specs_dir: Path, rel: str, target_rel: str | None, target_cell: str, errors: list[str]
) -> None:
    stripped = target_cell.strip()
    links, single = _scan_gfm_links(stripped), _parse_single_link(stripped)
    if not links:
        errors.append(f"{rel}: specs/INDEX.md Superseded table is missing a Markdown Target link")
        return
    if single is None:
        errors.append(f"{rel}: specs/INDEX.md Superseded table Target cell must contain only the single reciprocal Markdown link (got {stripped!r})")
        return
    link_target = single.destination.strip()
    if "#" in link_target:
        errors.append(f"{rel}: specs/INDEX.md Target link {link_target!r} must not include a section fragment")
    elif target_rel is not None:
        resolved = (specs_dir / link_target).resolve()
        if not resolved.is_relative_to(root.resolve()) or not resolved.is_file() or resolved != (root / target_rel).resolve():
            errors.append(f"{rel}: specs/INDEX.md Target link {link_target!r} does not resolve to {target_rel!r}")


def _check_spec_entry(
    cache: MetadataCache,
    specs_dir: Path,
    path: Path,
    tables: IndexTables,
    errors: list[str],
    whole_replacements: dict[str, set[str]],
) -> None:
    root = cache.root
    rel, rel_in_specs = path.relative_to(root).as_posix(), path.relative_to(specs_dir).as_posix()
    meta = cache.metadata(path)
    errors.extend(f"{rel}: {err}" for err in meta.errors)
    status = meta.status
    if status is None:
        errors.append(f"{rel}: missing '| Status | ... |' metadata row")
        return
    valid, target_rel = validate_status_value(status)
    if not valid:
        errors.append(f"{rel}: invalid status {status!r}; expected one of {sorted(VALID_SIMPLE_STATUSES)} or 'superseded-by: <path>'")
        return

    sup_dir, ret_dir = specs_dir / "archive" / "superseded", specs_dir / "archive" / "retired"
    if path.parent == specs_dir and path.name in tables.active:
        row = tables.active[path.name]
        if row.status != status:
            errors.append(f"{rel}: status {status!r} does not match specs/INDEX.md ({row.status!r})")
        file_sup = sorted(cache.whole_supersedes(path))
        index_refs, cell_errors = parse_supersession_cell(row.supersession, specs_dir, root)
        errors.extend(f"specs/INDEX.md: {rel} Supersession: {err}" for err in cell_errors)
        for ref in index_refs:
            if _resolve_in_repo(root, ref.repo_rel) is None:
                errors.append(f"{rel}: Supersession column in specs/INDEX.md references missing target {ref.repo_rel!r}")
                if ref.problem is not None:
                    errors.append(f"specs/INDEX.md: {rel} Supersession entry {ref.repo_rel!r}: {ref.problem}")
            else:
                _check_ref_form(root, "specs/INDEX.md", f"{rel} Supersession", ref, errors)
        index_sup = sorted({ref.repo_rel for ref in index_refs if not ref.is_partial})
        if file_sup != index_sup:
            errors.append(f"{rel}: Supersession column in specs/INDEX.md ({index_sup}) does not match file Supersedes ({file_sup})")
    elif path.parent == sup_dir:
        if target_rel is None:
            errors.append(f"{rel}: archived under specs/archive/superseded/ but status is {status!r} instead of 'superseded-by: <path>'")
        if rel_in_specs in tables.superseded:
            row = tables.superseded[rel_in_specs]
            if row.status != status:
                errors.append(f"{rel}: status {status!r} does not match specs/INDEX.md ({row.status!r})")
            _check_superseded_target_cell(root, specs_dir, rel, target_rel, row.target_cell, errors)
    elif path.parent == ret_dir:
        if status != "retired":
            errors.append(f"{rel}: archived under specs/archive/retired/ but status is {status!r} instead of 'retired'")
        if rel_in_specs in tables.retired and tables.retired[rel_in_specs] != status:
            errors.append(f"{rel}: status {status!r} does not match specs/INDEX.md ({tables.retired[rel_in_specs]!r})")

    if target_rel is not None:
        _check_superseded_by_status_target(cache, rel, target_rel, errors, whole_replacements)

    _check_metadata_links(cache, path, status, errors, emit_meta_errors=False, whole_replacements=whole_replacements)


def check_specs_index(root: Path = REPOSITORY) -> list[str]:
    specs_dir, index_path = root / "specs", root / "specs" / "INDEX.md"
    if not index_path.is_file():
        return ["missing specs/INDEX.md"]

    inventory = spec_inventory(specs_dir)
    tables = parse_index_tables(index_path, frozenset(key for key, files in inventory.items() if files))
    errors = list(tables.errors)
    whole_replacements: dict[str, set[str]] = {}
    cache = MetadataCache(root)
    active_files, sup_files, ret_files = _check_inventory(specs_dir, inventory, tables, errors)
    for path in [specs_dir / n for n in active_files] + [specs_dir / r for r in sup_files + ret_files]:
        _check_spec_entry(cache, specs_dir, path, tables, errors, whole_replacements)
    if (docs_dir := root / "docs").is_dir():
        for doc_path in sorted(docs_dir.rglob("*.md")):
            _check_metadata_links(
                cache, doc_path, None, errors, emit_meta_errors=True, whole_replacements=whole_replacements
            )
    _check_whole_replacement_dag(whole_replacements, errors)
    return errors


def main() -> int:
    errors = check_specs_index()
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    active_count = len(spec_inventory(REPOSITORY / "specs")["active"])
    print(f"specs/INDEX.md check passed ({active_count} active specs verified).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
