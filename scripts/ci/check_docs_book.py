#!/usr/bin/env python3
r"""Validate docs/book structure, SUMMARY chapters, relative links, and decision citations.

Supported book Markdown subset (pinned to CI's mdBook 0.4.10 / pulldown-cmark 0.7.2):
- Blocks: ATX and setext headings, paragraphs, blockquotes, bullet (`-`, `*`, `+`) and ordered
  (`1.`, `1)`) lists using pulldown-cmark 0.7.2's `list_nesting` interruption and marker-padding
  rules, fenced and indented code blocks, thematic breaks, standalone link reference definitions,
  and HTML comments. Raw non-comment HTML blocks are rejected.
- Heading anchors: renders inline heading HTML (`<em>`, `<strong>`, `<code>`, `<del>`, `<a>`,
  `<img>`, inline HTML including comments, and HTML entities) with pulldown-cmark 0.7.2's
  byte-level URL escaping and mdBook's relative `.md` -> `.html` link rewrite, then runs
  mdBook 0.4.10's `id_from_content` (omitting anchors for multiline headings whose rendered HTML
  contains a newline, stripping only `em`/`code`/`strong` tags and the five HTML entities
  `&lt;`, `&gt;`, `&amp;`, `&#39;`, `&quot;`, ASCII-only lowercasing, one `-` per whitespace
  character, and `-N` duplicate suffixes). Passing `--rendered-dir` verifies rendered HTML
  whole-document `id`/`name` targets (plus HTML's `#top` fallback) and relative `<a href>`
  destinations inside `<main>` directly and cross-checks `<main>` heading anchors.
- SUMMARY.md: optional leading `#` title, prefix unbulleted chapter links, numbered chapter lists
  and `#` part headings (rejecting multiple sibling nested lists under one parent chapter), and
  suffix unbulleted chapter links (rejecting any list or `#` heading after suffix chapters).
  Chapter paths decode `%20` to spaces like mdBook and must not contain `#` fragments.
- Links and decisions: validates relative file/anchor links (inline, reference, and shortcut) and
  `D<N>` citations outside code spans and HTML comments against `decisions.md` `### D<N>` headings.
- Design level: rejects repository file paths in headings and paragraphs outside a chapter's
  closing `## In the code` section, caps Rust item paths (`a::b`) outside it, and caps that
  section's length. Fenced and indented code blocks are not checked.
- Math: inside `\\(...\\)` and `\\[...\\]`, rejects an `_` after a non-alphanumeric character and
  any `*` unless escaped, since Markdown can pair them into emphasis, and rejects a single
  backslash before punctuation such as `\,` or `\{`, which Markdown drops.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import dataclass, field
import html
from html.parser import HTMLParser
from pathlib import Path
import re
import string
import sys
import unicodedata
import urllib.parse

ROOT = Path(__file__).resolve().parents[2]
BOOK_DIR = ROOT / "docs" / "book"

ATX_HEADING_RE = re.compile(r"^(#{1,6})(?:[ \t]+(.*?))?[ \t]*$")
SETEXT_UNDERLINE_RE = re.compile(r"^(=+|-+)[ \t]*$")
DECISION_ID_RE = re.compile(r"^D[0-9]+$")
HR_RE = re.compile(r"^(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})$")
LIST_ITEM_RE = re.compile(r"^([-*+]|([0-9]{1,9})([.)]))(?=[ \t]|$)")
DECISION_RE = re.compile(r"\b(D[0-9]+)\b")
FENCE_RE = re.compile(r"^(`{3,}|~{3,})(.*)$")

# The book stays at the design level: file paths and Rust item paths belong only in the
# optional closing "In the code" section, which stays short.
CODE_SECTION_TITLE = "in the code"
CODE_SECTION_MAX_WORDS = 120
ITEM_PATHS_PER_PAGE_MAX = 6
URL_RE = re.compile(r"[a-z][a-z0-9+.-]*://\S+", re.IGNORECASE)
REPO_PATH_RE = re.compile(
    r"(?<![\w-])(?:\.github|BinaryJoltQed|crates|cuda|examples|fixtures|scripts|specs)/[\w{},.*/-]*"
    r"|(?<![\w-])docs/(?!book\b)[\w{},.*/-]*"
    r"|[\w{},/-]*\w\.(?:rs|cu|cuh|lean)\b"
)
ITEM_PATH_RE = re.compile(r"\b[A-Za-z_]\w*(?:::[A-Za-z_]\w*)+")

# Markdown runs before MathJax. It drops the backslash of `\,` and `\{`, and an `_` after a
# non-alphanumeric character or a `*` can open emphasis across two formulas.
MATH_SPAN_RE = re.compile(r"\\\\\((.*?)\\\\\)|\\\\\[(.*?)\\\\\]", re.S)
MATH_EMPHASIS_RE = re.compile(r"(?<![A-Za-z0-9\\])_|(?<!\\)\*")
MATH_BLOCK_MARKER_RE = re.compile(r"\s*(?:[-+*>]|#{1,6}|\d{1,9}[.)])(?:\s|$)")
MATH_LOST_ESCAPE_RE = re.compile(r"(?<!\\)\\([ !#$%&,:;>{|}])")

HTML_TYPE1_START_RE = re.compile(r"^<(?:pre|script|style|textarea)(?:[\s>]|$)", re.IGNORECASE)
HTML_TYPE1_END_RE = re.compile(r"</(?:pre|script|style|textarea)>", re.IGNORECASE)
HTML_COMMENT_START_RE = re.compile(r"^<!--")
HTML_TYPE3_START_RE = re.compile(r"^<\?")
HTML_TYPE4_START_RE = re.compile(r"^<![A-Za-z]")
HTML_TYPE5_START_RE = re.compile(r"^<!\[CDATA\[")
HTML_TYPE6_TAGS = (
    "address|article|aside|base|basefont|blockquote|body|caption|center|col|colgroup|"
    "dd|details|dialog|dir|div|dl|dt|fieldset|figcaption|figure|footer|form|frame|"
    "frameset|h[1-6]|head|header|hr|html|iframe|legend|li|link|main|menu|menuitem|"
    "nav|noframes|ol|optgroup|option|p|param|search|section|summary|table|tbody|td|"
    "tfoot|th|thead|title|tr|track|ul"
)
HTML_TYPE6_START_RE = re.compile(
    rf"^</?(?:{HTML_TYPE6_TAGS})(?:[ \t]|$|/?>)", re.IGNORECASE
)
INLINE_HTML_TAG_PATTERN = (
    r"<[A-Za-z][A-Za-z0-9-]*(?:\s+[A-Za-z_:][A-Za-z0-9_.:-]*"
    r"(?:\s*=\s*(?:[^\s\"'=<>`]+|'[^']*'|\"[^\"]*\"))?)*\s*/?>"
    r"|</[A-Za-z][A-Za-z0-9-]*\s*>"
)
INLINE_HTML_TAG_RE = re.compile(rf"^(?:{INLINE_HTML_TAG_PATTERN})")
INLINE_AUTOLINK_RE = re.compile(
    r"^<([A-Za-z][A-Za-z0-9+.-]{1,31}:[^\s<>]*|"
    r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*)>"
)
HTML_ENTITY_RE = re.compile(
    r"^&(?:#[0-9]{1,7}|#[xX][0-9A-Fa-f]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});"
)
HTML_TYPE7_START_RE = re.compile(rf"^(?:{INLINE_HTML_TAG_PATTERN})[ \t]*$")

HTML_BLOCK_ENDS = {
    "type1": lambda line: bool(HTML_TYPE1_END_RE.search(line)),
    "comment": lambda line: "-->" in line,
    "type3": lambda line: "?>" in line,
    "type4": lambda line: ">" in line,
    "type5": lambda line: "]]>" in line,
}
HTML_BLANK_END = "blank"

SCHEME_LINK_RE = re.compile(r"^[a-z][a-z0-9+.-]*:")
MD_LINK_RE = re.compile(r"(?P<link>.*)\.md(?P<anchor>#.*)?")
HTML_HREF_SRC_RE = re.compile(r'(<(?:a|img) [^>]*?(?:src|href)=")([^"]+?)"')
MDBOOK_ID_STRIP_SUBSTRINGS = (
    "<em>",
    "</em>",
    "<code>",
    "</code>",
    "<strong>",
    "</strong>",
    "&lt;",
    "&gt;",
    "&amp;",
    "&#39;",
    "&quot;",
)


def normalize_ref_label(label: str) -> str:
    """Normalize a CommonMark reference-link label."""
    return re.sub(r"\s+", " ", label.strip()).lower()


def _code_span_end(text: str, start: int) -> int | None:
    """Return the offset after the code span opened at text[start], or None if unclosed."""
    n = len(text)
    j = start
    while j < n and text[j] == "`":
        j += 1
    ticks = j - start
    search = j
    while search < n:
        pos = text.find("`" * ticks, search)
        if pos == -1:
            return None
        end = pos + ticks
        if text[pos - 1] != "`" and (end == n or text[end] != "`"):
            return end
        search = pos + 1
    return None


def _backtick_run_end(text: str, start: int) -> int:
    j = start
    while j < len(text) and text[j] == "`":
        j += 1
    return j


def mask_inline_code(text: str) -> str:
    """Replace inline backtick code spans with spaces while preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "\\" and i + 1 < n and text[i + 1] in string.punctuation:
            out.append(text[i : i + 2])
            i += 2
            continue
        if text[i] == "`":
            end = _code_span_end(text, i)
            if end is not None:
                out.append("".join("\n" if ch == "\n" else " " for ch in text[i:end]))
                i = end
                continue
            end = _backtick_run_end(text, i)
            out.append(text[i:end])
            i = end
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def strip_inline_comments(text: str) -> str:
    """Remove inline `<!-- -->` comments outside code spans, keeping newlines."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "\\" and i + 1 < n and text[i + 1] in string.punctuation:
            out.append(text[i : i + 2])
            i += 2
            continue
        if text[i] == "`":
            end = _code_span_end(text, i)
            if end is None:
                end = _backtick_run_end(text, i)
            out.append(text[i:end])
            i = end
            continue
        if text.startswith("<!--", i):
            close = text.find("-->", i + 4)
            if close != -1:
                out.append("\n" * text.count("\n", i, close + 3))
                i = close + 3
                continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _parse_destination(
    text: str, pos: int, *, stop_at_unmatched_rparen: bool
) -> tuple[str, int] | None:
    n = len(text)
    if pos >= n:
        return None
    if text[pos] == "<":
        i = pos + 1
        while i < n:
            ch = text[i]
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch in ("<", "\n"):
                return None
            if ch == ">":
                return text[pos + 1 : i].strip(), i + 1
            i += 1
        return None
    i = pos
    depth = 0
    while i < n:
        ch = text[i]
        if ch in (" ", "\t", "\n", "\r"):
            break
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth == 0:
                if stop_at_unmatched_rparen:
                    break
                return None
            depth -= 1
        i += 1
    if i == pos or depth != 0:
        return None
    return text[pos:i], i


def _parse_link_title(text: str, pos: int) -> tuple[str, int] | None:
    n = len(text)
    if pos >= n or text[pos] not in ('"', "'", "("):
        return None
    opener = text[pos]
    closer = ")" if opener == "(" else opener
    i = pos + 1
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if opener == "(" and ch == "(":
            return None
        if ch == closer:
            return text[pos + 1 : i], i + 1
        i += 1
    return None


def _try_parse_ref_def(
    chunk: list[tuple[int, str]],
) -> tuple[str, int, str, str, int, bool] | None:
    """Parse one CommonMark link reference definition at the start of a paragraph."""
    block = "\n".join(line for _, line in chunk)
    offsets: list[int] = []
    cursor = 0
    for _, line in chunk:
        offsets.append(cursor)
        cursor += len(line) + 1

    n = len(block)
    i = 0
    spaces = 0
    while i < n and block[i] == " " and spaces < 3:
        i += 1
        spaces += 1
    if i >= n or block[i] != "[":
        return None

    label_start = i + 1
    i = label_start
    label_end = -1
    while i < n:
        ch = block[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "[":
            return None
        if ch == "]":
            label_end = i
            break
        i += 1
    if label_end == -1 or label_end + 1 >= n or block[label_end + 1] != ":":
        return None
    raw_label = block[label_start:label_end]
    if not raw_label.strip():
        return None

    i = label_end + 2
    while i < n and block[i] in (" ", "\t"):
        i += 1
    if i < n and block[i] == "\n":
        i += 1
        while i < n and block[i] in (" ", "\t"):
            i += 1

    parsed = _parse_destination(block, i, stop_at_unmatched_rparen=False)
    if parsed is None:
        return None
    dest, dest_end = parsed

    def _rest_of_line_blank(pos: int) -> int | None:
        j = pos
        while j < n and block[j] in (" ", "\t"):
            j += 1
        if j == n or block[j] == "\n":
            return j
        return None

    end_pos = _rest_of_line_blank(dest_end)
    has_title = False
    title = ""
    title_start = dest_end
    while title_start < n and block[title_start] in (" ", "\t"):
        title_start += 1
    had_newline = title_start < n and block[title_start] == "\n"
    if had_newline:
        title_start += 1
        while title_start < n and block[title_start] in (" ", "\t"):
            title_start += 1

    if title_start > dest_end and title_start < n and block[title_start] in ('"', "'", "("):
        parsed_title = _parse_link_title(block, title_start)
        if parsed_title is not None:
            raw_title, title_end = parsed_title
            after_title = _rest_of_line_blank(title_end)
            if after_title is not None:
                end_pos = after_title
                has_title = True
                title = raw_title
            elif not had_newline:
                return None

    if end_pos is None:
        return None

    line_idx = bisect_right(offsets, max(end_pos - 1, 0)) - 1
    consumed = line_idx + 1
    return normalize_ref_label(raw_label), chunk[0][0], dest, title, consumed, has_title


@dataclass
class _LineCursor:
    """Line scanner with 4-column CommonMark tab stops and partial tab expansion."""

    raw: str
    pos: int = 0
    col: int = 0
    pad: int = 0

    def is_blank(self) -> bool:
        return not self.raw[self.pos :].strip()

    def indent(self) -> int:
        c = self.col + self.pad
        i = self.pos
        n = len(self.raw)
        while i < n:
            ch = self.raw[i]
            if ch == " ":
                c += 1
            elif ch == "\t":
                c += 4 - (c % 4)
            else:
                break
            i += 1
        return c - self.col

    def consume_ws(self, max_cols: int | None = None) -> int:
        consumed = 0
        if self.pad:
            take = self.pad if max_cols is None else min(self.pad, max_cols)
            self.pad -= take
            self.col += take
            consumed += take
            if max_cols is not None and consumed == max_cols:
                return consumed
        n = len(self.raw)
        while self.pos < n:
            ch = self.raw[self.pos]
            if ch == " ":
                if max_cols is not None and consumed >= max_cols:
                    break
                self.pos += 1
                self.col += 1
                consumed += 1
            elif ch == "\t":
                width = 4 - (self.col % 4)
                if max_cols is not None and consumed + width > max_cols:
                    take = max_cols - consumed
                    self.pos += 1
                    self.col += take
                    self.pad = width - take
                    consumed += take
                    break
                self.pos += 1
                self.col += width
                consumed += width
            else:
                break
        return consumed

    def rest(self) -> str:
        return (" " * self.pad) + self.raw[self.pos :]

    def rest_after_ws(self) -> str:
        i = self.pos
        n = len(self.raw)
        while i < n and self.raw[i] in (" ", "\t"):
            i += 1
        return self.raw[i:]

    def advance_chars(self, count: int) -> None:
        self.pos += count
        self.col += count


@dataclass
class HeadingBlock:
    level: int
    lineno: int
    text: str


@dataclass
class ParagraphBlock:
    lines: list[tuple[int, str]] = field(default_factory=list)


@dataclass
class ThematicBreakBlock:
    lineno: int


@dataclass
class CodeBlock:
    lineno: int
    indented: bool
    fence_char: str = ""
    fence_len: int = 0


@dataclass
class HtmlBlock:
    lineno: int
    kind: str

    @property
    def is_comment(self) -> bool:
        return self.kind == "comment"


@dataclass
class ListItemBlock:
    lineno: int
    padding: int
    children: list[Block] = field(default_factory=list)


@dataclass
class ListBlock:
    delim: str
    children: list[ListItemBlock] = field(default_factory=list)


@dataclass
class BlockQuoteBlock:
    children: list[Block] = field(default_factory=list)


@dataclass
class DocumentBlock:
    children: list[Block] = field(default_factory=list)


Block = (
    HeadingBlock
    | ParagraphBlock
    | ThematicBreakBlock
    | CodeBlock
    | HtmlBlock
    | ListItemBlock
    | ListBlock
    | BlockQuoteBlock
    | DocumentBlock
)


@dataclass
class ParsedDocument:
    root: DocumentBlock
    ref_defs: dict[str, tuple[int, str, str]]
    raw_html_lines: list[int]


def _parse_atx_heading(rest: str) -> tuple[int, str] | None:
    match = ATX_HEADING_RE.match(rest)
    if match is None:
        return None
    level = len(match.group(1))
    content = (match.group(2) or "").strip()
    if content:
        trimmed = content.rstrip("#")
        if not trimmed or trimmed[-1] in (" ", "\t"):
            content = trimmed.strip()
    return level, content


def _html_block_kind(rest: str, *, interrupts_para: bool) -> str | None:
    if HTML_TYPE1_START_RE.match(rest):
        return "type1"
    if HTML_COMMENT_START_RE.match(rest):
        return "comment"
    if HTML_TYPE3_START_RE.match(rest):
        return "type3"
    if HTML_TYPE4_START_RE.match(rest):
        return "type4"
    if HTML_TYPE5_START_RE.match(rest):
        return "type5"
    if HTML_TYPE6_START_RE.match(rest) or (
        not interrupts_para and HTML_TYPE7_START_RE.match(rest)
    ):
        return HTML_BLANK_END
    return None


@dataclass
class _ListMarker:
    ordered: bool
    delim: str
    num: int
    marker_len: int
    is_empty: bool


def _match_list_marker(rest: str) -> _ListMarker | None:
    match = LIST_ITEM_RE.match(rest)
    if match is None:
        return None
    token = match.group(1)
    after = rest[len(token) :]
    is_empty = not after.strip()
    if match.group(2) is not None:
        return _ListMarker(
            ordered=True,
            delim=match.group(3),
            num=int(match.group(2)),
            marker_len=len(token),
            is_empty=is_empty,
        )
    return _ListMarker(
        ordered=False,
        delim=token,
        num=0,
        marker_len=len(token),
        is_empty=is_empty,
    )


def _consume_list_marker(cursor: _LineCursor, marker: _ListMarker) -> int:
    """Advance `cursor` past a list marker and return pulldown-cmark 0.7.2's content padding."""
    pre_indent = cursor.consume_ws()
    cursor.advance_chars(marker.marker_len)
    if marker.is_empty:
        had_ws = cursor.consume_ws() > 0
        if not marker.ordered:
            # pulldown-cmark 0.7.2 scanners.rs#L223-L224: bullet markers always pass
            # `pre_indent + 2` (both `  -` and `  - ` yield padding 4).
            return pre_indent + 2
        # scanners.rs#L237-L238: ordered markers add 1 only when trailing whitespace exists.
        return pre_indent + marker.marker_len + (1 if had_ws else 0)
    ws_cols = cursor.indent()
    if ws_cols >= 5:
        cursor.consume_ws(1)
        return pre_indent + marker.marker_len + 1
    cursor.consume_ws(ws_cols)
    return pre_indent + marker.marker_len + ws_cols


def _can_interrupt_para_by_list(
    marker: _ListMarker, *, in_list: bool, next_line_is_blank: bool
) -> bool:
    """Match pulldown-cmark 0.7.2 parse.rs#L886-L895 (`interrupt_paragraph_by_list`)."""
    if in_list:
        return True
    is_empty_list = marker.is_empty and next_line_is_blank
    return (not is_empty_list) and (
        marker.delim in ("*", "-") or (marker.ordered and marker.num == 1)
    )


def _extract_leading_ref_defs(
    para: ParagraphBlock, ref_defs: dict[str, tuple[int, str, str]]
) -> None:
    while para.lines:
        parsed = _try_parse_ref_def(para.lines)
        if parsed is None:
            break
        label, start_lineno, target, title, consumed, _ = parsed
        ref_defs.setdefault(label, (start_lineno, target, title))
        del para.lines[:consumed]


def parse_markdown(text: str) -> ParsedDocument:
    """Parse CommonMark block structure once for all book checks."""
    root = DocumentBlock()
    stack: list[Block] = [root]
    ref_defs: dict[str, tuple[int, str, str]] = {}
    raw_html_lines: list[int] = []
    # pulldown-cmark 0.7.2 parse.rs#L1128-L1168: `list_nesting` increments when a list opens and
    # decrements only in `finish_list` (not when `pop` closes a list inside an outer container).
    list_nesting = 0
    finishable_list_idx: int | None = None

    def close_from(idx: int) -> None:
        nonlocal list_nesting, finishable_list_idx
        while len(stack) > idx:
            popped_idx = len(stack) - 1
            node = stack.pop()
            if isinstance(node, ParagraphBlock):
                _extract_leading_ref_defs(node, ref_defs)
            elif isinstance(node, ListBlock) and popped_idx == finishable_list_idx:
                list_nesting -= 1
                finishable_list_idx = None

    def append_child(parent: Block, child: Block) -> None:
        if isinstance(parent, ListBlock):
            assert isinstance(child, ListItemBlock)
            parent.children.append(child)
        elif isinstance(parent, (DocumentBlock, BlockQuoteBlock, ListItemBlock)):
            parent.children.append(child)

    lines = text.splitlines()
    for line_idx, raw in enumerate(lines):
        lineno = line_idx + 1
        next_line_is_blank = (line_idx + 1 >= len(lines)) or (not lines[line_idx + 1].strip())
        cursor = _LineCursor(raw)
        matched_idx = 0
        consumed_by_leaf = False
        finishable_list_idx = None

        for idx in range(1, len(stack)):
            node = stack[idx]
            if isinstance(node, BlockQuoteBlock):
                if cursor.indent() <= 3 and cursor.rest_after_ws().startswith(">"):
                    cursor.consume_ws()
                    cursor.advance_chars(1)
                    if cursor.indent() > 0:
                        cursor.consume_ws(1)
                    matched_idx = idx
                else:
                    break
            elif isinstance(node, ListBlock):
                matched_idx = idx
            elif isinstance(node, ListItemBlock):
                if cursor.is_blank():
                    # CommonMark §5.2 Example 280: an empty list item ends at the following blank line.
                    if not node.children:
                        break
                    cursor.consume_ws(node.padding)
                    matched_idx = idx
                elif cursor.indent() >= node.padding:
                    cursor.consume_ws(node.padding)
                    matched_idx = idx
                else:
                    break
            elif isinstance(node, CodeBlock):
                if node.indented:
                    if cursor.is_blank():
                        matched_idx = idx
                        consumed_by_leaf = True
                    elif cursor.indent() >= 4:
                        cursor.consume_ws(4)
                        matched_idx = idx
                        consumed_by_leaf = True
                else:
                    matched_idx = idx
                    consumed_by_leaf = True
                    if cursor.indent() <= 3:
                        closing = FENCE_RE.match(cursor.rest_after_ws())
                        if (
                            closing is not None
                            and closing.group(1)[0] == node.fence_char
                            and len(closing.group(1)) >= node.fence_len
                            and not closing.group(2).strip()
                        ):
                            stack.pop()
                break
            elif isinstance(node, HtmlBlock):
                if node.kind == HTML_BLANK_END:
                    if cursor.is_blank():
                        break
                    matched_idx = idx
                    consumed_by_leaf = True
                else:
                    matched_idx = idx
                    consumed_by_leaf = True
                    if HTML_BLOCK_ENDS[node.kind](cursor.rest()):
                        stack.pop()
                break
            elif isinstance(node, ParagraphBlock):
                break

        if consumed_by_leaf:
            continue

        if cursor.is_blank():
            close_from(matched_idx + 1)
            continue

        has_open_para = isinstance(stack[-1], ParagraphBlock)
        all_containers_matched = (matched_idx == len(stack) - 1) or (
            has_open_para and matched_idx == len(stack) - 2
        )
        # pulldown-cmark 0.7.2 consumes a link reference definition as a standalone block,
        # so once complete (and not extended by a title line) it does not stay open as a paragraph.
        if has_open_para:
            para = stack[-1]
            assert isinstance(para, ParagraphBlock)
            parsed_ref = _try_parse_ref_def(para.lines)
            if parsed_ref is not None and parsed_ref[4] == len(para.lines):
                _, _, _, _, _, has_title = parsed_ref
                extends_ref = False
                if all_containers_matched and not has_title:
                    next_line = (lineno, cursor.rest())
                    extended = _try_parse_ref_def(para.lines + [next_line])
                    if extended is not None and extended[4] == len(para.lines) + 1:
                        extends_ref = True
                    elif cursor.rest_after_ws()[:1] in ('"', "'", "("):
                        extends_ref = True
                if not extends_ref:
                    label, start_lineno, target, title, _, _ = parsed_ref
                    ref_defs.setdefault(label, (start_lineno, target, title))
                    stack.pop()
                    parent = stack[-1]
                    assert isinstance(parent, (DocumentBlock, BlockQuoteBlock, ListItemBlock))
                    parent.children.pop()
                    has_open_para = False
                    all_containers_matched = matched_idx == len(stack) - 1
        if not has_open_para:
            close_from(matched_idx + 1)

        finishable_list_idx = matched_idx if isinstance(stack[matched_idx], ListBlock) else None
        container_idx = matched_idx
        while True:
            container = stack[container_idx]
            cur_indent = cursor.indent()
            rest = cursor.rest_after_ws()

            if isinstance(container, ListBlock):
                if cur_indent <= 3 and not HR_RE.match(rest):
                    marker = _match_list_marker(rest)
                    if marker is not None:
                        padding = _consume_list_marker(cursor, marker)
                        item = ListItemBlock(lineno=lineno, padding=padding)
                        if marker.delim == container.delim:
                            close_from(container_idx + 1)
                            append_child(container, item)
                            stack.append(item)
                        else:
                            close_from(container_idx)
                            lst = ListBlock(delim=marker.delim)
                            append_child(stack[container_idx - 1], lst)
                            append_child(lst, item)
                            stack.append(lst)
                            list_nesting += 1
                            finishable_list_idx = None
                            stack.append(item)
                        container_idx = len(stack) - 1
                        has_open_para = False
                        all_containers_matched = True
                        if marker.is_empty:
                            break
                        continue
                container_idx -= 1
                if not has_open_para:
                    close_from(container_idx + 1)
                continue

            if cur_indent <= 3:
                # pulldown-cmark 0.7.2 scanners.rs#L608-L614 (`scan_blockquote_start`) requires `> `
                # to interrupt an open paragraph, whereas `scan_blockquote_marker` accepts bare `>`.
                if rest.startswith(">") and (not has_open_para or rest.startswith("> ")):
                    close_from(container_idx + 1)
                    cursor.consume_ws()
                    cursor.advance_chars(1)
                    if cursor.indent() > 0:
                        cursor.consume_ws(1)
                    quote = BlockQuoteBlock()
                    append_child(stack[container_idx], quote)
                    stack.append(quote)
                    container_idx = len(stack) - 1
                    has_open_para = False
                    all_containers_matched = True
                    if cursor.is_blank():
                        break
                    continue

                atx = _parse_atx_heading(rest)
                if atx is not None:
                    close_from(container_idx + 1)
                    level, heading_text = atx
                    append_child(
                        stack[container_idx],
                        HeadingBlock(level=level, lineno=lineno, text=heading_text),
                    )
                    break

                fence_match = FENCE_RE.match(rest)
                if fence_match is not None and not (
                    fence_match.group(1)[0] == "`" and "`" in fence_match.group(2)
                ):
                    close_from(container_idx + 1)
                    fence_token = fence_match.group(1)
                    code = CodeBlock(
                        lineno=lineno,
                        indented=False,
                        fence_char=fence_token[0],
                        fence_len=len(fence_token),
                    )
                    append_child(stack[container_idx], code)
                    stack.append(code)
                    break

                html_kind = _html_block_kind(rest, interrupts_para=has_open_para)
                if html_kind is not None:
                    close_from(container_idx + 1)
                    html = HtmlBlock(lineno=lineno, kind=html_kind)
                    if not html.is_comment:
                        raw_html_lines.append(lineno)
                    append_child(stack[container_idx], html)
                    if html_kind == HTML_BLANK_END or not HTML_BLOCK_ENDS[html_kind](rest):
                        stack.append(html)
                    break

                if has_open_para and all_containers_matched and SETEXT_UNDERLINE_RE.match(rest):
                    para = stack[-1]
                    assert isinstance(para, ParagraphBlock)
                    _extract_leading_ref_defs(para, ref_defs)
                    if para.lines:
                        raw_lines = [line.lstrip(" \t") for _, line in para.lines]
                        raw_lines[-1] = raw_lines[-1].rstrip(" \t")
                        heading = HeadingBlock(
                            level=1 if rest[0] == "=" else 2,
                            lineno=para.lines[0][0],
                            text="\n".join(raw_lines),
                        )
                        parent = stack[-2]
                        assert isinstance(parent, (DocumentBlock, BlockQuoteBlock, ListItemBlock))
                        parent.children[-1] = heading
                        stack.pop()
                        break

                if HR_RE.match(rest):
                    close_from(container_idx + 1)
                    append_child(stack[container_idx], ThematicBreakBlock(lineno=lineno))
                    break

                marker = _match_list_marker(rest)
                if marker is not None and (
                    not has_open_para
                    or _can_interrupt_para_by_list(
                        marker,
                        in_list=list_nesting > 0,
                        next_line_is_blank=next_line_is_blank,
                    )
                ):
                    close_from(container_idx + 1)
                    padding = _consume_list_marker(cursor, marker)
                    lst = ListBlock(delim=marker.delim)
                    item = ListItemBlock(lineno=lineno, padding=padding)
                    append_child(stack[container_idx], lst)
                    append_child(lst, item)
                    stack.append(lst)
                    list_nesting += 1
                    finishable_list_idx = None
                    stack.append(item)
                    container_idx = len(stack) - 1
                    has_open_para = False
                    all_containers_matched = True
                    if marker.is_empty:
                        break
                    continue

            elif not has_open_para:
                close_from(container_idx + 1)
                cursor.consume_ws(4)
                code = CodeBlock(lineno=lineno, indented=True)
                append_child(stack[container_idx], code)
                stack.append(code)
                break

            if has_open_para:
                para = stack[-1]
                assert isinstance(para, ParagraphBlock)
                para.lines.append((lineno, cursor.rest()))
            else:
                para = ParagraphBlock(lines=[(lineno, cursor.rest())])
                append_child(stack[container_idx], para)
                stack.append(para)
            break

    finishable_list_idx = None
    close_from(1)
    return ParsedDocument(root=root, ref_defs=ref_defs, raw_html_lines=raw_html_lines)


def _iter_blocks(node: Block) -> list[Block]:
    out: list[Block] = []
    if isinstance(node, (DocumentBlock, BlockQuoteBlock, ListItemBlock)):
        for child in node.children:
            out.append(child)
            out.extend(_iter_blocks(child))
    elif isinstance(node, ListBlock):
        for item in node.children:
            out.append(item)
            out.extend(_iter_blocks(item))
    return out


@dataclass
class _DelimRun:
    char: str
    orig: int
    rem: int
    can_open: bool
    can_close: bool
    open_tags: list[str] = field(default_factory=list)
    close_tags: list[str] = field(default_factory=list)


def _is_md_punct(ch: str | None) -> bool:
    return ch is not None and (ch in string.punctuation or unicodedata.category(ch).startswith("P"))


def _escape_html(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


_HREF_QUOTE_SAFE = "!#$%&'()*+,-./:;=?@"
_ASCII_WS_NO_NL = (" ", "\t", "\x0b", "\x0c")


def _escape_href(url: str) -> str:
    """Match pulldown-cmark 0.7.2 `escape::escape_href` (`src/escape.rs#L28-L78`)."""
    quoted = urllib.parse.quote(url, safe=_HREF_QUOTE_SAFE).replace("~", "%7E")
    return quoted.replace("&", "&amp;").replace("'", "&#x27;")


def _unescape_md_string(text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in string.punctuation:
            out.append(text[i + 1])
            i += 2
            continue
        if ch == "&":
            entity = HTML_ENTITY_RE.match(text[i:])
            if entity is not None:
                out.append(html.unescape(entity.group(0)))
                i += entity.end()
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _adjust_mdbook_href(dest: str) -> str:
    """Match mdBook 0.4.10 `utils::adjust_links` for normal per-chapter rendering (`path = None`)."""
    if dest.startswith("#") or SCHEME_LINK_RE.match(dest):
        return dest
    match = MD_LINK_RE.search(dest)
    if match is not None:
        return f"{match.group('link')}.html{match.group('anchor') or ''}"
    return dest


def _fix_inline_html_links(raw_html: str) -> str:
    return HTML_HREF_SRC_RE.sub(
        lambda m: f'{m.group(1)}{_adjust_mdbook_href(m.group(2))}"', raw_html
    )


def _render_inline_html(
    text: str,
    ref_defs: dict[str, tuple[int, str, str]] | None = None,
    *,
    plain_alt: bool = False,
) -> str:
    """Render inline heading HTML as pulldown-cmark 0.7.2 + mdBook 0.4.10 emit it."""
    tokens: list[str | _DelimRun] = []
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in string.punctuation:
            tokens.append(_escape_html(text[i + 1]))
            i += 2
            continue
        if ch == "\\" and i + 1 < n and text[i + 1] == "\n":
            tokens.append(" " if plain_alt else "<br />\n")
            i += 2
            while i < n and text[i] in _ASCII_WS_NO_NL:
                i += 1
            continue
        if ch in _ASCII_WS_NO_NL:
            j = i
            while j < n and text[j] in _ASCII_WS_NO_NL:
                j += 1
            if j - i >= 2 and j < n and text[j] == "\n":
                # pulldown-cmark 0.7.2 parse.rs#L716-L753 & scanners.rs#L327-L329 trim 2+
                # `is_ascii_whitespace_no_nl` bytes into HardBreak, whereas a single trailing
                # whitespace byte stays in the text before SoftBreak.
                tokens.append(" " if plain_alt else "<br />\n")
                i = j + 1
                while i < n and text[i] in _ASCII_WS_NO_NL:
                    i += 1
                continue
            tokens.append(text[i:j])
            i = j
            continue
        if ch == "\n":
            tokens.append(" " if plain_alt else "\n")
            i += 1
            while i < n and text[i] in _ASCII_WS_NO_NL:
                i += 1
            continue
        if ch == "`":
            end = _code_span_end(text, i)
            if end is not None:
                ticks = _backtick_run_end(text, i) - i
                inner = text[i + ticks : end - ticks].replace("\n", " ")
                if len(inner) >= 2 and inner[0] == " " and inner[-1] == " " and inner.strip(" "):
                    inner = inner[1:-1]
                escaped = _escape_html(inner)
                tokens.append(escaped if plain_alt else f"<code>{escaped}</code>")
                i = end
                continue
            end = _backtick_run_end(text, i)
            tokens.append(_escape_html(text[i:end]))
            i = end
            continue
        if ch == "!" and i + 1 < n and text[i + 1] == "[":
            close = _find_closing_bracket(text, i + 1)
            if close is not None:
                alt_src = text[i + 2 : close]
                parsed_link = _resolve_link_suffix(text, close + 1, alt_src, ref_defs)
                if parsed_link is not None:
                    dest, title, after = parsed_link
                    alt_text = _render_inline_html(alt_src, ref_defs, plain_alt=True)
                    if plain_alt:
                        tokens.append(alt_text)
                    else:
                        href = _escape_href(_adjust_mdbook_href(_unescape_md_string(dest)))
                        title_text = _unescape_md_string(title) if title else ""
                        title_attr = f' title="{_escape_html(title_text)}"' if title_text else ""
                        tokens.append(f'<img src="{href}" alt="{alt_text}"{title_attr} />')
                    i = after
                    continue
        if ch == "[":
            close = _find_closing_bracket(text, i)
            if close is not None:
                label = text[i + 1 : close]
                parsed_link = _resolve_link_suffix(text, close + 1, label, ref_defs)
                if parsed_link is not None:
                    dest, title, after = parsed_link
                    inner_html = _render_inline_html(label, ref_defs, plain_alt=plain_alt)
                    if plain_alt:
                        tokens.append(inner_html)
                    else:
                        href = _escape_href(_adjust_mdbook_href(_unescape_md_string(dest)))
                        title_text = _unescape_md_string(title) if title else ""
                        title_attr = f' title="{_escape_html(title_text)}"' if title_text else ""
                        tokens.append(f'<a href="{href}"{title_attr}>{inner_html}</a>')
                    i = after
                    continue
        if ch == "<":
            if text.startswith("<!--", i):
                close_comment = text.find("-->", i + 4)
                if close_comment != -1:
                    if not plain_alt:
                        tokens.append(text[i : close_comment + 3])
                    i = close_comment + 3
                    continue
            auto = INLINE_AUTOLINK_RE.match(text[i:])
            if auto is not None:
                target = auto.group(1)
                escaped = _escape_html(target)
                if plain_alt:
                    tokens.append(escaped)
                elif ":" in target and ("@" not in target or target.index(":") < target.index("@")):
                    tokens.append(f'<a href="{_escape_href(target)}">{escaped}</a>')
                else:
                    tokens.append(f'<a href="mailto:{_escape_href(target)}">{escaped}</a>')
                i += auto.end()
                continue
            tag = INLINE_HTML_TAG_RE.match(text[i:])
            if tag is not None:
                if not plain_alt:
                    tokens.append(_fix_inline_html_links(tag.group(0)))
                i += tag.end()
                continue
        if ch == "&":
            entity = HTML_ENTITY_RE.match(text[i:])
            if entity is not None:
                tokens.append(_escape_html(html.unescape(entity.group(0))))
                i += entity.end()
                continue
        if ch in ("*", "_", "~"):
            j = i
            while j < n and text[j] == ch:
                j += 1
            count = j - i
            prev_ch = text[i - 1] if i > 0 else None
            next_ch = text[j] if j < n else None
            prev_ws = prev_ch is None or prev_ch.isspace()
            next_ws = next_ch is None or next_ch.isspace()
            prev_punct = _is_md_punct(prev_ch)
            next_punct = _is_md_punct(next_ch)
            left_flanking = not next_ws and (not next_punct or prev_ws or prev_punct)
            right_flanking = not prev_ws and (not prev_punct or next_ws or next_punct)
            if ch == "_":
                can_open = left_flanking and (not right_flanking or prev_punct)
                can_close = right_flanking and (not left_flanking or next_punct)
            else:
                can_open = left_flanking
                can_close = right_flanking
            tokens.append(_DelimRun(ch, count, count, can_open, can_close))
            i = j
            continue
        tokens.append(_escape_html(ch))
        i += 1

    # Match CommonMark emphasis (`*`, `_`) and GFM strikethrough (`~`, `~~`) delimiter runs.
    for close_idx, closer in enumerate(tokens):
        if not isinstance(closer, _DelimRun) or not closer.can_close:
            continue
        while closer.rem > 0:
            open_idx = -1
            for cand_idx in range(close_idx - 1, -1, -1):
                opener = tokens[cand_idx]
                if (
                    not isinstance(opener, _DelimRun)
                    or opener.char != closer.char
                    or not opener.can_open
                    or opener.rem == 0
                ):
                    continue
                if closer.char == "~":
                    if opener.orig != closer.orig or opener.orig > 2:
                        continue
                elif (
                    (opener.can_close or closer.can_open)
                    and (opener.orig + closer.orig) % 3 == 0
                    and (opener.orig % 3 != 0 or closer.orig % 3 != 0)
                ):
                    continue
                open_idx = cand_idx
                break
            if open_idx == -1:
                break
            opener = tokens[open_idx]
            assert isinstance(opener, _DelimRun)
            if closer.char == "~":
                used = opener.rem
                tag_name = "del"
            elif opener.rem >= 2 and closer.rem >= 2:
                used = 2
                tag_name = "strong"
            else:
                used = 1
                tag_name = "em"
            opener.rem -= used
            closer.rem -= used
            if not plain_alt:
                opener.open_tags.insert(0, f"<{tag_name}>")
                closer.close_tags.append(f"</{tag_name}>")
            for mid_idx in range(open_idx + 1, close_idx):
                mid = tokens[mid_idx]
                if isinstance(mid, _DelimRun):
                    mid.can_open = False
                    mid.can_close = False

    parts: list[str] = []
    for tok in tokens:
        if isinstance(tok, str):
            parts.append(tok)
        else:
            parts.append("".join(tok.close_tags))
            if tok.rem:
                parts.append(tok.char * tok.rem)
            parts.append("".join(tok.open_tags))
    return "".join(parts)


def _resolve_link_suffix(
    text: str,
    pos: int,
    label: str,
    ref_defs: dict[str, tuple[int, str, str]] | None,
) -> tuple[str, str, int] | None:
    n = len(text)
    if pos < n and text[pos] == "(":
        return _parse_inline_destination_with_title(text, pos + 1)
    if pos < n and text[pos] == "[":
        k = pos + 1
        while k < n:
            if text[k] == "\\" and k + 1 < n:
                k += 2
                continue
            if text[k] == "[":
                return None
            if text[k] == "]":
                raw_ref = text[pos + 1 : k]
                ref_label = normalize_ref_label(raw_ref if raw_ref.strip() else label)
                if ref_defs is not None and ref_label in ref_defs:
                    _, dest, title = ref_defs[ref_label]
                    return dest, title, k + 1
                return None
            k += 1
        return None
    if ref_defs is not None and label.strip():
        ref_label = normalize_ref_label(label)
        if ref_label in ref_defs:
            _, dest, title = ref_defs[ref_label]
            return dest, title, pos
    return None


def slugify_heading(
    title: str, ref_defs: dict[str, tuple[int, str, str]] | None = None
) -> str | None:
    """Compute mdBook 0.4.10's `id_from_content` anchor slug, or None when unanchored."""
    rendered = _render_inline_html(title, ref_defs)
    if "\n" in rendered:
        # mdBook 0.4.10 hbs_renderer.rs#L753 matches `<h(\d)>(.*?)</h\d>` without `(?s)`,
        # so headings whose rendered HTML spans multiple lines receive no `id` attribute.
        return None
    for sub in MDBOOK_ID_STRIP_SUBSTRINGS:
        rendered = rendered.replace(sub, "")
    trimmed = rendered.strip().lstrip("#").strip()
    out: list[str] = []
    for ch in trimmed:
        if ch.isalnum() or ch in ("_", "-"):
            out.append(chr(ord(ch) + 32) if "A" <= ch <= "Z" else ch)
        elif ch.isspace():
            out.append("-")
    return "".join(out)


def collect_anchors(doc: ParsedDocument) -> set[str]:
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    for block in _iter_blocks(doc.root):
        if not isinstance(block, HeadingBlock):
            continue
        base = slugify_heading(block.text, doc.ref_defs)
        if base is None:
            continue
        seen = counts.get(base, 0)
        counts[base] = seen + 1
        anchors.add(base if seen == 0 else f"{base}-{seen}")
    return anchors


def collect_defined_decisions(doc: ParsedDocument) -> set[str]:
    defined: set[str] = set()
    for block in _iter_blocks(doc.root):
        if not isinstance(block, HeadingBlock) or block.level != 3:
            continue
        title = strip_inline_comments(block.text).strip()
        if DECISION_ID_RE.match(title):
            defined.add(title)
    return defined


def _parse_inline_destination_with_title(text: str, pos: int) -> tuple[str, str, int] | None:
    """Parse the body of an inline link '(...)' starting right after '('."""
    n = len(text)
    i = pos
    while i < n and text[i] in (" ", "\t", "\n", "\r"):
        i += 1
    if i >= n:
        return None
    if text[i] == ")":
        return "", "", i + 1
    parsed = _parse_destination(text, i, stop_at_unmatched_rparen=True)
    if parsed is None:
        return None
    dest, i = parsed
    title = ""
    ws_start = i
    while i < n and text[i] in (" ", "\t", "\n", "\r"):
        i += 1
    if i > ws_start and i < n and text[i] in ('"', "'", "("):
        parsed_title = _parse_link_title(text, i)
        if parsed_title is None:
            return None
        title, i = parsed_title
        while i < n and text[i] in (" ", "\t", "\n", "\r"):
            i += 1
    if i < n and text[i] == ")":
        return dest, title, i + 1
    return None


def _parse_inline_destination(text: str, pos: int) -> tuple[str, int] | None:
    parsed = _parse_inline_destination_with_title(text, pos)
    if parsed is None:
        return None
    return parsed[0], parsed[2]


def _find_closing_bracket(text: str, start: int) -> int | None:
    i = start + 1
    n = len(text)
    depth = 0
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "`":
            end = _code_span_end(text, i)
            i = end if end is not None else _backtick_run_end(text, i)
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            if depth == 0:
                return i
            depth -= 1
        i += 1
    return None


def _parse_exact_summary_link(item_text: str) -> tuple[str, str] | None:
    """Parse a single inline, reference, or shortcut Markdown link spanning all of `item_text`."""
    text = item_text.strip()
    if not text.startswith("["):
        return None
    close_bracket = _find_closing_bracket(text, 0)
    if close_bracket is None:
        return None
    label_text = text[1:close_bracket]
    j = close_bracket + 1
    n = len(text)
    if j < n and text[j] == "(":
        parsed = _parse_inline_destination(text, j + 1)
        if parsed is not None and parsed[1] == n:
            return "inline", parsed[0]
        return None
    if j < n and text[j] == "[":
        k = j + 1
        while k < n:
            if text[k] == "\\" and k + 1 < n:
                k += 2
                continue
            if text[k] == "[":
                return None
            if text[k] == "]":
                if k != n - 1:
                    return None
                raw_ref = text[j + 1 : k]
                return "ref", raw_ref if raw_ref.strip() else label_text
            k += 1
        return None
    if j == n and label_text.strip():
        return "shortcut", label_text
    return None


def extract_links(
    text: str,
) -> tuple[list[tuple[int, str]], list[tuple[int, str]], list[tuple[int, str]]]:
    """Extract (inline_links, ref_links, shortcut_candidates) with opening-bracket offsets."""
    inline_links: list[tuple[int, str]] = []
    ref_links: list[tuple[int, str]] = []
    shortcut_links: list[tuple[int, str]] = []
    open_stack: list[int] = []
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "[":
            open_stack.append(i)
            i += 1
            continue
        if ch == "]" and open_stack:
            start = open_stack.pop()
            label_text = text[start + 1 : i]
            j = i + 1
            if j < n and text[j] == "(":
                parsed = _parse_inline_destination(text, j + 1)
                if parsed is not None:
                    dest, after = parsed
                    inline_links.append((start, dest))
                    i = after
                    continue
            if j < n and text[j] == "[":
                k = j + 1
                close_ref = -1
                while k < n:
                    if text[k] == "\\" and k + 1 < n:
                        k += 2
                        continue
                    if text[k] == "[":
                        break
                    if text[k] == "]":
                        close_ref = k
                        break
                    k += 1
                if close_ref != -1:
                    raw_ref = text[j + 1 : close_ref]
                    ref_links.append((start, raw_ref if raw_ref.strip() else label_text))
                    i = close_ref + 1
                    continue
            if label_text.strip():
                shortcut_links.append((start, label_text))
            i = j
            continue
        i += 1

    return inline_links, ref_links, shortcut_links


def validate_relative_target(
    rel_page: Path,
    page: Path,
    lineno: int,
    raw_target: str,
    src_dir: Path,
    anchor_cache: dict[Path, set[str]] | None,
    errors: list[str],
) -> None:
    if not raw_target or raw_target.startswith(("http://", "https://", "mailto:")):
        return
    if raw_target.startswith("#"):
        target_file = page
        anchor = raw_target[1:]
    elif "#" in raw_target:
        file_part, anchor = raw_target.split("#", 1)
        target_file = (page.parent / file_part.replace("%20", " ")).resolve()
    else:
        target_file = (page.parent / raw_target.replace("%20", " ")).resolve()
        anchor = ""
    if not target_file.is_file():
        errors.append(f"{rel_page}:{lineno}: broken link '{raw_target}'")
        return
    if (
        not raw_target.startswith("#")
        and target_file.suffix.lower() == ".md"
        and target_file.stem.lower() == "readme"
        and target_file.is_relative_to(src_dir)
    ):
        errors.append(
            f"{rel_page}:{lineno}: broken mdBook README link '{raw_target}' "
            f"(mdBook rewrites '{target_file.name}' to '{target_file.stem}.html' "
            "while publishing 'index.html')"
        )
        return
    if anchor and anchor_cache is not None and target_file in anchor_cache:
        if (
            not _is_html_top_fragment(anchor)
            and anchor not in anchor_cache[target_file]
            and urllib.parse.unquote(anchor) not in anchor_cache[target_file]
        ):
            errors.append(
                f"{rel_page}:{lineno}: missing anchor '#{anchor}' in "
                f"'{target_file.relative_to(src_dir)}'"
            )


def parse_summary_chapter_target(
    item_text: str,
    ref_defs: dict[str, tuple[int, str, str]],
    lineno: int,
    errors: list[str],
    *,
    allow_unrecognized_as_error: bool = True,
) -> tuple[bool, str | None]:
    """Parse one mdBook chapter link; returns (matched_link_syntax, target_or_none)."""
    parsed = _parse_exact_summary_link(item_text)
    if parsed is not None:
        kind, value = parsed
        if kind == "inline":
            # mdBook allows draft chapters written as `[Title]()`.
            return True, (value if value else None)
        if kind == "ref":
            label = normalize_ref_label(value)
            if label not in ref_defs:
                errors.append(f"SUMMARY.md:{lineno}: undefined reference link '{value}'")
                return True, None
            return True, ref_defs[label][1]
        if kind == "shortcut":
            label = normalize_ref_label(value)
            if label in ref_defs:
                return True, ref_defs[label][1]

    if allow_unrecognized_as_error:
        errors.append(f"SUMMARY.md:{lineno}: invalid chapter entry '{item_text}'")
    return False, None


def parse_summary(
    summary_path: Path,
    src_dir: Path,
    errors: list[str],
) -> set[Path]:
    """Parse SUMMARY.md using mdBook's chapter grammar and return resolved chapter paths."""
    doc = parse_markdown(summary_path.read_text(encoding="utf-8"))
    for html_lineno in doc.raw_html_lines:
        errors.append(f"SUMMARY.md:{html_lineno}: raw HTML block is not supported in docs/book")

    ref_defs = doc.ref_defs
    seen_targets: set[Path] = set()

    def record_target(raw_target: str | None, lineno: int) -> None:
        if raw_target is None:
            return
        if raw_target.startswith(("http://", "https://", "mailto:", "#")):
            errors.append(f"SUMMARY.md:{lineno}: chapter target must be a local file '{raw_target}'")
            return
        if "#" in raw_target:
            errors.append(
                f"SUMMARY.md:{lineno}: chapter target must not contain a fragment '{raw_target}'"
            )
            return
        # mdBook 0.4.10 summary.rs#L336 decodes `%20` to a space in chapter paths.
        target_path = (src_dir / raw_target.replace("%20", " ")).resolve()
        if not target_path.is_file():
            errors.append(f"SUMMARY.md:{lineno}: missing chapter '{raw_target}'")
            return
        if target_path.stat().st_size == 0:
            errors.append(f"SUMMARY.md:{lineno}: empty chapter '{raw_target}'")
        if target_path in seen_targets:
            errors.append(f"SUMMARY.md:{lineno}: duplicate chapter '{raw_target}'")
        seen_targets.add(target_path)

    def check_heading(heading: HeadingBlock) -> None:
        heading_text = mask_inline_code(strip_inline_comments(heading.text))
        inline_links, ref_links, shortcut_links = extract_links(heading_text)
        has_shortcut_ref = any(
            normalize_ref_label(label) in ref_defs for _, label in shortcut_links
        )
        if inline_links or ref_links or has_shortcut_ref:
            errors.append(
                f"SUMMARY.md:{heading.lineno}: linked heading is not a valid mdBook chapter; "
                "use a list item '- [Title](path.md)'"
            )

    def walk_list(lst: ListBlock) -> None:
        for item in lst.children:
            saw_chapter_para = False
            reported_missing_chapter = False
            saw_nested_list = False
            for child in item.children:
                if isinstance(child, ParagraphBlock):
                    if not child.lines:
                        continue
                    item_lineno = child.lines[0][0]
                    item_text = strip_inline_comments(
                        "\n".join(line for _, line in child.lines)
                    ).strip()
                    if not item_text:
                        continue
                    if saw_chapter_para:
                        errors.append(
                            f"SUMMARY.md:{item_lineno}: unrecognized SUMMARY entry '{item_text}'"
                        )
                        continue
                    saw_chapter_para = True
                    _, raw_target = parse_summary_chapter_target(
                        item_text, ref_defs, item_lineno, errors
                    )
                    record_target(raw_target, item_lineno)
                elif isinstance(child, ListBlock):
                    if not saw_chapter_para and not reported_missing_chapter:
                        errors.append(f"SUMMARY.md:{item.lineno}: invalid chapter entry ''")
                        reported_missing_chapter = True
                    if saw_nested_list:
                        nested_lineno = child.children[0].lineno if child.children else item.lineno
                        errors.append(
                            f"SUMMARY.md:{nested_lineno}: multiple nested lists under one parent "
                            "chapter overwrite earlier nested items in mdBook"
                        )
                    saw_nested_list = True
                    walk_list(child)
                elif isinstance(child, CodeBlock) and child.indented:
                    errors.append(
                        f"SUMMARY.md:{child.lineno}: indented code block is not a valid mdBook chapter"
                    )
                elif isinstance(child, HeadingBlock):
                    check_heading(child)
                elif isinstance(child, (HtmlBlock, CodeBlock, ThematicBreakBlock)):
                    continue
                elif isinstance(child, BlockQuoteBlock):
                    errors.append(f"SUMMARY.md:{item.lineno}: unrecognized SUMMARY entry '>'")
            if not saw_chapter_para and not reported_missing_chapter:
                errors.append(f"SUMMARY.md:{item.lineno}: invalid chapter entry ''")

    # mdBook 0.4.10 summary.rs#L234-L385 parses: optional leading H1 title, prefix chapters,
    # numbered parts/lists, then suffix chapters (after which lists and H1 headings fail).
    phase = "prefix"
    saw_initial_block = False
    in_numbered_first = False

    for block in doc.root.children:
        if isinstance(block, HtmlBlock):
            if phase == "numbered":
                in_numbered_first = False
            continue
        if isinstance(block, ParagraphBlock) and not block.lines:
            continue
        if isinstance(block, ThematicBreakBlock):
            saw_initial_block = True
            if phase == "numbered":
                in_numbered_first = False
            continue
        if isinstance(block, HeadingBlock):
            check_heading(block)
            if block.level == 1:
                if not saw_initial_block:
                    saw_initial_block = True
                    continue
                if phase == "suffix":
                    errors.append(
                        f"SUMMARY.md:{block.lineno}: suffix chapters cannot be followed by a "
                        "part heading"
                    )
                    continue
                phase = "numbered"
                in_numbered_first = True
            elif phase == "numbered":
                in_numbered_first = False
            saw_initial_block = True
            continue
        saw_initial_block = True
        if isinstance(block, CodeBlock):
            if phase == "numbered":
                in_numbered_first = False
            if block.indented:
                errors.append(
                    f"SUMMARY.md:{block.lineno}: indented code block is not a valid mdBook chapter"
                )
            continue
        if isinstance(block, ListBlock):
            if phase == "suffix":
                list_lineno = block.children[0].lineno if block.children else 1
                errors.append(
                    f"SUMMARY.md:{list_lineno}: suffix chapters cannot be followed by a list"
                )
                continue
            phase = "numbered"
            in_numbered_first = False
            walk_list(block)
            continue
        if isinstance(block, ParagraphBlock):
            lineno = block.lines[0][0]
            bare_text = strip_inline_comments("\n".join(line for _, line in block.lines)).strip()
            if not bare_text:
                continue
            if phase == "numbered":
                if in_numbered_first:
                    errors.append(
                        f"SUMMARY.md:{lineno}: unbulleted chapter directly after a part heading "
                        "is ignored by mdBook"
                    )
                    in_numbered_first = False
                    continue
                phase = "suffix"
            matched, raw_target = parse_summary_chapter_target(
                bare_text, ref_defs, lineno, errors, allow_unrecognized_as_error=False
            )
            if not matched:
                errors.append(f"SUMMARY.md:{lineno}: unrecognized SUMMARY entry '{bare_text}'")
                continue
            record_target(raw_target, lineno)
            continue
        if isinstance(block, BlockQuoteBlock):
            if phase == "numbered":
                in_numbered_first = False
            errors.append("SUMMARY.md: unrecognized blockquote in SUMMARY.md")

    return seen_targets


class _RenderedAnchorParser(HTMLParser):
    """Extract emitted HTML fragment targets and `<a href>` links from rendered mdBook HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._main_depth = 0
        self.saw_main = False
        self.all_anchors: set[str] = set()
        self.main_heading_ids: set[str] = set()
        self.all_heading_ids: set[str] = set()
        self.main_hrefs: list[str] = []
        self.all_hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower == "main":
            self.saw_main = True
            self._main_depth += 1
        in_main = self._main_depth > 0
        is_heading = lower in ("h1", "h2", "h3", "h4", "h5", "h6")
        for attr, value in attrs:
            if value is None:
                continue
            attr_lower = attr.lower()
            if attr_lower == "id":
                if value:
                    self.all_anchors.add(value)
                if is_heading:
                    self.all_heading_ids.add(value)
                    if in_main:
                        self.main_heading_ids.add(value)
            elif attr_lower == "name" and lower == "a" and value:
                self.all_anchors.add(value)
            elif attr_lower == "href" and lower == "a":
                self.all_hrefs.append(value)
                if in_main:
                    self.main_hrefs.append(value)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag.lower() == "main" and self._main_depth > 0:
            self._main_depth -= 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "main" and self._main_depth > 0:
            self._main_depth -= 1

    @property
    def anchors(self) -> set[str]:
        return self.all_anchors

    @property
    def heading_ids(self) -> set[str]:
        return self.main_heading_ids if self.saw_main else self.all_heading_ids

    @property
    def hrefs(self) -> list[str]:
        return self.main_hrefs if self.saw_main else self.all_hrefs


def _is_html_top_fragment(fragment: str) -> bool:
    """Match HTML's top-of-document fragment fallback (`#top`, ASCII case-insensitive)."""
    decoded = urllib.parse.unquote(fragment)
    return decoded.isascii() and decoded.lower() == "top"


def _rendered_html_path(rendered_dir: Path, rel_page: Path) -> Path:
    # mdBook 0.4.10 preprocess/index.rs converts case-insensitive `README.md` to `index.html`.
    if rel_page.stem.lower() == "readme":
        return rendered_dir / rel_page.with_name("index.html")
    return rendered_dir / rel_page.with_suffix(".html")


def _validate_rendered_links(
    rendered_dir: Path,
    rendered_hrefs: list[tuple[Path, list[str]]],
    rendered_anchors: dict[Path, set[str]],
    errors: list[str],
) -> None:
    def anchors_for(html_path: Path) -> set[str]:
        if html_path not in rendered_anchors:
            parser = _RenderedAnchorParser()
            parser.feed(html_path.read_text(encoding="utf-8"))
            parser.close()
            rendered_anchors[html_path] = parser.anchors
        return rendered_anchors[html_path]

    for rendered_path, hrefs in rendered_hrefs:
        rel_rendered = rendered_path.relative_to(rendered_dir)
        for raw_href in hrefs:
            href = raw_href.strip()
            if not href:
                continue
            split = urllib.parse.urlsplit(href)
            if split.scheme or split.netloc:
                continue
            requires_dir = False
            if not split.path:
                target_path = rendered_path
            else:
                decoded_path = urllib.parse.unquote(split.path)
                requires_dir = (
                    decoded_path.endswith("/")
                    or decoded_path.endswith("/.")
                    or decoded_path == "."
                )
                if decoded_path.startswith("/"):
                    target_path = (rendered_dir / decoded_path.lstrip("/")).resolve()
                else:
                    target_path = (rendered_path.parent / decoded_path).resolve()
            if requires_dir:
                if not target_path.is_dir():
                    errors.append(f"{rel_rendered}: broken rendered link '{raw_href}'")
                    continue
                target_path = (target_path / "index.html").resolve()
            elif target_path.is_dir() and (target_path / "index.html").is_file():
                target_path = (target_path / "index.html").resolve()
            if not target_path.is_relative_to(rendered_dir) or not target_path.is_file():
                errors.append(f"{rel_rendered}: broken rendered link '{raw_href}'")
                continue
            if split.fragment and target_path.suffix.lower() in (".html", ".htm"):
                target_anchors = anchors_for(target_path)
                if (
                    not _is_html_top_fragment(split.fragment)
                    and split.fragment not in target_anchors
                    and urllib.parse.unquote(split.fragment) not in target_anchors
                ):
                    errors.append(
                        f"{rel_rendered}: missing rendered anchor '#{split.fragment}' in "
                        f"'{target_path.relative_to(rendered_dir)}'"
                    )


def _collect_rendered_anchors(
    rendered_dir: Path,
    all_pages: list[Path],
    src_dir: Path,
    static_anchors: dict[Path, set[str]],
    errors: list[str],
) -> dict[Path, set[str]]:
    rendered_dir = rendered_dir.resolve()
    if not rendered_dir.is_dir():
        errors.append(f"missing rendered HTML directory: {rendered_dir}")
        return static_anchors

    anchor_cache: dict[Path, set[str]] = {}
    rendered_anchors: dict[Path, set[str]] = {}
    rendered_hrefs: list[tuple[Path, list[str]]] = []
    for page in all_pages:
        rel_page = page.relative_to(src_dir)
        rendered_path = _rendered_html_path(rendered_dir, rel_page).resolve()
        if not rendered_path.is_file():
            errors.append(f"missing rendered HTML for '{rel_page}': {rendered_path}")
            anchor_cache[page] = set()
            continue
        parser = _RenderedAnchorParser()
        parser.feed(rendered_path.read_text(encoding="utf-8"))
        parser.close()
        anchor_cache[page] = parser.anchors
        rendered_anchors[rendered_path] = parser.anchors
        rendered_hrefs.append((rendered_path, parser.hrefs))
        expected_headings = static_anchors[page]
        actual_headings = parser.heading_ids
        if expected_headings != actual_headings:
            only_static = sorted(expected_headings - actual_headings)
            only_rendered = sorted(actual_headings - expected_headings)
            errors.append(
                f"{rel_page}: static heading anchors disagree with rendered HTML "
                f"(static-only={only_static}, rendered-only={only_rendered})"
            )
    _validate_rendered_links(rendered_dir, rendered_hrefs, rendered_anchors, errors)
    return anchor_cache


def check_design_level(rel_page: Path, doc: ParsedDocument, errors: list[str]) -> None:
    code_section: HeadingBlock | None = None
    code_section_words = 0
    item_paths: list[str] = []
    for block in _iter_blocks(doc.root):
        if isinstance(block, HeadingBlock):
            if code_section is not None:
                errors.append(
                    f"{rel_page}:{block.lineno}: heading after the 'In the code' section, "
                    "which must end the chapter"
                )
                continue
            if block.text.strip().lower() == CODE_SECTION_TITLE:
                code_section = block
                continue
            lines = [(block.lineno, block.text)]
        elif isinstance(block, ParagraphBlock):
            lines = block.lines
        else:
            continue
        for lineno, line in lines:
            text = URL_RE.sub("", strip_inline_comments(line))
            if code_section is not None:
                code_section_words += len(text.split())
                continue
            for match in REPO_PATH_RE.finditer(text):
                errors.append(
                    f"{rel_page}:{lineno}: file path '{match.group(0)}' in book prose; "
                    "the book stays at the design level, so name code only in the "
                    "chapter's closing 'In the code' section"
                )
            item_paths.extend(match.group(0) for match in ITEM_PATH_RE.finditer(text))
    if code_section is not None and code_section_words > CODE_SECTION_MAX_WORDS:
        errors.append(
            f"{rel_page}:{code_section.lineno}: 'In the code' section has "
            f"{code_section_words} words, more than {CODE_SECTION_MAX_WORDS}"
        )
    if len(item_paths) > ITEM_PATHS_PER_PAGE_MAX:
        errors.append(
            f"{rel_page}: {len(item_paths)} Rust item paths outside the 'In the code' section, "
            f"more than {ITEM_PATHS_PER_PAGE_MAX}: {', '.join(item_paths)}"
        )


def check_math(rel_page: Path, doc: ParsedDocument, errors: list[str]) -> None:
    for block in _iter_blocks(doc.root):
        if isinstance(block, HeadingBlock):
            lines = [(block.lineno, block.text)]
        elif isinstance(block, ParagraphBlock):
            lines = block.lines
        else:
            continue
        text = mask_inline_code(strip_inline_comments("\n".join(line for _, line in lines)))
        starts = [0]
        for line in text.split("\n")[:-1]:
            starts.append(starts[-1] + len(line) + 1)
        inside = False
        for (lineno, _), line in zip(lines, text.split("\n")):
            if inside and MATH_BLOCK_MARKER_RE.match(line):
                errors.append(
                    f"{rel_page}:{lineno}: a display-math line that starts with "
                    f"'{line.split()[0]}' starts a Markdown block; move it to the line before"
                )
            if "\\\\[" in line:
                inside = True
            if "\\\\]" in line:
                inside = False
        for span in MATH_SPAN_RE.finditer(text):
            lineno = lines[bisect_right(starts, span.start()) - 1][0]
            formula = " ".join(span.group(0).split())
            shown = formula if len(formula) <= 60 else formula[:57] + "..."
            row = text[starts[bisect_right(starts, span.start()) - 1] :].lstrip()
            if row.startswith("|") and "|" in span.group(0):
                errors.append(
                    f"{rel_page}:{lineno}: '|' in '{shown}' splits the table cell; "
                    "write '\\vert' or '\\Vert'"
                )
            for match in MATH_EMPHASIS_RE.finditer(formula):
                errors.append(
                    f"{rel_page}:{lineno}: '{match.group(0)}' in '{shown}' can start "
                    f"Markdown emphasis; write '\\{match.group(0)}'"
                )
            for match in MATH_LOST_ESCAPE_RE.finditer(formula):
                errors.append(
                    f"{rel_page}:{lineno}: Markdown turns '{match.group(0)}' in '{shown}' "
                    f"into '{match.group(1)}'; write '\\{match.group(0)}'"
                )


def check_book(
    book_dir: Path = BOOK_DIR,
    rendered_dir: Path | None = None,
    *,
    check_fragments: bool = True,
) -> list[str]:
    if rendered_dir is not None and not check_fragments:
        raise ValueError("cannot combine rendered_dir with check_fragments=False")
    errors: list[str] = []
    book_dir = book_dir.resolve()
    src_dir = (book_dir / "src").resolve()
    summary_path = src_dir / "SUMMARY.md"
    decisions_path = src_dir / "decisions.md"
    book_toml = book_dir / "book.toml"

    if not book_toml.is_file():
        return [f"missing {book_toml}"]
    if not summary_path.is_file():
        return [f"missing {summary_path}"]

    seen_targets = parse_summary(summary_path, src_dir, errors)

    all_pages = sorted(
        p.resolve() for p in src_dir.rglob("*.md") if p.resolve() != summary_path.resolve()
    )
    for page in all_pages:
        if page not in seen_targets:
            errors.append(
                f"orphan chapter not listed in SUMMARY.md: {page.relative_to(src_dir)}"
            )

    page_docs = {page: parse_markdown(page.read_text(encoding="utf-8")) for page in all_pages}
    anchor_cache: dict[Path, set[str]] | None
    if rendered_dir is not None:
        static_anchors = {page: collect_anchors(doc) for page, doc in page_docs.items()}
        anchor_cache = _collect_rendered_anchors(
            rendered_dir, all_pages, src_dir, static_anchors, errors
        )
    elif check_fragments:
        anchor_cache = {page: collect_anchors(doc) for page, doc in page_docs.items()}
    else:
        anchor_cache = None
    defined_decisions = (
        collect_defined_decisions(page_docs[decisions_path.resolve()])
        if decisions_path.resolve() in page_docs
        else set()
    )

    for page in all_pages:
        rel_page = page.relative_to(src_dir)
        doc = page_docs[page]
        check_design_level(rel_page, doc, errors)
        check_math(rel_page, doc, errors)
        for html_lineno in doc.raw_html_lines:
            errors.append(
                f"{rel_page}:{html_lineno}: raw HTML block is not supported in docs/book"
            )

        ref_defs = doc.ref_defs
        used_refs: set[str] = set()

        def check_inline_run(run_lines: list[tuple[int, str]]) -> None:
            raw_text = "\n".join(line for _, line in run_lines)
            stripped = strip_inline_comments(raw_text)
            stripped_lines = stripped.split("\n")
            offsets: list[int] = []
            cursor = 0
            for line in stripped_lines:
                offsets.append(cursor)
                cursor += len(line) + 1

            def lineno_at(pos: int) -> int:
                return run_lines[bisect_right(offsets, pos) - 1][0]

            masked = mask_inline_code(stripped)
            inline_links, ref_links, shortcut_links = extract_links(masked)

            for pos, raw_target in inline_links:
                validate_relative_target(
                    rel_page, page, lineno_at(pos), raw_target, src_dir, anchor_cache, errors
                )

            for pos, raw_label in ref_links:
                label = normalize_ref_label(raw_label)
                if label not in ref_defs:
                    errors.append(
                        f"{rel_page}:{lineno_at(pos)}: undefined reference link '{raw_label}'"
                    )
                    continue
                used_refs.add(label)
                validate_relative_target(
                    rel_page,
                    page,
                    lineno_at(pos),
                    ref_defs[label][1],
                    src_dir,
                    anchor_cache,
                    errors,
                )

            for pos, raw_label in shortcut_links:
                label = normalize_ref_label(raw_label)
                if label in ref_defs:
                    used_refs.add(label)
                    validate_relative_target(
                        rel_page,
                        page,
                        lineno_at(pos),
                        ref_defs[label][1],
                        src_dir,
                        anchor_cache,
                        errors,
                    )

            for dmatch in DECISION_RE.finditer(masked):
                did = dmatch.group(1)
                if did not in defined_decisions:
                    errors.append(
                        f"{rel_page}:{lineno_at(dmatch.start())}: undefined decision citation '{did}' "
                        f"(missing '### {did}' in decisions.md)"
                    )

        for block in _iter_blocks(doc.root):
            if isinstance(block, HeadingBlock):
                check_inline_run(
                    [(block.lineno + idx, line) for idx, line in enumerate(block.text.split("\n"))]
                )
            elif isinstance(block, ParagraphBlock) and block.lines:
                check_inline_run(block.lines)

        for label, (def_lineno, target, _) in ref_defs.items():
            if label not in used_refs:
                validate_relative_target(
                    rel_page, page, def_lineno, target, src_dir, anchor_cache, errors
                )

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate docs/book structure, SUMMARY chapters, relative links, "
            "and decision citations."
        )
    )
    parser.add_argument(
        "--book-dir",
        type=Path,
        default=BOOK_DIR,
        help="Path to the mdBook root directory (default: docs/book).",
    )
    fragment_group = parser.add_mutually_exclusive_group()
    fragment_group.add_argument(
        "--rendered-dir",
        type=Path,
        default=None,
        help="Optional path to rendered mdBook HTML output for direct HTML anchor verification.",
    )
    fragment_group.add_argument(
        "--no-fragment-checks",
        action="store_true",
        help="Skip static #fragment validation (preflight before mdBook builds --rendered-dir).",
    )
    args = parser.parse_args(argv)
    errors = check_book(
        args.book_dir,
        rendered_dir=args.rendered_dir,
        check_fragments=not args.no_fragment_checks,
    )
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    src_dir = args.book_dir.resolve() / "src"
    if args.rendered_dir:
        suffix = f" against rendered HTML in {args.rendered_dir}"
    elif args.no_fragment_checks:
        suffix = " (fragment checks deferred to --rendered-dir)"
    else:
        suffix = ""
    print(f"docs/book check passed ({len(list(src_dir.rglob('*.md')))} markdown files){suffix}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
